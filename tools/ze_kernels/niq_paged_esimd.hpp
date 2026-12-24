#pragma once
// Paged-QSA ESIMD scorer and prefill SDPA adapted from Aurex BF16 kernels (MIT / Aurex license).
// Non-template structs in niq namespace for deterministic L0 symbol lookup.

#include "niq_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace niq {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;

SYCL_ESIMD_FUNCTION inline float niq_reduce_simd32(esimd_simd<float, 32> v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8>  s8  = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4>  s4  = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    esimd_simd<float, 2>  s2  = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

struct NiqQsaScoreHistPaged {
    static constexpr int kWg = 32;
    static constexpr int kBins = 256;
    static constexpr int kQSlmBytes = 4 * 128 * 4;                  // 2 KB
    static constexpr uint32_t kHistSlmOff = kQSlmBytes;              // 2 KB
    static constexpr int kSlmBytes = kQSlmBytes + kWg * kBins * 2;   // 18 KB

    const bf16* indexer_q;
    const bf16* compressed_k;
    float* scores_buf;
    uint16_t* wg_hist;
    const int32_t* ctrl;
    const int32_t* ptable;
    int block_topk;
    int total_wgs;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());

        const int n_blocks = ctrl[1] >> 2;
        if (n_blocks <= block_topk) return;

        for (int i = tid; i < 16; i += kWg) {
            esimd_simd<bf16, 32> qv = esimd::block_load<bf16, 32>(indexer_q + static_cast<size_t>(i) * 32u);
            esimd::slm_block_store<float, 32>(static_cast<uint32_t>(i * 128), esimd::convert<float>(qv));
        }

        {
            esimd_simd<uint32_t, 32> z32(0u);
            const uint32_t my_base = kHistSlmOff + static_cast<uint32_t>(tid * 512);
            esimd::slm_block_store<uint32_t, 32>(my_base + 0u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 128u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 256u, z32);
            esimd::slm_block_store<uint32_t, 32>(my_base + 384u, z32);
        }
        esimd::barrier();

        constexpr float kInvSqrt128 = 0.08838834764831845f;
        constexpr esimd::properties props_ck{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>};

        const uint32_t my_hist_base = kHistSlmOff + static_cast<uint32_t>(tid * 512);
        const int stride_b = total_wgs * kWg;
        for (int b = wg * kWg + tid; b < n_blocks; b += stride_b) {
            const int phys_b = ptable[b >> 4] * 16 + (b & 15);
            const bf16* ck = compressed_k + static_cast<size_t>(phys_b) * 128u;
            esimd_simd<float, 32> kv0 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 0, props_ck));
            esimd_simd<float, 32> kv1 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 32, props_ck));
            esimd_simd<float, 32> kv2 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 64, props_ck));
            esimd_simd<float, 32> kv3 = esimd::convert<float>(esimd::block_load<bf16, 32>(ck + 96, props_ck));

            esimd_simd<float, 32> d0 = kv0 * esimd::slm_block_load<float, 32>(0 * 512 + 0)
                                     + kv1 * esimd::slm_block_load<float, 32>(0 * 512 + 128)
                                     + kv2 * esimd::slm_block_load<float, 32>(0 * 512 + 256)
                                     + kv3 * esimd::slm_block_load<float, 32>(0 * 512 + 384);
            esimd_simd<float, 32> d1 = kv0 * esimd::slm_block_load<float, 32>(1 * 512 + 0)
                                     + kv1 * esimd::slm_block_load<float, 32>(1 * 512 + 128)
                                     + kv2 * esimd::slm_block_load<float, 32>(1 * 512 + 256)
                                     + kv3 * esimd::slm_block_load<float, 32>(1 * 512 + 384);
            esimd_simd<float, 32> d2 = kv0 * esimd::slm_block_load<float, 32>(2 * 512 + 0)
                                     + kv1 * esimd::slm_block_load<float, 32>(2 * 512 + 128)
                                     + kv2 * esimd::slm_block_load<float, 32>(2 * 512 + 256)
                                     + kv3 * esimd::slm_block_load<float, 32>(2 * 512 + 384);
            esimd_simd<float, 32> d3 = kv0 * esimd::slm_block_load<float, 32>(3 * 512 + 0)
                                     + kv1 * esimd::slm_block_load<float, 32>(3 * 512 + 128)
                                     + kv2 * esimd::slm_block_load<float, 32>(3 * 512 + 256)
                                     + kv3 * esimd::slm_block_load<float, 32>(3 * 512 + 384);
            const float s0 = niq_reduce_simd32(d0);
            const float s1 = niq_reduce_simd32(d1);
            const float s2 = niq_reduce_simd32(d2);
            const float s3 = niq_reduce_simd32(d3);
            const float score = ((s0 > 0.0f ? s0 : 0.0f) + (s1 > 0.0f ? s1 : 0.0f) +
                                 (s2 > 0.0f ? s2 : 0.0f) + (s3 > 0.0f ? s3 : 0.0f)) * kInvSqrt128;
            scores_buf[static_cast<size_t>(b)] = score;
            esimd_simd<float, 1> sf_bc(score);
            uint32_t bits = sf_bc.bit_cast_view<uint32_t>()[0];
            const uint32_t mag = bits & 0x7FFFFFFFu;
            uint32_t ord = 0u;
            if (!((mag & 0x7F800000u) == 0x7F800000u && (mag & 0x007FFFFFu) != 0u)) {
                if (mag == 0u) bits = 0u;
                ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            }
            const int hi12 = static_cast<int>(ord >> 20);
            int bin = hi12 - 2951;
            if (bin < 0) bin = 0;
            else if (bin > 255) bin = 255;
            const uint32_t off = my_hist_base + static_cast<uint32_t>(bin * 2);
            const uint16_t cur = esimd::slm_scalar_load<uint16_t>(off);
            esimd::slm_scalar_store<uint16_t>(off, static_cast<uint16_t>(cur + 1u));
        }
        esimd::barrier();

        esimd_simd<uint16_t, 8> out8(0u);
        const int b_base = tid * 8;
        for (int t = 0; t < kWg; ++t) {
            out8 += esimd::slm_block_load<uint16_t, 8>(kHistSlmOff + static_cast<uint32_t>(t * 512 + b_base * 2));
        }
        uint16_t* dst = wg_hist + static_cast<size_t>(wg) * kBins + b_base;
        esimd::block_store<uint16_t, 8>(dst, out8);
    }
};

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> niq_qsa_transpose_8x4_u32_reg(
    esimd_simd<uint32_t, 4> r0, esimd_simd<uint32_t, 4> r1,
    esimd_simd<uint32_t, 4> r2, esimd_simd<uint32_t, 4> r3,
    esimd_simd<uint32_t, 4> r4, esimd_simd<uint32_t, 4> r5,
    esimd_simd<uint32_t, 4> r6, esimd_simd<uint32_t, 4> r7) {
    esimd_simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;

    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();

    esimd_simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0; u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2; u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();

    esimd_simd<uint32_t, 32> out;
    out.select<4, 1>(0) = lo32.select<4, 1>(0);
    out.select<4, 1>(4) = hi32.select<4, 1>(0);
    out.select<4, 1>(8) = lo32.select<4, 1>(4);
    out.select<4, 1>(12) = hi32.select<4, 1>(4);
    out.select<4, 1>(16) = lo32.select<4, 1>(8);
    out.select<4, 1>(20) = hi32.select<4, 1>(8);
    out.select<4, 1>(24) = lo32.select<4, 1>(12);
    out.select<4, 1>(28) = hi32.select<4, 1>(12);
    return out;
}

struct NiqSdpaPreQsaPaged {
    static constexpr int kWg = 4;
    static constexpr int kD = 256;
    static constexpr int kDSlice = 64;
    static constexpr int GTile = 8;
    static constexpr int kAccElems = GTile * 8;
    static constexpr int kAElems = GTile * 16;
    static constexpr int kThreadFloats = 2 * kAccElems;
    static constexpr int kBankBytes = kWg * kThreadFloats * 4;
    static constexpr int kSlmBytes = 2 * kBankBytes;

    const bf16* Q;
    const void* K;
    const void* V;
    const bf16* gate;
    bf16* O;
    const int32_t* active_blocks;
    const int32_t* valid_counts;
    const int32_t* tail_phys_base;
    int active_blocks_stride;
    int count;
    int num_heads;
    int kv_heads;
    int max_seq_len;
    int start_pos;
    int block_topk;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int groups_per_row = num_heads / GTile;
        const int row = group_id / groups_per_row;
        if (row >= count) return;
        const int g_idx = group_id - row * groups_per_row;
        const int h0 = g_idx * GTile;
        const int heads_per_kv = num_heads / kv_heads;
        const int kv_head = h0 / heads_per_kv;
        const int d_base = tid * kDSlice;

        int num_active_blocks = 0;
        int tail_len = 0;
        if (valid_counts != nullptr) {
            num_active_blocks = valid_counts[row * 2 + 0];
            tail_len = valid_counts[row * 2 + 1];
        } else {
            const int visible_len = start_pos + row + 1;
            const int num_complete_blocks = visible_len >> 2;
            num_active_blocks = num_complete_blocks < block_topk ? num_complete_blocks : block_topk;
            const int tail_start0 = num_complete_blocks << 2;
            tail_len = visible_len - tail_start0;
            if (tail_len < 0) tail_len = 0;
        }

        const int block_toks = num_active_blocks << 2;
        const int total_toks = block_toks + tail_len;

        esimd_simd<bf16, kAElems> Q_reg[4];
#pragma unroll
        for (int q = 0; q < GTile; ++q) {
            const size_t q_off = (static_cast<size_t>(row) * num_heads + (h0 + q)) * kD + d_base;
            esimd_simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off);
            Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
            Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
            Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
            Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
        }

        esimd_simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;

        esimd_simd<float, GTile> running_max(-1e30f);
        esimd_simd<float, GTile> running_sum(0.0f);

        const int32_t* my_blocks = active_blocks + static_cast<size_t>(row) * active_blocks_stride;
        const size_t kv_head_tok_base = static_cast<size_t>(kv_head) * max_seq_len;
        const size_t kv_head_elem_base = kv_head_tok_base * kD;
        const uint32_t* K_u32 = static_cast<const uint32_t*>(K);
        const bf16* V_bf16 = static_cast<const bf16*>(V);

        constexpr esimd::properties props_kv{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        auto load_k_u32 = [&](int tok) SYCL_ESIMD_FUNCTION -> esimd_simd<uint32_t, 32> {
            if (tok < 0) return esimd_simd<uint32_t, 32>(0u);
            const size_t elem_off = kv_head_elem_base + static_cast<size_t>(tok) * kD + d_base;
            return esimd::block_load<uint32_t, 32>(K_u32 + (elem_off >> 1), props_kv);
        };

        auto load_v_bf16 = [&](int tok) SYCL_ESIMD_FUNCTION -> esimd_simd<bf16, 64> {
            if (tok < 0) return esimd_simd<bf16, 64>(bf16(0.0f));
            const size_t elem_off = kv_head_elem_base + static_cast<size_t>(tok) * kD + d_base;
            return esimd::block_load<bf16, 64>(V_bf16 + elem_off, props_kv);
        };

        const int phys_tail_start = tail_phys_base[row];
        const esimd_simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t0 = 0; t0 < total_toks; t0 += 16) {
            const int valid_n = (total_toks - t0) < 16 ? (total_toks - t0) : 16;
            int tok_pos[16];
            if (t0 + 16 <= block_toks) {
                const int b0 = t0 >> 2;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int blk = my_blocks[b0 + bi];
                    const int base_t = blk << 2;
                    tok_pos[bi * 4 + 0] = base_t + 0;
                    tok_pos[bi * 4 + 1] = base_t + 1;
                    tok_pos[bi * 4 + 2] = base_t + 2;
                    tok_pos[bi * 4 + 3] = base_t + 3;
                }
            } else {
                for (int i = 0; i < 16; ++i) {
                    const int gt = t0 + i;
                    if (gt < block_toks) {
                        const int blk = my_blocks[gt >> 2];
                        tok_pos[i] = (blk << 2) + (gt & 3);
                    } else if (gt < total_toks) {
                        tok_pos[i] = phys_tail_start + (gt - block_toks);
                    } else {
                        tok_pos[i] = -1;
                    }
                }
            }

            const int bank_off = parity * kBankBytes;

            for (int th = 0; th < 2; ++th) {
                esimd_simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kr[j] = load_k_u32(tok_pos[th * 8 + j]);
                }
                esimd_simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd_simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = niq_qsa_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = niq_qsa_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(),
                        kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(),
                        kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(),
                        kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(),
                        kr[7].template select<4, 1>(u0 + 4).read());
                    esimd_simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                    s_part = esimd::xmx::dpas<8, GTile, float>(s_part, B_bf, Q_reg[ks]);
                }
                esimd::slm_block_store<float, kAccElems>(
                    static_cast<uint32_t>(bank_off + (tid * kThreadFloats + th * kAccElems) * 4),
                    s_part);
            }

            esimd::barrier();

            const uint32_t s_stride_bytes = static_cast<uint32_t>(kThreadFloats * 4);
            const uint32_t h1_off_bytes = static_cast<uint32_t>(kAccElems * 4);
            esimd_simd<float, kAccElems> s0 =
                esimd::slm_block_load<float, kAccElems>(bank_off + 0 * s_stride_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 1 * s_stride_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 2 * s_stride_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 3 * s_stride_bytes);
            esimd_simd<float, kAccElems> s1 =
                esimd::slm_block_load<float, kAccElems>(bank_off + 0 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 1 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 2 * s_stride_bytes + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(bank_off + 3 * s_stride_bytes + h1_off_bytes);

            esimd_simd<bf16, kAElems> P_a;
            const esimd::simd_mask<16> invalid_mask = (iota16 >= valid_n);
#pragma unroll
            for (int q = 0; q < GTile; ++q) {
                esimd_simd<float, 16> sc;
                sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale;
                sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale;
                if (valid_n < 16) {
                    sc.merge(-1e30f, invalid_mask);
                }
                const float tile_max = esimd::hmax<float>(sc);
                const float prev_max = float(running_max[q]);
                const float new_max = (tile_max > prev_max) ? tile_max : prev_max;
                const float rescale = (prev_max <= -1e20f) ? 0.0f : esimd::exp(prev_max - new_max);
                esimd_simd<float, 16> diff = sc - new_max;
                diff = esimd::max<float>(diff, -88.0f);
                esimd_simd<float, 16> pf = esimd::exp(diff);
                if (valid_n < 16) {
                    pf.merge(0.0f, invalid_mask);
                }
                running_sum[q] = float(running_sum[q]) * rescale + esimd::reduce<float>(pf, std::plus<>{});
                running_max[q] = float(new_max);
                P_a.template select<16, 1>(q * 16) = esimd::convert<bf16>(pf);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                }
            }

            esimd_simd<bf16, 128> B_v[8];
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<bf16, 64> ve = load_v_bf16(tok_pos[kp * 2 + 0]);
                esimd_simd<bf16, 64> vo = load_v_bf16(tok_pos[kp * 2 + 1]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                    B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                O_acc[nt] = esimd::xmx::dpas<8, GTile, float>(O_acc[nt], B_v[nt], P_a);
            }

            parity ^= 1;
        }

#pragma unroll
        for (int q = 0; q < GTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd_simd<bf16, 64> out_bf;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_bf.template select<8, 1>(nt * 8) =
                    esimd::convert<bf16>(O_acc[nt].template select<8, 1>(q * 8) * inv_sum);
            }
            const size_t out_off = (static_cast<size_t>(row) * num_heads + (h0 + q)) * kD + d_base;
            esimd_simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off));
            esimd_simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gv));
            out_bf = esimd::convert<bf16>(esimd::convert<float>(out_bf) * sig);
            esimd::block_store<bf16, 64>(O + out_off, out_bf);
        }
    }
};

} // namespace niq
