#pragma once
// Decode deduplicated-expert INT6 GEMV and two-stage BF16 greedy argmax kernels.
// Included after niq_kernels.hpp (reuses niq::bf16, niq::silu_f, niq::NiqInt6MoeDesc).

namespace niq {

__attribute__((noinline)) float dot_i6_exact_i32(const uint8_t* packed_row, const bf16* scales, const bf16* x, int k_dim, int lane) {
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(packed_row);
    const int nch = k_dim >> 8;
    float acc = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < nch; ++ch) {
        const uint32_t* wp = wr + ch * 48 + static_cast<int>(lane) * 3;
        const uint32_t w0 = wp[0];
        const uint32_t w1 = wp[1];
        const uint32_t w2 = wp[2];
        const bf16* xp = x + ch * 256 + static_cast<int>(lane) * 16;
        const sycl::vec<bf16, 8> xv0 = *reinterpret_cast<const sycl::vec<bf16, 8>*>(xp);
        const sycl::vec<bf16, 8> xv1 = *reinterpret_cast<const sycl::vec<bf16, 8>*>(xp + 8);
        const float xf[16] = {
            static_cast<float>(xv0[0]), static_cast<float>(xv0[1]), static_cast<float>(xv0[2]), static_cast<float>(xv0[3]),
            static_cast<float>(xv0[4]), static_cast<float>(xv0[5]), static_cast<float>(xv0[6]), static_cast<float>(xv0[7]),
            static_cast<float>(xv1[0]), static_cast<float>(xv1[1]), static_cast<float>(xv1[2]), static_cast<float>(xv1[3]),
            static_cast<float>(xv1[4]), static_cast<float>(xv1[5]), static_cast<float>(xv1[6]), static_cast<float>(xv1[7]),
        };
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int pos = j * 6;
            const int wi = pos >> 5;
            const int bo = pos & 31;
            const uint32_t lo = (wi == 0) ? w0 : ((wi == 1) ? w1 : w2);
            const uint32_t hi = (wi == 0) ? w1 : ((wi == 1) ? w2 : 0u);
            const uint64_t pw = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            const uint32_t q = static_cast<uint32_t>(pw >> bo) & 63u;
            part += (static_cast<float>(q) - 32.0f) * xf[j];
        }
        acc += part * static_cast<float>(scales[ch * 4 + (static_cast<int>(lane) >> 2)]);
    }
    return acc;
}

// plan layout (i32): [u_count, pad x7, then per u: exp_id, k0, k1, k2, k3, pad x3]
struct NiqMoeBatchGuInt6 {
    const NiqInt6MoeDesc* descs;
    const int* slot_map;
    const int* plan;
    const bf16* x;
    bf16* h;
    int top_k;
    int rows;
    int inter;
    int hidden;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lane = lid & 15;
        const int pair_id = static_cast<int>(it.get_group(0)) * 4 + (lid >> 4);
        const int u = pair_id / inter;
        const int c = pair_id % inter;
        const int u_count = plan[0];
        if (u >= u_count) return;
        const int* p = plan + 8 + u * 8;
        const int exp_id = p[0];
        const int gslot = exp_id >= 0 ? slot_map[exp_id] : -1;
        if (gslot < 0) return;
        const int k0 = p[1];
        const int k1 = p[2];
        const int k2 = p[3];
        const int k3 = p[4];

        const NiqInt6Slot& slot = descs[gslot].gu;
        const size_t row_bytes = static_cast<size_t>((hidden * 3) >> 2);
        const uint8_t* grow = slot.packed + static_cast<size_t>(c) * row_bytes;
        const uint8_t* urow = slot.packed + static_cast<size_t>(c + inter) * row_bytes;
        const bf16* gsc = slot.scales + static_cast<size_t>(c) * (hidden >> 6);
        const bf16* usc = slot.scales + static_cast<size_t>(c + inter) * (hidden >> 6);

        if (0 < rows && k0 >= 0) {
            const float gv = sycl::reduce_over_group(sg, dot_i6_exact_i32(grow, gsc, x, hidden, lane), sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, dot_i6_exact_i32(urow, usc, x, hidden, lane), sycl::plus<float>());
            if (lane == 0) h[static_cast<size_t>(k0) * inter + c] = bf16(silu_f(gv) * uv);
        }
        if (1 < rows && k1 >= 0) {
            const bf16* xr = x + hidden;
            const float gv = sycl::reduce_over_group(sg, dot_i6_exact_i32(grow, gsc, xr, hidden, lane), sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, dot_i6_exact_i32(urow, usc, xr, hidden, lane), sycl::plus<float>());
            if (lane == 0) h[static_cast<size_t>(top_k + k1) * inter + c] = bf16(silu_f(gv) * uv);
        }
        if (2 < rows && k2 >= 0) {
            const bf16* xr = x + 2 * hidden;
            const float gv = sycl::reduce_over_group(sg, dot_i6_exact_i32(grow, gsc, xr, hidden, lane), sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, dot_i6_exact_i32(urow, usc, xr, hidden, lane), sycl::plus<float>());
            if (lane == 0) h[static_cast<size_t>(2 * top_k + k2) * inter + c] = bf16(silu_f(gv) * uv);
        }
        if (3 < rows && k3 >= 0) {
            const bf16* xr = x + 3 * hidden;
            const float gv = sycl::reduce_over_group(sg, dot_i6_exact_i32(grow, gsc, xr, hidden, lane), sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, dot_i6_exact_i32(urow, usc, xr, hidden, lane), sycl::plus<float>());
            if (lane == 0) h[static_cast<size_t>(3 * top_k + k3) * inter + c] = bf16(silu_f(gv) * uv);
        }
    }
};

struct NiqMoeBatchDownInt6 {
    const NiqInt6MoeDesc* descs;
    const int* slot_map;
    const int* plan;
    const bf16* h;
    float* down_acc;
    int top_k;
    int rows;
    int hidden;
    int inter;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lane = lid & 15;
        const int pair_id = static_cast<int>(it.get_group(0)) * 4 + (lid >> 4);
        const int u = pair_id / hidden;
        const int c = pair_id % hidden;
        const int u_count = plan[0];
        if (u >= u_count) return;
        const int* p = plan + 8 + u * 8;
        const int exp_id = p[0];
        const int gslot = exp_id >= 0 ? slot_map[exp_id] : -1;
        if (gslot < 0) return;
        const int k0 = p[1];
        const int k1 = p[2];
        const int k2 = p[3];
        const int k3 = p[4];

        const NiqInt6Slot& slot = descs[gslot].dn;
        const size_t row_bytes = static_cast<size_t>((inter * 3) >> 2);
        const uint8_t* drow = slot.packed + static_cast<size_t>(c) * row_bytes;
        const bf16* dsc = slot.scales + static_cast<size_t>(c) * (inter >> 6);

        if (0 < rows && k0 >= 0) {
            const float t = sycl::reduce_over_group(sg, dot_i6_exact_i32(drow, dsc, h + static_cast<size_t>(k0) * inter, inter, lane), sycl::plus<float>());
            if (lane == 0) down_acc[static_cast<size_t>(k0) * hidden + c] = t;
        }
        if (1 < rows && k1 >= 0) {
            const bf16* hr = h + static_cast<size_t>(top_k + k1) * inter;
            const float t = sycl::reduce_over_group(sg, dot_i6_exact_i32(drow, dsc, hr, inter, lane), sycl::plus<float>());
            if (lane == 0) down_acc[static_cast<size_t>(top_k + k1) * hidden + c] = t;
        }
        if (2 < rows && k2 >= 0) {
            const bf16* hr = h + static_cast<size_t>(2 * top_k + k2) * inter;
            const float t = sycl::reduce_over_group(sg, dot_i6_exact_i32(drow, dsc, hr, inter, lane), sycl::plus<float>());
            if (lane == 0) down_acc[static_cast<size_t>(2 * top_k + k2) * hidden + c] = t;
        }
        if (3 < rows && k3 >= 0) {
            const bf16* hr = h + static_cast<size_t>(3 * top_k + k3) * inter;
            const float t = sycl::reduce_over_group(sg, dot_i6_exact_i32(drow, dsc, hr, inter, lane), sycl::plus<float>());
            if (lane == 0) down_acc[static_cast<size_t>(3 * top_k + k3) * hidden + c] = t;
        }
    }
};

inline bool argmax_better(float av, uint32_t ai, float bv, uint32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// partials per block: [float bits of best, best idx u32, nonfinite flag u32, 0]
struct NiqArgmaxBf16Block {
    const bf16* logits;
    uint32_t* partials;
    int vocab;
    int nblk;

    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int gid = static_cast<int>(it.get_group(0));
        const int row = gid / nblk;
        const int blk = gid % nblk;
        const bf16* lp = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);
        const float neg_inf = sycl::bit_cast<float>(0xff800000u);
        const float max_fin = sycl::bit_cast<float>(0x7f7fffffu);

        float best_v = neg_inf;
        uint32_t best_i = 0x7fffffffu;
        uint32_t nf = 0u;
        const int stride = nblk * 256;
        for (int i = blk * 256 + tid; i < vocab; i += stride) {
            const float v = static_cast<float>(lp[i]);
            if (!(v >= -max_fin && v <= max_fin)) {
                nf = 1u;
            } else if (v > best_v) {
                best_v = v;
                best_i = static_cast<uint32_t>(i);
            }
        }

        auto sv = sycl::ext::oneapi::group_local_memory_for_overwrite<float[256]>(grp);
        auto si = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(grp);
        auto sn = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(grp);
        (*sv)[tid] = best_v;
        (*si)[tid] = best_i;
        (*sn)[tid] = nf;
        sycl::group_barrier(grp);
        for (int step = 128; step > 0; step >>= 1) {
            if (tid < step) {
                const float ov = (*sv)[tid + step];
                const uint32_t oi = (*si)[tid + step];
                if (argmax_better(ov, oi, (*sv)[tid], (*si)[tid])) {
                    (*sv)[tid] = ov;
                    (*si)[tid] = oi;
                }
                (*sn)[tid] |= (*sn)[tid + step];
            }
            sycl::group_barrier(grp);
        }
        if (tid == 0) {
            uint32_t* dst = partials + (static_cast<size_t>(row) * nblk + blk) * 4;
            dst[0] = sycl::bit_cast<uint32_t>((*sv)[0]);
            dst[1] = (*si)[0];
            dst[2] = (*sn)[0];
            dst[3] = 0u;
        }
    }
};

struct NiqArgmaxBf16Reduce {
    const uint32_t* partials;
    int* out_ids;
    int* out_flags;
    int nblk;

    void operator()(sycl::nd_item<1> it) const {
        auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        const float neg_inf = sycl::bit_cast<float>(0xff800000u);

        auto rv = sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(grp);
        auto ri = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[128]>(grp);
        auto rn = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[128]>(grp);
        if (tid < nblk) {
            const uint32_t* src = partials + (static_cast<size_t>(row) * nblk + tid) * 4;
            (*rv)[tid] = sycl::bit_cast<float>(src[0]);
            (*ri)[tid] = src[1];
            (*rn)[tid] = src[2];
        } else {
            (*rv)[tid] = neg_inf;
            (*ri)[tid] = 0x7fffffffu;
            (*rn)[tid] = 0u;
        }
        sycl::group_barrier(grp);
        for (int step = 64; step > 0; step >>= 1) {
            if (tid < step) {
                const float ov = (*rv)[tid + step];
                const uint32_t oi = (*ri)[tid + step];
                if (argmax_better(ov, oi, (*rv)[tid], (*ri)[tid])) {
                    (*rv)[tid] = ov;
                    (*ri)[tid] = oi;
                }
                (*rn)[tid] |= (*rn)[tid + step];
            }
            sycl::group_barrier(grp);
        }
        if (tid == 0) {
            out_ids[row] = static_cast<int>((*ri)[0]);
            out_flags[row] = (*rn)[0] ? 1 : 0;
        }
    }
};

} // namespace niq
