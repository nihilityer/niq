#pragma once
// Custom Qwen4-35B-A3B SYCL kernels for native Level Zero launch from Rust.
// Named structs with trivially copyable fields matching L0 argument order.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

namespace niq {

using bf16 = sycl::ext::oneapi::bfloat16;

inline float silu_f(float x) {
    return x / (1.0f + sycl::native::exp(-x));
}

inline float softplus_f(float x) {
    return x > 20.0f ? x : (x < -20.0f ? sycl::native::exp(x) : sycl::log1p(sycl::native::exp(x)));
}

inline uint32_t ord_float_key(float x) {
    if (!(x > 0.0f)) return 0u;
    return sycl::bit_cast<uint32_t>(x);
}

struct NiqEmbedLookup {
    const bf16* table;
    const int* token_id;
    bf16* out;
    int dim;

    void operator()(sycl::nd_item<1> it) const {
        const int row = token_id[0];
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i < dim && row >= 0) out[i] = table[static_cast<size_t>(row) * dim + i];
    }
};

inline int niq_phys_t(const int32_t* ptable, int pos) {
    return ptable[pos >> 6] * 64 + (pos & 63);
}

inline int niq_phys_b4(const int32_t* ptable, int b) {
    return ptable[b >> 4] * 16 + (b & 15);
}

// linear_all row: [q(q_dim), k(q_dim), v(v_dim), z(v_dim), a_raw(v_heads), b_raw(v_heads)].
struct NiqGdnPrepare {
    const bf16* qkvz;
    const bf16* ab;
    const bf16* conv_w;
    const float* history;
    const float* a_log;
    const bf16* dt_bias;
    int start_pos;
    int count;
    int q_heads;
    int v_heads;
    int ab_stride;
    float eps;
    float* prepared;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int group = static_cast<int>(it.get_group(0));
        const int t = group / q_heads;
        const int hk = group % q_heads;
        if (t >= count) return;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int D = 128;
        const int q_dim = q_heads * D;
        const int v_dim = v_heads * D;
        const int qkv_dim = 2 * q_dim + v_dim;
        const int qkvz_dim = qkv_dim + v_dim;
        const int group_size = v_heads / q_heads;
        const int P = 3 * D + 2;

        auto conv_ch = [&](int c) -> float {
            const bf16* w = conv_w + static_cast<size_t>(c) * 4;
            float value = 0.0f;
            for (int k = 0; k < 3; ++k) {
                const int rel = t - 3 + k;
                const int gpos = start_pos + rel;
                float xv = 0.0f;
                if (rel >= 0) {
                    xv = static_cast<float>(qkvz[static_cast<size_t>(rel) * qkvz_dim + c]);
                } else if (gpos >= 0) {
                    const int slot = ((gpos % 3) + 3) % 3;
                    xv = history[static_cast<size_t>(slot) * qkv_dim + c];
                }
                value += xv * static_cast<float>(w[k]);
            }
            value += static_cast<float>(qkvz[static_cast<size_t>(t) * qkvz_dim + c]) * static_cast<float>(w[3]);
            return silu_f(value);
        };

        float qv[8], kv[8];
        float qsq = 0.0f, ksq = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = lid + u * 16;
            qv[u] = conv_ch(hk * D + j);
            kv[u] = conv_ch(q_dim + hk * D + j);
            qsq += qv[u] * qv[u];
            ksq += kv[u] * kv[u];
        }
        const float qs = sycl::reduce_over_group(it.get_group(), qsq, sycl::plus<float>());
        const float ks = sycl::reduce_over_group(it.get_group(), ksq, sycl::plus<float>());
        const float qi = 1.0f / sycl::sqrt(qs + eps);
        const float ki = 1.0f / sycl::sqrt(ks + eps);
        const bf16* ab_row = ab + static_cast<size_t>(t) * ab_stride;

        for (int u_g = 0; u_g < group_size; ++u_g) {
            const int h = hk * group_size + u_g;
            float* dst = prepared + (static_cast<size_t>(t) * v_heads + h) * P;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int j = lid + u * 16;
                dst[j] = qv[u] * qi;
                dst[D + j] = kv[u] * ki;
                dst[2 * D + j] = conv_ch(2 * q_dim + h * D + j);
            }
            if (lid == 0) {
                const float a = static_cast<float>(ab_row[h]) + static_cast<float>(dt_bias[h]);
                const float b = static_cast<float>(ab_row[v_heads + h]);
                dst[3 * D] = 1.0f / (1.0f + sycl::native::exp(-b));
                dst[3 * D + 1] = sycl::native::exp(softplus_f(a) * (-sycl::native::exp(a_log[h])));
            }
        }
    }
};

struct NiqGdnFinish {
    const float* raw;
    const bf16* z_in;
    const float* norm_w;
    int count;
    int v_heads;
    int z_stride;
    float eps;
    float scale;
    bf16* out;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int row_id = static_cast<int>(it.get_group(0));
        const int t = row_id / v_heads;
        const int h = row_id % v_heads;
        if (t >= count) return;
        const int lid = static_cast<int>(it.get_local_id(0));
        float o[8];
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = lid + u * 16;
            o[u] = raw[static_cast<size_t>(row_id) * 128 + j] * scale;
            ss += o[u] * o[u];
        }
        const float sum_sq = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float out_scale = 1.0f / sycl::sqrt(sum_sq / 128.0f + eps);
        const bf16* z_row = z_in + static_cast<size_t>(t) * z_stride + h * 128;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = lid + u * 16;
            const float z = static_cast<float>(z_row[j]);
            const float gate = 1.0f / (1.0f + sycl::native::exp(-z));
            out[static_cast<size_t>(row_id) * 128 + j] = bf16(o[u] * out_scale * norm_w[j] * gate);
        }
    }
};

struct NiqBf16RowsToF32Ring {
    const bf16* src;
    float* ring;
    int first_pos;
    int rows;
    int cols;
    int src_stride;
    int ring_len;

    void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int total = rows * cols;
        if (gid >= total) return;
        const int r = gid / cols;
        const int c = gid % cols;
        const int pos = first_pos + r;
        const int slot = ((pos % ring_len) + ring_len) % ring_len;
        ring[static_cast<size_t>(slot) * cols + c] = static_cast<float>(src[static_cast<size_t>(r) * src_stride + c]);
    }
};

struct NiqSiluDiv4 {
    const bf16* in;
    bf16* out;
    int total;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i < total) {
            const float v = static_cast<float>(in[i]) * 0.25f;
            out[i] = bf16(silu_f(v));
        }
    }
};

struct NiqTwoSigmoidDiv4 {
    const bf16* in;
    float* out;
    int total;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i < total) {
            const float v = static_cast<float>(in[i]) * 0.25f;
            out[i] = 2.0f / (1.0f + sycl::native::exp(-v));
        }
    }
};

struct NiqHcMixReduceSigmoid {
    const bf16* N;
    const bf16* mix_up;
    bf16* out;
    int total;
    int group_dim;
    int groups;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= total) return;
        const int r = i / group_dim;
        const int d = i % group_dim;
        const size_t base = static_cast<size_t>(r) * group_dim * groups;
        float acc = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const size_t idx = base + static_cast<size_t>(g) * group_dim + d;
            const float u = static_cast<float>(mix_up[idx]);
            const float m = static_cast<float>(bf16(1.0f / (1.0f + sycl::native::exp(-u))));
            acc += m * static_cast<float>(N[idx]);
        }
        out[i] = bf16(acc * 0.25f);
    }
};

struct NiqPleConvPrefill {
    const bf16* gv_normed;
    const bf16* gv;
    const float* conv_state;
    int start_pos;
    int rows;
    int channels;
    const bf16* conv_w;
    bf16* out;
    bf16* residual;

    void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int total = rows * channels;
        if (gid >= total) return;
        const int r = gid / channels;
        const int c = gid % channels;
        const int pos = start_pos + r;
        const bf16* w = conv_w + static_cast<size_t>(c) * 4;
        float conv_val = 0.0f;
        for (int tap = 0; tap < 4; ++tap) {
            const int prior = pos - (3 - tap) * 3;
            float xv = 0.0f;
            if (prior >= start_pos) {
                xv = static_cast<float>(gv_normed[static_cast<size_t>(prior - start_pos) * channels + c]);
            } else if (prior >= 0) {
                const int slot = ((prior % 9) + 9) % 9;
                xv = conv_state[static_cast<size_t>(slot) * channels + c];
            }
            conv_val += xv * static_cast<float>(w[tap]);
        }
        const float res_val = static_cast<float>(gv[gid]) + silu_f(conv_val);
        const bf16 ple_elem = bf16(res_val);
        if (out) out[gid] = ple_elem;
        if (residual) residual[gid] = bf16(static_cast<float>(residual[gid]) + static_cast<float>(ple_elem));
    }
};

struct NiqQsaIndexerPrefill {
    const bf16* indexer_qk;
    const bf16* q_norm_w;
    const bf16* k_norm_w;
    bf16* indexer_k;
    bf16* compressed_k;
    bf16* q_out;
    const int32_t* ctrl;
    const int32_t* ptable;
    const int* pos3;
    int count;
    int in_stride;
    float theta;

    [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> it) const {
        const int tid = static_cast<int>(it.get_local_id(0));
        const int r = static_cast<int>(it.get_group(0));
        if (r >= count) return;
        const int chunk_start = ctrl[0];
        const int rope_delta = ctrl[3];
        const int d0 = tid, d1 = tid + 32, d2 = tid + 64, d3 = tid + 96;
        const float freq = sycl::exp2(-sycl::native::log2(theta) * (static_cast<float>(2 * tid) / 64.0f));
        const int pos = chunk_start + r;
        float angle = static_cast<float>(pos + rope_delta) * freq;
        if (pos3 != nullptr) {
            const int* p3 = pos3 + static_cast<size_t>(pos) * 3u;
            float p = static_cast<float>(p3[0]);
            if (tid % 3 == 1) p = static_cast<float>(p3[1]);
            else if (tid % 3 == 2) p = static_cast<float>(p3[2]);
            angle = p * freq;
        }
        const float c = sycl::native::cos(angle);
        const float s = sycl::native::sin(angle);

        const bf16* row_in = indexer_qk + static_cast<size_t>(r) * in_stride;
        bf16* row_q_out = q_out + static_cast<size_t>(r) * 512u;
        const float qn0 = static_cast<float>(q_norm_w[d0]);
        const float qn1 = static_cast<float>(q_norm_w[d1]);
        const float qn2 = static_cast<float>(q_norm_w[d2]);
        const float qn3 = static_cast<float>(q_norm_w[d3]);

        for (int h = 0; h < 4; ++h) {
            const bf16* h_in = row_in + h * 128;
            const float v0 = static_cast<float>(h_in[d0]);
            const float v1 = static_cast<float>(h_in[d1]);
            const float v2 = static_cast<float>(h_in[d2]);
            const float v3 = static_cast<float>(h_in[d3]);
            const float tot = sycl::reduce_over_group(it.get_group(), v0*v0 + v1*v1 + v2*v2 + v3*v3, sycl::plus<float>());
            const float inv_rms = 1.0f / sycl::sqrt(tot / 128.0f + 1e-6f);
            const float n0 = (v0 * inv_rms) * qn0;
            const float n1 = (v1 * inv_rms) * qn1;
            const float n2 = (v2 * inv_rms) * qn2;
            const float n3 = (v3 * inv_rms) * qn3;
            bf16* h_out = row_q_out + h * 128;
            h_out[d0] = bf16(n0 * c - n1 * s);
            h_out[d1] = bf16(n1 * c + n0 * s);
            h_out[d2] = bf16(n2);
            h_out[d3] = bf16(n3);
        }

        const bf16* k_in = row_in + 512;
        bf16* k_dst = indexer_k + static_cast<size_t>(niq_phys_t(ptable, pos)) * 128u;
        k_dst[d0] = k_in[d0];
        k_dst[d1] = k_in[d1];
        k_dst[d2] = k_in[d2];
        k_dst[d3] = k_in[d3];

        if ((pos & 3) == 3) {
            const int b = pos >> 2;
            auto get_k = [&](int t_g, int d) -> float {
                if (t_g < chunk_start) {
                    return static_cast<float>(indexer_k[static_cast<size_t>(niq_phys_t(ptable, t_g)) * 128u + d]);
                }
                return static_cast<float>(indexer_qk[static_cast<size_t>(t_g - chunk_start) * in_stride + 512 + d]);
            };
            const float p0 = static_cast<float>(bf16((get_k(4*b, d0) + get_k(4*b+1, d0) + get_k(4*b+2, d0) + get_k(4*b+3, d0)) * 0.25f));
            const float p1 = static_cast<float>(bf16((get_k(4*b, d1) + get_k(4*b+1, d1) + get_k(4*b+2, d1) + get_k(4*b+3, d1)) * 0.25f));
            const float p2 = static_cast<float>(bf16((get_k(4*b, d2) + get_k(4*b+1, d2) + get_k(4*b+2, d2) + get_k(4*b+3, d2)) * 0.25f));
            const float p3 = static_cast<float>(bf16((get_k(4*b, d3) + get_k(4*b+1, d3) + get_k(4*b+2, d3) + get_k(4*b+3, d3)) * 0.25f));
            const float tot = sycl::reduce_over_group(it.get_group(), p0*p0 + p1*p1 + p2*p2 + p3*p3, sycl::plus<float>());
            const float inv_rms = 1.0f / sycl::sqrt(tot / 128.0f + 1e-6f);
            const float n0 = (p0 * inv_rms) * static_cast<float>(k_norm_w[d0]);
            const float n1 = (p1 * inv_rms) * static_cast<float>(k_norm_w[d1]);
            const float n2 = (p2 * inv_rms) * static_cast<float>(k_norm_w[d2]);
            const float n3 = (p3 * inv_rms) * static_cast<float>(k_norm_w[d3]);
            float b_angle = static_cast<float>(4 * b + rope_delta) * freq;
            if (pos3 != nullptr) {
                const int* pg = pos3 + static_cast<size_t>(4 * b) * 3u;
                float p = static_cast<float>(pg[0]);
                if (tid % 3 == 1) p = static_cast<float>(pg[1]);
                else if (tid % 3 == 2) p = static_cast<float>(pg[2]);
                b_angle = p * freq;
            }
            const float bc = sycl::native::cos(b_angle);
            const float bs = sycl::native::sin(b_angle);
            bf16* c_dst = compressed_k + static_cast<size_t>(niq_phys_b4(ptable, b)) * 128u;
            c_dst[d0] = bf16(n0 * bc - n1 * bs);
            c_dst[d1] = bf16(n1 * bc + n0 * bs);
            c_dst[d2] = bf16(n2);
            c_dst[d3] = bf16(n3);
        }
    }
};

// 8 compressed blocks per 128-thread WG (16-lane subgroups), matching Aila fast block scores.
struct NiqQsaBlockScoresPrefill {
    const bf16* q;
    const bf16* compressed_k;
    float* scores;
    const int32_t* ptable;
    int start_pos;
    int score_stride;
    int groups_per_row;

    [[sycl::reqd_sub_group_size(16)]]void operator()(sycl::nd_item<1> it) const {
        auto q_slm_h = sycl::ext::oneapi::group_local_memory_for_overwrite<float[4 * 128]>(it.get_group());
        float* q_slm = *q_slm_h;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int group_id = static_cast<int>(it.get_group(0));
        const int row = group_id / groups_per_row;
        const int g0 = group_id % groups_per_row;
        const int num_complete_blocks = (start_pos + row + 1) >> 2;
        if (g0 * 8 >= num_complete_blocks) return;
        for (int i = lid; i < 4 * 128; i += 128) q_slm[i] = static_cast<float>(q[static_cast<size_t>(row) * 512 + i]);
        sycl::group_barrier(it.get_group());
        auto sg = it.get_sub_group();
        for (int g = g0; g * 8 < num_complete_blocks; g += groups_per_row) {
            const int b = g * 8 + lid / 16;
            if (b < num_complete_blocks) {
                const int lane = lid % 16;
                const int d0 = lane * 8;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                const bf16* kp = compressed_k + static_cast<size_t>(niq_phys_b4(ptable, b)) * 128 + d0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float kl = static_cast<float>(kp[j]);
                    const int d = d0 + j;
                    p0 += q_slm[d] * kl;
                    p1 += q_slm[128 + d] * kl;
                    p2 += q_slm[256 + d] * kl;
                    p3 += q_slm[384 + d] * kl;
                }
                const float dot0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                const float dot1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                const float dot2 = sycl::reduce_over_group(sg, p2, sycl::plus<float>());
                const float dot3 = sycl::reduce_over_group(sg, p3, sycl::plus<float>());
                if (lane == 0) {
                    scores[static_cast<size_t>(row) * score_stride + b] =
                        (sycl::max(0.0f, dot0) + sycl::max(0.0f, dot1) + sycl::max(0.0f, dot2) + sycl::max(0.0f, dot3)) * 0.08838834764831845f;
                }
            }
        }
    }
};

// Exact-count top-K block selection by 16-bit score keys per query row (256 threads/WG).
struct NiqQsaSelectTopKPrefill {
    const float* scores;
    int32_t* active_blocks;
    int start_pos;
    int count;
    int score_stride;
    int ab_stride;
    int block_topk;

    void operator()(sycl::nd_item<1> it) const {
        auto meta_h = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[4]>(it.get_group());
        uint32_t* meta = *meta_h;
        auto sel_h = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[1024]>(it.get_group());
        uint32_t* sel = *sel_h;
        auto cnt_h = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(it.get_group());
        uint32_t* cnt_gt = *cnt_h;
        auto cne_h = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(it.get_group());
        uint32_t* cnt_eq = *cne_h;
        auto offg_h = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(it.get_group());
        uint32_t* off_gt = *offg_h;
        auto offe_h = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(it.get_group());
        uint32_t* off_eq = *offe_h;

        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (row >= count) return;
        const int num_blocks = (start_pos + row + 1) >> 2;
        const int need = num_blocks < block_topk ? num_blocks : block_topk;
        if (need <= 0) return;
        const size_t srow = static_cast<size_t>(row) * score_stride;

        uint32_t lo = 0u, hi = 65535u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1u) >> 1;
            uint32_t c = 0u;
            for (int b = tid; b < num_blocks; b += 256) {
                if ((ord_float_key(scores[srow + b]) >> 16) >= mid) ++c;
            }
            const uint32_t cnt = sycl::reduce_over_group(it.get_group(), c, sycl::plus<uint32_t>());
            if (cnt >= static_cast<uint32_t>(need)) lo = mid;
            else hi = mid - 1u;
        }

        const int chunk = (num_blocks + 255) >> 8;
        const int c0 = tid * chunk;
        const int c1 = (c0 + chunk) < num_blocks ? (c0 + chunk) : num_blocks;
        uint32_t g = 0u, e = 0u;
        for (int b = c0; b < c1; ++b) {
            const uint32_t k = ord_float_key(scores[srow + b]) >> 16;
            if (k > lo) ++g;
            else if (k == lo) ++e;
        }
        cnt_gt[tid] = g;
        cnt_eq[tid] = e;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
            uint32_t ag = 0u, ae = 0u;
            for (int t = 0; t < 256; ++t) {
                off_gt[t] = ag;
                off_eq[t] = ae;
                ag += cnt_gt[t];
                ae += cnt_eq[t];
            }
            meta[0] = ag;
        }
        sycl::group_barrier(it.get_group());
        const uint32_t total_gt = meta[0];
        const uint32_t rem = static_cast<uint32_t>(need) - total_gt;
        uint32_t pos_gt = off_gt[tid];
        uint32_t pos_eq = off_eq[tid];
        for (int b = c0; b < c1; ++b) {
            const uint32_t k = ord_float_key(scores[srow + b]) >> 16;
            if (k > lo) {
                sel[pos_gt++] = static_cast<uint32_t>(b);
            } else if (k == lo) {
                if (pos_eq < rem) sel[total_gt + pos_eq] = static_cast<uint32_t>(b);
                ++pos_eq;
            }
        }
        sycl::group_barrier(it.get_group());
        for (int i = tid; i < need; i += 256) {
            active_blocks[static_cast<size_t>(row) * ab_stride + i] = static_cast<int32_t>(sel[i]);
        }
    }
};

// Unpacks B expert weight slabs of nested block-256 NF4 into BF16 [B, N, K].
// Each thread handles 64 weights (32 packed bytes) sharing one 64-group scale.
struct NiqNf4UnpackSlot {
    const uint8_t* packed;
    const uint8_t* codes;
    const float* nabs;
    const float* qmap;
    float offset;
    int pad;
};

struct NiqDequantNf4Nested {
    const NiqNf4UnpackSlot* slots;
    int B;
    int N;
    int K;
    bf16* out;

    void operator()(sycl::nd_item<1> it) const {
        const int seg_per_row = K >> 3;
        const int tid = static_cast<int>(it.get_global_linear_id());
        if (tid >= B * N * seg_per_row) return;
        const int seg = tid % seg_per_row;
        const int tmp = tid / seg_per_row;
        const int row = tmp % N;
        const int b = tmp / N;
        const int cg = seg >> 3;
        const int sub8 = seg & 7;

        const NiqNf4UnpackSlot& sl = slots[b];
        const size_t scale_idx_local = static_cast<size_t>(row) * static_cast<size_t>(K >> 6) + static_cast<size_t>(cg);
        const uint8_t code = sl.codes[scale_idx_local];
        const float na = sl.nabs[scale_idx_local >> 8];
        const float scale = sl.qmap[code] * na + sl.offset;

        const uint8_t* pb = sl.packed + static_cast<size_t>(row) * static_cast<size_t>(K >> 1) + static_cast<size_t>(seg) * 4;
        const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(pb);
        constexpr float kNf4[16] = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };
        bf16 vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t byte = static_cast<uint8_t>((packed4 >> (8 * j)) & 0xFFu);
            vals[2 * j] = bf16(kNf4[byte >> 4] * scale);
            vals[2 * j + 1] = bf16(kNf4[byte & 0x0F] * scale);
        }
        bf16* dst = out + (static_cast<size_t>(b) * N + row) * K + static_cast<size_t>(seg) * 8;
        *reinterpret_cast<sycl::vec<bf16, 8>*>(dst) = sycl::vec<bf16, 8>(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]);
    }
};

// SwiGLU on gate_up rows [tokens, 2*I]: out[t,i] = silu(gu[t,2I+i]) * gu[t,2I+I+i].
struct NiqSwiglu {
    const bf16* gu;
    bf16* out;
    int total_out;
    int I;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= total_out) return;
        const int r = i / I;
        const int c = i % I;
        const size_t base = static_cast<size_t>(r) * 2 * I + c;
        out[i] = bf16(silu_f(static_cast<float>(gu[base])) * static_cast<float>(gu[base + I]));
    }
};

// Ordered top-k reduction from compact per-assignment down rows (F32).
// row_map[t*top_k + k] is compact row for (t, k) or -1. weights is [tokens*top_k].
struct NiqMoeGatherReduce {
    const bf16* down;
    const int* row_map;
    const float* weights;
    bf16* out;
    int tokens;
    int top_k;
    int hidden;
    int sg_stride;
    const bf16* shared_out;
    const bf16* shared_gate;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        const int total = tokens * hidden;
        if (i >= total) return;
        const int t = i / hidden;
        const int d = i % hidden;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int idx = t * top_k + k;
            const int r = row_map[idx];
            if (r >= 0) acc += weights[idx] * static_cast<float>(down[static_cast<size_t>(r) * hidden + d]);
        }
        if (shared_out) {
            const float gate = 1.0f / (1.0f + sycl::native::exp(-static_cast<float>(shared_gate[t * sg_stride])));
            out[i] = bf16(static_cast<float>(bf16(acc)) + gate * static_cast<float>(shared_out[i]));
        } else {
            out[i] = bf16(acc);
        }
    }
};


// Broadcasts per-token embed [rows, 2048] into all 4 streams of H [rows, 8192].
struct NiqEmbedToH {
    const bf16* src;
    bf16* dst;
    int total;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= total) return;
        const int r = i >> 13;
        const int c = i & 8191;
        dst[i] = src[r * 2048 + (c & 2047)];
    }
};

// HC prefill down GEMM epilogue: raw [rows, 512] -> act [rows, 256], inj [rows, 4].
struct NiqHcDownEpilogue {
    const bf16* raw;
    bf16* act;
    float* inj;
    int rows;
    int with_inject;

    void operator()(sycl::nd_item<1> it) const {
        const int gid = static_cast<int>(it.get_global_linear_id());
        if (gid < rows * 256) {
            const int r = gid >> 8;
            const int d = gid & 255;
            const float v = static_cast<float>(raw[r * 512 + d]) * 0.25f;
            act[gid] = bf16(silu_f(v));
        }
        if (with_inject != 0 && inj != nullptr && gid < rows * 4) {
            const int r = gid >> 2;
            const int d = gid & 3;
            const float v = static_cast<float>(raw[r * 512 + 256 + d]) * 0.25f;
            inj[gid] = 2.0f / (1.0f + sycl::native::exp(-v));
        }
    }
};

struct NiqGatherRowsBf16 {
    const bf16* src;
    const int* row_ids;
    bf16* dst;
    int total;
    int K;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= total) return;
        const int r = i / K;
        const int c = i % K;
        const int src_r = row_ids[r];
        if (src_r >= 0) dst[i] = src[src_r * K + c];
        else dst[i] = bf16(0.0f);
    }
};

struct NiqPleGateValue {
    const bf16* K;
    const bf16* Q;
    const bf16* V;
    bf16* GV;
    int total_pairs;
    int groups;
    int hidden;
    float inv_sqrt_d;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int pair = static_cast<int>(it.get_group(0));
        if (pair >= total_pairs) return;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int r = pair / groups;
        const size_t kq_base = static_cast<size_t>(pair) * hidden;
        float dot = 0.0f;
        for (int d = lid; d < hidden; d += 16) {
            dot += static_cast<float>(K[kq_base + d]) * static_cast<float>(Q[kq_base + d]);
        }
        const float dot_total = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<float>());
        const float s = dot_total * inv_sqrt_d;
        const float g = (s >= 0.0f ? 1.0f : -1.0f) * sycl::sqrt(sycl::max(sycl::fabs(s), 1e-6f));
        const float gate = 1.0f / (1.0f + sycl::native::exp(-g));
        const size_t v_base = static_cast<size_t>(r) * hidden;
        for (int d = lid; d < hidden; d += 16) {
            GV[kq_base + d] = bf16(gate * static_cast<float>(V[v_base + d]));
        }
    }
};
} // namespace niq

namespace niq {
struct NiqQsaPrefillPrepare {
    const bf16* full_qkv;
    const bf16* q_norm;
    const bf16* k_norm;
    bf16* q_out;
    bf16* gate_out;
    bf16* k_cache;
    bf16* v_cache;
    const int32_t* ctrl;
    const int* pos3;
    const int32_t* ptable;
    int count;
    int num_heads_q;
    int num_heads_kv;
    int head_dim;
    int rotary_dim;
    int max_seq_len;
    int in_stride;
    float theta;
    float eps;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int total_heads = num_heads_q + num_heads_kv;
        const int gid = static_cast<int>(it.get_group(0));
        const int r = gid / total_heads;
        const int head = gid - r * total_heads;
        if (r >= count) return;
        const int start_pos = ctrl[0];
        const int rope_delta = ctrl[3];
        const int lid = static_cast<int>(it.get_local_id(0));
        const int half_rot = rotary_dim >> 1;
        const float pos_f = static_cast<float>(start_pos + r + rope_delta);
        const float neg_log2 = -sycl::native::log2(theta) / static_cast<float>(rotary_dim);
        float pos_t = pos_f, pos_h = pos_f, pos_w = pos_f;
        if (pos3 != nullptr) {
            const int* p3 = pos3 + static_cast<size_t>(start_pos + r) * 3u;
            pos_t = static_cast<float>(p3[0]);
            pos_h = static_cast<float>(p3[1]);
            pos_w = static_cast<float>(p3[2]);
        }
        auto ang_at = [&](int d) -> float {
            const float f = sycl::exp2(static_cast<float>(2 * d) * neg_log2);
            float pv = pos_t;
            if (d % 3 == 1) pv = pos_h;
            else if (d % 3 == 2) pv = pos_w;
            return pv * f;
        };
        const bf16* row_qkv = full_qkv + static_cast<size_t>(r) * in_stride;

        if (head < num_heads_q) {
            const bf16* in = row_qkv + static_cast<size_t>(head) * head_dim * 2;
            float ss = 0.0f;
            for (int d = lid; d < head_dim; d += 16) {
                const float qv = static_cast<float>(in[d]);
                gate_out[(static_cast<size_t>(r) * num_heads_q + head) * head_dim + d] = in[head_dim + d];
                ss += qv * qv;
            }
            const float inv_rms = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / static_cast<float>(head_dim) + eps);
            bf16* q_dst = q_out + (static_cast<size_t>(r) * num_heads_q + head) * head_dim;
            for (int d = lid; d < half_rot; d += 16) {
                const float v0 = static_cast<float>(bf16(static_cast<float>(in[d]) * inv_rms * static_cast<float>(q_norm[d])));
                const float v1 = static_cast<float>(bf16(static_cast<float>(in[d + half_rot]) * inv_rms * static_cast<float>(q_norm[d + half_rot])));
                const float angle = ang_at(d);
                const float c = sycl::native::cos(angle);
                const float s = sycl::native::sin(angle);
                q_dst[d] = bf16(v0 * c - v1 * s);
                q_dst[d + half_rot] = bf16(v1 * c + v0 * s);
            }
            for (int d = rotary_dim + lid; d < head_dim; d += 16) {
                q_dst[d] = bf16(static_cast<float>(in[d]) * inv_rms * static_cast<float>(q_norm[d]));
            }
            return;
        }
        const int kv_h = head - num_heads_q;
        if (kv_h >= num_heads_kv) return;
        const size_t q_packed_dim = static_cast<size_t>(num_heads_q) * head_dim * 2;
        const size_t kv_dim = static_cast<size_t>(num_heads_kv) * head_dim;
        const bf16* k_in = row_qkv + q_packed_dim + static_cast<size_t>(kv_h) * head_dim;
        const bf16* v_in = row_qkv + q_packed_dim + kv_dim + static_cast<size_t>(kv_h) * head_dim;
        const size_t phys_t = static_cast<size_t>(niq_phys_t(ptable, start_pos + r));
        const size_t base = (static_cast<size_t>(kv_h) * static_cast<size_t>(max_seq_len) + phys_t) * head_dim;
        float ss = 0.0f;
        for (int d = lid; d < head_dim; d += 16) {
            const float kv = static_cast<float>(k_in[d]);
            v_cache[base + d] = v_in[d];
            ss += kv * kv;
        }
        const float inv_rms = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / static_cast<float>(head_dim) + eps);
        for (int d = lid; d < half_rot; d += 16) {
            const float v0 = static_cast<float>(bf16(static_cast<float>(k_in[d]) * inv_rms * static_cast<float>(k_norm[d])));
            const float v1 = static_cast<float>(bf16(static_cast<float>(k_in[d + half_rot]) * inv_rms * static_cast<float>(k_norm[d + half_rot])));
            const float angle = ang_at(d);
            const float c = sycl::native::cos(angle);
            const float s = sycl::native::sin(angle);
            k_cache[base + d] = bf16(v0 * c - v1 * s);
            k_cache[base + d + half_rot] = bf16(v1 * c + v0 * s);
        }
        for (int d = rotary_dim + lid; d < head_dim; d += 16) {
            k_cache[base + d] = bf16(static_cast<float>(k_in[d]) * inv_rms * static_cast<float>(k_norm[d]));
        }
    }
};

struct NiqInt6Slot {
    const uint8_t* packed;
    const bf16* scales;
};

struct NiqInt6MoeDesc {
    NiqInt6Slot gu;
    NiqInt6Slot dn;
};

inline uint32_t load_w24_i6(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
}

struct NiqDequantInt6 {
    const NiqInt6Slot* slots;
    int B;
    int N;
    int K;
    bf16* out;

    void operator()(sycl::nd_item<1> it) const {
        const int seg_per_row = K >> 3;
        const int tid = static_cast<int>(it.get_global_linear_id());
        if (tid >= B * N * seg_per_row) return;
        const int seg = tid % seg_per_row;
        const int tmp = tid / seg_per_row;
        const int row = tmp % N;
        const int b = tmp / N;
        const int cg = seg >> 3;

        const NiqInt6Slot& sl = slots[b];
        const float scale = static_cast<float>(
            sl.scales[static_cast<size_t>(row) * static_cast<size_t>(K >> 6) + static_cast<size_t>(cg)]);
        const uint8_t* pb = sl.packed + static_cast<size_t>(row) * static_cast<size_t>((K * 3) >> 2) + static_cast<size_t>(seg) * 6;
        const uint32_t ws[2] = {load_w24_i6(pb), load_w24_i6(pb + 3)};
        bf16 vals[8];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = (ws[half] >> (6 * j)) & 63u;
                vals[half * 4 + j] = bf16((static_cast<float>(u) - 32.0f) * scale);
            }
        }
        bf16* dst = out + (static_cast<size_t>(b) * N + row) * K + static_cast<size_t>(seg) * 8;
        *reinterpret_cast<sycl::vec<bf16, 8>*>(dst) =
            sycl::vec<bf16, 8>(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]);
    }
};

inline float dot_i6_u32x3(const uint8_t* packed_row, const bf16* scales, const bf16* x, int k_dim, int lane) {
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

struct NiqMoeGuInt6 {
    const NiqInt6MoeDesc* descs;
    const int* slot_map;
    const int* moe_ids;
    const bf16* x;
    bf16* h;
    int top_k;
    int inter;
    int hidden;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lane = lid & 15;
        const int pair_id = static_cast<int>(it.get_group(0)) * 4 + (lid >> 4);
        if (pair_id >= top_k * inter) return;
        const int t = pair_id / inter;
        const int c = pair_id % inter;
        const int exp_id = moe_ids[t];
        const int gslot = exp_id >= 0 ? slot_map[exp_id] : -1;
        if (gslot < 0) return;

        const NiqInt6Slot& slot = descs[gslot].gu;
        const size_t row_bytes = static_cast<size_t>((hidden * 3) >> 2);
        const float gval = dot_i6_u32x3(slot.packed + static_cast<size_t>(c) * row_bytes,
                                        slot.scales + static_cast<size_t>(c) * (hidden >> 6), x, hidden, lane);
        const int cu = c + inter;
        const float uval = dot_i6_u32x3(slot.packed + static_cast<size_t>(cu) * row_bytes,
                                        slot.scales + static_cast<size_t>(cu) * (hidden >> 6), x, hidden, lane);
        const float gv = sycl::reduce_over_group(sg, gval, sycl::plus<float>());
        const float uv = sycl::reduce_over_group(sg, uval, sycl::plus<float>());
        if (lane == 0) {
            h[static_cast<size_t>(t) * inter + c] = bf16(silu_f(gv) * uv);
        }
    }
};

struct NiqMoeDownInt6 {
    const NiqInt6MoeDesc* descs;
    const int* slot_map;
    const int* moe_ids;
    const bf16* h;
    float* down_acc;
    int top_k;
    int hidden;
    int inter;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lane = lid & 15;
        const int out_id = static_cast<int>(it.get_group(0)) * 4 + (lid >> 4);
        if (out_id >= top_k * hidden) return;
        const int t = out_id / hidden;
        const int c = out_id % hidden;
        const int exp_id = moe_ids[t];
        const int gslot = exp_id >= 0 ? slot_map[exp_id] : -1;
        if (gslot < 0) return;

        const NiqInt6Slot& slot = descs[gslot].dn;
        const size_t row_bytes = static_cast<size_t>((inter * 3) >> 2);
        const float acc = dot_i6_u32x3(slot.packed + static_cast<size_t>(c) * row_bytes,
                                       slot.scales + static_cast<size_t>(c) * (inter >> 6), h + static_cast<size_t>(t) * inter, inter, lane);
        const float total = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) {
            down_acc[static_cast<size_t>(t) * hidden + c] = total;
        }
    }
};

}

namespace niq {
struct NiqVisGemmBiasAct {
    const bf16* A;
    const bf16* W;
    const bf16* bias;
    const bf16* res;
    bf16* C;
    int M;
    int N;
    int K;
    int mode;

    void operator()(sycl::nd_item<1> it) const {
        auto ah = sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group());
        auto bh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group());
        float* as = *ah;
        float* bs = *bh;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int grid_n = (N + 31) >> 5;
        const int gid = static_cast<int>(it.get_group(0));
        const int mt = gid / grid_n;
        const int nt = gid - mt * grid_n;
        const int m0 = mt * 32;
        const int n0 = nt * 32;
        if (m0 >= M || n0 >= N) return;

        const int ty = lid >> 4;
        const int tx = lid & 15;
        const int r0 = ty * 2, r1 = ty * 2 + 1;
        const int c0 = tx * 2, c1 = tx * 2 + 1;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        const int nkt = (K + 31) >> 5;
        for (int kt = 0; kt < nkt; ++kt) {
            for (int idx = lid; idx < 1024; idx += 256) {
                const int r = idx >> 5;
                const int k = idx & 31;
                const int gm = m0 + r, gk = kt * 32 + k;
                as[idx] = (gm < M && gk < K) ? static_cast<float>(A[static_cast<size_t>(gm) * K + gk]) : 0.0f;
            }
            for (int idx = lid; idx < 1024; idx += 256) {
                const int k = idx >> 5;
                const int c = idx & 31;
                const int gn = n0 + c, gk = kt * 32 + k;
                bs[idx] = (gn < N && gk < K) ? static_cast<float>(W[static_cast<size_t>(gn) * K + gk]) : 0.0f;
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int kk = 0; kk < 32; ++kk) {
                const float a0 = as[r0 * 32 + kk], a1 = as[r1 * 32 + kk];
                const float b0 = bs[kk * 32 + c0], b1 = bs[kk * 32 + c1];
                a00 += a0 * b0; a01 += a0 * b1;
                a10 += a1 * b0; a11 += a1 * b1;
            }
            sycl::group_barrier(it.get_group());
        }

        auto store_one = [&](int rr, int cc, float v) {
            const int gm = m0 + rr, gn = n0 + cc;
            if (gm >= M || gn >= N) return;
            if (bias != nullptr) v += static_cast<float>(bias[gn]);
            if (mode == 1) {
                v = 0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            } else if (mode == 2) {
                v = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865475f));
            }
            if (res != nullptr) v += static_cast<float>(res[static_cast<size_t>(gm) * N + gn]);
            C[static_cast<size_t>(gm) * N + gn] = bf16(v);
        };
        store_one(r0, c0, a00);
        store_one(r0, c1, a01);
        store_one(r1, c0, a10);
        store_one(r1, c1, a11);
    }
};

struct NiqVisLayerNorm {
    const bf16* x;
    const bf16* w;
    const bf16* b;
    bf16* out;
    int rows;
    int dim;
    float eps;

    void operator()(sycl::nd_item<1> it) const {
        auto rh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[66]>(it.get_group());
        float* red = *rh;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        if (row >= rows) return;
        const bf16* xr = x + static_cast<size_t>(row) * dim;
        float s = 0.0f;
        for (int d = tid; d < dim; d += 64) s += static_cast<float>(xr[d]);
        red[tid] = s;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
            float t = 0.0f;
            for (int i = 0; i < 64; ++i) t += red[i];
            red[64] = t / static_cast<float>(dim);
        }
        sycl::group_barrier(it.get_group());
        const float mean = red[64];
        float v = 0.0f;
        for (int d = tid; d < dim; d += 64) {
            const float diff = static_cast<float>(xr[d]) - mean;
            v += diff * diff;
        }
        red[tid] = v;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
            float t = 0.0f;
            for (int i = 0; i < 64; ++i) t += red[i];
            red[65] = 1.0f / sycl::sqrt(t / static_cast<float>(dim) + eps);
        }
        sycl::group_barrier(it.get_group());
        const float inv_std = red[65];
        bf16* dst = out + static_cast<size_t>(row) * dim;
        for (int d = tid; d < dim; d += 64) {
            const float val = (static_cast<float>(xr[d]) - mean) * inv_std * static_cast<float>(w[d]) + static_cast<float>(b[d]);
            dst[d] = bf16(val);
        }
    }
};

struct NiqVisAddPosEmbed {
    bf16* x;
    const bf16* pos;
    const int* idx;
    const float* w;
    int rows;
    int dim;

    void operator()(sycl::nd_item<1> it) const {
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (row >= rows) return;
        const size_t ib = static_cast<size_t>(row) * 4u;
        const size_t p0 = static_cast<size_t>(idx[ib + 0]) * dim;
        const size_t p1 = static_cast<size_t>(idx[ib + 1]) * dim;
        const size_t p2 = static_cast<size_t>(idx[ib + 2]) * dim;
        const size_t p3 = static_cast<size_t>(idx[ib + 3]) * dim;
        const float w0 = w[ib + 0], w1 = w[ib + 1], w2 = w[ib + 2], w3 = w[ib + 3];
        for (int d = tid; d < dim; d += 64) {
            const float acc = ((static_cast<float>(pos[p0 + d]) * w0 + static_cast<float>(pos[p1 + d]) * w1)
                               + static_cast<float>(pos[p2 + d]) * w2)
                              + static_cast<float>(pos[p3 + d]) * w3;
            x[static_cast<size_t>(row) * dim + d] = bf16(static_cast<float>(x[static_cast<size_t>(row) * dim + d]) + acc);
        }
    }
};

struct NiqVisQkvBiasRope {
    const bf16* in;
    const bf16* bias;
    const int* pos_hw;
    bf16* out;
    int P;
    int dim;
    int head_dim;
    float theta;

    void operator()(sycl::nd_item<1> it) const {
        const int total = P * 2 * dim;
        const int id = static_cast<int>(it.get_global_linear_id());
        if (id >= total) return;
        const int r = id / (2 * dim);
        const int local = id - r * 2 * dim;
        const int stride = 3 * dim;
        if (local >= dim) {
            const int vc = 2 * dim + (local - dim);
            const size_t off = static_cast<size_t>(r) * stride + vc;
            out[off] = bf16(static_cast<float>(in[off]) + static_cast<float>(bias[vc]));
            return;
        }
        const int half_head = head_dim >> 1;
        const int spatial = half_head >> 1;
        const int num_heads = dim / head_dim;
        const int j = local % half_head;
        const int hp = local / half_head;
        const int q_part = hp / num_heads;
        const int h_idx = hp - q_part * num_heads;
        const int col0 = q_part * dim + h_idx * head_dim + j;
        const int col1 = col0 + half_head;
        const size_t off0 = static_cast<size_t>(r) * stride + col0;
        const size_t off1 = static_cast<size_t>(r) * stride + col1;
        const float x0 = static_cast<float>(in[off0]) + static_cast<float>(bias[col0]);
        const float x1 = static_cast<float>(in[off1]) + static_cast<float>(bias[col1]);
        const int hpos = pos_hw[r * 2];
        const int wpos = pos_hw[r * 2 + 1];
        const int f_idx = (j < spatial) ? j : (j - spatial);
        const float posv = (j < spatial) ? static_cast<float>(hpos) : static_cast<float>(wpos);
        const float freq = sycl::exp2(-sycl::native::log2(theta) * (static_cast<float>(2 * f_idx) / static_cast<float>(2 * spatial)));
        const float angle = posv * freq;
        const float c = sycl::native::cos(angle);
        const float sn = sycl::native::sin(angle);
        out[off0] = bf16(x0 * c - x1 * sn);
        out[off1] = bf16(x1 * c + x0 * sn);
    }
};

struct NiqVisSdpa {
    const bf16* qkv;
    bf16* out;
    int P;
    int dim;
    int num_heads;
    float scale;
    int head_dim;

    [[sycl::reqd_sub_group_size(8)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int WG = 256;
        constexpr int BK = 32;
        constexpr int QROWS = 32;
        constexpr int HD_MAX = 72;
        auto kh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[BK * HD_MAX]>(it.get_group());
        auto vh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[BK * HD_MAX]>(it.get_group());
        auto sh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[QROWS * BK]>(it.get_group());
        auto mh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[QROWS]>(it.get_group());
        auto lh = sycl::ext::oneapi::group_local_memory_for_overwrite<float[QROWS]>(it.get_group());
        float* k_sl = *kh;
        float* v_sl = *vh;
        float* sc_sl = *sh;
        float* meta_m = *mh;
        float* meta_l = *lh;

        const int gid = static_cast<int>(it.get_group(0));
        const int h = gid % num_heads;
        const int qb = gid / num_heads;
        const int q0 = qb * QROWS;
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sg_id = lid >> 3;
        const int lane = lid & 7;
        const int row = q0 + sg_id;
        const int hd = head_dim;
        const int stride = 3 * dim;
        auto sg = it.get_sub_group();

        float q_reg[9];
        float o_reg[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int d = lane * 9 + i;
            if (row < P && d < hd) {
                q_reg[i] = static_cast<float>(qkv[static_cast<size_t>(row) * stride + static_cast<size_t>(h) * hd + d]);
            } else {
                q_reg[i] = 0.0f;
            }
            o_reg[i] = 0.0f;
        }
        if (lane == 0) {
            meta_m[sg_id] = -1e30f;
            meta_l[sg_id] = 0.0f;
        }

        for (int t0 = 0; t0 < P; t0 += BK) {
            sycl::group_barrier(it.get_group());
            for (int kk = 0; kk < BK; ++kk) {
                const int gt = t0 + kk;
                const size_t base = static_cast<size_t>(gt) * stride + static_cast<size_t>(dim) + static_cast<size_t>(h) * hd;
                for (int d = lid; d < hd; d += WG) {
                    k_sl[kk * HD_MAX + d] = (gt < P) ? static_cast<float>(qkv[base + d]) : 0.0f;
                    v_sl[kk * HD_MAX + d] = (gt < P) ? static_cast<float>(qkv[base + dim + d]) : 0.0f;
                }
            }
            sycl::group_barrier(it.get_group());

            const int srow = sg_id * BK;
            for (int kj = 0; kj < BK; ++kj) {
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    const int d = lane * 9 + i;
                    if (d < hd) acc += q_reg[i] * k_sl[kj * HD_MAX + d];
                }
                const float s = sycl::reduce_over_group(sg, acc, sycl::plus<float>()) * scale;
                if (lane == 0) sc_sl[srow + kj] = (t0 + kj < P) ? s : -1e30f;
            }
            sycl::group_barrier(it.get_group());

            float m_tile = -1e30f;
#pragma unroll
            for (int t = 0; t < BK / 8; ++t) {
                const float sv = sc_sl[srow + lane + t * 8];
                if (sv > m_tile) m_tile = sv;
            }
            const float m_max = sycl::reduce_over_group(sg, m_tile, sycl::maximum<float>());
            const float m_old = meta_m[sg_id];
            const float m_new = m_max > m_old ? m_max : m_old;
            float l_loc = 0.0f;
#pragma unroll
            for (int t = 0; t < BK / 8; ++t) {
                const int kj = lane + t * 8;
                const float p = (t0 + kj < P) ? sycl::exp(sc_sl[srow + kj] - m_new) : 0.0f;
                sc_sl[srow + kj] = p;
                l_loc += p;
            }
            const float l_sum = sycl::reduce_over_group(sg, l_loc, sycl::plus<float>());
            const float alpha = sycl::exp(m_old - m_new);
            if (lane == 0) {
                meta_l[sg_id] = meta_l[sg_id] * alpha + l_sum;
                meta_m[sg_id] = m_new;
            }
            sycl::group_barrier(it.get_group());

#pragma unroll
            for (int i = 0; i < 9; ++i) o_reg[i] *= alpha;
            for (int kj = 0; kj < BK; ++kj) {
                const float pj = sc_sl[srow + kj];
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    const int d = lane * 9 + i;
                    if (d < hd) o_reg[i] += pj * v_sl[kj * HD_MAX + d];
                }
            }
        }

        const float l_final = meta_l[sg_id];
        const float inv_l = l_final > 0.0f ? 1.0f / l_final : 0.0f;
        if (row < P) {
            bf16* dst = out + static_cast<size_t>(row) * dim + static_cast<size_t>(h) * hd;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int d = lane * 9 + i;
                if (d < hd) dst[d] = bf16(o_reg[i] * inv_l);
            }
        }
    }
};
} // namespace niq
