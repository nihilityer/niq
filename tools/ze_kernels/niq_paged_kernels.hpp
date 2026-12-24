#pragma once
// Paged-KV block mapping and pool/staging transfer kernels (plain SYCL).

#include "niq_kernels.hpp"

#include <cstdint>
#include <sycl/sycl.hpp>

namespace niq {

struct NiqQsaDecodeMapBlocks {
    const int32_t* ab_log;
    const int32_t* ptable;
    const int32_t* ctrl;
    int32_t* ab_phys;
    int block_topk;

    void operator()(sycl::nd_item<1> it) const {
        const int tid = static_cast<int>(it.get_local_id(0));
        const int vis_len = ctrl[1];
        const int n_complete = vis_len >> 2;
        const int tail = vis_len & 3;
        const int sel = n_complete < block_topk ? n_complete : block_topk;
        for (int i = tid; i < sel; i += 64) {
            const int lb = ab_log != nullptr ? ab_log[i] : i;
            ab_phys[i] = niq_phys_b4(ptable, lb);
        }
        for (int j = tid; j < tail; j += 64) {
            ab_phys[sel + j] = niq_phys_t(ptable, (n_complete << 2) + j);
        }
    }
};

struct NiqQsaPrefillMapBuild {
    const int32_t* ab_log;
    const int32_t* ptable;
    int32_t* ab_phys;
    int32_t* valid_counts;
    int32_t* tail_phys_base;
    int start_pos;
    int count;
    int block_topk;
    int ab_stride;

    void operator()(sycl::nd_item<1> it) const {
        const int row = static_cast<int>(it.get_group(0));
        if (row >= count) return;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int visible = start_pos + row + 1;
        const int n_complete = visible >> 2;
        const int tail_len = visible & 3;
        const int n_sel = n_complete < block_topk ? n_complete : block_topk;
        int32_t* out = ab_phys + static_cast<size_t>(row) * ab_stride;
        const int32_t* in = ab_log != nullptr ? ab_log + static_cast<size_t>(row) * ab_stride : nullptr;
        for (int j = tid; j < n_sel; j += 64) {
            const int lb = in != nullptr ? in[j] : j;
            out[j] = niq_phys_b4(ptable, lb);
        }
        if (tid == 0) {
            valid_counts[row * 2 + 0] = n_sel;
            valid_counts[row * 2 + 1] = tail_len;
            tail_phys_base[row] = niq_phys_t(ptable, n_complete << 2);
        }
    }
};

struct NiqKvPageXfer {
    uint8_t* ext;
    uint8_t* pool;
    const int32_t* ptable;
    int start_unit;
    int count_units;
    int shift;
    int units_per_page;
    int head_dim;
    int kv_heads;
    int pool_units;
    int dir;

    void operator()(sycl::nd_item<1> it) const {
        const long gid = static_cast<long>(it.get_global_linear_id());
        const int words_per_unit = head_dim >> 1;
        const int vecs_per_unit = words_per_unit >> 2;
        const long total = static_cast<long>(kv_heads) * count_units * vecs_per_unit;
        if (gid >= total) return;
        const int h = static_cast<int>(gid / (count_units * vecs_per_unit));
        const int rem = static_cast<int>(gid % (count_units * vecs_per_unit));
        const int local_u = rem / vecs_per_unit;
        const int v = rem % vecs_per_unit;
        const int logical_u = start_unit + local_u;
        const int phys_u = ptable[logical_u >> shift] * units_per_page + (logical_u & (units_per_page - 1));
        const size_t ext_off = (static_cast<size_t>(h) * count_units + local_u) * words_per_unit + v * 4;
        const size_t pool_off = (static_cast<size_t>(h) * pool_units + phys_u) * words_per_unit + v * 4;
        auto* ext32 = reinterpret_cast<uint32_t*>(ext);
        auto* pool32 = reinterpret_cast<uint32_t*>(pool);
        if (dir == 0) {
            sycl::vec<uint32_t, 4> val;
            for (int k = 0; k < 4; ++k) val[k] = pool32[pool_off + k];
            for (int k = 0; k < 4; ++k) ext32[ext_off + k] = val[k];
        } else {
            for (int k = 0; k < 4; ++k) pool32[pool_off + k] = ext32[ext_off + k];
        }
    }
};

} // namespace niq
