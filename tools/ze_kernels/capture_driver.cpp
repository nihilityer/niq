// Build-time kernel capture driver. Runs on A770 with LD_PRELOAD=l0_capture.so.
#include <aurex/aurex.hpp>
#include "internal/kernel_registry.hpp"
#include "niq_kernels.hpp"
#include "niq_decode_kernels.hpp"
#include "niq_paged_kernels.hpp"
#include "niq_paged_esimd.hpp"

#include <level_zero/ze_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define ZE_OK(x) do { ze_result_t _r = (x); if (_r != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "L0 fail line %d: 0x%x\n", __LINE__, (unsigned)_r); std::exit(1); } } while (0)

struct Arena {
    ze_context_handle_t ctx_h = nullptr;
    ze_device_handle_t dev_h = nullptr;
    sycl::queue* q = nullptr;
    std::vector<uint8_t*> chunks;
    size_t cur = 0;
    size_t off = 0;
    size_t chunk_bytes = size_t(2) << 30;

    void init(ze_context_handle_t c, ze_device_handle_t d, sycl::queue* qq) {
        ctx_h = c; dev_h = d; q = qq;
        add_chunk();
    }
    void add_chunk() {
        ze_device_mem_alloc_desc_t ad{};
        ad.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        void* p = nullptr;
        ze_result_t r = zeMemAllocDevice(ctx_h, &ad, chunk_bytes, 256, dev_h, &p);
        if (r != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "chunk alloc fail 0x%x\n", (unsigned)r); std::exit(1); }
        chunks.push_back(static_cast<uint8_t*>(p));
        q->memset(p, 0, chunk_bytes).wait();
    }
    void reset() {
        cur = 0; off = 0;
        for (auto c : chunks) q->memset(c, 0, chunk_bytes).wait();
    }
    void* alloc(size_t bytes) {
        bytes = (bytes + 255u) & ~size_t(255u);
        while (off + bytes > chunk_bytes) {
            ++cur;
            off = 0;
            if (cur >= chunks.size()) add_chunk();
        }
        void* p = chunks[cur] + off;
        off += bytes;
        return p;
    }
};

} // namespace

int main(int argc, char** argv) {
    using namespace aurex;
    using namespace aurex::detail;
    using namespace niq;
    using bf16_t = aurex::bf16;
    using TV = aurex::TensorView;
    const char* out_dir = argc > 1 ? argv[1] : "/tmp/niq_kcap";
    aurex::Context ctx;
    ctx.sync_all();

    Arena ar;
    ar.init(ctx.ze_context(), ctx.ze_device(), &ctx.sycl_queue());

    void* host_out_raw = nullptr;
    ze_host_mem_alloc_desc_t had{};
    had.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    ZE_OK(zeMemAllocHost(ctx.ze_context(), &had, 65536, 256, &host_out_raw));
    std::memset(host_out_raw, 0, 65536);
    int32_t* host_out = static_cast<int32_t*>(host_out_raw);

    aurex::GraphControl* ctrl = nullptr;
    ze_device_mem_alloc_desc_t ddesc{};
    ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ZE_OK(zeMemAllocShared(ctx.ze_context(), &ddesc, &had, 64 * 16, 64, ctx.ze_device(), reinterpret_cast<void**>(&ctrl)));
    for (int i = 0; i < 16; ++i) {
        ctrl[i] = aurex::GraphControl{};
        ctrl[i].step = 120 + i;
        ctrl[i].seq_len = 121 + i;
        ctrl[i].alpha = 1.0f;
        ctrl[i].eps = 1e-5f;
    }

    auto bf = [&](size_t n) { return static_cast<aurex::bf16*>(ar.alloc(n * sizeof(aurex::bf16))); };
    auto f32 = [&](size_t n) { return static_cast<float*>(ar.alloc(n * sizeof(float))); };
    auto i32 = [&](size_t n) { return static_cast<int32_t*>(ar.alloc(n * sizeof(int32_t))); };
    auto u8 = [&](size_t n) { return static_cast<uint8_t*>(ar.alloc(n)); };
    auto tv2 = [](void* p, int r, int c, aurex::DType dt) { return aurex::TensorView::make_2d(p, r, c, dt); };
    auto tv1 = [](void* p, int n, aurex::DType dt) { return aurex::TensorView::make_1d(p, n, dt); };

    auto new_cl = [&]() {
        ze_command_list_handle_t cl = nullptr;
        ze_command_list_desc_t ld{};
        ld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        ld.commandQueueGroupOrdinal = ctx.compute_ordinal();
        ld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
        ZE_OK(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &ld, &cl));
        return cl;
    };
    auto run_cl = [&](ze_command_list_handle_t cl) {
        ZE_OK(zeCommandListClose(cl));
        ctx.execute_command_list(cl, true);
        ze_command_list_handle_t next = new_cl();
        ZE_OK(zeCommandListDestroy(cl));
        ar.reset();
        return next;
    };
    auto bar = [](ze_command_list_handle_t cl) { ZE_OK(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr)); };

    ze_command_list_handle_t cl = new_cl();

    // GEMV BF16 + embedding lookup.
    for (int rows : {1, 2, 3, 4}) {
        bf16_t* x = bf(rows * 2048);
        bf16_t* y = bf(rows * 8192);
        detail::append_gemv_bf16_l0(ctx, cl, tv2(bf(8192 * 2048), 8192, 2048, DType::BF16), tv2(x, rows, 2048, DType::BF16), tv2(y, rows, 8192, DType::BF16));
        detail::append_gemv_bf16_l0(ctx, cl, tv2(bf(2048 * 4096), 2048, 4096, DType::BF16), tv2(x, rows, 4096, DType::BF16), tv2(y, rows, 2048, DType::BF16));
        bar(cl);
    }
    detail::append_embedding_lookup_bf16_l0(ctx, cl, tv2(bf(248320 * 2048), 248320, 2048, DType::BF16), tv1(i32(4), 4, DType::I32), tv1(bf(2048), 2048, DType::BF16));
    bar(cl);

    // GEMM BF16 NT & NN variants (include cab4 family).
    for (int M : {64, 128, 256, 1024}) {
        TV A = tv2(bf(M * 2048), M, 2048, DType::BF16);
        TV C = tv2(bf(M * 8192), M, 8192, DType::BF16);
        detail::append_gemm_bf16_nt_l0(ctx, cl, A, tv2(bf(8192 * 2048), 8192, 2048, DType::BF16), C, EpilogueKind::None);
        bar(cl);
        detail::append_gemm_bf16_l0(ctx, cl, A, TV::make_2d(bf(8192 * 2048), 2048, 8192, DType::BF16), C, EpilogueKind::None, nullptr, nullptr);
        bar(cl);
    }

    // HC decode & prefill norms.
    for (int rows : {1, 2, 3, 4}) {
        bf16_t* H = bf(rows * 8192);
        bf16_t* N = bf(rows * 8192);
        detail::append_hc_inject_add_grouped_rms_norm_bf16_l0(ctx, cl, H, bf(rows * 2048), f32(rows * 4), f32(8192), N, 1e-6f, rows, 4, 2048, true);
        bar(cl);
        bf16_t* act = bf(rows * 256);
        float* inj = f32(rows * 4);
        detail::append_hc_decode_down_inject_bf16_l0(ctx, cl, N, bf(256 * 8192), bf(4 * 8192), act, inj, 256, 2048, 4, rows);
        bar(cl);
        detail::append_hc_decode_up_mix_bf16_l0(ctx, cl, act, bf(8192 * 256), N, bf(rows * 2048), 256, 2048, 4, rows);
        bar(cl);
    }

    // MoE decode NF4 nested.
    for (int rows : {1, 2, 3, 4}) {
        bf16_t* x = bf(rows * 2048);
        bf16_t* rs = bf(rows * 256);
        int* rids = i32(rows * 16);
        float* rw = f32(rows * 16);
        detail::append_moe_front_fused_bf16_l0(ctx, cl, bf(256 * 2048), bf(2048), x, rs, bf(rows), nullptr, 2048, 256, rows);
        bar(cl);
        detail::append_router_softmax_topk256_bf16_l0(ctx, cl, rs, rids, rw, rows, 8, true, rids + 8);
        bar(cl);
        MoeNf4NestedSlotDesc* slots = static_cast<MoeNf4NestedSlotDesc*>(ar.alloc(256 * sizeof(MoeNf4NestedSlotDesc)));
        std::vector<MoeNf4NestedSlotDesc> hslots(256);
        uint8_t* slot_base = static_cast<uint8_t*>(ar.alloc(size_t(256) * 1622016));
        for (int s = 0; s < 256; ++s) {
            hslots[s] = {};
            uint8_t* b = slot_base + size_t(s) * 1622016;
            hslots[s].gate_up_packed = b;
            hslots[s].down_packed = b + 1081344;
            hslots[s].gate_up_nested.codes = b + 1048576;
            hslots[s].gate_up_nested.nested_absmax = f32(128);
            hslots[s].gate_up_nested.nested_quant_map = f32(256);
            hslots[s].gate_up_nested.offset = 0.0f;
            hslots[s].gate_up_nested.blocksize = 256;
            hslots[s].down_nested.codes = b + 1081344 + 524288;
            hslots[s].down_nested.nested_absmax = f32(64);
            hslots[s].down_nested.nested_quant_map = f32(256);
            hslots[s].down_nested.offset = 0.0f;
            hslots[s].down_nested.blocksize = 256;
        }
        ctx.sycl_queue().memcpy(slots, hslots.data(), 256 * sizeof(MoeNf4NestedSlotDesc)).wait();
        int* layer_map = i32(256);
        std::vector<int32_t> hmap(256, 0);
        ctx.sycl_queue().memcpy(layer_map, hmap.data(), 256 * 4).wait();
        bf16_t* h = bf(16 * 512);
        float* dacc = f32(16 * 2048);
        detail::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(ctx, cl, slots, layer_map, rids, f32(256), x, h, rows, 8, 2048, 512, RoutedMoeMode::Slot);
        bar(cl);
        detail::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(ctx, cl, slots, layer_map, rids, f32(256), h, dacc, rows, 8, 512, 2048, RoutedMoeMode::Slot);
        bar(cl);
        detail::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(ctx, cl, slots, layer_map, rids, f32(256), x, h, rows, 8, 2048, 512, RoutedMoeMode::TileCachedL1L2);
        bar(cl);
        detail::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(ctx, cl, slots, layer_map, rids, f32(256), h, dacc, rows, 8, 512, 2048, RoutedMoeMode::TileCachedL1L2);
        bar(cl);
        detail::append_moe_ordered_accumulate_bf16_l0(ctx, cl, dacc, nullptr, nullptr, rw, bf(rows * 2048), bf(rows), bf(rows * 2048), 8, 2048);
        bar(cl);
    }
    cl = run_cl(cl);

    // GDN decode.
    detail::append_gdn_decode_esimd_bf16_l0(ctx, cl, bf(12352), bf(8192 * 4), f32(128), f32(32), bf(32), f32(32 * 128 * 128), f32(3 * 8192), bf(4096), 0, i32(32), 16, 32, 1e-6f, 0.08838835f, true, true, nullptr);
    bar(cl);
    cl = run_cl(cl);

    // QSA decode & sparse.
    {
        const int max_seq = 65536;
        const int block_topk = 512;
        const int score_stride = 16384;
        for (int rows : {1, 2, 4}) {
            bf16_t* fqkv = bf(rows * 9216);
            bf16_t* q = bf(rows * 4096);
            bf16_t* z = bf(rows * 4096);
            bf16_t* kc = bf(2 * max_seq * 256);
            bf16_t* vc = bf(2 * max_seq * 256);
            bf16_t* iqk = bf(rows * 640);
            bf16_t* ik = bf(max_seq * 128);
            bf16_t* ck = bf((max_seq / 4) * 128);
            bf16_t* iq = bf(rows * 512);
            detail::append_decode_prepare_qgkv_partial_ext_ctrl_l0(ctx, cl, fqkv, bf(256), bf(256), q, z, kc, vc, DType::BF16, nullptr, nullptr, nullptr, &ctrl[0], rows, 16, 2, 256, 64, max_seq, 10000000.0f, 1e-6f);
            detail::append_qsa_prepare_q_compress_k_ctrl_l0(ctx, cl, iqk, bf(128), bf(128), ik, ck, iq, &ctrl[0], rows, 10000000.0f, false);
            bar(cl);
            float* scores = f32(rows * score_stride);
            int* ab = i32(rows * (block_topk + 4));
            detail::append_qsa_score_and_select_blocks_ctrl_l0(ctx, cl, iq, ck, scores, ab, &ctrl[0], rows, score_stride, block_topk);
            bar(cl);
            float* partials = f32(rows * 16 * 64 * 272);
            detail::append_sdpa_decode_qsa_d256_ctrl_l0(ctx, cl, q, kc, vc, DType::BF16, nullptr, nullptr, z, bf(rows * 4096), partials, &ctrl[0], rows, 16, 2, max_seq, 64, block_topk, ab, block_topk + 4, 0.0625f);
            bar(cl);
            detail::append_sdpa_decode_qsa_d256_ctrl_l0(ctx, cl, q, kc, vc, DType::BF16, nullptr, nullptr, z, bf(rows * 4096), partials, &ctrl[0], rows, 16, 2, max_seq, 64, block_topk, nullptr, 0, 0.0625f);
            bar(cl);
        }
        detail::append_copy_row_by_ctrl_bf16_l0(ctx, cl, bf(256), bf(65536 * 256), &ctrl[0], 128, 1, 0);
        bar(cl);
        detail::append_argmax_bf16_l0(ctx, cl, tv2(bf(248320), 1, 248320, DType::BF16), tv1(i32(256), 256, DType::I32), tv1(i32(256), 256, DType::I32), tv1(i32(16), 16, DType::I32), host_out);
        bar(cl);
    }
    cl = run_cl(cl);

    // Grouped GEMM prefill L0 emitters.
    {
        const int E = 256;
        const int total = E * 128;
        int* offsets = i32(E + 1);
        std::vector<int32_t> hoff(E + 1, 0);
        for (int i = 0; i <= E; ++i) hoff[i] = i * 128;
        ctx.sycl_queue().memcpy(offsets, hoff.data(), hoff.size() * 4).wait();
        detail::append_grouped_gemm_bf16_l0(ctx, cl, tv2(bf(total * 2048), total, 2048, DType::BF16), TV::make_3d(bf(E * 1024 * 2048), E, 1024, 2048, DType::BF16), tv1(offsets, E + 1, DType::I32), tv2(bf(total * 1024), total, 1024, DType::BF16), true, nullptr);
        bar(cl);
        cl = run_cl(cl);
        detail::append_grouped_gemm_bf16_l0(ctx, cl, tv2(bf(total * 512), total, 512, DType::BF16), TV::make_3d(bf(E * 2048 * 512), E, 2048, 512, DType::BF16), tv1(offsets, E + 1, DType::I32), tv2(bf(total * 2048), total, 2048, DType::F32), true, nullptr);
        bar(cl);
        cl = run_cl(cl);
        const int E2 = 64;
        const int tot2 = E2 * 32;
        int* off2 = i32(E2 + 1);
        std::vector<int32_t> ho2(E2 + 1, 0);
        for (int i = 0; i <= E2; ++i) ho2[i] = i * 32;
        ctx.sycl_queue().memcpy(off2, ho2.data(), ho2.size() * 4).wait();
        detail::append_grouped_gemm_bf16_l0(ctx, cl, tv2(bf(tot2 * 2048), tot2, 2048, DType::BF16), TV::make_3d(bf(E2 * 1024 * 2048), E2, 1024, 2048, DType::BF16), tv1(off2, E2 + 1, DType::I32), tv2(bf(tot2 * 1024), tot2, 1024, DType::BF16), true, nullptr);
        bar(cl);
        cl = run_cl(cl);
    }

    // Custom niq kernels via SYCL so they are compiled into capture_driver binary.
    auto q = &ctx.sycl_queue();
    const int32_t* ctrl_i32 = reinterpret_cast<const int32_t*>(ctrl);
    int32_t* pt = i32(1024);
    q->memset(pt, 0, 4096).wait();
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(64), sycl::range<1>(64)), NiqEmbedLookup{bf(2048), i32(4), bf(2048), 2048});
    for (int count : {64, 8192}) {
        const int start_pos = 4096;
        bf16_t* qkvz = bf(size_t(count) * 12288);
        bf16_t* ab = bf(size_t(count) * 256);
        bf16_t* conv_w = bf(8192 * 4);
        float* hist = f32(3 * 8192);
        float* alog = f32(32);
        bf16_t* dtb = bf(32);
        float* prepared = f32(size_t(count) * 32 * 386);
        float* raw = f32(size_t(count) * 32 * 128);
        float* nw = f32(128);
        bf16_t* gout = bf(size_t(count) * 4096);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 16 * 16), sycl::range<1>(16)),
                        NiqGdnPrepare{qkvz, ab, conv_w, hist, alog, dtb, start_pos, count, 16, 32, 256, 1e-6f, prepared});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 32 * 16), sycl::range<1>(16)),
                        NiqGdnFinish{raw, qkvz + 8192, nw, count, 32, 12288, 1e-6f, 0.08838835f, gout});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(3 * 8192 / 64), sycl::range<1>(64)),
                        NiqBf16RowsToF32Ring{qkvz, hist, start_pos + count - 3, 3, 8192, 12288, 3});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 256 / 64), sycl::range<1>(64)),
                        NiqSiluDiv4{bf(count * 256), bf(count * 256), count * 256});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(((count * 4 + 63) / 64) * 64), sycl::range<1>(64)),
                        NiqTwoSigmoidDiv4{bf(count * 4), f32(count * 4), count * 4});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 2048 / 64), sycl::range<1>(64)),
                        NiqHcMixReduceSigmoid{bf(size_t(count) * 8192), bf(size_t(count) * 8192), bf(size_t(count) * 2048), count * 2048, 2048, 4});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(count) * 8192 / 64), sycl::range<1>(64)),
                        NiqPleConvPrefill{bf(size_t(count) * 8192), bf(size_t(count) * 8192), f32(9 * 8192), start_pos, count, 8192, bf(8192 * 4), nullptr, bf(size_t(count) * 8192)});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 512 / 64), sycl::range<1>(64)),
                        NiqSwiglu{bf(count * 1024), bf(count * 512), count * 512, 512});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(count) * 2048 / 64), sycl::range<1>(64)),
                        NiqMoeGatherReduce{bf(size_t(count) * 8 * 2048), i32(count * 8), f32(count * 8), bf(size_t(count) * 2048), count, 8, 2048, 1, bf(size_t(count) * 2048), bf(count)});

        bf16_t* iqk = bf(size_t(count) * 640);
        bf16_t* ikn = bf(128);
        bf16_t* qn = bf(128);
        bf16_t* ik = bf(65536 * 128);
        bf16_t* ck = bf(16384 * 128);
        bf16_t* iq = bf(size_t(count) * 512);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 32), sycl::range<1>(32)),
                        NiqQsaIndexerPrefill{iqk, qn, ikn, ik, ck, iq, ctrl_i32, pt, nullptr, count, 640, 10000000.0f});
        const int mb = (start_pos + count) >> 2;
        const int gpr = (mb + 7) / 8;
        float* sc = f32(size_t(count) * 16384);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(count) * gpr * 128), sycl::range<1>(128)),
                        NiqQsaBlockScoresPrefill{iq, ck, sc, pt, start_pos, 16384, gpr});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(count * 256), sycl::range<1>(256)),
                        NiqQsaSelectTopKPrefill{sc, i32(size_t(count) * 516), start_pos, count, 16384, 516, 512});
    }
    {
        const int band = 4;
        std::vector<NiqNf4UnpackSlot> hs(band);
        std::vector<uint8_t*> hp(band), hc(band);
        std::vector<float*> hn(band), hq(band);
        for (int b = 0; b < band; ++b) {
            hp[b] = u8(1048576); hc[b] = u8(32768); hn[b] = f32(128); hq[b] = f32(256);
            hs[b] = {hp[b], hc[b], hn[b], hq[b], 0.01f, 0};
        }
        NiqNf4UnpackSlot* d_slots = static_cast<NiqNf4UnpackSlot*>(ar.alloc(sizeof(NiqNf4UnpackSlot) * band));
        ctx.sycl_queue().memcpy(d_slots, hs.data(), sizeof(NiqNf4UnpackSlot) * band).wait();
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>((band * 1024 * 32 + 63) / 64 * 64), sycl::range<1>(64)),
                        NiqDequantNf4Nested{d_slots, band, 1024, 2048, bf(size_t(band)*1024*2048)});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>((band * 2048 * 8 + 63) / 64 * 64), sycl::range<1>(64)),
                        NiqDequantNf4Nested{d_slots, band, 2048, 512, bf(size_t(band)*2048*512)});
    }
    {
        const int rows = 128;
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(rows * 8192 / 64), sycl::range<1>(64)),
                        NiqEmbedToH{bf(rows * 2048), bf(rows * 8192), rows * 8192});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(rows * 256 / 64), sycl::range<1>(64)),
                        NiqHcDownEpilogue{bf(rows * 512), bf(rows * 256), f32(rows * 4), rows, 1});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(rows * 2048 / 64), sycl::range<1>(64)),
                        NiqGatherRowsBf16{bf(rows * 2048), i32(rows), bf(rows * 2048), rows * 2048, 2048});
        // QSA prefill SDPA and GDN chunk scan via public SYCL functions to instantiate them.
        aurex::sdpa_prefill_qsa_d256_bf16(ctx, bf(rows * 4096), bf(2 * 8192 * 256), bf(2 * 8192 * 256), DType::BF16, nullptr, nullptr, bf(rows * 4096), bf(rows * 4096), i32(rows * 516), 516, nullptr, rows, 16, 2, 8192, 0, 512, 0.0625f);
        aurex::gdn_chunk_scan_xmx_f32(ctx, tv1(f32(rows * 32 * 386), rows * 32 * 386, DType::F32), TV::make_3d(f32(32 * 128 * 128), 32, 128, 128, DType::F32), TV::make_3d(f32(rows * 32 * 128), rows, 32, 128, DType::F32), 32, rows);
    }
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(16 * 16), sycl::range<1>(16)), NiqPleGateValue{bf(16*2048), bf(16*2048), bf(4*2048), bf(16*2048), 16, 4, 2048, 0.022097087f});
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(64 * 18 * 16), sycl::range<1>(16)),
                    NiqQsaPrefillPrepare{bf(64*9216), bf(256), bf(256), bf(64*4096), bf(64*4096), bf(2*8192*256), bf(2*8192*256), ctrl_i32, nullptr, pt, 64, 16, 2, 256, 64, 8192, 9216, 10000000.0f, 1e-6f});
    q->wait();
    ctx.sync_all();

    ZE_OK(zeCommandListClose(cl));
    ctx.execute_command_list(cl, true);
    ZE_OK(zeCommandListDestroy(cl));

    using DumpFn = int(*)(const char*);
    DumpFn dump_fn = reinterpret_cast<DumpFn>(dlsym(RTLD_DEFAULT, "l0_capture_dump"));
    if (!dump_fn) { std::fprintf(stderr, "l0_capture_dump not found\n"); return 2; }
    const int nk = dump_fn(out_dir);
    std::printf("capture done kernels=%d\n", nk);
        {
        NiqInt6Slot* sd = static_cast<NiqInt6Slot*>(ar.alloc(sizeof(NiqInt6Slot) * 8));
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(64 * 64), sycl::range<1>(64)),
                        NiqDequantInt6{sd, 4, 1024, 2048, bf(4 * 1024 * 2048)});
    }

    {
        bf16_t* bp = bf(2 * 1024 * 1024);
        bf16_t* outb = bf(2 * 1024 * 1024);
        int* ip = i32(65536);
        float* fp = f32(65536);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 256), sycl::range<1>(256)),
                        NiqVisGemmBiasAct{bp, bp, bp, bp, outb, 16, 32, 32, 1});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 64), sycl::range<1>(64)),
                        NiqVisLayerNorm{bp, bp, bp, outb, 4, 1152, 1e-6f});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 64), sycl::range<1>(64)),
                        NiqVisAddPosEmbed{outb, bp, ip, fp, 4, 1152});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 64), sycl::range<1>(64)),
                        NiqVisQkvBiasRope{bp, bp, ip, outb, 4, 1152, 72, 10000.0f});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(16 * 256), sycl::range<1>(256)),
                        NiqVisSdpa{bp, outb, 4, 1152, 16, 0.11785f, 72});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 18 * 16), sycl::range<1>(16)),
                        NiqQsaPrefillPrepare{bp, bp, bp, outb, outb, outb, outb, ctrl_i32, nullptr, pt, 4, 16, 2, 256, 64, 4096, 9216, 10000000.0f, 1e-6f});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 32), sycl::range<1>(32)),
                        NiqQsaIndexerPrefill{bp, bp, bp, outb, outb, outb, ctrl_i32, pt, nullptr, 4, 640, 10000000.0f});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(64), sycl::range<1>(64)),
                        NiqQsaDecodeMapBlocks{nullptr, pt, ctrl_i32, i32(516), 512});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 64), sycl::range<1>(64)),
                        NiqQsaPrefillMapBuild{nullptr, pt, i32(4 * 516), i32(16), i32(4), 64, 4, 512, 516});
        uint8_t* xp1 = u8(8 * 1024 * 1024);
        uint8_t* xp2 = u8(8 * 1024 * 1024);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(64 * 64), sycl::range<1>(64)),
                        NiqKvPageXfer{xp1, xp2, pt, 0, 64, 6, 64, 256, 2, 4096, 0});
        q->wait();
    }

    // ESIMD paged kernels: instantiate symbols only (launched via Level Zero at runtime).
    if (false) {
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(256 * 64), sycl::range<1>(64)),
                        NiqMoeBatchGuInt6{nullptr, nullptr, nullptr, nullptr, nullptr, 8, 4, 512, 2048});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(256 * 64), sycl::range<1>(64)),
                        NiqMoeBatchDownInt6{nullptr, nullptr, nullptr, nullptr, nullptr, 8, 4, 2048, 512});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(128 * 256), sycl::range<1>(256)),
                        NiqArgmaxBf16Block{nullptr, nullptr, 248320, 128});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4 * 128), sycl::range<1>(128)),
                        NiqArgmaxBf16Reduce{nullptr, nullptr, nullptr, 128});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(32), sycl::range<1>(32)),
                        NiqQsaScoreHistPaged{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 512, 64});
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>(4), sycl::range<1>(4)),
                        NiqSdpaPreQsaPaged{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 516, 8, 16, 2, 4096, 0, 512, 0.0625f});
    }

return 0;
}
