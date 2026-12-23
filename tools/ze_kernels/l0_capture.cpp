// Build-time LD_PRELOAD interposer recording L0 kernel launches.
// Built with system g++ (no icpx runtime deps). Never linked into runtime inference.
#include <level_zero/ze_api.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using PFN_Create = ze_result_t(ZE_APICALL*)(ze_module_handle_t, const ze_kernel_desc_t*, ze_kernel_handle_t*);
using PFN_SetWG = ze_result_t(ZE_APICALL*)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t);
using PFN_SetArg = ze_result_t(ZE_APICALL*)(ze_kernel_handle_t, uint32_t, size_t, const void*);
using PFN_AppendLaunch = ze_result_t(ZE_APICALL*)(ze_command_list_handle_t, ze_kernel_handle_t,
                                                  const ze_group_count_t*, ze_event_handle_t,
                                                  uint32_t, ze_event_handle_t*);
using PFN_GetName = ze_result_t(ZE_APICALL*)(ze_kernel_handle_t, size_t*, char*);

struct Funcs {
    PFN_Create create = nullptr;
    PFN_SetWG set_wg = nullptr;
    PFN_SetArg set_arg = nullptr;
    PFN_AppendLaunch append_launch = nullptr;
    PFN_GetName get_name = nullptr;
};

struct KernelRec {
    ze_kernel_handle_t handle = nullptr;
    std::string name;
    uint32_t wg[3] = {0, 0, 0};
    std::map<uint32_t, size_t> arg_sizes;
    uint32_t launch_g[3] = {0, 0, 0};
    uint32_t launches = 0;
};

Funcs g_f;
std::mutex g_mu;
std::unordered_map<ze_kernel_handle_t, KernelRec> g_by_handle;
std::vector<std::string> g_order; // names in first-seen order
std::unordered_map<std::string, KernelRec> g_by_name; // latest config per name
bool g_init_done = false;

void ensure_init() {
    if (g_init_done) return;
    g_init_done = true;
    g_f.create = reinterpret_cast<PFN_Create>(dlsym(RTLD_NEXT, "zeKernelCreate"));
    g_f.set_wg = reinterpret_cast<PFN_SetWG>(dlsym(RTLD_NEXT, "zeKernelSetGroupSize"));
    g_f.set_arg = reinterpret_cast<PFN_SetArg>(dlsym(RTLD_NEXT, "zeKernelSetArgumentValue"));
    g_f.append_launch = reinterpret_cast<PFN_AppendLaunch>(dlsym(RTLD_NEXT, "zeCommandListAppendLaunchKernel"));
    g_f.get_name = reinterpret_cast<PFN_GetName>(dlsym(RTLD_NEXT, "zeKernelGetName"));
}

KernelRec& rec_for(ze_kernel_handle_t h) {
    auto it = g_by_handle.find(h);
    if (it != g_by_handle.end()) return it->second;
    KernelRec r;
    r.handle = h;
    if (g_f.get_name) {
        size_t sz = 0;
        if (g_f.get_name(h, &sz, nullptr) == ZE_RESULT_SUCCESS && sz > 0) {
            std::vector<char> buf(sz);
            if (g_f.get_name(h, &sz, buf.data()) == ZE_RESULT_SUCCESS) r.name.assign(buf.data());
        }
    }
    if (r.name.empty()) r.name = "unknown_" + std::to_string(reinterpret_cast<uintptr_t>(h));
    auto res = g_by_handle.emplace(h, std::move(r));
    return res.first->second;
}

} // namespace

extern "C" {

ze_result_t ZE_APICALL zeKernelCreate(ze_module_handle_t hModule,
                                      const ze_kernel_desc_t* pDesc,
                                      ze_kernel_handle_t* phKernel) {
    (void)hModule;
    ensure_init();
    ze_result_t r = g_f.create(hModule, pDesc, phKernel);
    if (r == ZE_RESULT_SUCCESS && phKernel && *phKernel && pDesc && pDesc->pKernelName) {
        std::lock_guard<std::mutex> lk(g_mu);
        KernelRec& rec = rec_for(*phKernel);
        if (rec.name.rfind("unknown_", 0) == 0) rec.name = pDesc->pKernelName;
    }
    return r;
}

ze_result_t ZE_APICALL zeKernelSetGroupSize(ze_kernel_handle_t hKernel,
                                            uint32_t groupSizeX, uint32_t groupSizeY,
                                            uint32_t groupSizeZ) {
    ensure_init();
    ze_result_t r = g_f.set_wg(hKernel, groupSizeX, groupSizeY, groupSizeZ);
    if (r == ZE_RESULT_SUCCESS) {
        std::lock_guard<std::mutex> lk(g_mu);
        KernelRec& rec = rec_for(hKernel);
        rec.wg[0] = groupSizeX;
        rec.wg[1] = groupSizeY;
        rec.wg[2] = groupSizeZ;
    }
    return r;
}

ze_result_t ZE_APICALL zeKernelSetArgumentValue(ze_kernel_handle_t hKernel,
                                                uint32_t argIndex, size_t argSize,
                                                const void* pArgValue) {
    ensure_init();
    ze_result_t r = g_f.set_arg(hKernel, argIndex, argSize, pArgValue);
    if (r == ZE_RESULT_SUCCESS) {
        std::lock_guard<std::mutex> lk(g_mu);
        KernelRec& rec = rec_for(hKernel);
        rec.arg_sizes[argIndex] = argSize;
    }
    return r;
}

ze_result_t ZE_APICALL zeCommandListAppendLaunchKernel(
    ze_command_list_handle_t hCommandList, ze_kernel_handle_t hKernel,
    const ze_group_count_t* pLaunchFuncArgs, ze_event_handle_t hSignalEvent,
    uint32_t numWaitEvents, ze_event_handle_t* phWaitEvents) {
    ensure_init();
    ze_result_t r = g_f.append_launch(hCommandList, hKernel, pLaunchFuncArgs, hSignalEvent,
                                      numWaitEvents, phWaitEvents);
    if (r == ZE_RESULT_SUCCESS && hKernel && pLaunchFuncArgs) {
        std::lock_guard<std::mutex> lk(g_mu);
        KernelRec& rec = rec_for(hKernel);
        rec.launch_g[0] = pLaunchFuncArgs->groupCountX;
        rec.launch_g[1] = pLaunchFuncArgs->groupCountY;
        rec.launch_g[2] = pLaunchFuncArgs->groupCountZ;
        ++rec.launches;
        auto it = g_by_name.find(rec.name);
        if (it == g_by_name.end()) {
            g_order.push_back(rec.name);
            g_by_name.emplace(rec.name, rec);
        } else {
            it->second = rec;
        }
    }
    return r;
}

int l0_capture_dump(const char* out_dir) {
    ensure_init();
    std::lock_guard<std::mutex> lk(g_mu);
    std::ofstream mf(std::string(out_dir) + "/observed_launches.json", std::ios::trunc);
    auto esc = [](const std::string& s) {
        std::string o;
        for (char c : s) {
            if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
            else o.push_back(c);
        }
        return o;
    };
    mf << "{\n  \"kernels\": [\n";
    bool first = true;
    size_t n = 0;
    for (const auto& name : g_order) {
        auto it = g_by_name.find(name);
        if (it == g_by_name.end()) continue;
        const KernelRec& k = it->second;
        uint32_t max_idx = 0;
        for (const auto& kv : k.arg_sizes) {
            if (kv.first + 1 > max_idx) max_idx = kv.first + 1;
        }
        if (k.arg_sizes.empty()) continue;
        std::vector<uint32_t> args(max_idx, 8);
        for (const auto& kv : k.arg_sizes) args[kv.first] = static_cast<uint32_t>(kv.second);

        if (!first) mf << ",\n";
        first = false;
        ++n;
        mf << "    {\"name\": \"" << esc(k.name) << "\", \"args\": [";
        for (size_t j = 0; j < args.size(); ++j) mf << args[j] << (j + 1 < args.size() ? "," : "");
        mf << "], \"wg\": [" << k.wg[0] << "," << k.wg[1] << "," << k.wg[2] << "], \"sample_g\": ["
           << k.launch_g[0] << "," << k.launch_g[1] << "," << k.launch_g[2] << "], \"launches\": "
           << k.launches << "}";
    }
    mf << "\n  ]\n}\n";
    mf.close();
    std::fprintf(stderr, "[l0_capture] wrote %zu launched kernel configs\n", n);
    return static_cast<int>(n);
}

} // extern "C"
