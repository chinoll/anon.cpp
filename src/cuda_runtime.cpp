#include "anon/cuda_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <tuple>

namespace anon {

namespace {

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string format_cuda_ver(int encoded) {
    if (encoded <= 0) return "none";
    int maj = encoded / 1000;
    int min = (encoded % 1000) / 10;
    return std::to_string(maj) + "." + std::to_string(min);
}

bool parse_version_triple(const std::string& raw, int& maj, int& min, int& pat) {
    maj = min = pat = 0;
    std::string s = to_lower_copy(raw);
    size_t pos = 0;
    while (pos < s.size() && !std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size()) return false;
    int parts[3] = {0, 0, 0};
    int idx = 0;
    while (pos < s.size() && idx < 3) {
        if (!std::isdigit(static_cast<unsigned char>(s[pos]))) break;
        int val = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            val = val * 10 + (s[pos] - '0');
            ++pos;
        }
        parts[idx++] = val;
        if (pos < s.size() && s[pos] == '.') ++pos;
        else break;
    }
    if (idx == 0) return false;
    maj = parts[0]; min = parts[1]; pat = parts[2];
    return true;
}

bool version_less(int a_maj, int a_min, int a_pat, int b_maj, int b_min, int b_pat) {
    return std::tie(a_maj, a_min, a_pat) < std::tie(b_maj, b_min, b_pat);
}

std::string probe_linux_nvidia_driver_version() {
    {
        std::ifstream ifs("/sys/module/nvidia/version");
        std::string line;
        if (ifs && std::getline(ifs, line)) {
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            if (!line.empty()) return line;
        }
    }
    {
        std::ifstream ifs("/proc/driver/nvidia/version");
        std::string line;
        if (ifs && std::getline(ifs, line)) {
            // e.g. "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.65.06  Release Build ..."
            for (size_t i = 0; i < line.size(); ++i) {
                if (std::isdigit(static_cast<unsigned char>(line[i]))) {
                    size_t j = i;
                    int dots = 0;
                    while (j < line.size() && (std::isdigit(static_cast<unsigned char>(line[j])) || line[j] == '.')) {
                        if (line[j] == '.') ++dots;
                        ++j;
                    }
                    if (dots >= 1 && j - i >= 5) {
                        std::string tok = line.substr(i, j - i);
                        int maj = 0, min = 0, pat = 0;
                        if (parse_version_triple(tok, maj, min, pat) && maj >= 300) {
                            return tok;
                        }
                    }
                    i = j;
                }
            }
        }
    }
    return "";
}

std::string format_hardware_target(const HardwareTarget& t) {
    std::ostringstream oss;
    bool first = true;
    auto sep = [&]() { if (!first) oss << ", "; first = false; };
    if (!t.arch.empty()) { sep(); oss << "arch=" << t.arch; }
    else if (t.sm_major > 0) {
        sep();
        oss << "arch=sm_" << t.sm_major << (t.sm_minor >= 0 ? t.sm_minor : 0);
    }
    if (!t.device_name.empty()) { sep(); oss << "device='" << t.device_name << "'"; }
    if (t.min_sm_count > 0) { sep(); oss << "min_sm_count=" << t.min_sm_count; }
    if (t.min_vram_gb > 0) { sep(); oss << "min_vram=" << t.min_vram_gb << "GiB"; }
    if (!t.min_cuda_version.empty()) { sep(); oss << "min_cuda=" << t.min_cuda_version; }
    if (!t.min_driver_version.empty()) { sep(); oss << "min_driver=" << t.min_driver_version; }
    return oss.str();
}

std::string format_actual_device(const GpuDeviceInfo& info) {
    std::ostringstream oss;
    oss << (info.name.empty() ? "Unknown" : info.name);
    if (info.sm_major > 0) {
        oss << " (sm_" << info.sm_major << info.sm_minor;
        if (info.sm_count > 0) oss << ", " << info.sm_count << " SMs";
        if (info.total_vram_bytes > 0) {
            oss << ", " << std::fixed << std::setprecision(1)
                << (static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0))
                << " GiB VRAM";
        }
        if (info.cuda_runtime_version > 0 || info.cuda_driver_version > 0) {
            oss << ", CUDA rt=" << format_cuda_ver(info.cuda_runtime_version)
                << "/drv=" << format_cuda_ver(info.cuda_driver_version);
        }
        if (!info.driver_version.empty()) {
            oss << ", driver=" << info.driver_version;
        }
        oss << ")";
    } else {
        oss << " (no CUDA SM detected";
        if (!info.driver_version.empty()) oss << ", driver=" << info.driver_version;
        oss << ")";
    }
    return oss.str();
}

} // namespace

bool parse_sm_arch(const std::string& arch_str, int& out_major, int& out_minor) {
    std::string s = to_lower_copy(arch_str);
    // Strip leading whitespace
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    s = s.substr(b, e - b);
    if (s.empty()) return false;

    if (s.rfind("compute_", 0) == 0) s = s.substr(8);
    else if (s.rfind("sm_", 0) == 0) s = s.substr(3);
    else if (s.rfind("sm", 0) == 0) s = s.substr(2);
    else if (s.rfind("cc", 0) == 0) s = s.substr(2);

    // Strip trailing architecture variant suffix such as 'a' / 'f' (e.g. sm_120a, sm_90a, sm_100f)
    while (!s.empty() && std::isalpha(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
    if (s.empty()) return false;

    size_t dot = s.find('.');
    if (dot != std::string::npos) {
        std::string maj = s.substr(0, dot);
        std::string min = s.substr(dot + 1);
        if (maj.empty() || min.empty()) return false;
        for (char c : maj) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        for (char c : min) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        out_major = std::stoi(maj);
        out_minor = std::stoi(min);
        return out_major > 0;
    }

    for (char c : s) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    if (s.size() < 2) return false;
    out_minor = s.back() - '0';
    out_major = std::stoi(s.substr(0, s.size() - 1));
    return out_major > 0;
}

HardwareCheckResult check_hardware_compatibility(
    const HardwareTarget& target,
    const GpuDeviceInfo& actual,
    const std::string& backend_name) {
    HardwareCheckResult res;
    if (target.empty()) return res;

    // 1. Architecture / SM compute capability check
    int target_maj = target.sm_major;
    int target_min = target.sm_minor;
    const std::string arch_lo = to_lower_copy(target.arch);
    const bool expects_cpu = (arch_lo == "cpu");

    if (target_maj <= 0 && !target.arch.empty() && !expects_cpu) {
        parse_sm_arch(target.arch, target_maj, target_min);
    }

    if (expects_cpu) {
        if (actual.sm_major > 0) {
            res.mismatches.push_back("backend optimized for CPU but loaded on GPU sm_" +
                                     std::to_string(actual.sm_major) + std::to_string(actual.sm_minor));
        }
    } else if (target_maj > 0) {
        if (actual.sm_major <= 0) {
            res.mismatches.push_back("no CUDA GPU detected (expected " +
                                     (!target.arch.empty()
                                          ? target.arch
                                          : ("sm_" + std::to_string(target_maj) +
                                             std::to_string(std::max(0, target_min)))) +
                                     ")");
        } else if (actual.sm_major != target_maj ||
                   (target_min >= 0 && actual.sm_minor != target_min)) {
            std::string exp_s = !target.arch.empty()
                ? target.arch
                : ("sm_" + std::to_string(target_maj) + std::to_string(std::max(0, target_min)));
            res.mismatches.push_back("compute capability sm_" +
                                     std::to_string(actual.sm_major) + std::to_string(actual.sm_minor) +
                                     " != target " + exp_s);
        }
    } else if (!target.arch.empty()) {
        // Non-CUDA arch tag (e.g. ROCm "gfx942", Metal, etc.): substring match against device name
        if (to_lower_copy(actual.name).find(arch_lo) == std::string::npos) {
            res.mismatches.push_back("device '" + actual.name + "' does not match target arch '" +
                                     target.arch + "'");
        }
    }

    // 2. Device model name check (case-insensitive substring match)
    if (!target.device_name.empty()) {
        if (to_lower_copy(actual.name).find(to_lower_copy(target.device_name)) == std::string::npos) {
            res.mismatches.push_back("device '" + actual.name + "' does not match target '" +
                                     target.device_name + "'");
        }
    }

    // 3. Minimum SM count check
    if (target.min_sm_count > 0 && actual.sm_count < target.min_sm_count) {
        res.mismatches.push_back("SM count " + std::to_string(actual.sm_count) +
                                 " < target " + std::to_string(target.min_sm_count));
    }

    // 4. Minimum VRAM check (allow 1 GiB tolerance for GiB vs GB marketing rounding, e.g. 31.36 GiB for 32 GB)
    if (target.min_vram_gb > 0) {
        double actual_gib = static_cast<double>(actual.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
        if (actual_gib + 1.0 < static_cast<double>(target.min_vram_gb)) {
            std::ostringstream vs;
            vs << std::fixed << std::setprecision(1) << actual_gib << " GiB VRAM < target "
               << target.min_vram_gb << " GiB";
            res.mismatches.push_back(vs.str());
        }
    }

    // 5. Minimum CUDA version check (checks both CUDA Runtime and CUDA Driver API support)
    if (!target.min_cuda_version.empty()) {
        int req_maj = 0, req_min = 0, req_pat = 0;
        if (parse_version_triple(target.min_cuda_version, req_maj, req_min, req_pat)) {
            if (actual.cuda_runtime_version <= 0 && actual.cuda_driver_version <= 0) {
                res.mismatches.push_back("no CUDA runtime/driver detected (requires CUDA >= " +
                                         target.min_cuda_version + ")");
            } else {
                if (actual.cuda_runtime_version > 0) {
                    int rt_maj = actual.cuda_runtime_version / 1000;
                    int rt_min = (actual.cuda_runtime_version % 1000) / 10;
                    if (version_less(rt_maj, rt_min, 0, req_maj, req_min, 0)) {
                        res.mismatches.push_back("CUDA runtime " + format_cuda_ver(actual.cuda_runtime_version) +
                                                 " < required " + target.min_cuda_version);
                    }
                }
                if (actual.cuda_driver_version > 0) {
                    int dv_maj = actual.cuda_driver_version / 1000;
                    int dv_min = (actual.cuda_driver_version % 1000) / 10;
                    if (version_less(dv_maj, dv_min, 0, req_maj, req_min, 0)) {
                        res.mismatches.push_back("CUDA driver API " + format_cuda_ver(actual.cuda_driver_version) +
                                                 " < required " + target.min_cuda_version);
                    }
                }
            }
        }
    }

    // 6. Minimum GPU driver version check (NVIDIA driver e.g. "570.0" or CUDA driver API e.g. "12.8")
    if (!target.min_driver_version.empty()) {
        int req_maj = 0, req_min = 0, req_pat = 0;
        if (parse_version_triple(target.min_driver_version, req_maj, req_min, req_pat)) {
            if (req_maj >= 100) {
                // Host NVIDIA driver version (e.g. 570.86 / 580.65.06)
                int act_maj = 0, act_min = 0, act_pat = 0;
                if (actual.driver_version.empty() ||
                    !parse_version_triple(actual.driver_version, act_maj, act_min, act_pat)) {
                    res.mismatches.push_back("GPU driver version unavailable (requires driver >= " +
                                             target.min_driver_version + ")");
                } else if (version_less(act_maj, act_min, act_pat, req_maj, req_min, req_pat)) {
                    res.mismatches.push_back("GPU driver " + actual.driver_version +
                                             " < required " + target.min_driver_version);
                }
            } else {
                // CUDA driver API version (e.g. "12.8" / "13.0")
                if (actual.cuda_driver_version <= 0) {
                    res.mismatches.push_back("CUDA driver API unavailable (requires >= " +
                                             target.min_driver_version + ")");
                } else {
                    int dv_maj = actual.cuda_driver_version / 1000;
                    int dv_min = (actual.cuda_driver_version % 1000) / 10;
                    if (version_less(dv_maj, dv_min, 0, req_maj, req_min, 0)) {
                        res.mismatches.push_back("CUDA driver API " + format_cuda_ver(actual.cuda_driver_version) +
                                                 " < required " + target.min_driver_version);
                    }
                }
            }
        }
    }

    if (!res.mismatches.empty()) {
        res.compatible = false;
        std::ostringstream oss;
        oss << "================================================================================\n"
            << "[anon][WARNING] Target hardware mismatch detected";
        if (!backend_name.empty()) oss << " for backend '" << backend_name << "'";
        if (actual.device_id >= 0) oss << " on device " << actual.device_id;
        oss << "!\n"
            << "  Optimized for : " << format_hardware_target(target) << "\n"
            << "  Running on    : " << format_actual_device(actual) << "\n"
            << "  Mismatches    : ";
        for (size_t i = 0; i < res.mismatches.size(); ++i) {
            if (i > 0) oss << "; ";
            oss << res.mismatches[i];
        }
        oss << "\n"
            << "  Impact        : Running a hardware-specialized backend on mismatched hardware\n"
            << "                  may cause SEVERE PERFORMANCE DEGRADATION or RUNTIME CRASHES\n"
            << "                  (illegal instruction / PTX / SMEM / VRAM incompatibility).\n"
            << "================================================================================\n";
        res.warning_message = oss.str();
    }
    return res;
}

HardwareCheckResult check_hardware_compatibility(
    const HardwareTarget& target,
    int device_id,
    const std::string& backend_name) {
    if (target.empty()) return {};
    GpuDeviceInfo actual;
    actual.device_id = device_id;
    try {
        actual = query_gpu_info(device_id);
    } catch (const std::exception& ex) {
        actual.name = std::string("Unavailable (") + ex.what() + ")";
    }
    return check_hardware_compatibility(target, actual, backend_name);
}

#ifdef ANON_ENABLE_CUDA

GpuDeviceInfo query_gpu_info(int device_id) {
    cudaDeviceProp prop{};
    ANON_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    int prev = 0;
    cudaGetDevice(&prev);
    ANON_CUDA_CHECK(cudaSetDevice(device_id));
    size_t free_b = 0, total_b = 0;
    ANON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (prev != device_id) cudaSetDevice(prev);

    int mem_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, device_id);
    int bus_bits = prop.memoryBusWidth;

    GpuDeviceInfo info;
    info.device_id = device_id;
    info.name = prop.name;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.total_vram_bytes = total_b;
    info.free_vram_bytes = free_b;
    info.l2_cache_bytes = static_cast<size_t>(prop.l2CacheSize);
    info.max_smem_per_sm = prop.sharedMemPerMultiprocessor;
    info.max_smem_per_block_optin = prop.sharedMemPerBlockOptin;
    info.regs_per_sm = prop.regsPerMultiprocessor;
    info.theoretical_bw_gbps = (mem_clk_khz > 0 && bus_bits > 0)
        ? (2.0 * static_cast<double>(mem_clk_khz) * 1e3 * (bus_bits / 8.0) / 1e9)
        : 0.0;
    int rt_ver = 0, drv_ver = 0;
    if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess) info.cuda_runtime_version = rt_ver;
    if (cudaDriverGetVersion(&drv_ver) == cudaSuccess) info.cuda_driver_version = drv_ver;
    info.driver_version = probe_linux_nvidia_driver_version();
    return info;
}

void set_cuda_device(int device_id) {
    ANON_CUDA_CHECK(cudaSetDevice(device_id));
}

std::pair<size_t, size_t> query_vram_free_total() {
    size_t free_b = 0, total_b = 0;
    ANON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return {free_b, total_b};
}

void DeviceBuffer::allocate(size_t nbytes) {
    free();
    if (nbytes == 0) return;
    ANON_CUDA_CHECK(cudaMalloc(&ptr_, nbytes));
    bytes_ = nbytes;
}

void DeviceBuffer::free() {
    if (ptr_) {
        cudaFree(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
    }
}

void DeviceBuffer::zero_async(cudaStream_t stream) {
    if (ptr_ && bytes_ > 0) {
        ANON_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
    }
}

void PinnedBuffer::allocate(size_t nbytes) {
    free();
    if (nbytes == 0) return;
    ANON_CUDA_CHECK(cudaMallocHost(&ptr_, nbytes));
    bytes_ = nbytes;
}

void PinnedBuffer::free() {
    if (ptr_) {
        cudaFreeHost(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
    }
}

void ScratchArena::reserve(size_t total_bytes) {
    buf_.allocate(total_bytes);
    cursor_ = 0;
    peak_ = 0;
}

void OneShotMetadataDMA::allocate(size_t total_bytes) {
    cap_ = (total_bytes + 255) & ~size_t(255);
    h_buf_.allocate(cap_);
    d_buf_.allocate(cap_);
    pack_cursor_ = 0;
}

void OneShotMetadataDMA::flush_async(cudaStream_t stream, size_t explicit_bytes) {
    size_t n = explicit_bytes ? explicit_bytes : pack_cursor_;
    if (n > 0) {
        ANON_CUDA_CHECK(cudaMemcpyAsync(d_buf_.data(), h_buf_.data(), n, cudaMemcpyHostToDevice, stream));
    }
}

void BucketedGraphCache::configure_buckets(int max_batch, const std::vector<int>& custom) {
    buckets_.clear();
    if (!custom.empty()) {
        for (int b : custom) {
            if (b > 0 && b <= max_batch) buckets_.push_back(b);
        }
    } else {
        for (int b : {1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048}) {
            if (b < max_batch) buckets_.push_back(b);
        }
    }
    if (buckets_.empty() || buckets_.back() != max_batch) buckets_.push_back(max_batch);
    std::sort(buckets_.begin(), buckets_.end());
    buckets_.erase(std::unique(buckets_.begin(), buckets_.end()), buckets_.end());
}

int BucketedGraphCache::select_bucket(int active_batch) const {
    for (int b : buckets_) {
        if (active_batch <= b) return b;
    }
    return buckets_.empty() ? active_batch : buckets_.back();
}

bool BucketedGraphCache::has(int bucket_key) const {
    return execs_.find(bucket_key) != execs_.end();
}

void BucketedGraphCache::capture(int bucket_key, cudaStream_t stream,
                                 const std::function<void()>& record_fn) {
    auto it = execs_.find(bucket_key);
    if (it != execs_.end()) {
        cudaGraphExecDestroy(it->second);
        execs_.erase(it);
    }
    cudaGraph_t graph = nullptr;
    ANON_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        record_fn();
    } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
    }
    ANON_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    ANON_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    cudaGraphDestroy(graph);
    execs_[bucket_key] = exec;
}

void BucketedGraphCache::launch(int bucket_key, cudaStream_t stream) const {
    auto it = execs_.find(bucket_key);
    if (it == execs_.end()) {
        throw std::runtime_error("BucketedGraphCache: missing graph for bucket " + std::to_string(bucket_key));
    }
    ANON_CUDA_CHECK(cudaGraphLaunch(it->second, stream));
}

void BucketedGraphCache::clear() {
    for (auto& kv : execs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    execs_.clear();
}

L2PinResult configure_l2_persistence(
    cudaStream_t stream, void* hot_base_ptr, size_t hot_bytes,
    int device_id, float max_l2_fraction) {
    L2PinResult res;
    if (!hot_base_ptr || hot_bytes == 0) return res;

    cudaDeviceProp prop{};
    ANON_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    // Only enable on SM80+ cards with large L2 (>= 24 MiB) to avoid thrashing small-L2 GPUs
    if (prop.major < 8 || prop.l2CacheSize < 24 * 1024 * 1024 || prop.persistingL2CacheMaxSize == 0) {
        return res;
    }

    size_t max_budget = static_cast<size_t>(static_cast<double>(prop.l2CacheSize) * max_l2_fraction);
    size_t persist_bytes = std::min({hot_bytes, max_budget, static_cast<size_t>(prop.persistingL2CacheMaxSize)});
    if (persist_bytes == 0) return res;

    ANON_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes));

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = hot_base_ptr;
    attr.accessPolicyWindow.num_bytes = std::min(hot_bytes, static_cast<size_t>(prop.accessPolicyMaxWindowSize));
    attr.accessPolicyWindow.hitRatio = std::min(1.0f, static_cast<float>(persist_bytes) /
                                                      static_cast<float>(attr.accessPolicyWindow.num_bytes));
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    ANON_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));

    res.enabled = true;
    res.pinned_bytes = persist_bytes;
    res.hit_ratio = attr.accessPolicyWindow.hitRatio;
    return res;
}

void reset_l2_persistence(cudaStream_t stream) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaCtxResetPersistingL2Cache();
}

void CuBlasLtPlanCache::init(size_t workspace_bytes) {
    destroy();
    INFER_CUBLAS_CHECK(cublasLtCreate(&handle_));
    workspace_.allocate(workspace_bytes);
}

void CuBlasLtPlanCache::destroy() {
    cache_.clear();
    workspace_.free();
    if (handle_) {
        cublasLtDestroy(handle_);
        handle_ = nullptr;
    }
}

const cublasLtMatmulAlgo_t& CuBlasLtPlanCache::get_or_tune(
    const GemmPlanKey& key,
    cublasLtMatmulDesc_t op_desc,
    cublasLtMatrixLayout_t a_desc,
    cublasLtMatrixLayout_t b_desc,
    cublasLtMatrixLayout_t c_desc,
    cublasLtMatrixLayout_t d_desc,
    const void* sample_a,
    const void* sample_b,
    const void* sample_c,
    void* sample_d,
    const void* alpha,
    const void* beta,
    cudaStream_t stream,
    int max_candidates,
    int tune_iters) {
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    cublasLtMatmulPreference_t pref = nullptr;
    INFER_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws_bytes = workspace_.bytes();
    INFER_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    std::vector<cublasLtMatmulHeuristicResult_t> results(static_cast<size_t>(max_candidates));
    int returned = 0;
    INFER_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        handle_, op_desc, a_desc, b_desc, c_desc, d_desc, pref,
        max_candidates, results.data(), &returned));
    cublasLtMatmulPreferenceDestroy(pref);

    if (returned <= 0) {
        throw std::runtime_error("CuBlasLtPlanCache: no valid heuristic algorithm found");
    }

    // If sample buffers provided & >1 candidate, benchmark each to defeat heuristic #0 suboptimality
    int best_idx = 0;
    if (returned > 1 && sample_a && sample_b && sample_d && tune_iters > 0) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        ANON_CUDA_CHECK(cudaEventCreate(&ev0));
        ANON_CUDA_CHECK(cudaEventCreate(&ev1));
        float best_ms = std::numeric_limits<float>::max();

        for (int i = 0; i < returned; ++i) {
            if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
            // Warmup 1 call
            cublasStatus_t st = cublasLtMatmul(
                handle_, op_desc, alpha, sample_a, a_desc, sample_b, b_desc,
                beta, sample_c ? sample_c : sample_d, c_desc, sample_d, d_desc,
                &results[i].algo, workspace_.data(), ws_bytes, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;

            ANON_CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int r = 0; r < tune_iters; ++r) {
                cublasLtMatmul(
                    handle_, op_desc, alpha, sample_a, a_desc, sample_b, b_desc,
                    beta, sample_c ? sample_c : sample_d, c_desc, sample_d, d_desc,
                    &results[i].algo, workspace_.data(), ws_bytes, stream);
            }
            ANON_CUDA_CHECK(cudaEventRecord(ev1, stream));
            ANON_CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            ANON_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    auto inserted = cache_.emplace(key, results[best_idx].algo);
    return inserted.first->second;
}

void CudaEventProfiler::begin_stage(const std::string& name, cudaStream_t stream) {
    Span sp;
    sp.name = name;
    ANON_CUDA_CHECK(cudaEventCreate(&sp.start));
    ANON_CUDA_CHECK(cudaEventCreate(&sp.stop));
    ANON_CUDA_CHECK(cudaEventRecord(sp.start, stream));
    spans_.push_back(std::move(sp));
}

void CudaEventProfiler::end_stage(cudaStream_t stream) {
    if (spans_.empty()) return;
    ANON_CUDA_CHECK(cudaEventRecord(spans_.back().stop, stream));
}

std::vector<CudaEventProfiler::StageTime> CudaEventProfiler::collect_and_reset() {
    std::vector<StageTime> out;
    if (spans_.empty()) return out;
    ANON_CUDA_CHECK(cudaEventSynchronize(spans_.back().stop));
    out.reserve(spans_.size());
    for (const auto& sp : spans_) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, sp.start, sp.stop);
        out.push_back({sp.name, ms});
    }
    clear();
    return out;
}

void CudaEventProfiler::clear() {
    for (auto& sp : spans_) {
        if (sp.start) cudaEventDestroy(sp.start);
        if (sp.stop) cudaEventDestroy(sp.stop);
    }
    spans_.clear();
}

#else // CPU-only build stubs

GpuDeviceInfo query_gpu_info(int device_id) {
    GpuDeviceInfo info;
    info.device_id = device_id;
    info.name = "CPU-Stub";
    info.driver_version = probe_linux_nvidia_driver_version();
    return info;
}

void set_cuda_device(int /*device_id*/) {}
std::pair<size_t, size_t> query_vram_free_total() { return {0, 0}; }

#endif

} // namespace anon
