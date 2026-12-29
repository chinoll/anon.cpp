#pragma once

#include "anon/backend.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef ANON_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cublasLt.h>
#endif

namespace anon {

// ============================================================================
// Generic CUDA Runtime Infrastructure (Zero model-specific logic!)
// Compiles cleanly in both CUDA mode (-DANON_ENABLE_CUDA) and CPU-only mode.
// ============================================================================

struct GpuDeviceInfo {
    int device_id = -1;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
    size_t l2_cache_bytes = 0;
    size_t max_smem_per_sm = 0;
    size_t max_smem_per_block_optin = 0;
    int regs_per_sm = 0;
    double theoretical_bw_gbps = 0.0;
    int cuda_runtime_version = 0; // Encoded as major*1000 + minor*10 (e.g. 13020 = CUDA 13.2)
    int cuda_driver_version = 0;  // Encoded as major*1000 + minor*10 from cudaDriverGetVersion
    std::string driver_version;   // Host NVIDIA driver version string (e.g. "580.65.06")
};

struct HardwareCheckResult {
    bool compatible = true;
    std::string warning_message;
    std::vector<std::string> mismatches;
};

GpuDeviceInfo query_gpu_info(int device_id);
void set_cuda_device(int device_id);
std::pair<size_t, size_t> query_vram_free_total();

// Parse CUDA SM architecture strings such as "sm_120a", "sm_90", "SM89", "compute_100a", "12.0".
bool parse_sm_arch(const std::string& arch_str, int& out_major, int& out_minor);

// Compare a backend's declared HardwareTarget against an actual GpuDeviceInfo (pure, testable).
HardwareCheckResult check_hardware_compatibility(
    const HardwareTarget& target,
    const GpuDeviceInfo& actual,
    const std::string& backend_name = "");

// Probe `device_id` and compare against a backend's declared HardwareTarget.
HardwareCheckResult check_hardware_compatibility(
    const HardwareTarget& target,
    int device_id,
    const std::string& backend_name = "");

#ifdef ANON_ENABLE_CUDA

#define ANON_CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        char _buf[512]; \
        std::snprintf(_buf, sizeof(_buf), "CUDA error %s (%d) at %s:%d", \
                      cudaGetErrorString(_err), (int)_err, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

#define INFER_CUBLAS_CHECK(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        char _buf[256]; \
        std::snprintf(_buf, sizeof(_buf), "cuBLASLt error %d at %s:%d", \
                      (int)_st, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

// RAII Device Memory Buffer
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t nbytes) { allocate(nbytes); }
    ~DeviceBuffer() { free(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_) {
        o.ptr_ = nullptr; o.bytes_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { free(); ptr_ = o.ptr_; bytes_ = o.bytes_; o.ptr_ = nullptr; o.bytes_ = 0; }
        return *this;
    }

    void allocate(size_t nbytes);
    void free();
    void zero_async(cudaStream_t stream = nullptr);

    void* data() const { return ptr_; }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr_); }
    size_t bytes() const { return bytes_; }
    bool empty() const { return ptr_ == nullptr || bytes_ == 0; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// RAII Pinned Host Buffer (for 1-Shot DMA & async weight streaming)
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t nbytes) { allocate(nbytes); }
    ~PinnedBuffer() { free(); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_) {
        o.ptr_ = nullptr; o.bytes_ = 0;
    }
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) { free(); ptr_ = o.ptr_; bytes_ = o.bytes_; o.ptr_ = nullptr; o.bytes_ = 0; }
        return *this;
    }

    void allocate(size_t nbytes);
    void free();

    void* data() const { return ptr_; }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr_); }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// ============================================================================
// Aliased Scratch Arena (256B-aligned, 0 cudaMalloc per inference step!)
// Allows mutually exclusive phases (e.g. Vision vs LM, Prefill vs Decode)
// to alias the same contiguous VRAM slab safely.
// ============================================================================
class ScratchArena {
public:
    void reserve(size_t total_bytes);
    void reset() { cursor_ = 0; }
    void destroy() { buf_.free(); cursor_ = 0; peak_ = 0; }

    template <typename T = uint8_t>
    T* alloc(size_t count, size_t alignment = 256) {
        size_t bytes = count * sizeof(T);
        size_t off = (cursor_ + alignment - 1) & ~(alignment - 1);
        if (off + bytes > buf_.bytes()) {
            throw std::runtime_error("ScratchArena OOM: requested " + std::to_string(off + bytes) +
                                     " > capacity " + std::to_string(buf_.bytes()));
        }
        cursor_ = off + bytes;
        if (cursor_ > peak_) peak_ = cursor_;
        return reinterpret_cast<T*>(static_cast<uint8_t*>(buf_.data()) + off);
    }

    // Scoped checkpoint so sub-phases can rewind and alias memory cleanly
    struct Mark { size_t saved_cursor; };
    Mark mark() const { return {cursor_}; }
    void rewind(Mark m) { cursor_ = m.saved_cursor; }

    void* base() const { return buf_.data(); }
    size_t capacity() const { return buf_.bytes(); }
    size_t used() const { return cursor_; }
    size_t peak() const { return peak_; }

private:
    DeviceBuffer buf_;
    size_t cursor_ = 0;
    size_t peak_ = 0;
};

// ============================================================================
// 1-Shot Contiguous Pinned Metadata DMA (eliminates per-step H2D launch storms!)
// Packs all variable decode metadata arrays into 1 pinned slab -> 1 cudaMemcpyAsync.
// ============================================================================
class OneShotMetadataDMA {
public:
    void allocate(size_t total_bytes);
    void reset_pack() { pack_cursor_ = 0; }

    // Append typed array into staging slab and return its device pointer
    template <typename T>
    T* pack(const T* src, size_t count, size_t alignment = 16) {
        size_t bytes = count * sizeof(T);
        size_t off = (pack_cursor_ + alignment - 1) & ~(alignment - 1);
        if (off + bytes > cap_) {
            throw std::runtime_error("OneShotMetadataDMA overflow");
        }
        if (bytes > 0 && src) {
            std::memcpy(h_buf_.as<uint8_t>() + off, src, bytes);
        }
        pack_cursor_ = off + bytes;
        return reinterpret_cast<T*>(d_buf_.as<uint8_t>() + off);
    }

    // Reserve a fixed offset at init (for static CUDA Graph capture!)
    template <typename T>
    size_t reserve_slot(size_t count, size_t alignment = 16) {
        size_t bytes = count * sizeof(T);
        size_t off = (pack_cursor_ + alignment - 1) & ~(alignment - 1);
        if (off + bytes > cap_) throw std::runtime_error("OneShotMetadataDMA reserve overflow");
        pack_cursor_ = off + bytes;
        return off;
    }

    template <typename T> T* host_at(size_t off) const { return reinterpret_cast<T*>(h_buf_.as<uint8_t>() + off); }
    template <typename T> T* dev_at(size_t off)  const { return reinterpret_cast<T*>(d_buf_.as<uint8_t>() + off); }

    void flush_async(cudaStream_t stream, size_t explicit_bytes = 0);
    size_t packed_bytes() const { return pack_cursor_; }

private:
    PinnedBuffer h_buf_;
    DeviceBuffer d_buf_;
    size_t cap_ = 0;
    size_t pack_cursor_ = 0;
};

// ============================================================================
// Bucketed Static CUDA Graph Cache (supports auto-shrinking tail-wave buckets!)
// ============================================================================
class BucketedGraphCache {
public:
    BucketedGraphCache() = default;
    ~BucketedGraphCache() { clear(); }
    BucketedGraphCache(const BucketedGraphCache&) = delete;
    BucketedGraphCache& operator=(const BucketedGraphCache&) = delete;

    // Configure bucket ladder (e.g. [1, 4, 8, 16, 32, 64, 128, ..., max_b])
    void configure_buckets(int max_batch, const std::vector<int>& custom = {});
    int select_bucket(int active_batch) const;
    const std::vector<int>& buckets() const { return buckets_; }

    bool has(int bucket_key) const;

    // Capture a callable on `stream` under `bucket_key` and instantiate executable graph
    void capture(int bucket_key, cudaStream_t stream, const std::function<void()>& record_fn);

    // Launch previously captured graph for `bucket_key`
    void launch(int bucket_key, cudaStream_t stream) const;

    void clear();
    size_t num_captured() const { return execs_.size(); }

private:
    std::vector<int> buckets_;
    std::unordered_map<int, cudaGraphExec_t> execs_;
};

// ============================================================================
// Conservative L2 Persistence Window Helper (SM80+ large-L2 cards only!)
// Automatically clamps pinned bytes to <= 20% of device L2 cache (disables on small L2).
// ============================================================================
struct L2PinResult {
    bool enabled = false;
    size_t pinned_bytes = 0;
    float hit_ratio = 0.0f;
};

L2PinResult configure_l2_persistence(
    cudaStream_t stream,
    void* hot_base_ptr,
    size_t hot_bytes,
    int device_id,
    float max_l2_fraction = 0.20f);

void reset_l2_persistence(cudaStream_t stream);

// ============================================================================
// cuBLASLt Heuristic Sweep + Offline Auto-Tuner Cache
// Avoids default heuristic #0 regressions on skinny decode shapes!
// ============================================================================
struct GemmPlanKey {
    int op_tag = 0;
    int M = 0;
    int N = 0;
    int K = 0;
    int dtype_tag = 0;

    bool operator==(const GemmPlanKey& o) const {
        return op_tag == o.op_tag && M == o.M && N == o.N && K == o.K && dtype_tag == o.dtype_tag;
    }
};

struct GemmPlanKeyHash {
    size_t operator()(const GemmPlanKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.op_tag) * 1000003ull;
        h ^= static_cast<size_t>(k.M) * 2654435761ull;
        h ^= static_cast<size_t>(k.N) * 40503ull;
        h ^= static_cast<size_t>(k.K) * 11400714819323198485ull;
        h ^= static_cast<size_t>(k.dtype_tag) * 1315423911ull;
        return h;
    }
};

class CuBlasLtPlanCache {
public:
    CuBlasLtPlanCache() = default;
    ~CuBlasLtPlanCache() { destroy(); }
    CuBlasLtPlanCache(const CuBlasLtPlanCache&) = delete;
    CuBlasLtPlanCache& operator=(const CuBlasLtPlanCache&) = delete;

    void init(size_t workspace_bytes = 32ull * 1024 * 1024);
    void destroy();

    cublasLtHandle_t handle() const { return handle_; }
    void* workspace() const { return workspace_.data(); }
    size_t workspace_bytes() const { return workspace_.bytes(); }

    // Search top-N heuristic algorithms on `stream` and cache fastest cublasLtMatmulAlgo_t
    const cublasLtMatmulAlgo_t& get_or_tune(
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
        int max_candidates = 16,
        int tune_iters = 5);

    size_t size() const { return cache_.size(); }

private:
    cublasLtHandle_t handle_ = nullptr;
    DeviceBuffer workspace_;
    std::unordered_map<GemmPlanKey, cublasLtMatmulAlgo_t, GemmPlanKeyHash> cache_;
};

// ============================================================================
// Lightweight CUDA Event Stage Profiler (for per-step GPU breakdown)
// ============================================================================
class CudaEventProfiler {
public:
    struct StageTime {
        std::string name;
        float ms = 0.0f;
    };

    ~CudaEventProfiler() { clear(); }
    void begin_stage(const std::string& name, cudaStream_t stream);
    void end_stage(cudaStream_t stream);
    std::vector<StageTime> collect_and_reset();
    void clear();

private:
    struct Span {
        std::string name;
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
    };
    std::vector<Span> spans_;
};

#endif // ANON_ENABLE_CUDA

} // namespace anon
