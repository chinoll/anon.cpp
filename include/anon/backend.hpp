#pragma once

#include "anon/config.hpp"
#include "anon/media.hpp"
#include "anon/weights.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace anon {

// ============================================================================
// Lean Per-Request Generation Parameters
// ============================================================================
struct GenParams {
    int max_new_tokens = 256;
    std::vector<int32_t> stop_token_ids;
    bool skip_special_tokens = true;
    bool stream_tokens = true; // Set false for non-streaming batch to avoid per-step detokenize overhead
    JsonValue extra; // Arbitrary backend-specific options (sampling, LoRA ID, etc.)
};

// ============================================================================
// KV / State Ownership Mode — Zero Forced Assumptions on Custom Backends!
// ============================================================================
enum class KvManagement : uint8_t {
    FrameworkPaged = 0, // Framework manages PagedKvManager + SharedPrefix and passes page_ids/CSR tables
    BackendManaged = 1, // Backend manages its own KV / GDN / Mamba / Radix state indexed purely by `slot_id`
};

// ============================================================================
// Target Hardware Registration (Optional)
// Backends only declare which hardware they were optimized for; the framework
// probes the actual device on load and emits a prominent warning if mismatched
// (which may cause severe performance degradation or runtime crashes).
// ============================================================================
struct HardwareTarget {
    std::string arch;               // Target arch, e.g. "sm_120a", "sm_120", "sm_90a", "sm_89", "cpu"
    std::string device_name;        // Optional device model substring, e.g. "RTX 5090", "H100", "B200"
    int sm_major = 0;               // Optional explicit SM major (auto-parsed from `arch` when 0)
    int sm_minor = -1;              // Optional explicit SM minor (auto-parsed from `arch` when < 0)
    int min_sm_count = 0;           // Optional expected/minimum SM count (e.g. 170)
    int min_vram_gb = 0;            // Optional expected/minimum VRAM in GiB (e.g. 32)
    std::string min_cuda_version;   // Optional minimum CUDA runtime/driver version, e.g. "12.8", "13.0"
    std::string min_driver_version; // Optional minimum GPU driver version, e.g. "570.0", "580.65" (or CUDA driver "12.8")

    bool empty() const {
        return arch.empty() && device_name.empty() && sm_major <= 0 &&
               min_sm_count <= 0 && min_vram_gb <= 0 &&
               min_cuda_version.empty() && min_driver_version.empty();
    }

    bool operator==(const HardwareTarget& o) const {
        return arch == o.arch && device_name == o.device_name &&
               sm_major == o.sm_major && sm_minor == o.sm_minor &&
               min_sm_count == o.min_sm_count && min_vram_gb == o.min_vram_gb &&
               min_cuda_version == o.min_cuda_version &&
               min_driver_version == o.min_driver_version;
    }
    bool operator!=(const HardwareTarget& o) const { return !(*this == o); }
};

// ============================================================================
// Model Capabilities & Resource Descriptor
// ============================================================================
struct ModelCapabilities {
    std::string model_name = "custom-transformer";
    int vocab_size = 0;
    int max_seq_len = 4096;
    int page_size = 16;

    KvManagement kv_management = KvManagement::FrameworkPaged;

    // Used when kv_management == FrameworkPaged (set to 0 for pure recurrent / BackendManaged models)
    int num_kv_pages = 0;

    // Max concurrent physical slots supported on this GPU
    int max_slots = 256;

    bool supports_prefix_cache = true;
    bool supports_vision = false;

    // Optional: register target hardware here (or override IModelBackend::target_hardware() for pre-init check)
    HardwareTarget target_hardware;
};

// ============================================================================
// Prefill & Decode Batch Descriptors (Scheduler -> IModelBackend)
// ============================================================================
struct PrefillItem {
    uint64_t request_id = 0;
    int32_t slot_id = 0;

    const int32_t* token_ids = nullptr;
    int num_tokens = 0;
    int position_offset = 0;

    // Populated when kv_management == FrameworkPaged; nullptr/0 when BackendManaged
    const int32_t* page_ids = nullptr;
    int num_pages = 0;

    std::shared_ptr<void> media_handle;
    const GenParams* params = nullptr;
};

struct PrefillBatch {
    std::vector<PrefillItem> items;
    int total_tokens = 0;
    bool is_prefix_warmup = false;
};

struct DecodeBatch {
    int active_batch = 0; // Active sequences in this step
    int bucket_batch = 0; // Auto-shrinking static graph bucket >= active_batch

    std::vector<int32_t> slot_ids;        // Zero-copy compacted physical slot IDs [active_batch]
    std::vector<int32_t> input_token_ids; // Last generated token per sequence [active_batch]
    std::vector<int32_t> seq_lens;        // Total sequence length incl. current token [active_batch]

    // CSR Paged KV table (populated when kv_management == FrameworkPaged)
    std::vector<int32_t> kv_indptr;       // [active_batch + 1]
    std::vector<int32_t> kv_indices;      // [total_pages]
    std::vector<int32_t> kv_last_page_len;// [active_batch]

    std::vector<const GenParams*> params;
};

struct StepProfile {
    double total_ms = 0.0;
    double host_h2d_ms = 0.0;
    double gpu_ms = 0.0;
    double post_ms = 0.0;
    std::vector<std::pair<std::string, double>> stage_ms;
};

class IModelBackend;

// ============================================================================
// Batch-Size Pipeline Dispatch Descriptor
// Allows a backend to register distinct Decode/Prefill pipelines (or separate
// sub-backends) per inclusive [min_batch, max_batch] range (max_batch <= 0 -> ∞).
// ============================================================================
enum class BatchMatchMode : uint8_t {
    ActiveBatch = 0, // Decode: batch.active_batch | Prefill: batch.items.size()
    BucketBatch = 1, // Decode: batch.bucket_batch | Prefill: batch.total_tokens
};

using DecodePipelineFn  = std::function<void(const DecodeBatch&, std::vector<int32_t>&, StepProfile*)>;
using PrefillPipelineFn = std::function<void(const PrefillBatch&, std::vector<int32_t>&, StepProfile*)>;
using WarmupPipelineFn  = std::function<void(const std::vector<int>&)>;

struct BatchPipelineRoute {
    std::string name;              // Route label shown in metrics/logs (e.g., "small_batch", "large_batch")
    int min_batch = 1;             // Inclusive lower bound (>= 1)
    int max_batch = 0;             // Inclusive upper bound (<= 0 means unbounded)
    BatchMatchMode match_mode = BatchMatchMode::ActiveBatch;

    // Option A: shared-weight callbacks inside one IModelBackend plugin
    DecodePipelineFn  decode_fn;
    PrefillPipelineFn prefill_fn;
    WarmupPipelineFn  warmup_fn;

    // Option B: non-owning pointer to a dedicated IModelBackend for this batch range
    // (used for decode/prefill/warmup whenever the corresponding callback above is null)
    IModelBackend* sub_backend = nullptr;
};

// ============================================================================
// IModelBackend — Core Plugin Interface (Zero Built-In Model Backends!)
// ============================================================================
class IModelBackend {
public:
    virtual ~IModelBackend() = default;

    // 0. Optional: declare target hardware this backend was optimized for (checked BEFORE init())
    virtual HardwareTarget target_hardware() const { return {}; }

    // 1. Bind weights, allocate device state/KV/scratch, return ModelCapabilities
    virtual ModelCapabilities init(
        int device_id,
        const ModelConfig& model_cfg,
        const RuntimeConfig& rt_cfg,
        WeightStore& weights) = 0;

    // 1b. Optional: register batch-size range pipelines (called after init(), before warmup()).
    // Each route binds an inclusive [min_batch, max_batch] interval to a specialized pipeline or
    // sub-backend; uncovered batch sizes automatically fall back to prefill() / decode_step().
    virtual std::vector<BatchPipelineRoute> register_batch_pipelines() { return {}; }

    // 2. Optional warmup (cuBLASLt autotune, static CUDA Graph bucket capture)
    virtual void warmup(const std::vector<int>& /*decode_buckets*/) {}

    // 3. Optional physical slot lifecycle hooks (essential for GDN/Mamba/BackendManaged KV)
    virtual void on_slot_allocated(int32_t /*slot_id*/) {}
    virtual void on_slot_freed(int32_t /*slot_id*/) {}

    // 4. Optional multimodal preprocessing hook (CPU-decoded RGB or zero-copy raw JPEG/PNG/WebP bytes)
    virtual std::shared_ptr<void> prepare_media(
        const std::vector<DecodedImage>& /*images*/,
        const std::vector<std::vector<uint8_t>>& /*raw_media_bytes*/,
        std::vector<int32_t>& /*prompt_tokens_inout*/) {
        return nullptr;
    }

    // 5. Optional post-prune effective prefill token estimator for accurate chunk budgeting
    virtual int estimate_effective_prefill_tokens(
        int raw_prompt_tokens,
        const std::shared_ptr<void>& /*media_handle*/) const {
        return raw_prompt_tokens;
    }

    // 6. Execute batched Prefill -> write 1 next token ID per item in `batch.items`
    virtual void prefill(
        const PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        StepProfile* opt_profile = nullptr) = 0;

    // 7. Execute 1 Decode step -> write 1 next token ID per active sequence
    virtual void decode_step(
        const DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        StepProfile* opt_profile = nullptr) = 0;
};

using BackendFactoryFn = std::function<std::unique_ptr<IModelBackend>()>;

} // namespace anon
