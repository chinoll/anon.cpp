#pragma once

#include "anon/backend.hpp"
#include "anon/batch_router.hpp"
#include "anon/config.hpp"
#include "anon/kv_cache.hpp"
#include "anon/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace anon {

enum class FinishReason {
    None,
    Stop,
    Length,
    Cancelled,
    Error,
};

const char* finish_reason_str(FinishReason r);

struct TokenEvent {
    uint64_t request_id = 0;
    int32_t token_id = -1;
    std::string text_delta;
    bool is_finished = false;
    FinishReason finish_reason = FinishReason::None;
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

struct GenerationRequest {
    uint64_t request_id = 0;
    int32_t priority = 0; // Higher value = higher priority for custom ISchedulerPolicy
    std::vector<int32_t> prompt_tokens;
    std::vector<DecodedImage> images;
    std::vector<std::vector<uint8_t>> raw_media;
    std::shared_ptr<void> prepared_media;
    GenParams params;

    std::function<void(const TokenEvent&)> on_token;
    std::shared_ptr<std::atomic<bool>> cancelled;
};

struct GenerationResult {
    uint64_t request_id = 0;
    std::vector<int32_t> output_tokens;
    std::string text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    FinishReason finish_reason = FinishReason::None;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    std::string error_message;
};

// ============================================================================
// Pluggable Scheduler Policy (`ISchedulerPolicy`)
// Users can override ordering, refill watermark, and batch admission in ~15 lines
// without rewriting the continuous-batching engine loop or KV allocator!
// ============================================================================
struct SchedulerStateView {
    int active_slots = 0;
    int free_slots = 0;
    int max_slots = 0;
    int free_kv_pages = 0;
    int total_kv_pages = 0;
    int pending_count = 0;
};

class ISchedulerPolicy {
public:
    virtual ~ISchedulerPolicy() = default;

    // Return true if the runtime should attempt admitting new prefill requests this tick
    virtual bool should_admit_prefill(const SchedulerStateView& state, const RuntimeConfig& cfg) const = 0;

    // Reorder `pending` in-place before chunk selection (e.g., FIFO / SPT / LPT / priority)
    virtual void order_pending(std::vector<GenerationRequest>& pending, const RuntimeConfig& cfg) const = 0;
};

// Default battle-tested policy (Refill Watermark + FIFO/SPT/LPT)
class DefaultSchedulerPolicy final : public ISchedulerPolicy {
public:
    bool should_admit_prefill(const SchedulerStateView& state, const RuntimeConfig& cfg) const override;
    void order_pending(std::vector<GenerationRequest>& pending, const RuntimeConfig& cfg) const override;
};

using SchedulerPolicyFactoryFn = std::function<std::unique_ptr<ISchedulerPolicy>()>;

// Per-batch-range pipeline telemetry (populated when backend registers BatchPipelineRoutes)
struct PipelineRouteMetrics {
    std::string name;
    int min_batch = 1;
    int max_batch = 0; // <= 0 means unbounded
    int64_t prefill_batches = 0;
    int64_t prefill_tokens = 0;
    int64_t decode_steps = 0;
    int64_t decode_tokens = 0;
    double prefill_sec = 0.0;
    double decode_sec = 0.0;
};

// Strictly separated Prefill / Decode / Pipeline Metrics
struct RuntimeMetrics {
    int64_t queued_requests = 0;
    int64_t active_slots = 0;
    int64_t max_slots = 0;
    int64_t free_kv_pages = 0;
    int64_t total_kv_pages = 0;
    int64_t completed_requests = 0;
    int64_t cancelled_requests = 0;
    int64_t kv_preemptions = 0;

    int64_t total_prefill_tokens = 0;
    int64_t total_decode_tokens = 0;
    int64_t prefill_batches = 0;
    int64_t decode_steps = 0;

    double total_prefill_sec = 0.0;
    double total_decode_sec = 0.0;
    double sum_active_slots_over_steps = 0.0;

    std::vector<PipelineRouteMetrics> pipeline_routes;

    double prefill_tps() const {
        return total_prefill_sec > 1e-9 ? (double)total_prefill_tokens / total_prefill_sec : 0.0;
    }
    double decode_tps() const {
        return total_decode_sec > 1e-9 ? (double)total_decode_tokens / total_decode_sec : 0.0;
    }
    double avg_active_slots() const {
        return decode_steps > 0 ? sum_active_slots_over_steps / (double)decode_steps : 0.0;
    }
};

// ============================================================================
// Single-Device Continuous Batching Engine Runtime
// ============================================================================
class InferenceRuntime {
public:
    InferenceRuntime(
        int device_id,
        const ModelConfig& model_cfg,
        const RuntimeConfig& rt_cfg,
        std::unique_ptr<IModelBackend> backend,
        std::shared_ptr<WeightStore> shared_weights,
        const ITokenizer* tokenizer = nullptr,
        std::unique_ptr<ISchedulerPolicy> policy = nullptr);

    ~InferenceRuntime();
    InferenceRuntime(const InferenceRuntime&) = delete;
    InferenceRuntime& operator=(const InferenceRuntime&) = delete;

    void start();
    void stop();

    bool register_shared_prefix(const std::vector<int32_t>& prefix_tokens);

    uint64_t submit_async(GenerationRequest req);
    std::vector<uint64_t> submit_batch_async(std::vector<GenerationRequest> reqs);
    GenerationResult generate_sync(GenerationRequest req);
    std::vector<GenerationResult> generate_batch(std::vector<GenerationRequest> reqs);

    const ModelCapabilities& capabilities() const { return caps_; }
    const std::string& hardware_warning() const { return hardware_warning_; }
    RuntimeMetrics metrics() const;
    int device_id() const { return device_id_; }

private:
    struct ActiveSeq {
        GenerationRequest req;
        int32_t slot_id = -1;
        std::vector<int32_t> pages;
        int reserved_extra_pages = 0; // Future decode pages reserved under `zero_preemption`
        int cached_prefix_len = 0;
        int seq_len = 0;
        int32_t last_token = -1;
        std::vector<int32_t> output_tokens;
        StreamingDetokenizer detok;

        ActiveSeq(const ITokenizer* t, bool skip_spec) : detok(t, skip_spec) {}
    };

    void worker_loop();
    void media_prep_loop();
    void push_pending_locked(GenerationRequest&& req);
    bool has_media_inflight() const;
    bool try_admit_and_prefill(bool refill_active = false);
    void run_one_decode_step();
    void complete_sequence(ActiveSeq& seq, FinishReason reason);
    bool check_stop_conditions(const ActiveSeq& seq, int32_t tok, FinishReason& reason) const;
    int select_bucket(int active_b) const;
    int pages_needed_for_tokens(int total_tokens) const;
    bool uses_framework_kv() const {
        return caps_.kv_management == KvManagement::FrameworkPaged && caps_.num_kv_pages > 0;
    }

    int device_id_ = 0;
    ModelConfig model_cfg_;
    RuntimeConfig rt_cfg_;
    std::unique_ptr<IModelBackend> backend_;
    std::shared_ptr<WeightStore> weights_;
    const ITokenizer* tokenizer_ = nullptr;
    bool has_custom_policy_ = false;
    std::unique_ptr<ISchedulerPolicy> policy_;

    ModelCapabilities caps_;
    std::string hardware_warning_;
    BatchPipelineRouter batch_router_;
    PagedKvManager kv_mgr_;
    SlotManager slot_mgr_;
    std::vector<int> decode_buckets_;
    std::vector<int32_t> default_eos_ids_;

    std::atomic<uint64_t> next_req_id_{1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread worker_;
    std::thread media_prep_thread_;

    mutable std::mutex media_mu_;
    std::condition_variable media_cv_;
    std::deque<GenerationRequest> raw_media_pending_;
    std::atomic<int64_t> media_inflight_{0};

    mutable std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<GenerationRequest> pending_;
    bool pending_dirty_ = false;
    bool pending_uniform_prio_ = true;
    int32_t pending_ref_prio_ = 0;
    std::vector<GenerationRequest> custom_policy_buf_;

    std::mutex step_mu_; // Serializes register_shared_prefix() against worker_loop() steps
    std::vector<std::unique_ptr<ActiveSeq>> active_by_slot_;

    // Reusable per-step buffers (zero heap allocation in hot continuous-batching loop)
    PrefillBatch prefill_batch_buf_;
    DecodeBatch decode_batch_buf_;
    std::vector<int32_t> next_tokens_buf_;
    std::vector<int32_t> step_slots_buf_;
    std::vector<int32_t> cancelled_slots_buf_;

    mutable std::mutex metrics_mu_;
    RuntimeMetrics metrics_;
};

} // namespace anon
