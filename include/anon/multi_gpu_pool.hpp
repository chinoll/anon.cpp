#pragma once

#include "anon/backend.hpp"
#include "anon/config.hpp"
#include "anon/media.hpp"
#include "anon/scheduler.hpp"
#include "anon/tokenizer.hpp"
#include "anon/weights.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace anon {

struct PoolMetrics {
    int num_workers = 0;
    std::vector<RuntimeMetrics> per_worker;
    int64_t total_queued = 0;
    int64_t total_active_slots = 0;
    int64_t total_max_slots = 0;
    int64_t total_completed = 0;
    int64_t total_prefill_tokens = 0;
    int64_t total_decode_tokens = 0;
    double aggregate_prefill_tps = 0.0;
    double aggregate_decode_tps = 0.0;
    std::vector<std::string> hardware_warnings;
    std::vector<PipelineRouteMetrics> pipeline_routes;
};

// Optional extension hooks injected into EnginePool (all optional; nullptr -> built-in defaults)
struct PoolExtensions {
    std::unique_ptr<ITokenizer> custom_tokenizer;
    SchedulerPolicyFactoryFn policy_factory;
    std::shared_ptr<WeightStore> custom_weight_store;
};

class EnginePool {
public:
    EnginePool(
        const RuntimeConfig& rt_cfg,
        BackendFactoryFn backend_factory,
        PoolExtensions ext = {});

    ~EnginePool();
    EnginePool(const EnginePool&) = delete;
    EnginePool& operator=(const EnginePool&) = delete;

    void start();
    void stop();

    void register_shared_prefix(const std::vector<int32_t>& prefix_tokens);
    void register_shared_prefix_text(const std::string& prefix_text);

    uint64_t submit_tokens_async(GenerationRequest req);
    GenerationResult generate_tokens_sync(GenerationRequest req);

    uint64_t submit_text_async(
        const std::string& prompt,
        const GenParams& params,
        std::function<void(const TokenEvent&)> on_token,
        std::shared_ptr<std::atomic<bool>> cancelled = nullptr,
        std::vector<std::vector<uint8_t>> raw_media = {},
        std::vector<DecodedImage> decoded_images = {},
        int32_t priority = 0);

    GenerationResult generate_text_sync(
        const std::string& prompt,
        const GenParams& params = {},
        std::vector<std::vector<uint8_t>> raw_media = {},
        std::vector<DecodedImage> decoded_images = {},
        int32_t priority = 0);

    std::vector<GenerationResult> generate_text_batch(
        const std::vector<std::string>& prompts,
        const GenParams& params = {});

    std::vector<GenerationResult> generate_requests_batch(
        std::vector<GenerationRequest> reqs);

    const ModelConfig& model_config() const { return model_cfg_; }
    const RuntimeConfig& runtime_config() const { return rt_cfg_; }
    const ITokenizer& tokenizer() const { return *tokenizer_; }
    MediaLoader& media_loader() { return media_loader_; }
    const std::string& model_name() const { return rt_cfg_.model_name; }
    PoolMetrics metrics() const;

private:
    size_t pick_least_loaded_worker() const;
    std::vector<int32_t> tokenize_one(const std::string& prompt) const;

    RuntimeConfig rt_cfg_;
    ModelConfig model_cfg_;
    std::shared_ptr<WeightStore> weights_;
    std::unique_ptr<ITokenizer> tokenizer_;
    MediaLoader media_loader_;

    std::vector<std::unique_ptr<InferenceRuntime>> workers_;
    mutable std::atomic<uint64_t> rr_cursor_{0};
};

} // namespace anon
