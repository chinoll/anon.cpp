#include "anon/multi_gpu_pool.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace anon {

EnginePool::EnginePool(
    const RuntimeConfig& rt_cfg,
    BackendFactoryFn backend_factory,
    PoolExtensions ext)
    : rt_cfg_(rt_cfg) {
    if (!backend_factory) {
        throw std::runtime_error("EnginePool: backend_factory must not be null");
    }

    if (!rt_cfg_.model_dir.empty() && fs::exists(rt_cfg_.model_dir)) {
        model_cfg_ = ModelConfig::load_from_dir(rt_cfg_.model_dir);
    }

    if (ext.custom_tokenizer) {
        tokenizer_ = std::move(ext.custom_tokenizer);
    } else {
        auto default_tok = std::make_unique<BpeTokenizer>();
        if (!rt_cfg_.model_dir.empty() && fs::exists(fs::path(rt_cfg_.model_dir) / "tokenizer.json")) {
            default_tok->load_from_dir(rt_cfg_.model_dir);
        }
        tokenizer_ = std::move(default_tok);
    }

    if (ext.custom_weight_store) {
        weights_ = std::move(ext.custom_weight_store);
    } else {
        weights_ = std::make_shared<WeightStore>();
        if (!rt_cfg_.packed_weights_path.empty()) {
            weights_->open_packed(rt_cfg_.packed_weights_path);
        } else if (!rt_cfg_.model_dir.empty() && fs::exists(rt_cfg_.model_dir)) {
            bool has_st = fs::exists(fs::path(rt_cfg_.model_dir) / "model.safetensors") ||
                          fs::exists(fs::path(rt_cfg_.model_dir) / "model.safetensors.index.json");
            if (!has_st) {
                for (const auto& de : fs::directory_iterator(rt_cfg_.model_dir)) {
                    if (de.is_regular_file() && de.path().extension() == ".safetensors") {
                        has_st = true;
                        break;
                    }
                }
            }
            if (has_st) weights_->open_safetensors(rt_cfg_.model_dir);
        }
    }

    std::vector<int> gpus = rt_cfg_.gpu_ids.empty() ? std::vector<int>{0} : rt_cfg_.gpu_ids;
    workers_.resize(gpus.size());
    std::vector<std::exception_ptr> errs(gpus.size());
    std::vector<std::thread> init_threads;
    init_threads.reserve(gpus.size());

    for (size_t i = 0; i < gpus.size(); ++i) {
        init_threads.emplace_back([&, i]() {
            try {
                auto backend = backend_factory();
                std::unique_ptr<ISchedulerPolicy> policy =
                    ext.policy_factory ? ext.policy_factory() : nullptr;
                workers_[i] = std::make_unique<InferenceRuntime>(
                    gpus[i], model_cfg_, rt_cfg_, std::move(backend), weights_,
                    (tokenizer_ && tokenizer_->is_loaded()) ? tokenizer_.get() : nullptr,
                    std::move(policy));
            } catch (...) {
                errs[i] = std::current_exception();
            }
        });
    }
    for (auto& t : init_threads) t.join();
    for (auto& ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }
}

EnginePool::~EnginePool() {
    stop();
}

void EnginePool::start() {
    for (auto& w : workers_) w->start();
}

void EnginePool::stop() {
    for (auto& w : workers_) w->stop();
}

void EnginePool::register_shared_prefix(const std::vector<int32_t>& prefix_tokens) {
    std::vector<std::thread> ths;
    ths.reserve(workers_.size());
    for (auto& w : workers_) {
        ths.emplace_back([&]() { w->register_shared_prefix(prefix_tokens); });
    }
    for (auto& t : ths) t.join();
}

void EnginePool::register_shared_prefix_text(const std::string& prefix_text) {
    if (!tokenizer_ || !tokenizer_->is_loaded()) {
        throw std::runtime_error("EnginePool::register_shared_prefix_text requires a loaded tokenizer");
    }
    register_shared_prefix(tokenizer_->encode(prefix_text, true));
}

size_t EnginePool::pick_least_loaded_worker() const {
    if (workers_.size() == 1) return 0;
    size_t start = static_cast<size_t>(rr_cursor_.fetch_add(1, std::memory_order_relaxed)) % workers_.size();
    size_t best = start;
    int64_t best_load = std::numeric_limits<int64_t>::max();
    for (size_t k = 0; k < workers_.size(); ++k) {
        size_t idx = (start + k) % workers_.size();
        auto m = workers_[idx]->metrics();
        int64_t load = m.active_slots + m.queued_requests;
        if (load < best_load) {
            best_load = load;
            best = idx;
        }
    }
    return best;
}

std::vector<int32_t> EnginePool::tokenize_one(const std::string& prompt) const {
    if (tokenizer_ && tokenizer_->is_loaded()) {
        return tokenizer_->encode(prompt, true);
    }
    std::vector<int32_t> ids;
    ids.reserve(prompt.size());
    for (unsigned char c : prompt) ids.push_back(static_cast<int32_t>(c));
    return ids;
}

uint64_t EnginePool::submit_tokens_async(GenerationRequest req) {
    return workers_[pick_least_loaded_worker()]->submit_async(std::move(req));
}

GenerationResult EnginePool::generate_tokens_sync(GenerationRequest req) {
    return workers_[pick_least_loaded_worker()]->generate_sync(std::move(req));
}

uint64_t EnginePool::submit_text_async(
    const std::string& prompt,
    const GenParams& params,
    std::function<void(const TokenEvent&)> on_token,
    std::shared_ptr<std::atomic<bool>> cancelled,
    std::vector<std::vector<uint8_t>> raw_media,
    std::vector<DecodedImage> decoded_images,
    int32_t priority) {
    GenerationRequest req;
    req.priority = priority;
    req.prompt_tokens = tokenize_one(prompt);
    req.params = params;
    req.on_token = std::move(on_token);
    req.cancelled = std::move(cancelled);
    req.raw_media = std::move(raw_media);
    req.images = std::move(decoded_images);
    return submit_tokens_async(std::move(req));
}

GenerationResult EnginePool::generate_text_sync(
    const std::string& prompt,
    const GenParams& params,
    std::vector<std::vector<uint8_t>> raw_media,
    std::vector<DecodedImage> decoded_images,
    int32_t priority) {
    GenerationRequest req;
    req.priority = priority;
    req.prompt_tokens = tokenize_one(prompt);
    req.params = params;
    req.raw_media = std::move(raw_media);
    req.images = std::move(decoded_images);
    return generate_tokens_sync(std::move(req));
}

std::vector<GenerationResult> EnginePool::generate_text_batch(
    const std::vector<std::string>& prompts, const GenParams& params) {
    const size_t N = prompts.size();
    std::vector<GenerationResult> out(N);
    if (N == 0) return out;

    std::vector<std::vector<int32_t>> tok_prompts;
    if (tokenizer_ && tokenizer_->is_loaded()) {
        tok_prompts = tokenizer_->encode_batch(prompts, rt_cfg_.tokenizer_threads, true);
    } else {
        tok_prompts.resize(N);
        for (size_t i = 0; i < N; ++i) tok_prompts[i] = tokenize_one(prompts[i]);
    }

    const size_t W = workers_.size();
    std::vector<std::vector<size_t>> shard_indices(W);
    for (size_t i = 0; i < N; ++i) shard_indices[i % W].push_back(i);

    std::vector<std::thread> ths;
    ths.reserve(W);
    for (size_t w = 0; w < W; ++w) {
        ths.emplace_back([&, w]() {
            const auto& idxs = shard_indices[w];
            if (idxs.empty()) return;
            std::vector<GenerationRequest> reqs;
            reqs.reserve(idxs.size());
            for (size_t orig : idxs) {
                GenerationRequest r;
                r.prompt_tokens = std::move(tok_prompts[orig]);
                r.params = params;
                reqs.push_back(std::move(r));
            }
            auto sub_res = workers_[w]->generate_batch(std::move(reqs));
            for (size_t k = 0; k < idxs.size(); ++k) {
                out[idxs[k]] = std::move(sub_res[k]);
            }
        });
    }
    for (auto& t : ths) t.join();
    return out;
}

std::vector<GenerationResult> EnginePool::generate_requests_batch(
    std::vector<GenerationRequest> reqs) {
    const size_t N = reqs.size();
    std::vector<GenerationResult> out(N);
    if (N == 0) return out;

    const size_t W = workers_.size();
    if (W == 1) {
        return workers_[0]->generate_batch(std::move(reqs));
    }

    std::vector<std::vector<size_t>> shard_indices(W);
    for (size_t i = 0; i < N; ++i) shard_indices[i % W].push_back(i);

    std::vector<std::thread> ths;
    ths.reserve(W);
    for (size_t w = 0; w < W; ++w) {
        ths.emplace_back([&, w]() {
            const auto& idxs = shard_indices[w];
            if (idxs.empty()) return;
            std::vector<GenerationRequest> sub;
            sub.reserve(idxs.size());
            for (size_t orig : idxs) sub.push_back(std::move(reqs[orig]));
            auto sub_res = workers_[w]->generate_batch(std::move(sub));
            for (size_t k = 0; k < idxs.size(); ++k) {
                out[idxs[k]] = std::move(sub_res[k]);
            }
        });
    }
    for (auto& t : ths) t.join();
    return out;
}

PoolMetrics EnginePool::metrics() const {
    PoolMetrics pm;
    pm.num_workers = static_cast<int>(workers_.size());
    pm.per_worker.reserve(workers_.size());
    for (const auto& w : workers_) {
        auto m = w->metrics();
        pm.total_queued += m.queued_requests;
        pm.total_active_slots += m.active_slots;
        pm.total_max_slots += m.max_slots;
        pm.total_completed += m.completed_requests;
        pm.total_prefill_tokens += m.total_prefill_tokens;
        pm.total_decode_tokens += m.total_decode_tokens;
        pm.aggregate_prefill_tps += m.prefill_tps();
        pm.aggregate_decode_tps += m.decode_tps();
        if (!w->hardware_warning().empty()) {
            pm.hardware_warnings.push_back(w->hardware_warning());
        }
        if (!m.pipeline_routes.empty()) {
            if (pm.pipeline_routes.empty()) {
                pm.pipeline_routes = m.pipeline_routes;
            } else if (pm.pipeline_routes.size() == m.pipeline_routes.size()) {
                for (size_t i = 0; i < m.pipeline_routes.size(); ++i) {
                    pm.pipeline_routes[i].prefill_batches += m.pipeline_routes[i].prefill_batches;
                    pm.pipeline_routes[i].prefill_tokens  += m.pipeline_routes[i].prefill_tokens;
                    pm.pipeline_routes[i].decode_steps    += m.pipeline_routes[i].decode_steps;
                    pm.pipeline_routes[i].decode_tokens   += m.pipeline_routes[i].decode_tokens;
                    pm.pipeline_routes[i].prefill_sec     += m.pipeline_routes[i].prefill_sec;
                    pm.pipeline_routes[i].decode_sec      += m.pipeline_routes[i].decode_sec;
                }
            }
        }
        pm.per_worker.push_back(m);
    }
    return pm;
}

} // namespace anon
