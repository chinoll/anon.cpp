#include "anon/scheduler.hpp"
#include "anon/cuda_runtime.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace anon {

const char* finish_reason_str(FinishReason r) {
    switch (r) {
        case FinishReason::Stop:      return "stop";
        case FinishReason::Length:    return "length";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::Error:     return "error";
        default:                      return "";
    }
}

namespace {

void emit_terminal_event(const GenerationRequest& req, FinishReason reason, int prompt_len) {
    if (!req.on_token) return;
    TokenEvent ev;
    ev.request_id = req.request_id;
    ev.token_id = -1;
    ev.is_finished = true;
    ev.finish_reason = reason;
    ev.prompt_tokens = prompt_len;
    ev.completion_tokens = 0;
    req.on_token(ev);
}

std::vector<int> build_default_buckets(int max_b, const std::vector<int>& custom) {
    std::vector<int> out;
    if (!custom.empty()) {
        for (int b : custom) {
            if (b > 0 && b <= max_b) out.push_back(b);
        }
    } else {
        for (int b : {1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 960, 1024, 1536, 2048}) {
            if (b < max_b) out.push_back(b);
        }
    }
    if (out.empty() || out.back() != max_b) out.push_back(max_b);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

} // namespace

bool DefaultSchedulerPolicy::should_admit_prefill(
    const SchedulerStateView& state, const RuntimeConfig& cfg) const {
    if (state.free_slots <= 0 || state.pending_count <= 0) return false;
    const int wm = cfg.effective_refill_watermark();
    // Refill Watermark: when Decode is saturated (active > max - wm), wait until at least
    // `wm` slots are free before interrupting Decode with a Prefill chunk.
    // Prevents tiny B=1..4 fragmented prefills while keeping low/medium-load latency at 0 ms!
    if (state.active_slots > 0 && state.free_slots < wm) {
        return false;
    }
    return true;
}

void DefaultSchedulerPolicy::order_pending(
    std::vector<GenerationRequest>& pending, const RuntimeConfig& cfg) const {
    if (pending.size() <= 1) return;
    if (cfg.schedule_policy == SchedulePolicy::SPT) {
        std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            return a.prompt_tokens.size() < b.prompt_tokens.size();
        });
    } else if (cfg.schedule_policy == SchedulePolicy::LPT) {
        std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            return a.prompt_tokens.size() > b.prompt_tokens.size();
        });
    } else {
        // Strict FIFO within the same priority tier — O(N) skip if all priorities are identical!
        const int32_t p0 = pending[0].priority;
        bool has_diff = false;
        for (size_t i = 1; i < pending.size(); ++i) {
            if (pending[i].priority != p0) { has_diff = true; break; }
        }
        if (has_diff) {
            std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
                return a.priority > b.priority;
            });
        }
    }
}

InferenceRuntime::InferenceRuntime(
    int device_id,
    const ModelConfig& model_cfg,
    const RuntimeConfig& rt_cfg,
    std::unique_ptr<IModelBackend> backend,
    std::shared_ptr<WeightStore> shared_weights,
    const ITokenizer* tokenizer,
    std::unique_ptr<ISchedulerPolicy> policy)
    : device_id_(device_id),
      model_cfg_(model_cfg),
      rt_cfg_(rt_cfg),
      backend_(std::move(backend)),
      weights_(std::move(shared_weights)),
      tokenizer_(tokenizer),
      has_custom_policy_(policy != nullptr),
      policy_(policy ? std::move(policy) : std::make_unique<DefaultSchedulerPolicy>()) {
    if (!backend_) throw std::runtime_error("InferenceRuntime: backend must not be null");
    if (!weights_) weights_ = std::make_shared<WeightStore>();

    // Pre-init hardware compatibility check: warns BEFORE backend_->init() so users see
    // the mismatch even if mismatched hardware would crash during init/kernel launch.
    const std::string pre_name = !rt_cfg_.model_name.empty() ? rt_cfg_.model_name : model_cfg_.model_type;
    HardwareTarget pre_hw = backend_->target_hardware();
    if (!pre_hw.empty()) {
        auto hw_chk = check_hardware_compatibility(pre_hw, device_id_, pre_name);
        if (!hw_chk.compatible) {
            hardware_warning_ = hw_chk.warning_message;
            std::cerr << hardware_warning_ << std::flush;
        }
    }

    caps_ = backend_->init(device_id_, model_cfg_, rt_cfg_, *weights_);

    // Post-init check if backend registered target_hardware via ModelCapabilities instead of override
    if (!caps_.target_hardware.empty() && caps_.target_hardware != pre_hw) {
        auto hw_chk = check_hardware_compatibility(caps_.target_hardware, device_id_, caps_.model_name);
        if (!hw_chk.compatible) {
            hardware_warning_ = hw_chk.warning_message;
            std::cerr << hardware_warning_ << std::flush;
        }
    }

    int effective_max_slots = std::min(rt_cfg_.max_batch_size,
                                       caps_.max_slots > 0 ? caps_.max_slots : rt_cfg_.max_batch_size);
    caps_.max_slots = std::max(1, effective_max_slots);
    if (caps_.page_size <= 0) caps_.page_size = std::max(1, rt_cfg_.page_size);
    if (caps_.max_seq_len <= 0) caps_.max_seq_len = rt_cfg_.max_seq_len;

    slot_mgr_.init(caps_.max_slots);
    if (uses_framework_kv()) {
        kv_mgr_.init(caps_.num_kv_pages, caps_.page_size);
    }
    active_by_slot_.resize(static_cast<size_t>(caps_.max_slots));
    decode_buckets_ = build_default_buckets(caps_.max_slots, rt_cfg_.graph_buckets);

    default_eos_ids_ = model_cfg_.eos_token_ids;
    if (tokenizer_) {
        for (int32_t id : tokenizer_->detected_eos_ids()) {
            if (std::find(default_eos_ids_.begin(), default_eos_ids_.end(), id) == default_eos_ids_.end()) {
                default_eos_ids_.push_back(id);
            }
        }
    }

    auto routes = backend_->register_batch_pipelines();
    if (!routes.empty()) {
        batch_router_.configure(std::move(routes), caps_.max_slots);
        metrics_.pipeline_routes.reserve(batch_router_.num_routes());
        for (const auto& r : batch_router_.routes()) {
            PipelineRouteMetrics pm;
            pm.name = r.name;
            pm.min_batch = r.min_batch;
            pm.max_batch = r.max_batch;
            metrics_.pipeline_routes.push_back(std::move(pm));
        }
    }

    backend_->warmup(decode_buckets_);
    if (!batch_router_.empty()) {
        batch_router_.warmup_routes(decode_buckets_);
    }

    metrics_.max_slots = caps_.max_slots;
    metrics_.total_kv_pages = uses_framework_kv() ? caps_.num_kv_pages : 0;
    metrics_.free_kv_pages = uses_framework_kv() ? caps_.num_kv_pages : 0;
}

InferenceRuntime::~InferenceRuntime() {
    stop();
}

void InferenceRuntime::start() {
    if (running_.exchange(true)) return;
    stop_requested_.store(false);
    if (caps_.supports_vision) {
        media_prep_thread_ = std::thread(&InferenceRuntime::media_prep_loop, this);
    }
    worker_ = std::thread(&InferenceRuntime::worker_loop, this);
}

void InferenceRuntime::stop() {
    if (!running_.load()) return;
    stop_requested_.store(true);
    media_cv_.notify_all();
    queue_cv_.notify_all();
    if (media_prep_thread_.joinable()) media_prep_thread_.join();
    if (worker_.joinable()) worker_.join();
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        metrics_.queued_requests = 0;
    }
    running_.store(false);
}

bool InferenceRuntime::has_media_inflight() const {
    return media_inflight_.load(std::memory_order_acquire) > 0;
}

void InferenceRuntime::push_pending_locked(GenerationRequest&& req) {
    if (pending_.empty()) {
        pending_uniform_prio_ = true;
        pending_ref_prio_ = req.priority;
    } else if (pending_uniform_prio_ && req.priority != pending_ref_prio_) {
        pending_uniform_prio_ = false;
    }
    pending_.push_back(std::move(req));
    pending_dirty_ = true;
}

void InferenceRuntime::media_prep_loop() {
    while (!stop_requested_.load(std::memory_order_relaxed)) {
        GenerationRequest req;
        {
            std::unique_lock<std::mutex> lk(media_mu_);
            media_cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return stop_requested_.load(std::memory_order_relaxed) || !raw_media_pending_.empty();
            });
            if (stop_requested_.load(std::memory_order_relaxed)) break;
            if (raw_media_pending_.empty()) continue;
            req = std::move(raw_media_pending_.front());
            raw_media_pending_.pop_front();
        }

        bool prep_failed = false;
        if (!req.cancelled || !req.cancelled->load(std::memory_order_relaxed)) {
            if (static_cast<int>(req.prompt_tokens.size()) >= caps_.max_seq_len) {
                req.prompt_tokens.resize(static_cast<size_t>(caps_.max_seq_len - 1));
            }
            if (req.prompt_tokens.empty()) {
                req.prompt_tokens.push_back(model_cfg_.bos_token_id >= 0 ? model_cfg_.bos_token_id : 0);
            }
            if (!req.prepared_media && (!req.images.empty() || !req.raw_media.empty())) {
                try {
                    req.prepared_media = backend_->prepare_media(req.images, req.raw_media, req.prompt_tokens);
                } catch (const std::bad_alloc&) {
                    throw;
                } catch (const std::exception& ex) {
                    std::cerr << "[scheduler] prepare_media error (req=" << req.request_id
                              << "): " << ex.what() << "\n";
                    prep_failed = true;
                }
                if (!prep_failed) {
                    req.images.clear();
                    req.images.shrink_to_fit();
                    req.raw_media.clear();
                    req.raw_media.shrink_to_fit();
                }
            }
        }

        if (prep_failed) {
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                media_inflight_.fetch_sub(1, std::memory_order_release);
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                metrics_.queued_requests = static_cast<int64_t>(pending_.size()) +
                                           media_inflight_.load(std::memory_order_relaxed);
                ++metrics_.completed_requests;
            }
            queue_cv_.notify_one();
            emit_terminal_event(req, FinishReason::Error, static_cast<int>(req.prompt_tokens.size()));
            continue;
        }

        bool stopping = false;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (stop_requested_.load(std::memory_order_acquire)) {
                stopping = true;
            } else {
                push_pending_locked(std::move(req));
            }
            media_inflight_.fetch_sub(1, std::memory_order_release);
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            metrics_.queued_requests = static_cast<int64_t>(pending_.size()) +
                                       media_inflight_.load(std::memory_order_relaxed);
        }
        if (stopping) {
            emit_terminal_event(req, FinishReason::Cancelled, static_cast<int>(req.prompt_tokens.size()));
            continue;
        }
        queue_cv_.notify_one();
    }

    std::deque<GenerationRequest> leftover;
    {
        std::lock_guard<std::mutex> lk(media_mu_);
        leftover.swap(raw_media_pending_);
    }
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        media_inflight_.store(0, std::memory_order_release);
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        metrics_.queued_requests = static_cast<int64_t>(pending_.size());
    }
    for (auto& req : leftover) {
        if (req.on_token) {
            TokenEvent ev;
            ev.request_id = req.request_id;
            ev.is_finished = true;
            ev.finish_reason = FinishReason::Cancelled;
            req.on_token(ev);
        }
    }
}

bool InferenceRuntime::register_shared_prefix(const std::vector<int32_t>& prefix_tokens) {
    std::lock_guard<std::mutex> step_lk(step_mu_);
    if (!rt_cfg_.enable_prefix_cache || !caps_.supports_prefix_cache || !uses_framework_kv()) {
        return false;
    }
    int full_pages = static_cast<int>(prefix_tokens.size()) / caps_.page_size;
    if (full_pages <= 0 || !kv_mgr_.can_allocate(full_pages)) return false;

    std::vector<int32_t> aligned(prefix_tokens.begin(),
                                 prefix_tokens.begin() + static_cast<ptrdiff_t>(full_pages * caps_.page_size));
    std::vector<int32_t> pages = kv_mgr_.alloc_pages(full_pages);
    int32_t tmp_slot = slot_mgr_.acquire();
    backend_->on_slot_allocated(tmp_slot);

    PrefillBatch pb;
    pb.is_prefix_warmup = true;
    pb.total_tokens = static_cast<int>(aligned.size());
    PrefillItem item;
    item.request_id = 0;
    item.slot_id = tmp_slot;
    item.token_ids = aligned.data();
    item.num_tokens = static_cast<int>(aligned.size());
    item.position_offset = 0;
    item.page_ids = pages.data();
    item.num_pages = static_cast<int>(pages.size());
    pb.items.push_back(item);

    std::vector<int32_t> ignored_out;
    backend_->prefill(pb, ignored_out, nullptr);

    backend_->on_slot_freed(tmp_slot);
    slot_mgr_.release(tmp_slot);

    kv_mgr_.register_prefix_pages(aligned, pages);
    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        metrics_.free_kv_pages = kv_mgr_.available_pages();
    }
    return true;
}

uint64_t InferenceRuntime::submit_async(GenerationRequest req) {
    if (!running_.load()) start();
    uint64_t id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    req.request_id = id;
    if (req.params.max_new_tokens <= 0) {
        req.params.max_new_tokens = rt_cfg_.default_max_new_tokens;
    }
    const bool needs_media = caps_.supports_vision && !req.prepared_media &&
                             (!req.images.empty() || !req.raw_media.empty());
    if (needs_media) {
        media_inflight_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(media_mu_);
            raw_media_pending_.push_back(std::move(req));
        }
        media_cv_.notify_one();
        return id;
    }
    size_t qsz = 0;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        push_pending_locked(std::move(req));
        qsz = pending_.size();
    }
    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        metrics_.queued_requests = static_cast<int64_t>(qsz) + media_inflight_.load(std::memory_order_relaxed);
    }
    queue_cv_.notify_one();
    return id;
}

std::vector<uint64_t> InferenceRuntime::submit_batch_async(std::vector<GenerationRequest> reqs) {
    if (!running_.load()) start();
    std::vector<uint64_t> ids;
    ids.reserve(reqs.size());
    std::vector<GenerationRequest> media_batch;
    std::vector<GenerationRequest> text_batch;
    for (auto& req : reqs) {
        uint64_t id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
        req.request_id = id;
        if (req.params.max_new_tokens <= 0) {
            req.params.max_new_tokens = rt_cfg_.default_max_new_tokens;
        }
        ids.push_back(id);
        const bool needs_media = caps_.supports_vision && !req.prepared_media &&
                                 (!req.images.empty() || !req.raw_media.empty());
        if (needs_media) media_batch.push_back(std::move(req));
        else text_batch.push_back(std::move(req));
    }
    if (!media_batch.empty()) {
        media_inflight_.fetch_add(static_cast<int64_t>(media_batch.size()), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(media_mu_);
            raw_media_pending_.insert(raw_media_pending_.end(),
                                      std::make_move_iterator(media_batch.begin()),
                                      std::make_move_iterator(media_batch.end()));
        }
        media_cv_.notify_one();
    }
    if (!text_batch.empty()) {
        size_t qsz = 0;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            for (auto& req : text_batch) {
                push_pending_locked(std::move(req));
            }
            qsz = pending_.size();
        }
        {
            std::lock_guard<std::mutex> lk(metrics_mu_);
            metrics_.queued_requests = static_cast<int64_t>(qsz) + media_inflight_.load(std::memory_order_relaxed);
        }
        queue_cv_.notify_one();
    }
    return ids;
}

GenerationResult InferenceRuntime::generate_sync(GenerationRequest req) {
    GenerationResult res;
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool finished = false;

    auto t_start = std::chrono::steady_clock::now();
    bool got_first = false;
    auto orig_cb = std::move(req.on_token);

    req.on_token = [&](const TokenEvent& ev) {
        if (!got_first && ev.token_id >= 0) {
            got_first = true;
            res.ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
        }
        if (ev.token_id >= 0) res.output_tokens.push_back(ev.token_id);
        if (!ev.text_delta.empty()) res.text += ev.text_delta;
        if (orig_cb) orig_cb(ev);
        if (ev.is_finished) {
            std::lock_guard<std::mutex> lk(done_mu);
            res.request_id = ev.request_id;
            res.prompt_tokens = ev.prompt_tokens;
            res.completion_tokens = ev.completion_tokens;
            res.finish_reason = ev.finish_reason;
            res.total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            finished = true;
            done_cv.notify_one();
        }
    };

    submit_async(std::move(req));
    std::unique_lock<std::mutex> lk(done_mu);
    done_cv.wait(lk, [&]() { return finished; });
    return res;
}

std::vector<GenerationResult> InferenceRuntime::generate_batch(std::vector<GenerationRequest> reqs) {
    const size_t N = reqs.size();
    std::vector<GenerationResult> results(N);
    if (N == 0) return results;

    std::mutex done_mu;
    std::condition_variable done_cv;
    size_t remaining = N;
    auto t_start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < N; ++i) {
        auto orig_cb = std::move(reqs[i].on_token);
        reqs[i].on_token = [&, i, orig_cb](const TokenEvent& ev) {
            auto& r = results[i];
            if (ev.token_id >= 0) {
                if (r.output_tokens.empty()) {
                    r.ttft_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_start).count();
                }
                r.output_tokens.push_back(ev.token_id);
            }
            if (!ev.text_delta.empty()) r.text += ev.text_delta;
            if (orig_cb) orig_cb(ev);
            if (ev.is_finished) {
                std::lock_guard<std::mutex> lk(done_mu);
                r.request_id = ev.request_id;
                r.prompt_tokens = ev.prompt_tokens;
                r.completion_tokens = ev.completion_tokens;
                r.finish_reason = ev.finish_reason;
                r.total_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
                --remaining;
                if (remaining == 0) done_cv.notify_one();
            }
        };
    }
    submit_batch_async(std::move(reqs));

    std::unique_lock<std::mutex> lk(done_mu);
    done_cv.wait(lk, [&]() { return remaining == 0; });
    return results;
}

RuntimeMetrics InferenceRuntime::metrics() const {
    std::lock_guard<std::mutex> lk(metrics_mu_);
    return metrics_;
}

int InferenceRuntime::select_bucket(int active_b) const {
    for (int b : decode_buckets_) {
        if (active_b <= b) return b;
    }
    return decode_buckets_.empty() ? active_b : decode_buckets_.back();
}

int InferenceRuntime::pages_needed_for_tokens(int total_tokens) const {
    if (!uses_framework_kv() || total_tokens <= 0) return 0;
    return (total_tokens + caps_.page_size - 1) / caps_.page_size;
}

bool InferenceRuntime::check_stop_conditions(const ActiveSeq& seq, int32_t tok, FinishReason& reason) const {
    if (seq.req.cancelled && seq.req.cancelled->load(std::memory_order_relaxed)) {
        reason = FinishReason::Cancelled;
        return true;
    }
    for (int32_t sid : seq.req.params.stop_token_ids) {
        if (tok == sid) { reason = FinishReason::Stop; return true; }
    }
    for (int32_t eid : default_eos_ids_) {
        if (tok == eid) { reason = FinishReason::Stop; return true; }
    }
    if (static_cast<int>(seq.output_tokens.size()) >= seq.req.params.max_new_tokens ||
        seq.seq_len >= caps_.max_seq_len) {
        reason = FinishReason::Length;
        return true;
    }
    return false;
}

void InferenceRuntime::complete_sequence(ActiveSeq& seq, FinishReason reason) {
    std::string tail;
    if (seq.req.params.stream_tokens) {
        tail = seq.detok.flush();
    } else if (tokenizer_ && tokenizer_->is_loaded() && !seq.output_tokens.empty()) {
        tail = tokenizer_->decode(seq.output_tokens, seq.req.params.skip_special_tokens);
    }

    auto on_token = std::move(seq.req.on_token);
    TokenEvent ev;
    ev.request_id = seq.req.request_id;
    ev.token_id = -1;
    ev.text_delta = std::move(tail);
    ev.is_finished = true;
    ev.finish_reason = reason;
    ev.prompt_tokens = static_cast<int>(seq.req.prompt_tokens.size());
    ev.completion_tokens = static_cast<int>(seq.output_tokens.size());

    int32_t slot = seq.slot_id;
    if (uses_framework_kv()) {
        if (seq.reserved_extra_pages > 0) {
            kv_mgr_.unreserve_pages(seq.reserved_extra_pages);
            seq.reserved_extra_pages = 0;
        }
        if (!seq.pages.empty()) {
            kv_mgr_.release_sequence_pages(seq.pages);
            seq.pages.clear();
        }
    }
    backend_->on_slot_freed(slot);
    slot_mgr_.release(slot);
    active_by_slot_[slot].reset();

    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        ++metrics_.completed_requests;
        if (reason == FinishReason::Cancelled) ++metrics_.cancelled_requests;
        metrics_.active_slots = slot_mgr_.active_count();
        metrics_.free_kv_pages = uses_framework_kv() ? kv_mgr_.available_pages() : 0;
    }

    if (on_token) {
        on_token(ev);
    }
}

bool InferenceRuntime::try_admit_and_prefill(bool refill_active) {
    if (!slot_mgr_.has_free()) return false;

    const int free_now = slot_mgr_.free_count();
    SchedulerStateView state;
    state.active_slots = slot_mgr_.active_count();
    state.free_slots = free_now;
    state.max_slots = caps_.max_slots;
    state.free_kv_pages = uses_framework_kv() ? kv_mgr_.available_pages() : 0;
    state.total_kv_pages = uses_framework_kv() ? kv_mgr_.total_pages() : 0;

    std::vector<GenerationRequest> batch_candidates;
    std::vector<GenerationRequest> cancelled_reqs;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (pending_.empty()) return false;

        state.pending_count = static_cast<int>(pending_.size());
        if (!refill_active && !policy_->should_admit_prefill(state, rt_cfg_)) {
            return false;
        }
        if (has_custom_policy_) {
            custom_policy_buf_.clear();
            custom_policy_buf_.reserve(pending_.size());
            for (auto& r : pending_) custom_policy_buf_.push_back(std::move(r));
            pending_.clear();
            policy_->order_pending(custom_policy_buf_, rt_cfg_);
            for (auto& r : custom_policy_buf_) pending_.push_back(std::move(r));
            custom_policy_buf_.clear();
        } else {
            if (pending_dirty_ && pending_.size() > 1) {
                if (rt_cfg_.schedule_policy == SchedulePolicy::SPT) {
                    std::stable_sort(pending_.begin(), pending_.end(), [](const auto& a, const auto& b) {
                        if (a.priority != b.priority) return a.priority > b.priority;
                        return a.prompt_tokens.size() < b.prompt_tokens.size();
                    });
                } else if (rt_cfg_.schedule_policy == SchedulePolicy::LPT) {
                    std::stable_sort(pending_.begin(), pending_.end(), [](const auto& a, const auto& b) {
                        if (a.priority != b.priority) return a.priority > b.priority;
                        return a.prompt_tokens.size() > b.prompt_tokens.size();
                    });
                } else if (!pending_uniform_prio_) {
                    std::stable_sort(pending_.begin(), pending_.end(), [](const auto& a, const auto& b) {
                        return a.priority > b.priority;
                    });
                }
            }
            pending_dirty_ = false;
        }

        const int token_budget = rt_cfg_.prefill_chunk_tokens;
        const int est_prefix_toks = (uses_framework_kv() && rt_cfg_.enable_prefix_cache && caps_.supports_prefix_cache)
                                        ? (kv_mgr_.max_prefix_pages() * caps_.page_size) : 0;
        int used_tokens = 0;
        batch_candidates.reserve(std::min<size_t>(pending_.size(), static_cast<size_t>(free_now)));

        while (!pending_.empty()) {
            auto& req = pending_.front();
            if (req.cancelled && req.cancelled->load(std::memory_order_relaxed)) {
                cancelled_reqs.push_back(std::move(req));
                pending_.pop_front();
                continue;
            }
            if (static_cast<int>(batch_candidates.size()) >= free_now) {
                break;
            }
            int raw_len = std::max(1, static_cast<int>(req.prompt_tokens.size()));
            int est_q_len = (raw_len > est_prefix_toks) ? (raw_len - est_prefix_toks) : raw_len;
            if (!batch_candidates.empty() && used_tokens + est_q_len > token_budget) {
                break;
            }
            used_tokens += est_q_len;
            batch_candidates.push_back(std::move(req));
            pending_.pop_front();
        }
        if (pending_.empty()) {
            pending_uniform_prio_ = true;
        }
    }

    for (auto& req : cancelled_reqs) {
        if (req.on_token) {
            TokenEvent ev;
            ev.request_id = req.request_id;
            ev.is_finished = true;
            ev.finish_reason = FinishReason::Cancelled;
            ev.prompt_tokens = static_cast<int>(req.prompt_tokens.size());
            req.on_token(ev);
        }
    }

    if (batch_candidates.empty()) return false;

    auto& pb = prefill_batch_buf_;
    pb.items.clear();
    pb.total_tokens = 0;
    pb.is_prefix_warmup = false;
    std::vector<int32_t> admitted_slots;
    admitted_slots.reserve(batch_candidates.size());
    std::vector<GenerationRequest> requeue;
    bool requeue_len_changed = false;

    int eff_token_budget = 0;
    for (auto& req : batch_candidates) {
        const size_t orig_prompt_len = req.prompt_tokens.size();
        if (static_cast<int>(req.prompt_tokens.size()) >= caps_.max_seq_len) {
            req.prompt_tokens.resize(static_cast<size_t>(caps_.max_seq_len - 1));
        }
        if (req.prompt_tokens.empty()) {
            req.prompt_tokens.push_back(model_cfg_.bos_token_id >= 0 ? model_cfg_.bos_token_id : 0);
        }

        std::shared_ptr<void> media_handle = req.prepared_media;
        if (!media_handle && caps_.supports_vision && (!req.images.empty() || !req.raw_media.empty())) {
            try {
                media_handle = backend_->prepare_media(req.images, req.raw_media, req.prompt_tokens);
                req.prepared_media = media_handle;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& ex) {
                std::cerr << "[scheduler] admit prepare_media error (req=" << req.request_id
                          << "): " << ex.what() << "\n";
                {
                    std::lock_guard<std::mutex> qlk(queue_mu_);
                    std::lock_guard<std::mutex> mlk(metrics_mu_);
                    metrics_.queued_requests = static_cast<int64_t>(pending_.size()) +
                                               media_inflight_.load(std::memory_order_relaxed);
                    ++metrics_.completed_requests;
                }
                emit_terminal_event(req, FinishReason::Error, static_cast<int>(req.prompt_tokens.size()));
                continue;
            }
        }
        const bool len_changed = (req.prompt_tokens.size() != orig_prompt_len);

        int prompt_len = static_cast<int>(req.prompt_tokens.size());
        std::vector<int32_t> seq_pages;
        int cached_prefix = 0;
        int prompt_extra = 0;
        int future_reserve = 0;
        if (uses_framework_kv()) {
            if (rt_cfg_.enable_prefix_cache && caps_.supports_prefix_cache) {
                cached_prefix = kv_mgr_.match_prefix(req.prompt_tokens, seq_pages);
            }
            const int prompt_pages_needed = pages_needed_for_tokens(prompt_len);
            prompt_extra = std::max(0, prompt_pages_needed - static_cast<int>(seq_pages.size()));

            const int64_t desired_total = static_cast<int64_t>(prompt_len) +
                                          static_cast<int64_t>(req.params.max_new_tokens);
            const int64_t capped_total = std::min<int64_t>(static_cast<int64_t>(caps_.max_seq_len), desired_total);
            const int max_kv_len = static_cast<int>(std::max<int64_t>(prompt_len, capped_total - 1));
            const int total_pages_needed = rt_cfg_.zero_preemption
                ? pages_needed_for_tokens(max_kv_len)
                : prompt_pages_needed;
            const int extra_pages_needed = std::max(0, total_pages_needed - static_cast<int>(seq_pages.size()));
            future_reserve = std::max(0, extra_pages_needed - prompt_extra);

            if (!kv_mgr_.can_allocate(extra_pages_needed)) {
                kv_mgr_.release_sequence_pages(seq_pages);
                if (slot_mgr_.active_count() == 0 && admitted_slots.empty()) {
                    // Impossible to satisfy even in an empty pool — fail fast instead of livelocking
                    {
                        std::lock_guard<std::mutex> lk(metrics_mu_);
                        ++metrics_.completed_requests;
                        ++metrics_.kv_preemptions;
                    }
                    if (req.on_token) {
                        TokenEvent ev;
                        ev.request_id = req.request_id;
                        ev.is_finished = true;
                        ev.finish_reason = FinishReason::Error;
                        ev.prompt_tokens = prompt_len;
                        req.on_token(ev);
                    }
                } else {
                    if (len_changed) requeue_len_changed = true;
                    requeue.push_back(std::move(req));
                }
                continue;
            }
        }

        int uncached_len = prompt_len - cached_prefix;
        int eff_len = 0;
        try {
            eff_len = backend_->estimate_effective_prefill_tokens(uncached_len, media_handle);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& ex) {
            std::cerr << "[scheduler] estimate_effective_prefill_tokens error (req=" << req.request_id
                      << "): " << ex.what() << "\n";
            if (uses_framework_kv()) kv_mgr_.release_sequence_pages(seq_pages);
            {
                std::lock_guard<std::mutex> qlk(queue_mu_);
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                metrics_.queued_requests = static_cast<int64_t>(pending_.size()) +
                                           media_inflight_.load(std::memory_order_relaxed);
                metrics_.free_kv_pages = uses_framework_kv() ? kv_mgr_.available_pages() : 0;
                ++metrics_.completed_requests;
            }
            emit_terminal_event(req, FinishReason::Error, prompt_len);
            continue;
        }
        if (!admitted_slots.empty() && eff_token_budget + eff_len > rt_cfg_.prefill_chunk_tokens) {
            if (uses_framework_kv()) kv_mgr_.release_sequence_pages(seq_pages);
            if (len_changed) requeue_len_changed = true;
            requeue.push_back(std::move(req));
            continue;
        }

        if (uses_framework_kv()) {
            if (prompt_extra > 0) {
                auto alloc = kv_mgr_.alloc_pages(prompt_extra);
                seq_pages.insert(seq_pages.end(), alloc.begin(), alloc.end());
            }
            if (future_reserve > 0) {
                kv_mgr_.reserve_pages(future_reserve);
            }
        }

        int32_t slot = slot_mgr_.acquire();
        backend_->on_slot_allocated(slot);

        auto seq = std::make_unique<ActiveSeq>(tokenizer_, req.params.skip_special_tokens);
        seq->slot_id = slot;
        seq->pages = std::move(seq_pages);
        seq->reserved_extra_pages = future_reserve;
        seq->cached_prefix_len = cached_prefix;
        seq->seq_len = prompt_len;
        seq->req = std::move(req);

        PrefillItem item;
        item.request_id = seq->req.request_id;
        item.slot_id = slot;
        item.token_ids = seq->req.prompt_tokens.data() + cached_prefix;
        item.num_tokens = prompt_len - cached_prefix;
        item.position_offset = cached_prefix;
        item.page_ids = seq->pages.empty() ? nullptr : seq->pages.data();
        item.num_pages = static_cast<int>(seq->pages.size());
        item.media_handle = std::move(media_handle);
        item.params = &seq->req.params;

        pb.total_tokens += item.num_tokens;
        pb.items.push_back(item);
        eff_token_budget += eff_len;

        active_by_slot_[slot] = std::move(seq);
        admitted_slots.push_back(slot);
    }

    if (!requeue.empty()) {
        std::lock_guard<std::mutex> lk(queue_mu_);
        for (size_t i = requeue.size(); i > 0; --i) {
            auto& r = requeue[i - 1];
            if (pending_.empty()) {
                pending_uniform_prio_ = true;
                pending_ref_prio_ = r.priority;
            } else if (pending_uniform_prio_ && r.priority != pending_ref_prio_) {
                pending_uniform_prio_ = false;
            }
            pending_.push_front(std::move(r));
        }
        if (requeue_len_changed && rt_cfg_.schedule_policy != SchedulePolicy::FIFO) {
            pending_dirty_ = true;
        }
    }

    if (pb.items.empty()) return false;

    next_tokens_buf_.clear();
    const int prefill_rid = batch_router_.resolve_prefill(pb);
    auto t0 = std::chrono::steady_clock::now();
    if (prefill_rid >= 0) {
        batch_router_.dispatch_prefill(prefill_rid, pb, next_tokens_buf_, nullptr);
    } else {
        backend_->prefill(pb, next_tokens_buf_, nullptr);
    }
    double prefill_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        ++metrics_.prefill_batches;
        metrics_.total_prefill_tokens += pb.total_tokens;
        metrics_.total_prefill_sec += prefill_sec;
        if (prefill_rid >= 0 && prefill_rid < static_cast<int>(metrics_.pipeline_routes.size())) {
            auto& pr = metrics_.pipeline_routes[static_cast<size_t>(prefill_rid)];
            ++pr.prefill_batches;
            pr.prefill_tokens += pb.total_tokens;
            pr.prefill_sec += prefill_sec;
        }
        metrics_.active_slots = slot_mgr_.active_count();
        metrics_.free_kv_pages = uses_framework_kv() ? kv_mgr_.available_pages() : 0;
    }

    for (size_t i = 0; i < admitted_slots.size(); ++i) {
        auto& seq = *active_by_slot_[admitted_slots[i]];
        int32_t tok = (i < next_tokens_buf_.size()) ? next_tokens_buf_[i] : 0;
        seq.last_token = tok;
        seq.output_tokens.push_back(tok);
        seq.seq_len += 1;

        FinishReason reason = FinishReason::None;
        bool done = check_stop_conditions(seq, tok, reason);
        if (seq.req.params.stream_tokens) {
            std::string delta = seq.detok.push(tok);
            if (seq.req.on_token && reason != FinishReason::Cancelled) {
                TokenEvent ev;
                ev.request_id = seq.req.request_id;
                ev.token_id = tok;
                ev.text_delta = std::move(delta);
                ev.is_finished = false;
                ev.prompt_tokens = static_cast<int>(seq.req.prompt_tokens.size());
                ev.completion_tokens = static_cast<int>(seq.output_tokens.size());
                seq.req.on_token(ev);
            }
        }
        if (done) complete_sequence(seq, reason);
    }
    return true;
}

void InferenceRuntime::run_one_decode_step() {
    const auto& slots = slot_mgr_.active_slots();
    if (slots.empty()) return;

    cancelled_slots_buf_.clear();
    for (int32_t s : slots) {
        auto& seq = *active_by_slot_[s];
        if (seq.req.cancelled && seq.req.cancelled->load(std::memory_order_relaxed)) {
            cancelled_slots_buf_.push_back(s);
        }
    }
    for (int32_t s : cancelled_slots_buf_) {
        complete_sequence(*active_by_slot_[s], FinishReason::Cancelled);
    }

    const auto& cur_slots = slot_mgr_.active_slots();
    const int active_b = static_cast<int>(cur_slots.size());
    if (active_b == 0) return;

    // Reuse DecodeBatch vectors across steps -> ZERO heap malloc/free per decode step!
    auto& db = decode_batch_buf_;
    db.active_batch = active_b;
    db.bucket_batch = select_bucket(active_b);
    db.slot_ids.clear();
    db.input_token_ids.clear();
    db.seq_lens.clear();
    db.params.clear();
    db.kv_indptr.clear();
    db.kv_indices.clear();
    db.kv_last_page_len.clear();
    db.kv_indptr.push_back(0);

    const bool use_kv = uses_framework_kv();
    for (int32_t s : cur_slots) {
        auto& seq = *active_by_slot_[s];
        if (use_kv) {
            int need_pages = pages_needed_for_tokens(seq.seq_len);
            while (static_cast<int>(seq.pages.size()) < need_pages) {
                if (seq.reserved_extra_pages > 0) {
                    seq.pages.push_back(kv_mgr_.alloc_reserved_page());
                    --seq.reserved_extra_pages;
                } else {
                    if (!kv_mgr_.can_allocate(1)) {
                        {
                            std::lock_guard<std::mutex> lk(metrics_mu_);
                            ++metrics_.kv_preemptions;
                        }
                        complete_sequence(seq, FinishReason::Error);
                        return;
                    }
                    seq.pages.push_back(kv_mgr_.alloc_page());
                }
            }
            db.kv_indices.insert(db.kv_indices.end(), seq.pages.begin(), seq.pages.end());
            db.kv_indptr.push_back(static_cast<int32_t>(db.kv_indices.size()));
            db.kv_last_page_len.push_back(((seq.seq_len - 1) % caps_.page_size) + 1);
        } else {
            db.kv_indptr.push_back(0);
            db.kv_last_page_len.push_back(0);
        }

        db.slot_ids.push_back(s);
        db.input_token_ids.push_back(seq.last_token);
        db.seq_lens.push_back(seq.seq_len);
        db.params.push_back(&seq.req.params);
    }

    next_tokens_buf_.clear();
    const int decode_rid = batch_router_.resolve_decode(db);
    auto t0 = std::chrono::steady_clock::now();
    if (decode_rid >= 0) {
        batch_router_.dispatch_decode(decode_rid, db, next_tokens_buf_, nullptr);
    } else {
        backend_->decode_step(db, next_tokens_buf_, nullptr);
    }
    double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        ++metrics_.decode_steps;
        metrics_.total_decode_tokens += active_b;
        metrics_.total_decode_sec += dec_sec;
        if (decode_rid >= 0 && decode_rid < static_cast<int>(metrics_.pipeline_routes.size())) {
            auto& pr = metrics_.pipeline_routes[static_cast<size_t>(decode_rid)];
            ++pr.decode_steps;
            pr.decode_tokens += active_b;
            pr.decode_sec += dec_sec;
        }
        metrics_.sum_active_slots_over_steps += static_cast<double>(active_b);
        metrics_.free_kv_pages = use_kv ? kv_mgr_.available_pages() : 0;
    }

    step_slots_buf_.assign(db.slot_ids.begin(), db.slot_ids.end());
    for (int i = 0; i < active_b; ++i) {
        auto& seq = *active_by_slot_[step_slots_buf_[i]];
        int32_t tok = (i < static_cast<int>(next_tokens_buf_.size())) ? next_tokens_buf_[i] : 0;
        seq.last_token = tok;
        seq.output_tokens.push_back(tok);
        seq.seq_len += 1;

        FinishReason reason = FinishReason::None;
        bool done = check_stop_conditions(seq, tok, reason);

        if (seq.req.params.stream_tokens) {
            std::string delta = seq.detok.push(tok);
            if (seq.req.on_token && reason != FinishReason::Cancelled) {
                TokenEvent ev;
                ev.request_id = seq.req.request_id;
                ev.token_id = tok;
                ev.text_delta = std::move(delta);
                ev.is_finished = false;
                ev.prompt_tokens = static_cast<int>(seq.req.prompt_tokens.size());
                ev.completion_tokens = static_cast<int>(seq.output_tokens.size());
                seq.req.on_token(ev);
            }
        }
        if (done) complete_sequence(seq, reason);
    }
}

void InferenceRuntime::worker_loop() {
    while (!stop_requested_.load(std::memory_order_relaxed)) {
        if (slot_mgr_.active_count() == 0) {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return stop_requested_.load(std::memory_order_relaxed) || !pending_.empty();
            });
            if (stop_requested_.load(std::memory_order_relaxed)) break;
        }

        {
            std::lock_guard<std::mutex> step_lk(step_mu_);
            bool refill_active = false;
            while (slot_mgr_.has_free()) {
                // Once a refill cycle starts (or active_slots==0 / free>=wm), keep filling all
                // remaining free slots down to 0 so no tail slots stay stranded across waves!
                if (caps_.supports_vision && has_media_inflight()) {
                    const int wm = rt_cfg_.effective_refill_watermark();
                    if (refill_active || slot_mgr_.active_count() == 0 || slot_mgr_.free_count() >= wm) {
                        const int free_now = slot_mgr_.free_count();
                        const int chunk_budget = rt_cfg_.prefill_chunk_tokens;
                        auto chunk_ready = [&]() {
                            if (stop_requested_.load(std::memory_order_relaxed) || !has_media_inflight()) return true;
                            if (static_cast<int>(pending_.size()) >= free_now) return true;
                            int tok_sum = 0;
                            for (const auto& r : pending_) {
                                try {
                                    tok_sum += backend_->estimate_effective_prefill_tokens(
                                        static_cast<int>(r.prompt_tokens.size()), r.prepared_media);
                                } catch (const std::bad_alloc&) {
                                    throw;
                                } catch (const std::exception&) {
                                    // Defer error isolation to try_admit_and_prefill() outside queue_mu_.
                                    return true;
                                }
                                if (tok_sum >= chunk_budget) return true;
                            }
                            return false;
                        };
                        std::unique_lock<std::mutex> qlk(queue_mu_);
                        if (!chunk_ready()) {
                            queue_cv_.wait_for(qlk, std::chrono::milliseconds(5), chunk_ready);
                            if (stop_requested_.load(std::memory_order_relaxed)) break;
                            if (!chunk_ready()) continue;
                        }
                    }
                }
                if (try_admit_and_prefill(refill_active)) {
                    refill_active = true;
                    continue;
                }
                break;
            }
            if (slot_mgr_.active_count() > 0) {
                run_one_decode_step();
            }
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            metrics_.queued_requests = static_cast<int64_t>(pending_.size()) +
                                       media_inflight_.load(std::memory_order_relaxed);
        }
    }

    while (slot_mgr_.active_count() > 0) {
        int32_t s = slot_mgr_.active_slots().back();
        complete_sequence(*active_by_slot_[s], FinishReason::Cancelled);
    }
    std::deque<GenerationRequest> leftover_pending;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        leftover_pending.swap(pending_);
        pending_dirty_ = false;
        pending_uniform_prio_ = true;
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        metrics_.queued_requests = media_inflight_.load(std::memory_order_relaxed);
    }
    for (auto& req : leftover_pending) {
        emit_terminal_event(req, FinishReason::Cancelled, static_cast<int>(req.prompt_tokens.size()));
    }
}

} // namespace anon
