#include "anon/batch_router.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace anon {

namespace {

bool route_handles_decode(const BatchPipelineRoute& r) {
    return static_cast<bool>(r.decode_fn) || r.sub_backend != nullptr;
}

bool route_handles_prefill(const BatchPipelineRoute& r) {
    return static_cast<bool>(r.prefill_fn) || r.sub_backend != nullptr;
}

int eff_upper(int max_batch) {
    return (max_batch <= 0) ? std::numeric_limits<int>::max() : max_batch;
}

bool ranges_overlap(int lo1, int hi1, int lo2, int hi2) {
    return std::max(lo1, lo2) <= std::min(hi1, hi2);
}

void validate_route_set(
    const std::vector<BatchPipelineRoute>& routes,
    const std::vector<int>& idxs,
    const char* stage_name,
    BatchMatchMode& out_mode) {
    if (idxs.empty()) return;
    out_mode = routes[idxs[0]].match_mode;
    for (size_t i = 0; i < idxs.size(); ++i) {
        const auto& a = routes[idxs[i]];
        if (a.match_mode != out_mode) {
            throw std::invalid_argument(
                std::string("BatchPipelineRouter: mixed BatchMatchMode across ") +
                stage_name + " routes ('" + routes[idxs[0]].name + "' vs '" + a.name + "')");
        }
        for (size_t j = i + 1; j < idxs.size(); ++j) {
            const auto& b = routes[idxs[j]];
            if (ranges_overlap(a.min_batch, eff_upper(a.max_batch),
                               b.min_batch, eff_upper(b.max_batch))) {
                throw std::invalid_argument(
                    std::string("BatchPipelineRouter: overlapping ") + stage_name +
                    " batch ranges between '" + a.name + "' [" +
                    std::to_string(a.min_batch) + ", " +
                    (a.max_batch <= 0 ? "inf" : std::to_string(a.max_batch)) +
                    "] and '" + b.name + "' [" +
                    std::to_string(b.min_batch) + ", " +
                    (b.max_batch <= 0 ? "inf" : std::to_string(b.max_batch)) + "]");
            }
        }
    }
}

} // namespace

// ============================================================================
// BatchPipelineRouter
// ============================================================================
void BatchPipelineRouter::clear() {
    routes_.clear();
    has_decode_routes_ = false;
    has_prefill_routes_ = false;
    decode_match_mode_ = BatchMatchMode::ActiveBatch;
    prefill_match_mode_ = BatchMatchMode::ActiveBatch;
    decode_lut_.clear();
    decode_ranges_.clear();
    prefill_ranges_.clear();
}

void BatchPipelineRouter::configure(std::vector<BatchPipelineRoute> routes, int max_slots) {
    clear();
    if (routes.empty()) return;
    if (routes.size() > static_cast<size_t>(std::numeric_limits<int16_t>::max())) {
        throw std::invalid_argument("BatchPipelineRouter: too many routes (max 32767)");
    }

    std::vector<int> decode_idxs;
    std::vector<int> prefill_idxs;

    for (size_t i = 0; i < routes.size(); ++i) {
        auto& r = routes[i];
        if (r.name.empty()) {
            r.name = "pipeline_" + std::to_string(i);
        }
        if (r.min_batch < 1) {
            throw std::invalid_argument(
                "BatchPipelineRouter: route '" + r.name + "' has invalid min_batch=" +
                std::to_string(r.min_batch) + " (must be >= 1)");
        }
        if (r.max_batch > 0 && r.max_batch < r.min_batch) {
            throw std::invalid_argument(
                "BatchPipelineRouter: route '" + r.name + "' has max_batch (" +
                std::to_string(r.max_batch) + ") < min_batch (" +
                std::to_string(r.min_batch) + ")");
        }
        const bool has_dec = route_handles_decode(r);
        const bool has_pre = route_handles_prefill(r);
        if (!has_dec && !has_pre) {
            throw std::invalid_argument(
                "BatchPipelineRouter: route '" + r.name +
                "' must specify decode_fn, prefill_fn, or sub_backend");
        }
        if (has_dec) decode_idxs.push_back(static_cast<int>(i));
        if (has_pre) prefill_idxs.push_back(static_cast<int>(i));
    }

    validate_route_set(routes, decode_idxs, "decode", decode_match_mode_);
    validate_route_set(routes, prefill_idxs, "prefill", prefill_match_mode_);

    routes_ = std::move(routes);
    has_decode_routes_ = !decode_idxs.empty();
    has_prefill_routes_ = !prefill_idxs.empty();

    // Build sorted compact ranges (12B/entry, cache-line packed)
    decode_ranges_.reserve(decode_idxs.size());
    for (int rid : decode_idxs) {
        const auto& r = routes_[static_cast<size_t>(rid)];
        decode_ranges_.push_back({r.min_batch, eff_upper(r.max_batch), static_cast<int16_t>(rid)});
    }
    std::sort(decode_ranges_.begin(), decode_ranges_.end(),
              [](const CompactRange& a, const CompactRange& b) { return a.min_b < b.min_b; });

    prefill_ranges_.reserve(prefill_idxs.size());
    for (int rid : prefill_idxs) {
        const auto& r = routes_[static_cast<size_t>(rid)];
        prefill_ranges_.push_back({r.min_batch, eff_upper(r.max_batch), static_cast<int16_t>(rid)});
    }
    std::sort(prefill_ranges_.begin(), prefill_ranges_.end(),
              [](const CompactRange& a, const CompactRange& b) { return a.min_b < b.min_b; });

    // Build O(1) L1-resident direct LUT for decode batch sizes [0..max_slots]
    const int lut_max = std::max(1, max_slots);
    decode_lut_.assign(static_cast<size_t>(lut_max + 1), int16_t{-1});
    for (const auto& cr : decode_ranges_) {
        const int lo = cr.min_b;
        const int hi = std::min(cr.max_b, lut_max);
        for (int b = lo; b <= hi; ++b) {
            decode_lut_[static_cast<size_t>(b)] = cr.route_idx;
        }
    }
}

std::vector<int> BatchPipelineRouter::matched_buckets_for(
    size_t route_idx, const std::vector<int>& decode_buckets) const {
    std::vector<int> out;
    if (route_idx >= routes_.size()) return out;
    const auto& r = routes_[route_idx];
    const int lo = r.min_batch;
    const int hi = eff_upper(r.max_batch);

    int prev_b = 0;
    for (int b : decode_buckets) {
        if (b <= 0) continue;
        bool match = false;
        if (r.match_mode == BatchMatchMode::BucketBatch) {
            match = (b >= lo && b <= hi);
        } else {
            // ActiveBatch: bucket `b` covers active sizes in [prev_b + 1, b]
            const int act_lo = prev_b + 1;
            const int act_hi = b;
            match = ranges_overlap(act_lo, act_hi, lo, hi);
        }
        if (match) out.push_back(b);
        prev_b = b;
    }
    return out;
}

void BatchPipelineRouter::warmup_routes(const std::vector<int>& decode_buckets) {
    for (size_t i = 0; i < routes_.size(); ++i) {
        const auto& r = routes_[i];
        if (!r.warmup_fn && !r.sub_backend) continue;
        auto matched = matched_buckets_for(i, decode_buckets);
        if (matched.empty() && route_handles_decode(r)) continue;
        if (r.warmup_fn) {
            r.warmup_fn(matched);
        } else if (r.sub_backend) {
            r.sub_backend->warmup(matched);
        }
    }
}

// ============================================================================
// CompositeBatchBackend
// ============================================================================
void CompositeBatchBackend::add_range(
    std::string name,
    int min_batch,
    int max_batch,
    std::unique_ptr<IModelBackend> backend,
    BatchMatchMode match_mode) {
    if (!backend) {
        throw std::invalid_argument("CompositeBatchBackend: sub-backend must not be null");
    }
    Entry e;
    e.name = std::move(name);
    e.min_batch = min_batch;
    e.max_batch = max_batch;
    e.match_mode = match_mode;
    e.backend = std::move(backend);
    entries_.push_back(std::move(e));
}

HardwareTarget CompositeBatchBackend::target_hardware() const {
    for (const auto& e : entries_) {
        HardwareTarget hw = e.backend->target_hardware();
        if (!hw.empty()) return hw;
    }
    return {};
}

ModelCapabilities CompositeBatchBackend::init(
    int device_id,
    const ModelConfig& model_cfg,
    const RuntimeConfig& rt_cfg,
    WeightStore& weights) {
    if (entries_.empty()) {
        throw std::runtime_error("CompositeBatchBackend: no batch-range backends registered");
    }
    ModelCapabilities merged = entries_[0].backend->init(device_id, model_cfg, rt_cfg, weights);
    for (size_t i = 1; i < entries_.size(); ++i) {
        ModelCapabilities c = entries_[i].backend->init(device_id, model_cfg, rt_cfg, weights);
        if (merged.kv_management != c.kv_management) {
            throw std::runtime_error("CompositeBatchBackend: all sub-backends must share the same KvManagement mode");
        }
        if (c.max_slots > 0 && (merged.max_slots <= 0 || c.max_slots < merged.max_slots)) {
            merged.max_slots = c.max_slots;
        }
        if (c.max_seq_len > 0 && (merged.max_seq_len <= 0 || c.max_seq_len < merged.max_seq_len)) {
            merged.max_seq_len = c.max_seq_len;
        }
        if (merged.kv_management == KvManagement::FrameworkPaged) {
            if (c.page_size > 0 && merged.page_size > 0 && c.page_size != merged.page_size) {
                throw std::runtime_error("CompositeBatchBackend: sub-backends must agree on KV page_size");
            }
            if (c.num_kv_pages > 0 && (merged.num_kv_pages <= 0 || c.num_kv_pages < merged.num_kv_pages)) {
                merged.num_kv_pages = c.num_kv_pages;
            }
        }
        merged.supports_prefix_cache = merged.supports_prefix_cache && c.supports_prefix_cache;
        merged.supports_vision = merged.supports_vision || c.supports_vision;
    }
    return merged;
}

std::vector<BatchPipelineRoute> CompositeBatchBackend::register_batch_pipelines() {
    std::vector<BatchPipelineRoute> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) {
        BatchPipelineRoute r;
        r.name = e.name;
        r.min_batch = e.min_batch;
        r.max_batch = e.max_batch;
        r.match_mode = e.match_mode;
        r.sub_backend = e.backend.get();
        out.push_back(std::move(r));
    }
    return out;
}

void CompositeBatchBackend::on_slot_allocated(int32_t slot_id) {
    for (auto& e : entries_) e.backend->on_slot_allocated(slot_id);
}

void CompositeBatchBackend::on_slot_freed(int32_t slot_id) {
    for (auto& e : entries_) e.backend->on_slot_freed(slot_id);
}

std::shared_ptr<void> CompositeBatchBackend::prepare_media(
    const std::vector<DecodedImage>& images,
    const std::vector<std::vector<uint8_t>>& raw_media_bytes,
    std::vector<int32_t>& prompt_tokens_inout) {
    for (auto& e : entries_) {
        auto h = e.backend->prepare_media(images, raw_media_bytes, prompt_tokens_inout);
        if (h) return h;
    }
    return nullptr;
}

int CompositeBatchBackend::estimate_effective_prefill_tokens(
    int raw_prompt_tokens,
    const std::shared_ptr<void>& media_handle) const {
    return entries_.empty()
        ? raw_prompt_tokens
        : entries_[0].backend->estimate_effective_prefill_tokens(raw_prompt_tokens, media_handle);
}

void CompositeBatchBackend::prefill(
    const PrefillBatch& batch,
    std::vector<int32_t>& out_next_tokens,
    StepProfile* opt_profile) {
    entries_[0].backend->prefill(batch, out_next_tokens, opt_profile);
}

void CompositeBatchBackend::decode_step(
    const DecodeBatch& batch,
    std::vector<int32_t>& out_next_tokens,
    StepProfile* opt_profile) {
    entries_[0].backend->decode_step(batch, out_next_tokens, opt_profile);
}

} // namespace anon
