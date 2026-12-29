#pragma once

#include "anon/backend.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace anon {

// ============================================================================
// Ultra-Fast Batch-Size Pipeline Router
// - Validates non-overlapping [min_batch, max_batch] intervals at startup
// - Decode hot path: inline O(1) L1-resident direct LUT (`int16_t decode_lut_[bs]`,
//   4 KB for max_slots=2048 -> ~1 ns, zero cross-TU call, zero branch loop)
// - Prefill / overflow path: cache-line-packed sorted `CompactRange` (12 B/entry,
//   5 ranges per 64B cache line): linear scan for <=16 routes, O(log K) binary search above
// - Partitions `decode_buckets` cleanly per route during warmup()
// ============================================================================
class BatchPipelineRouter {
public:
    BatchPipelineRouter() = default;

    void clear();
    void configure(std::vector<BatchPipelineRoute> routes, int max_slots);

    bool empty() const noexcept { return routes_.empty(); }
    size_t num_routes() const noexcept { return routes_.size(); }
    const std::vector<BatchPipelineRoute>& routes() const noexcept { return routes_; }

    // Compute the subset of `decode_buckets` that can ever reach `route_idx`
    std::vector<int> matched_buckets_for(size_t route_idx, const std::vector<int>& decode_buckets) const;

    // Invoke each route's `warmup_fn` (or `sub_backend->warmup`) with its matched bucket subset
    void warmup_routes(const std::vector<int>& decode_buckets);

    // Inline O(1) decode route resolution (-1 -> fallback to default backend decode_step)
    inline int resolve_decode(const DecodeBatch& batch) const noexcept {
        if (!has_decode_routes_) return -1;
        const int key = (decode_match_mode_ == BatchMatchMode::BucketBatch)
                            ? batch.bucket_batch
                            : batch.active_batch;
        if (key < 1) return -1;
        if (static_cast<size_t>(key) < decode_lut_.size()) {
            return static_cast<int>(decode_lut_[static_cast<size_t>(key)]);
        }
        return lookup_sorted_ranges(decode_ranges_, key);
    }

    // Inline cache-friendly prefill route resolution (-1 -> fallback to default backend prefill)
    inline int resolve_prefill(const PrefillBatch& batch) const noexcept {
        if (!has_prefill_routes_) return -1;
        const int key = (prefill_match_mode_ == BatchMatchMode::BucketBatch)
                            ? batch.total_tokens
                            : static_cast<int>(batch.items.size());
        if (key < 1) return -1;
        return lookup_sorted_ranges(prefill_ranges_, key);
    }

    inline void dispatch_decode(int route_idx, const DecodeBatch& batch,
                                std::vector<int32_t>& out_next_tokens,
                                StepProfile* opt_profile = nullptr) const {
        const auto& r = routes_[static_cast<size_t>(route_idx)];
        if (r.decode_fn) {
            r.decode_fn(batch, out_next_tokens, opt_profile);
        } else if (r.sub_backend) {
            r.sub_backend->decode_step(batch, out_next_tokens, opt_profile);
        }
    }

    inline void dispatch_prefill(int route_idx, const PrefillBatch& batch,
                                 std::vector<int32_t>& out_next_tokens,
                                 StepProfile* opt_profile = nullptr) const {
        const auto& r = routes_[static_cast<size_t>(route_idx)];
        if (r.prefill_fn) {
            r.prefill_fn(batch, out_next_tokens, opt_profile);
        } else if (r.sub_backend) {
            r.sub_backend->prefill(batch, out_next_tokens, opt_profile);
        }
    }

private:
    struct CompactRange {
        int min_b = 1;
        int max_b = 0; // Already normalized to INT_MAX when unbounded
        int16_t route_idx = -1;
    };

    static inline int lookup_sorted_ranges(const std::vector<CompactRange>& ranges, int key) noexcept {
        const size_t n = ranges.size();
        if (n <= 16) {
            // Contiguous sorted scan in a few cache lines beats binary search for small K
            for (size_t i = 0; i < n; ++i) {
                const auto& r = ranges[i];
                if (key < r.min_b) return -1;
                if (key <= r.max_b) return static_cast<int>(r.route_idx);
            }
            return -1;
        }
        // Binary search O(log K) for large route tables
        size_t lo = 0, hi = n;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (ranges[mid].min_b <= key) lo = mid + 1;
            else hi = mid;
        }
        if (lo == 0) return -1;
        const auto& cand = ranges[lo - 1];
        return (key <= cand.max_b) ? static_cast<int>(cand.route_idx) : -1;
    }

    std::vector<BatchPipelineRoute> routes_;

    bool has_decode_routes_ = false;
    bool has_prefill_routes_ = false;
    BatchMatchMode decode_match_mode_ = BatchMatchMode::ActiveBatch;
    BatchMatchMode prefill_match_mode_ = BatchMatchMode::ActiveBatch;

    // Direct O(1) L1-resident LUT for decode batch sizes [0..max_slots]; -1 = fallback
    std::vector<int16_t> decode_lut_;
    std::vector<CompactRange> decode_ranges_;
    std::vector<CompactRange> prefill_ranges_;
};

// ============================================================================
// CompositeBatchBackend — Compose Multiple Independent IModelBackends by Batch Range
// Ideal when small-batch and large-batch use completely separate backend classes.
// ============================================================================
class CompositeBatchBackend final : public IModelBackend {
public:
    void add_range(
        std::string name,
        int min_batch,
        int max_batch,
        std::unique_ptr<IModelBackend> backend,
        BatchMatchMode match_mode = BatchMatchMode::ActiveBatch);

    HardwareTarget target_hardware() const override;

    ModelCapabilities init(
        int device_id,
        const ModelConfig& model_cfg,
        const RuntimeConfig& rt_cfg,
        WeightStore& weights) override;

    std::vector<BatchPipelineRoute> register_batch_pipelines() override;

    void on_slot_allocated(int32_t slot_id) override;
    void on_slot_freed(int32_t slot_id) override;

    std::shared_ptr<void> prepare_media(
        const std::vector<DecodedImage>& images,
        const std::vector<std::vector<uint8_t>>& raw_media_bytes,
        std::vector<int32_t>& prompt_tokens_inout) override;

    int estimate_effective_prefill_tokens(
        int raw_prompt_tokens,
        const std::shared_ptr<void>& media_handle) const override;

    void prefill(
        const PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        StepProfile* opt_profile = nullptr) override;

    void decode_step(
        const DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        StepProfile* opt_profile = nullptr) override;

private:
    struct Entry {
        std::string name;
        int min_batch = 1;
        int max_batch = 0;
        BatchMatchMode match_mode = BatchMatchMode::ActiveBatch;
        std::unique_ptr<IModelBackend> backend;
    };

    std::vector<Entry> entries_;
};

} // namespace anon
