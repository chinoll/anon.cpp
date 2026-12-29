#include "anon/kv_cache.hpp"

#include <algorithm>
#include <stdexcept>

namespace anon {

// ============================================================================
// PagedKvManager
// ============================================================================
void PagedKvManager::init(int num_total_pages, int page_size) {
    total_pages_ = std::max(0, num_total_pages);
    page_size_ = std::max(1, page_size);
    reset();
}

void PagedKvManager::reset() {
    prefix_table_.clear();
    max_prefix_pages_ = 0;
    reserved_pages_ = 0;
    ref_counts_.assign(static_cast<size_t>(total_pages_), 0);
    free_list_.clear();
    free_list_.reserve(static_cast<size_t>(total_pages_));
    // Push in reverse order so page 0 is allocated first
    for (int i = total_pages_ - 1; i >= 0; --i) {
        free_list_.push_back(i);
    }
}

void PagedKvManager::reserve_pages(int count) {
    if (count < 0 || available_pages() < count) {
        throw std::runtime_error("PagedKvManager: insufficient available pages to reserve (requested=" +
                                 std::to_string(count) + ", available=" + std::to_string(available_pages()) + ")");
    }
    reserved_pages_ += count;
}

void PagedKvManager::unreserve_pages(int count) {
    if (count <= 0) return;
    reserved_pages_ = std::max(0, reserved_pages_ - count);
}

int32_t PagedKvManager::alloc_reserved_page() {
    if (reserved_pages_ <= 0 || free_list_.empty()) {
        throw std::runtime_error("PagedKvManager: no reserved KV page available");
    }
    --reserved_pages_;
    int32_t pid = free_list_.back();
    free_list_.pop_back();
    ref_counts_[pid] = 1;
    return pid;
}

int32_t PagedKvManager::alloc_page() {
    if (available_pages() <= 0 || free_list_.empty()) {
        throw std::runtime_error("PagedKvManager: out of unreserved KV pages");
    }
    int32_t pid = free_list_.back();
    free_list_.pop_back();
    ref_counts_[pid] = 1;
    return pid;
}

std::vector<int32_t> PagedKvManager::alloc_pages(int count) {
    if (count < 0 || available_pages() < count) {
        throw std::runtime_error("PagedKvManager: insufficient free pages (requested=" +
                                 std::to_string(count) + ", available=" + std::to_string(available_pages()) + ")");
    }
    std::vector<int32_t> pages;
    pages.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) pages.push_back(alloc_page());
    return pages;
}

void PagedKvManager::free_page(int32_t page_id) {
    if (page_id < 0 || page_id >= total_pages_) return;
    if (ref_counts_[page_id] <= 0) return;
    --ref_counts_[page_id];
    if (ref_counts_[page_id] == 0) {
        free_list_.push_back(page_id);
    }
}

void PagedKvManager::free_pages(const std::vector<int32_t>& pages) {
    for (int32_t pid : pages) free_page(pid);
}

void PagedKvManager::register_prefix_pages(
    const std::vector<int32_t>& full_page_prefix_tokens,
    const std::vector<int32_t>& page_ids) {
    if (full_page_prefix_tokens.empty() || page_ids.empty()) return;
    if (static_cast<int>(full_page_prefix_tokens.size()) !=
        static_cast<int>(page_ids.size()) * page_size_) {
        throw std::runtime_error("PagedKvManager: prefix tokens must be an exact multiple of page_size");
    }

    // Register every page-aligned sub-prefix [1..P] so partial prefix matches also hit!
    const int num_p = static_cast<int>(page_ids.size());
    for (int p = 1; p <= num_p; ++p) {
        PrefixKey key;
        key.tokens.assign(full_page_prefix_tokens.begin(),
                          full_page_prefix_tokens.begin() + static_cast<ptrdiff_t>(p * page_size_));
        if (prefix_table_.find(key) == prefix_table_.end()) {
            std::vector<int32_t> sub(page_ids.begin(), page_ids.begin() + p);
            // Pin each page with an extra refcount owned by the prefix cache table
            if (p == num_p) {
                for (int32_t pid : sub) {
                    if (pid >= 0 && pid < total_pages_ && ref_counts_[pid] == 0) {
                        ref_counts_[pid] = 1;
                    }
                }
            }
            prefix_table_.emplace(std::move(key), std::move(sub));
        }
    }
    if (num_p > max_prefix_pages_) max_prefix_pages_ = num_p;
}

int PagedKvManager::match_prefix(
    const std::vector<int32_t>& prompt_tokens,
    std::vector<int32_t>& out_page_ids) {
    if (prefix_table_.empty() || static_cast<int>(prompt_tokens.size()) <= page_size_) {
        return 0;
    }
    // Leave at least 1 uncached token so prefill still computes the first next-token logit cleanly!
    int max_matchable_pages = static_cast<int>(prompt_tokens.size() - 1) / page_size_;
    max_matchable_pages = std::min(max_matchable_pages, max_prefix_pages_);

    for (int p = max_matchable_pages; p >= 1; --p) {
        PrefixKey probe;
        probe.tokens.assign(prompt_tokens.begin(),
                            prompt_tokens.begin() + static_cast<ptrdiff_t>(p * page_size_));
        auto it = prefix_table_.find(probe);
        if (it != prefix_table_.end()) {
            for (int32_t pid : it->second) {
                ++ref_counts_[pid];
                out_page_ids.push_back(pid);
            }
            return p * page_size_;
        }
    }
    return 0;
}

void PagedKvManager::release_sequence_pages(const std::vector<int32_t>& page_ids) {
    free_pages(page_ids);
}

// ============================================================================
// SlotManager (Zero-copy tail-wave slot compaction)
// ============================================================================
void SlotManager::init(int max_slots) {
    max_slots_ = std::max(1, max_slots);
    reset();
}

void SlotManager::reset() {
    free_slots_.clear();
    free_slots_.reserve(static_cast<size_t>(max_slots_));
    for (int i = max_slots_ - 1; i >= 0; --i) {
        free_slots_.push_back(i);
    }
    active_slots_.clear();
    active_slots_.reserve(static_cast<size_t>(max_slots_));
    slot_to_active_pos_.assign(static_cast<size_t>(max_slots_), -1);
}

int32_t SlotManager::acquire() {
    if (free_slots_.empty()) {
        throw std::runtime_error("SlotManager: no free slots");
    }
    int32_t s = free_slots_.back();
    free_slots_.pop_back();
    slot_to_active_pos_[s] = static_cast<int32_t>(active_slots_.size());
    active_slots_.push_back(s);
    return s;
}

void SlotManager::release(int32_t slot_id) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    int32_t pos = slot_to_active_pos_[slot_id];
    if (pos < 0) return;

    // O(1) swap-and-pop compaction keeps `active_slots_` dense without moving any GPU state!
    int32_t last_slot = active_slots_.back();
    active_slots_[pos] = last_slot;
    slot_to_active_pos_[last_slot] = pos;
    active_slots_.pop_back();
    slot_to_active_pos_[slot_id] = -1;
    free_slots_.push_back(slot_id);
}

} // namespace anon
