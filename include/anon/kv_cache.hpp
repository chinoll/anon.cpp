#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace anon {

// ============================================================================
// Model-Agnostic Paged KV Block Pool + Shared Prefix Page Table + Slot Compaction
// - O(1) free-list allocation & release
// - Zero-preemption admission check (`can_allocate(pages_needed)`)
// - Ref-counted Shared Prefix Pages (e.g. system/instruction template prefilled ONCE!)
// - Zero-copy active_slot_ids compaction map for auto-shrinking tail-wave graphs
// ============================================================================

struct PrefixKey {
    std::vector<int32_t> tokens; // Exact multiple of page_size
    bool operator==(const PrefixKey& o) const { return tokens == o.tokens; }
};

struct PrefixKeyHash {
    size_t operator()(const PrefixKey& k) const noexcept {
        size_t h = 14695981039346656037ull;
        for (int32_t t : k.tokens) {
            h ^= static_cast<size_t>(static_cast<uint32_t>(t));
            h *= 1099511628211ull;
        }
        return h;
    }
};

class PagedKvManager {
public:
    PagedKvManager() = default;

    void init(int num_total_pages, int page_size);
    void reset();

    int page_size() const { return page_size_; }
    int total_pages() const { return total_pages_; }
    int max_prefix_pages() const { return max_prefix_pages_; }
    int free_pages() const { return static_cast<int>(free_list_.size()); }
    int reserved_pages() const { return reserved_pages_; }
    int available_pages() const { return free_pages() - reserved_pages_; }
    int used_pages() const { return total_pages_ - free_pages(); }

    // Check if `n_pages` uncommitted pages can be allocated/reserved without preemption
    bool can_allocate(int n_pages) const { return n_pages >= 0 && available_pages() >= n_pages; }

    // Logical reservation for future decode growth under `zero_preemption`
    void reserve_pages(int count);
    void unreserve_pages(int count);
    int32_t alloc_reserved_page();

    // Allocate/free individual pages (O(1))
    int32_t alloc_page();
    std::vector<int32_t> alloc_pages(int count);
    void free_page(int32_t page_id);
    void free_pages(const std::vector<int32_t>& pages);

    // ---- Shared Prefix Caching (full-page aligned) ----
    // Register already-prefilled pages for an exact full-page prefix token sequence.
    // The pool pins these pages (refcount starts at 1 for cache residency).
    void register_prefix_pages(const std::vector<int32_t>& full_page_prefix_tokens,
                               const std::vector<int32_t>& page_ids);

    // Look up longest registered prefix matching `prompt_tokens`.
    // Returns number of matched tokens (multiple of page_size) and appends pinned page IDs
    // (incrementing their refcounts so they cannot be freed while sequence is active).
    int match_prefix(const std::vector<int32_t>& prompt_tokens,
                     std::vector<int32_t>& out_page_ids);

    // Release a sequence's page list (decrements refcount on shared pages; returns private pages to free_list)
    void release_sequence_pages(const std::vector<int32_t>& page_ids);

    int num_cached_prefixes() const { return static_cast<int>(prefix_table_.size()); }

private:
    int total_pages_ = 0;
    int page_size_ = 16;
    int reserved_pages_ = 0;
    std::vector<int32_t> free_list_;
    std::vector<int32_t> ref_counts_;

    // Maps exact full-page prefix token vector -> pinned page IDs
    std::unordered_map<PrefixKey, std::vector<int32_t>, PrefixKeyHash> prefix_table_;
    int max_prefix_pages_ = 0;
};

// ============================================================================
// Slot Allocator + Zero-Copy Tail-Wave Active Slot Compaction
// Never copies KV/GDN state VRAM when batch shrinks — only compacts `active_slot_ids`!
// ============================================================================
class SlotManager {
public:
    void init(int max_slots);
    void reset();

    int max_slots() const { return max_slots_; }
    int active_count() const { return static_cast<int>(active_slots_.size()); }
    int free_count() const { return static_cast<int>(free_slots_.size()); }

    bool has_free() const { return !free_slots_.empty(); }
    int32_t acquire();
    void release(int32_t slot_id);

    // Compact list of currently occupied physical slot IDs [0..active_count-1]
    const std::vector<int32_t>& active_slots() const { return active_slots_; }

private:
    int max_slots_ = 0;
    std::vector<int32_t> free_slots_;
    std::vector<int32_t> active_slots_;
    std::vector<int32_t> slot_to_active_pos_; // -1 if inactive
};

} // namespace anon
