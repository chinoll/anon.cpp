#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hymt {

struct EngineConfig {
    std::string model_dir;
    int device_id = 0;
    int max_batch_size = 1536;        // Max concurrent active decode slots
    int prefill_chunk_tokens = 8192;  // Max tokens per chunked prefill forward
    int max_seq_len = 1536;           // Max prompt + output tokens per request
    int max_new_tokens = 768;         // Max generated tokens per request
    int page_size = 16;               // Paged KV page size (NHD)
    float kv_mem_fraction = 0.91f;    // Fraction of remaining GPU VRAM allocated to FP8 KV pool
    bool enable_shared_prefix = true; // Share common full pages of prompt prefix across requests
    bool fp8_lm_head = false;         // Optional per-row dyn-FP8 + per-chunk W-FP8 lm_head
    bool nvfp4_kv = false;            // Optional SM120 native NVFP4 E2M1 KV cache (-43.75% KV BW!)
    bool kv_hybrid = false;           // Hybrid KV: L0, L1, L31 FP8 KV + L2..L30 NVFP4 KV (-39.6% KV BW, <0.5% ph!)
    bool fp8_attn = false;            // SM120 native 838T MXFP8-QMMA Prefill + Block-16 TC FP8/NVFP4 Decode Attn!
    bool fp8_attn_prefill_only = false; // Use SM120 838T Prefill paired with FlashInfer Decode (A/B control!)
    int gemm_mode = 0;                // 0=fp8, 1=mxfp8, 2=hybrid, 3=nvfp4, 4=hybrid_safe(FP8 Attn+L0/31+head, NVFP4 L1..30 MLP), 5=hybrid_safe_mx8(MXFP8 Attn+L0/31+head, NVFP4 L1..30 MLP)
    int schedule_mode = 0;            // 0=FIFO (natural streaming), 1=SPT (shortest first), 2=LPT (longest first)
    bool use_cuda_graph = true;       // Full-batch decode CUDA Graphs
    bool enable_pdl = false;          // SM120 Programmatic Dependent Launch in FlashInfer
    bool enable_profile = false;      // Record 1 representative decode step GPU breakdown
    bool verbose = true;
};

struct BatchStats {
    int num_requests = 0;
    int64_t total_prompt_tokens = 0;
    int64_t total_output_tokens = 0;
    int prefill_batches = 0;
    int decode_steps = 0;
    int graphs_captured = 0;
    int kv_preemptions = 0;
    double elapsed_sec = 0.0;
    double prefill_sec = 0.0;
    double decode_sec = 0.0;
    double decode_host_h2d_ms = 0.0;
    double decode_gpu_ms = 0.0;
    double decode_post_ms = 0.0;
    double avg_decode_batch = 0.0;
    double avg_decode_bucket = 0.0;
    // Representative steady-state decode step GPU breakdown (populated when enable_profile=true)
    int profile_step_b = 0;
    double profile_step_avg_kv = 0.0;
    double profile_gemm_ms = 0.0;
    double profile_attn_ms = 0.0;
    double profile_fused_ms = 0.0;
    double profile_lm_head_ms = 0.0;
    double profile_argmax_ms = 0.0;
};

struct SingleLogitCheck {
    std::vector<int32_t> top10_ids;
    std::vector<float> top10_logits;
    std::vector<float> layer0_last_head16;
    std::vector<float> final_h_head16;
};

struct StreamReq {
    int64_t rg_handle = 0;
    int32_t row_idx = 0;
    std::vector<int32_t> prompt_ids;
};

struct StreamResult {
    int64_t rg_handle = 0;
    int32_t row_idx = 0;
    int32_t prompt_tokens = 0;
    std::vector<int32_t> output_ids;
    bool hit_max_len = false;
};

struct StreamLiveStats {
    int64_t completed_reqs = 0;
    int64_t prompt_tokens = 0;
    int64_t output_tokens = 0;
    int64_t decode_steps = 0;
    int64_t prefill_batches = 0;
    int64_t kv_preemptions = 0;
    int32_t cur_active_slots = 0;
    int32_t free_kv_pages = 0;
    int32_t total_kv_pages = 0;
};

class HyMtEngine {
public:
    explicit HyMtEngine(const EngineConfig& cfg);
    ~HyMtEngine();
    HyMtEngine(const HyMtEngine&) = delete;
    HyMtEngine& operator=(const HyMtEngine&) = delete;

    // Pre-autotune cuBLASLt kernels & pre-capture static decode CUDA Graphs before timing
    void warmup();

    // Register a shared prompt prefix (e.g. 39-token translation instruction) to prefill ONCE
    void set_shared_prefix(const std::vector<int32_t>& prefix_ids);

    // Exact single-sequence prefill check for numerical parity against PyTorch/SGLang
    SingleLogitCheck debug_prefill_single(const std::vector<int32_t>& prompt_ids);

    // High-throughput continuous-batching greedy generation on a batch of tokenized prompts
    std::vector<std::vector<int32_t>> generate_batch(
        const std::vector<std::vector<int32_t>>& prompts,
        BatchStats* out_stats = nullptr);

    // Zero-drain infinite continuous-batching streaming loop (saturates GPU across chunk/file boundaries!)
    // pull_fn(max_reqs, must_block, out_reqs) returns false only when closed & empty.
    // push_fn(result) delivers each finished request immediately without stalling the GPU!
    void run_stream(
        const std::function<bool(int, bool, std::vector<StreamReq>&)>& pull_fn,
        const std::function<void(StreamResult&&)>& push_fn,
        const std::function<void(const StreamLiveStats&)>& stats_fn = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hymt
