#pragma once

#include "mc_common.hpp"
#include "mc_weights.hpp"
#include "mc_flashinfer.cuh"
#include <functional>
#include <string>
#include <vector>

namespace mc {

struct EngineConfig {
    std::string weights_bin;
    GdnStateMode gdn_mode   = GdnStateMode::FP16;
    bool kv_fp8             = true;    // FP8 E4M3 Paged KV cache for 10 Full-Attention layers
    int max_batch           = 128;     // Max concurrent image/text sequences
    int max_seq_len         = 1024;    // Max tokens per sequence (prompt + gen)
    int page_size           = 16;      // FlashInfer page size
    int max_vision_patches  = 16384;   // Max raw 14x14 vision patches in one vision batch (16 x 448x448)
    int max_prefill_tokens  = 4096;    // Max tokens in one prefill step
    int device_id           = 0;       // Relative to CUDA_VISIBLE_DEVICES
    bool vis_fp8_attn       = true;    // SM120 1-pass FP8 m16n8k32 Vision Attention (838 TFLOPS)
    bool gdn_5in1           = true;    // V7.1 uint4-overlapped 5-in-1 GDN Decode
    bool gdn_chunk_prefill  = true;    // V8 Chunkwise Parallel WY Tensor Core GDN Prefill (C=32)
    bool moe_w4a4           = true;    // V9 SM120 Native W4A4 NVFP4 MoE m16n8k64 (1,676 TFLOPS!)
    bool moe_sh_overlap     = true;    // V9 Dual-Stream Shared Expert overlap with Routed MoE!
    bool moe_accum_fp16     = true;    // V10 FP16 half2 warp-coalesced atomicAdd (-50% atomics & L2 traffic!)
    bool moe_tile64_dec     = false;   // V10 Optional TILE_M=64 during high-B decode (reduces hot-expert 2x weight reads)
    bool gdn_conv_fp8       = false;   // V10 Optional FP8 E4M3 conv_state (-540 MiB VRAM & -755 MB/step!)
    bool fa_sm120_dec       = true;    // V10 SM120 Native D=256 GQA=8 838T MXFP8 Decode Attn + Fused Gate+Quant!
    bool lm_head_nvfp4      = false;   // V10 Optional in-place MXFP8->NVFP4 lm_head (-238 MiB/step!)
    int  l2_pin_mb          = 16;      // RTX 5090 L2 persistence cap in MiB (16 MiB -> hitRatio=1.0 on Decode hot set!)
    // Experimental cross-layer GDN state & FA KV sharing / replacement
    int  gdn_share_group    = 1;       // 1=independent, 2=pairs, 3=triplets (1 per 3-GDN block), 4=quads
    int  gdn_share_mode     = 0;       // 0=relay (shared R+W), 1=last_owns (earlier layers read last), 2=first_owns (later layers read first)
    int  gdn_share_start    = 0;       // Start sharing at GDN layer gi >= gdn_share_start (0..29)
    int  fa_share_group     = 1;       // 1=independent, 2=pairs
    // V13 Mid-Layer 4x Vision Token Pruning / Spatial Merging
    int          vis_prune_layer  = 0;                   // 0=off, 1..39=prune right BEFORE LM layer L
    VisPruneMode vis_prune_mode   = VisPruneMode::NONE;  // drop2, drop4, pool2, pool4, fastv2, fastv4
    int          late_max_seq_len = 0;                   // 0=same as max_seq_len; >0 shrinks late FA KV cache!
    // V14 FastViT & ViT Mid-Layer 2x2 Super-Patch Salience Pruning
    int          vis_max_layers   = ModelSpec::V_LAYERS; // Hard truncate ViT to first K layers (1..27)
    int          vis_skip_from    = 0;                   // Skip ViT layers [vis_skip_from, vis_skip_to)
    int          vis_skip_to      = 0;                   // (preserves final adapter layers [vis_skip_to..26]!)
    int          vis_stride_from  = ModelSpec::V_LAYERS; // Skip odd layers in [vis_stride_from, 26)
    int          vis_merger_layer = ModelSpec::V_INSERT_LAYER; // Layer for vit_merger in 16x mode (default 6)
    bool         vis_attn_v2      = false;               // Optional Head-Major FP8 ViT Attn v2 (AttnV1 is faster on SM120!)
    int          vit_prune_layer  = 0;                   // 0=off, 1..26=prune 2x2 super-patches right BEFORE ViT layer V!
    int          vit_prune_ratio  = 1;                   // 1=off, 2=keep top-50% (8x), 4=keep top-25% (16x)
};

struct VisionBatchInput {
    // NaViT-packed BF16 pixel values [3, 14, total_patches * 14]
    const __nv_bfloat16* pixel_values_host = nullptr;
    int total_patches = 0;
    // Per-crop patch grid sizes (h, w), length = num_crops
    std::vector<std::pair<int, int>> target_sizes;
    bool use_vit_merger = true; // true = 16x downsample, false = 4x downsample
};

struct PromptInput {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> pos_t; // Canvas M-RoPE T positions (len == input_ids.size())
    std::vector<int32_t> pos_h; // Canvas M-RoPE H positions
    std::vector<int32_t> pos_w; // Canvas M-RoPE W positions
    int32_t rope_delta = 0;     // Added to scalar text_pos during decode
    // Optional: vision feature slice [vis_offset, vis_offset + vis_count) in the batch's merged vision features
    int32_t vis_offset = 0;
    int32_t vis_count  = 0;
};

struct GenerationResult {
    std::vector<int32_t> token_ids;
    std::vector<float> first_step_logits; // optional when dump_logits=true
    double vision_ms  = 0.0;
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
};

struct LayerProfile {
    double vision_ms     = 0.0;
    double vis_gemm_ms   = 0.0;
    double vis_attn_ms   = 0.0;
    double vis_other_ms  = 0.0;
    double gdn_proj_ms   = 0.0;
    double gdn_recur_ms  = 0.0;
    double fa_proj_ms    = 0.0;
    double fa_attn_ms    = 0.0;
    double moe_router_ms = 0.0;
    double moe_nvfp4_ms  = 0.0;
    double moe_shared_ms = 0.0;
    double lm_head_ms    = 0.0;
};

class MiniCpmV47Engine {
public:
    MiniCpmV47Engine() = default;
    ~MiniCpmV47Engine();

    MiniCpmV47Engine(const MiniCpmV47Engine&) = delete;
    MiniCpmV47Engine& operator=(const MiniCpmV47Engine&) = delete;

    void init(const EngineConfig& cfg);
    void destroy();

    // Run Vision Encoder + vit_merger (if 16x) + merger -> returns device pointer to [total_vis_tokens, 2048] BF16
    // If V14 vit_prune_layer > 0, optionally fills out_kept_mask [orig_vis_tokens] (1=kept, 0=dropped)
    __nv_bfloat16* encode_vision(const VisionBatchInput& vb, int* out_total_vis_tokens,
                                 LayerProfile* prof = nullptr, __nv_bfloat16* d_out_override = nullptr,
                                 std::vector<uint8_t>* out_kept_mask = nullptr);

    // Run single-batch prefill + greedy decode for B prompts (all using already-encoded vision features if vis_count > 0)
    std::vector<GenerationResult> generate_batch(
        const std::vector<PromptInput>& prompts,
        const __nv_bfloat16* d_vis_feats,
        int max_new_tokens,
        bool dump_first_logits = false,
        bool capture_layer_dumps = false,
        std::vector<float>* out_layer0 = nullptr,
        std::vector<float>* out_layer3 = nullptr,
        std::vector<float>* out_layer39 = nullptr);

    // Continuous-batching throughput benchmark on B concurrent images (shared or distinct vision inputs)
    struct BenchReport {
        int batch_size = 0;
        int prompt_len = 0;
        int gen_tokens = 0;
        double vision_ms = 0.0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double total_ms = 0.0;
        double img_per_sec = 0.0;
        double decode_tok_per_sec = 0.0;
        size_t free_vram_mb = 0;
        size_t used_vram_mb = 0;
        LayerProfile profile{};
        LayerProfile prefill_profile{};
        int prefill_chunk_T = 0;
        int prefill_chunk_B = 0;
    };

    BenchReport benchmark_batch(
        const VisionBatchInput& single_img_vb,
        const PromptInput& single_prompt,
        int batch_size,
        int max_new_tokens,
        bool include_vision_per_img = true,
        bool profile_decode_step = false,
        bool diverse_routing = false);

    // True Continuous Batching across N variable-length images/captions!
    // Immediately refills finished <im_end>/max_new slots while active slots run inside static CUDA Graph!
    struct ContinuousBatchItem {
        VisionBatchInput vision;
        PromptInput prompt;
    };
    struct ContinuousBatchStats {
        int total_images = 0;
        int64_t total_prompt_tokens = 0;
        int64_t total_output_tokens = 0;
        int decode_steps = 0;
        int prefill_chunks = 0;
        double total_ms = 0.0;
        double vision_ms = 0.0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double img_per_sec = 0.0;
        double decode_tok_per_sec = 0.0;
        double avg_active_slots = 0.0;
    };
    std::vector<std::vector<int32_t>> run_continuous_batching(
        const std::vector<ContinuousBatchItem>& items,
        int max_new_tokens,
        ContinuousBatchStats* out_stats = nullptr);

    // V10 Offline High-Throughput Phased-Wave Pipeline (sacrifices TTFT for 100% saturated GPU waves!)
    //   - Pulls lookahead wave_pool from async disk/nvJPEG prefetcher
    //   - Buckets strictly by (use_vit_merger, crop_bucket / prompt_len_bucket)
    //   - Runs full max_vision_patches Vision -> full max_prefill_tokens Prefill (TILE_M=64) ->
    //     100% saturated Static-Graph Decode across B_max slots (eliminates half-empty tail waves!)
    struct OfflineItem {
        int orig_idx = 0;
        int crop_count = 1;
        VisionBatchInput vision;
        PromptInput prompt;
    };
    struct OfflineStats {
        int total_images = 0;
        int num_waves = 0;
        int64_t total_prompt_tokens = 0;
        int64_t total_output_tokens = 0;
        int decode_steps = 0;
        int prefill_chunks = 0;
        double io_wait_ms = 0.0;
        double vision_ms = 0.0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double total_ms = 0.0;
        double img_per_sec = 0.0;
        double decode_tok_per_sec = 0.0;
        double avg_active_slots = 0.0;
    };
    // Callback pulls up to `max_pull` newly decoded items (blocking only if none available); returns false at EOF.
    using OfflinePullFn = std::function<bool(int max_pull, std::vector<OfflineItem>& out_batch)>;
    std::vector<std::vector<int32_t>> run_offline_pipeline(
        int total_expected_images,
        const OfflinePullFn& pull_fn,
        int max_new_tokens,
        int wave_pool_mult = 4,
        OfflineStats* out_stats = nullptr);

    // Compute exact Canvas M-RoPE (T, H, W) and rope_delta matching MiniCPMV4_7Model.get_rope_index
    static void compute_canvas_mrope(
        const std::vector<int32_t>& input_ids,
        const std::vector<int32_t>& mm_token_type_ids,
        const std::vector<std::pair<int, int>>& target_sizes,
        bool downsample_16x,
        std::vector<int32_t>& pos_t,
        std::vector<int32_t>& pos_h,
        std::vector<int32_t>& pos_w,
        int32_t& rope_delta);

    const EngineConfig& config() const { return cfg_; }
    void dump_state_similarity(int seq_len_for_fa = 100);
    size_t vram_weights_bytes() const { return weights_.total_gpu_bytes; }
    size_t vram_gdn_state_bytes() const { return gdn_state_bytes_ + gdn_scale_bytes_ + gdn_conv_bytes_; }
    size_t vram_kv_cache_bytes() const { return kv_cache_bytes_; }

private:
    EngineConfig cfg_{};
    ModelWeights weights_;
    FlashInferWorkspace fi_ws_;
    FlashInferWorkspace fi_ws_prune_;
    FlashInferWorkspace fi_dec_ws_;
    cublasLtHandle_t lt_handle_ = nullptr;
    void* cublas_ws_ = nullptr;
    size_t cublas_ws_bytes_ = 32ull * 1024 * 1024;
    void* cublas_ws_sh_ = nullptr;
    size_t cublas_ws_sh_bytes_ = 8ull * 1024 * 1024;
    cudaStream_t stream_ = nullptr;
    cudaStream_t stream_sh_ = nullptr;
    cudaEvent_t  ev_moe_fork_ = nullptr;
    cudaEvent_t  ev_moe_join_ = nullptr;

    // Precomputed M-RoPE inv_freq [32]
    float* d_inv_freq_ = nullptr;

    // Paged KV cache for 10 Full-Attention layers (supports V13 dual early/late KV lengths!)
    // FP8 or BF16: [10, num_pages, page_size, 2, 256]
    int num_pages_ = 0;
    int early_pages_per_seq_ = 0;
    int late_pages_per_seq_  = 0;
    int num_early_pages_ = 0;
    int num_late_pages_  = 0;
    int late_max_seq_len_ = 0;
    int n_early_fa_ = 0; // FA layers fi < n_early_fa_ use full prompt len; fi >= n_early_fa_ use pruned len!
    void* d_k_cache_[ModelSpec::L_FULL_LAYERS] = {};
    void* d_v_cache_[ModelSpec::L_FULL_LAYERS] = {};
    int   fa_kv_owner_[ModelSpec::L_FULL_LAYERS] = {};
    size_t kv_cache_bytes_ = 0;

    // GDN state pools for 30 Linear-Attention layers
    void* d_gdn_state_[ModelSpec::L_GDN_LAYERS] = {};
    void* d_gdn_scale_[ModelSpec::L_GDN_LAYERS] = {};
    int   gdn_state_owner_[ModelSpec::L_GDN_LAYERS] = {};
    void* d_gdn_dummy_state_ = nullptr;
    void* d_gdn_dummy_scale_ = nullptr;
    void* d_gdn_conv_[ModelSpec::L_GDN_LAYERS] = {}; // BF16 or FP8 E4M3 when gdn_conv_fp8=true!
    __nv_bfloat16* d_gdn_conv_wT_[ModelSpec::L_GDN_LAYERS] = {}; // transposed [4, 8192] for coalesced uint4!
    int32_t* d_conv_ring_head_ = nullptr; // [max_batch] circular ring head (0, 1, or 2)
    void*    d_moe_accum_dec_  = nullptr; // [max_batch, 2048] FP16 or FP32 dedicated decode accum (L2-pinned!)
    uint8_t* d_moe_act_dec_fp4_= nullptr; // [max_batch*8, 256] dedicated L2-pinned W4A4 decode SwiGLU act!
    uint8_t* d_moe_act_dec_sf_ = nullptr; // [max_batch*8,  32] dedicated L2-pinned W4A4 decode SwiGLU sf!
    uint8_t* d_sh_act_q_       = nullptr; // [max_T, 512] dedicated stream_sh_ SwiGLU output (disjoint from d_lm_q_!)
    uint8_t* d_sh_act_sf_      = nullptr; // swizzled SF for d_sh_act_q_
    int32_t* d_dec_meta_       = nullptr; // Single contiguous 1-shot Decode metadata DMA device buffer (late/default)!
    int32_t* h_dec_meta_       = nullptr; // Single contiguous 1-shot Decode metadata DMA pinned host buffer!
    int32_t* d_dec_meta_early_ = nullptr; // V13 early-FA Decode metadata [pg_e, po_e, kvi_e, kvl_e, kvidx_e]
    int32_t* h_dec_meta_early_ = nullptr;
    size_t   dec_meta_stride_  = 0;
    size_t gdn_state_bytes_ = 0;
    size_t gdn_scale_bytes_ = 0;
    size_t gdn_conv_bytes_  = 0;

    // Shared Vision/LM scratch arena (reclaims ~1.8 GiB VRAM for larger batch!)
    // Prefix [0, l2_pin_bytes_) holds d_moe_accum_dec_ + d_norm_ + d_x_ pinned in RTX 5090 L2!
    void* d_scratch_arena_ = nullptr;
    size_t scratch_arena_bytes_ = 0;
    size_t l2_pin_bytes_ = 0;
    size_t vis_out_cap_tokens_ = 0;

    // Reusable Vision scratch buffers (aliased inside d_scratch_arena_, except d_vis_out_)
    __nv_bfloat16* d_vis_pv_     = nullptr;
    __nv_bfloat16* d_vis_patch_  = nullptr;
    __nv_bfloat16* d_vis_h_      = nullptr;
    __nv_bfloat16* d_vis_h2_     = nullptr;
    __nv_bfloat16* d_vis_norm_   = nullptr;
    __nv_bfloat16* d_vis_qkv_    = nullptr;
    __nv_bfloat16* d_vis_attn_   = nullptr;
    __nv_bfloat16* d_vis_mlp_    = nullptr;
    __nv_bfloat16* d_vis_mrg_in_ = nullptr;
    __nv_bfloat16* d_vis_mrg_h_  = nullptr;
    uint8_t*       d_vis_qkv_fp8_= nullptr; // V14 aliases d_vis_mrg_in_+h_ (0 extra VRAM!) for Head-Major FP8 QKV
    __nv_bfloat16* h_vis_pv_pin_ = nullptr; // V14 pinned host staging buffer for async PCIe Vision H2D DMA!
    uint8_t*       d_vis_q_      = nullptr;
    uint8_t*       d_vis_sf_mx_  = nullptr;
    uint8_t*       d_vis_sf_fp4_ = nullptr;
    __nv_bfloat16* d_vis_out_    = nullptr;
    int32_t* d_vis_pos_ids_      = nullptr;
    int32_t* d_vis_cu_seq_       = nullptr;
    int32_t* d_vis_tile_seq_     = nullptr;
    int32_t* d_vis_tile_q_       = nullptr;
    int32_t* d_vis_win_idx_      = nullptr;
    int32_t* d_vis_mrg_idx_      = nullptr;

    // Reusable LM scratch buffers (sized for max_prefill_tokens)
    __nv_bfloat16* d_x_          = nullptr; // [max_T, 2048]
    __nv_bfloat16* d_norm_       = nullptr; // [max_T, 2048]
    uint8_t*       d_lm_q_       = nullptr; // [max_T, 4096] MXFP8 / NVFP4 activation buffer
    uint8_t*       d_lm_sf_mx_   = nullptr; // [align128(max_T), align4(4096/32)] UE8M0 (never 0xFF)
    uint8_t*       d_lm_sf_fp4_  = nullptr; // [align128(max_T), align4(4096/16)] UE4M3 (never 0x7F/0xFF)
    uint8_t*       d_dummy_sf_   = nullptr; // heuristic probe swizzled scale pointer
    __nv_bfloat16* d_dummy_bias_ = nullptr; // [17216] heuristic probe bias pointer
    __nv_bfloat16* d_gdn_in_     = nullptr; // [max_T, 12352]
    __nv_bfloat16* d_gdn_qkv_c_  = nullptr; // [max_T, 8192]
    __nv_bfloat16* d_gdn_out_    = nullptr; // [max_T, 4096]
    __nv_bfloat16* d_fa_qkv_     = nullptr; // [max_T, 9216]
    __nv_bfloat16* d_fa_q_       = nullptr; // [max_T, 4096]
    __nv_bfloat16* d_fa_out_     = nullptr; // [max_T, 4096]
    __nv_bfloat16* d_proj_out_   = nullptr; // [max_T, 2048]

    // MoE scratch
    __half*        d_router_lgt_ = nullptr; // [max_T, 256] native FP16!
    int32_t*       d_topk_idx_   = nullptr; // [max_T, 8]
    float*         d_topk_w_     = nullptr; // [max_T, 8]
    int32_t*       d_exp_cnt_    = nullptr; // [256]
    int32_t*       d_exp_off_    = nullptr; // [257]
    int32_t*       d_exp_cur_    = nullptr; // [256]
    void*          d_moe_tiles_  = nullptr; // MoeWorkTile[max_tiles]
    int32_t*       d_num_tiles_  = nullptr; // [1]
    int32_t*       d_sorted_tok_ = nullptr; // [max_T * 8]
    float*         d_sorted_w_   = nullptr; // [max_T * 8]
    __half*        d_moe_act_    = nullptr; // [max_T * 8, 512] native FP16 (also aliases W4A4 act_fp4/sf!)
    uint8_t*       d_moe_x_fp4_  = nullptr; // [max_T, 1024] linear row-major NVFP4 for W4A4 MoE
    uint8_t*       d_moe_x_sf_   = nullptr; // [max_T,  128] linear row-major UE4M3 for W4A4 MoE
    uint8_t*       d_moe_act_fp4_= nullptr; // [max_T * 8, 256] linear row-major NVFP4 SwiGLU act
    uint8_t*       d_moe_act_sf_ = nullptr; // [max_T * 8,  32] linear row-major UE4M3 SwiGLU act
    float*         d_moe_accum_  = nullptr; // [max_T, 2048] (prefill aliased)
    __nv_bfloat16* d_sh_gu_      = nullptr; // [max_T, 1024]
    __nv_bfloat16* d_sh_act_     = nullptr; // [max_T, 512]
    __nv_bfloat16* d_sh_out_     = nullptr; // [max_T, 2048]
    float*         d_sh_gate_f32_= nullptr; // [max_T] precomputed sigmoid(dot(norm_x, sh_gate_w))

    // LM head scratch
    uint8_t*       d_head_x_q_   = nullptr; // [max_batch, 2048]
    uint8_t*       d_head_x_sf_  = nullptr; // [align128(max_batch), align4(2048/16)]
    __nv_bfloat16* d_head_chunk_ = nullptr; // [max_batch, 65536]
    int32_t*       d_best_id_    = nullptr; // [max_batch]
    float*         d_best_val_   = nullptr; // [max_batch]
    __nv_bfloat16* d_last_h_     = nullptr; // [max_batch, 2048]

    // Metadata device buffers
    int32_t* d_input_ids_     = nullptr;
    int32_t* d_vis_slot_idx_  = nullptr;
    int32_t* d_pos_t_         = nullptr;
    int32_t* d_pos_h_         = nullptr;
    int32_t* d_pos_w_         = nullptr;
    int32_t* d_kv_page_id_    = nullptr;
    int32_t* d_kv_page_off_   = nullptr;
    int32_t* d_seq_starts_    = nullptr;
    int32_t* d_seq_lens_      = nullptr;
    int32_t* d_seq_slots_     = nullptr;
    int32_t* d_qo_indptr_     = nullptr;
    int32_t* d_kv_indptr_     = nullptr;
    int32_t* d_kv_indices_    = nullptr;
    int32_t* d_kv_last_len_   = nullptr;

    // V13 Mid-Layer Vision Pruning Prefill buffers (allocated only when vis_prune_layer > 0)
    VisPruneOp* d_prune_ops_      = nullptr; // [maxT]
    int32_t*    d_pos_t_p_        = nullptr; // [maxT]
    int32_t*    d_pos_h_p_        = nullptr; // [maxT]
    int32_t*    d_pos_w_p_        = nullptr; // [maxT]
    int32_t*    d_kv_page_id_p_   = nullptr; // [maxT]
    int32_t*    d_kv_page_off_p_  = nullptr; // [maxT]
    int32_t*    d_seq_starts_p_   = nullptr; // [maxB]
    int32_t*    d_seq_lens_p_     = nullptr; // [maxB]
    int32_t*    d_qo_indptr_p_    = nullptr; // [maxB + 1]
    int32_t*    d_kv_indptr_p_    = nullptr; // [maxB + 1]
    int32_t*    d_kv_indices_p_   = nullptr; // [num_late_pages_]
    int32_t*    d_kv_last_len_p_  = nullptr; // [maxB]
    uint8_t*    d_is_vis_tok_     = nullptr; // [maxT]
    int32_t*    d_tok_seq_id_     = nullptr; // [maxT]
    int32_t*    d_seq_keep_vis_   = nullptr; // [maxB]
    float*      d_vis_scores_     = nullptr; // [maxT]
    uint8_t*    d_vis_keep_flag_  = nullptr; // [maxT]

    struct PrefillPruneContext {
        bool active = false;
        int  T_pruned = 0;
        PrefillPlanHandle fa_plan_pruned{};
        std::vector<int32_t> h_lens_pruned;
    };
    PrefillPruneContext prepare_prefill_prune(
        const std::vector<const PromptInput*>& chunk_prompts,
        const std::vector<int32_t>& h_starts,
        const std::vector<int32_t>& h_lens,
        const std::vector<int32_t>& h_slots);

    // Cached cuBLASLt GEMM plans (eliminates 240x heuristic lookups/step & enables CUDA Graph!)
    struct GemmPlan {
        cublasLtMatmulDesc_t opDesc = nullptr;
        cublasLtMatrixLayout_t aDesc = nullptr;
        cublasLtMatrixLayout_t bDesc = nullptr;
        cublasLtMatrixLayout_t cDesc = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<uint64_t, GemmPlan> gemm_cache_;
    // gemm_mode: 0=BF16, 4=FP16->FP16, 5=MXFP8, 6=MXFP8_BIAS, 7=NVFP4, 8=NVFP4_BIAS
    const GemmPlan& get_gemm_plan(int M, int N, int K, int gemm_mode);
    void clear_gemm_cache();

    // Helpers
    void gemm_bf16(int M, int N, int K,
                   const __nv_bfloat16* A, const __nv_bfloat16* B,
                   __nv_bfloat16* C, float beta = 0.0f);
    void gemm_fp16(int M, int N, int K,
                   const __half* A, const __half* B,
                   __half* C, float beta = 0.0f);
    void gemm_quant(int M, const QuantLinear& ql,
                    const uint8_t* d_x_q, const uint8_t* d_x_sf,
                    __nv_bfloat16* C, float beta = 0.0f,
                    cudaStream_t st_override = nullptr,
                    void* ws_override = nullptr, size_t ws_bytes_override = 0);
    void gemm_quant_slice(int M, int N_sub, int K, LinearFormat fmt,
                          const uint8_t* d_w_q, const uint8_t* d_w_sf, float w_gs,
                          const uint8_t* d_x_q, const uint8_t* d_x_sf,
                          __nv_bfloat16* C, float beta = 0.0f,
                          const __nv_bfloat16* d_bias = nullptr,
                          cudaStream_t st_override = nullptr,
                          void* ws_override = nullptr, size_t ws_bytes_override = 0);
    void run_lm_layers(int T, int B, bool is_prefill,
                       const PrefillPlanHandle& fa_plan,
                       bool capture_dumps = false,
                       std::vector<float>* out_l0 = nullptr,
                       std::vector<float>* out_l3 = nullptr,
                       std::vector<float>* out_l39 = nullptr,
                       LayerProfile* prof = nullptr,
                       FlashInferWorkspace* fi_ws_override = nullptr,
                       const PrefillPruneContext* prune_ctx = nullptr);
    void run_lm_head_async(int B, const __nv_bfloat16* d_hidden_B,
                           float* d_full_logits = nullptr,
                           bool advance_conv_ring = false);
    void run_lm_head(int B, const __nv_bfloat16* d_hidden_B,
                     int32_t* h_next_ids, float* d_full_logits = nullptr,
                     bool advance_conv_ring = false);
};

} // namespace mc
