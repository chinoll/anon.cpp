#include "hy_engine.hpp"
#include "hy_common.hpp"
#include "hy_kernels.cuh"
#include "hy_flashinfer.cuh"
#include "hy_fp8_attn_sm120.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace hymt {

namespace {

constexpr int kLayers = 32;
constexpr int kD      = 2048;
constexpr int kH      = 6144;
constexpr int kHKV    = 4;
constexpr int kHD     = 128;
constexpr int kVocab  = 120818;
constexpr int kVocabPad = 120832;  // multiple of 128 for fast aligned BF16/FP8 cuBLASLt!
constexpr int kVocabChunk = 16384; // 16K vocab slice -> stays L2-hot (64 MiB <= 96 MiB SM120 L2!)
constexpr int kNumVocabChunks = (kVocab + kVocabChunk - 1) / kVocabChunk; // 8
constexpr int kEosId  = 120020;
constexpr float kRmsEps = 1e-5f;

constexpr int kDecodeBuckets[] = {
    32, 64, 128, 192, 256, 384, 512, 640, 768, 896,
    1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
    2304, 2560, 2816, 3072
};
constexpr int kPrefillBuckets[] = {
    128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192
};

// Autotuned cuBLASLt GEMM entry for col-major C[N, M] = alpha * A^T[N, K] * B[K, M] + beta * C[N, M]
// (which equals row-major Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N])
// dtype_mode: 0=BF16, 1=FP8_SCALAR, 2=MXFP8(VEC32_UE8M0), 3=NVFP4(VEC16_UE4M3)
struct LtGemmKey {
    int M, N, K;
    int dtype_mode;
    bool beta_one;
    bool operator==(const LtGemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && dtype_mode == o.dtype_mode && beta_one == o.beta_one;
    }
};
struct LtGemmKeyHash {
    size_t operator()(const LtGemmKey& k) const {
        size_t h = std::hash<int>()(k.M);
        h ^= std::hash<int>()(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k.dtype_mode * 2 + (int)k.beta_one) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct LtGemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layoutA = nullptr;
    cublasLtMatrixLayout_t layoutB = nullptr;
    cublasLtMatrixLayout_t layoutC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool tuned = false;

    void destroy() {
        if (layoutC) { cublasLtMatrixLayoutDestroy(layoutC); layoutC = nullptr; }
        if (layoutB) { cublasLtMatrixLayoutDestroy(layoutB); layoutB = nullptr; }
        if (layoutA) { cublasLtMatrixLayoutDestroy(layoutA); layoutA = nullptr; }
        if (desc)    { cublasLtMatmulDescDestroy(desc);      desc = nullptr; }
    }
};

struct LayerWeights {
    __nv_bfloat16* in_ln = nullptr;    // [2048]
    __nv_bfloat16* post_ln = nullptr;  // [2048]
    __nv_bfloat16* q_ln = nullptr;     // [128]
    __nv_bfloat16* k_ln = nullptr;     // [128]

    uint8_t* w_qkv = nullptr;          // FP8/MXFP8 [3072, 2048] or NVFP4 [3072, 1024]
    uint8_t* w_o = nullptr;            // FP8/MXFP8 [2048, 2048] or NVFP4 [2048, 1024]
    uint8_t* w_gu = nullptr;           // FP8/MXFP8 [12288, 2048] or NVFP4 [12288, 1024]
    uint8_t* w_down = nullptr;         // FP8/MXFP8 [2048, 6144] or NVFP4 [2048, 3072]

    uint8_t* sf_qkv = nullptr;         // swizzled 128x4 scales (or shared d_sf_ones_ue8m0)
    uint8_t* sf_o = nullptr;
    uint8_t* sf_gu = nullptr;
    uint8_t* sf_down = nullptr;

    int dt_attn = 1;                   // 1=FP8_SCALAR, 2=MXFP8, 3=NVFP4
    int dt_mlp  = 1;                   // 1=FP8_SCALAR, 2=MXFP8, 3=NVFP4

    float inv_qkv_in_scale = 1.0f;
    float alpha_qkv = 1.0f;            // q_in_scale * q_w_scale
    float ratio_k = 1.0f;              // k_w_scale / q_w_scale
    float ratio_v = 1.0f;              // v_w_scale / q_w_scale

    float inv_o_in_scale = 1.0f;
    float alpha_o = 1.0f;

    float inv_gu_in_scale = 1.0f;
    float alpha_gu = 1.0f;             // gate_in_scale * gate_w_scale
    float ratio_up = 1.0f;             // up_w_scale / gate_w_scale

    float inv_down_in_scale = 1.0f;
    float alpha_down = 1.0f;
};

struct DecodeGraphKey {
    int B_cap;
    std::vector<int64_t> plan_sig;
    bool operator==(const DecodeGraphKey& o) const {
        return B_cap == o.B_cap && plan_sig == o.plan_sig;
    }
};
struct DecodeGraphKeyHash {
    size_t operator()(const DecodeGraphKey& k) const {
        size_t h = std::hash<int>()(k.B_cap);
        for (int64_t v : k.plan_sig) {
            h ^= std::hash<int64_t>()(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct CapturedGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    void destroy() {
        if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
    }
};

// Zero-replan static decode bucket (used for all B_cap >= 128 when disable_split_kv=true!)
struct StaticDecodeBucket {
    int B_cap = 0;
    FlashInferWorkspace ws; // float_ws = 0, int_ws = 128 KB (invariant across all decode steps!)
    PrefillPlanHandle plan;
    CapturedGraph cg;

    void destroy() {
        cg.destroy();
        ws.destroy();
    }
};

struct StepMetaPtrs {
    int32_t* token_ids = nullptr;
    int32_t* pos_ids = nullptr;
    int32_t* kv_pids = nullptr;
    int32_t* kv_poffs = nullptr;
    int32_t* qo_indptr = nullptr;
    int32_t* kv_indptr = nullptr;
    int32_t* kv_indices = nullptr;
    int32_t* kv_last_len = nullptr;
};

struct StepProfile {
    double gemm_ms = 0.0;
    double attn_ms = 0.0;
    double fused_ms = 0.0;
    double lm_head_ms = 0.0;
    double argmax_ms = 0.0;
};

} // namespace

struct HyMtEngine::Impl {
    EngineConfig cfg;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 64ull * 1024 * 1024;
    float* d_scale_one = nullptr;
    float* d_lm_row_scale = nullptr;

    // Weights
    uint8_t* weight_arena = nullptr;
    uint8_t* extra_quant_arena = nullptr; // NVFP4 weights/scales & shared UE8M0 ones!
    uint8_t* d_sf_ones_ue8m0 = nullptr;   // shared 127-filled UE8M0 scale tensor (2.3 MiB, lossless MXFP8!)
    __nv_bfloat16* embed_bf16 = nullptr;   // [kVocabPad, 2048] BF16 (also tied BF16 lm_head!)
    uint8_t* lm_head_q = nullptr;          // [kVocabPad, 2048] FP8/MXFP8 or [kVocabPad, 1024] NVFP4
    uint8_t* lm_head_sf = nullptr;         // swizzled 128x4 SF for MXFP8 / NVFP4 lm_head
    float lm_head_gs = 1.0f;
    int dt_lm_head = 0;                    // 0=BF16, 1=FP8_SCALAR, 2=MXFP8, 3=NVFP4
    float lm_head_chunk_w_scale[kNumVocabChunks]{};
    __nv_bfloat16* final_norm_w = nullptr; // [2048]
    LayerWeights layers[kLayers];

    // Precomputed RoPE table [max_seq_len + 64, 64] FP32
    float* cos_table = nullptr;
    float* sin_table = nullptr;
    int rope_max_pos = 0;

    // Activation scratch buffers (hot Decode buffers contiguous in act_l2_arena for RTX 5090 L2 Pinning!)
    int M_max = 0;
    uint8_t*       act_l2_arena = nullptr; // contiguous L2-pinned arena: act_hidden + act_x_fp8 + act_q + act_qkv
    size_t         act_l2_pin_bytes = 0;
    __nv_bfloat16* act_hidden = nullptr;   // [M_max, 2048]
    __nv_fp8_e4m3* act_x_fp8  = nullptr;   // [M_max, 6144] (reused for FP8 / MXFP8 / NVFP4 inputs!)
    uint8_t*       act_x_sf_mx  = nullptr; // [align128(M_max), align4(6144/32)] UE8M0 (never 0xFF)
    uint8_t*       act_x_sf_fp4 = nullptr; // [align128(M_max), align4(6144/16)] UE4M3 (never 0x7F/0xFF)
    __nv_bfloat16* act_qkv    = nullptr;   // [M_max, 3072]
    __nv_bfloat16* act_q      = nullptr;   // [M_max, 16, 128]
    __nv_bfloat16* act_attn_o = nullptr;   // [M_max, 2048]
    __nv_bfloat16* act_gu     = nullptr;   // [M_max, 12288]
    __nv_bfloat16* act_lm_in  = nullptr;   // [max_batch_size, 2048]
    __nv_bfloat16* act_logits_chunk = nullptr; // [max_batch_size, kVocabChunk] (<=64 MiB -> L2-hot!)
    float*         act_best_val = nullptr; // [max_batch_size]
    int32_t*       act_best_id  = nullptr; // [max_batch_size]

    // Prefill metadata GPU + pinned host buffers
    int32_t *d_token_ids = nullptr, *h_token_ids = nullptr;
    int32_t *d_pos_ids   = nullptr, *h_pos_ids   = nullptr;
    int32_t *d_kv_pids   = nullptr, *h_kv_pids   = nullptr;
    int32_t *d_kv_poffs  = nullptr, *h_kv_poffs  = nullptr;
    int32_t *d_qo_indptr = nullptr, *h_qo_indptr = nullptr;
    int32_t *d_kv_indptr = nullptr, *h_kv_indptr = nullptr;
    int32_t *d_kv_indices = nullptr, *h_kv_indices = nullptr;
    int32_t *d_kv_last_len = nullptr, *h_kv_last_len = nullptr;
    int32_t *d_gather_rows = nullptr, *h_gather_rows = nullptr;
    int32_t *d_tile_req_id = nullptr, *h_tile_req_id = nullptr;
    int32_t *d_tile_q_off  = nullptr, *h_tile_q_off  = nullptr;
    int32_t *h_best_id = nullptr;
    size_t max_indices_cap = 0;

    // Contiguous 1-shot H2D Decode metadata pack + invariant d_dec_qo_indptr
    size_t dec_meta_stride = 0;
    int32_t *d_dec_meta = nullptr, *h_dec_meta = nullptr;
    int32_t *d_dec_qo_indptr = nullptr;
    StepMetaPtrs dec_meta_ptrs{};

    // Paged KV cache pool across all 32 layers (FP8 E4M3 or SM120 Native NVFP4 E2M1 + UE4M3 SF)
    int num_total_pages = 0;
    uint8_t* kv_pool_raw = nullptr;
    uint8_t* kv_sf_pool_raw = nullptr;
    __nv_fp8_e4m3* k_cache[kLayers]{};
    __nv_fp8_e4m3* v_cache[kLayers]{};
    __nv_fp4x2_e2m1* k_cache_fp4[kLayers]{};
    __nv_fp4x2_e2m1* v_cache_fp4[kLayers]{};
    uint8_t* k_cache_sf[kLayers]{};
    uint8_t* v_cache_sf[kLayers]{};
    std::vector<int32_t> free_pages;

    // Shared prefix state (full pages of common prompt prefix)
    std::vector<int32_t> shared_prefix_ids;
    std::vector<int32_t> shared_prefix_pages;
    int shared_prefix_tokens = 0; // multiple of page_size

    FlashInferWorkspace fi_ws;
    std::unordered_map<LtGemmKey, LtGemmPlan, LtGemmKeyHash> gemm_cache;
    std::unordered_map<int, StaticDecodeBucket> static_decode_buckets;
    std::unordered_map<DecodeGraphKey, CapturedGraph, DecodeGraphKeyHash> small_decode_graphs;
    bool warmed_up = false;

    int choose_prefill_gemm_bucket(int M_real) const {
        for (int b : kPrefillBuckets) {
            if (b >= M_real && b <= M_max) return b;
        }
        return static_cast<int>(align_up(static_cast<size_t>(M_real), 256));
    }

    int choose_decode_bucket(int B_act) const {
        if (!cfg.use_cuda_graph) {
            // Still align small prefill lm_head / decode to fast bucket when called for warmup
            return B_act;
        }
        for (int b : kDecodeBuckets) {
            if (b >= B_act && b <= cfg.max_batch_size) return b;
        }
        return cfg.max_batch_size;
    }

    int choose_lm_bucket(int B_real) const {
        for (int b : kDecodeBuckets) {
            if (b >= B_real && b <= cfg.max_batch_size) return b;
        }
        return cfg.max_batch_size;
    }

    explicit Impl(const EngineConfig& c) : cfg(c) {
        auto t0 = std::chrono::steady_clock::now();
        HY_CUDA_CHECK(cudaSetDevice(cfg.device_id));
        HY_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        HY_CUBLAS_CHECK(cublasLtCreate(&lt));
        HY_CUDA_CHECK(cudaMalloc(&lt_ws, lt_ws_bytes));
        HY_CUDA_CHECK(cudaMalloc(&d_scale_one, sizeof(float)));
        HY_CUDA_CHECK(cudaMalloc(&d_lm_row_scale, sizeof(float)));
        float one = 1.0f;
        HY_CUDA_CHECK(cudaMemcpy(d_scale_one, &one, sizeof(float), cudaMemcpyHostToDevice));

        int p_pad = static_cast<int>(align_up(static_cast<size_t>(cfg.prefill_chunk_tokens), 256));
        M_max = std::max(p_pad, cfg.max_batch_size);
        M_max = static_cast<int>(align_up(static_cast<size_t>(M_max), 256));

        load_weights();
        init_rope();
        alloc_scratch_and_kv();

        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (cfg.verbose) {
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            double kv_b_per_el = cfg.nvfp4_kv ? 0.5625
                               : cfg.kv_hybrid ? ((3.0 * 1.0 + 29.0 * 0.5625) / 32.0)
                                               : 1.0;
            const char* gm_name = (cfg.gemm_mode == 0) ? "FP8"
                                : (cfg.gemm_mode == 1) ? "MXFP8"
                                : (cfg.gemm_mode == 2) ? "HYBRID(4+MX8)"
                                : (cfg.gemm_mode == 3) ? "NVFP4"
                                : (cfg.gemm_mode == 4) ? "HYBRID_SAFE(FP8+NV4-L1..30)"
                                                       : "HYBRID_SAFE_MX8(MX8+NV4-L1..30)";
            const char* kv_name = cfg.nvfp4_kv ? "NVFP4" : (cfg.kv_hybrid ? "HYBRID(FP8-L0,1,31+NV4)" : "FP8");
            const char* at_name = cfg.fp8_attn ? "SM120-TC" : (cfg.fp8_attn_prefill_only ? "SM120-PRE+FI-DEC" : "FI-BF16Q");
            const char* lm_name = (dt_lm_head == 0) ? "BF16" : (dt_lm_head == 1 ? "DYN-FP8" : (dt_lm_head == 2 ? "MXFP8" : "NVFP4"));
            std::printf("[HyMtEngine GPU %d] Loaded Hy-MT3-1.8B (%s) in %.1f ms | KV=%s attn=%s pages=%d (%d tokens, page=%d, %.2f GiB) | VRAM=%.2f/%.2f GiB | lm=%s graph=%s\n",
                        cfg.device_id, gm_name, load_ms, kv_name, at_name,
                        num_total_pages, num_total_pages * cfg.page_size, cfg.page_size,
                        static_cast<double>(num_total_pages) * cfg.page_size * kLayers * 2.0 * kHKV * kHD * kv_b_per_el / (1024.0 * 1024.0 * 1024.0),
                        static_cast<double>(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<double>(tot_b) / (1024.0 * 1024.0 * 1024.0),
                        lm_name,
                        cfg.use_cuda_graph ? "ON" : "OFF");
            std::fflush(stdout);
        }
    }

    ~Impl() {
        cudaSetDevice(cfg.device_id);
        if (stream) cudaStreamSynchronize(stream);
        for (auto& kv : static_decode_buckets) kv.second.destroy();
        for (auto& kv : small_decode_graphs) kv.second.destroy();
        for (auto& kv : gemm_cache) kv.second.destroy();
        fi_ws.destroy();
        if (kv_sf_pool_raw) cudaFree(kv_sf_pool_raw);
        if (kv_pool_raw) cudaFree(kv_pool_raw);
        if (d_dec_meta) cudaFree(d_dec_meta);
        if (h_dec_meta) cudaFreeHost(h_dec_meta);
        if (d_dec_qo_indptr) cudaFree(d_dec_qo_indptr);
        if (d_token_ids) cudaFree(d_token_ids);
        if (d_pos_ids) cudaFree(d_pos_ids);
        if (d_kv_pids) cudaFree(d_kv_pids);
        if (d_kv_poffs) cudaFree(d_kv_poffs);
        if (d_qo_indptr) cudaFree(d_qo_indptr);
        if (d_kv_indptr) cudaFree(d_kv_indptr);
        if (d_kv_indices) cudaFree(d_kv_indices);
        if (d_kv_last_len) cudaFree(d_kv_last_len);
        if (d_gather_rows) cudaFree(d_gather_rows);
        if (d_tile_req_id) cudaFree(d_tile_req_id);
        if (d_tile_q_off)  cudaFree(d_tile_q_off);
        if (h_token_ids) cudaFreeHost(h_token_ids);
        if (h_pos_ids) cudaFreeHost(h_pos_ids);
        if (h_kv_pids) cudaFreeHost(h_kv_pids);
        if (h_kv_poffs) cudaFreeHost(h_kv_poffs);
        if (h_qo_indptr) cudaFreeHost(h_qo_indptr);
        if (h_kv_indptr) cudaFreeHost(h_kv_indptr);
        if (h_kv_indices) cudaFreeHost(h_kv_indices);
        if (h_kv_last_len) cudaFreeHost(h_kv_last_len);
        if (h_gather_rows) cudaFreeHost(h_gather_rows);
        if (h_tile_req_id) cudaFreeHost(h_tile_req_id);
        if (h_tile_q_off)  cudaFreeHost(h_tile_q_off);
        if (h_best_id) cudaFreeHost(h_best_id);
        if (act_l2_arena) cudaFree(act_l2_arena);
        if (act_x_sf_mx) cudaFree(act_x_sf_mx);
        if (act_x_sf_fp4) cudaFree(act_x_sf_fp4);
        if (act_attn_o) cudaFree(act_attn_o);
        if (act_gu) cudaFree(act_gu);
        if (act_lm_in) cudaFree(act_lm_in);
        if (act_logits_chunk) cudaFree(act_logits_chunk);
        if (act_best_val) cudaFree(act_best_val);
        if (act_best_id) cudaFree(act_best_id);
        if (cos_table) cudaFree(cos_table);
        if (sin_table) cudaFree(sin_table);
        if (lm_head_q) cudaFree(lm_head_q);
        if (lm_head_sf) cudaFree(lm_head_sf);
        if (extra_quant_arena) cudaFree(extra_quant_arena);
        if (d_sf_ones_ue8m0) cudaFree(d_sf_ones_ue8m0);
        if (weight_arena) cudaFree(weight_arena);
        if (d_lm_row_scale) cudaFree(d_lm_row_scale);
        if (d_scale_one) cudaFree(d_scale_one);
        if (lt_ws) cudaFree(lt_ws);
        if (lt) cublasLtDestroy(lt);
        if (stream) cudaStreamDestroy(stream);
    }

    void load_weights() {
        SafetensorsMmap sf;
        sf.open_file(cfg.model_dir + "/model.safetensors");

        size_t total_b = 0;
        auto plan = [&](size_t b) { size_t cur = total_b; total_b = align_up(total_b + b, 256); return cur; };

        size_t off_emb   = plan(static_cast<size_t>(kVocabPad) * kD * 2);
        size_t off_fnorm = plan(static_cast<size_t>(kD) * 2);

        struct LayerOffs {
            size_t in_ln, post_ln, q_ln, k_ln, w_qkv, w_o, w_gu, w_down;
        } lo[kLayers];
        for (int l = 0; l < kLayers; ++l) {
            lo[l].in_ln   = plan(static_cast<size_t>(kD) * 2);
            lo[l].post_ln = plan(static_cast<size_t>(kD) * 2);
            lo[l].q_ln    = plan(static_cast<size_t>(kHD) * 2);
            lo[l].k_ln    = plan(static_cast<size_t>(kHD) * 2);
            lo[l].w_qkv   = plan(static_cast<size_t>(3072) * kD);
            lo[l].w_o     = plan(static_cast<size_t>(kD) * kD);
            lo[l].w_gu    = plan(static_cast<size_t>(2 * kH) * kD);
            lo[l].w_down  = plan(static_cast<size_t>(kD) * kH);
        }

        HY_CUDA_CHECK(cudaMalloc(&weight_arena, total_b));
        HY_CUDA_CHECK(cudaMemset(weight_arena + off_emb, 0, static_cast<size_t>(kVocabPad) * kD * 2));

        embed_bf16   = reinterpret_cast<__nv_bfloat16*>(weight_arena + off_emb);
        final_norm_w = reinterpret_cast<__nv_bfloat16*>(weight_arena + off_fnorm);

        auto copy_tensor = [&](void* dst, const std::string& name, size_t expected_b) {
            const auto& e = sf.require(name);
            if (e.nbytes != expected_b) {
                throw std::runtime_error("Unexpected byte size for " + name);
            }
            HY_CUDA_CHECK(cudaMemcpy(dst, e.data, expected_b, cudaMemcpyHostToDevice));
        };

        copy_tensor(embed_bf16, "model.embed_tokens.weight", static_cast<size_t>(kVocab) * kD * 2);
        copy_tensor(final_norm_w, "model.norm.weight", static_cast<size_t>(kD) * 2);

        for (int l = 0; l < kLayers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.in_ln   = reinterpret_cast<__nv_bfloat16*>(weight_arena + lo[l].in_ln);
            lw.post_ln = reinterpret_cast<__nv_bfloat16*>(weight_arena + lo[l].post_ln);
            lw.q_ln    = reinterpret_cast<__nv_bfloat16*>(weight_arena + lo[l].q_ln);
            lw.k_ln    = reinterpret_cast<__nv_bfloat16*>(weight_arena + lo[l].k_ln);
            lw.w_qkv   = weight_arena + lo[l].w_qkv;
            lw.w_o     = weight_arena + lo[l].w_o;
            lw.w_gu    = weight_arena + lo[l].w_gu;
            lw.w_down  = weight_arena + lo[l].w_down;
            if (cfg.gemm_mode == 4) {
                // hybrid_safe: FP8 FAST_ACCUM=1 for Attn + L0/L31 MLP + DYN-FP8 head; SM120 NVFP4 for L1..L30 MLP!
                lw.dt_attn = 1;
                lw.dt_mlp  = (l == 0 || l == kLayers - 1) ? 1 : 3;
            } else if (cfg.gemm_mode == 5) {
                // hybrid_safe_mx8: Lossless 838T MXFP8 for ALL 32L Attn + L0/L31 MLP (+ MXFP8 head unless --fp8-lm-head);
                // 1,676T SM120 NVFP4 for L1..L30 MLP!
                lw.dt_attn = 2;
                lw.dt_mlp  = (l == 0 || l == kLayers - 1) ? 2 : 3;
            } else {
                lw.dt_attn = (cfg.gemm_mode == 0) ? 1 : ((cfg.gemm_mode == 3) ? 3 : 2);
                lw.dt_mlp  = (cfg.gemm_mode == 0) ? 1 : ((cfg.gemm_mode == 1) ? 2 : 3);
            }

            copy_tensor(lw.in_ln,   p + "input_layernorm.weight",          static_cast<size_t>(kD) * 2);
            copy_tensor(lw.post_ln, p + "post_attention_layernorm.weight", static_cast<size_t>(kD) * 2);
            copy_tensor(lw.q_ln,    p + "self_attn.query_layernorm.weight", static_cast<size_t>(kHD) * 2);
            copy_tensor(lw.k_ln,    p + "self_attn.key_layernorm.weight",   static_cast<size_t>(kHD) * 2);

            // Pack Q, K, V contiguously into w_qkv [3072, 2048]
            copy_tensor(lw.w_qkv,                        p + "self_attn.q_proj.weight", static_cast<size_t>(2048) * kD);
            copy_tensor(lw.w_qkv + 2048ull * kD,         p + "self_attn.k_proj.weight", static_cast<size_t>(512) * kD);
            copy_tensor(lw.w_qkv + (2048 + 512ull) * kD, p + "self_attn.v_proj.weight", static_cast<size_t>(512) * kD);
            copy_tensor(lw.w_o,                          p + "self_attn.o_proj.weight", static_cast<size_t>(kD) * kD);

            // Pack Gate, Up contiguously into w_gu [12288, 2048]
            copy_tensor(lw.w_gu,                  p + "mlp.gate_proj.weight", static_cast<size_t>(kH) * kD);
            copy_tensor(lw.w_gu + kH * 1ull * kD, p + "mlp.up_proj.weight",   static_cast<size_t>(kH) * kD);
            copy_tensor(lw.w_down,                p + "mlp.down_proj.weight", static_cast<size_t>(kD) * kH);

            float q_is = sf.get_scalar_f32(p + "self_attn.q_proj.input_scale");
            float q_ws = sf.get_scalar_f32(p + "self_attn.q_proj.weight_scale");
            float k_ws = sf.get_scalar_f32(p + "self_attn.k_proj.weight_scale");
            float v_ws = sf.get_scalar_f32(p + "self_attn.v_proj.weight_scale");
            lw.inv_qkv_in_scale = 1.0f / q_is;
            lw.alpha_qkv = q_is * q_ws;
            lw.ratio_k   = k_ws / q_ws;
            lw.ratio_v   = v_ws / q_ws;

            float o_is = sf.get_scalar_f32(p + "self_attn.o_proj.input_scale");
            float o_ws = sf.get_scalar_f32(p + "self_attn.o_proj.weight_scale");
            lw.inv_o_in_scale = 1.0f / o_is;
            lw.alpha_o = o_is * o_ws;

            float g_is = sf.get_scalar_f32(p + "mlp.gate_proj.input_scale");
            float g_ws = sf.get_scalar_f32(p + "mlp.gate_proj.weight_scale");
            float u_ws = sf.get_scalar_f32(p + "mlp.up_proj.weight_scale");
            lw.inv_gu_in_scale = 1.0f / g_is;
            lw.alpha_gu = g_is * g_ws;
            lw.ratio_up = u_ws / g_ws;

            float d_is = sf.get_scalar_f32(p + "mlp.down_proj.input_scale");
            float d_ws = sf.get_scalar_f32(p + "mlp.down_proj.weight_scale");
            lw.inv_down_in_scale = 1.0f / d_is;
            lw.alpha_down = d_is * d_ws;

            if (lw.dt_attn == 2) {
                // Lossless MXFP8: original FP8 weights + uniform UE8M0=127 (1.0), dynamic block-32 activations!
                lw.alpha_qkv = q_ws;
                lw.alpha_o   = o_ws;
            }
            if (lw.dt_mlp == 2) {
                lw.alpha_gu   = g_ws;
                lw.alpha_down = d_ws;
            }
        }

        // Allocate shared constant UE8M0=127 (1.0) SF buffer for lossless MXFP8 layers
        if (cfg.gemm_mode == 1 || cfg.gemm_mode == 2 || cfg.gemm_mode == 5) {
            size_t ones_sz = hy_sf_swizzled_bytes(12288, 6144, 32);
            HY_CUDA_CHECK(cudaMalloc(&d_sf_ones_ue8m0, ones_sz));
            HY_CUDA_CHECK(cudaMemset(d_sf_ones_ue8m0, 127, ones_sz));
            for (int l = 0; l < kLayers; ++l) {
                if (layers[l].dt_attn == 2) { layers[l].sf_qkv = d_sf_ones_ue8m0; layers[l].sf_o = d_sf_ones_ue8m0; }
                if (layers[l].dt_mlp  == 2) { layers[l].sf_gu  = d_sf_ones_ue8m0; layers[l].sf_down = d_sf_ones_ue8m0; }
            }
        }

        // Load-time GPU conversion FP8 -> SM120 NVFP4 for NVFP4 layers (gemm_mode == 2, 3, 4, or 5)!
        if (cfg.gemm_mode == 2 || cfg.gemm_mode == 3 || cfg.gemm_mode == 4 || cfg.gemm_mode == 5) {
            size_t q_tot = 0;
            auto qplan = [&](size_t b) { size_t c = q_tot; q_tot = align_up(q_tot + b, 256); return c; };
            struct QOff { size_t qkv_q, qkv_sf, o_q, o_sf, gu_q, gu_sf, dn_q, dn_sf; } qo[kLayers]{};
            for (int l = 0; l < kLayers; ++l) {
                if (layers[l].dt_attn == 3) {
                    qo[l].qkv_q  = qplan(3072ull * kD / 2);
                    qo[l].qkv_sf = qplan(hy_sf_swizzled_bytes(3072, kD, 16));
                    qo[l].o_q    = qplan(static_cast<size_t>(kD) * kD / 2);
                    qo[l].o_sf   = qplan(hy_sf_swizzled_bytes(kD, kD, 16));
                }
                if (layers[l].dt_mlp == 3) {
                    qo[l].gu_q  = qplan(static_cast<size_t>(2 * kH) * kD / 2);
                    qo[l].gu_sf = qplan(hy_sf_swizzled_bytes(2 * kH, kD, 16));
                    qo[l].dn_q  = qplan(static_cast<size_t>(kD) * kH / 2);
                    qo[l].dn_sf = qplan(hy_sf_swizzled_bytes(kD, kH, 16));
                }
            }
            HY_CUDA_CHECK(cudaMalloc(&extra_quant_arena, q_tot));
            HY_CUDA_CHECK(cudaMemset(extra_quant_arena, 0, q_tot));
            uint32_t* d_am = nullptr;
            HY_CUDA_CHECK(cudaMalloc(&d_am, 4));
            auto convert_fp8_to_nvfp4 = [&](const uint8_t* src_fp8, uint8_t* dst_q, uint8_t* dst_sf,
                                            int N, int K, int r1, int r2, float s0, float s1, float s2) -> float {
                HY_CUDA_CHECK(cudaMemset(d_am, 0, 4));
                size_t tot = static_cast<size_t>(N) * K;
                hy_fp8_amax_3slice_kernel<<<static_cast<int>(std::min<size_t>((tot + 255) / 256, 4096)), 256>>>(
                    reinterpret_cast<const __nv_fp8_e4m3*>(src_fp8), N, K, r1, r2, s0, s1, s2, d_am);
                uint32_t am_u = 0; HY_CUDA_CHECK(cudaMemcpy(&am_u, d_am, 4, cudaMemcpyDeviceToHost));
                float am = 0.0f; std::memcpy(&am, &am_u, 4);
                float gs = (am > 0.0f) ? (am / (6.0f * 448.0f)) : 1.0f;
                size_t nblks = static_cast<size_t>(N) * (K / 16);
                hy_quant_fp8_nvfp4_swz_3slice_kernel<<<static_cast<int>((nblks + 255) / 256), 256>>>(
                    reinterpret_cast<const __nv_fp8_e4m3*>(src_fp8), dst_q, dst_sf, N, K, r1, r2, s0, s1, s2, gs);
                return gs;
            };
            for (int l = 0; l < kLayers; ++l) {
                std::string p = "model.layers." + std::to_string(l) + ".";
                auto& lw = layers[l];
                if (lw.dt_attn == 3) {
                    float q_ws = sf.get_scalar_f32(p + "self_attn.q_proj.weight_scale");
                    float k_ws = sf.get_scalar_f32(p + "self_attn.k_proj.weight_scale");
                    float v_ws = sf.get_scalar_f32(p + "self_attn.v_proj.weight_scale");
                    float o_ws = sf.get_scalar_f32(p + "self_attn.o_proj.weight_scale");
                    float gs_qkv = convert_fp8_to_nvfp4(lw.w_qkv, extra_quant_arena + qo[l].qkv_q, extra_quant_arena + qo[l].qkv_sf,
                                                        3072, kD, 2048, 2560, q_ws, k_ws, v_ws);
                    float gs_o   = convert_fp8_to_nvfp4(lw.w_o,   extra_quant_arena + qo[l].o_q,   extra_quant_arena + qo[l].o_sf,
                                                        kD, kD, kD, kD, o_ws, o_ws, o_ws);
                    lw.w_qkv = extra_quant_arena + qo[l].qkv_q; lw.sf_qkv = extra_quant_arena + qo[l].qkv_sf;
                    lw.w_o   = extra_quant_arena + qo[l].o_q;   lw.sf_o   = extra_quant_arena + qo[l].o_sf;
                    lw.alpha_qkv = gs_qkv * kNvfp4ActGs; lw.ratio_k = 1.0f; lw.ratio_v = 1.0f;
                    lw.alpha_o   = gs_o   * kNvfp4ActGs;
                }
                if (lw.dt_mlp == 3) {
                    float g_ws = sf.get_scalar_f32(p + "mlp.gate_proj.weight_scale");
                    float u_ws = sf.get_scalar_f32(p + "mlp.up_proj.weight_scale");
                    float d_ws = sf.get_scalar_f32(p + "mlp.down_proj.weight_scale");
                    float gs_gu = convert_fp8_to_nvfp4(lw.w_gu,   extra_quant_arena + qo[l].gu_q, extra_quant_arena + qo[l].gu_sf,
                                                       2 * kH, kD, kH, 2 * kH, g_ws, u_ws, u_ws);
                    float gs_dn = convert_fp8_to_nvfp4(lw.w_down, extra_quant_arena + qo[l].dn_q, extra_quant_arena + qo[l].dn_sf,
                                                       kD, kH, kD, kD, d_ws, d_ws, d_ws);
                    lw.w_gu   = extra_quant_arena + qo[l].gu_q; lw.sf_gu   = extra_quant_arena + qo[l].gu_sf;
                    lw.w_down = extra_quant_arena + qo[l].dn_q; lw.sf_down = extra_quant_arena + qo[l].dn_sf;
                    lw.alpha_gu   = gs_gu * kNvfp4ActGs; lw.ratio_up = 1.0f;
                    lw.alpha_down = gs_dn * kNvfp4ActGs;
                }
            }
            HY_CUDA_CHECK(cudaDeviceSynchronize());
            cudaFree(d_am);
        }

        // LM head quantization: BF16 / DYN-FP8 (mode=0,4 or mode=5+--fp8-lm-head) / MXFP8 (mode=1,5) / NVFP4 (mode=2,3)
        if (cfg.gemm_mode == 1 || (cfg.gemm_mode == 5 && !cfg.fp8_lm_head)) {
            dt_lm_head = 2; // MXFP8
            size_t sf_sz = hy_sf_swizzled_bytes(kVocabPad, kD, 32);
            HY_CUDA_CHECK(cudaMalloc(&lm_head_q,  static_cast<size_t>(kVocabPad) * kD));
            HY_CUDA_CHECK(cudaMalloc(&lm_head_sf, sf_sz));
            HY_CUDA_CHECK(cudaMemset(lm_head_sf, 127, sf_sz));
            size_t nblks = static_cast<size_t>(kVocabPad) * (kD / 32);
            hy_quant_bf16_mxfp8_swz_kernel<<<static_cast<int>((nblks + 255) / 256), 256>>>(
                embed_bf16, lm_head_q, lm_head_sf, kVocabPad, kD);
        } else if (cfg.gemm_mode == 2 || cfg.gemm_mode == 3) {
            dt_lm_head = 3; // NVFP4
            size_t sf_sz = hy_sf_swizzled_bytes(kVocabPad, kD, 16);
            HY_CUDA_CHECK(cudaMalloc(&lm_head_q,  static_cast<size_t>(kVocabPad) * kD / 2));
            HY_CUDA_CHECK(cudaMalloc(&lm_head_sf, sf_sz));
            HY_CUDA_CHECK(cudaMemset(lm_head_sf, 0, sf_sz));
            uint32_t* d_am = nullptr; HY_CUDA_CHECK(cudaMalloc(&d_am, 4)); HY_CUDA_CHECK(cudaMemset(d_am, 0, 4));
            size_t tot = static_cast<size_t>(kVocabPad) * kD;
            hy_bf16_amax_kernel<<<4096, 256>>>(embed_bf16, tot, d_am);
            uint32_t am_u = 0; HY_CUDA_CHECK(cudaMemcpy(&am_u, d_am, 4, cudaMemcpyDeviceToHost));
            cudaFree(d_am);
            float am = 0.0f; std::memcpy(&am, &am_u, 4);
            lm_head_gs = (am > 0.0f) ? (am / (6.0f * 448.0f)) : 1.0f;
            size_t nblks = static_cast<size_t>(kVocabPad) * (kD / 16);
            hy_quant_bf16_nvfp4_swz_kernel<<<static_cast<int>((nblks + 255) / 256), 256>>>(
                embed_bf16, lm_head_q, lm_head_sf, lm_head_gs, kVocabPad, kD);
        } else if (cfg.fp8_lm_head || cfg.gemm_mode == 4 || cfg.gemm_mode == 5) {
            dt_lm_head = 1; // Per-16K-chunk DYN-FP8 (100% scale-invariant argmax!)
            const auto& emb = sf.require("model.embed_tokens.weight");
            const uint16_t* ep = reinterpret_cast<const uint16_t*>(emb.data);
            HY_CUDA_CHECK(cudaMalloc(&lm_head_q, static_cast<size_t>(kVocabPad) * kD));
            HY_CUDA_CHECK(cudaMemset(lm_head_q, 0, static_cast<size_t>(kVocabPad) * kD));
            for (int c = 0; c < kNumVocabChunks; ++c) {
                int v0 = c * kVocabChunk;
                int v_valid = std::min(kVocabChunk, kVocab - v0);
                int v_gemm  = static_cast<int>(align_up(static_cast<size_t>(v_valid), 128));
                float max_abs = 1e-6f;
                size_t start_el = static_cast<size_t>(v0) * kD;
                size_t end_el   = static_cast<size_t>(v0 + v_valid) * kD;
                for (size_t i = start_el; i < end_el; ++i) {
                    float v = std::fabs(bf16_bits_to_f32(ep[i]));
                    if (v > max_abs) max_abs = v;
                }
                lm_head_chunk_w_scale[c] = max_abs / 448.0f;
                int64_t chunk_el = static_cast<int64_t>(v_gemm) * kD;
                quantize_bf16_to_fp8_e4m3_per_tensor_kernel<<<static_cast<int>((chunk_el + 255) / 256), 256>>>(
                    embed_bf16 + start_el, reinterpret_cast<__nv_fp8_e4m3*>(lm_head_q) + start_el,
                    1.0f / lm_head_chunk_w_scale[c], chunk_el);
            }
        } else {
            dt_lm_head = 0;
        }

        HY_CUDA_CHECK(cudaDeviceSynchronize());
    }

    void init_rope() {
        rope_max_pos = cfg.max_seq_len + 64;
        HY_CUDA_CHECK(cudaMalloc(&cos_table, static_cast<size_t>(rope_max_pos) * 64 * sizeof(float)));
        HY_CUDA_CHECK(cudaMalloc(&sin_table, static_cast<size_t>(rope_max_pos) * 64 * sizeof(float)));
        double base_ntk = 10000.0 * std::pow(1000.0, 128.0 / 126.0);
        int total = rope_max_pos * 64;
        build_rope_table_kernel<<<(total + 255) / 256, 256>>>(cos_table, sin_table, base_ntk, rope_max_pos);
        HY_CUDA_CHECK(cudaDeviceSynchronize());
    }

    void alloc_scratch_and_kv() {
        auto alloc_zero = [](auto*& ptr, size_t bytes) {
            HY_CUDA_CHECK(cudaMalloc(&ptr, bytes));
            HY_CUDA_CHECK(cudaMemset(ptr, 0, bytes));
        };
        // Pack hot Decode activations contiguously inside act_l2_arena and pin in RTX 5090 96 MiB L2!
        size_t l2_cur = 0;
        auto l2_bump = [&](size_t b) { size_t c = l2_cur; l2_cur = align_up(l2_cur + b, 256); return c; };
        size_t off_hid  = l2_bump(static_cast<size_t>(M_max) * kD * 2);
        size_t off_xfp8 = l2_bump(static_cast<size_t>(M_max) * kH);
        size_t off_q    = l2_bump(static_cast<size_t>(M_max) * kD * 2);
        size_t off_qkv  = l2_bump(static_cast<size_t>(M_max) * 3072 * 2);
        HY_CUDA_CHECK(cudaMalloc(&act_l2_arena, l2_cur));
        HY_CUDA_CHECK(cudaMemset(act_l2_arena, 0, l2_cur));
        act_hidden = reinterpret_cast<__nv_bfloat16*>(act_l2_arena + off_hid);
        act_x_fp8  = reinterpret_cast<__nv_fp8_e4m3*>(act_l2_arena + off_xfp8);
        act_q      = reinterpret_cast<__nv_bfloat16*>(act_l2_arena + off_q);
        act_qkv    = reinterpret_cast<__nv_bfloat16*>(act_l2_arena + off_qkv);

        // Pin hot decode working set (~36 MiB <= max persisting L2) so KV/weights never evict act_hidden & act_x_fp8!
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cfg.device_id) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
            size_t want_pin = std::min<size_t>(static_cast<size_t>(prop.persistingL2CacheMaxSize), 48ull * 1024 * 1024);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want_pin) == cudaSuccess) {
                act_l2_pin_bytes = std::min<size_t>(want_pin, l2_cur);
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr  = act_l2_arena;
                attr.accessPolicyWindow.num_bytes = act_l2_pin_bytes;
                attr.accessPolicyWindow.hitRatio  = 1.0f;
                attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
                cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
        }

        size_t sf_mx_b  = hy_sf_swizzled_bytes(M_max, kH, 32);
        size_t sf_fp4_b = hy_sf_swizzled_bytes(M_max, kH, 16);
        HY_CUDA_CHECK(cudaMalloc(&act_x_sf_mx,  sf_mx_b));
        HY_CUDA_CHECK(cudaMemset(act_x_sf_mx,  127, sf_mx_b));
        HY_CUDA_CHECK(cudaMalloc(&act_x_sf_fp4, sf_fp4_b));
        HY_CUDA_CHECK(cudaMemset(act_x_sf_fp4, 0, sf_fp4_b));
        alloc_zero(act_attn_o, static_cast<size_t>(M_max) * kD * 2);
        alloc_zero(act_gu,     static_cast<size_t>(M_max) * (2 * kH) * 2);

        int B_lm = std::max(cfg.max_batch_size, 256);
        alloc_zero(act_lm_in,        static_cast<size_t>(B_lm) * kD * 2);
        alloc_zero(act_logits_chunk, static_cast<size_t>(B_lm) * kVocabChunk * 2);
        alloc_zero(act_best_val,     static_cast<size_t>(B_lm) * sizeof(float));
        alloc_zero(act_best_id,      static_cast<size_t>(B_lm) * sizeof(int32_t));

        fi_ws.init(128ull * 1024 * 1024, 16ull * 1024 * 1024);

        int max_pages_per_seq = (cfg.max_seq_len + cfg.page_size - 1) / cfg.page_size + 2;
        max_indices_cap = static_cast<size_t>(cfg.max_batch_size) * max_pages_per_seq + 4096;
        auto alloc_pair = [](int32_t*& d, int32_t*& h, size_t n) {
            HY_CUDA_CHECK(cudaMalloc(&d, n * sizeof(int32_t)));
            HY_CUDA_CHECK(cudaMallocHost(&h, n * sizeof(int32_t)));
            HY_CUDA_CHECK(cudaMemset(d, 0, n * sizeof(int32_t)));
            std::memset(h, 0, n * sizeof(int32_t));
        };
        alloc_pair(d_token_ids,   h_token_ids,   static_cast<size_t>(M_max));
        alloc_pair(d_pos_ids,     h_pos_ids,     static_cast<size_t>(M_max));
        alloc_pair(d_kv_pids,     h_kv_pids,     static_cast<size_t>(M_max));
        alloc_pair(d_kv_poffs,    h_kv_poffs,    static_cast<size_t>(M_max));
        alloc_pair(d_qo_indptr,   h_qo_indptr,   static_cast<size_t>(cfg.max_batch_size) + 2);
        alloc_pair(d_kv_indptr,   h_kv_indptr,   static_cast<size_t>(cfg.max_batch_size) + 2);
        alloc_pair(d_kv_indices,  h_kv_indices,  max_indices_cap);
        alloc_pair(d_kv_last_len, h_kv_last_len, static_cast<size_t>(cfg.max_batch_size) + 2);
        alloc_pair(d_gather_rows, h_gather_rows, static_cast<size_t>(cfg.max_batch_size) + 2);
        alloc_pair(d_tile_req_id, h_tile_req_id, static_cast<size_t>(M_max) + cfg.max_batch_size + 4);
        alloc_pair(d_tile_q_off,  h_tile_q_off,  static_cast<size_t>(M_max) + cfg.max_batch_size + 4);
        HY_CUDA_CHECK(cudaMallocHost(&h_best_id, static_cast<size_t>(B_lm) * sizeof(int32_t)));

        // Single contiguous pinned/device buffer for 1-shot Decode H2D metadata DMA
        dec_meta_stride = align_up(static_cast<size_t>(cfg.max_batch_size) + 4, 32);
        size_t total_dec_ints = 6 * dec_meta_stride + max_indices_cap;
        alloc_pair(d_dec_meta, h_dec_meta, total_dec_ints);

        // Invariant decode qo_indptr = [0, 1, 2, ..., max_batch_size] (uploaded ONCE!)
        std::vector<int32_t> h_dec_qo(cfg.max_batch_size + 1);
        std::iota(h_dec_qo.begin(), h_dec_qo.end(), 0);
        HY_CUDA_CHECK(cudaMalloc(&d_dec_qo_indptr, (cfg.max_batch_size + 1) * sizeof(int32_t)));
        HY_CUDA_CHECK(cudaMemcpy(d_dec_qo_indptr, h_dec_qo.data(), (cfg.max_batch_size + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

        dec_meta_ptrs.token_ids   = d_dec_meta + 0 * dec_meta_stride;
        dec_meta_ptrs.pos_ids     = d_dec_meta + 1 * dec_meta_stride;
        dec_meta_ptrs.kv_pids     = d_dec_meta + 2 * dec_meta_stride;
        dec_meta_ptrs.kv_poffs    = d_dec_meta + 3 * dec_meta_stride;
        dec_meta_ptrs.kv_indptr   = d_dec_meta + 4 * dec_meta_stride;
        dec_meta_ptrs.kv_last_len = d_dec_meta + 5 * dec_meta_stride;
        dec_meta_ptrs.kv_indices  = d_dec_meta + 6 * dec_meta_stride;
        dec_meta_ptrs.qo_indptr   = d_dec_qo_indptr;

        // Allocate Paged KV pool (FP8: 128 B/h/t, NVFP4: 72 B/h/t, or HYBRID: L0,1,31 FP8 + L2..30 NVFP4!)
        auto layer_is_nv4 = [&](int l) { return cfg.nvfp4_kv || (cfg.kv_hybrid && l >= 2 && l < kLayers - 1); };
        int n_nv4_layers = 0, n_fp8_layers = 0;
        for (int l = 0; l < kLayers; ++l) { if (layer_is_nv4(l)) ++n_nv4_layers; else ++n_fp8_layers; }
        size_t free_b = 0, tot_b = 0;
        HY_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        size_t safe_free = (free_b > 32ull * 1024 * 1024) ? (free_b - 32ull * 1024 * 1024) : free_b;
        size_t kv_budget = static_cast<size_t>(static_cast<double>(safe_free) * cfg.kv_mem_fraction);
        size_t bytes_per_page_all_layers = (static_cast<size_t>(n_fp8_layers) * kHD
                                          + static_cast<size_t>(n_nv4_layers) * (kHD / 2 + kHD / 16))
                                         * 2ull * cfg.page_size * kHKV;
        num_total_pages = static_cast<int>(kv_budget / bytes_per_page_all_layers);
        if (num_total_pages < 512) throw std::runtime_error("Insufficient VRAM for KV cache pool");

        size_t fp8_layer_b = static_cast<size_t>(num_total_pages) * cfg.page_size * kHKV * kHD;
        size_t fp4_layer_b = static_cast<size_t>(num_total_pages) * cfg.page_size * kHKV * (kHD / 2);
        size_t sf_layer_b  = static_cast<size_t>(num_total_pages) * cfg.page_size * kHKV * (kHD / 16);
        size_t total_kv_b  = static_cast<size_t>(n_fp8_layers) * 2ull * fp8_layer_b
                           + static_cast<size_t>(n_nv4_layers) * 2ull * fp4_layer_b;
        HY_CUDA_CHECK(cudaMalloc(&kv_pool_raw, total_kv_b));
        HY_CUDA_CHECK(cudaMemset(kv_pool_raw, 0, total_kv_b));
        if (n_nv4_layers > 0) {
            size_t total_sf_b = static_cast<size_t>(n_nv4_layers) * 2ull * sf_layer_b;
            HY_CUDA_CHECK(cudaMalloc(&kv_sf_pool_raw, total_sf_b));
            HY_CUDA_CHECK(cudaMemset(kv_sf_pool_raw, 0, total_sf_b));
        }
        size_t kv_off = 0, sf_off = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (layer_is_nv4(l)) {
                k_cache_fp4[l] = reinterpret_cast<__nv_fp4x2_e2m1*>(kv_pool_raw + kv_off); kv_off += fp4_layer_b;
                v_cache_fp4[l] = reinterpret_cast<__nv_fp4x2_e2m1*>(kv_pool_raw + kv_off); kv_off += fp4_layer_b;
                k_cache_sf[l]  = kv_sf_pool_raw + sf_off; sf_off += sf_layer_b;
                v_cache_sf[l]  = kv_sf_pool_raw + sf_off; sf_off += sf_layer_b;
            } else {
                k_cache[l] = reinterpret_cast<__nv_fp8_e4m3*>(kv_pool_raw + kv_off); kv_off += fp8_layer_b;
                v_cache[l] = reinterpret_cast<__nv_fp8_e4m3*>(kv_pool_raw + kv_off); kv_off += fp8_layer_b;
            }
        }
        free_pages.resize(num_total_pages);
        for (int i = 0; i < num_total_pages; ++i) free_pages[i] = num_total_pages - 1 - i;
    }

    int32_t alloc_page() {
        if (free_pages.empty()) throw std::runtime_error("Out of KV cache pages!");
        int32_t p = free_pages.back();
        free_pages.pop_back();
        return p;
    }

    void free_page(int32_t p) {
        free_pages.push_back(p);
    }

    // Lookup (or create & optionally autotune) cuBLASLt GEMM plan for (M, N, K, dtype_mode, beta_one)
    LtGemmPlan& get_gemm_plan(int M, int N, int K, int dtype_mode, bool beta_one,
                              const void* sample_W, const void* sample_X, void* sample_Y,
                              const void* sample_sfW, const void* sample_sfX,
                              bool allow_autotune) {
        LtGemmKey key{M, N, K, dtype_mode, beta_one};
        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) return it->second;

        LtGemmPlan plan{};
        cudaDataType_t dt_in = (dtype_mode == 0) ? CUDA_R_16BF
                             : (dtype_mode == 3) ? CUDA_R_4F_E2M1
                                                 : CUDA_R_8F_E4M3;
        HY_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        if (dtype_mode == 1) {
            int8_t fast_acc = 1;
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)));
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_one, sizeof(d_scale_one)));
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_one, sizeof(d_scale_one)));
        } else if (dtype_mode == 2 || dtype_mode == 3) {
            int32_t sm = (dtype_mode == 2) ? static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0)
                                           : static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sample_sfW, sizeof(sample_sfW)));
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sample_sfX, sizeof(sample_sfX)));
        }
        HY_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layoutA, dt_in, K, N, K));
        HY_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layoutB, dt_in, K, M, K));
        HY_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layoutC, CUDA_R_16BF, N, M, N));

        cublasLtMatmulPreference_t pref;
        HY_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        HY_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[16];
        int returned = 0;
        HY_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, plan.desc, plan.layoutA, plan.layoutB, plan.layoutC, plan.layoutC, pref, 16, res, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned <= 0) {
            throw std::runtime_error("No cuBLASLt heuristic for M=" + std::to_string(M) +
                                     " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                     " dt=" + std::to_string(dtype_mode));
        }
        plan.algo = res[0].algo;

        if (allow_autotune && returned > 1 && M >= 64) {
            void* tune_Y = beta_one ? static_cast<void*>(act_qkv) : sample_Y;
            float alpha = 1e-4f, beta = beta_one ? 1.0f : 0.0f;
            float best_ms = 1e9f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            int limit = std::min(returned, 10);
            for (int i = 0; i < limit; ++i) {
                cublasStatus_t st = cublasLtMatmul(lt, plan.desc, &alpha, sample_W, plan.layoutA,
                                                   sample_X, plan.layoutB, &beta, tune_Y, plan.layoutC,
                                                   tune_Y, plan.layoutC, &res[i].algo, lt_ws, lt_ws_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaStreamSynchronize(stream);
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 5; ++r) {
                    cublasLtMatmul(lt, plan.desc, &alpha, sample_W, plan.layoutA,
                                   sample_X, plan.layoutB, &beta, tune_Y, plan.layoutC,
                                   tune_Y, plan.layoutC, &res[i].algo, lt_ws, lt_ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; plan.algo = res[i].algo; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            plan.tuned = true;
        }

        auto [ins_it, _] = gemm_cache.emplace(key, plan);
        return ins_it->second;
    }

    void run_gemm(int M, int N, int K, int dtype_mode, float alpha, bool beta_one,
                  const void* W, const void* X, void* Y,
                  const void* sfW = nullptr, const void* sfX = nullptr) {
        LtGemmPlan& plan = get_gemm_plan(M, N, K, dtype_mode, beta_one, W, X, Y, sfW, sfX, /*allow_autotune=*/false);
        if (dtype_mode == 2 || dtype_mode == 3) {
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfW, sizeof(sfW)));
            HY_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfX, sizeof(sfX)));
        }
        float beta = beta_one ? 1.0f : 0.0f;
        HY_CUBLAS_CHECK(cublasLtMatmul(
            lt, plan.desc, &alpha, W, plan.layoutA, X, plan.layoutB,
            &beta, Y, plan.layoutC, Y, plan.layoutC, &plan.algo, lt_ws, lt_ws_bytes, stream));
    }

    uint8_t* sf_x_for(int dt) const { return (dt == 2) ? act_x_sf_mx : act_x_sf_fp4; }

    void autotune_layer_gemms(int M) {
        // Tune all unique (dt_attn, dt_mlp) configurations across layers (e.g. L0 FP8 + L1 NVFP4 in hybrid_safe!)
        uint32_t seen_attn = 0, seen_mlp = 0;
        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = layers[l];
            if (!(seen_attn & (1u << lw.dt_attn))) {
                seen_attn |= (1u << lw.dt_attn);
                get_gemm_plan(M, 3072, kD, lw.dt_attn, false, lw.w_qkv, act_x_fp8, act_qkv, lw.sf_qkv, sf_x_for(lw.dt_attn), true);
                get_gemm_plan(M, kD, kD, lw.dt_attn, true, lw.w_o, act_x_fp8, act_hidden, lw.sf_o, sf_x_for(lw.dt_attn), true);
            }
            if (!(seen_mlp & (1u << lw.dt_mlp))) {
                seen_mlp |= (1u << lw.dt_mlp);
                get_gemm_plan(M, 2 * kH, kD, lw.dt_mlp, false, lw.w_gu, act_x_fp8, act_gu, lw.sf_gu, sf_x_for(lw.dt_mlp), true);
                get_gemm_plan(M, kD, kH, lw.dt_mlp, true, lw.w_down, act_x_fp8, act_hidden, lw.sf_down, sf_x_for(lw.dt_mlp), true);
            }
        }
    }

    void autotune_lm_gemms(int B) {
        for (int c = 0; c < kNumVocabChunks; ++c) {
            int v0 = c * kVocabChunk;
            int v_valid = std::min(kVocabChunk, kVocab - v0);
            int v_gemm = static_cast<int>(align_up(static_cast<size_t>(v_valid), 128));
            if (dt_lm_head == 0) {
                get_gemm_plan(B, v_gemm, kD, 0, false, embed_bf16, act_lm_in, act_logits_chunk, nullptr, nullptr, true);
            } else {
                get_gemm_plan(B, v_gemm, kD, dt_lm_head, false, lm_head_q, act_x_fp8, act_logits_chunk, lm_head_sf, sf_x_for(dt_lm_head), true);
            }
        }
    }

    int build_prefill_tiles(const int32_t* qo_ind, int B_new) {
        int nt = 0;
        for (int r = 0; r < B_new; ++r) {
            int ql = qo_ind[r + 1] - qo_ind[r];
            for (int q = 0; q < ql; q += 64) {
                h_tile_req_id[nt] = r;
                h_tile_q_off[nt]  = q;
                ++nt;
            }
        }
        if (nt > 0) {
            HY_CUDA_CHECK(cudaMemcpyAsync(d_tile_req_id, h_tile_req_id, nt * 4, cudaMemcpyHostToDevice, stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(d_tile_q_off,  h_tile_q_off,  nt * 4, cudaMemcpyHostToDevice, stream));
        }
        return nt;
    }

    // Core 32-layer Transformer forward (shared by Prefill & Decode, 100% CUDA Graph capturable!)
    void launch_32_layers(
        int M,
        FlashInferWorkspace& ws_ref,
        const PrefillPlanHandle& fi_plan,
        const StepMetaPtrs& meta,
        StepProfile* prof = nullptr,
        bool is_decode = false,
        int prefill_num_tiles = 0
    ) {
        const bool use_sm120_decode = cfg.fp8_attn && is_decode;
        const bool want_sm120_pre   = (cfg.fp8_attn || cfg.fp8_attn_prefill_only) && !is_decode && (prefill_num_tiles > 0);

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        auto mark_start = [&]() { if (prof) cudaEventRecord(ev0, stream); };
        auto mark_add   = [&](double& acc) {
            if (prof) {
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                acc += ms;
            }
        };
        if (prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

        mark_start();
        embedding_lookup_2048_kernel<<<M, 256, 0, stream>>>(meta.token_ids, embed_bf16, act_hidden, M);
        mark_add(prof->fused_ms);

        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = layers[l];
            uint8_t* xq = reinterpret_cast<uint8_t*>(act_x_fp8);

            // 1. Input RMSNorm -> FP8 / MXFP8 / NVFP4
            mark_start();
            if (lw.dt_attn == 1) {
                rmsnorm_2048_to_fp8_kernel<<<M, 128, 0, stream>>>(
                    act_hidden, lw.in_ln, act_x_fp8, lw.inv_qkv_in_scale, kRmsEps, M);
            } else if (lw.dt_attn == 2) {
                rmsnorm_2048_to_quant_kernel<1><<<M, 128, 0, stream>>>(
                    act_hidden, lw.in_ln, xq, act_x_sf_mx, kRmsEps, M);
            } else {
                rmsnorm_2048_to_quant_kernel<2><<<M, 128, 0, stream>>>(
                    act_hidden, lw.in_ln, xq, act_x_sf_fp4, kRmsEps, M);
            }
            mark_add(prof->fused_ms);

            // 2. Fused QKV GEMM: [M, 2048] @ [3072, 2048]^T -> act_qkv [M, 3072] BF16
            mark_start();
            run_gemm(M, 3072, kD, lw.dt_attn, lw.alpha_qkv, false, lw.w_qkv, act_x_fp8, act_qkv, lw.sf_qkv, sf_x_for(lw.dt_attn));
            mark_add(prof->gemm_ms);

            // 3. Fused DynamicNTKAlpha RoPE + QK-RMSNorm + Paged KV Write (BF16 Q or Direct FP8 Q!)
            const bool lay_nv4 = (k_cache_fp4[l] != nullptr);
            const bool lay_sm120_pre = want_sm120_pre && !lay_nv4;
            const bool lay_q_fp8 = use_sm120_decode || lay_sm120_pre;
            mark_start();
            if (lay_nv4) {
                if (lay_q_fp8) {
                    fused_qkv_rope_qknorm_kvwrite_nvfp4_kernel<true><<<M, 256, 0, stream>>>(
                        act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                        meta.pos_ids, meta.kv_pids, meta.kv_poffs,
                        act_q, k_cache_fp4[l], v_cache_fp4[l], k_cache_sf[l], v_cache_sf[l],
                        lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, M);
                } else {
                    fused_qkv_rope_qknorm_kvwrite_nvfp4_kernel<false><<<M, 256, 0, stream>>>(
                        act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                        meta.pos_ids, meta.kv_pids, meta.kv_poffs,
                        act_q, k_cache_fp4[l], v_cache_fp4[l], k_cache_sf[l], v_cache_sf[l],
                        lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, M);
                }
            } else {
                if (lay_q_fp8) {
                    fused_qkv_rope_qknorm_kvwrite_fp8_kernel<true><<<M, 256, 0, stream>>>(
                        act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                        meta.pos_ids, meta.kv_pids, meta.kv_poffs,
                        act_q, k_cache[l], v_cache[l],
                        lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, M);
                } else {
                    fused_qkv_rope_qknorm_kvwrite_fp8_kernel<false><<<M, 256, 0, stream>>>(
                        act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                        meta.pos_ids, meta.kv_pids, meta.kv_poffs,
                        act_q, k_cache[l], v_cache[l],
                        lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, M);
                }
            }
            mark_add(prof->fused_ms);

            // 4. Attention: SM120 Native 838T MXFP8-QMMA Prefill / Block-16 TC Decode OR FlashInfer Fused Epilogue!
            mark_start();
            bool fused_q_done = false;
            if (use_sm120_decode) {
                if (lay_nv4) {
                    k_hy_paged_decode_sm120<true><<<dim3(4, M), 128, 0, stream>>>(
                        reinterpret_cast<const __nv_fp8_e4m3*>(act_q),
                        k_cache_fp4[l], v_cache_fp4[l], k_cache_sf[l], v_cache_sf[l],
                        meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                        M, lw.dt_attn, lw.inv_o_in_scale, xq, sf_x_for(lw.dt_attn));
                } else {
                    k_hy_paged_decode_sm120<false><<<dim3(4, M), 128, 0, stream>>>(
                        reinterpret_cast<const __nv_fp8_e4m3*>(act_q),
                        k_cache[l], v_cache[l], nullptr, nullptr,
                        meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                        M, lw.dt_attn, lw.inv_o_in_scale, xq, sf_x_for(lw.dt_attn));
                }
                fused_q_done = true;
            } else if (lay_sm120_pre) {
                k_hy_paged_prefill_fp8_sm120<<<dim3(prefill_num_tiles, 16), 128, 0, stream>>>(
                    reinterpret_cast<const __nv_fp8_e4m3*>(act_q),
                    k_cache[l], v_cache[l],
                    meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                    d_tile_req_id, d_tile_q_off, prefill_num_tiles,
                    lw.dt_attn, lw.inv_o_in_scale, act_attn_o, xq, sf_x_for(lw.dt_attn));
                fused_q_done = true;
            } else if (lay_nv4) {
                fused_q_done = fi_run_paged_prefill_nvfp4kv(
                    ws_ref, fi_plan, act_q, k_cache_fp4[l], v_cache_fp4[l],
                    k_cache_sf[l], v_cache_sf[l],
                    meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                    act_attn_o, cfg.page_size, stream, cfg.enable_pdl,
                    lw.dt_attn, lw.inv_o_in_scale, xq, sf_x_for(lw.dt_attn));
            } else {
                fused_q_done = fi_run_paged_prefill_fp8kv(
                    ws_ref, fi_plan, act_q, k_cache[l], v_cache[l],
                    meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                    act_attn_o, cfg.page_size, stream, cfg.enable_pdl,
                    lw.dt_attn, lw.inv_o_in_scale, xq, sf_x_for(lw.dt_attn));
            }
            mark_add(prof->attn_ms);

            // 5. Fallback quant ONLY for split-KV prefill; skipped completely on all Decode steps!
            if (!fused_q_done) {
                mark_start();
                if (lw.dt_attn == 1) {
                    int64_t o_el = static_cast<int64_t>(M) * kD;
                    bf16_to_static_fp8_kernel<<<static_cast<int>((o_el / 8 + 255) / 256), 256, 0, stream>>>(
                        act_attn_o, act_x_fp8, lw.inv_o_in_scale, o_el);
                } else if (lw.dt_attn == 2) {
                    bf16_to_quant_2048_kernel<1><<<M, 128, 0, stream>>>(act_attn_o, xq, act_x_sf_mx, M);
                } else {
                    bf16_to_quant_2048_kernel<2><<<M, 128, 0, stream>>>(act_attn_o, xq, act_x_sf_fp4, M);
                }
                mark_add(prof->fused_ms);
            }

            mark_start();
            run_gemm(M, kD, kD, lw.dt_attn, lw.alpha_o, /*beta_one=*/true, lw.w_o, act_x_fp8, act_hidden, lw.sf_o, sf_x_for(lw.dt_attn));
            mark_add(prof->gemm_ms);

            // 6. Post-Attn RMSNorm -> FP8 / MXFP8 / NVFP4
            mark_start();
            if (lw.dt_mlp == 1) {
                rmsnorm_2048_to_fp8_kernel<<<M, 128, 0, stream>>>(
                    act_hidden, lw.post_ln, act_x_fp8, lw.inv_gu_in_scale, kRmsEps, M);
            } else if (lw.dt_mlp == 2) {
                rmsnorm_2048_to_quant_kernel<1><<<M, 128, 0, stream>>>(
                    act_hidden, lw.post_ln, xq, act_x_sf_mx, kRmsEps, M);
            } else {
                rmsnorm_2048_to_quant_kernel<2><<<M, 128, 0, stream>>>(
                    act_hidden, lw.post_ln, xq, act_x_sf_fp4, kRmsEps, M);
            }
            mark_add(prof->fused_ms);

            // 7. Fused Gate+Up GEMM: [M, 2048] @ [12288, 2048]^T -> act_gu [M, 12288] BF16
            mark_start();
            run_gemm(M, 2 * kH, kD, lw.dt_mlp, lw.alpha_gu, false, lw.w_gu, act_x_fp8, act_gu, lw.sf_gu, sf_x_for(lw.dt_mlp));
            mark_add(prof->gemm_ms);

            // 8. Fused SiLU(gate)*(up*ratio_up) -> FP8 / MXFP8 / NVFP4
            mark_start();
            if (lw.dt_mlp == 1) {
                int64_t h8 = static_cast<int64_t>(M) * (kH / 8);
                fused_silu_mul_to_fp8_6144_kernel<<<static_cast<int>((h8 + 255) / 256), 256, 0, stream>>>(
                    act_gu, act_x_fp8, lw.ratio_up, lw.inv_down_in_scale, M);
            } else if (lw.dt_mlp == 2) {
                fused_silu_mul_to_quant_6144_kernel<1><<<M, 384, 0, stream>>>(act_gu, xq, act_x_sf_mx, lw.ratio_up, M);
            } else {
                fused_silu_mul_to_quant_6144_kernel<2><<<M, 384, 0, stream>>>(act_gu, xq, act_x_sf_fp4, lw.ratio_up, M);
            }
            mark_add(prof->fused_ms);

            // 9. Fused down_proj GEMM with beta=1.0 Residual Add directly into act_hidden
            mark_start();
            run_gemm(M, kD, kH, lw.dt_mlp, lw.alpha_down, /*beta_one=*/true, lw.w_down, act_x_fp8, act_hidden, lw.sf_down, sf_x_for(lw.dt_mlp));
            mark_add(prof->gemm_ms);
        }

        if (prof) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
    }

    // Final RMSNorm + Chunked L2-hot lm_head + Greedy Argmax -> act_best_id[B]
    void launch_lm_head_argmax(int B, const int32_t* gather_rows_dev, StepProfile* prof = nullptr) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        auto mark_start = [&]() { if (prof) cudaEventRecord(ev0, stream); };
        auto mark_add   = [&](double& acc) {
            if (prof) {
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                acc += ms;
            }
        };
        if (prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

        if (dt_lm_head == 2 || dt_lm_head == 3) {
            uint8_t* xq = reinterpret_cast<uint8_t*>(act_x_fp8);
            uint8_t* xsf = sf_x_for(dt_lm_head);
            mark_start();
            if (dt_lm_head == 2) {
                final_rmsnorm_2048_to_quant_kernel<1><<<B, 128, 0, stream>>>(
                    act_hidden, final_norm_w, xq, xsf, gather_rows_dev, kRmsEps, B);
            } else {
                final_rmsnorm_2048_to_quant_kernel<2><<<B, 128, 0, stream>>>(
                    act_hidden, final_norm_w, xq, xsf, gather_rows_dev, kRmsEps, B);
            }
            mark_add(prof->lm_head_ms);

            size_t row_b  = (dt_lm_head == 2) ? static_cast<size_t>(kD) : static_cast<size_t>(kD / 2);
            size_t sf_128 = (dt_lm_head == 2) ? (16ull * 512ull) : (32ull * 512ull);
            float alpha = (dt_lm_head == 3) ? (lm_head_gs * kNvfp4ActGs) : 1.0f;
            for (int c = 0; c < kNumVocabChunks; ++c) {
                int v0 = c * kVocabChunk;
                int v_valid = std::min(kVocabChunk, kVocab - v0);
                int v_gemm  = static_cast<int>(align_up(static_cast<size_t>(v_valid), 128));
                mark_start();
                run_gemm(B, v_gemm, kD, dt_lm_head, alpha, false,
                         lm_head_q + static_cast<size_t>(v0) * row_b,
                         act_x_fp8, act_logits_chunk,
                         lm_head_sf + static_cast<size_t>(v0 >> 7) * sf_128, xsf);
                mark_add(prof->lm_head_ms);

                mark_start();
                chunked_argmax_bf16_kernel<<<B, 256, 0, stream>>>(
                    act_logits_chunk, act_best_val, act_best_id,
                    v0, v_valid, v_gemm, (c == 0), B);
                mark_add(prof->argmax_ms);
            }
        } else if (dt_lm_head == 1 && lm_head_q != nullptr) {
            mark_start();
            final_rmsnorm_2048_dyn_fp8_kernel<<<B, 128, 0, stream>>>(
                act_hidden, final_norm_w, act_x_fp8, /*row_scales=*/nullptr, gather_rows_dev, kRmsEps, B);
            mark_add(prof->lm_head_ms);

            for (int c = 0; c < kNumVocabChunks; ++c) {
                int v0 = c * kVocabChunk;
                int v_valid = std::min(kVocabChunk, kVocab - v0);
                int v_gemm  = static_cast<int>(align_up(static_cast<size_t>(v_valid), 128));
                mark_start();
                run_gemm(B, v_gemm, kD, 1, lm_head_chunk_w_scale[c], false,
                         lm_head_q + static_cast<size_t>(v0) * kD,
                         act_x_fp8, act_logits_chunk);
                mark_add(prof->lm_head_ms);

                mark_start();
                chunked_argmax_bf16_kernel<<<B, 256, 0, stream>>>(
                    act_logits_chunk, act_best_val, act_best_id,
                    v0, v_valid, v_gemm, (c == 0), B);
                mark_add(prof->argmax_ms);
            }
        } else {
            mark_start();
            final_rmsnorm_2048_bf16_kernel<<<B, 128, 0, stream>>>(
                act_hidden, final_norm_w, act_lm_in, gather_rows_dev, kRmsEps, B);
            mark_add(prof->lm_head_ms);

            for (int c = 0; c < kNumVocabChunks; ++c) {
                int v0 = c * kVocabChunk;
                int v_valid = std::min(kVocabChunk, kVocab - v0);
                int v_gemm  = static_cast<int>(align_up(static_cast<size_t>(v_valid), 128));
                mark_start();
                run_gemm(B, v_gemm, kD, 0, 1.0f, false,
                         embed_bf16 + static_cast<size_t>(v0) * kD,
                         act_lm_in, act_logits_chunk);
                mark_add(prof->lm_head_ms);

                mark_start();
                chunked_argmax_bf16_kernel<<<B, 256, 0, stream>>>(
                    act_logits_chunk, act_best_val, act_best_id,
                    v0, v_valid, v_gemm, (c == 0), B);
                mark_add(prof->argmax_ms);
            }
        }

        if (prof) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
    }

    StaticDecodeBucket& get_or_build_static_decode_bucket(int B_cap, int* graphs_captured_out = nullptr) {
        auto it = static_decode_buckets.find(B_cap);
        if (it != static_decode_buckets.end()) return it->second;

        autotune_layer_gemms(B_cap);
        autotune_lm_gemms(B_cap);

        StaticDecodeBucket sb;
        sb.B_cap = B_cap;
        sb.ws.init(0, 256ull * 1024);

        // Synthetic worst-case kv_indptr so kv_chunk_size >= cfg.max_seq_len and split_kv=0 forever!
        int max_pages_per_seq = (cfg.max_seq_len + cfg.page_size - 1) / cfg.page_size + 2;
        std::vector<int32_t> syn_qo(B_cap + 1), syn_kv(B_cap + 1);
        for (int i = 0; i <= B_cap; ++i) {
            syn_qo[i] = i;
            syn_kv[i] = i * max_pages_per_seq;
        }
        sb.plan = fi_plan_paged_prefill(
            sb.ws, syn_qo.data(), syn_kv.data(), B_cap, B_cap, cfg.page_size,
            /*causal=*/false, /*enable_cuda_graph=*/cfg.use_cuda_graph,
            /*uniform_q_len=*/1, stream, /*disable_split_kv=*/true);
        HY_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (sb.plan.plan_vec.size() >= 15 && sb.plan.plan_vec[14] != 0) {
            throw std::runtime_error("Expected disable_split_kv=true to force split_kv=0!");
        }

        if (cfg.use_cuda_graph) {
            HY_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            launch_32_layers(B_cap, sb.ws, sb.plan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
            launch_lm_head_argmax(B_cap, nullptr);
            HY_CUDA_CHECK(cudaStreamEndCapture(stream, &sb.cg.graph));
            HY_CUDA_CHECK(cudaGraphInstantiate(&sb.cg.exec, sb.cg.graph, nullptr, nullptr, 0));
            if (graphs_captured_out) (*graphs_captured_out)++;
        }

        auto [ins_it, _] = static_decode_buckets.emplace(B_cap, std::move(sb));
        return ins_it->second;
    }

    void warmup() {
        if (warmed_up) return;
        HY_CUDA_CHECK(cudaSetDevice(cfg.device_id));
        auto t0 = std::chrono::steady_clock::now();

        // 1. Autotune all Prefill GEMM buckets up to M_max
        for (int b : kPrefillBuckets) {
            if (b <= M_max) autotune_layer_gemms(b);
        }
        if (M_max > 0) autotune_layer_gemms(M_max);

        // 2. Autotune all Decode GEMM + lm_head buckets & pre-capture static Decode CUDA Graphs (B >= 128)
        int num_graphs = 0;
        std::vector<int> dec_bs;
        for (int b : kDecodeBuckets) {
            if (b <= cfg.max_batch_size) dec_bs.push_back(b);
        }
        if (dec_bs.empty() || dec_bs.back() != cfg.max_batch_size) {
            dec_bs.push_back(cfg.max_batch_size);
        }
        for (int b : dec_bs) {
            autotune_layer_gemms(b);
            autotune_lm_gemms(b);
            if (b >= 128) {
                get_or_build_static_decode_bucket(b, &num_graphs);
            }
        }
        HY_CUDA_CHECK(cudaStreamSynchronize(stream));
        warmed_up = true;

        if (cfg.verbose) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[HyMtEngine GPU %d] Warmup complete in %.1f ms (GEMM plans=%zu, static decode graphs=%d)\n",
                        cfg.device_id, ms, gemm_cache.size(), num_graphs);
            std::fflush(stdout);
        }
    }

    void set_shared_prefix(const std::vector<int32_t>& prefix_ids) {
        HY_CUDA_CHECK(cudaSetDevice(cfg.device_id));
        for (int32_t p : shared_prefix_pages) free_page(p);
        shared_prefix_pages.clear();
        shared_prefix_ids.clear();
        shared_prefix_tokens = 0;

        if (!cfg.enable_shared_prefix) return;
        int n_pages = static_cast<int>(prefix_ids.size()) / cfg.page_size;
        if (n_pages <= 0) return;

        shared_prefix_tokens = n_pages * cfg.page_size;
        shared_prefix_ids.assign(prefix_ids.begin(), prefix_ids.begin() + shared_prefix_tokens);
        for (int i = 0; i < n_pages; ++i) shared_prefix_pages.push_back(alloc_page());

        for (int i = 0; i < shared_prefix_tokens; ++i) {
            h_token_ids[i] = shared_prefix_ids[i];
            h_pos_ids[i]   = i;
            h_kv_pids[i]   = shared_prefix_pages[i / cfg.page_size];
            h_kv_poffs[i]  = i % cfg.page_size;
        }
        h_qo_indptr[0] = 0; h_qo_indptr[1] = shared_prefix_tokens;
        h_kv_indptr[0] = 0; h_kv_indptr[1] = n_pages;
        for (int i = 0; i < n_pages; ++i) h_kv_indices[i] = shared_prefix_pages[i];
        h_kv_last_len[0] = cfg.page_size;

        HY_CUDA_CHECK(cudaMemcpyAsync(d_token_ids, h_token_ids, shared_prefix_tokens * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids, h_pos_ids, shared_prefix_tokens * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_pids, h_kv_pids, shared_prefix_tokens * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_poffs, h_kv_poffs, shared_prefix_tokens * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr, h_qo_indptr, 8, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr, h_kv_indptr, 8, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices, h_kv_indices, n_pages * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len, h_kv_last_len, 4, cudaMemcpyHostToDevice, stream));

        auto plan = fi_plan_paged_prefill(
            fi_ws, h_qo_indptr, h_kv_indptr, shared_prefix_tokens, 1, cfg.page_size,
            /*causal=*/true, /*enable_cuda_graph=*/false, /*uniform_q_len=*/0, stream);
        int nt = ((cfg.fp8_attn || cfg.fp8_attn_prefill_only) && !cfg.nvfp4_kv) ? build_prefill_tiles(h_qo_indptr, 1) : 0;
        StepMetaPtrs meta{d_token_ids, d_pos_ids, d_kv_pids, d_kv_poffs, d_qo_indptr, d_kv_indptr, d_kv_indices, d_kv_last_len};
        launch_32_layers(shared_prefix_tokens, fi_ws, plan, meta, nullptr, /*is_decode=*/false, nt);
        HY_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    SingleLogitCheck debug_prefill_single(const std::vector<int32_t>& prompt_ids) {
        HY_CUDA_CHECK(cudaSetDevice(cfg.device_id));
        const int T = static_cast<int>(prompt_ids.size());
        const int n_pages = (T + cfg.page_size - 1) / cfg.page_size;
        std::vector<int32_t> pages(n_pages);
        for (int i = 0; i < n_pages; ++i) pages[i] = alloc_page();

        for (int i = 0; i < T; ++i) {
            h_token_ids[i] = prompt_ids[i];
            h_pos_ids[i]   = i;
            h_kv_pids[i]   = pages[i / cfg.page_size];
            h_kv_poffs[i]  = i % cfg.page_size;
        }
        h_qo_indptr[0] = 0; h_qo_indptr[1] = T;
        h_kv_indptr[0] = 0; h_kv_indptr[1] = n_pages;
        for (int i = 0; i < n_pages; ++i) h_kv_indices[i] = pages[i];
        h_kv_last_len[0] = T - (n_pages - 1) * cfg.page_size;
        h_gather_rows[0] = T - 1;

        HY_CUDA_CHECK(cudaMemcpyAsync(d_token_ids, h_token_ids, T * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids, h_pos_ids, T * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_pids, h_kv_pids, T * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_poffs, h_kv_poffs, T * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr, h_qo_indptr, 8, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr, h_kv_indptr, 8, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices, h_kv_indices, n_pages * 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len, h_kv_last_len, 4, cudaMemcpyHostToDevice, stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(d_gather_rows, h_gather_rows, 4, cudaMemcpyHostToDevice, stream));

        auto plan = fi_plan_paged_prefill(
            fi_ws, h_qo_indptr, h_kv_indptr, T, 1, cfg.page_size,
            true, false, 0, stream);
        int dbg_nt = ((cfg.fp8_attn || cfg.fp8_attn_prefill_only) && !cfg.nvfp4_kv) ? build_prefill_tiles(h_qo_indptr, 1) : 0;

        embedding_lookup_2048_kernel<<<T, 256, 0, stream>>>(d_token_ids, embed_bf16, act_hidden, T);
        std::vector<uint16_t> l0_h(16);
        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = layers[l];
            uint8_t* xq = reinterpret_cast<uint8_t*>(act_x_fp8);
            if (lw.dt_attn == 1) rmsnorm_2048_to_fp8_kernel<<<T, 128, 0, stream>>>(act_hidden, lw.in_ln, act_x_fp8, lw.inv_qkv_in_scale, kRmsEps, T);
            else if (lw.dt_attn == 2) rmsnorm_2048_to_quant_kernel<1><<<T, 128, 0, stream>>>(act_hidden, lw.in_ln, xq, act_x_sf_mx, kRmsEps, T);
            else rmsnorm_2048_to_quant_kernel<2><<<T, 128, 0, stream>>>(act_hidden, lw.in_ln, xq, act_x_sf_fp4, kRmsEps, T);
            run_gemm(T, 3072, kD, lw.dt_attn, lw.alpha_qkv, false, lw.w_qkv, act_x_fp8, act_qkv, lw.sf_qkv, sf_x_for(lw.dt_attn));
            bool dbg_fused = false;
            const bool lay_nv4 = (k_cache_fp4[l] != nullptr);
            if ((cfg.fp8_attn || cfg.fp8_attn_prefill_only) && !lay_nv4) {
                fused_qkv_rope_qknorm_kvwrite_fp8_kernel<true><<<T, 256, 0, stream>>>(
                    act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                    d_pos_ids, d_kv_pids, d_kv_poffs, act_q, k_cache[l], v_cache[l],
                    lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, T);
                k_hy_paged_prefill_fp8_sm120<<<dim3(dbg_nt, 16), 128, 0, stream>>>(
                    reinterpret_cast<const __nv_fp8_e4m3*>(act_q), k_cache[l], v_cache[l],
                    d_qo_indptr, d_kv_indptr, d_kv_indices, d_kv_last_len,
                    d_tile_req_id, d_tile_q_off, dbg_nt,
                    lw.dt_attn, lw.inv_o_in_scale, act_attn_o, xq, sf_x_for(lw.dt_attn));
                dbg_fused = true;
            } else if (lay_nv4) {
                fused_qkv_rope_qknorm_kvwrite_nvfp4_kernel<false><<<T, 256, 0, stream>>>(
                    act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                    d_pos_ids, d_kv_pids, d_kv_poffs, act_q,
                    k_cache_fp4[l], v_cache_fp4[l], k_cache_sf[l], v_cache_sf[l],
                    lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, T);
                fi_run_paged_prefill_nvfp4kv(
                    fi_ws, plan, act_q, k_cache_fp4[l], v_cache_fp4[l],
                    k_cache_sf[l], v_cache_sf[l],
                    d_qo_indptr, d_kv_indptr, d_kv_indices, d_kv_last_len, act_attn_o, cfg.page_size, stream, cfg.enable_pdl);
            } else {
                fused_qkv_rope_qknorm_kvwrite_fp8_kernel<false><<<T, 256, 0, stream>>>(
                    act_qkv, lw.q_ln, lw.k_ln, cos_table, sin_table,
                    d_pos_ids, d_kv_pids, d_kv_poffs, act_q, k_cache[l], v_cache[l],
                    lw.ratio_k, lw.ratio_v, kRmsEps, cfg.page_size, T);
                fi_run_paged_prefill_fp8kv(
                    fi_ws, plan, act_q, k_cache[l], v_cache[l],
                    d_qo_indptr, d_kv_indptr, d_kv_indices, d_kv_last_len, act_attn_o, cfg.page_size, stream, cfg.enable_pdl);
            }
            if (!dbg_fused) {
                if (lw.dt_attn == 1) {
                    int64_t o_el = static_cast<int64_t>(T) * kD;
                    bf16_to_static_fp8_kernel<<<static_cast<int>((o_el / 8 + 255) / 256), 256, 0, stream>>>(
                        act_attn_o, act_x_fp8, lw.inv_o_in_scale, o_el);
                } else if (lw.dt_attn == 2) bf16_to_quant_2048_kernel<1><<<T, 128, 0, stream>>>(act_attn_o, xq, act_x_sf_mx, T);
                else bf16_to_quant_2048_kernel<2><<<T, 128, 0, stream>>>(act_attn_o, xq, act_x_sf_fp4, T);
            }
            run_gemm(T, kD, kD, lw.dt_attn, lw.alpha_o, true, lw.w_o, act_x_fp8, act_hidden, lw.sf_o, sf_x_for(lw.dt_attn));

            if (lw.dt_mlp == 1) rmsnorm_2048_to_fp8_kernel<<<T, 128, 0, stream>>>(act_hidden, lw.post_ln, act_x_fp8, lw.inv_gu_in_scale, kRmsEps, T);
            else if (lw.dt_mlp == 2) rmsnorm_2048_to_quant_kernel<1><<<T, 128, 0, stream>>>(act_hidden, lw.post_ln, xq, act_x_sf_mx, kRmsEps, T);
            else rmsnorm_2048_to_quant_kernel<2><<<T, 128, 0, stream>>>(act_hidden, lw.post_ln, xq, act_x_sf_fp4, kRmsEps, T);
            run_gemm(T, 2 * kH, kD, lw.dt_mlp, lw.alpha_gu, false, lw.w_gu, act_x_fp8, act_gu, lw.sf_gu, sf_x_for(lw.dt_mlp));

            if (lw.dt_mlp == 1) {
                int64_t h8 = static_cast<int64_t>(T) * (kH / 8);
                fused_silu_mul_to_fp8_6144_kernel<<<static_cast<int>((h8 + 255) / 256), 256, 0, stream>>>(
                    act_gu, act_x_fp8, lw.ratio_up, lw.inv_down_in_scale, T);
            } else if (lw.dt_mlp == 2) fused_silu_mul_to_quant_6144_kernel<1><<<T, 384, 0, stream>>>(act_gu, xq, act_x_sf_mx, lw.ratio_up, T);
            else fused_silu_mul_to_quant_6144_kernel<2><<<T, 384, 0, stream>>>(act_gu, xq, act_x_sf_fp4, lw.ratio_up, T);
            run_gemm(T, kD, kH, lw.dt_mlp, lw.alpha_down, true, lw.w_down, act_x_fp8, act_hidden, lw.sf_down, sf_x_for(lw.dt_mlp));
            if (l == 0) {
                HY_CUDA_CHECK(cudaMemcpyAsync(l0_h.data(), act_hidden + static_cast<size_t>(T - 1) * kD, 16 * 2, cudaMemcpyDeviceToHost, stream));
            }
        }

        final_rmsnorm_2048_bf16_kernel<<<1, 128, 0, stream>>>(act_hidden, final_norm_w, act_lm_in, d_gather_rows, kRmsEps, 1);
        std::vector<uint16_t> fh_h(16);
        HY_CUDA_CHECK(cudaMemcpyAsync(fh_h.data(), act_lm_in, 16 * 2, cudaMemcpyDeviceToHost, stream));

        std::vector<float> all_logits(kVocab);
        std::vector<uint16_t> chunk_h(kVocabChunk);
        float row_scale = 1.0f;
        uint8_t* xq = reinterpret_cast<uint8_t*>(act_x_fp8);
        if (dt_lm_head == 1 && lm_head_q) {
            final_rmsnorm_2048_dyn_fp8_kernel<<<1, 128, 0, stream>>>(
                act_hidden, final_norm_w, act_x_fp8, d_lm_row_scale, d_gather_rows, kRmsEps, 1);
            HY_CUDA_CHECK(cudaMemcpyAsync(&row_scale, d_lm_row_scale, sizeof(float), cudaMemcpyDeviceToHost, stream));
            HY_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else if (dt_lm_head == 2) {
            final_rmsnorm_2048_to_quant_kernel<1><<<1, 128, 0, stream>>>(
                act_hidden, final_norm_w, xq, act_x_sf_mx, d_gather_rows, kRmsEps, 1);
        } else if (dt_lm_head == 3) {
            final_rmsnorm_2048_to_quant_kernel<2><<<1, 128, 0, stream>>>(
                act_hidden, final_norm_w, xq, act_x_sf_fp4, d_gather_rows, kRmsEps, 1);
        }
        size_t row_b  = (dt_lm_head == 2) ? static_cast<size_t>(kD) : static_cast<size_t>(kD / 2);
        size_t sf_128 = (dt_lm_head == 2) ? (16ull * 512ull) : (32ull * 512ull);
        for (int c = 0; c < kNumVocabChunks; ++c) {
            int v0 = c * kVocabChunk;
            int v_valid = std::min(kVocabChunk, kVocab - v0);
            int v_gemm = static_cast<int>(align_up(static_cast<size_t>(v_valid), 128));
            if (dt_lm_head == 2 || dt_lm_head == 3) {
                float alpha = (dt_lm_head == 3) ? (lm_head_gs * kNvfp4ActGs) : 1.0f;
                run_gemm(1, v_gemm, kD, dt_lm_head, alpha, false,
                         lm_head_q + static_cast<size_t>(v0) * row_b, act_x_fp8, act_logits_chunk,
                         lm_head_sf + static_cast<size_t>(v0 >> 7) * sf_128, sf_x_for(dt_lm_head));
            } else if (dt_lm_head == 1 && lm_head_q) {
                run_gemm(1, v_gemm, kD, 1, row_scale * lm_head_chunk_w_scale[c], false,
                         lm_head_q + static_cast<size_t>(v0) * kD, act_x_fp8, act_logits_chunk);
            } else {
                run_gemm(1, v_gemm, kD, 0, 1.0f, false,
                         embed_bf16 + static_cast<size_t>(v0) * kD, act_lm_in, act_logits_chunk);
            }
            HY_CUDA_CHECK(cudaMemcpyAsync(chunk_h.data(), act_logits_chunk, v_valid * 2, cudaMemcpyDeviceToHost, stream));
            HY_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int i = 0; i < v_valid; ++i) all_logits[v0 + i] = bf16_bits_to_f32(chunk_h[i]);
        }
        for (int32_t p : pages) free_page(p);

        std::vector<int32_t> idx(kVocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int32_t a, int32_t b) {
            return all_logits[a] > all_logits[b];
        });

        SingleLogitCheck out;
        for (int i = 0; i < 10; ++i) {
            out.top10_ids.push_back(idx[i]);
            out.top10_logits.push_back(all_logits[idx[i]]);
        }
        for (int i = 0; i < 16; ++i) {
            out.layer0_last_head16.push_back(bf16_bits_to_f32(l0_h[i]));
            out.final_h_head16.push_back(bf16_bits_to_f32(fh_h[i]));
        }
        return out;
    }

    std::vector<std::vector<int32_t>> generate_batch(
        const std::vector<std::vector<int32_t>>& prompts,
        BatchStats* out_stats
    ) {
        HY_CUDA_CHECK(cudaSetDevice(cfg.device_id));
        const int N = static_cast<int>(prompts.size());
        std::vector<std::vector<int32_t>> outputs(N);
        BatchStats st{};
        st.num_requests = N;
        if (N == 0) { if (out_stats) *out_stats = st; return outputs; }

        // Auto-detect shared prompt prefix if not explicitly set
        if (cfg.enable_shared_prefix && shared_prefix_tokens == 0 && N >= 2) {
            size_t common = prompts[0].size();
            size_t sample_check = std::min<size_t>(N, 16);
            for (size_t i = 1; i < sample_check; ++i) {
                size_t k = 0;
                size_t lim = std::min(common, prompts[i].size());
                while (k < lim && prompts[i][k] == prompts[0][k]) ++k;
                common = k;
            }
            if (static_cast<int>(common) >= cfg.page_size) {
                std::vector<int32_t> pfx(prompts[0].begin(), prompts[0].begin() + common);
                set_shared_prefix(pfx);
            }
        }

        auto t_all0 = std::chrono::steady_clock::now();

        // Waiting stack (pop_back() pops the next request):
        //   0 = FIFO (natural streaming order -> uniform KV length mix, zero preemptions!)
        //   1 = SPT  (shortest prompts first)
        //   2 = LPT  (longest prompts first)
        std::vector<int> wait_stack(N);
        std::iota(wait_stack.begin(), wait_stack.end(), 0);
        if (cfg.schedule_mode == 0) {
            std::reverse(wait_stack.begin(), wait_stack.end());
        } else if (cfg.schedule_mode == 2) {
            std::stable_sort(wait_stack.begin(), wait_stack.end(), [&](int a, int b) {
                return prompts[a].size() < prompts[b].size();
            });
        } else {
            std::stable_sort(wait_stack.begin(), wait_stack.end(), [&](int a, int b) {
                return prompts[a].size() > prompts[b].size();
            });
        }

        struct ActiveReq {
            int orig_idx = -1;
            int seq_len = 0;        // total tokens currently in KV cache
            int gen_len = 0;        // generated tokens so far
            int32_t last_token = 0; // next input token for decode step
            bool uses_shared_prefix = false;
            std::vector<int32_t> pages;
        };

        std::vector<ActiveReq> active;
        active.reserve(cfg.max_batch_size);

        const int32_t dummy_page = shared_prefix_pages.empty() ? alloc_page() : shared_prefix_pages[0];
        const bool owns_dummy_page = shared_prefix_pages.empty();

        auto free_req_pages = [&](ActiveReq& r) {
            size_t start = r.uses_shared_prefix ? shared_prefix_pages.size() : 0;
            for (size_t i = start; i < r.pages.size(); ++i) free_page(r.pages[i]);
            r.pages.clear();
        };

        auto prefix_matches = [&](const std::vector<int32_t>& p) -> bool {
            if (shared_prefix_tokens <= 0 || static_cast<int>(p.size()) <= shared_prefix_tokens) return false;
            return std::memcmp(p.data(), shared_prefix_ids.data(), shared_prefix_tokens * sizeof(int32_t)) == 0;
        };

        StepMetaPtrs pref_meta{
            d_token_ids, d_pos_ids, d_kv_pids, d_kv_poffs,
            d_qo_indptr, d_kv_indptr, d_kv_indices, d_kv_last_len
        };

        int32_t* h_dec_tok  = h_dec_meta + 0 * dec_meta_stride;
        int32_t* h_dec_pos  = h_dec_meta + 1 * dec_meta_stride;
        int32_t* h_dec_pid  = h_dec_meta + 2 * dec_meta_stride;
        int32_t* h_dec_poff = h_dec_meta + 3 * dec_meta_stride;
        int32_t* h_dec_kvi  = h_dec_meta + 4 * dec_meta_stride;
        int32_t* h_dec_kvl  = h_dec_meta + 5 * dec_meta_stride;
        int32_t* h_dec_idx  = h_dec_meta + 6 * dec_meta_stride;

        int64_t sum_decode_b_act = 0;
        int64_t sum_decode_b_cap = 0;
        bool did_profile = false;

        // Main continuous-batching loop
        while (!wait_stack.empty() || !active.empty()) {
            // 1. Admit & Chunked-Prefill waiting requests whenever we have slots + KV headroom
            // Compute tight remaining-output KV reserve (OOM preemption protects extreme outliers!)
            int active_rem_reserve = 0;
            for (const auto& r : active) {
                active_rem_reserve += std::max(1, 5 - r.gen_len / cfg.page_size);
            }
            int free_slots = cfg.max_batch_size - static_cast<int>(active.size());
            bool enough_kv_for_chunk = active.empty() ||
                (static_cast<int>(free_pages.size()) >= active_rem_reserve + 256);
            bool want_admit = (!wait_stack.empty()) && (
                active.empty() ||
                (free_slots >= std::max(64, cfg.max_batch_size / 12) && enough_kv_for_chunk)
            );

            while (want_admit && !wait_stack.empty() && static_cast<int>(active.size()) < cfg.max_batch_size) {
                std::vector<ActiveReq> newly;
                int batch_q_tokens = 0;
                int batch_kv_pages_idx = 0;
                int64_t added_prompt_tokens = 0;

                while (!wait_stack.empty() &&
                       static_cast<int>(active.size() + newly.size()) < cfg.max_batch_size) {
                    int orig = wait_stack.back();
                    const auto& pr = prompts[orig];
                    int plen = static_cast<int>(pr.size());
                    if (plen <= 0 || plen >= cfg.max_seq_len) {
                        wait_stack.pop_back();
                        continue;
                    }
                    bool use_pfx = prefix_matches(pr);
                    int q_start = use_pfx ? shared_prefix_tokens : 0;
                    int q_len = plen - q_start;
                    if (!newly.empty() && batch_q_tokens + q_len > cfg.prefill_chunk_tokens) break;

                    int total_pages_req = (plen + cfg.page_size - 1) / cfg.page_size;
                    int new_pages_req = total_pages_req - (use_pfx ? static_cast<int>(shared_prefix_pages.size()) : 0);
                    int future_reserve = active_rem_reserve + static_cast<int>(newly.size() + 1) * 4;
                    if (static_cast<int>(free_pages.size()) < new_pages_req + future_reserve && !active.empty()) {
                        break;
                    }
                    if (static_cast<int>(free_pages.size()) < new_pages_req + 8) {
                        break;
                    }

                    wait_stack.pop_back();
                    ActiveReq r;
                    r.orig_idx = orig;
                    r.seq_len = plen;
                    r.gen_len = 0;
                    r.uses_shared_prefix = use_pfx;
                    r.pages.reserve(total_pages_req + 24);
                    if (use_pfx) {
                        for (int32_t sp : shared_prefix_pages) r.pages.push_back(sp);
                    }
                    for (int i = 0; i < new_pages_req; ++i) r.pages.push_back(alloc_page());

                    int req_idx = static_cast<int>(newly.size());
                    h_qo_indptr[req_idx] = batch_q_tokens;
                    h_kv_indptr[req_idx] = batch_kv_pages_idx;
                    for (int32_t pid : r.pages) h_kv_indices[batch_kv_pages_idx++] = pid;
                    h_kv_last_len[req_idx] = plen - (total_pages_req - 1) * cfg.page_size;

                    for (int t = 0; t < q_len; ++t) {
                        int abs_pos = q_start + t;
                        h_token_ids[batch_q_tokens] = pr[abs_pos];
                        h_pos_ids[batch_q_tokens]   = abs_pos;
                        h_kv_pids[batch_q_tokens]   = r.pages[abs_pos / cfg.page_size];
                        h_kv_poffs[batch_q_tokens]  = abs_pos % cfg.page_size;
                        ++batch_q_tokens;
                    }
                    h_gather_rows[req_idx] = batch_q_tokens - 1;
                    added_prompt_tokens += plen;
                    newly.push_back(std::move(r));
                }

                if (newly.empty()) break;

                // Anti-fragmentation rollback: avoid tiny padded prefill chunks while GPU is busy decoding!
                if (!active.empty() && !wait_stack.empty() && batch_q_tokens < 2048 &&
                    static_cast<int>(active.size() + newly.size()) < cfg.max_batch_size) {
                    for (int i = static_cast<int>(newly.size()) - 1; i >= 0; --i) {
                        free_req_pages(newly[i]);
                        wait_stack.push_back(newly[i].orig_idx);
                    }
                    break;
                }
                st.total_prompt_tokens += added_prompt_tokens;

                auto tp0 = std::chrono::steady_clock::now();
                const int B_new = static_cast<int>(newly.size());
                const int M_gemm = choose_prefill_gemm_bucket(batch_q_tokens);
                const int B_lm   = choose_lm_bucket(B_new);

                // Pad dummy tokens [batch_q_tokens..M_gemm) with kv_pids = -1 so prefill hits pre-tuned GEMM bucket!
                for (int t = batch_q_tokens; t < M_gemm; ++t) {
                    h_token_ids[t] = 0;
                    h_pos_ids[t]   = 0;
                    h_kv_pids[t]   = -1;
                    h_kv_poffs[t]  = 0;
                }
                for (int i = B_new; i < B_lm; ++i) {
                    h_gather_rows[i] = 0;
                }
                h_qo_indptr[B_new] = batch_q_tokens;
                h_kv_indptr[B_new] = batch_kv_pages_idx;

                HY_CUDA_CHECK(cudaMemcpyAsync(d_token_ids, h_token_ids, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids, h_pos_ids, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_pids, h_kv_pids, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_poffs, h_kv_poffs, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr, h_qo_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr, h_kv_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices, h_kv_indices, batch_kv_pages_idx * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len, h_kv_last_len, B_new * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_gather_rows, h_gather_rows, B_lm * 4, cudaMemcpyHostToDevice, stream));

                PrefillPlanHandle pplan{};
                int pre_nt = 0;
                const bool want_pre_sm120 = (cfg.fp8_attn || cfg.fp8_attn_prefill_only) && !cfg.nvfp4_kv;
                if (want_pre_sm120) pre_nt = build_prefill_tiles(h_qo_indptr, B_new);
                if (!want_pre_sm120 || cfg.kv_hybrid) {
                    pplan = fi_plan_paged_prefill(
                        fi_ws, h_qo_indptr, h_kv_indptr, batch_q_tokens, B_new, cfg.page_size,
                        /*causal=*/true, /*enable_cuda_graph=*/false, /*uniform_q_len=*/0, stream);
                }

                launch_32_layers(M_gemm, fi_ws, pplan, pref_meta, nullptr, /*is_decode=*/false, pre_nt);
                launch_lm_head_argmax(B_lm, d_gather_rows);

                HY_CUDA_CHECK(cudaMemcpyAsync(h_best_id, act_best_id, B_new * 4, cudaMemcpyDeviceToHost, stream));
                HY_CUDA_CHECK(cudaStreamSynchronize(stream));
                st.prefill_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                st.prefill_batches++;

                for (int i = 0; i < B_new; ++i) {
                    int32_t tok = h_best_id[i];
                    auto& r = newly[i];
                    if (tok == kEosId || cfg.max_new_tokens <= 1) {
                        if (tok != kEosId) {
                            outputs[r.orig_idx].push_back(tok);
                            st.total_output_tokens++;
                        }
                        free_req_pages(r);
                    } else {
                        outputs[r.orig_idx].push_back(tok);
                        st.total_output_tokens++;
                        r.last_token = tok;
                        r.gen_len = 1;
                        active.push_back(std::move(r));
                    }
                }
            }

            if (active.empty()) break;

            // 2. Execute ONE Full-Batch Decode Step (Zero-Replan Static CUDA Graph for B >= 128!)
            auto td0 = std::chrono::steady_clock::now();

            // Pre-pass: ensure every active request has its next KV page (preempt youngest if OOM!)
            for (size_t i = 0; i < active.size(); ++i) {
                int needed_pages = active[i].seq_len / cfg.page_size + 1;
                while (needed_pages > static_cast<int>(active[i].pages.size()) && free_pages.empty()) {
                    if (active.size() <= 1) throw std::runtime_error("Single request exceeds entire KV pool!");
                    ActiveReq victim = std::move(active.back());
                    active.pop_back();
                    st.total_output_tokens -= static_cast<int64_t>(outputs[victim.orig_idx].size());
                    outputs[victim.orig_idx].clear();
                    free_req_pages(victim);
                    wait_stack.push_back(victim.orig_idx);
                    st.kv_preemptions++;
                    if (i >= active.size()) break;
                }
                if (i < active.size() && needed_pages > static_cast<int>(active[i].pages.size())) {
                    active[i].pages.push_back(alloc_page());
                }
            }

            const int B_act = static_cast<int>(active.size());
            const int B_cap = choose_decode_bucket(B_act);
            sum_decode_b_act += B_act;
            sum_decode_b_cap += B_cap;

            int idx_cursor = 0;
            int64_t sum_kv_len = 0;
            for (int i = 0; i < B_act; ++i) {
                auto& r = active[i];
                const int new_pos = r.seq_len;
                r.seq_len = new_pos + 1;
                sum_kv_len += r.seq_len;

                h_dec_tok[i]  = r.last_token;
                h_dec_pos[i]  = new_pos;
                h_dec_pid[i]  = r.pages[new_pos / cfg.page_size];
                h_dec_poff[i] = new_pos % cfg.page_size;
                h_dec_kvi[i]  = idx_cursor;
                const size_t np = r.pages.size();
                std::memcpy(h_dec_idx + idx_cursor, r.pages.data(), np * sizeof(int32_t));
                idx_cursor += static_cast<int>(np);
                h_dec_kvl[i]  = r.seq_len - (static_cast<int>(np) - 1) * cfg.page_size;
            }
            for (int i = B_act; i < B_cap; ++i) {
                h_dec_tok[i]  = 0;
                h_dec_pos[i]  = 0;
                h_dec_pid[i]  = -1; // skip KV write!
                h_dec_poff[i] = 0;
                h_dec_kvi[i]  = idx_cursor;
                h_dec_idx[idx_cursor++] = dummy_page;
                h_dec_kvl[i]  = 1;
            }
            h_dec_kvi[B_cap] = idx_cursor;

            // 1-SHOT H2D DMA for ALL decode metadata (6 fixed arrays + variable kv_indices)!
            size_t dma_bytes = (6 * dec_meta_stride + static_cast<size_t>(idx_cursor)) * sizeof(int32_t);
            HY_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta, h_dec_meta, dma_bytes, cudaMemcpyHostToDevice, stream));

            auto td_gpu0 = std::chrono::steady_clock::now();
            st.decode_host_h2d_ms += std::chrono::duration<double, std::milli>(td_gpu0 - td0).count();

            bool run_profile_this_step = cfg.enable_profile && !did_profile &&
                ((st.decode_steps == 25) || (wait_stack.empty() && st.decode_steps == 5));

            if (B_cap >= 128) {
                StaticDecodeBucket& sb = get_or_build_static_decode_bucket(B_cap, &st.graphs_captured);
                if (run_profile_this_step) {
                    StepProfile sp{};
                    launch_32_layers(B_cap, sb.ws, sb.plan, dec_meta_ptrs, &sp, /*is_decode=*/true);
                    launch_lm_head_argmax(B_cap, nullptr, &sp);
                    st.profile_step_b = B_cap;
                    st.profile_step_avg_kv = static_cast<double>(sum_kv_len) / std::max(1, B_act);
                    st.profile_gemm_ms = sp.gemm_ms;
                    st.profile_attn_ms = sp.attn_ms;
                    st.profile_fused_ms = sp.fused_ms;
                    st.profile_lm_head_ms = sp.lm_head_ms;
                    st.profile_argmax_ms = sp.argmax_ms;
                    did_profile = true;
                } else if (cfg.use_cuda_graph) {
                    HY_CUDA_CHECK(cudaGraphLaunch(sb.cg.exec, stream));
                } else {
                    launch_32_layers(B_cap, sb.ws, sb.plan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
                    launch_lm_head_argmax(B_cap, nullptr);
                }
            } else {
                // Small tail batch (B_cap < 128)
                PrefillPlanHandle dplan{};
                if (!cfg.fp8_attn) {
                    for (int i = 0; i <= B_cap; ++i) h_qo_indptr[i] = i;
                    dplan = fi_plan_paged_prefill(
                        fi_ws, h_qo_indptr, h_dec_kvi, B_cap, B_cap, cfg.page_size,
                        /*causal=*/false, /*enable_cuda_graph=*/cfg.use_cuda_graph,
                        /*uniform_q_len=*/1, stream, /*disable_split_kv=*/false);
                }

                if (cfg.use_cuda_graph) {
                    DecodeGraphKey gkey{B_cap, dplan.plan_vec};
                    auto git = small_decode_graphs.find(gkey);
                    if (git == small_decode_graphs.end()) {
                        autotune_layer_gemms(B_cap);
                        autotune_lm_gemms(B_cap);
                        HY_CUDA_CHECK(cudaStreamSynchronize(stream));
                        CapturedGraph cg{};
                        HY_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                        launch_32_layers(B_cap, fi_ws, dplan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
                        launch_lm_head_argmax(B_cap, nullptr);
                        HY_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
                        HY_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                        st.graphs_captured++;
                        auto [ins_it, _] = small_decode_graphs.emplace(std::move(gkey), cg);
                        git = ins_it;
                    }
                    HY_CUDA_CHECK(cudaGraphLaunch(git->second.exec, stream));
                } else {
                    launch_32_layers(B_cap, fi_ws, dplan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
                    launch_lm_head_argmax(B_cap, nullptr);
                }
            }

            HY_CUDA_CHECK(cudaMemcpyAsync(h_best_id, act_best_id, B_act * 4, cudaMemcpyDeviceToHost, stream));
            HY_CUDA_CHECK(cudaStreamSynchronize(stream));
            auto td_post0 = std::chrono::steady_clock::now();
            st.decode_gpu_ms += std::chrono::duration<double, std::milli>(td_post0 - td_gpu0).count();

            // Process newly generated tokens & recycle finished slots in-place
            size_t write_idx = 0;
            for (int i = 0; i < B_act; ++i) {
                auto& r = active[i];
                int32_t tok = h_best_id[i];
                bool finished = (tok == kEosId) || (r.gen_len + 1 >= cfg.max_new_tokens) || (r.seq_len + 1 >= cfg.max_seq_len);
                if (tok != kEosId) {
                    outputs[r.orig_idx].push_back(tok);
                    st.total_output_tokens++;
                    r.last_token = tok;
                    r.gen_len++;
                }
                if (finished) {
                    free_req_pages(r);
                } else {
                    if (write_idx != static_cast<size_t>(i)) active[write_idx] = std::move(r);
                    ++write_idx;
                }
            }
            active.resize(write_idx);

            auto td_end = std::chrono::steady_clock::now();
            st.decode_post_ms += std::chrono::duration<double, std::milli>(td_end - td_post0).count();
            st.decode_sec += std::chrono::duration<double>(td_end - td0).count();
            st.decode_steps++;
        }

        if (owns_dummy_page) free_page(dummy_page);

        st.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
        if (st.decode_steps > 0) {
            st.avg_decode_batch  = static_cast<double>(sum_decode_b_act) / st.decode_steps;
            st.avg_decode_bucket = static_cast<double>(sum_decode_b_cap) / st.decode_steps;
        }
        if (out_stats) *out_stats = st;
        return outputs;
    }

    // Zero-drain infinite continuous-batching streaming loop (keeps GPU pinned at ~100% across files!)
    void run_stream(
        const std::function<bool(int, bool, std::vector<StreamReq>&)>& pull_fn,
        const std::function<void(StreamResult&&)>& push_fn,
        const std::function<void(const StreamLiveStats&)>& stats_fn
    ) {
        HY_CUDA_CHECK(cudaSetDevice(cfg.device_id));
        if (!warmed_up) warmup();

        struct ActiveStreamReq {
            StreamReq req;
            int seq_len = 0;
            int gen_len = 0;
            int32_t last_token = 0;
            bool uses_shared_prefix = false;
            std::vector<int32_t> pages;
            std::vector<int32_t> out_ids;
        };

        std::vector<ActiveStreamReq> active;
        active.reserve(cfg.max_batch_size);
        std::deque<StreamReq> local_pending; // preempted or pulled-but-not-yet-admitted requests
        std::vector<StreamReq> pulled_buf;
        pulled_buf.reserve(512);

        const int32_t dummy_page = shared_prefix_pages.empty() ? alloc_page() : shared_prefix_pages[0];
        const bool owns_dummy_page = shared_prefix_pages.empty();

        auto free_req_pages = [&](ActiveStreamReq& r) {
            size_t start = r.uses_shared_prefix ? shared_prefix_pages.size() : 0;
            for (size_t i = start; i < r.pages.size(); ++i) free_page(r.pages[i]);
            r.pages.clear();
        };

        auto prefix_matches = [&](const std::vector<int32_t>& p) -> bool {
            if (shared_prefix_tokens <= 0 || static_cast<int>(p.size()) <= shared_prefix_tokens) return false;
            return std::memcmp(p.data(), shared_prefix_ids.data(), shared_prefix_tokens * sizeof(int32_t)) == 0;
        };

        StepMetaPtrs pref_meta{
            d_token_ids, d_pos_ids, d_kv_pids, d_kv_poffs,
            d_qo_indptr, d_kv_indptr, d_kv_indices, d_kv_last_len
        };

        int32_t* h_dec_tok  = h_dec_meta + 0 * dec_meta_stride;
        int32_t* h_dec_pos  = h_dec_meta + 1 * dec_meta_stride;
        int32_t* h_dec_pid  = h_dec_meta + 2 * dec_meta_stride;
        int32_t* h_dec_poff = h_dec_meta + 3 * dec_meta_stride;
        int32_t* h_dec_kvi  = h_dec_meta + 4 * dec_meta_stride;
        int32_t* h_dec_kvl  = h_dec_meta + 5 * dec_meta_stride;
        int32_t* h_dec_idx  = h_dec_meta + 6 * dec_meta_stride;

        StreamLiveStats live{};
        live.total_kv_pages = num_total_pages;
        bool stream_eof = false;
        const int admit_trigger = std::max(64, cfg.max_batch_size / 16);

        while (true) {
            // 1. Keep local_pending topped up whenever we want to admit!
            int active_rem_reserve = 0;
            for (const auto& r : active) {
                active_rem_reserve += std::max(1, 5 - r.gen_len / cfg.page_size);
            }
            int free_slots = cfg.max_batch_size - static_cast<int>(active.size());
            bool enough_kv_for_chunk = active.empty() ||
                (static_cast<int>(free_pages.size()) >= active_rem_reserve + 256);
            bool want_admit = (active.empty() || (free_slots >= admit_trigger && enough_kv_for_chunk));

            while (want_admit && static_cast<int>(active.size()) < cfg.max_batch_size) {
                int need_slots = cfg.max_batch_size - static_cast<int>(active.size());
                // Refill local_pending from shared queue if needed
                if (local_pending.size() < static_cast<size_t>(std::min(need_slots, 256)) && !stream_eof) {
                    pulled_buf.clear();
                    bool must_block = active.empty() && local_pending.empty();
                    int pull_cap = std::min(need_slots, 256);
                    bool alive = pull_fn(pull_cap, must_block, pulled_buf);
                    for (auto& sr : pulled_buf) local_pending.push_back(std::move(sr));
                    if (!alive && pulled_buf.empty()) stream_eof = true;
                }
                if (local_pending.empty()) break;

                // Pack up to cfg.prefill_chunk_tokens suffix tokens into ONE prefill batch
                std::vector<ActiveStreamReq> newly;
                int batch_q_tokens = 0;
                int batch_kv_pages_idx = 0;

                while (!local_pending.empty() &&
                       static_cast<int>(active.size() + newly.size()) < cfg.max_batch_size) {
                    StreamReq& front = local_pending.front();
                    int plen = static_cast<int>(front.prompt_ids.size());
                    if (plen <= 0 || plen >= cfg.max_seq_len) {
                        // NEVER drop a request silently: immediately emit empty result so RG counter cannot deadlock!
                        StreamResult empty_res;
                        empty_res.rg_handle = front.rg_handle;
                        empty_res.row_idx = front.row_idx;
                        empty_res.prompt_tokens = 0;
                        local_pending.pop_front();
                        live.completed_reqs++;
                        push_fn(std::move(empty_res));
                        continue;
                    }
                    bool use_pfx = prefix_matches(front.prompt_ids);
                    int q_start = use_pfx ? shared_prefix_tokens : 0;
                    int q_len = plen - q_start;
                    if (!newly.empty() && batch_q_tokens + q_len > cfg.prefill_chunk_tokens) break;

                    int total_pages_req = (plen + cfg.page_size - 1) / cfg.page_size;
                    int new_pages_req = total_pages_req - (use_pfx ? static_cast<int>(shared_prefix_pages.size()) : 0);
                    int future_reserve = active_rem_reserve + static_cast<int>(newly.size() + 1) * 4;
                    if (static_cast<int>(free_pages.size()) < new_pages_req + future_reserve && !active.empty()) {
                        break;
                    }
                    if (static_cast<int>(free_pages.size()) < new_pages_req + 8) {
                        break;
                    }

                    ActiveStreamReq r;
                    r.req = std::move(front);
                    local_pending.pop_front();
                    r.seq_len = plen;
                    r.gen_len = 0;
                    r.uses_shared_prefix = use_pfx;
                    r.pages.reserve(total_pages_req + 24);
                    r.out_ids.reserve(256);
                    if (use_pfx) {
                        for (int32_t sp : shared_prefix_pages) r.pages.push_back(sp);
                    }
                    for (int i = 0; i < new_pages_req; ++i) r.pages.push_back(alloc_page());

                    int req_idx = static_cast<int>(newly.size());
                    h_qo_indptr[req_idx] = batch_q_tokens;
                    h_kv_indptr[req_idx] = batch_kv_pages_idx;
                    for (int32_t pid : r.pages) h_kv_indices[batch_kv_pages_idx++] = pid;
                    h_kv_last_len[req_idx] = plen - (total_pages_req - 1) * cfg.page_size;

                    for (int t = 0; t < q_len; ++t) {
                        int abs_pos = q_start + t;
                        h_token_ids[batch_q_tokens] = r.req.prompt_ids[abs_pos];
                        h_pos_ids[batch_q_tokens]   = abs_pos;
                        h_kv_pids[batch_q_tokens]   = r.pages[abs_pos / cfg.page_size];
                        h_kv_poffs[batch_q_tokens]  = abs_pos % cfg.page_size;
                        ++batch_q_tokens;
                    }
                    h_gather_rows[req_idx] = batch_q_tokens - 1;
                    newly.push_back(std::move(r));
                }

                if (newly.empty()) break;

                // Anti-fragmentation rollback: if KV headroom truncated this prefill chunk (<2048 tokens)
                // while more requests remain queued, wait a few decode steps for KV pages to free up.
                if (!active.empty() && !local_pending.empty() && batch_q_tokens < 2048 &&
                    static_cast<int>(active.size() + newly.size()) < cfg.max_batch_size) {
                    for (int i = static_cast<int>(newly.size()) - 1; i >= 0; --i) {
                        free_req_pages(newly[i]);
                        local_pending.push_front(std::move(newly[i].req));
                    }
                    break;
                }

                const int B_new = static_cast<int>(newly.size());
                const int M_gemm = choose_prefill_gemm_bucket(batch_q_tokens);
                const int B_lm   = choose_lm_bucket(B_new);
                for (int t = batch_q_tokens; t < M_gemm; ++t) {
                    h_token_ids[t] = 0;
                    h_pos_ids[t]   = 0;
                    h_kv_pids[t]   = -1;
                    h_kv_poffs[t]  = 0;
                }
                for (int i = B_new; i < B_lm; ++i) h_gather_rows[i] = 0;
                h_qo_indptr[B_new] = batch_q_tokens;
                h_kv_indptr[B_new] = batch_kv_pages_idx;

                HY_CUDA_CHECK(cudaMemcpyAsync(d_token_ids, h_token_ids, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids, h_pos_ids, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_pids, h_kv_pids, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_poffs, h_kv_poffs, M_gemm * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr, h_qo_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr, h_kv_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices, h_kv_indices, batch_kv_pages_idx * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len, h_kv_last_len, B_new * 4, cudaMemcpyHostToDevice, stream));
                HY_CUDA_CHECK(cudaMemcpyAsync(d_gather_rows, h_gather_rows, B_lm * 4, cudaMemcpyHostToDevice, stream));

                PrefillPlanHandle pplan{};
                int pre_nt = 0;
                const bool want_pre_sm120 = (cfg.fp8_attn || cfg.fp8_attn_prefill_only) && !cfg.nvfp4_kv;
                if (want_pre_sm120) pre_nt = build_prefill_tiles(h_qo_indptr, B_new);
                if (!want_pre_sm120 || cfg.kv_hybrid) {
                    pplan = fi_plan_paged_prefill(
                        fi_ws, h_qo_indptr, h_kv_indptr, batch_q_tokens, B_new, cfg.page_size,
                        /*causal=*/true, /*enable_cuda_graph=*/false, /*uniform_q_len=*/0, stream);
                }

                launch_32_layers(M_gemm, fi_ws, pplan, pref_meta, nullptr, /*is_decode=*/false, pre_nt);
                launch_lm_head_argmax(B_lm, d_gather_rows);

                HY_CUDA_CHECK(cudaMemcpyAsync(h_best_id, act_best_id, B_new * 4, cudaMemcpyDeviceToHost, stream));
                HY_CUDA_CHECK(cudaStreamSynchronize(stream));
                live.prefill_batches++;

                for (int i = 0; i < B_new; ++i) {
                    int32_t tok = h_best_id[i];
                    auto& r = newly[i];
                    live.prompt_tokens += static_cast<int64_t>(r.req.prompt_ids.size());
                    if (tok == kEosId || cfg.max_new_tokens <= 1) {
                        if (tok != kEosId) {
                            r.out_ids.push_back(tok);
                            live.output_tokens++;
                        }
                        free_req_pages(r);
                        StreamResult res;
                        res.rg_handle = r.req.rg_handle;
                        res.row_idx = r.req.row_idx;
                        res.prompt_tokens = static_cast<int32_t>(r.req.prompt_ids.size());
                        res.output_ids = std::move(r.out_ids);
                        res.hit_max_len = (cfg.max_new_tokens <= 1 && tok != kEosId);
                        live.completed_reqs++;
                        push_fn(std::move(res));
                    } else {
                        r.out_ids.push_back(tok);
                        live.output_tokens++;
                        r.last_token = tok;
                        r.gen_len = 1;
                        active.push_back(std::move(r));
                    }
                }
                // Recompute reserve & check if we still want another prefill chunk before decoding
                active_rem_reserve = 0;
                for (const auto& r : active) {
                    active_rem_reserve += std::max(1, 5 - r.gen_len / cfg.page_size);
                }
                if (static_cast<int>(free_pages.size()) < active_rem_reserve + 256) break;
            }

            if (active.empty()) {
                if (stream_eof && local_pending.empty()) break;
                continue;
            }

            // 2. Execute ONE Full-Batch Decode Step (Zero-Replan Static CUDA Graph for B >= 128!)
            for (size_t i = 0; i < active.size(); ++i) {
                int needed_pages = active[i].seq_len / cfg.page_size + 1;
                while (needed_pages > static_cast<int>(active[i].pages.size()) && free_pages.empty()) {
                    if (active.size() <= 1) throw std::runtime_error("Single request exceeds entire KV pool!");
                    ActiveStreamReq victim = std::move(active.back());
                    active.pop_back();
                    live.output_tokens -= static_cast<int64_t>(victim.out_ids.size());
                    free_req_pages(victim);
                    local_pending.push_front(std::move(victim.req));
                    live.kv_preemptions++;
                    if (i >= active.size()) break;
                }
                if (i < active.size() && needed_pages > static_cast<int>(active[i].pages.size())) {
                    active[i].pages.push_back(alloc_page());
                }
            }

            const int B_act = static_cast<int>(active.size());
            const int B_cap = choose_decode_bucket(B_act);

            int idx_cursor = 0;
            for (int i = 0; i < B_act; ++i) {
                auto& r = active[i];
                const int new_pos = r.seq_len;
                r.seq_len = new_pos + 1;

                h_dec_tok[i]  = r.last_token;
                h_dec_pos[i]  = new_pos;
                h_dec_pid[i]  = r.pages[new_pos / cfg.page_size];
                h_dec_poff[i] = new_pos % cfg.page_size;
                h_dec_kvi[i]  = idx_cursor;
                const size_t np = r.pages.size();
                std::memcpy(h_dec_idx + idx_cursor, r.pages.data(), np * sizeof(int32_t));
                idx_cursor += static_cast<int>(np);
                h_dec_kvl[i]  = r.seq_len - (static_cast<int>(np) - 1) * cfg.page_size;
            }
            for (int i = B_act; i < B_cap; ++i) {
                h_dec_tok[i]  = 0;
                h_dec_pos[i]  = 0;
                h_dec_pid[i]  = -1;
                h_dec_poff[i] = 0;
                h_dec_kvi[i]  = idx_cursor;
                h_dec_idx[idx_cursor++] = dummy_page;
                h_dec_kvl[i]  = 1;
            }
            h_dec_kvi[B_cap] = idx_cursor;

            size_t dma_bytes = (6 * dec_meta_stride + static_cast<size_t>(idx_cursor)) * sizeof(int32_t);
            HY_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta, h_dec_meta, dma_bytes, cudaMemcpyHostToDevice, stream));

            if (B_cap >= 128) {
                StaticDecodeBucket& sb = get_or_build_static_decode_bucket(B_cap);
                if (cfg.use_cuda_graph) {
                    HY_CUDA_CHECK(cudaGraphLaunch(sb.cg.exec, stream));
                } else {
                    launch_32_layers(B_cap, sb.ws, sb.plan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
                    launch_lm_head_argmax(B_cap, nullptr);
                }
            } else {
                PrefillPlanHandle dplan{};
                if (!cfg.fp8_attn) {
                    for (int i = 0; i <= B_cap; ++i) h_qo_indptr[i] = i;
                    dplan = fi_plan_paged_prefill(
                        fi_ws, h_qo_indptr, h_dec_kvi, B_cap, B_cap, cfg.page_size,
                        /*causal=*/false, /*enable_cuda_graph=*/cfg.use_cuda_graph,
                        /*uniform_q_len=*/1, stream, /*disable_split_kv=*/false);
                }
                if (cfg.use_cuda_graph) {
                    DecodeGraphKey gkey{B_cap, dplan.plan_vec};
                    auto git = small_decode_graphs.find(gkey);
                    if (git == small_decode_graphs.end()) {
                        autotune_layer_gemms(B_cap);
                        autotune_lm_gemms(B_cap);
                        HY_CUDA_CHECK(cudaStreamSynchronize(stream));
                        CapturedGraph cg{};
                        HY_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                        launch_32_layers(B_cap, fi_ws, dplan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
                        launch_lm_head_argmax(B_cap, nullptr);
                        HY_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
                        HY_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                        auto [ins_it, _] = small_decode_graphs.emplace(std::move(gkey), cg);
                        git = ins_it;
                    }
                    HY_CUDA_CHECK(cudaGraphLaunch(git->second.exec, stream));
                } else {
                    launch_32_layers(B_cap, fi_ws, dplan, dec_meta_ptrs, nullptr, /*is_decode=*/true);
                    launch_lm_head_argmax(B_cap, nullptr);
                }
            }

            HY_CUDA_CHECK(cudaMemcpyAsync(h_best_id, act_best_id, B_act * 4, cudaMemcpyDeviceToHost, stream));
            HY_CUDA_CHECK(cudaStreamSynchronize(stream));
            live.decode_steps++;

            size_t write_idx = 0;
            for (int i = 0; i < B_act; ++i) {
                auto& r = active[i];
                int32_t tok = h_best_id[i];
                bool hit_lim = (r.gen_len + 1 >= cfg.max_new_tokens) || (r.seq_len + 1 >= cfg.max_seq_len);
                bool finished = (tok == kEosId) || hit_lim;
                if (tok != kEosId) {
                    r.out_ids.push_back(tok);
                    live.output_tokens++;
                    r.last_token = tok;
                    r.gen_len++;
                }
                if (finished) {
                    free_req_pages(r);
                    StreamResult res;
                    res.rg_handle = r.req.rg_handle;
                    res.row_idx = r.req.row_idx;
                    res.prompt_tokens = static_cast<int32_t>(r.req.prompt_ids.size());
                    res.output_ids = std::move(r.out_ids);
                    res.hit_max_len = (tok != kEosId && hit_lim);
                    live.completed_reqs++;
                    push_fn(std::move(res));
                } else {
                    if (write_idx != static_cast<size_t>(i)) active[write_idx] = std::move(r);
                    ++write_idx;
                }
            }
            active.resize(write_idx);

            if (stats_fn && (live.decode_steps & 31) == 0) {
                live.cur_active_slots = static_cast<int32_t>(active.size());
                live.free_kv_pages = static_cast<int32_t>(free_pages.size());
                stats_fn(live);
            }
        }

        if (owns_dummy_page) free_page(dummy_page);
        if (stats_fn) {
            live.cur_active_slots = 0;
            live.free_kv_pages = static_cast<int32_t>(free_pages.size());
            stats_fn(live);
        }
    }
};

HyMtEngine::HyMtEngine(const EngineConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {}
HyMtEngine::~HyMtEngine() = default;

void HyMtEngine::warmup() {
    impl_->warmup();
}

void HyMtEngine::set_shared_prefix(const std::vector<int32_t>& prefix_ids) {
    impl_->set_shared_prefix(prefix_ids);
}

SingleLogitCheck HyMtEngine::debug_prefill_single(const std::vector<int32_t>& prompt_ids) {
    return impl_->debug_prefill_single(prompt_ids);
}

std::vector<std::vector<int32_t>> HyMtEngine::generate_batch(
    const std::vector<std::vector<int32_t>>& prompts,
    BatchStats* out_stats
) {
    return impl_->generate_batch(prompts, out_stats);
}

void HyMtEngine::run_stream(
    const std::function<bool(int, bool, std::vector<StreamReq>&)>& pull_fn,
    const std::function<void(StreamResult&&)>& push_fn,
    const std::function<void(const StreamLiveStats&)>& stats_fn
) {
    impl_->run_stream(pull_fn, push_fn, stats_fn);
}

} // namespace hymt
