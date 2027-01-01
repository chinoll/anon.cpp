// Stage-3 SM120 Block-Scaled Quantization + Inline Fusion + FP8 KV + Static Decode CUDA Graphs
// for `google/gemma-4-E4B-it` on RTX 5090 (SM120)
//
// Supported `backend_options`:
//   - "quant_mode": 0=BF16, 1=All-MXFP8(838T), 2=Hybrid-S3(L2..L39 MLP NVFP4 1676T + rest MXFP8) [default],
//                   3=All-MLP-NVFP4(L0..L41 MLP NVFP4 + Attn/PLE MXFP8),
//                   4=Hybrid-S4-OProj(L2..L39 MLP + O_Proj NVFP4 + rest MXFP8)
//   - "fp8_kv":     true [default] (FP8_E4M3 kNHD KV, scale=1.0) | false (BF16 KV)
//   - "lm_mxfp8":   true [default when quant_mode>0] | false (BF16 tied LM head)
//   - "autotune":   true [default] (Top-10 cuBLASLt algo autotune per bucketed M)
//   - "cuda_graph": defaults to rt_cfg.enable_cuda_graph (Static Bucketed Decode CUDA Graphs + 1-shot DMA)
//   - "pdl":        false [default] (SM120 FlashInfer Programmatic Dependent Launch)
//   - "l2_pin":     false [default] (RTX 5090 Persisting L2 Cache window on hot activations)
//   - "lm_chunk":   32768 [default] (16384 | 32768 | 65536)
//   - "profile_stages": true | false

#include "anon/backend.hpp"
#include "anon/plugin_loader.hpp"

#include "gemma4_config.hpp"
#include "gemma4_flashinfer.cuh"
#include "gemma4_kernels.cuh"
#include "gemma4_fp8_attn_sm120.cuh"
#include "gemma4_cutlass_geglu.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define G4_CUDA_CHECK(call)                                                             \
    do {                                                                                \
        cudaError_t err__ = (call);                                                     \
        if (err__ != cudaSuccess) {                                                     \
            throw std::runtime_error(std::string("[gemma4_e4b] CUDA error at ") +       \
                                     __FILE__ + ":" + std::to_string(__LINE__) + ": " + \
                                     cudaGetErrorString(err__));                        \
        }                                                                               \
    } while (0)

#define G4_CUBLAS_CHECK(call)                                                           \
    do {                                                                                \
        cublasStatus_t st__ = (call);                                                   \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                            \
            throw std::runtime_error(std::string("[gemma4_e4b] cuBLASLt error at ") +   \
                                     __FILE__ + ":" + std::to_string(__LINE__) +        \
                                     " status=" + std::to_string(int(st__)));           \
        }                                                                               \
    } while (0)

namespace gemma4 {

namespace {

static constexpr float kG4Nvfp4OProjActGs    = 0.03125f; // o_in amax=14.1 -> ceiling 84 (6x headroom)
static constexpr float kG4Nvfp4QkvActGs      = 1.0f;     // qkv_in amax=952 -> ceiling 2688 (2.8x headroom)
static constexpr float kG4Nvfp4PleGateActGs  = 1.0f;     // ple_gate_in amax=844 -> ceiling 2688 (3.2x headroom)
static constexpr float kG4Nvfp4PleProjActGs  = 1.0f;     // ple_proj_in amax=1528 -> ceiling 2688 (1.76x headroom)
static constexpr float kG4Nvfp4PleMprojActGs = 0.03125f; // ple_mproj_in amax=10.75 -> ceiling 84 (7.8x headroom)
static constexpr float kG4Nvfp4LmActGs       = 0.125f;   // lm_in amax=91.0 -> ceiling 336 (3.7x headroom)
static constexpr int   kG4L2MlpMicroTile     = 1024;     // 40 MiB d_gu_ fits 100% inside RTX 5090 96 MiB L2!
static constexpr int   kG4MaxCascadePages    = 256;      // Up to 4,096-token shared prefix Cascade
static constexpr size_t kG4DecCascStride     = 288;      // 1 (p_shared) + 256 (pages) padded to 32-int alignment

inline size_t align256(size_t n) { return (n + 255ull) & ~255ull; }
inline int align_up_i(int v, int a) { return (v + a - 1) & ~(a - 1); }

inline int snap_gemm_m(int m) {
    if (m <= 16)   return 16;
    if (m <= 32)   return 32;
    if (m <= 64)   return 64;
    if (m <= 128)  return 128;
    if (m <= 512)  return align_up_i(m, 64);
    if (m <= 2048) return align_up_i(m, 128);
    return align_up_i(m, 256); // Stage 6A: cuts tail Prefill padding waste from ~10% -> <2%!
}

inline int snap_decode_bucket(int b, int max_b_pad) {
    static constexpr int kBuckets[] = {16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560};
    for (int cand : kBuckets) {
        if (b <= cand && cand <= max_b_pad) return cand;
    }
    return max_b_pad;
}

struct QMatrix {
    void*    w  = nullptr;
    uint8_t* sf = nullptr;
    int      dt = 0;       // 0=BF16, 2=MXFP8, 3=NVFP4
    float    gs = 1.0f;
};

struct LayerWeights {
    __nv_bfloat16* input_ln = nullptr;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;
    __nv_bfloat16* post_attn_ln = nullptr;
    __nv_bfloat16* pre_ff_ln = nullptr;
    __nv_bfloat16* post_ff_ln = nullptr;
    __nv_bfloat16* post_ple_ln = nullptr;
    __nv_bfloat16  layer_scalar_bf16{};

    QMatrix qkv_or_q_proj;
    QMatrix o_proj;
    QMatrix gate_up_proj;
    QMatrix down_proj;
    QMatrix ple_gate_proj;
    QMatrix ple_proj;
};

struct StepMetaPtrs {
    int32_t* tok_ids = nullptr;
    int32_t* tok_pos = nullptr;
    int32_t* tok_pid = nullptr;
    int32_t* tok_poff = nullptr;
    int32_t* qo_indptr = nullptr;
    int32_t* kv_indptr = nullptr;
    int32_t* kv_indices = nullptr;
    int32_t* kv_last_len = nullptr;
    int32_t* p_shared = nullptr;
    int32_t* shared_pages = nullptr;
};

struct StaticDecodeBucket {
    int B_cap = 0;
    FiWorkspace ws_slide;
    FiWorkspace ws_full;
    FiPlanHandle plan_slide;
    FiPlanHandle plan_full;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    void destroy() {
        if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
        ws_slide.destroy();
        ws_full.destroy();
    }
};

struct GemmKey {
    int M, N, K, dt;
    bool operator==(const GemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && dt == o.dt;
    }
};
struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        size_t h = static_cast<size_t>(k.M) * 1000003ull;
        h ^= static_cast<size_t>(k.N) * 9176ull;
        h ^= static_cast<size_t>(k.K) * 1315423911ull;
        h ^= static_cast<size_t>(k.dt) * 2654435761ull;
        return h;
    }
};

struct CachedGemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

class CuBlasLtQuantCache {
public:
    void init(cublasLtHandle_t handle, void* ws, size_t ws_bytes, bool allow_autotune) {
        handle_ = handle;
        ws_ = ws;
        ws_bytes_ = ws_bytes;
        allow_autotune_ = allow_autotune;
    }

    void destroy() {
        for (auto& kv : cache_) {
            auto& p = kv.second;
            if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
            if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
            if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
            if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
        }
        cache_.clear();
    }

    CachedGemmPlan& get_plan(int M, int N, int K, int dt,
                             const void* sample_W, const void* sample_X, void* sample_Y,
                             const void* sample_sfW, const void* sample_sfX,
                             cudaStream_t stream, bool do_tune) {
        GemmKey key{M, N, K, dt};
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;

        CachedGemmPlan p{};
        cudaDataType_t dt_in = (dt == 0) ? CUDA_R_16BF
                             : (dt == 3) ? CUDA_R_4F_E2M1
                                         : CUDA_R_8F_E4M3;

        G4_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));

        if (dt == 2 || dt == 3) {
            int32_t sm = (dt == 2)
                ? static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0)
                : static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
            G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
            G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sample_sfW, sizeof(sample_sfW)));
            G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sample_sfX, sizeof(sample_sfX)));
        }

        G4_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, dt_in, K, N, K));
        G4_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, dt_in, K, M, K));
        G4_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16BF, N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        G4_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        G4_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)));
        cublasLtMatmulHeuristicResult_t heur[16];
        int returned = 0;
        G4_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            handle_, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, 16, heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned <= 0) {
            throw std::runtime_error("[gemma4_e4b] cuBLASLt 0 heuristics for M=" + std::to_string(M) +
                                     " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                     " dt=" + std::to_string(dt));
        }
        p.algo = heur[0].algo;

        if (do_tune && allow_autotune_ && returned > 1 && M >= 32) {
            const float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e9f;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            // Stage 6A: TDP-aware steady-state Autotune over Top-16 heuristics!
            const bool heavy = (M >= 1024 && N >= 2560 && K >= 2560);
            const int limit  = std::min(returned, 16);
            const int n_warm = heavy ? 12 : 2;
            const int n_rep  = heavy ? 20 : 5;
            for (int i = 0; i < limit; ++i) {
                cublasStatus_t st = cublasLtMatmul(
                    handle_, p.op_desc, &alpha, sample_W, p.a_desc, sample_X, p.b_desc,
                    &beta, sample_Y, p.c_desc, sample_Y, p.c_desc, &heur[i].algo, ws_, ws_bytes_, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                for (int w = 0; w < n_warm; ++w) {
                    cublasLtMatmul(
                        handle_, p.op_desc, &alpha, sample_W, p.a_desc, sample_X, p.b_desc,
                        &beta, sample_Y, p.c_desc, sample_Y, p.c_desc, &heur[i].algo, ws_, ws_bytes_, stream);
                }
                cudaStreamSynchronize(stream);
                cudaEventRecord(e0, stream);
                for (int r = 0; r < n_rep; ++r) {
                    cublasLtMatmul(
                        handle_, p.op_desc, &alpha, sample_W, p.a_desc, sample_X, p.b_desc,
                        &beta, sample_Y, p.c_desc, sample_Y, p.c_desc, &heur[i].algo, ws_, ws_bytes_, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; p.algo = heur[i].algo; }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        } else if (!do_tune && allow_autotune_ && M > 2048) {
            // Instant 0-ms plan inheritance from nearest tuned larger M bucket (e.g. 6656 -> 8192 TDP-tuned algo!)
            int donor_m = (M <= 4096) ? 4096 : (M <= 6144) ? 6144 : 8192;
            auto dit = cache_.find(GemmKey{donor_m, N, K, dt});
            if (dit != cache_.end()) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle_, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc,
                                            &dit->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.workspaceSize <= ws_bytes_) {
                    p.algo = dit->second.algo;
                }
            }
        }

        auto [ins_it, _] = cache_.emplace(key, p);
        return ins_it->second;
    }

    void gemm_tn(int M, int N, int K, int dt, float alpha,
                 const void* X, const void* W, __nv_bfloat16* Y,
                 const void* sfX, const void* sfW, cudaStream_t stream) {
        if (M <= 0 || N <= 0 || K <= 0) return;
        CachedGemmPlan& p = get_plan(M, N, K, dt, W, X, Y, sfW, sfX, stream, /*do_tune=*/false);
        if (dt == 2 || dt == 3) {
            G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfW, sizeof(sfW)));
            G4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfX, sizeof(sfX)));
        }
        const float beta = 0.0f;
        G4_CUBLAS_CHECK(cublasLtMatmul(
            handle_, p.op_desc, &alpha, W, p.a_desc, X, p.b_desc, &beta, Y, p.c_desc, Y, p.c_desc,
            &p.algo, ws_, ws_bytes_, stream));
    }

    size_t size() const { return cache_.size(); }

private:
    cublasLtHandle_t handle_ = nullptr;
    void* ws_ = nullptr;
    size_t ws_bytes_ = 0;
    bool allow_autotune_ = true;
    std::unordered_map<GemmKey, CachedGemmPlan, GemmKeyHash> cache_;
};

void dump_bf16_row_as_f32(const __nv_bfloat16* d_ptr, size_t count, const std::string& path, cudaStream_t stream) {
    std::vector<uint16_t> h_bf(count);
    G4_CUDA_CHECK(cudaMemcpyAsync(h_bf.data(), d_ptr, count * 2, cudaMemcpyDeviceToHost, stream));
    G4_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> h_f(count);
    for (size_t i = 0; i < count; ++i) {
        uint32_t u = static_cast<uint32_t>(h_bf[i]) << 16;
        std::memcpy(&h_f[i], &u, 4);
    }
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(h_f.data()), static_cast<std::streamsize>(count * 4));
}

} // namespace

class Gemma4Backend final : public anon::IModelBackend {
public:
    ~Gemma4Backend() override { destroy(); }

    anon::HardwareTarget target_hardware() const override {
        anon::HardwareTarget hw;
        hw.arch = "sm_120a";
        hw.device_name = "RTX 5090";
        hw.min_vram_gb = 24;
        hw.min_cuda_version = "12.8";
        return hw;
    }

    anon::ModelCapabilities init(
        int device_id,
        const anon::ModelConfig& model_cfg,
        const anon::RuntimeConfig& rt_cfg,
        anon::WeightStore& weights) override {
        device_id_ = device_id;
        verbose_ = rt_cfg.verbose;
        use_cuda_graph_ = rt_cfg.enable_cuda_graph;
        if (rt_cfg.backend_options.is_object()) {
            verbose_        = rt_cfg.backend_options.get_bool("verbose", verbose_);
            profile_stages_ = rt_cfg.backend_options.get_bool("profile_stages", false);
            debug_dump_dir_ = rt_cfg.backend_options.get_string("debug_dump_dir", "");
            debug_dump_tag_ = rt_cfg.backend_options.get_string("debug_dump_tag", "");
            quant_mode_     = static_cast<int>(rt_cfg.backend_options.get_int("quant_mode", 2));
            fp8_kv_         = rt_cfg.backend_options.get_bool("fp8_kv", true);
            nvfp4_kv_       = rt_cfg.backend_options.get_bool("nvfp4_kv", false);
            fp8_embed_      = rt_cfg.backend_options.get_bool("fp8_embed", false);
            fused_geglu_    = rt_cfg.backend_options.get_bool("fused_geglu", quant_mode_ >= 2);
            bool lm_mx      = rt_cfg.backend_options.get_bool("lm_mxfp8", quant_mode_ > 0);
            bool lm_nv4     = rt_cfg.backend_options.get_bool("lm_nvfp4", false);
            lm_mode_        = lm_nv4 ? 2 : (lm_mx ? 1 : 0);
            if (rt_cfg.backend_options.get("lm_mode")) {
                lm_mode_ = static_cast<int>(rt_cfg.backend_options.get_int("lm_mode", lm_mode_));
            }
            autotune_       = rt_cfg.backend_options.get_bool("autotune", true);
            use_cuda_graph_ = rt_cfg.backend_options.get_bool("cuda_graph", use_cuda_graph_);
            enable_pdl_     = rt_cfg.backend_options.get_bool("pdl", false);
            l2_pin_         = rt_cfg.backend_options.get_bool("l2_pin", false);
            lm_chunk_v_     = static_cast<int>(rt_cfg.backend_options.get_int("lm_chunk", 32768));
            mlp_tile_       = static_cast<int>(rt_cfg.backend_options.get_int("mlp_tile", kG4L2MlpMicroTile));
            qkv_tile_       = static_cast<int>(rt_cfg.backend_options.get_int("qkv_tile", 0));
            kv_fake_fp4_    = static_cast<int>(rt_cfg.backend_options.get_int("kv_fake_fp4", 0));
            if (nvfp4_kv_) fp8_kv_ = true;
            fp8_attn_prefill_ = rt_cfg.backend_options.get_bool("fp8_attn_prefill", fp8_kv_ && rt_cfg.page_size == 16);
            fp8_attn_decode_  = rt_cfg.backend_options.get_bool("fp8_attn_decode",  fp8_kv_ && rt_cfg.page_size == 16);
            bool casc_legacy  = rt_cfg.backend_options.get_bool("cascade_attn", true);
            // Stage 5D-1: Prefill single-pass beats 2-stage Cascade by 1.18ms/chunk; Decode Cascade beats single-pass by 1.70ms/step!
            cascade_prefill_  = rt_cfg.backend_options.get_bool("cascade_prefill", false);
            cascade_decode_   = rt_cfg.backend_options.get_bool("cascade_decode", casc_legacy);
            cascade_min_b_    = static_cast<int>(rt_cfg.backend_options.get_int("cascade_min_b", 64));
        } else {
            lm_mode_          = (quant_mode_ > 0) ? 1 : 0;
            fp8_attn_prefill_ = fp8_kv_ && rt_cfg.page_size == 16;
            fp8_attn_decode_  = fp8_kv_ && rt_cfg.page_size == 16;
            cascade_prefill_  = false;
            cascade_decode_   = true;
        }
        if (quant_mode_ == 0) { lm_mode_ = 0; fp8_embed_ = false; fused_geglu_ = false; }
        if (quant_mode_ < 2) fused_geglu_ = false;
        if (lm_mode_ == 0) fp8_embed_ = false;
        if (nvfp4_kv_ && rt_cfg.page_size != 16) nvfp4_kv_ = false;
        if (nvfp4_kv_) { fp8_kv_ = true; fp8_attn_prefill_ = true; fp8_attn_decode_ = true; }
        if (!fp8_kv_ || rt_cfg.page_size != 16) {
            fp8_attn_prefill_ = false; fp8_attn_decode_ = false;
            cascade_prefill_ = false;  cascade_decode_ = false;
        }
        if (lm_chunk_v_ <= 0 || (lm_chunk_v_ % 128) != 0) lm_chunk_v_ = 32768;
        if (mlp_tile_ < 512 || (mlp_tile_ % 128) != 0) mlp_tile_ = kG4L2MlpMicroTile;
        if (qkv_tile_ < 0 || (qkv_tile_ > 0 && (qkv_tile_ % 128) != 0)) qkv_tile_ = 0;
        if (quant_mode_ == 0) qkv_tile_ = 0;

        G4_CUDA_CHECK(cudaSetDevice(device_id_));
        if (fp8_attn_prefill_ || fp8_attn_decode_) {
            g4_init_sm120_attn_smem_attrs();
        }
        G4_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        G4_CUBLAS_CHECK(cublasLtCreate(&lt_handle_));

        cfg_ = Gemma4Config::from_model_config(model_cfg);
        page_size_   = rt_cfg.page_size;
        max_seq_len_ = std::min(rt_cfg.max_seq_len, cfg_.max_position_embeddings);
        max_batch_   = std::max(1, rt_cfg.max_batch_size);
        max_tokens_  = std::max(max_batch_, std::max(rt_cfg.prefill_chunk_tokens, max_seq_len_));
        max_tokens_pad_ = (max_tokens_ > mlp_tile_)
                              ? align_up_i(max_tokens_, mlp_tile_)
                              : snap_gemm_m(max_tokens_);
        max_tokens_pad_ = std::max(256, align_up_i(max_tokens_pad_, 256));
        max_batch_pad_  = snap_gemm_m(max_batch_);

        embed_scale_bf16_     = __bfloat162float(__float2bfloat16(std::sqrt(static_cast<float>(cfg_.hidden_size))));
        ple_embed_scale_bf16_ = __bfloat162float(__float2bfloat16(std::sqrt(static_cast<float>(cfg_.ple_dim))));

        auto t0 = std::chrono::steady_clock::now();
        load_and_quantize_weights(weights);
        build_rope_tables();
        allocate_scratch_and_kv(rt_cfg);
        lt_cache_.init(lt_handle_, d_lt_ws_, lt_ws_bytes_, autotune_);
        fi_ws_slide_.init(128ull << 20, 16ull << 20);
        fi_ws_full_.init(192ull << 20, 16ull << 20);
        auto t1 = std::chrono::steady_clock::now();

        if (verbose_) {
            const char* qname = (quant_mode_ == 0) ? "BF16"
                              : (quant_mode_ == 1) ? "All-MXFP8"
                              : (quant_mode_ == 2) ? "Hybrid-S3(NVFP4+MXFP8)"
                              : (quant_mode_ == 3) ? "AllMLP-NVFP4"
                              : (quant_mode_ == 4) ? "Hybrid-S4-OProj"
                              : (quant_mode_ == 5) ? "AllLinear-NVFP4"
                              : (quant_mode_ == 6) ? "SelAll-NVFP4(KeepQKV)"
                                                   : "SelAll-NVFP4(MinQKV-4L)";
            const char* kvname = nvfp4_kv_ ? "NVFP4_PACKED" : (fp8_kv_ ? "FP8_E4M3" : "BF16");
            const char* lmname = (lm_mode_ == 2) ? "NVFP4" : (lm_mode_ == 1) ? "MXFP8" : "BF16";
            double sec = std::chrono::duration<double>(t1 - t0).count();
            std::fprintf(stderr,
                         "[gemma4_e4b_s6c] GPU %d ready in %.2fs | mode=%s kv=%s lm=%s emb=%s fgeglu=%d sm120_attn=(p:%d,d:%d,cp:%d,cd:%d) cg=%d | weights=%.2f GiB | kv_pages=%d (%d tok)\n",
                         device_id_, sec, qname, kvname,
                         lmname, fp8_embed_ ? "FP8" : "BF16", int(fused_geglu_), int(fp8_attn_prefill_), int(fp8_attn_decode_),
                         int(cascade_prefill_), int(cascade_decode_), int(use_cuda_graph_),
                         static_cast<double>(total_weight_bytes_) / (1024.0 * 1024.0 * 1024.0),
                         num_kv_pages_, num_kv_pages_ * page_size_);
        }

        anon::ModelCapabilities caps;
        caps.model_name = "Gemma4-E4B-it-Stage3-SM120";
        caps.vocab_size = cfg_.vocab_size;
        caps.max_seq_len = max_seq_len_;
        caps.page_size = page_size_;
        caps.kv_management = anon::KvManagement::FrameworkPaged;
        caps.num_kv_pages = num_kv_pages_;
        caps.max_slots = max_batch_;
        caps.supports_prefix_cache = true;
        caps.supports_vision = false;
        caps.target_hardware = target_hardware();
        return caps;
    }

    void warmup(const std::vector<int>& decode_buckets) override {
        G4_CUDA_CHECK(cudaSetDevice(device_id_));
        auto t0 = std::chrono::steady_clock::now();

        // 1. Autotune Prefill + Decode GEMM shapes
        if (autotune_) {
            std::vector<int> tune_ms;
            for (int b : decode_buckets) {
                int mb = snap_decode_bucket(b, max_batch_pad_);
                if (mb >= 32 && mb <= max_tokens_pad_) tune_ms.push_back(mb);
            }
            for (int pm : {256, 512, 1024, 2048, 4096, 6144, 8192}) {
                if (pm <= max_tokens_pad_) tune_ms.push_back(pm);
            }
            if (max_tokens_pad_ >= 32) tune_ms.push_back(max_tokens_pad_);
            std::sort(tune_ms.begin(), tune_ms.end());
            tune_ms.erase(std::unique(tune_ms.begin(), tune_ms.end()), tune_ms.end());

            for (int M : tune_ms) autotune_for_m(M);
            for (int b : decode_buckets) {
                int mb = snap_decode_bucket(b, max_batch_pad_);
                if (mb >= 32 && mb <= max_batch_pad_) autotune_lm_for_b(mb);
            }
        }

        // 2. Pre-capture Static Decode CUDA Graphs (Zero-Replan!)
        int n_graphs = 0;
        if (use_cuda_graph_ && !profile_stages_ && debug_dump_dir_.empty()) {
            std::vector<int> cg_bs;
            for (int b : {16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560}) {
                if (b <= max_batch_pad_) cg_bs.push_back(b);
            }
            if (cg_bs.empty() || cg_bs.back() != max_batch_pad_) cg_bs.push_back(max_batch_pad_);
            for (int b : cg_bs) {
                get_or_build_static_decode_bucket(b);
                ++n_graphs;
            }
        }
        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (verbose_) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[gemma4_e4b_s3] Warmup complete in %.2fs | cached_gemms=%zu | static_decode_graphs=%d\n",
                         sec, lt_cache_.size(), n_graphs);
        }
    }

    void prefill(
        const anon::PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        auto t0 = std::chrono::steady_clock::now();
        G4_CUDA_CHECK(cudaSetDevice(device_id_));

        const int B_items = static_cast<int>(batch.items.size());
        if (B_items == 0) {
            out_next_tokens.clear();
            return;
        }

        int T = 0;
        for (const auto& it : batch.items) T += it.num_tokens;
        if (T > max_tokens_) {
            throw std::runtime_error("[gemma4_e4b] Prefill total_tokens=" + std::to_string(T) +
                                     " exceeds max_tokens=" + std::to_string(max_tokens_));
        }

        int t_cur = 0;
        int idx_cur = 0;
        for (int s = 0; s < B_items; ++s) {
            const auto& it = batch.items[s];
            const int seq_end = it.position_offset + it.num_tokens;
            const int used_pages = (seq_end + page_size_ - 1) / page_size_;
            const int last_plen = ((seq_end - 1) % page_size_) + 1;

            h_qo_indptr_[s] = t_cur;
            h_kv_indptr_[s] = idx_cur;
            h_kv_last_len_[s] = last_plen;
            for (int p = 0; p < used_pages; ++p) h_kv_indices_[idx_cur++] = it.page_ids[p];

            for (int j = 0; j < it.num_tokens; ++j) {
                const int pos = it.position_offset + j;
                const int p_ord = pos / page_size_;
                const int p_off = pos - p_ord * page_size_;
                h_tok_ids_[t_cur]  = it.token_ids[j];
                h_tok_pos_[t_cur]  = pos;
                h_tok_pid_[t_cur]  = (p_ord < it.num_pages) ? it.page_ids[p_ord] : -1;
                h_tok_poff_[t_cur] = p_off;
                ++t_cur;
            }
            h_last_rows_[s] = t_cur - 1;
        }
        h_qo_indptr_[B_items] = t_cur;
        h_kv_indptr_[B_items] = idx_cur;

        upload_prefill_meta(T, B_items, idx_cur);

        // Detect common leading shared-prefix pages across all requests in this Prefill chunk
        int p_shared = 0;
        if (fp8_attn_prefill_ && cascade_prefill_ && !batch.is_prefix_warmup && B_items >= 2 && T >= 256) {
            int max_p = std::min(kG4MaxCascadePages, batch.items[0].position_offset / page_size_);
            for (int s = 1; s < B_items && max_p > 0; ++s) {
                max_p = std::min(max_p, batch.items[s].position_offset / page_size_);
            }
            const int32_t* p0 = batch.items[0].page_ids;
            while (p_shared < max_p) {
                const int32_t cand = p0[p_shared];
                bool all_eq = true;
                for (int s = 1; s < B_items; ++s) {
                    if (batch.items[s].page_ids[p_shared] != cand) { all_eq = false; break; }
                }
                if (!all_eq) break;
                h_pref_casc_[1 + p_shared] = cand;
                ++p_shared;
            }
        }
        h_pref_casc_[0] = p_shared;
        if (fp8_attn_prefill_ && cascade_prefill_) {
            G4_CUDA_CHECK(cudaMemcpyAsync(d_pref_casc_, h_pref_casc_,
                                          static_cast<size_t>(1 + p_shared) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
        }

        int prefill_num_tiles = 0;
        if (fp8_attn_prefill_) {
            prefill_num_tiles = build_and_upload_prefill_tiles(B_items);
        }

        const int kv_bytes = fp8_kv_ ? 1 : 2;
        FiPlanHandle plan_slide{}, plan_full{};
        if (!fp8_attn_prefill_) {
            plan_slide = fi_plan_gemma4(
                fi_ws_slide_, h_qo_indptr_, h_kv_indptr_, T, B_items,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                page_size_, cfg_.sliding_window - 1, /*cuda_graph=*/false, /*uniform_q_len=*/-1, kv_bytes, stream_, false);
            plan_full = fi_plan_gemma4(
                fi_ws_full_, h_qo_indptr_, h_kv_indptr_, T, B_items,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.global_head_dim,
                page_size_, -1, /*cuda_graph=*/false, /*uniform_q_len=*/-1, kv_bytes, stream_, false);
        }

        auto t_gpu0 = std::chrono::steady_clock::now();

        const bool do_dump = (!debug_dump_dir_.empty() && !batch.is_prefix_warmup && prefill_dump_done_ == 0);
        StageTimers st;
        forward_layers(T, fi_ws_slide_, plan_slide, fi_ws_full_, plan_full,
                       pref_meta_ptrs_, /*is_decode=*/false, prefill_num_tiles,
                       do_dump, profile_stages_ ? &st : nullptr);

        double t_lm0 = profile_stages_ ? sync_ms() : 0.0;
        launch_final_norm_and_lm_head(B_items, d_last_rows_,
            do_dump ? (debug_dump_dir_ + "/" + debug_dump_tag_ + "_after_norm_last.f32") : "",
            do_dump ? (debug_dump_dir_ + "/" + debug_dump_tag_ + "_prefill_logits.f32") : "");

        if (profile_stages_) {
            st.lm_head += sync_ms() - t_lm0;
            print_stage_summary("PREFILL", T, B_items, st);
        }
        if (do_dump) prefill_dump_done_ = 1;

        G4_CUDA_CHECK(cudaMemcpyAsync(h_best_id_, d_best_id_, B_items * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_next_tokens.assign(h_best_id_, h_best_id_ + B_items);

        auto t_end = std::chrono::steady_clock::now();
        if (opt_profile) {
            opt_profile->host_h2d_ms = std::chrono::duration<double, std::milli>(t_gpu0 - t0).count();
            opt_profile->gpu_ms      = std::chrono::duration<double, std::milli>(t_end - t_gpu0).count();
            opt_profile->total_ms    = std::chrono::duration<double, std::milli>(t_end - t0).count();
        }
    }

    void decode_step(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        auto t0 = std::chrono::steady_clock::now();
        G4_CUDA_CHECK(cudaSetDevice(device_id_));

        const int B = batch.active_batch;
        if (B <= 0) {
            out_next_tokens.clear();
            return;
        }
        if (B > max_tokens_) {
            throw std::runtime_error("[gemma4_e4b] Decode active_batch exceeds max_tokens");
        }

        const bool dump_step1 = (!debug_dump_dir_.empty() && step1_dump_done_ == 0 && prefill_dump_done_ == 1);
        const bool can_use_cg = (use_cuda_graph_ && !profile_stages_ && !dump_step1);

        auto detect_decode_shared_prefix = [&](int32_t* h_casc_out) {
            int p_shared = 0;
            if (fp8_attn_decode_ && cascade_decode_ && B >= cascade_min_b_) {
                int max_p = std::min(kG4MaxCascadePages, (batch.kv_indptr[1] - batch.kv_indptr[0]) - 1);
                for (int i = 1; i < B && max_p > 0; ++i) {
                    max_p = std::min(max_p, (batch.kv_indptr[i + 1] - batch.kv_indptr[i]) - 1);
                }
                const int32_t base0 = batch.kv_indptr[0];
                while (p_shared < max_p) {
                    const int32_t cand = batch.kv_indices[base0 + p_shared];
                    bool all_eq = true;
                    for (int i = 1; i < B; ++i) {
                        if (batch.kv_indices[batch.kv_indptr[i] + p_shared] != cand) { all_eq = false; break; }
                    }
                    if (!all_eq) break;
                    h_casc_out[1 + p_shared] = cand;
                    ++p_shared;
                }
            }
            h_casc_out[0] = p_shared;
        };

        if (can_use_cg) {
            const int B_cap = snap_decode_bucket(B, max_batch_pad_);
            int32_t* h_tok  = h_dec_meta_ + 0 * dec_meta_stride_;
            int32_t* h_pos  = h_dec_meta_ + 1 * dec_meta_stride_;
            int32_t* h_pid  = h_dec_meta_ + 2 * dec_meta_stride_;
            int32_t* h_pof  = h_dec_meta_ + 3 * dec_meta_stride_;
            int32_t* h_kvi  = h_dec_meta_ + 4 * dec_meta_stride_;
            int32_t* h_kvl  = h_dec_meta_ + 5 * dec_meta_stride_;
            int32_t* h_casc = h_dec_meta_ + 6 * dec_meta_stride_;
            int32_t* h_idx  = h_dec_meta_ + 6 * dec_meta_stride_ + kG4DecCascStride;

            detect_decode_shared_prefix(h_casc);

            std::memcpy(h_tok, batch.input_token_ids.data(), static_cast<size_t>(B) * 4);
            std::memcpy(h_kvi, batch.kv_indptr.data(), static_cast<size_t>(B + 1) * 4);
            std::memcpy(h_kvl, batch.kv_last_page_len.data(), static_cast<size_t>(B) * 4);
            int idx_cur = static_cast<int>(batch.kv_indices.size());
            if (idx_cur > 0) {
                std::memcpy(h_idx, batch.kv_indices.data(), static_cast<size_t>(idx_cur) * 4);
            }
            for (int i = 0; i < B; ++i) {
                const int pos = batch.seq_lens[i] - 1;
                const int p_ord = pos / page_size_;
                const int p_off = pos - p_ord * page_size_;
                h_pos[i] = pos;
                h_pid[i] = batch.kv_indices[batch.kv_indptr[i] + p_ord];
                h_pof[i] = p_off;
            }
            // Pad dummy rows [B .. B_cap): tok=-1 -> EXACT ZERO activation across all 42 layers (0 switching TDP!)
            // Match h_pos[B-1] so dummy rows never drag sliding window kmin to 0!
            const int pad_pos = (B > 0) ? h_pos[B - 1] : 0;
            for (int i = B; i < B_cap; ++i) {
                h_tok[i] = -1;
                h_pos[i] = pad_pos;
                h_pid[i] = -1;
                h_pof[i] = 0;
                h_kvi[i] = idx_cur;
                h_idx[idx_cur++] = dummy_page_;
                h_kvl[i] = 1;
            }
            h_kvi[B_cap] = idx_cur;

            // 1-SHOT contiguous H2D DMA for ALL decode metadata (including Cascade shared prefix)!
            const size_t dma_bytes = (6 * dec_meta_stride_ + kG4DecCascStride + static_cast<size_t>(idx_cur)) * sizeof(int32_t);
            G4_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_, h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, stream_));

            auto t_gpu0 = std::chrono::steady_clock::now();

            StaticDecodeBucket& sb = get_or_build_static_decode_bucket(B_cap);
            G4_CUDA_CHECK(cudaGraphLaunch(sb.exec, stream_));

            G4_CUDA_CHECK(cudaMemcpyAsync(h_best_id_, d_best_id_, B * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            out_next_tokens.assign(h_best_id_, h_best_id_ + B);

            auto t_end = std::chrono::steady_clock::now();
            if (opt_profile) {
                opt_profile->host_h2d_ms = std::chrono::duration<double, std::milli>(t_gpu0 - t0).count();
                opt_profile->gpu_ms      = std::chrono::duration<double, std::milli>(t_end - t_gpu0).count();
                opt_profile->total_ms    = std::chrono::duration<double, std::milli>(t_end - t0).count();
            }
            return;
        }

        // Eager Decode path (used when --no-cuda-graph, --profile-stages, or parity debug dump)
        int32_t* h_tok  = h_dec_meta_ + 0 * dec_meta_stride_;
        int32_t* h_pos  = h_dec_meta_ + 1 * dec_meta_stride_;
        int32_t* h_pid  = h_dec_meta_ + 2 * dec_meta_stride_;
        int32_t* h_pof  = h_dec_meta_ + 3 * dec_meta_stride_;
        int32_t* h_kvi  = h_dec_meta_ + 4 * dec_meta_stride_;
        int32_t* h_kvl  = h_dec_meta_ + 5 * dec_meta_stride_;
        int32_t* h_casc = h_dec_meta_ + 6 * dec_meta_stride_;
        int32_t* h_idx  = h_dec_meta_ + 6 * dec_meta_stride_ + kG4DecCascStride;

        detect_decode_shared_prefix(h_casc);

        std::memcpy(h_tok, batch.input_token_ids.data(), static_cast<size_t>(B) * 4);
        std::memcpy(h_kvi, batch.kv_indptr.data(), static_cast<size_t>(B + 1) * 4);
        std::memcpy(h_kvl, batch.kv_last_page_len.data(), static_cast<size_t>(B) * 4);
        const int idx_cur = static_cast<int>(batch.kv_indices.size());
        if (idx_cur > 0) {
            std::memcpy(h_idx, batch.kv_indices.data(), static_cast<size_t>(idx_cur) * 4);
        }
        for (int i = 0; i < B; ++i) {
            const int pos = batch.seq_lens[i] - 1;
            const int p_ord = pos / page_size_;
            const int p_off = pos - p_ord * page_size_;
            h_qo_indptr_[i] = i;
            h_pos[i] = pos;
            h_pid[i] = batch.kv_indices[batch.kv_indptr[i] + p_ord];
            h_pof[i] = p_off;
        }
        h_qo_indptr_[B] = B;

        const size_t dma_bytes = (6 * dec_meta_stride_ + kG4DecCascStride + static_cast<size_t>(idx_cur)) * sizeof(int32_t);
        G4_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_, h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, stream_));

        const int kv_bytes = fp8_kv_ ? 1 : 2;
        FiPlanHandle plan_slide{}, plan_full{};
        if (!fp8_attn_decode_) {
            plan_slide = fi_plan_gemma4(
                fi_ws_slide_, h_qo_indptr_, h_kvi, B, B,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                page_size_, cfg_.sliding_window - 1, /*cuda_graph=*/false, /*uniform_q_len=*/1, kv_bytes, stream_, false);
            plan_full = fi_plan_gemma4(
                fi_ws_full_, h_qo_indptr_, h_kvi, B, B,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.global_head_dim,
                page_size_, -1, /*cuda_graph=*/false, /*uniform_q_len=*/1, kv_bytes, stream_, false);
        }

        auto t_gpu0 = std::chrono::steady_clock::now();

        StageTimers st;
        ++decode_step_counter_;
        bool prof_now = profile_stages_ &&
            (decode_step_counter_ == 25 || (B >= 256 && !prof_large_dec_done_));
        if (prof_now && B >= 256) prof_large_dec_done_ = true;

        forward_layers(B, fi_ws_slide_, plan_slide, fi_ws_full_, plan_full,
                       dec_meta_ptrs_, /*is_decode=*/true, /*prefill_num_tiles=*/0,
                       /*do_dump=*/false, prof_now ? &st : nullptr);

        double t_lm0 = prof_now ? sync_ms() : 0.0;
        launch_final_norm_and_lm_head(B, nullptr, "",
            dump_step1 ? (debug_dump_dir_ + "/" + debug_dump_tag_ + "_step1_logits.f32") : "");

        if (prof_now) {
            st.lm_head += sync_ms() - t_lm0;
            print_stage_summary("DECODE", B, B, st);
        }
        if (dump_step1) step1_dump_done_ = 1;

        G4_CUDA_CHECK(cudaMemcpyAsync(h_best_id_, d_best_id_, B * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_next_tokens.assign(h_best_id_, h_best_id_ + B);

        auto t_end = std::chrono::steady_clock::now();
        if (opt_profile) {
            opt_profile->host_h2d_ms = std::chrono::duration<double, std::milli>(t_gpu0 - t0).count();
            opt_profile->gpu_ms      = std::chrono::duration<double, std::milli>(t_end - t_gpu0).count();
            opt_profile->total_ms    = std::chrono::duration<double, std::milli>(t_end - t0).count();
        }
    }

private:
    std::string prefix_of(const anon::WeightStore& weights) const {
        if (weights.contains("model.language_model.embed_tokens.weight")) return "model.language_model.";
        if (weights.contains("model.embed_tokens.weight")) return "model.";
        throw std::runtime_error("[gemma4_e4b] Cannot locate embed_tokens.weight in WeightStore");
    }

    int mlp_dt_for_layer(int l) const {
        if (quant_mode_ == 0) return 0;
        if (quant_mode_ == 1) return 2;
        if (quant_mode_ == 2 || quant_mode_ == 4) {
            return (l >= 2 && l <= cfg_.num_hidden_layers - 3) ? 3 : 2;
        }
        return 3; // quant_mode_ == 3, 5, 6, 7: All 42 MLPs NVFP4
    }

    int o_proj_dt_for_layer(int l) const {
        if (quant_mode_ == 0) return 0;
        if (quant_mode_ == 4 && l >= 2 && l <= cfg_.num_hidden_layers - 3) return 3;
        if (quant_mode_ >= 5) return 3;
        return 2;
    }

    int qkv_dt_for_layer(int l) const {
        if (quant_mode_ == 0) return 0;
        if (quant_mode_ == 5) return 3;
        if (quant_mode_ == 6 && cfg_.is_kv_shared[l]) return 3; // Shared-Q only (protects all 24 KV-producing layers)
        if (quant_mode_ == 7) {
            // Keep ONLY entry layers (L0, L1) + shared KV-source layers (L22, L23) in MXFP8; other 38 QKV in NVFP4!
            return (l == 0 || l == 1 || l == 22 || l == 23) ? 2 : 3;
        }
        return 2;
    }

    int ple_dt() const {
        if (quant_mode_ == 0) return 0;
        if (quant_mode_ >= 5) return 3;
        return 2;
    }

    float quantize_weight_on_gpu(const __nv_bfloat16* d_src, uint8_t* dst_q, uint8_t* dst_sf,
                                 int dt, int N, int K, uint32_t* d_amax_u32) {
        if (dt == 0) {
            G4_CUDA_CHECK(cudaMemcpyAsync(dst_q, d_src, static_cast<size_t>(N) * K * 2,
                                          cudaMemcpyDeviceToDevice, stream_));
            return 1.0f;
        } else if (dt == 2) {
            const size_t sf_b = g4_sf_swizzled_bytes(N, K, 32);
            G4_CUDA_CHECK(cudaMemsetAsync(dst_sf, 127, sf_b, stream_));
            const size_t nblks = static_cast<size_t>(N) * (K >> 5);
            k_quant_bf16_to_mxfp8_swz<<<static_cast<int>((nblks + 255) / 256), 256, 0, stream_>>>(
                d_src, dst_q, dst_sf, N, K);
            return 1.0f;
        } else {
            const size_t sf_b = g4_sf_swizzled_bytes(N, K, 16);
            G4_CUDA_CHECK(cudaMemsetAsync(dst_sf, 0, sf_b, stream_));
            G4_CUDA_CHECK(cudaMemsetAsync(d_amax_u32, 0, 4, stream_));
            const size_t tot = static_cast<size_t>(N) * K;
            k_bf16_amax<<<4096, 256, 0, stream_>>>(d_src, tot, d_amax_u32);
            uint32_t am_u = 0;
            G4_CUDA_CHECK(cudaMemcpyAsync(&am_u, d_amax_u32, 4, cudaMemcpyDeviceToHost, stream_));
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            float am = 0.0f;
            std::memcpy(&am, &am_u, 4);
            float gs = (am > 1e-30f) ? (am / (6.0f * 448.0f)) : 1.0f;
            const size_t nblks = static_cast<size_t>(N) * (K >> 4);
            k_quant_bf16_to_nvfp4_swz<<<static_cast<int>((nblks + 255) / 256), 256, 0, stream_>>>(
                d_src, dst_q, dst_sf, gs, N, K);
            return gs;
        }
    }

    static size_t qmat_data_bytes(int dt, int N, int K) {
        if (dt == 0) return static_cast<size_t>(N) * K * 2;
        if (dt == 2) return static_cast<size_t>(N) * K;
        return static_cast<size_t>(N) * (K >> 1);
    }

    static size_t qmat_sf_bytes(int dt, int N, int K) {
        if (dt == 0) return 0;
        return g4_sf_swizzled_bytes(N, K, (dt == 2) ? 32 : 16);
    }

    void load_and_quantize_weights(anon::WeightStore& weights) {
        const std::string pfx = prefix_of(weights);
        const auto& st = weights.safetensors();
        const int H = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int L = cfg_.num_hidden_layers;
        const int PLE = cfg_.ple_dim;
        const int HQ = cfg_.num_attention_heads;
        const int HKV = cfg_.num_key_value_heads;
        const int dt_ple = ple_dt();

        size_t cur = 0;
        auto bump = [&](size_t b) -> size_t {
            size_t r = cur;
            cur = align256(cur + b);
            return r;
        };

        const size_t emb_eb  = fp8_embed_ ? 1ull : 2ull;
        size_t off_embed     = bump(static_cast<size_t>(cfg_.vocab_size) * H * emb_eb);
        size_t off_ple_embed = bump(static_cast<size_t>(cfg_.vocab_size_ple) * L * PLE * emb_eb);
        size_t off_ple_pnorm = bump(static_cast<size_t>(PLE) * 2);
        size_t off_fnorm     = bump(static_cast<size_t>(H) * 2);

        size_t off_ple_mproj_w  = bump(qmat_data_bytes(dt_ple, L * PLE, H));
        size_t off_ple_mproj_sf = (dt_ple > 0) ? bump(qmat_sf_bytes(dt_ple, L * PLE, H)) : 0;

        const int dt_lm = (lm_mode_ == 2) ? 3 : (lm_mode_ == 1) ? 2 : 0;
        size_t off_lm_q = 0, off_lm_sf = 0;
        if (dt_lm > 0) {
            off_lm_q  = bump(qmat_data_bytes(dt_lm, cfg_.vocab_size, H));
            off_lm_sf = bump(qmat_sf_bytes(dt_lm, cfg_.vocab_size, H));
        }

        struct LayerOffs {
            size_t input_ln, q_norm, k_norm, post_attn_ln, pre_ff_ln, post_ff_ln, post_ple_ln;
            size_t qkv_w, qkv_sf, o_w, o_sf, gu_w, gu_sf, dn_w, dn_sf, pg_w, pg_sf, pp_w, pp_sf;
        };
        std::vector<LayerOffs> lo(L);
        layers_.resize(L);

        for (int l = 0; l < L; ++l) {
            const int D = cfg_.layer_head_dim[l];
            const bool shared = cfg_.is_kv_shared[l];
            const int qkv_n = (shared ? HQ : (HQ + 2 * HKV)) * D;
            const int dt_mlp = mlp_dt_for_layer(l);
            const int dt_o   = o_proj_dt_for_layer(l);
            const int dt_qkv = qkv_dt_for_layer(l);

            lo[l].input_ln     = bump(static_cast<size_t>(H) * 2);
            lo[l].q_norm       = bump(static_cast<size_t>(D) * 2);
            lo[l].k_norm       = shared ? 0 : bump(static_cast<size_t>(D) * 2);
            lo[l].post_attn_ln = bump(static_cast<size_t>(H) * 2);
            lo[l].pre_ff_ln    = bump(static_cast<size_t>(H) * 2);
            lo[l].post_ff_ln   = bump(static_cast<size_t>(H) * 2);
            lo[l].post_ple_ln  = bump(static_cast<size_t>(H) * 2);

            lo[l].qkv_w  = bump(qmat_data_bytes(dt_qkv, qkv_n, H));
            lo[l].qkv_sf = (dt_qkv > 0) ? bump(qmat_sf_bytes(dt_qkv, qkv_n, H)) : 0;
            lo[l].o_w    = bump(qmat_data_bytes(dt_o, H, HQ * D));
            lo[l].o_sf   = (dt_o > 0) ? bump(qmat_sf_bytes(dt_o, H, HQ * D)) : 0;
            lo[l].gu_w   = bump(qmat_data_bytes(dt_mlp, 2 * I, H));
            lo[l].gu_sf  = (dt_mlp > 0) ? bump(qmat_sf_bytes(dt_mlp, 2 * I, H)) : 0;
            lo[l].dn_w   = bump(qmat_data_bytes(dt_mlp, H, I));
            lo[l].dn_sf  = (dt_mlp > 0) ? bump(qmat_sf_bytes(dt_mlp, H, I)) : 0;
            lo[l].pg_w   = bump(qmat_data_bytes(dt_ple, PLE, H));
            lo[l].pg_sf  = (dt_ple > 0) ? bump(qmat_sf_bytes(dt_ple, PLE, H)) : 0;
            lo[l].pp_w   = bump(qmat_data_bytes(dt_ple, H, PLE));
            lo[l].pp_sf  = (dt_ple > 0) ? bump(qmat_sf_bytes(dt_ple, H, PLE)) : 0;
        }

        total_weight_bytes_ = cur;
        G4_CUDA_CHECK(cudaMalloc(&d_weight_arena_, total_weight_bytes_));

        const size_t stage_bytes = static_cast<size_t>(2 * I) * H * 2;
        __nv_bfloat16* d_stage = nullptr;
        uint32_t* d_amax_u32 = nullptr;
        G4_CUDA_CHECK(cudaMalloc(&d_stage, stage_bytes));
        G4_CUDA_CHECK(cudaMalloc(&d_amax_u32, 4));

        auto copy_bf16_direct = [&](const std::string& name, size_t dst_off, size_t expected_b) {
            const auto& v = st.require(name);
            if (v.meta.nbytes != expected_b) throw std::runtime_error("[gemma4_e4b] Size mismatch: " + name);
            G4_CUDA_CHECK(cudaMemcpyAsync(d_weight_arena_ + dst_off, v.data, expected_b,
                                          cudaMemcpyHostToDevice, stream_));
        };

        auto load_qmat_single = [&](const std::string& name, int dt, int N, int K,
                                    size_t w_off, size_t sf_off) -> QMatrix {
            const auto& v = st.require(name);
            const size_t nb = static_cast<size_t>(N) * K * 2;
            if (v.meta.nbytes != nb) throw std::runtime_error("[gemma4_e4b] Size mismatch: " + name);
            QMatrix qm;
            qm.w  = d_weight_arena_ + w_off;
            qm.sf = (dt > 0) ? (d_weight_arena_ + sf_off) : nullptr;
            qm.dt = dt;
            if (dt == 0) {
                G4_CUDA_CHECK(cudaMemcpyAsync(qm.w, v.data, nb, cudaMemcpyHostToDevice, stream_));
                qm.gs = 1.0f;
            } else {
                G4_CUDA_CHECK(cudaMemcpyAsync(d_stage, v.data, nb, cudaMemcpyHostToDevice, stream_));
                qm.gs = quantize_weight_on_gpu(d_stage, d_weight_arena_ + w_off, qm.sf, dt, N, K, d_amax_u32);
            }
            return qm;
        };

        copy_bf16_direct(pfx + "per_layer_projection_norm.weight", off_ple_pnorm, static_cast<size_t>(PLE) * 2);
        copy_bf16_direct(pfx + "norm.weight", off_fnorm, static_cast<size_t>(H) * 2);

        w_ple_pnorm_  = reinterpret_cast<__nv_bfloat16*>(d_weight_arena_ + off_ple_pnorm);
        w_final_norm_ = reinterpret_cast<__nv_bfloat16*>(d_weight_arena_ + off_fnorm);

        w_ple_mproj_ = load_qmat_single(pfx + "per_layer_model_projection.weight",
                                        dt_ple, L * PLE, H, off_ple_mproj_w, off_ple_mproj_sf);

        if (fp8_embed_) {
            // Stage 6B: Stream-quantize embed_tokens & embed_tokens_per_layer to Per-Tensor FP8 (-3.30 GiB VRAM!)
            // First quantize w_lm_head_ from full BF16 embed_tokens so LM Head has 0% extra error!
            const auto& v_emb = st.require(pfx + "embed_tokens.weight");
            const size_t emb_elems = static_cast<size_t>(cfg_.vocab_size) * H;
            __nv_bfloat16* d_emb_tmp = nullptr;
            G4_CUDA_CHECK(cudaMalloc(&d_emb_tmp, emb_elems * 2));
            G4_CUDA_CHECK(cudaMemcpyAsync(d_emb_tmp, v_emb.data, emb_elems * 2, cudaMemcpyHostToDevice, stream_));

            w_lm_head_.w  = d_weight_arena_ + off_lm_q;
            w_lm_head_.sf = d_weight_arena_ + off_lm_sf;
            w_lm_head_.dt = dt_lm;
            w_lm_head_.gs = quantize_weight_on_gpu(
                d_emb_tmp, d_weight_arena_ + off_lm_q, d_weight_arena_ + off_lm_sf,
                dt_lm, cfg_.vocab_size, H, d_amax_u32);

            G4_CUDA_CHECK(cudaMemsetAsync(d_amax_u32, 0, 4, stream_));
            k_bf16_amax<<<4096, 256, 0, stream_>>>(d_emb_tmp, emb_elems, d_amax_u32);
            uint32_t am_u = 0;
            G4_CUDA_CHECK(cudaMemcpyAsync(&am_u, d_amax_u32, 4, cudaMemcpyDeviceToHost, stream_));
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            float emb_am = 0.0f; std::memcpy(&emb_am, &am_u, 4);
            embed_fp8_gs_ = (emb_am > 1e-30f) ? (emb_am / 448.0f) : 1.0f;
            w_embed_ = nullptr;
            w_embed_fp8_ = reinterpret_cast<__nv_fp8_e4m3*>(d_weight_arena_ + off_embed);
            k_quant_bf16_to_fp8_pertensor<<<4096, 256, 0, stream_>>>(
                d_emb_tmp, w_embed_fp8_, emb_elems, 1.0f / embed_fp8_gs_);
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaFree(d_emb_tmp);

            // Stream embed_tokens_per_layer in 16,384-row chunks (~336 MiB peak staging!)
            const auto& v_ple = st.require(pfx + "embed_tokens_per_layer.weight");
            const uint8_t* raw_ple = reinterpret_cast<const uint8_t*>(v_ple.data);
            const size_t row_elems = static_cast<size_t>(L) * PLE;
            constexpr int kChunkRows = 16384;
            __nv_bfloat16* d_ple_tmp = nullptr;
            G4_CUDA_CHECK(cudaMalloc(&d_ple_tmp, static_cast<size_t>(kChunkRows) * row_elems * 2));

            G4_CUDA_CHECK(cudaMemsetAsync(d_amax_u32, 0, 4, stream_));
            for (int r = 0; r < cfg_.vocab_size_ple; r += kChunkRows) {
                const int rc = std::min(kChunkRows, cfg_.vocab_size_ple - r);
                const size_t ce = static_cast<size_t>(rc) * row_elems;
                G4_CUDA_CHECK(cudaMemcpyAsync(d_ple_tmp, raw_ple + static_cast<size_t>(r) * row_elems * 2,
                                              ce * 2, cudaMemcpyHostToDevice, stream_));
                k_bf16_amax<<<4096, 256, 0, stream_>>>(d_ple_tmp, ce, d_amax_u32);
            }
            am_u = 0;
            G4_CUDA_CHECK(cudaMemcpyAsync(&am_u, d_amax_u32, 4, cudaMemcpyDeviceToHost, stream_));
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            float ple_am = 0.0f; std::memcpy(&ple_am, &am_u, 4);
            ple_embed_fp8_gs_ = (ple_am > 1e-30f) ? (ple_am / 448.0f) : 1.0f;
            w_ple_embed_ = nullptr;
            w_ple_embed_fp8_ = reinterpret_cast<__nv_fp8_e4m3*>(d_weight_arena_ + off_ple_embed);
            for (int r = 0; r < cfg_.vocab_size_ple; r += kChunkRows) {
                const int rc = std::min(kChunkRows, cfg_.vocab_size_ple - r);
                const size_t ce = static_cast<size_t>(rc) * row_elems;
                G4_CUDA_CHECK(cudaMemcpyAsync(d_ple_tmp, raw_ple + static_cast<size_t>(r) * row_elems * 2,
                                              ce * 2, cudaMemcpyHostToDevice, stream_));
                k_quant_bf16_to_fp8_pertensor<<<4096, 256, 0, stream_>>>(
                    d_ple_tmp, w_ple_embed_fp8_ + static_cast<size_t>(r) * row_elems, ce, 1.0f / ple_embed_fp8_gs_);
            }
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaFree(d_ple_tmp);
        } else {
            copy_bf16_direct(pfx + "embed_tokens.weight", off_embed, static_cast<size_t>(cfg_.vocab_size) * H * 2);
            copy_bf16_direct(pfx + "embed_tokens_per_layer.weight", off_ple_embed,
                             static_cast<size_t>(cfg_.vocab_size_ple) * L * PLE * 2);
            w_embed_     = reinterpret_cast<__nv_bfloat16*>(d_weight_arena_ + off_embed);
            w_ple_embed_ = reinterpret_cast<__nv_bfloat16*>(d_weight_arena_ + off_ple_embed);
            w_embed_fp8_ = nullptr;
            w_ple_embed_fp8_ = nullptr;

            if (dt_lm > 0) {
                w_lm_head_.w  = d_weight_arena_ + off_lm_q;
                w_lm_head_.sf = d_weight_arena_ + off_lm_sf;
                w_lm_head_.dt = dt_lm;
                w_lm_head_.gs = quantize_weight_on_gpu(
                    w_embed_, d_weight_arena_ + off_lm_q, d_weight_arena_ + off_lm_sf,
                    dt_lm, cfg_.vocab_size, H, d_amax_u32);
            } else {
                w_lm_head_.w  = w_embed_;
                w_lm_head_.sf = nullptr;
                w_lm_head_.dt = 0;
                w_lm_head_.gs = 1.0f;
            }
        }

        for (int l = 0; l < L; ++l) {
            const std::string lp = pfx + "layers." + std::to_string(l) + ".";
            const int D = cfg_.layer_head_dim[l];
            const bool shared = cfg_.is_kv_shared[l];
            const int qkv_n = (shared ? HQ : (HQ + 2 * HKV)) * D;
            const int dt_mlp = mlp_dt_for_layer(l);
            const int dt_o   = o_proj_dt_for_layer(l);
            const int dt_qkv = qkv_dt_for_layer(l);

            copy_bf16_direct(lp + "input_layernorm.weight", lo[l].input_ln, static_cast<size_t>(H) * 2);
            copy_bf16_direct(lp + "self_attn.q_norm.weight", lo[l].q_norm, static_cast<size_t>(D) * 2);
            if (!shared) copy_bf16_direct(lp + "self_attn.k_norm.weight", lo[l].k_norm, static_cast<size_t>(D) * 2);
            copy_bf16_direct(lp + "post_attention_layernorm.weight", lo[l].post_attn_ln, static_cast<size_t>(H) * 2);
            copy_bf16_direct(lp + "pre_feedforward_layernorm.weight", lo[l].pre_ff_ln, static_cast<size_t>(H) * 2);
            copy_bf16_direct(lp + "post_feedforward_layernorm.weight", lo[l].post_ff_ln, static_cast<size_t>(H) * 2);
            copy_bf16_direct(lp + "post_per_layer_input_norm.weight", lo[l].post_ple_ln, static_cast<size_t>(H) * 2);

            auto bf_at = [&](size_t off) { return reinterpret_cast<__nv_bfloat16*>(d_weight_arena_ + off); };
            layers_[l].input_ln     = bf_at(lo[l].input_ln);
            layers_[l].q_norm       = bf_at(lo[l].q_norm);
            layers_[l].k_norm       = shared ? nullptr : bf_at(lo[l].k_norm);
            layers_[l].post_attn_ln = bf_at(lo[l].post_attn_ln);
            layers_[l].pre_ff_ln    = bf_at(lo[l].pre_ff_ln);
            layers_[l].post_ff_ln   = bf_at(lo[l].post_ff_ln);
            layers_[l].post_ple_ln  = bf_at(lo[l].post_ple_ln);

            uint16_t sc_bits = 0x3F80;
            if (weights.contains(lp + "layer_scalar")) {
                weights.read_into_host(lp + "layer_scalar", &sc_bits, 2);
            }
            layers_[l].layer_scalar_bf16 = __ushort_as_bfloat16(sc_bits);

            {
                const size_t q_b  = static_cast<size_t>(HQ) * D * H * 2;
                const size_t kv_b = static_cast<size_t>(HKV) * D * H * 2;
                const auto& vq = st.require(lp + "self_attn.q_proj.weight");
                uint8_t* dst_stage = (dt_qkv == 0) ? (d_weight_arena_ + lo[l].qkv_w)
                                                   : reinterpret_cast<uint8_t*>(d_stage);
                G4_CUDA_CHECK(cudaMemcpyAsync(dst_stage, vq.data, q_b, cudaMemcpyHostToDevice, stream_));
                if (!shared) {
                    const auto& vk = st.require(lp + "self_attn.k_proj.weight");
                    const auto& vv = st.require(lp + "self_attn.v_proj.weight");
                    G4_CUDA_CHECK(cudaMemcpyAsync(dst_stage + q_b, vk.data, kv_b, cudaMemcpyHostToDevice, stream_));
                    G4_CUDA_CHECK(cudaMemcpyAsync(dst_stage + q_b + kv_b, vv.data, kv_b, cudaMemcpyHostToDevice, stream_));
                }
                layers_[l].qkv_or_q_proj.w  = d_weight_arena_ + lo[l].qkv_w;
                layers_[l].qkv_or_q_proj.sf = (dt_qkv > 0) ? (d_weight_arena_ + lo[l].qkv_sf) : nullptr;
                layers_[l].qkv_or_q_proj.dt = dt_qkv;
                layers_[l].qkv_or_q_proj.gs = (dt_qkv == 0) ? 1.0f : quantize_weight_on_gpu(
                    d_stage, d_weight_arena_ + lo[l].qkv_w, layers_[l].qkv_or_q_proj.sf,
                    dt_qkv, qkv_n, H, d_amax_u32);
            }

            layers_[l].o_proj = load_qmat_single(
                lp + "self_attn.o_proj.weight", dt_o, H, HQ * D, lo[l].o_w, lo[l].o_sf);

            {
                const size_t half_b = static_cast<size_t>(I) * H * 2;
                const auto& vg = st.require(lp + "mlp.gate_proj.weight");
                const auto& vu = st.require(lp + "mlp.up_proj.weight");
                uint8_t* dst_stage = (dt_mlp == 0) ? (d_weight_arena_ + lo[l].gu_w)
                                                   : reinterpret_cast<uint8_t*>(d_stage);
                if (dt_mlp == 3 && fused_geglu_) {
                    // Stage 6C: 32-row interleaved [gate 0..31, up 0..31, ...] for zero-SHFL register GEGLU!
                    std::vector<uint8_t> h_inter(2 * half_b);
                    const size_t blk32_b = 32ull * H * 2;
                    const uint8_t* gp = reinterpret_cast<const uint8_t*>(vg.data);
                    const uint8_t* up = reinterpret_cast<const uint8_t*>(vu.data);
                    for (int blk = 0; blk < I / 32; ++blk) {
                        std::memcpy(h_inter.data() + static_cast<size_t>(2 * blk + 0) * blk32_b, gp + static_cast<size_t>(blk) * blk32_b, blk32_b);
                        std::memcpy(h_inter.data() + static_cast<size_t>(2 * blk + 1) * blk32_b, up + static_cast<size_t>(blk) * blk32_b, blk32_b);
                    }
                    G4_CUDA_CHECK(cudaMemcpy(dst_stage, h_inter.data(), 2 * half_b, cudaMemcpyHostToDevice));
                } else {
                    G4_CUDA_CHECK(cudaMemcpyAsync(dst_stage, vg.data, half_b, cudaMemcpyHostToDevice, stream_));
                    G4_CUDA_CHECK(cudaMemcpyAsync(dst_stage + half_b, vu.data, half_b, cudaMemcpyHostToDevice, stream_));
                }
                layers_[l].gate_up_proj.w  = d_weight_arena_ + lo[l].gu_w;
                layers_[l].gate_up_proj.sf = (dt_mlp > 0) ? (d_weight_arena_ + lo[l].gu_sf) : nullptr;
                layers_[l].gate_up_proj.dt = dt_mlp;
                layers_[l].gate_up_proj.gs = (dt_mlp == 0) ? 1.0f : quantize_weight_on_gpu(
                    d_stage, d_weight_arena_ + lo[l].gu_w, layers_[l].gate_up_proj.sf,
                    dt_mlp, 2 * I, H, d_amax_u32);
            }

            layers_[l].down_proj = load_qmat_single(
                lp + "mlp.down_proj.weight", dt_mlp, H, I, lo[l].dn_w, lo[l].dn_sf);
            layers_[l].ple_gate_proj = load_qmat_single(
                lp + "per_layer_input_gate.weight", dt_ple, PLE, H, lo[l].pg_w, lo[l].pg_sf);
            layers_[l].ple_proj = load_qmat_single(
                lp + "per_layer_projection.weight", dt_ple, H, PLE, lo[l].pp_w, lo[l].pp_sf);
        }

        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(d_stage);
        cudaFree(d_amax_u32);
    }

    void build_rope_tables() {
        const int half_s = cfg_.head_dim / 2;
        const int half_f = cfg_.global_head_dim / 2;
        std::vector<__nv_bfloat16> cs_s(static_cast<size_t>(max_seq_len_) * half_s);
        std::vector<__nv_bfloat16> sn_s(static_cast<size_t>(max_seq_len_) * half_s);
        std::vector<__nv_bfloat16> cs_f(static_cast<size_t>(max_seq_len_) * half_f);
        std::vector<__nv_bfloat16> sn_f(static_cast<size_t>(max_seq_len_) * half_f);

        std::vector<double> inv_s(half_s);
        for (int j = 0; j < half_s; ++j) {
            inv_s[j] = 1.0 / std::pow(static_cast<double>(cfg_.sliding_rope_theta),
                                      static_cast<double>(2 * j) / static_cast<double>(cfg_.head_dim));
        }
        const int rope_angles = static_cast<int>(cfg_.full_partial_rotary_factor * cfg_.global_head_dim / 2);
        std::vector<double> inv_f(half_f, 0.0);
        for (int j = 0; j < rope_angles; ++j) {
            inv_f[j] = 1.0 / std::pow(static_cast<double>(cfg_.full_rope_theta),
                                      static_cast<double>(2 * j) / static_cast<double>(cfg_.global_head_dim));
        }

        for (int pos = 0; pos < max_seq_len_; ++pos) {
            for (int j = 0; j < half_s; ++j) {
                double ang = static_cast<double>(pos) * inv_s[j];
                cs_s[static_cast<size_t>(pos) * half_s + j] = __float2bfloat16(static_cast<float>(std::cos(ang)));
                sn_s[static_cast<size_t>(pos) * half_s + j] = __float2bfloat16(static_cast<float>(std::sin(ang)));
            }
            for (int j = 0; j < half_f; ++j) {
                double ang = static_cast<double>(pos) * inv_f[j];
                cs_f[static_cast<size_t>(pos) * half_f + j] = __float2bfloat16(static_cast<float>(std::cos(ang)));
                sn_f[static_cast<size_t>(pos) * half_f + j] = __float2bfloat16(static_cast<float>(std::sin(ang)));
            }
        }

        G4_CUDA_CHECK(cudaMalloc(&d_cos_slide_, cs_s.size() * 2));
        G4_CUDA_CHECK(cudaMalloc(&d_sin_slide_, sn_s.size() * 2));
        G4_CUDA_CHECK(cudaMalloc(&d_cos_full_,  cs_f.size() * 2));
        G4_CUDA_CHECK(cudaMalloc(&d_sin_full_,  sn_f.size() * 2));
        G4_CUDA_CHECK(cudaMemcpy(d_cos_slide_, cs_s.data(), cs_s.size() * 2, cudaMemcpyHostToDevice));
        G4_CUDA_CHECK(cudaMemcpy(d_sin_slide_, sn_s.data(), sn_s.size() * 2, cudaMemcpyHostToDevice));
        G4_CUDA_CHECK(cudaMemcpy(d_cos_full_,  cs_f.data(), cs_f.size() * 2, cudaMemcpyHostToDevice));
        G4_CUDA_CHECK(cudaMemcpy(d_sin_full_,  sn_f.data(), sn_f.size() * 2, cudaMemcpyHostToDevice));
    }

    void allocate_scratch_and_kv(const anon::RuntimeConfig& rt_cfg) {
        const int H = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int L = cfg_.num_hidden_layers;
        const int PLE = cfg_.ple_dim;
        const int HQ = cfg_.num_attention_heads;
        const int HKV = cfg_.num_key_value_heads;
        const int D_max = std::max(cfg_.head_dim, cfg_.global_head_dim);
        const int Mp = max_tokens_pad_;
        const int Bp = max_batch_pad_;

        lt_ws_bytes_ = 64ull * 1024 * 1024;
        G4_CUDA_CHECK(cudaMalloc(&d_lt_ws_, lt_ws_bytes_));

        size_t off = 0;
        auto sub = [&](size_t bytes) -> size_t {
            size_t r = off;
            off = align256(off + bytes);
            return r;
        };

        // Pack hot activations first so optional L2 persistence covers d_x_ / d_norm_
        size_t o_x        = sub(static_cast<size_t>(Mp) * H * 2);
        size_t o_norm     = sub(static_cast<size_t>(Mp) * H * 2);
        size_t o_act_q    = sub(static_cast<size_t>(Mp) * I);
        size_t o_act_q_in = sub(static_cast<size_t>(Mp) * H);
        size_t o_ple_gate = sub(static_cast<size_t>(Mp) * PLE * 2);
        // Stage 6A: d_ple_tok_ ELIMINATED (saves 168 MiB VRAM + 336 MiB HBM/chunk!);
        //           d_ple_fin_ is FP8_E4M3 when quant_mode_>0 (saves 84 MiB VRAM + 168 MiB HBM/chunk!)
        size_t o_ple_proj = sub(static_cast<size_t>(Mp) * L * PLE * 2);
        size_t ple_fin_eb = (quant_mode_ == 0) ? 2ull : 1ull;
        size_t o_ple_fin  = sub(static_cast<size_t>(L) * Mp * PLE * ple_fin_eb);
        const int qkv_rows = (qkv_tile_ > 0) ? std::min(Mp, qkv_tile_) : Mp;
        size_t o_qkv      = sub(static_cast<size_t>(qkv_rows) * (HQ + 2 * HKV) * D_max * 2);
        size_t o_q        = sub(static_cast<size_t>(Mp) * HQ * D_max * 2);
        size_t o_attn_out = sub(static_cast<size_t>(Mp) * HQ * D_max * 2);
        // L2-Resident Micro-Tiled d_gu_: 0 bytes when Stage 6C CUTLASS Fused GEGLU handles all 42 layers!
        const bool all_mlp_fused = fused_geglu_ && (quant_mode_ >= 3);
        const int gu_rows = (quant_mode_ == 0) ? Mp : (all_mlp_fused ? 0 : std::min(Mp, mlp_tile_));
        size_t o_gu       = sub(static_cast<size_t>(gu_rows) * 2 * I * 2);
        size_t o_mlp_mid  = (quant_mode_ == 0) ? sub(static_cast<size_t>(Mp) * I * 2) : 0;

        size_t sf_mx_b    = g4_sf_swizzled_bytes(Mp, I, 32);
        size_t sf_fp4_b   = g4_sf_swizzled_bytes(Mp, I, 16);
        size_t sf_in_b    = g4_sf_swizzled_bytes(Mp, H, 16);
        size_t o_sf_mx    = sub(sf_mx_b);
        size_t o_sf_fp4   = sub(sf_fp4_b);
        size_t o_sf_in    = sub(sf_in_b);

        size_t o_lm_in    = sub(static_cast<size_t>(Bp) * H * 2);
        size_t o_lm_chunk = sub(static_cast<size_t>(Bp) * lm_chunk_v_ * 2);
        size_t o_best_val = sub(static_cast<size_t>(Bp) * 4);
        size_t o_best_id  = sub(static_cast<size_t>(Bp) * 4);
        size_t o_casc_m   = sub(static_cast<size_t>(Mp) * HQ * 4);
        size_t o_casc_l   = sub(static_cast<size_t>(Mp) * HQ * 4);
        // Stage 6F-1 + 6G-1: Contiguous pre-zeroed 42-layer sync pools for FusedDown256 & FusedOProj256
        down_ss_stride_    = static_cast<size_t>(Mp);
        down_done_stride_  = static_cast<size_t>(Mp >> 8);
        down_sync_bytes_   = align256(static_cast<size_t>(L) * down_ss_stride_ * 4)
                           + align256(static_cast<size_t>(L) * down_done_stride_ * 4);
        oproj_sync_bytes_  = align256(static_cast<size_t>(L) * down_ss_stride_ * 4) * 2
                           + align256(static_cast<size_t>(L) * down_done_stride_ * 4);
        size_t o_down_ss    = sub(static_cast<size_t>(L) * down_ss_stride_ * 4);
        size_t o_down_done  = sub(static_cast<size_t>(L) * down_done_stride_ * 4);
        size_t o_oproj_ss1  = sub(static_cast<size_t>(L) * down_ss_stride_ * 4);
        size_t o_oproj_ss2  = sub(static_cast<size_t>(L) * down_ss_stride_ * 4);
        size_t o_oproj_done = sub(static_cast<size_t>(L) * down_done_stride_ * 4);
        // Stage 6G-2: L2-Hot Flat FP8 Shared-Prefix KV buffers (slide=2 MiB each, full=4 MiB each -> 12 MiB total!)
        const size_t casc_slide_b = static_cast<size_t>(HKV) * kG4MaxCascadePages * 16 * cfg_.head_dim;
        const size_t casc_full_b  = static_cast<size_t>(HKV) * kG4MaxCascadePages * 16 * cfg_.global_head_dim;
        size_t o_ck_slide = sub(casc_slide_b);
        size_t o_cv_slide = sub(casc_slide_b);
        size_t o_ck_full  = sub(casc_full_b);
        size_t o_cv_full  = sub(casc_full_b);

        G4_CUDA_CHECK(cudaMalloc(&d_scratch_, off));
        G4_CUDA_CHECK(cudaMemset(d_scratch_, 0, off));
        G4_CUDA_CHECK(cudaMemset(d_scratch_ + o_sf_mx, 127, sf_mx_b));
        G4_CUDA_CHECK(cudaMemset(d_scratch_ + o_sf_in, 127, sf_in_b));

        if (l2_pin_) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, device_id_) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
                size_t want_pin = std::min<size_t>(static_cast<size_t>(prop.persistingL2CacheMaxSize), 48ull << 20);
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want_pin) == cudaSuccess) {
                    cudaStreamAttrValue attr{};
                    attr.accessPolicyWindow.base_ptr  = d_scratch_;
                    attr.accessPolicyWindow.num_bytes = std::min<size_t>(want_pin, off);
                    attr.accessPolicyWindow.hitRatio  = 1.0f;
                    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
                    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
                    cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
                }
            }
        }

        auto sptr = [&](size_t b) { return reinterpret_cast<__nv_bfloat16*>(d_scratch_ + b); };
        d_x_          = sptr(o_x);
        d_norm_       = sptr(o_norm);
        d_ple_proj_   = sptr(o_ple_proj);
        d_ple_fin_    = sptr(o_ple_fin);
        d_ple_fin_fp8_= reinterpret_cast<__nv_fp8_e4m3*>(d_scratch_ + o_ple_fin);
        d_qkv_        = sptr(o_qkv);
        d_q_          = sptr(o_q);
        d_attn_out_   = sptr(o_attn_out);
        d_gu_         = sptr(o_gu);
        d_mlp_mid_    = (quant_mode_ == 0) ? sptr(o_mlp_mid) : nullptr;
        d_ple_gate_   = sptr(o_ple_gate);
        d_act_q_      = d_scratch_ + o_act_q;
        d_act_q_in_   = d_scratch_ + o_act_q_in;
        d_act_sf_mx_  = d_scratch_ + o_sf_mx;
        d_act_sf_fp4_ = d_scratch_ + o_sf_fp4;
        d_act_sf_in_  = d_scratch_ + o_sf_in;
        d_lm_in_      = sptr(o_lm_in);
        d_lm_chunk_   = sptr(o_lm_chunk);
        d_best_val_   = reinterpret_cast<float*>(d_scratch_ + o_best_val);
        d_best_id_    = reinterpret_cast<int32_t*>(d_scratch_ + o_best_id);
        d_casc_m_     = reinterpret_cast<float*>(d_scratch_ + o_casc_m);
        d_casc_l_     = reinterpret_cast<float*>(d_scratch_ + o_casc_l);
        d_down_ss_     = reinterpret_cast<float*>(d_scratch_ + o_down_ss);
        d_down_done_   = reinterpret_cast<int32_t*>(d_scratch_ + o_down_done);
        d_oproj_ss1_   = reinterpret_cast<float*>(d_scratch_ + o_oproj_ss1);
        d_oproj_ss2_   = reinterpret_cast<float*>(d_scratch_ + o_oproj_ss2);
        d_oproj_done_  = reinterpret_cast<int32_t*>(d_scratch_ + o_oproj_done);
        d_casc_k_slide_= reinterpret_cast<__nv_fp8_e4m3*>(d_scratch_ + o_ck_slide);
        d_casc_v_slide_= reinterpret_cast<__nv_fp8_e4m3*>(d_scratch_ + o_cv_slide);
        d_casc_k_full_ = reinterpret_cast<__nv_fp8_e4m3*>(d_scratch_ + o_ck_full);
        d_casc_v_full_ = reinterpret_cast<__nv_fp8_e4m3*>(d_scratch_ + o_cv_full);

        // Prefill Metadata (Device + Pinned Host)
        max_kv_indices_ = static_cast<size_t>(Bp) * ((max_seq_len_ + page_size_ - 1) / page_size_ + 2) + 2048;
        auto alloc_pair = [](int32_t*& d, int32_t*& h, size_t n) {
            G4_CUDA_CHECK(cudaMalloc(&d, n * sizeof(int32_t)));
            G4_CUDA_CHECK(cudaMallocHost(&h, n * sizeof(int32_t)));
            G4_CUDA_CHECK(cudaMemset(d, 0, n * sizeof(int32_t)));
            std::memset(h, 0, n * sizeof(int32_t));
        };
        alloc_pair(d_tok_ids_,     h_tok_ids_,     static_cast<size_t>(Mp));
        alloc_pair(d_tok_pos_,     h_tok_pos_,     static_cast<size_t>(Mp));
        alloc_pair(d_tok_pid_,     h_tok_pid_,     static_cast<size_t>(Mp));
        alloc_pair(d_tok_poff_,    h_tok_poff_,    static_cast<size_t>(Mp));
        alloc_pair(d_last_rows_,   h_last_rows_,   static_cast<size_t>(Bp));
        alloc_pair(d_qo_indptr_,   h_qo_indptr_,   static_cast<size_t>(Bp + 2));
        alloc_pair(d_kv_indptr_,   h_kv_indptr_,   static_cast<size_t>(Bp + 2));
        alloc_pair(d_kv_last_len_, h_kv_last_len_, static_cast<size_t>(Bp + 2));
        alloc_pair(d_kv_indices_,  h_kv_indices_,  max_kv_indices_);
        alloc_pair(d_tile_req_id_, h_tile_req_id_, static_cast<size_t>(Mp + Bp + 16));
        alloc_pair(d_tile_q_off_,  h_tile_q_off_,  static_cast<size_t>(Mp + Bp + 16));
        alloc_pair(d_pref_casc_,   h_pref_casc_,   kG4DecCascStride);
        G4_CUDA_CHECK(cudaMallocHost(&h_best_id_,  static_cast<size_t>(Bp) * sizeof(int32_t)));

        pref_meta_ptrs_ = {d_tok_ids_, d_tok_pos_, d_tok_pid_, d_tok_poff_,
                           d_qo_indptr_, d_kv_indptr_, d_kv_indices_, d_kv_last_len_,
                           d_pref_casc_, d_pref_casc_ + 1};

        // Contiguous 1-shot Decode Metadata buffer + Cascade header + Invariant d_dec_qo_indptr_
        dec_meta_stride_ = static_cast<size_t>(align_up_i(Bp + 4, 32));
        size_t dec_ints = 6 * dec_meta_stride_ + kG4DecCascStride + max_kv_indices_;
        alloc_pair(d_dec_meta_, h_dec_meta_, dec_ints);

        std::vector<int32_t> h_dec_qo(static_cast<size_t>(Bp + 1));
        std::iota(h_dec_qo.begin(), h_dec_qo.end(), 0);
        G4_CUDA_CHECK(cudaMalloc(&d_dec_qo_indptr_, (Bp + 1) * sizeof(int32_t)));
        G4_CUDA_CHECK(cudaMemcpy(d_dec_qo_indptr_, h_dec_qo.data(), (Bp + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

        dec_meta_ptrs_.tok_ids      = d_dec_meta_ + 0 * dec_meta_stride_;
        dec_meta_ptrs_.tok_pos      = d_dec_meta_ + 1 * dec_meta_stride_;
        dec_meta_ptrs_.tok_pid      = d_dec_meta_ + 2 * dec_meta_stride_;
        dec_meta_ptrs_.tok_poff     = d_dec_meta_ + 3 * dec_meta_stride_;
        dec_meta_ptrs_.kv_indptr    = d_dec_meta_ + 4 * dec_meta_stride_;
        dec_meta_ptrs_.kv_last_len  = d_dec_meta_ + 5 * dec_meta_stride_;
        dec_meta_ptrs_.p_shared     = d_dec_meta_ + 6 * dec_meta_stride_;
        dec_meta_ptrs_.shared_pages = d_dec_meta_ + 6 * dec_meta_stride_ + 1;
        dec_meta_ptrs_.kv_indices   = d_dec_meta_ + 6 * dec_meta_stride_ + kG4DecCascStride;
        dec_meta_ptrs_.qo_indptr    = d_dec_qo_indptr_;

        // Auto-size per-layer Paged KV Cache (BF16=2B, FP8=1B, NVFP4=0.5625B/elem [18*D/page]) + 1 sentinel dummy page!
        size_t free_b = 0, total_b = 0;
        G4_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t kv_elem_b = fp8_kv_ ? 1ull : 2ull;
        const size_t slide_layer_page_bytes = nvfp4_kv_
            ? (static_cast<size_t>(HKV) * 9 * cfg_.head_dim)
            : (static_cast<size_t>(page_size_) * HKV * cfg_.head_dim * kv_elem_b);
        const size_t full_layer_page_bytes  = nvfp4_kv_
            ? (static_cast<size_t>(HKV) * 9 * cfg_.global_head_dim)
            : (static_cast<size_t>(page_size_) * HKV * cfg_.global_head_dim * kv_elem_b);
        const size_t bytes_per_page =
            static_cast<size_t>(cfg_.num_slide_kv_layers) * 2 * slide_layer_page_bytes +
            static_cast<size_t>(cfg_.num_full_kv_layers)  * 2 * full_layer_page_bytes;

        double frac = std::clamp(static_cast<double>(rt_cfg.kv_mem_fraction), 0.10, 0.92);
        size_t reserve = 1664ull << 20;
        size_t usable = (free_b > reserve) ? static_cast<size_t>((free_b - reserve) * frac) : (free_b / 2);
        int max_pages = static_cast<int>(usable / bytes_per_page) - 1;
        if (max_pages < 64) {
            throw std::runtime_error("[gemma4_e4b] Insufficient VRAM for KV cache!");
        }
        num_kv_pages_ = max_pages;
        dummy_page_ = num_kv_pages_; // Dedicated sentinel page beyond framework-managed [0..num_kv_pages_-1]

        const size_t n_alloc = static_cast<size_t>(num_kv_pages_ + 1);
        const size_t slide_one_pool_bytes = n_alloc * slide_layer_page_bytes;
        const size_t full_one_pool_bytes  = n_alloc * full_layer_page_bytes;
        const size_t slide_total_b = static_cast<size_t>(cfg_.num_slide_kv_layers) * 2 * slide_one_pool_bytes;
        const size_t full_total_b  = static_cast<size_t>(cfg_.num_full_kv_layers)  * 2 * full_one_pool_bytes;

        G4_CUDA_CHECK(cudaMalloc(&d_kv_slide_arena_, slide_total_b));
        G4_CUDA_CHECK(cudaMalloc(&d_kv_full_arena_,  full_total_b));
        // Zero sentinel dummy page in every KV pool so dummy graph rows never read NaN
        d_k_slide_.resize(cfg_.num_slide_kv_layers);
        d_v_slide_.resize(cfg_.num_slide_kv_layers);
        for (int i = 0; i < cfg_.num_slide_kv_layers; ++i) {
            d_k_slide_[i] = d_kv_slide_arena_ + static_cast<size_t>(2 * i + 0) * slide_one_pool_bytes;
            d_v_slide_[i] = d_kv_slide_arena_ + static_cast<size_t>(2 * i + 1) * slide_one_pool_bytes;
            G4_CUDA_CHECK(cudaMemsetAsync(d_k_slide_[i] + static_cast<size_t>(dummy_page_) * slide_layer_page_bytes,
                                          0, slide_layer_page_bytes, stream_));
            G4_CUDA_CHECK(cudaMemsetAsync(d_v_slide_[i] + static_cast<size_t>(dummy_page_) * slide_layer_page_bytes,
                                          0, slide_layer_page_bytes, stream_));
        }
        d_k_full_.resize(cfg_.num_full_kv_layers);
        d_v_full_.resize(cfg_.num_full_kv_layers);
        for (int i = 0; i < cfg_.num_full_kv_layers; ++i) {
            d_k_full_[i] = d_kv_full_arena_ + static_cast<size_t>(2 * i + 0) * full_one_pool_bytes;
            d_v_full_[i] = d_kv_full_arena_ + static_cast<size_t>(2 * i + 1) * full_one_pool_bytes;
            G4_CUDA_CHECK(cudaMemsetAsync(d_k_full_[i] + static_cast<size_t>(dummy_page_) * full_layer_page_bytes,
                                          0, full_layer_page_bytes, stream_));
            G4_CUDA_CHECK(cudaMemsetAsync(d_v_full_[i] + static_cast<size_t>(dummy_page_) * full_layer_page_bytes,
                                          0, full_layer_page_bytes, stream_));
        }
        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    uint8_t* act_sf_for(int dt) const { return (dt == 3) ? d_act_sf_fp4_ : d_act_sf_mx_; }

    void autotune_for_m(int M) {
        const int H = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int L = cfg_.num_hidden_layers;
        const int PLE = cfg_.ple_dim;
        const int HQ = cfg_.num_attention_heads;
        const int HKV = cfg_.num_key_value_heads;

        auto tune_qm = [&](int N, int K, const QMatrix& qm, __nv_bfloat16* Y) {
            const void* X = (qm.dt == 0) ? static_cast<const void*>(d_norm_) : static_cast<const void*>(d_act_q_);
            const void* sfX = (qm.dt > 0) ? static_cast<const void*>(act_sf_for(qm.dt)) : nullptr;
            lt_cache_.get_plan(M, N, K, qm.dt, qm.w, X, Y, qm.sf, sfX, stream_, autotune_);
        };

        tune_qm(L * PLE, H, w_ple_mproj_, d_ple_proj_);

        uint32_t seen_qkv = 0, seen_o = 0, seen_mlp = 0;
        bool tuned_ple = false;
        for (int l = 0; l < L; ++l) {
            const auto& lw = layers_[l];
            const int D = cfg_.layer_head_dim[l];
            const bool shared = cfg_.is_kv_shared[l];
            const int qkv_n = (shared ? HQ : (HQ + 2 * HKV)) * D;
            uint32_t qkey = (cfg_.is_sliding[l] ? 0u : 2u) | (shared ? 1u : 0u) | (static_cast<uint32_t>(lw.qkv_or_q_proj.dt) << 2);
            if (!(seen_qkv & (1u << qkey))) {
                seen_qkv |= (1u << qkey);
                if (qkv_tile_ == 0 || M <= qkv_tile_) {
                    tune_qm(qkv_n, H, lw.qkv_or_q_proj, d_qkv_);
                }
            }
            uint32_t okey = ((cfg_.is_sliding[l] ? 0u : 1u) << 2) | static_cast<uint32_t>(lw.o_proj.dt);
            if (!(seen_o & (1u << okey))) {
                seen_o |= (1u << okey);
                tune_qm(H, HQ * D, lw.o_proj, d_norm_);
            }
            if (!(seen_mlp & (1u << lw.gate_up_proj.dt))) {
                seen_mlp |= (1u << lw.gate_up_proj.dt);
                if (!(fused_geglu_ && lw.gate_up_proj.dt == 3)) {
                    if (quant_mode_ == 0 || M <= mlp_tile_) {
                        tune_qm(2 * I, H, lw.gate_up_proj, d_gu_);
                    }
                }
                tune_qm(H, I, lw.down_proj, d_norm_);
            }
            if (!tuned_ple) {
                tuned_ple = true;
                tune_qm(PLE, H, lw.ple_gate_proj, d_ple_gate_);
                tune_qm(H, PLE, lw.ple_proj, d_norm_);
            }
        }
    }

    void autotune_lm_for_b(int B) {
        const int H = cfg_.hidden_size;
        const int dt = w_lm_head_.dt;
        const void* X = (dt == 0) ? static_cast<const void*>(d_lm_in_) : static_cast<const void*>(d_act_q_);
        const void* sfX = (dt > 0) ? static_cast<const void*>(act_sf_for(dt)) : nullptr;
        lt_cache_.get_plan(B, lm_chunk_v_, H, dt, w_lm_head_.w, X, d_lm_chunk_, w_lm_head_.sf, sfX, stream_, autotune_);
    }

    StaticDecodeBucket& get_or_build_static_decode_bucket(int B_cap) {
        auto it = decode_buckets_map_.find(B_cap);
        if (it != decode_buckets_map_.end()) return *it->second;

        // Ensure ALL GEMM plans for M=B_cap are cached BEFORE cudaStreamBeginCapture!
        autotune_for_m(B_cap);
        autotune_lm_for_b(B_cap);

        auto sb = std::make_unique<StaticDecodeBucket>();
        sb->B_cap = B_cap;
        if (!fp8_attn_decode_) {
            sb->ws_slide.init(0, 256ull << 10);
            sb->ws_full.init(0, 256ull << 10);

            const int max_pages_per_seq = (max_seq_len_ + page_size_ - 1) / page_size_ + 2;
            std::vector<int32_t> syn_qo(static_cast<size_t>(B_cap + 1));
            std::vector<int32_t> syn_kv(static_cast<size_t>(B_cap + 1));
            for (int i = 0; i <= B_cap; ++i) {
                syn_qo[i] = i;
                syn_kv[i] = i * max_pages_per_seq;
            }
            const int kv_bytes = fp8_kv_ ? 1 : 2;
            sb->plan_slide = fi_plan_gemma4(
                sb->ws_slide, syn_qo.data(), syn_kv.data(), B_cap, B_cap,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                page_size_, cfg_.sliding_window - 1, /*enable_cuda_graph=*/true, /*uniform_q_len=*/1,
                kv_bytes, stream_, /*disable_split_kv=*/true);
            sb->plan_full = fi_plan_gemma4(
                sb->ws_full, syn_qo.data(), syn_kv.data(), B_cap, B_cap,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.global_head_dim,
                page_size_, -1, /*enable_cuda_graph=*/true, /*uniform_q_len=*/1,
                kv_bytes, stream_, /*disable_split_kv=*/true);
        }
        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));

        G4_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        forward_layers(B_cap, sb->ws_slide, sb->plan_slide, sb->ws_full, sb->plan_full,
                       dec_meta_ptrs_, /*is_decode=*/true, /*prefill_num_tiles=*/0, /*do_dump=*/false, nullptr);
        launch_final_norm_and_lm_head(B_cap, nullptr, "", "");
        G4_CUDA_CHECK(cudaStreamEndCapture(stream_, &sb->graph));
        G4_CUDA_CHECK(cudaGraphInstantiate(&sb->exec, sb->graph, nullptr, nullptr, 0));

        StaticDecodeBucket* raw = sb.get();
        decode_buckets_map_.emplace(B_cap, std::move(sb));
        return *raw;
    }

    int build_and_upload_prefill_tiles(int B_items) {
        int nt = 0;
        for (int r = 0; r < B_items; ++r) {
            const int ql = h_qo_indptr_[r + 1] - h_qo_indptr_[r];
            for (int q = 0; q < ql; q += 16) {
                h_tile_req_id_[nt] = r;
                h_tile_q_off_[nt]  = q;
                ++nt;
            }
        }
        if (nt > 0) {
            G4_CUDA_CHECK(cudaMemcpyAsync(d_tile_req_id_, h_tile_req_id_, nt * 4, cudaMemcpyHostToDevice, stream_));
            G4_CUDA_CHECK(cudaMemcpyAsync(d_tile_q_off_,  h_tile_q_off_,  nt * 4, cudaMemcpyHostToDevice, stream_));
        }
        return nt;
    }

    void upload_prefill_meta(int T, int B_seq, int num_kv_idx) {
        G4_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_,     h_tok_ids_,     T * 4,           cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_tok_pos_,     h_tok_pos_,     T * 4,           cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_tok_pid_,     h_tok_pid_,     T * 4,           cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_tok_poff_,    h_tok_poff_,    T * 4,           cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_,   h_qo_indptr_,   (B_seq + 1) * 4, cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr_,   h_kv_indptr_,   (B_seq + 1) * 4, cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len_, h_kv_last_len_, B_seq * 4,       cudaMemcpyHostToDevice, stream_));
        G4_CUDA_CHECK(cudaMemcpyAsync(d_last_rows_,   h_last_rows_,   B_seq * 4,       cudaMemcpyHostToDevice, stream_));
        if (num_kv_idx > 0) {
            if (static_cast<size_t>(num_kv_idx) > max_kv_indices_) {
                throw std::runtime_error("[gemma4_e4b] kv_indices exceeds preallocated capacity");
            }
            G4_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices_, h_kv_indices_, num_kv_idx * 4, cudaMemcpyHostToDevice, stream_));
        }
    }

    struct StageTimers {
        double embed_ple = 0, qkv_gemm = 0, qkv_rope = 0, attn = 0, o_proj = 0;
        double mlp_gemm = 0, mlp_act_norm = 0, ple_block = 0, lm_head = 0;
        double attn_spfx = 0, attn_ssuf = 0, attn_fpfx = 0, attn_fsuf = 0;
    };

    double sync_ms() const {
        G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static void print_stage_summary(const char* kind, int T, int B, const StageTimers& s) {
        double tot = s.embed_ple + s.qkv_gemm + s.qkv_rope + s.attn + s.o_proj +
                     s.mlp_gemm + s.mlp_act_norm + s.ple_block + s.lm_head;
        if (tot <= 0.0) return;
        std::fprintf(stderr,
            "[PROFILE %s T=%d B=%d | total=%.2f ms]\n"
            "  Embed+PLE_init : %6.2f ms (%4.1f%%)\n"
            "  QKV_GEMM       : %6.2f ms (%4.1f%%)\n"
            "  QKV_Norm_RoPE  : %6.2f ms (%4.1f%%)\n"
            "  Paged_Attn     : %6.2f ms (%4.1f%%)  [SlidePfx=%.2f, SlideSuf=%.2f, FullPfx=%.2f, FullSuf=%.2f]\n"
            "  O_Proj+Fuse    : %6.2f ms (%4.1f%%)\n"
            "  MLP_GEMM       : %6.2f ms (%4.1f%%)\n"
            "  MLP_GEGLU+Fuse : %6.2f ms (%4.1f%%)\n"
            "  PLE_Block+Scal : %6.2f ms (%4.1f%%)\n"
            "  LMHead+Argmax  : %6.2f ms (%4.1f%%)\n",
            kind, T, B, tot,
            s.embed_ple, 100.0 * s.embed_ple / tot,
            s.qkv_gemm, 100.0 * s.qkv_gemm / tot,
            s.qkv_rope, 100.0 * s.qkv_rope / tot,
            s.attn, 100.0 * s.attn / tot, s.attn_spfx, s.attn_ssuf, s.attn_fpfx, s.attn_fsuf,
            s.o_proj, 100.0 * s.o_proj / tot,
            s.mlp_gemm, 100.0 * s.mlp_gemm / tot,
            s.mlp_act_norm, 100.0 * s.mlp_act_norm / tot,
            s.ple_block, 100.0 * s.ple_block / tot,
            s.lm_head, 100.0 * s.lm_head / tot);
    }

    void forward_layers(int T,
                        FiWorkspace& ws_slide, const FiPlanHandle& plan_slide,
                        FiWorkspace& ws_full,  const FiPlanHandle& plan_full,
                        const StepMetaPtrs& meta,
                        bool is_decode,
                        int prefill_num_tiles,
                        bool do_dump, StageTimers* st = nullptr) {
        const int H = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int L = cfg_.num_hidden_layers;
        const int PLE = cfg_.ple_dim;
        const int HQ = cfg_.num_attention_heads;
        const int HKV = cfg_.num_key_value_heads;
        const int total_ple = L * PLE;
        const int M_gemm = (quant_mode_ == 0) ? T : snap_gemm_m(T);
        // Stage 6F-1 + 6G-1: One-shot ~8-14us memset of contiguous 42-layer sync pools ONLY when fused kernels trigger!
        const bool can_fused_down = fused_geglu_ && (quant_mode_ >= 3) &&
            (M_gemm >= 4096) && ((M_gemm % 256) == 0) &&
            g4_cutlass_can_fused_down_postnorm(device_id_, H);
        const bool can_fused_oproj = can_fused_down && (M_gemm >= 8192);
        if (can_fused_oproj) {
            G4_CUDA_CHECK(cudaMemsetAsync(d_down_ss_, 0, down_sync_bytes_ + oproj_sync_bytes_, stream_));
        } else if (can_fused_down) {
            G4_CUDA_CHECK(cudaMemsetAsync(d_down_ss_, 0, down_sync_bytes_, stream_));
        }

        double tp = st ? sync_ms() : 0.0;
        if (fp8_embed_) {
            k_embed_tokens_scaled_fp8<<<T, 320, 0, stream_>>>(
                meta.tok_ids, w_embed_fp8_, d_x_, T, H, cfg_.vocab_size, embed_scale_bf16_ * embed_fp8_gs_);
        } else {
            k_embed_tokens_scaled<<<T, 320, 0, stream_>>>(
                meta.tok_ids, w_embed_, d_x_, T, H, cfg_.vocab_size, embed_scale_bf16_);
        }

        if (w_ple_mproj_.dt == 0) {
            lt_cache_.gemm_tn(M_gemm, total_ple, H, 0, 1.0f, d_x_, w_ple_mproj_.w, d_ple_proj_, nullptr, nullptr, stream_);
        } else if (w_ple_mproj_.dt == 3) {
            k_bf16_to_quant_vec<2><<<M_gemm, H / 16, 0, stream_>>>(d_x_, d_act_q_, d_act_sf_fp4_, T, H, kG4Nvfp4PleMprojActGs);
            lt_cache_.gemm_tn(M_gemm, total_ple, H, 3, w_ple_mproj_.gs * kG4Nvfp4PleMprojActGs,
                              d_act_q_, w_ple_mproj_.w, d_ple_proj_, d_act_sf_fp4_, w_ple_mproj_.sf, stream_);
        } else {
            k_bf16_to_quant_vec<1><<<M_gemm, H / 16, 0, stream_>>>(d_x_, d_act_q_, d_act_sf_mx_, T, H, 1.0f);
            lt_cache_.gemm_tn(M_gemm, total_ple, H, 2, 1.0f, d_act_q_, w_ple_mproj_.w, d_ple_proj_,
                              d_act_sf_mx_, w_ple_mproj_.sf, stream_);
        }

        // Stage 6A/6B: 1-Warp Direct Fused PLE Lookup + Norm + Combine (0 SMEM, 0 sync, BF16 or FP8 PLE table!)
        dim3 grid_comb(T, L);
        if (quant_mode_ == 0) {
            k_ple_proj_norm_combine_direct<__nv_bfloat16, __nv_bfloat16><<<grid_comb, 32, 0, stream_>>>(
                meta.tok_ids, w_ple_embed_, d_ple_proj_, w_ple_pnorm_, d_ple_fin_,
                T, L, cfg_.vocab_size_ple, ple_embed_scale_bf16_,
                1.0f / std::sqrt(static_cast<float>(H)),
                1.0f / std::sqrt(2.0f),
                cfg_.rms_norm_eps);
        } else if (fp8_embed_) {
            k_ple_proj_norm_combine_direct<__nv_fp8_e4m3, __nv_fp8_e4m3><<<grid_comb, 32, 0, stream_>>>(
                meta.tok_ids, w_ple_embed_fp8_, d_ple_proj_, w_ple_pnorm_, d_ple_fin_fp8_,
                T, L, cfg_.vocab_size_ple, ple_embed_scale_bf16_ * ple_embed_fp8_gs_,
                1.0f / std::sqrt(static_cast<float>(H)),
                1.0f / std::sqrt(2.0f),
                cfg_.rms_norm_eps);
        } else {
            k_ple_proj_norm_combine_direct<__nv_fp8_e4m3, __nv_bfloat16><<<grid_comb, 32, 0, stream_>>>(
                meta.tok_ids, w_ple_embed_, d_ple_proj_, w_ple_pnorm_, d_ple_fin_fp8_,
                T, L, cfg_.vocab_size_ple, ple_embed_scale_bf16_,
                1.0f / std::sqrt(static_cast<float>(H)),
                1.0f / std::sqrt(2.0f),
                cfg_.rms_norm_eps);
        }

        if (quant_mode_ > 0) {
            if (layers_[0].qkv_or_q_proj.dt == 3) {
                k_rmsnorm_2560_to_quant<2><<<M_gemm, 160, 0, stream_>>>(
                    d_x_, layers_[0].input_ln, d_act_q_, d_act_sf_fp4_, cfg_.rms_norm_eps, kG4Nvfp4QkvActGs, T);
            } else {
                k_rmsnorm_2560_to_quant<1><<<M_gemm, 160, 0, stream_>>>(
                    d_x_, layers_[0].input_ln, d_act_q_, d_act_sf_mx_, cfg_.rms_norm_eps, 1.0f, T);
            }
        }
        if (st) { double t1 = sync_ms(); st->embed_ple += t1 - tp; tp = t1; }

        if (do_dump) {
            dump_bf16_row_as_f32(d_x_ + static_cast<size_t>(T - 1) * H, H,
                                 debug_dump_dir_ + "/" + debug_dump_tag_ + "_after_embed_last.f32", stream_);
            // On-demand single-row PLE token lookup for parity dump (zero permanent VRAM!)
            __nv_bfloat16* d_tmp_ple = nullptr;
            G4_CUDA_CHECK(cudaMalloc(&d_tmp_ple, static_cast<size_t>(total_ple) * 2));
            if (fp8_embed_) {
                k_ple_token_lookup<__nv_fp8_e4m3><<<dim3((total_ple / 8 + 255) / 256, 1), 256, 0, stream_>>>(
                    meta.tok_ids + (T - 1), w_ple_embed_fp8_, d_tmp_ple, 1, total_ple, cfg_.vocab_size_ple,
                    ple_embed_scale_bf16_ * ple_embed_fp8_gs_);
            } else {
                k_ple_token_lookup<__nv_bfloat16><<<dim3((total_ple / 8 + 255) / 256, 1), 256, 0, stream_>>>(
                    meta.tok_ids + (T - 1), w_ple_embed_, d_tmp_ple, 1, total_ple, cfg_.vocab_size_ple, ple_embed_scale_bf16_);
            }
            dump_bf16_row_as_f32(d_tmp_ple, total_ple,
                                 debug_dump_dir_ + "/" + debug_dump_tag_ + "_ple_tok_last.f32", stream_);
            cudaFree(d_tmp_ple);
            std::vector<float> ple_last(total_ple);
            for (int li = 0; li < L; ++li) {
                if (quant_mode_ == 0) {
                    std::vector<uint16_t> row(PLE);
                    G4_CUDA_CHECK(cudaMemcpyAsync(row.data(),
                                                  d_ple_fin_ + (static_cast<size_t>(li) * T + (T - 1)) * PLE,
                                                  PLE * 2, cudaMemcpyDeviceToHost, stream_));
                    G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    for (int d = 0; d < PLE; ++d) {
                        uint32_t u = static_cast<uint32_t>(row[d]) << 16;
                        std::memcpy(&ple_last[li * PLE + d], &u, 4);
                    }
                } else {
                    std::vector<__nv_fp8_e4m3> row(PLE);
                    G4_CUDA_CHECK(cudaMemcpyAsync(row.data(),
                                                  d_ple_fin_fp8_ + (static_cast<size_t>(li) * T + (T - 1)) * PLE,
                                                  PLE, cudaMemcpyDeviceToHost, stream_));
                    G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    for (int d = 0; d < PLE; ++d) ple_last[li * PLE + d] = static_cast<float>(row[d]);
                }
            }
            std::ofstream ofs(debug_dump_dir_ + "/" + debug_dump_tag_ + "_ple_comb_last.f32", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(ple_last.data()), static_cast<std::streamsize>(ple_last.size() * 4));
        }

        for (int l = 0; l < L; ++l) {
            const auto& lw = layers_[l];
            const bool sliding = cfg_.is_sliding[l];
            const bool shared  = cfg_.is_kv_shared[l];
            const int  D       = cfg_.layer_head_dim[l];
            const int  kv_idx  = cfg_.kv_slot_idx[l];
            uint8_t* k_raw = sliding ? d_k_slide_[kv_idx] : d_k_full_[kv_idx];
            uint8_t* v_raw = sliding ? d_v_slide_[kv_idx] : d_v_full_[kv_idx];
            const __nv_bfloat16* cos_t = sliding ? d_cos_slide_ : d_cos_full_;
            const __nv_bfloat16* sin_t = sliding ? d_sin_slide_ : d_sin_full_;
            const int qkv_out_dim = (shared ? HQ : (HQ + 2 * HKV)) * D;

            const bool use_sm120_attn = is_decode ? fp8_attn_decode_ : fp8_attn_prefill_;
            const bool use_casc       = is_decode ? cascade_decode_  : cascade_prefill_;
            const int  fused_o_mode   = use_sm120_attn ? ((lw.o_proj.dt == 3) ? 2 : (lw.o_proj.dt == 2) ? 1 : 0) : 0;

            auto launch_qkv_rope = [&](int rows_cur, int row_off) {
                dim3 grid_qkv(rows_cur, shared ? HQ : (HQ + 2 * HKV));
                if (nvfp4_kv_) {
                    k_qkv_norm_rope_kvwrite_nvfp4<<<grid_qkv, D / 8, 0, stream_>>>(
                        d_qkv_, lw.q_norm, lw.k_norm, cos_t, sin_t,
                        meta.tok_pos, meta.tok_pid, meta.tok_poff,
                        reinterpret_cast<__nv_fp8_e4m3*>(d_q_),
                        k_raw, v_raw,
                        rows_cur, HQ, HKV, D, shared, cfg_.rms_norm_eps, row_off);
                } else if (use_sm120_attn) {
                    k_qkv_norm_rope_kvwrite_t<__nv_fp8_e4m3, __nv_fp8_e4m3><<<grid_qkv, D / 8, 0, stream_>>>(
                        d_qkv_, lw.q_norm, lw.k_norm, cos_t, sin_t,
                        meta.tok_pos, meta.tok_pid, meta.tok_poff,
                        reinterpret_cast<__nv_fp8_e4m3*>(d_q_),
                        reinterpret_cast<__nv_fp8_e4m3*>(k_raw), reinterpret_cast<__nv_fp8_e4m3*>(v_raw),
                        rows_cur, HQ, HKV, D, page_size_, shared, cfg_.rms_norm_eps, row_off, kv_fake_fp4_);
                } else if (fp8_kv_) {
                    k_qkv_norm_rope_kvwrite_t<__nv_fp8_e4m3, __nv_bfloat16><<<grid_qkv, D / 8, 0, stream_>>>(
                        d_qkv_, lw.q_norm, lw.k_norm, cos_t, sin_t,
                        meta.tok_pos, meta.tok_pid, meta.tok_poff,
                        d_q_, reinterpret_cast<__nv_fp8_e4m3*>(k_raw), reinterpret_cast<__nv_fp8_e4m3*>(v_raw),
                        rows_cur, HQ, HKV, D, page_size_, shared, cfg_.rms_norm_eps, row_off, kv_fake_fp4_);
                } else {
                    k_qkv_norm_rope_kvwrite_t<__nv_bfloat16, __nv_bfloat16><<<grid_qkv, D / 8, 0, stream_>>>(
                        d_qkv_, lw.q_norm, lw.k_norm, cos_t, sin_t,
                        meta.tok_pos, meta.tok_pid, meta.tok_poff,
                        d_q_, reinterpret_cast<__nv_bfloat16*>(k_raw), reinterpret_cast<__nv_bfloat16*>(v_raw),
                        rows_cur, HQ, HKV, D, page_size_, shared, cfg_.rms_norm_eps, row_off, 0);
                }
            };

            const int dt_qkv = lw.qkv_or_q_proj.dt;
            const bool use_qkv_l2_tile = (quant_mode_ > 0 && qkv_tile_ > 0 && T > qkv_tile_);
            if (st) tp = sync_ms();
            if (use_qkv_l2_tile) {
                const float alpha_qkv = (dt_qkv == 3) ? (lw.qkv_or_q_proj.gs * kG4Nvfp4QkvActGs) : 1.0f;
                const size_t x_row_b  = (dt_qkv == 3) ? static_cast<size_t>(H / 2) : static_cast<size_t>(H);
                const size_t sf_t128  = static_cast<size_t>((H / ((dt_qkv == 3) ? 16 : 32)) >> 2) * 512;
                const uint8_t* sf_base = act_sf_for(dt_qkv);
                for (int r = 0; r < T; r += qkv_tile_) {
                    const int rows_rem = std::min(qkv_tile_, T - r);
                    const int m_sub = (rows_rem >= qkv_tile_) ? qkv_tile_ : snap_gemm_m(rows_rem);
                    lt_cache_.gemm_tn(m_sub, qkv_out_dim, H, dt_qkv, alpha_qkv,
                                      d_act_q_ + static_cast<size_t>(r) * x_row_b,
                                      lw.qkv_or_q_proj.w, d_qkv_,
                                      sf_base + static_cast<size_t>(r >> 7) * sf_t128,
                                      lw.qkv_or_q_proj.sf, stream_);
                    if (st) { double t1 = sync_ms(); st->qkv_gemm += t1 - tp; tp = t1; }
                    launch_qkv_rope(rows_rem, r);
                    if (st) { double t1 = sync_ms(); st->qkv_rope += t1 - tp; tp = t1; }
                }
            } else {
                if (quant_mode_ == 0) {
                    k_rmsnorm<<<T, 256, 0, stream_>>>(d_x_, lw.input_ln, d_norm_, T, H, cfg_.rms_norm_eps);
                    lt_cache_.gemm_tn(M_gemm, qkv_out_dim, H, 0, 1.0f, d_norm_, lw.qkv_or_q_proj.w, d_qkv_,
                                      nullptr, nullptr, stream_);
                } else if (dt_qkv == 3) {
                    lt_cache_.gemm_tn(M_gemm, qkv_out_dim, H, 3, lw.qkv_or_q_proj.gs * kG4Nvfp4QkvActGs,
                                      d_act_q_, lw.qkv_or_q_proj.w, d_qkv_,
                                      d_act_sf_fp4_, lw.qkv_or_q_proj.sf, stream_);
                } else {
                    lt_cache_.gemm_tn(M_gemm, qkv_out_dim, H, 2, 1.0f, d_act_q_, lw.qkv_or_q_proj.w, d_qkv_,
                                      d_act_sf_mx_, lw.qkv_or_q_proj.sf, stream_);
                }
                if (st) { double t1 = sync_ms(); st->qkv_gemm += t1 - tp; tp = t1; }
                launch_qkv_rope(T, 0);
                if (st) { double t1 = sync_ms(); st->qkv_rope += t1 - tp; tp = t1; }
            }

            if (use_sm120_attn) {
                const auto* q8 = reinterpret_cast<const __nv_fp8_e4m3*>(d_q_);
                const auto* k8 = reinterpret_cast<const __nv_fp8_e4m3*>(k_raw);
                const auto* v8 = reinterpret_cast<const __nv_fp8_e4m3*>(v_raw);
                const int32_t* p_sh_ptr = use_casc ? meta.p_shared : nullptr;

                const bool use_flat_nv4_casc = nvfp4_kv_ && use_casc && is_decode;
                const bool use_fp8_casc_o    = use_flat_nv4_casc && (fused_o_mode > 0);

                // Stage 1: Unified 2-Stage Cascade Shared-Prefix Attention (default: Decode ON, Prefill OFF)
                if (use_casc) {
                    if (use_flat_nv4_casc) {
                        // Stage 6G-2: Pre-unpack shared prefix ONCE per unique KV layer (skip all 18 KV-shared layers!)
                        // into L2-hot contiguous FP8 + dynamic BQ (32 for B>=1536, 16 for B<1536) + FP8 casc_o (-50% traffic!)
                        __nv_fp8_e4m3* ck_flat = sliding ? d_casc_k_slide_ : d_casc_k_full_;
                        __nv_fp8_e4m3* cv_flat = sliding ? d_casc_v_slide_ : d_casc_v_full_;
                        if (!shared) {
                            if (sliding) {
                                k_unpack_shared_prefix_nv4_to_fp8<256><<<dim3(64, HKV), 128, 0, stream_>>>(
                                    k_raw, v_raw, meta.p_shared, meta.shared_pages, ck_flat, cv_flat);
                            } else {
                                k_unpack_shared_prefix_nv4_to_fp8<512><<<dim3(64, HKV), 256, 0, stream_>>>(
                                    k_raw, v_raw, meta.p_shared, meta.shared_pages, ck_flat, cv_flat);
                            }
                        }
                        if (sliding) {
                            if (T >= 1536) {
                                dim3 grid_c32((T + 31) / 32, HKV);
                                if (use_fp8_casc_o) {
                                    k_g4_cascade_prefix_flat_fp8_sm120<256, 512, 32, true><<<grid_c32, 256, g4_casc_flat_smem_bytes<256, 32>(), stream_>>>(
                                        q8, ck_flat, cv_flat, meta.tok_pos, meta.p_shared, T, d_attn_out_, d_casc_m_, d_casc_l_);
                                } else {
                                    k_g4_cascade_prefix_flat_fp8_sm120<256, 512, 32, false><<<grid_c32, 256, g4_casc_flat_smem_bytes<256, 32>(), stream_>>>(
                                        q8, ck_flat, cv_flat, meta.tok_pos, meta.p_shared, T, d_attn_out_, d_casc_m_, d_casc_l_);
                                }
                            } else {
                                dim3 grid_c16((T + 15) / 16, HKV);
                                if (use_fp8_casc_o) {
                                    k_g4_cascade_prefix_flat_fp8_sm120<256, 512, 16, true><<<grid_c16, 128, g4_casc_flat_smem_bytes<256, 16>(), stream_>>>(
                                        q8, ck_flat, cv_flat, meta.tok_pos, meta.p_shared, T, d_attn_out_, d_casc_m_, d_casc_l_);
                                } else {
                                    k_g4_cascade_prefix_flat_fp8_sm120<256, 512, 16, false><<<grid_c16, 128, g4_casc_flat_smem_bytes<256, 16>(), stream_>>>(
                                        q8, ck_flat, cv_flat, meta.tok_pos, meta.p_shared, T, d_attn_out_, d_casc_m_, d_casc_l_);
                                }
                            }
                        } else {
                            dim3 grid_c16((T + 15) / 16, HKV);
                            if (use_fp8_casc_o) {
                                k_g4_cascade_prefix_flat_fp8_sm120<512, -1, 16, true><<<grid_c16, 256, g4_casc_flat_smem_bytes<512, 16>(), stream_>>>(
                                    q8, ck_flat, cv_flat, meta.tok_pos, meta.p_shared, T, d_attn_out_, d_casc_m_, d_casc_l_);
                            } else {
                                k_g4_cascade_prefix_flat_fp8_sm120<512, -1, 16, false><<<grid_c16, 256, g4_casc_flat_smem_bytes<512, 16>(), stream_>>>(
                                    q8, ck_flat, cv_flat, meta.tok_pos, meta.p_shared, T, d_attn_out_, d_casc_m_, d_casc_l_);
                            }
                        }
                    } else {
                        dim3 grid_casc((T + 15) / 16, HKV);
                        if (nvfp4_kv_) {
                            if (sliding) {
                                k_g4_cascade_prefix_fp8_sm120<256, 512, true><<<grid_casc, 128, g4_gqa4_smem_bytes<256>(), stream_>>>(
                                    q8, k_raw, v_raw, meta.tok_pos, meta.p_shared, meta.shared_pages,
                                    T, d_attn_out_, d_casc_m_, d_casc_l_);
                            } else {
                                k_g4_cascade_prefix_fp8_sm120<512, -1, true><<<grid_casc, 256, g4_gqa4_smem_bytes<512>(), stream_>>>(
                                    q8, k_raw, v_raw, meta.tok_pos, meta.p_shared, meta.shared_pages,
                                    T, d_attn_out_, d_casc_m_, d_casc_l_);
                            }
                        } else if (sliding) {
                            k_g4_cascade_prefix_fp8_sm120<256, 512, false><<<grid_casc, 128, g4_gqa4_smem_bytes<256>(), stream_>>>(
                                q8, k_raw, v_raw, meta.tok_pos, meta.p_shared, meta.shared_pages,
                                T, d_attn_out_, d_casc_m_, d_casc_l_);
                        } else {
                            k_g4_cascade_prefix_fp8_sm120<512, -1, false><<<grid_casc, 256, g4_gqa4_smem_bytes<512>(), stream_>>>(
                                q8, k_raw, v_raw, meta.tok_pos, meta.p_shared, meta.shared_pages,
                                T, d_attn_out_, d_casc_m_, d_casc_l_);
                        }
                    }
                    if (st) {
                        double t_pfx = sync_ms();
                        if (sliding) st->attn_spfx += t_pfx - tp; else st->attn_fpfx += t_pfx - tp;
                        st->attn += t_pfx - tp;
                        tp = t_pfx;
                    }
                }

                // Stage 2: Private-Suffix Attention + Register-Only Cascade Merge + Fused Epilogue
                if (is_decode) {
                    dim3 grid_dec(HKV, T);
                    if (nvfp4_kv_) {
                        auto launch_nv4_dec = [&](auto tag_fp8o) {
                            constexpr bool kFp8O = decltype(tag_fp8o)::value;
                            if (sliding) {
                                if (fused_o_mode == 2) {
                                    k_g4_paged_decode_nvfp4_sm120<256, 512, 2, kFp8O><<<grid_dec, 128, 0, stream_>>>(
                                        q8, k_raw, v_raw, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                        p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                        nullptr, d_act_q_, d_act_sf_fp4_, kG4Nvfp4OProjActGs);
                                } else if (fused_o_mode == 1) {
                                    k_g4_paged_decode_nvfp4_sm120<256, 512, 1, kFp8O><<<grid_dec, 128, 0, stream_>>>(
                                        q8, k_raw, v_raw, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                        p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                        nullptr, d_act_q_, d_act_sf_mx_, 1.0f);
                                } else {
                                    k_g4_paged_decode_nvfp4_sm120<256, 512, 0, false><<<grid_dec, 128, 0, stream_>>>(
                                        q8, k_raw, v_raw, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                        p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                        d_attn_out_, nullptr, nullptr, 1.0f);
                                }
                            } else {
                                if (fused_o_mode == 2) {
                                    k_g4_paged_decode_nvfp4_sm120<512, -1, 2, kFp8O><<<grid_dec, 128, 0, stream_>>>(
                                        q8, k_raw, v_raw, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                        p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                        nullptr, d_act_q_, d_act_sf_fp4_, kG4Nvfp4OProjActGs);
                                } else if (fused_o_mode == 1) {
                                    k_g4_paged_decode_nvfp4_sm120<512, -1, 1, kFp8O><<<grid_dec, 128, 0, stream_>>>(
                                        q8, k_raw, v_raw, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                        p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                        nullptr, d_act_q_, d_act_sf_mx_, 1.0f);
                                } else {
                                    k_g4_paged_decode_nvfp4_sm120<512, -1, 0, false><<<grid_dec, 128, 0, stream_>>>(
                                        q8, k_raw, v_raw, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                        p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                        d_attn_out_, nullptr, nullptr, 1.0f);
                                }
                            }
                        };
                        if (use_fp8_casc_o) launch_nv4_dec(std::true_type{});
                        else                launch_nv4_dec(std::false_type{});
                    } else if (sliding) {
                        if (fused_o_mode == 2) {
                            k_g4_paged_decode_fp8_sm120<256, 512, 2><<<grid_dec, 128, 0, stream_>>>(
                                q8, k8, v8, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                nullptr, d_act_q_, d_act_sf_fp4_, kG4Nvfp4OProjActGs);
                        } else if (fused_o_mode == 1) {
                            k_g4_paged_decode_fp8_sm120<256, 512, 1><<<grid_dec, 128, 0, stream_>>>(
                                q8, k8, v8, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                nullptr, d_act_q_, d_act_sf_mx_, 1.0f);
                        } else {
                            k_g4_paged_decode_fp8_sm120<256, 512, 0><<<grid_dec, 128, 0, stream_>>>(
                                q8, k8, v8, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                d_attn_out_, nullptr, nullptr, 1.0f);
                        }
                    } else {
                        if (fused_o_mode == 2) {
                            k_g4_paged_decode_fp8_sm120<512, -1, 2><<<grid_dec, 128, 0, stream_>>>(
                                q8, k8, v8, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                nullptr, d_act_q_, d_act_sf_fp4_, kG4Nvfp4OProjActGs);
                        } else if (fused_o_mode == 1) {
                            k_g4_paged_decode_fp8_sm120<512, -1, 1><<<grid_dec, 128, 0, stream_>>>(
                                q8, k8, v8, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                nullptr, d_act_q_, d_act_sf_mx_, 1.0f);
                        } else {
                            k_g4_paged_decode_fp8_sm120<512, -1, 0><<<grid_dec, 128, 0, stream_>>>(
                                q8, k8, v8, meta.kv_indptr, meta.kv_indices, meta.kv_last_len, T,
                                p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                d_attn_out_, nullptr, nullptr, 1.0f);
                        }
                    }
                } else {
                    dim3 grid_pre(prefill_num_tiles, HKV);
                    auto launch_pre = [&](auto tag_nv4, auto tag_casc) {
                        constexpr bool kNv4  = decltype(tag_nv4)::value;
                        constexpr bool kCasc = decltype(tag_casc)::value;
                        if (sliding) {
                            constexpr size_t sm256 = g4_gqa4_smem_bytes<256>();
                            if (fused_o_mode == 2) {
                                k_g4_paged_prefill_gqa4_fp8_sm120<256, 512, 2, kNv4, kCasc><<<grid_pre, 128, sm256, stream_>>>(
                                    q8, k_raw, v_raw, meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                                    d_tile_req_id_, d_tile_q_off_, prefill_num_tiles,
                                    p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                    nullptr, d_act_q_, d_act_sf_fp4_, kG4Nvfp4OProjActGs);
                            } else if (fused_o_mode == 1) {
                                k_g4_paged_prefill_gqa4_fp8_sm120<256, 512, 1, kNv4, kCasc><<<grid_pre, 128, sm256, stream_>>>(
                                    q8, k_raw, v_raw, meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                                    d_tile_req_id_, d_tile_q_off_, prefill_num_tiles,
                                    p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                    nullptr, d_act_q_, d_act_sf_mx_, 1.0f);
                            } else {
                                k_g4_paged_prefill_gqa4_fp8_sm120<256, 512, 0, kNv4, kCasc><<<grid_pre, 128, sm256, stream_>>>(
                                    q8, k_raw, v_raw, meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                                    d_tile_req_id_, d_tile_q_off_, prefill_num_tiles,
                                    p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                    d_attn_out_, nullptr, nullptr, 1.0f);
                            }
                        } else {
                            constexpr size_t sm512 = g4_gqa4_smem_bytes<512>();
                            if (fused_o_mode == 2) {
                                k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 2, kNv4, kCasc><<<grid_pre, 256, sm512, stream_>>>(
                                    q8, k_raw, v_raw, meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                                    d_tile_req_id_, d_tile_q_off_, prefill_num_tiles,
                                    p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                    nullptr, d_act_q_, d_act_sf_fp4_, kG4Nvfp4OProjActGs);
                            } else if (fused_o_mode == 1) {
                                k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 1, kNv4, kCasc><<<grid_pre, 256, sm512, stream_>>>(
                                    q8, k_raw, v_raw, meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                                    d_tile_req_id_, d_tile_q_off_, prefill_num_tiles,
                                    p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                    nullptr, d_act_q_, d_act_sf_mx_, 1.0f);
                            } else {
                                k_g4_paged_prefill_gqa4_fp8_sm120<512, -1, 0, kNv4, kCasc><<<grid_pre, 256, sm512, stream_>>>(
                                    q8, k_raw, v_raw, meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                                    d_tile_req_id_, d_tile_q_off_, prefill_num_tiles,
                                    p_sh_ptr, d_attn_out_, d_casc_m_, d_casc_l_,
                                    d_attn_out_, nullptr, nullptr, 1.0f);
                            }
                        }
                    };
                    if (nvfp4_kv_) {
                        if (use_casc) launch_pre(std::true_type{}, std::true_type{});
                        else          launch_pre(std::true_type{}, std::false_type{});
                    } else {
                        if (use_casc) launch_pre(std::false_type{}, std::true_type{});
                        else          launch_pre(std::false_type{}, std::false_type{});
                    }
                }
            } else if (fp8_kv_) {
                fi_run_gemma4_fp8kv(
                    sliding ? ws_slide : ws_full,
                    sliding ? plan_slide : plan_full,
                    d_q_, reinterpret_cast<__nv_fp8_e4m3*>(k_raw), reinterpret_cast<__nv_fp8_e4m3*>(v_raw),
                    meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                    d_attn_out_, HQ, HKV, page_size_, /*sm_scale=*/1.0f, enable_pdl_, stream_);
            } else {
                fi_run_gemma4_bf16(
                    sliding ? ws_slide : ws_full,
                    sliding ? plan_slide : plan_full,
                    d_q_, reinterpret_cast<__nv_bfloat16*>(k_raw), reinterpret_cast<__nv_bfloat16*>(v_raw),
                    meta.qo_indptr, meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                    d_attn_out_, HQ, HKV, page_size_, /*sm_scale=*/1.0f, enable_pdl_, stream_);
            }
            if (st) {
                double t1 = sync_ms();
                if (sliding) st->attn_ssuf += t1 - tp; else st->attn_fsuf += t1 - tp;
                st->attn += t1 - tp;
                tp = t1;
            }

            if (quant_mode_ == 0) {
                lt_cache_.gemm_tn(M_gemm, H, HQ * D, 0, 1.0f, d_attn_out_, lw.o_proj.w, d_norm_,
                                  nullptr, nullptr, stream_);
                k_rmsnorm_add_residual<<<T, 256, 0, stream_>>>(d_x_, d_norm_, lw.post_attn_ln, T, H, cfg_.rms_norm_eps);
                if (st) { double t1 = sync_ms(); st->o_proj += t1 - tp; tp = t1; }
                k_rmsnorm<<<T, 256, 0, stream_>>>(d_x_, lw.pre_ff_ln, d_norm_, T, H, cfg_.rms_norm_eps);
                if (st) { double t1 = sync_ms(); st->mlp_act_norm += t1 - tp; tp = t1; }
                lt_cache_.gemm_tn(M_gemm, 2 * I, H, 0, 1.0f, d_norm_, lw.gate_up_proj.w, d_gu_,
                                  nullptr, nullptr, stream_);
                if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }
                {
                    size_t tot_i = static_cast<size_t>(T) * I;
                    k_geglu<<<(tot_i + 255) / 256, 256, 0, stream_>>>(d_gu_, d_mlp_mid_, T, I);
                }
                if (st) { double t1 = sync_ms(); st->mlp_act_norm += t1 - tp; tp = t1; }
                lt_cache_.gemm_tn(M_gemm, H, I, 0, 1.0f, d_mlp_mid_, lw.down_proj.w, d_norm_,
                                  nullptr, nullptr, stream_);
                if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }
                k_rmsnorm_add_residual<<<T, 256, 0, stream_>>>(d_x_, d_norm_, lw.post_ff_ln, T, H, cfg_.rms_norm_eps);
                if (st) { double t1 = sync_ms(); st->mlp_act_norm += t1 - tp; tp = t1; }

                lt_cache_.gemm_tn(M_gemm, PLE, H, 0, 1.0f, d_x_, lw.ple_gate_proj.w, d_ple_gate_,
                                  nullptr, nullptr, stream_);
                {
                    size_t tot_p = static_cast<size_t>(T) * PLE;
                    const __nv_bfloat16* ple_l = d_ple_fin_ + static_cast<size_t>(l) * T * PLE;
                    k_ple_gate_act_mul<<<(tot_p + 255) / 256, 256, 0, stream_>>>(d_ple_gate_, ple_l, d_ple_gate_, T, PLE);
                }
                lt_cache_.gemm_tn(M_gemm, H, PLE, 0, 1.0f, d_ple_gate_, lw.ple_proj.w, d_norm_,
                                  nullptr, nullptr, stream_);
                k_rmsnorm_add_residual<<<T, 256, 0, stream_>>>(d_x_, d_norm_, lw.post_ple_ln, T, H, cfg_.rms_norm_eps);
                {
                    size_t tot_x = static_cast<size_t>(T) * H;
                    k_mul_scalar<<<(tot_x + 255) / 256, 256, 0, stream_>>>(d_x_, tot_x, lw.layer_scalar_bf16);
                }
                if (st) { double t1 = sync_ms(); st->ple_block += t1 - tp; tp = t1; }
            } else {
                const int dt_o   = lw.o_proj.dt;
                const int dt_mlp = lw.gate_up_proj.dt;
                const bool use_cutlass_geglu = (dt_mlp == 3) && fused_geglu_;
                const bool use_l2_tile = !use_cutlass_geglu && (T > mlp_tile_);
                uint8_t* gu_in_q  = (use_cutlass_geglu || use_l2_tile) ? d_act_q_in_  : d_act_q_;
                uint8_t* gu_in_sf = (use_cutlass_geglu || use_l2_tile) ? d_act_sf_in_ : act_sf_for(dt_mlp);
                const bool use_fused_oproj = can_fused_oproj && (dt_o == 3) && (dt_mlp == 3);

                if (use_fused_oproj) {
                    // Stage 6G-1: 1-Barrier Coop_256x128x128 Fused o_proj + PostAttnRMSNorm + Res + ss2
                    // + Zero-Sync k_prenorm_given_ss2_2560_to_quant (eliminates 40 MiB d_norm_ R/W per layer!)
                    if (fused_o_mode != 2) {
                        k_bf16_to_quant_vec<2><<<M_gemm, (HQ * D) / 16, 0, stream_>>>(
                            d_attn_out_, d_act_q_, d_act_sf_fp4_, T, HQ * D, kG4Nvfp4OProjActGs);
                    }
                    g4_cutlass_fused_oproj_postnorm_res_ss2(
                        device_id_, M_gemm, T, H, HQ * D,
                        d_act_q_, d_act_sf_fp4_,
                        reinterpret_cast<const uint8_t*>(lw.o_proj.w), lw.o_proj.sf,
                        d_x_, lw.post_attn_ln,
                        d_oproj_ss1_ + static_cast<size_t>(l) * down_ss_stride_,
                        d_oproj_ss2_ + static_cast<size_t>(l) * down_ss_stride_,
                        d_oproj_done_ + static_cast<size_t>(l) * down_done_stride_,
                        lw.o_proj.gs * kG4Nvfp4OProjActGs, cfg_.rms_norm_eps, stream_);
                    k_prenorm_given_ss2_2560_to_quant<2><<<M_gemm, 160, 0, stream_>>>(
                        d_x_, lw.pre_ff_ln, d_oproj_ss2_ + static_cast<size_t>(l) * down_ss_stride_,
                        gu_in_q, gu_in_sf, cfg_.rms_norm_eps, kG4Nvfp4GateUpActGs, T);
                } else {
                    if (dt_o == 3) {
                        if (fused_o_mode != 2) {
                            k_bf16_to_quant_vec<2><<<M_gemm, (HQ * D) / 16, 0, stream_>>>(
                                d_attn_out_, d_act_q_, d_act_sf_fp4_, T, HQ * D, kG4Nvfp4OProjActGs);
                        }
                        lt_cache_.gemm_tn(M_gemm, H, HQ * D, 3, lw.o_proj.gs * kG4Nvfp4OProjActGs,
                                          d_act_q_, lw.o_proj.w, d_norm_, d_act_sf_fp4_, lw.o_proj.sf, stream_);
                    } else {
                        if (fused_o_mode != 1) {
                            k_bf16_to_quant_vec<1><<<M_gemm, (HQ * D) / 16, 0, stream_>>>(
                                d_attn_out_, d_act_q_, d_act_sf_mx_, T, HQ * D, 1.0f);
                        }
                        lt_cache_.gemm_tn(M_gemm, H, HQ * D, 2, 1.0f,
                                          d_act_q_, lw.o_proj.w, d_norm_, d_act_sf_mx_, lw.o_proj.sf, stream_);
                    }

                    if (dt_mlp == 3) {
                        k_postnorm_res_prenorm_2560_to_quant<2><<<M_gemm, 160, 0, stream_>>>(
                            d_x_, d_norm_, lw.post_attn_ln, lw.pre_ff_ln,
                            gu_in_q, gu_in_sf, cfg_.rms_norm_eps, kG4Nvfp4GateUpActGs, T);
                    } else {
                        k_postnorm_res_prenorm_2560_to_quant<1><<<M_gemm, 160, 0, stream_>>>(
                            d_x_, d_norm_, lw.post_attn_ln, lw.pre_ff_ln,
                            gu_in_q, gu_in_sf, cfg_.rms_norm_eps, 1.0f, T);
                    }
                }
                if (st) { double t1 = sync_ms(); st->o_proj += t1 - tp; tp = t1; }

                const float alpha_gu = (dt_mlp == 3) ? (lw.gate_up_proj.gs * kG4Nvfp4GateUpActGs) : 1.0f;
                if (use_cutlass_geglu) {
                    // Stage 6C: Single-Kernel SM120 CUTLASS NVFP4 Fused gate_up + GEGLU + NVFP4 Quant + 128x4 Swizzle!
                    // Eliminates 13.4 GB x 2 d_gu_ traffic & k_geglu_10240_to_quant completely!
                    const int M_cut = align_up_i(M_gemm, 128);
                    g4_cutlass_fused_gate_up_geglu_nvfp4(
                        device_id_, M_cut, T, I, H,
                        d_act_q_in_, d_act_sf_in_,
                        reinterpret_cast<const uint8_t*>(lw.gate_up_proj.w), lw.gate_up_proj.sf,
                        d_act_q_, d_act_sf_fp4_,
                        alpha_gu, kG4Nvfp4DownActGs,
                        d_lt_ws_, lt_ws_bytes_, stream_);
                    if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }
                } else if (use_l2_tile) {
                    // L2-Resident Micro-Tiled gate_up + GEGLU (d_gu_ stays 100% inside RTX 5090 96 MiB L2!)
                    const size_t x_row_bytes = (dt_mlp == 3) ? static_cast<size_t>(H / 2) : static_cast<size_t>(H);
                    const size_t sf_tile128_bytes = static_cast<size_t>((H / ((dt_mlp == 3) ? 16 : 32)) >> 2) * 512;
                    for (int r = 0; r < T; r += mlp_tile_) {
                        const int rows_rem = std::min(mlp_tile_, T - r);
                        const int m_sub = (rows_rem > 512) ? ((rows_rem > 1024 && mlp_tile_ >= 2048) ? mlp_tile_ : std::min(mlp_tile_, 1024)) : snap_gemm_m(rows_rem);
                        const uint8_t* x_sub  = d_act_q_in_  + static_cast<size_t>(r) * x_row_bytes;
                        const uint8_t* sf_sub = d_act_sf_in_ + static_cast<size_t>(r >> 7) * sf_tile128_bytes;
                        lt_cache_.gemm_tn(m_sub, 2 * I, H, dt_mlp, alpha_gu,
                                          x_sub, lw.gate_up_proj.w, d_gu_,
                                          sf_sub, lw.gate_up_proj.sf, stream_);
                        if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }
                        const int rows_pad = (r + rows_rem == T) ? (M_gemm - r) : rows_rem;
                        dim3 grid_geglu(rows_pad, 2);
                        if (dt_mlp == 3) {
                            k_geglu_10240_to_quant<2><<<grid_geglu, 320, 0, stream_>>>(
                                d_gu_, d_act_q_, d_act_sf_fp4_, kG4Nvfp4DownActGs, rows_rem, r);
                        } else {
                            k_geglu_10240_to_quant<1><<<grid_geglu, 320, 0, stream_>>>(
                                d_gu_, d_act_q_, d_act_sf_mx_, 1.0f, rows_rem, r);
                        }
                        if (st) { double t1 = sync_ms(); st->mlp_act_norm += t1 - tp; tp = t1; }
                    }
                } else {
                    lt_cache_.gemm_tn(M_gemm, 2 * I, H, dt_mlp, alpha_gu,
                                      d_act_q_, lw.gate_up_proj.w, d_gu_,
                                      act_sf_for(dt_mlp), lw.gate_up_proj.sf, stream_);
                    if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }

                    dim3 grid_geglu(M_gemm, 2);
                    if (dt_mlp == 3) {
                        k_geglu_10240_to_quant<2><<<grid_geglu, 320, 0, stream_>>>(
                            d_gu_, d_act_q_, d_act_sf_fp4_, kG4Nvfp4DownActGs, T, 0);
                    } else {
                        k_geglu_10240_to_quant<1><<<grid_geglu, 320, 0, stream_>>>(
                            d_gu_, d_act_q_, d_act_sf_mx_, 1.0f, T, 0);
                    }
                    if (st) { double t1 = sync_ms(); st->mlp_act_norm += t1 - tp; tp = t1; }
                }

                const float alpha_dn = (dt_mlp == 3) ? (lw.down_proj.gs * kG4Nvfp4DownActGs) : 1.0f;
                const int dt_ple_l = lw.ple_gate_proj.dt;
                const bool use_fused_down = can_fused_down && (dt_mlp == 3) && (dt_ple_l == 3);
                if (use_fused_down) {
                    // Stage 6F-1: Single-Kernel SM120 Coop_256x128x128 Fused down_proj + PostFFRMSNorm + Res -> NVFP4!
                    // Output writes to disjoint d_act_q_in_ / d_act_sf_in_ (zero aliasing with input d_act_q_ / d_act_sf_fp4_!)
                    g4_cutlass_fused_down_postnorm_res_nvfp4(
                        device_id_, M_gemm, T, H, I,
                        d_act_q_, d_act_sf_fp4_,
                        reinterpret_cast<const uint8_t*>(lw.down_proj.w), lw.down_proj.sf,
                        d_x_, lw.post_ff_ln,
                        d_act_q_in_, d_act_sf_in_,
                        d_down_ss_ + static_cast<size_t>(l) * down_ss_stride_,
                        d_down_done_ + static_cast<size_t>(l) * down_done_stride_,
                        alpha_dn, cfg_.rms_norm_eps, kG4Nvfp4PleGateActGs, stream_);
                    if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }
                } else {
                    lt_cache_.gemm_tn(M_gemm, H, I, dt_mlp, alpha_dn,
                                      d_act_q_, lw.down_proj.w, d_norm_,
                                      act_sf_for(dt_mlp), lw.down_proj.sf, stream_);
                    if (st) { double t1 = sync_ms(); st->mlp_gemm += t1 - tp; tp = t1; }

                    if (dt_ple_l == 3) {
                        k_postnorm_res_2560_to_quant<2><<<M_gemm, 160, 0, stream_>>>(
                            d_x_, d_norm_, lw.post_ff_ln, d_act_q_, d_act_sf_fp4_,
                            cfg_.rms_norm_eps, kG4Nvfp4PleGateActGs, T);
                    } else {
                        k_postnorm_res_2560_to_quant<1><<<M_gemm, 160, 0, stream_>>>(
                            d_x_, d_norm_, lw.post_ff_ln, d_act_q_, d_act_sf_mx_,
                            cfg_.rms_norm_eps, 1.0f, T);
                    }
                    if (st) { double t1 = sync_ms(); st->mlp_act_norm += t1 - tp; tp = t1; }
                }

                const float alpha_pg = (dt_ple_l == 3) ? (lw.ple_gate_proj.gs * kG4Nvfp4PleGateActGs) : 1.0f;
                const uint8_t* pg_in_q  = use_fused_down ? d_act_q_in_  : d_act_q_;
                const uint8_t* pg_in_sf = use_fused_down ? d_act_sf_in_ : act_sf_for(dt_ple_l);
                lt_cache_.gemm_tn(M_gemm, PLE, H, dt_ple_l, alpha_pg, pg_in_q, lw.ple_gate_proj.w, d_ple_gate_,
                                  pg_in_sf, lw.ple_gate_proj.sf, stream_);
                {
                    const __nv_fp8_e4m3* ple_l = d_ple_fin_fp8_ + static_cast<size_t>(l) * T * PLE;
                    if (dt_ple_l == 3) {
                        k_ple_gate_act_mul_256_to_quant<2><<<(M_gemm + 15) / 16, 256, 0, stream_>>>(
                            d_ple_gate_, ple_l, d_act_q_, d_act_sf_fp4_, kG4Nvfp4PleProjActGs, T, M_gemm);
                    } else {
                        k_ple_gate_act_mul_256_to_quant<1><<<(M_gemm + 15) / 16, 256, 0, stream_>>>(
                            d_ple_gate_, ple_l, d_act_q_, d_act_sf_mx_, 1.0f, T, M_gemm);
                    }
                }
                const float alpha_pp = (dt_ple_l == 3) ? (lw.ple_proj.gs * kG4Nvfp4PleProjActGs) : 1.0f;
                lt_cache_.gemm_tn(M_gemm, H, PLE, dt_ple_l, alpha_pp, d_act_q_, lw.ple_proj.w, d_norm_,
                                  act_sf_for(dt_ple_l), lw.ple_proj.sf, stream_);

                const __nv_bfloat16* next_in_ln = (l + 1 < L) ? layers_[l + 1].input_ln : nullptr;
                const int next_qkv_dt = (l + 1 < L) ? layers_[l + 1].qkv_or_q_proj.dt : 2;
                if (next_qkv_dt == 3) {
                    k_postple_res_scalar_nextln_2560<2><<<M_gemm, 160, 0, stream_>>>(
                        d_x_, d_norm_, lw.post_ple_ln, lw.layer_scalar_bf16,
                        next_in_ln, d_act_q_, d_act_sf_fp4_, cfg_.rms_norm_eps, kG4Nvfp4QkvActGs, T);
                } else {
                    k_postple_res_scalar_nextln_2560<1><<<M_gemm, 160, 0, stream_>>>(
                        d_x_, d_norm_, lw.post_ple_ln, lw.layer_scalar_bf16,
                        next_in_ln, d_act_q_, d_act_sf_mx_, cfg_.rms_norm_eps, 1.0f, T);
                }
                if (st) { double t1 = sync_ms(); st->ple_block += t1 - tp; tp = t1; }
            }

            if (do_dump && (l == 0 || l == 5 || l == 22 || l == 23 || l == 24 || l == 29 || l == 41)) {
                dump_bf16_row_as_f32(d_x_ + static_cast<size_t>(T - 1) * H, H,
                                     debug_dump_dir_ + "/" + debug_dump_tag_ + "_layer_" + std::to_string(l) + "_last.f32",
                                     stream_);
            }
        }
    }

    void launch_final_norm_and_lm_head(int B, const int32_t* gather_rows_dev,
                                       const std::string& opt_norm_dump_path,
                                       const std::string& opt_logits_dump_path) {
        const int V = cfg_.vocab_size;
        const int H = cfg_.hidden_size;
        const int dt = w_lm_head_.dt;
        const int B_gemm = (dt == 0) ? B : snap_gemm_m(B);

        if (dt == 3) {
            k_gather_rmsnorm_2560_to_quant<2><<<B_gemm, 160, 0, stream_>>>(
                d_x_, w_final_norm_, gather_rows_dev,
                opt_norm_dump_path.empty() ? nullptr : d_lm_in_,
                d_act_q_, d_act_sf_fp4_, cfg_.rms_norm_eps, kG4Nvfp4LmActGs, B);
        } else if (dt == 2) {
            k_gather_rmsnorm_2560_to_quant<1><<<B_gemm, 160, 0, stream_>>>(
                d_x_, w_final_norm_, gather_rows_dev,
                opt_norm_dump_path.empty() ? nullptr : d_lm_in_,
                d_act_q_, d_act_sf_mx_, cfg_.rms_norm_eps, 1.0f, B);
        } else {
            if (gather_rows_dev) {
                k_gather_rows<<<B, 256, 0, stream_>>>(d_x_, gather_rows_dev, d_lm_in_, B, H);
                k_rmsnorm<<<B, 256, 0, stream_>>>(d_lm_in_, w_final_norm_, d_lm_in_, B, H, cfg_.rms_norm_eps);
            } else {
                k_rmsnorm<<<B, 256, 0, stream_>>>(d_x_, w_final_norm_, d_lm_in_, B, H, cfg_.rms_norm_eps);
            }
        }

        if (!opt_norm_dump_path.empty()) {
            dump_bf16_row_as_f32(d_lm_in_, H, opt_norm_dump_path, stream_);
        }

        float* d_dbg_logits = nullptr;
        if (!opt_logits_dump_path.empty()) {
            G4_CUDA_CHECK(cudaMalloc(&d_dbg_logits, static_cast<size_t>(B) * V * sizeof(float)));
        }

        k_init_argmax<<<(B + 255) / 256, 256, 0, stream_>>>(d_best_val_, d_best_id_, B);

        for (int v0 = 0; v0 < V; v0 += lm_chunk_v_) {
            const int vc = std::min(lm_chunk_v_, V - v0);
            if (dt == 0) {
                const __nv_bfloat16* w_slice = w_embed_ + static_cast<size_t>(v0) * H;
                lt_cache_.gemm_tn(B_gemm, vc, H, 0, 1.0f, d_lm_in_, w_slice, d_lm_chunk_,
                                  nullptr, nullptr, stream_);
            } else if (dt == 3) {
                const uint8_t* w_slice  = reinterpret_cast<const uint8_t*>(w_lm_head_.w) + static_cast<size_t>(v0) * (H >> 1);
                const size_t sf_row_off = g4_sf_swizzled_bytes(v0, H, 16);
                const uint8_t* sf_slice = w_lm_head_.sf + sf_row_off;
                lt_cache_.gemm_tn(B_gemm, vc, H, 3, w_lm_head_.gs * kG4Nvfp4LmActGs,
                                  d_act_q_, w_slice, d_lm_chunk_,
                                  d_act_sf_fp4_, sf_slice, stream_);
            } else {
                const uint8_t* w_slice  = reinterpret_cast<const uint8_t*>(w_lm_head_.w) + static_cast<size_t>(v0) * H;
                const size_t sf_row_off = g4_sf_swizzled_bytes(v0, H, 32);
                const uint8_t* sf_slice = w_lm_head_.sf + sf_row_off;
                lt_cache_.gemm_tn(B_gemm, vc, H, 2, 1.0f, d_act_q_, w_slice, d_lm_chunk_,
                                  d_act_sf_mx_, sf_slice, stream_);
            }
            k_chunk_softcap_argmax<<<B, 256, 0, stream_>>>(
                d_lm_chunk_, d_best_val_, d_best_id_, d_dbg_logits,
                B, vc, v0, V, cfg_.final_logit_softcapping);
        }

        if (d_dbg_logits) {
            std::vector<float> h_lg(static_cast<size_t>(V));
            G4_CUDA_CHECK(cudaMemcpyAsync(h_lg.data(), d_dbg_logits, static_cast<size_t>(V) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
            G4_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::ofstream ofs(opt_logits_dump_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(h_lg.data()), static_cast<std::streamsize>(h_lg.size() * 4));
            cudaFree(d_dbg_logits);
        }
    }

    void destroy() {
        if (device_id_ >= 0) cudaSetDevice(device_id_);
        for (auto& kv : decode_buckets_map_) kv.second->destroy();
        decode_buckets_map_.clear();
        lt_cache_.destroy();
        fi_ws_slide_.destroy();
        fi_ws_full_.destroy();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cf(d_weight_arena_);
        cf(d_cos_slide_); cf(d_sin_slide_); cf(d_cos_full_); cf(d_sin_full_);
        cf(d_lt_ws_); cf(d_scratch_);
        cf(d_tok_ids_); cf(d_tok_pos_); cf(d_tok_pid_); cf(d_tok_poff_);
        cf(d_last_rows_); cf(d_qo_indptr_); cf(d_kv_indptr_); cf(d_kv_last_len_); cf(d_kv_indices_);
        cf(d_tile_req_id_); cf(d_tile_q_off_); cf(d_pref_casc_);
        cf(d_dec_meta_); cf(d_dec_qo_indptr_);
        cf(d_kv_slide_arena_); cf(d_kv_full_arena_);
        ch(h_tok_ids_); ch(h_tok_pos_); ch(h_tok_pid_); ch(h_tok_poff_);
        ch(h_last_rows_); ch(h_qo_indptr_); ch(h_kv_indptr_); ch(h_kv_last_len_); ch(h_kv_indices_);
        ch(h_tile_req_id_); ch(h_tile_q_off_); ch(h_pref_casc_);
        ch(h_dec_meta_); ch(h_best_id_);
        if (lt_handle_) { cublasLtDestroy(lt_handle_); lt_handle_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    int device_id_ = -1;
    bool verbose_ = true;
    bool profile_stages_ = false;
    bool prof_large_dec_done_ = false;
    int quant_mode_ = 2;
    bool fp8_kv_ = true;
    bool nvfp4_kv_ = false;
    bool fp8_embed_ = false;
    bool fused_geglu_ = true;
    int lm_mode_ = 1; // 0=BF16, 1=MXFP8, 2=NVFP4
    bool autotune_ = true;
    bool use_cuda_graph_ = true;
    bool enable_pdl_ = false;
    bool l2_pin_ = false;
    bool fp8_attn_prefill_ = true;
    bool fp8_attn_decode_ = true;
    bool cascade_prefill_ = false;
    bool cascade_decode_ = true;
    int cascade_min_b_ = 64;
    int decode_step_counter_ = 0;
    std::string debug_dump_dir_;
    std::string debug_dump_tag_;
    int prefill_dump_done_ = 0;
    int step1_dump_done_ = 0;

    Gemma4Config cfg_;
    int page_size_ = 16;
    int max_seq_len_ = 2048;
    int max_batch_ = 256;
    int max_batch_pad_ = 256;
    int max_tokens_ = 4096;
    int max_tokens_pad_ = 4096;
    int num_kv_pages_ = 0;
    int32_t dummy_page_ = 0;
    int lm_chunk_v_ = 32768;
    int mlp_tile_ = kG4L2MlpMicroTile;
    int qkv_tile_ = 0;
    int kv_fake_fp4_ = 0;
    float embed_scale_bf16_ = 50.5f;
    float ple_embed_scale_bf16_ = 16.0f;
    float embed_fp8_gs_ = 1.0f;
    float ple_embed_fp8_gs_ = 1.0f;

    cudaStream_t stream_ = nullptr;
    cublasLtHandle_t lt_handle_ = nullptr;
    void* d_lt_ws_ = nullptr;
    size_t lt_ws_bytes_ = 0;
    CuBlasLtQuantCache lt_cache_;
    FiWorkspace fi_ws_slide_;
    FiWorkspace fi_ws_full_;
    std::unordered_map<int, std::unique_ptr<StaticDecodeBucket>> decode_buckets_map_;

    uint8_t* d_weight_arena_ = nullptr;
    size_t total_weight_bytes_ = 0;
    __nv_bfloat16* w_embed_ = nullptr;
    __nv_bfloat16* w_ple_embed_ = nullptr;
    __nv_fp8_e4m3* w_embed_fp8_ = nullptr;
    __nv_fp8_e4m3* w_ple_embed_fp8_ = nullptr;
    __nv_bfloat16* w_ple_pnorm_ = nullptr;
    __nv_bfloat16* w_final_norm_ = nullptr;
    QMatrix w_ple_mproj_;
    QMatrix w_lm_head_;
    std::vector<LayerWeights> layers_;

    __nv_bfloat16* d_cos_slide_ = nullptr;
    __nv_bfloat16* d_sin_slide_ = nullptr;
    __nv_bfloat16* d_cos_full_  = nullptr;
    __nv_bfloat16* d_sin_full_  = nullptr;

    uint8_t* d_scratch_ = nullptr;
    __nv_bfloat16* d_x_ = nullptr;
    __nv_bfloat16* d_norm_ = nullptr;
    __nv_bfloat16* d_ple_proj_ = nullptr;
    __nv_bfloat16* d_ple_fin_ = nullptr;
    __nv_fp8_e4m3* d_ple_fin_fp8_ = nullptr;
    __nv_bfloat16* d_qkv_ = nullptr;
    __nv_bfloat16* d_q_ = nullptr;
    __nv_bfloat16* d_attn_out_ = nullptr;
    __nv_bfloat16* d_gu_ = nullptr;
    __nv_bfloat16* d_mlp_mid_ = nullptr;
    __nv_bfloat16* d_ple_gate_ = nullptr;
    uint8_t* d_act_q_ = nullptr;
    uint8_t* d_act_q_in_ = nullptr;
    uint8_t* d_act_sf_mx_ = nullptr;
    uint8_t* d_act_sf_fp4_ = nullptr;
    uint8_t* d_act_sf_in_ = nullptr;
    __nv_bfloat16* d_lm_in_ = nullptr;
    __nv_bfloat16* d_lm_chunk_ = nullptr;
    float*   d_best_val_ = nullptr;
    int32_t* d_best_id_  = nullptr;
    float*   d_casc_m_   = nullptr;
    float*   d_casc_l_   = nullptr;
    float*   d_down_ss_   = nullptr;
    int32_t* d_down_done_ = nullptr;
    float*   d_oproj_ss1_ = nullptr;
    float*   d_oproj_ss2_ = nullptr;
    int32_t* d_oproj_done_= nullptr;
    size_t   down_ss_stride_   = 0;
    size_t   down_done_stride_ = 0;
    size_t   down_sync_bytes_  = 0;
    size_t   oproj_sync_bytes_ = 0;
    __nv_fp8_e4m3* d_casc_k_slide_ = nullptr;
    __nv_fp8_e4m3* d_casc_v_slide_ = nullptr;
    __nv_fp8_e4m3* d_casc_k_full_  = nullptr;
    __nv_fp8_e4m3* d_casc_v_full_  = nullptr;

    uint8_t* d_kv_slide_arena_ = nullptr;
    uint8_t* d_kv_full_arena_  = nullptr;
    std::vector<uint8_t*> d_k_slide_, d_v_slide_;
    std::vector<uint8_t*> d_k_full_,  d_v_full_;

    size_t max_kv_indices_ = 0;
    int32_t* d_tok_ids_ = nullptr;
    int32_t* d_tok_pos_ = nullptr;
    int32_t* d_tok_pid_ = nullptr;
    int32_t* d_tok_poff_ = nullptr;
    int32_t* d_last_rows_ = nullptr;
    int32_t* d_qo_indptr_ = nullptr;
    int32_t* d_kv_indptr_ = nullptr;
    int32_t* d_kv_last_len_ = nullptr;
    int32_t* d_kv_indices_ = nullptr;
    int32_t* d_tile_req_id_ = nullptr;
    int32_t* d_tile_q_off_ = nullptr;
    int32_t* d_pref_casc_ = nullptr;

    int32_t* h_tok_ids_ = nullptr;
    int32_t* h_tok_pos_ = nullptr;
    int32_t* h_tok_pid_ = nullptr;
    int32_t* h_tok_poff_ = nullptr;
    int32_t* h_last_rows_ = nullptr;
    int32_t* h_qo_indptr_ = nullptr;
    int32_t* h_kv_indptr_ = nullptr;
    int32_t* h_kv_last_len_ = nullptr;
    int32_t* h_kv_indices_ = nullptr;
    int32_t* h_tile_req_id_ = nullptr;
    int32_t* h_tile_q_off_ = nullptr;
    int32_t* h_pref_casc_ = nullptr;
    int32_t* h_best_id_ = nullptr;

    size_t dec_meta_stride_ = 0;
    int32_t* d_dec_meta_ = nullptr;
    int32_t* h_dec_meta_ = nullptr;
    int32_t* d_dec_qo_indptr_ = nullptr;

    StepMetaPtrs pref_meta_ptrs_;
    StepMetaPtrs dec_meta_ptrs_;
};

} // namespace gemma4

ANON_DEFINE_BACKEND_PLUGIN(gemma4::Gemma4Backend)
