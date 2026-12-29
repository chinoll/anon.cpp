#include "mc_engine.hpp"
#include "mc_kernels.cuh"
#include "mc_gdn_kernels.cuh"
#include "mc_moe_tc.cuh"
#include "mc_vision_tc.cuh"
#include "mc_fa_decode_sm120.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace mc {

// ============================================================================
// Helper: gather last token hidden state of each sequence into [B, 2048]
// ============================================================================
__global__ void k_gather_last_tokens(
    const __nv_bfloat16* __restrict__ h,        // [T_tot, 2048]
    const int32_t* __restrict__ seq_starts,     // [B]
    const int32_t* __restrict__ seq_lens,       // [B]
    __nv_bfloat16* __restrict__ out,            // [B, 2048]
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int last_t = seq_starts[b] + seq_lens[b] - 1;
    const __nv_bfloat16* src = h + (size_t)last_t * 2048;
    __nv_bfloat16* dst = out + (size_t)b * 2048;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) dst[d] = src[d];
}

// ============================================================================
// Cached cuBLASLt wrappers (Row-Major C[M, N] = A[M, K] * B[N, K]^T + beta * C)
// gemm_mode: 0=BF16, 4=FP16->FP16, 5=MXFP8, 6=MXFP8_BIAS, 7=NVFP4, 8=NVFP4_BIAS
// Auto-tunes Top-8 cuBLASLt heuristics once per unique shape (outside Graph)!
// ============================================================================
const MiniCpmV47Engine::GemmPlan& MiniCpmV47Engine::get_gemm_plan(int M, int N, int K, int gemm_mode) {
    uint64_t key = (static_cast<uint64_t>(gemm_mode & 15) << 60)
                 | (static_cast<uint64_t>(M & 0xFFFFF) << 40)
                 | (static_cast<uint64_t>(N & 0xFFFFF) << 20)
                 | static_cast<uint64_t>(K & 0xFFFFF);
    auto it = gemm_cache_.find(key);
    if (it != gemm_cache_.end()) return it->second;

    GemmPlan plan{};
    MC_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    bool is_mx   = (gemm_mode == 5 || gemm_mode == 6);
    bool is_fp4  = (gemm_mode == 7 || gemm_mode == 8);
    bool is_bias = (gemm_mode == 6 || gemm_mode == 8);

    if (is_mx || is_fp4) {
        int32_t sm = is_mx ? (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
                           : (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_dummy_sf_, sizeof(d_dummy_sf_)));
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_dummy_sf_, sizeof(d_dummy_sf_)));
    }
    if (is_bias) {
        cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
        cudaDataType_t bt = CUDA_R_16BF;
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_dummy_bias_, sizeof(d_dummy_bias_)));
    }

    cudaDataType_t in_t  = (gemm_mode == 0) ? CUDA_R_16BF
                         : (gemm_mode == 4) ? CUDA_R_16F
                         : (is_mx)          ? CUDA_R_8F_E4M3
                                            : CUDA_R_4F_E2M1;
    cudaDataType_t out_t = (gemm_mode == 4) ? CUDA_R_16F : CUDA_R_16BF;
    MC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.aDesc, in_t,  K, N, K));
    MC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.bDesc, in_t,  K, M, K));
    MC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.cDesc, out_t, N, M, N));

    cublasLtMatmulPreference_t pref;
    MC_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    MC_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cublas_ws_bytes_, sizeof(cublas_ws_bytes_)));

    cublasLtMatmulHeuristicResult_t heurs[8]{};
    int returned = 0;
    MC_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt_handle_, plan.opDesc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 8, heurs, &returned));
    cublasLtMatmulPreferenceDestroy(pref);
    if (returned == 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "cuBLASLt GEMM no heuristic for M=%d N=%d K=%d mode=%d", M, N, K, gemm_mode);
        throw std::runtime_error(buf);
    }

    plan.algo = heurs[0].algo;

    // Auto-tune Top-8 heuristics once per unique shape when NOT capturing a CUDA Graph!
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream_, &cap_st);
    if (returned > 1 && cap_st == cudaStreamCaptureStatusNone && M >= 64) {
        size_t szA = is_fp4 ? ((size_t)N * K / 2) : (is_mx ? (size_t)N * K : (size_t)N * K * 2);
        size_t szB = is_fp4 ? ((size_t)M * K / 2) : (is_mx ? (size_t)M * K : (size_t)M * K * 2);
        size_t szC = (size_t)M * N * 2;
        size_t szSA = is_fp4 ? sf_swizzled_bytes(N, K, 16) : (is_mx ? sf_swizzled_bytes(N, K, 32) : 0);
        size_t szSB = is_fp4 ? sf_swizzled_bytes(M, K, 16) : (is_mx ? sf_swizzled_bytes(M, K, 32) : 0);
        void *tA = nullptr, *tB = nullptr, *tC = nullptr, *tSA = nullptr, *tSB = nullptr;
        bool ok = (cudaMalloc(&tA, szA) == cudaSuccess)
               && (cudaMalloc(&tB, szB) == cudaSuccess)
               && (cudaMalloc(&tC, szC) == cudaSuccess)
               && (szSA == 0 || cudaMalloc(&tSA, szSA) == cudaSuccess)
               && (szSB == 0 || cudaMalloc(&tSB, szSB) == cudaSuccess);
        if (ok) {
            if (tSA) cudaMemsetAsync(tSA, is_mx ? 127 : 0, szSA, stream_);
            if (tSB) cudaMemsetAsync(tSB, is_mx ? 127 : 0, szSB, stream_);
            if (is_mx || is_fp4) {
                cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &tSA, sizeof(tSA));
                cublasLtMatmulDescSetAttribute(plan.opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &tSB, sizeof(tSB));
            }
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e9f;
            int best_i = 0;
            for (int i = 0; i < returned; ++i) {
                cublasStatus_t st = cublasLtMatmul(
                    lt_handle_, plan.opDesc, &alpha, tA, plan.aDesc, tB, plan.bDesc, &beta,
                    tC, plan.cDesc, tC, plan.cDesc, &heurs[i].algo, cublas_ws_, cublas_ws_bytes_, stream_);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaStreamSynchronize(stream_);
                cudaEventRecord(e0, stream_);
                for (int r = 0; r < 5; ++r) {
                    cublasLtMatmul(
                        lt_handle_, plan.opDesc, &alpha, tA, plan.aDesc, tB, plan.bDesc, &beta,
                        tC, plan.cDesc, tC, plan.cDesc, &heurs[i].algo, cublas_ws_, cublas_ws_bytes_, stream_);
                }
                cudaEventRecord(e1, stream_);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_i = i; }
            }
            plan.algo = heurs[best_i].algo;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        } else {
            cudaGetLastError(); // clear any benign OOM during optional auto-tune
        }
        if (tA)  cudaFree(tA);
        if (tB)  cudaFree(tB);
        if (tC)  cudaFree(tC);
        if (tSA) cudaFree(tSA);
        if (tSB) cudaFree(tSB);
    }

    return gemm_cache_.emplace(key, plan).first->second;
}

void MiniCpmV47Engine::clear_gemm_cache() {
    for (auto& kv : gemm_cache_) {
        if (kv.second.aDesc)  cublasLtMatrixLayoutDestroy(kv.second.aDesc);
        if (kv.second.bDesc)  cublasLtMatrixLayoutDestroy(kv.second.bDesc);
        if (kv.second.cDesc)  cublasLtMatrixLayoutDestroy(kv.second.cDesc);
        if (kv.second.opDesc) cublasLtMatmulDescDestroy(kv.second.opDesc);
    }
    gemm_cache_.clear();
}

void MiniCpmV47Engine::gemm_bf16(
    int M, int N, int K,
    const __nv_bfloat16* A, const __nv_bfloat16* B,
    __nv_bfloat16* C, float beta
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto& p = get_gemm_plan(M, N, K, /*gemm_mode=*/0);
    float alpha = 1.0f;
    MC_CUBLAS_CHECK(cublasLtMatmul(
        lt_handle_, p.opDesc, &alpha, B, p.aDesc, A, p.bDesc, &beta, C, p.cDesc, C, p.cDesc,
        &p.algo, cublas_ws_, cublas_ws_bytes_, stream_));
}

void MiniCpmV47Engine::gemm_fp16(
    int M, int N, int K,
    const __half* A, const __half* B,
    __half* C, float beta
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto& p = get_gemm_plan(M, N, K, /*gemm_mode=*/4);
    float alpha = 1.0f;
    MC_CUBLAS_CHECK(cublasLtMatmul(
        lt_handle_, p.opDesc, &alpha, B, p.aDesc, A, p.bDesc, &beta, C, p.cDesc, C, p.cDesc,
        &p.algo, cublas_ws_, cublas_ws_bytes_, stream_));
}

void MiniCpmV47Engine::gemm_quant_slice(
    int M, int N_sub, int K, LinearFormat fmt,
    const uint8_t* d_w_q, const uint8_t* d_w_sf, float w_gs,
    const uint8_t* d_x_q, const uint8_t* d_x_sf,
    __nv_bfloat16* C, float beta,
    const __nv_bfloat16* d_bias,
    cudaStream_t st_override,
    void* ws_override, size_t ws_bytes_override
) {
    if (M <= 0 || N_sub <= 0 || K <= 0) return;
    int mode = (fmt == LF_MXFP8) ? (d_bias ? 6 : 5) : (d_bias ? 8 : 7);
    const auto& p = get_gemm_plan(M, N_sub, K, mode);
    MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_sf, sizeof(d_w_sf)));
    MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_sf, sizeof(d_x_sf)));
    if (d_bias) {
        MC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            p.opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias)));
    }
    float alpha = (fmt == LF_NVFP4) ? (w_gs * kNvfp4ActGs) : 1.0f;
    cudaStream_t use_st = st_override ? st_override : stream_;
    void* use_ws        = ws_override ? ws_override : cublas_ws_;
    size_t use_ws_b     = ws_override ? ws_bytes_override : cublas_ws_bytes_;
    MC_CUBLAS_CHECK(cublasLtMatmul(
        lt_handle_, p.opDesc, &alpha, d_w_q, p.aDesc, d_x_q, p.bDesc, &beta, C, p.cDesc, C, p.cDesc,
        &p.algo, use_ws, use_ws_b, use_st));
}

void MiniCpmV47Engine::gemm_quant(
    int M, const QuantLinear& ql,
    const uint8_t* d_x_q, const uint8_t* d_x_sf,
    __nv_bfloat16* C, float beta,
    cudaStream_t st_override,
    void* ws_override, size_t ws_bytes_override
) {
    gemm_quant_slice(M, ql.N, ql.K, ql.fmt, ql.data, ql.sf, ql.gs_host, d_x_q, d_x_sf, C, beta, ql.bias,
                     st_override, ws_override, ws_bytes_override);
}

// ============================================================================
// Lifecycle
// ============================================================================
MiniCpmV47Engine::~MiniCpmV47Engine() { destroy(); }

void MiniCpmV47Engine::init(const EngineConfig& cfg) {
    destroy();
    cfg_ = cfg;
    MC_CUDA_CHECK(cudaSetDevice(cfg_.device_id));
    MC_CUDA_CHECK(cudaStreamCreate(&stream_));
    MC_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_sh_, cudaStreamNonBlocking));
    MC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_fork_, cudaEventDisableTiming));
    MC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_join_, cudaEventDisableTiming));
    MC_CUBLAS_CHECK(cublasLtCreate(&lt_handle_));
    MC_CUDA_CHECK(cudaMalloc(&cublas_ws_, cublas_ws_bytes_));
    MC_CUDA_CHECK(cudaMalloc(&cublas_ws_sh_, cublas_ws_sh_bytes_));
    const bool has_vis_prune = (cfg_.vis_prune_layer > 0 && cfg_.vis_prune_layer < ModelSpec::L_LAYERS &&
                                cfg_.vis_prune_mode != VisPruneMode::NONE);
    n_early_fa_ = has_vis_prune ? (cfg_.vis_prune_layer / 4) : 0;
    fi_ws_.init((has_vis_prune && n_early_fa_ == 0) ? (1ull * 1024 * 1024) : (32ull * 1024 * 1024), 16ull * 1024 * 1024);
    fi_dec_ws_.init(0, 2ull * 1024 * 1024);
    if (has_vis_prune) {
        fi_ws_prune_.init(32ull * 1024 * 1024, 8ull * 1024 * 1024);
    }

    // 1. Load packed NVFP4 + BF16 weights (~19.6 GiB)
    weights_.load(cfg_.weights_bin);

    // Optional V10 in-place MXFP8 -> NVFP4 lm_head conversion (ZERO extra permanent VRAM, -238 MB/step!)
    if (cfg_.lm_head_nvfp4 && weights_.lm_head.fmt == LF_MXFP8) {
        auto& hd = weights_.lm_head;
        const int N = hd.N; // 248192 (multiple of 128)
        const int K = hd.K; // 2048
        uint32_t* d_am = nullptr;
        MC_CUDA_CHECK(cudaMalloc(&d_am, sizeof(uint32_t)));
        MC_CUDA_CHECK(cudaMemsetAsync(d_am, 0, sizeof(uint32_t), stream_));
        k_mxfp8_amax_kernel<<<512, 256, 0, stream_>>>(hd.data, hd.sf, N, K, d_am);
        uint32_t h_am_u32 = 0;
        MC_CUDA_CHECK(cudaMemcpyAsync(&h_am_u32, d_am, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
        MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(d_am);
        float amax = 0.0f;
        std::memcpy(&amax, &h_am_u32, sizeof(float));
        float gs = (amax > 1e-12f) ? (amax / (6.0f * 448.0f)) : (1.0f / 448.0f);

        constexpr int kConvRows = 16384; // multiple of 128
        size_t new_fp4_bytes = static_cast<size_t>(N) * (K / 2);
        size_t new_sf_bytes  = sf_swizzled_bytes(N, K, 16);
        uint8_t* d_tmp_fp4 = nullptr;
        uint8_t* d_tmp_sf  = nullptr;
        MC_CUDA_CHECK(cudaMalloc(&d_tmp_fp4, (size_t)kConvRows * (K / 2)));
        MC_CUDA_CHECK(cudaMalloc(&d_tmp_sf,  new_sf_bytes));
        MC_CUDA_CHECK(cudaMemsetAsync(d_tmp_sf, 0, new_sf_bytes, stream_));
        const size_t sf_per_128 = 32ull * 512ull;
        for (int r0 = 0; r0 < N; r0 += kConvRows) {
            int nr = std::min(kConvRows, N - r0);
            size_t nblk = static_cast<size_t>(nr) * (K / 16);
            k_mxfp8_to_nvfp4_swz_rows<<<(int)((nblk + 255) / 256), 256, 0, stream_>>>(
                hd.data + static_cast<size_t>(r0) * K, hd.sf,
                d_tmp_fp4, d_tmp_sf + static_cast<size_t>(r0 >> 7) * sf_per_128,
                r0, nr, K, gs);
            MC_CUDA_CHECK(cudaMemcpyAsync(
                hd.data + static_cast<size_t>(r0) * (K / 2), d_tmp_fp4,
                static_cast<size_t>(nr) * (K / 2), cudaMemcpyDeviceToDevice, stream_));
        }
        uint8_t* sf_dst_inplace = hd.data + align_up(new_fp4_bytes, 256);
        MC_CUDA_CHECK(cudaMemcpyAsync(sf_dst_inplace, d_tmp_sf, new_sf_bytes, cudaMemcpyDeviceToDevice, stream_));
        MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaFree(d_tmp_fp4);
        cudaFree(d_tmp_sf);
        hd.fmt     = LF_NVFP4;
        hd.sf      = sf_dst_inplace;
        hd.gs_host = gs;
    }

    // 2. Precompute M-RoPE inv_freq [32] (rotary_dim = 64, theta = 1e7)
    float h_inv[32];
    for (int j = 0; j < 32; ++j) {
        h_inv[j] = 1.0f / std::pow(ModelSpec::FA_ROPE_THETA, (2.0f * j) / 64.0f);
    }
    MC_CUDA_CHECK(cudaMalloc(&d_inv_freq_, 32 * sizeof(float)));
    MC_CUDA_CHECK(cudaMemcpy(d_inv_freq_, h_inv, 32 * sizeof(float), cudaMemcpyHostToDevice));

    // 3. Allocate Paged KV Cache for 10 Full-Attention layers (supports V13 dual early/late KV + FA KV sharing!)
    n_early_fa_          = has_vis_prune ? (cfg_.vis_prune_layer / 4) : 0;
    early_pages_per_seq_ = (cfg_.max_seq_len + cfg_.page_size - 1) / cfg_.page_size;
    late_max_seq_len_    = (has_vis_prune && cfg_.late_max_seq_len > 0)
                         ? std::min(cfg_.max_seq_len, cfg_.late_max_seq_len)
                         : cfg_.max_seq_len;
    late_pages_per_seq_  = (late_max_seq_len_ + cfg_.page_size - 1) / cfg_.page_size;
    num_early_pages_     = cfg_.max_batch * early_pages_per_seq_;
    num_late_pages_      = cfg_.max_batch * late_pages_per_seq_;
    num_pages_           = std::max(num_early_pages_, num_late_pages_);
    size_t kv_elem_bytes = cfg_.kv_fp8 ? 1 : 2;
    size_t per_early_kv  = (size_t)num_early_pages_ * cfg_.page_size * ModelSpec::FA_KV_HEADS * ModelSpec::FA_HDIM * kv_elem_bytes;
    size_t per_late_kv   = (size_t)num_late_pages_  * cfg_.page_size * ModelSpec::FA_KV_HEADS * ModelSpec::FA_HDIM * kv_elem_bytes;
    kv_cache_bytes_ = 0;
    for (int i = 0; i < ModelSpec::L_FULL_LAYERS; ++i) {
        if (cfg_.fa_share_group > 1) {
            if (i < n_early_fa_) {
                fa_kv_owner_[i] = std::min(n_early_fa_ - 1, (i / cfg_.fa_share_group) * cfg_.fa_share_group + cfg_.fa_share_group - 1);
            } else {
                int rel = i - n_early_fa_;
                int owner_rel = (rel / cfg_.fa_share_group) * cfg_.fa_share_group + cfg_.fa_share_group - 1;
                fa_kv_owner_[i] = std::min(ModelSpec::L_FULL_LAYERS - 1, n_early_fa_ + owner_rel);
            }
        } else {
            fa_kv_owner_[i] = i;
        }
    }
    for (int i = 0; i < ModelSpec::L_FULL_LAYERS; ++i) {
        if (fa_kv_owner_[i] == i) {
            size_t bytes = (i < n_early_fa_) ? per_early_kv : per_late_kv;
            MC_CUDA_CHECK(cudaMalloc(&d_k_cache_[i], bytes));
            MC_CUDA_CHECK(cudaMalloc(&d_v_cache_[i], bytes));
            kv_cache_bytes_ += bytes * 2;
        }
    }
    for (int i = 0; i < ModelSpec::L_FULL_LAYERS; ++i) {
        d_k_cache_[i] = d_k_cache_[fa_kv_owner_[i]];
        d_v_cache_[i] = d_v_cache_[fa_kv_owner_[i]];
    }

    // 4. Allocate GDN State Pool for 30 Linear-Attention layers (supports experimental cross-layer GDN state sharing!)
    size_t conv_elem_b = cfg_.gdn_conv_fp8 ? 1ull : sizeof(__nv_bfloat16);
    size_t per_layer_cv = (size_t)cfg_.max_batch * 3ull * 8192ull * conv_elem_b;
    gdn_state_bytes_ = 0;
    gdn_scale_bytes_ = 0;
    gdn_conv_bytes_  = per_layer_cv * ModelSpec::L_GDN_LAYERS;

    for (int i = 0; i < ModelSpec::L_GDN_LAYERS; ++i) {
        if (cfg_.gdn_share_group > 1 && i >= cfg_.gdn_share_start) {
            int g_base = cfg_.gdn_share_start + ((i - cfg_.gdn_share_start) / cfg_.gdn_share_group) * cfg_.gdn_share_group;
            int g_end  = std::min(ModelSpec::L_GDN_LAYERS - 1, g_base + cfg_.gdn_share_group - 1);
            gdn_state_owner_[i] = (cfg_.gdn_share_mode == 2) ? g_base : g_end;
        } else {
            gdn_state_owner_[i] = i;
        }
    }
    size_t max_st_b = 0, max_sc_b = 0;
    for (int i = 0; i < ModelSpec::L_GDN_LAYERS; ++i) {
        if (gdn_state_owner_[i] == i) {
            GdnStateMode lm = gdn_layer_mode(cfg_.gdn_mode, i);
            size_t per_layer_st = (size_t)cfg_.max_batch * gdn_state_bytes_per_seq_layer(lm);
            size_t per_layer_sc = (size_t)cfg_.max_batch * gdn_scale_bytes_per_seq_layer(lm);
            gdn_state_bytes_ += per_layer_st;
            gdn_scale_bytes_ += per_layer_sc;
            max_st_b = std::max(max_st_b, per_layer_st);
            max_sc_b = std::max(max_sc_b, per_layer_sc);
            MC_CUDA_CHECK(cudaMalloc(&d_gdn_state_[i], per_layer_st));
            if (per_layer_sc > 0) MC_CUDA_CHECK(cudaMalloc(&d_gdn_scale_[i], per_layer_sc));
        }
        MC_CUDA_CHECK(cudaMalloc(&d_gdn_conv_[i], per_layer_cv));
        MC_CUDA_CHECK(cudaMalloc(&d_gdn_conv_wT_[i], 4ull * 8192ull * sizeof(__nv_bfloat16)));
    }
    for (int i = 0; i < ModelSpec::L_GDN_LAYERS; ++i) {
        d_gdn_state_[i] = d_gdn_state_[gdn_state_owner_[i]];
        d_gdn_scale_[i] = d_gdn_scale_[gdn_state_owner_[i]];
    }
    if (cfg_.gdn_share_group > 1 && cfg_.gdn_share_mode == 2 && max_st_b > 0) {
        MC_CUDA_CHECK(cudaMalloc(&d_gdn_dummy_state_, max_st_b));
        if (max_sc_b > 0) MC_CUDA_CHECK(cudaMalloc(&d_gdn_dummy_scale_, max_sc_b));
    }
    // Pre-transpose gdn_conv_w [8192,4] -> [4,8192] (FP16 when conv_fp8 for native __hfma2!) & router/sh_gate -> FP16!
    for (int i = 0; i < ModelSpec::L_LAYERS; ++i) {
        const auto& lay = weights_.layers[i];
        if (!lay.is_full_attn) {
            int gi = ModelSpec::gdn_idx(i);
            if (cfg_.gdn_conv_fp8) {
                k_transpose_conv_w_fp16<<<8192 / 256, 256, 0, stream_>>>(
                    lay.gdn_conv_w, reinterpret_cast<__half*>(d_gdn_conv_wT_[gi]));
            } else {
                k_transpose_conv_w<<<8192 / 256, 256, 0, stream_>>>(lay.gdn_conv_w, d_gdn_conv_wT_[gi]);
            }
        }
        k_bf16_to_fp16_inplace<<<(256 * 2048) / 256, 256, 0, stream_>>>(lay.moe_router_w, 256 * 2048);
        k_bf16_to_fp16_inplace<<<2048 / 256, 256, 0, stream_>>>(lay.moe_sh_gate_w, 2048);
    }
    MC_CUDA_CHECK(cudaMalloc(&d_conv_ring_head_, cfg_.max_batch * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMemset(d_conv_ring_head_, 0, cfg_.max_batch * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // 5 & 6. Aliased Shared Scratch Arena (Vision temp buffers & LM temp buffers never overlap!)
    size_t vp = cfg_.max_vision_patches;
    size_t vp_mrg = vp / 4;
    size_t maxT = std::max(cfg_.max_prefill_tokens, cfg_.max_batch);
    size_t maxB = cfg_.max_batch;
    size_t maxTiles = 256 + maxT * 2;

    // Permanent Vision output buffer (sized for full max_prefill_tokens decoupled cbatch refill!)
    vis_out_cap_tokens_ = std::max(vp_mrg, (size_t)cfg_.max_prefill_tokens);
    MC_CUDA_CHECK(cudaMalloc(&d_vis_out_, vis_out_cap_tokens_ * 2048 * 2));
    // Permanent small metadata buffers
    MC_CUDA_CHECK(cudaMalloc(&d_vis_pos_ids_,  vp * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_vis_cu_seq_,   (vp + 1) * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_vis_tile_seq_, vp * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_vis_tile_q_,   vp * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_vis_win_idx_,  vp * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_vis_mrg_idx_,  vp * sizeof(int32_t)));

    MC_CUDA_CHECK(cudaMalloc(&d_input_ids_,    maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_vis_slot_idx_, maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_pos_t_,        maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_pos_h_,        maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_pos_w_,        maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_kv_page_id_,   maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_kv_page_off_,  maxT * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_seq_starts_,   maxB * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_seq_lens_,     maxB * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_seq_slots_,    maxB * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_qo_indptr_,    (maxB + 1) * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_kv_indptr_,    (maxB + 1) * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_kv_indices_,   (size_t)num_pages_ * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_kv_last_len_,  maxB * sizeof(int32_t)));

    // Single contiguous 1-shot Decode metadata DMA buffer: [tok, pos, pg, po, kvi, kvl, kvidx]
    dec_meta_stride_ = align_up(maxB + 4, 32);
    size_t dec_meta_ints = 6 * dec_meta_stride_ + (size_t)num_late_pages_ + 64;
    MC_CUDA_CHECK(cudaMalloc(&d_dec_meta_, dec_meta_ints * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMallocHost(&h_dec_meta_, dec_meta_ints * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMemset(d_dec_meta_, 0, dec_meta_ints * sizeof(int32_t)));
    std::memset(h_dec_meta_, 0, dec_meta_ints * sizeof(int32_t));
    if (n_early_fa_ > 0) {
        size_t early_meta_ints = 4 * dec_meta_stride_ + (size_t)num_early_pages_ + 64;
        MC_CUDA_CHECK(cudaMalloc(&d_dec_meta_early_, early_meta_ints * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMallocHost(&h_dec_meta_early_, early_meta_ints * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMemset(d_dec_meta_early_, 0, early_meta_ints * sizeof(int32_t)));
        std::memset(h_dec_meta_early_, 0, early_meta_ints * sizeof(int32_t));
    }
    if (has_vis_prune) {
        MC_CUDA_CHECK(cudaMalloc(&d_prune_ops_,     maxT * sizeof(VisPruneOp)));
        MC_CUDA_CHECK(cudaMalloc(&d_pos_t_p_,       maxT * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_pos_h_p_,       maxT * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_pos_w_p_,       maxT * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_kv_page_id_p_,  maxT * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_kv_page_off_p_, maxT * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_seq_starts_p_,  maxB * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_seq_lens_p_,    maxB * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_qo_indptr_p_,   (maxB + 1) * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_kv_indptr_p_,   (maxB + 1) * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_kv_indices_p_,  (size_t)num_late_pages_ * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_kv_last_len_p_, maxB * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_is_vis_tok_,    maxT * sizeof(uint8_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_tok_seq_id_,    maxT * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_seq_keep_vis_,  maxB * sizeof(int32_t)));
        MC_CUDA_CHECK(cudaMalloc(&d_vis_scores_,    maxT * sizeof(float)));
        MC_CUDA_CHECK(cudaMalloc(&d_vis_keep_flag_, maxT * sizeof(uint8_t)));
    }

    // Permanent tiny control buffers (never aliased!)
    MC_CUDA_CHECK(cudaMalloc(&d_exp_cnt_,    256 * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMemset(d_exp_cnt_, 0,  256 * sizeof(int32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_dummy_sf_,   256));
    MC_CUDA_CHECK(cudaMemset(d_dummy_sf_, 0, 256));
    MC_CUDA_CHECK(cudaMalloc(&d_dummy_bias_, 17216 * sizeof(__nv_bfloat16)));
    MC_CUDA_CHECK(cudaMemset(d_dummy_bias_, 0, 17216 * sizeof(__nv_bfloat16)));

    // Compute Vision arena size & LM arena size (with intra-Vision & intra-LM phase aliasing!)
    // V10 L2-Hot Prefix [0, off_l2_pin_end):
    //   [d_moe_accum_dec_ (3/6 MiB) | d_moe_act_dec_fp4_+sf (1.8 MiB) | d_x_[:maxB] (3 MiB)]
    //   100% CONTIGUOUS with ZERO Prefill-size gap -> hitRatio = 1.000 inside RTX 5090 96 MiB L2!
    auto bump = [](size_t& cur, size_t bytes) {
        cur = align_up(cur, 256);
        size_t off = cur;
        cur += bytes;
        return off;
    };
    size_t persist_cur = 0;
    size_t acc_dec_elem_b     = (cfg_.moe_w4a4 && cfg_.moe_accum_fp16) ? sizeof(__half) : sizeof(float);
    size_t off_moe_accum_dec  = bump(persist_cur, maxB * 2048 * acc_dec_elem_b);
    size_t off_moe_act_dec_f4 = bump(persist_cur, maxB * 8 * 256);
    size_t off_moe_act_dec_sf = bump(persist_cur, maxB * 8 * 32);

    size_t v_cur = persist_cur;
    size_t off_vis_pv     = bump(v_cur, (size_t)3 * 14 * vp * 14 * 2);
    size_t off_vis_patch  = bump(v_cur, vp * 588 * 2);
    size_t off_vis_h      = bump(v_cur, vp * 1152 * 2);
    size_t off_vis_h2     = bump(v_cur, vp * 1152 * 2);
    size_t off_vis_norm   = bump(v_cur, vp * 1152 * 2);
    size_t off_vis_attn   = bump(v_cur, vp * 1152 * 2);
    size_t off_vis_mrg_in = bump(v_cur, vp_mrg * 4608 * 2);
    size_t off_vis_mrg_h  = bump(v_cur, vp_mrg * 4608 * 2);
    size_t qkv_fp8_need   = align_up(vp * 16 * 96, 256) + align_up(vp * 16 * 96, 256) + align_up(vp * 16 * 72, 256);
    if (v_cur - off_vis_mrg_in < qkv_fp8_need) v_cur = off_vis_mrg_in + qkv_fp8_need;
    size_t off_vis_q      = bump(v_cur, vp * ModelSpec::V_MLP_PAD);
    size_t vis_sf_mx_sz   = std::max(sf_swizzled_bytes(vp, ModelSpec::V_MLP_PAD, 32), sf_swizzled_bytes(vp_mrg, 17216, 32));
    size_t vis_sf_fp4_sz  = std::max(sf_swizzled_bytes(vp, ModelSpec::V_MLP_PAD, 16), sf_swizzled_bytes(vp_mrg, 17216, 16));
    size_t off_vis_sf_mx  = bump(v_cur, vis_sf_mx_sz);
    size_t off_vis_sf_fp4 = bump(v_cur, vis_sf_fp4_sz);
    // Alias d_vis_qkv_ and d_vis_mlp_ (never live at the same time -> saves 108 MiB!)
    size_t v_phase = v_cur;
    size_t v_p1 = v_phase;
    size_t off_vis_qkv = bump(v_p1, vp * 3456 * 2);
    size_t v_p2 = v_phase;
    size_t off_vis_mlp = bump(v_p2, vp * ModelSpec::V_MLP_PAD * 2);
    v_cur = std::max(v_p1, v_p2);

    // Put d_x_ IMMEDIATELY after persist_cur so d_x_[:maxB] is contiguous with d_moe_accum_dec_ + d_moe_act_dec_!
    size_t l_cur = persist_cur;
    size_t off_x          = bump(l_cur, maxT * 2048 * 2);
    size_t off_l2_pin_end = off_x + maxB * 2048 * 2; // Exact Decode hot set (~7.8 MiB @ B=768 -> hitRatio = 1.000!)
    size_t off_norm       = bump(l_cur, maxT * 2048 * 2);
    size_t off_lm_q       = bump(l_cur, maxT * 4096);
    size_t lm_sf_mx_sz    = sf_swizzled_bytes(maxT, 4096, 32);
    size_t lm_sf_fp4_sz   = sf_swizzled_bytes(maxT, 4096, 16);
    size_t off_lm_sf_mx   = bump(l_cur, lm_sf_mx_sz);
    size_t off_lm_sf_fp4  = bump(l_cur, lm_sf_fp4_sz);
    size_t off_proj_out   = bump(l_cur, maxT * 2048 * 2);
    size_t off_last_h     = bump(l_cur, maxB * 2048 * 2);
    size_t off_head_x_q   = bump(l_cur, maxB * 2048);
    size_t head_sf_sz     = sf_swizzled_bytes(maxB, 2048, 16);
    size_t off_head_x_sf  = bump(l_cur, head_sf_sz);
    size_t off_best_id    = bump(l_cur, maxB * sizeof(int32_t));
    size_t off_best_val   = bump(l_cur, maxB * sizeof(float));
    size_t l_phase_base = l_cur;
    // Phase A: GDN
    size_t p_gdn = l_phase_base;
    size_t off_gdn_in     = bump(p_gdn, maxT * 12352 * 2);
    size_t off_gdn_qkv_c  = bump(p_gdn, maxT * 8192 * 2);
    size_t off_gdn_out    = bump(p_gdn, maxT * 4096 * 2);
    // Phase B: Full Attention (aliases Phase A! d_fa_gate_ eliminated via direct qkv read!)
    size_t p_fa = l_phase_base;
    size_t off_fa_qkv     = bump(p_fa, maxT * 9216 * 2);
    size_t off_fa_q       = bump(p_fa, maxT * 4096 * 2);
    size_t off_fa_out     = bump(p_fa, maxT * 4096 * 2);
    // Phase C: MoE (aliases Phase A & B!)
    size_t p_moe = l_phase_base;
    size_t off_router_lgt = bump(p_moe, maxT * 256 * 2);
    size_t off_topk_idx   = bump(p_moe, maxT * 8 * sizeof(int32_t));
    size_t off_topk_w     = bump(p_moe, maxT * 8 * sizeof(float));
    size_t off_exp_off    = bump(p_moe, 257 * sizeof(int32_t));
    size_t off_exp_cur    = bump(p_moe, 256 * sizeof(int32_t));
    size_t off_moe_tiles  = bump(p_moe, maxTiles * sizeof(MoeWorkTile));
    size_t off_num_tiles  = bump(p_moe, sizeof(int32_t));
    size_t off_sorted_tok = bump(p_moe, maxT * 8 * sizeof(int32_t));
    size_t off_sorted_w   = bump(p_moe, maxT * 8 * sizeof(float));
    size_t off_moe_act    = bump(p_moe, maxT * 8 * 512 * 2);
    size_t off_moe_x_fp4  = bump(p_moe, maxT * 1024);
    size_t off_moe_x_sf   = bump(p_moe, maxT * 128);
    size_t off_moe_accum  = bump(p_moe, maxT * 2048 * sizeof(float));
    size_t off_sh_gu      = bump(p_moe, maxT * 1024 * 2);
    size_t off_sh_act     = bump(p_moe, maxT * 512 * 2);
    size_t off_sh_act_sf  = bump(p_moe, sf_swizzled_bytes(maxT, 512, 16));
    size_t off_sh_out     = bump(p_moe, maxT * 2048 * 2);
    size_t off_sh_gate_f32= bump(p_moe, maxT * sizeof(float));
    // Phase D: LM Head (V11 L2-Hot 32768 chunk = 64 MiB @ B=1024 fits in 96 MiB L2 & aliases p_gdn -> 0 extra VRAM!)
    size_t p_head = l_phase_base;
    size_t off_head_chunk = bump(p_head, maxB * 32768 * 2);

    scratch_arena_bytes_ = std::max({v_cur, p_gdn, p_fa, p_moe, p_head});
    MC_CUDA_CHECK(cudaMalloc(&d_scratch_arena_, scratch_arena_bytes_));
    // Zero-init arena once so d_moe_accum_dec_ & swizzled SF padding rows NEVER hold garbage/NaNs!
    MC_CUDA_CHECK(cudaMemset(d_scratch_arena_, 0, scratch_arena_bytes_));
    auto at_arena = [&](size_t off) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(d_scratch_arena_) + off;
    };

    d_moe_accum_dec_   = static_cast<void*>(at_arena(off_moe_accum_dec));
    d_moe_act_dec_fp4_ = at_arena(off_moe_act_dec_f4);
    d_moe_act_dec_sf_  = at_arena(off_moe_act_dec_sf);

    // Pin 100% of Decode hot working set [d_moe_accum_dec_, d_moe_act_dec_, d_x_[:maxB]] with hitRatio = 1.000!
    // Everything outside (single-use MoE weights & GDN states) automatically streams (evict-first)!
    l2_pin_bytes_ = 0;
    if (cfg_.l2_pin_mb > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cfg_.device_id) == cudaSuccess &&
            prop.persistingL2CacheMaxSize > 0 && prop.accessPolicyMaxWindowSize > 0) {
            size_t want_pin = (size_t)cfg_.l2_pin_mb * 1024ull * 1024ull;
            size_t pin_limit = std::min<size_t>(prop.persistingL2CacheMaxSize, want_pin);
            size_t win_bytes = std::min<size_t>(prop.accessPolicyMaxWindowSize, off_l2_pin_end);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_limit) == cudaSuccess) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr  = d_scratch_arena_;
                attr.accessPolicyWindow.num_bytes = win_bytes;
                attr.accessPolicyWindow.hitRatio  = std::min(1.0f, (float)pin_limit / (float)std::max<size_t>(win_bytes, 1));
                attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
                if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                    l2_pin_bytes_ = std::min(pin_limit, win_bytes);
                } else {
                    cudaGetLastError();
                }
            } else {
                cudaGetLastError();
            }
        }
    }

    d_vis_pv_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_pv));
    d_vis_patch_  = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_patch));
    d_vis_h_      = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_h));
    d_vis_h2_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_h2));
    d_vis_norm_   = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_norm));
    d_vis_qkv_    = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_qkv));
    d_vis_attn_   = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_attn));
    d_vis_mlp_    = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_mlp));
    d_vis_mrg_in_ = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_mrg_in));
    d_vis_mrg_h_  = reinterpret_cast<__nv_bfloat16*>(at_arena(off_vis_mrg_h));
    d_vis_qkv_fp8_= at_arena(off_vis_mrg_in); // V14 aliases mrg_in+h_ (unused during layers 0..26 -> 0 extra VRAM!)
    MC_CUDA_CHECK(cudaMallocHost(&h_vis_pv_pin_, (size_t)3 * 14 * vp * 14 * sizeof(__nv_bfloat16)));
    d_vis_q_      = at_arena(off_vis_q);
    d_vis_sf_mx_  = at_arena(off_vis_sf_mx);
    d_vis_sf_fp4_ = at_arena(off_vis_sf_fp4);

    d_x_          = reinterpret_cast<__nv_bfloat16*>(at_arena(off_x));
    d_norm_       = reinterpret_cast<__nv_bfloat16*>(at_arena(off_norm));
    d_lm_q_       = at_arena(off_lm_q);
    d_lm_sf_mx_   = at_arena(off_lm_sf_mx);
    d_lm_sf_fp4_  = at_arena(off_lm_sf_fp4);
    d_proj_out_   = reinterpret_cast<__nv_bfloat16*>(at_arena(off_proj_out));
    d_last_h_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_last_h));
    d_head_x_q_   = at_arena(off_head_x_q);
    d_head_x_sf_  = at_arena(off_head_x_sf);
    d_best_id_    = reinterpret_cast<int32_t*>(at_arena(off_best_id));
    d_best_val_   = reinterpret_cast<float*>(at_arena(off_best_val));

    d_gdn_in_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_gdn_in));
    d_gdn_qkv_c_  = reinterpret_cast<__nv_bfloat16*>(at_arena(off_gdn_qkv_c));
    d_gdn_out_    = reinterpret_cast<__nv_bfloat16*>(at_arena(off_gdn_out));
    d_fa_qkv_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_fa_qkv));
    d_fa_q_       = reinterpret_cast<__nv_bfloat16*>(at_arena(off_fa_q));
    d_fa_out_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_fa_out));

    d_router_lgt_ = reinterpret_cast<__half*>(at_arena(off_router_lgt));
    d_topk_idx_   = reinterpret_cast<int32_t*>(at_arena(off_topk_idx));
    d_topk_w_     = reinterpret_cast<float*>(at_arena(off_topk_w));
    d_exp_off_    = reinterpret_cast<int32_t*>(at_arena(off_exp_off));
    d_exp_cur_    = reinterpret_cast<int32_t*>(at_arena(off_exp_cur));
    d_moe_tiles_  = reinterpret_cast<void*>(at_arena(off_moe_tiles));
    d_num_tiles_  = reinterpret_cast<int32_t*>(at_arena(off_num_tiles));
    d_sorted_tok_ = reinterpret_cast<int32_t*>(at_arena(off_sorted_tok));
    d_sorted_w_   = reinterpret_cast<float*>(at_arena(off_sorted_w));
    d_moe_act_    = reinterpret_cast<__half*>(at_arena(off_moe_act));
    // W4A4 act_fp4 (maxT*8*256B) + act_sf (maxT*8*32B) fits 3.5x inside d_moe_act_ (maxT*8*1024B)!
    d_moe_act_fp4_= reinterpret_cast<uint8_t*>(at_arena(off_moe_act));
    d_moe_act_sf_ = d_moe_act_fp4_ + align_up((size_t)maxT * 8 * 256, 256);
    d_moe_x_fp4_  = at_arena(off_moe_x_fp4);
    d_moe_x_sf_   = at_arena(off_moe_x_sf);
    d_moe_accum_  = reinterpret_cast<float*>(at_arena(off_moe_accum));
    d_sh_gu_      = reinterpret_cast<__nv_bfloat16*>(at_arena(off_sh_gu));
    d_sh_act_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_sh_act));
    d_sh_act_q_   = at_arena(off_sh_act); // aliases d_sh_act_ (512B/row fits 2x inside 1024B/row!)
    d_sh_act_sf_  = at_arena(off_sh_act_sf);
    d_sh_out_     = reinterpret_cast<__nv_bfloat16*>(at_arena(off_sh_out));
    d_sh_gate_f32_= reinterpret_cast<float*>(at_arena(off_sh_gate_f32));
    d_head_chunk_ = reinterpret_cast<__nv_bfloat16*>(at_arena(off_head_chunk));

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    std::cout << "[Engine] Initialized | gdn_mode=" << gdn_mode_name(cfg_.gdn_mode)
              << (cfg_.gdn_conv_fp8 ? "+conv8" : "")
              << " | gdn_pre=" << (cfg_.gdn_chunk_prefill ? "chunk32_tc" : "seq")
              << " | moe=" << (cfg_.moe_w4a4 ? "w4a4_1676T" : "w4a16_419T")
              << (cfg_.moe_sh_overlap ? "+sh2s" : "")
              << ((cfg_.moe_w4a4 && cfg_.moe_accum_fp16) ? "+acc16" : "")
              << (cfg_.moe_tile64_dec ? "+t64" : "")
              << " | fa=" << ((cfg_.kv_fp8 && cfg_.fa_sm120_dec) ? "sm120_tc838T" : (cfg_.kv_fp8 ? "fi_fp8" : "fi_bf16"))
              << " | lm_head=" << (weights_.lm_head.fmt == LF_NVFP4 ? "nvfp4" : "mxfp8")
              << (has_vis_prune ? (std::string(" | vis_prune=L") + std::to_string(cfg_.vis_prune_layer) + "_" +
                                   vis_prune_mode_name(cfg_.vis_prune_mode) + "(efa=" + std::to_string(n_early_fa_) +
                                   ",late=" + std::to_string(late_max_seq_len_) + ")") : "")
              << " | L2_pin=" << std::fixed << std::setprecision(1) << (l2_pin_bytes_ / 1048576.0) << "MiB"
              << " | max_batch=" << cfg_.max_batch
              << " | weights=" << std::setprecision(2) << weights_.total_gpu_bytes / 1073741824.0 << " GiB"
              << " | gdn_state=" << (gdn_state_bytes_ + gdn_scale_bytes_ + gdn_conv_bytes_) / 1048576.0 << " MiB"
              << " | kv_cache=" << kv_cache_bytes_ / 1048576.0 << " MiB"
              << " | VRAM used=" << (tot_b - free_b) / 1073741824.0 << "/" << tot_b / 1073741824.0 << " GiB\n";
}

void MiniCpmV47Engine::destroy() {
    auto safe_free = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    safe_free(d_inv_freq_);
    for (int i = 0; i < ModelSpec::L_FULL_LAYERS; ++i) {
        if (fa_kv_owner_[i] == i) { safe_free(d_k_cache_[i]); safe_free(d_v_cache_[i]); }
        else { d_k_cache_[i] = nullptr; d_v_cache_[i] = nullptr; }
    }
    for (int i = 0; i < ModelSpec::L_GDN_LAYERS; ++i) {
        if (gdn_state_owner_[i] == i) { safe_free(d_gdn_state_[i]); safe_free(d_gdn_scale_[i]); }
        else { d_gdn_state_[i] = nullptr; d_gdn_scale_[i] = nullptr; }
        safe_free(d_gdn_conv_[i]);  safe_free(d_gdn_conv_wT_[i]);
    }
    safe_free(d_gdn_dummy_state_);
    safe_free(d_gdn_dummy_scale_);
    safe_free(d_conv_ring_head_);
    d_moe_accum_dec_ = nullptr; // inside d_scratch_arena_!
    d_moe_act_dec_fp4_ = d_moe_act_dec_sf_ = nullptr;
    d_sh_act_q_ = d_sh_act_sf_ = nullptr;
    safe_free(d_dec_meta_);
    if (h_dec_meta_) { cudaFreeHost(h_dec_meta_); h_dec_meta_ = nullptr; }
    safe_free(d_dec_meta_early_);
    if (h_dec_meta_early_) { cudaFreeHost(h_dec_meta_early_); h_dec_meta_early_ = nullptr; }
    dec_meta_stride_ = 0;
    safe_free(d_prune_ops_); safe_free(d_pos_t_p_); safe_free(d_pos_h_p_); safe_free(d_pos_w_p_);
    safe_free(d_kv_page_id_p_); safe_free(d_kv_page_off_p_);
    safe_free(d_seq_starts_p_); safe_free(d_seq_lens_p_);
    safe_free(d_qo_indptr_p_); safe_free(d_kv_indptr_p_); safe_free(d_kv_indices_p_); safe_free(d_kv_last_len_p_);
    safe_free(d_is_vis_tok_); safe_free(d_tok_seq_id_); safe_free(d_seq_keep_vis_);
    safe_free(d_vis_scores_); safe_free(d_vis_keep_flag_);
    if (l2_pin_bytes_ > 0) { cudaCtxResetPersistingL2Cache(); l2_pin_bytes_ = 0; }
    safe_free(d_scratch_arena_);
    scratch_arena_bytes_ = 0;
    vis_out_cap_tokens_ = 0;
    safe_free(d_exp_cnt_);
    safe_free(d_dummy_sf_);
    safe_free(d_dummy_bias_);
    safe_free(d_vis_out_);
    safe_free(d_vis_pos_ids_); safe_free(d_vis_cu_seq_); safe_free(d_vis_tile_seq_);
    safe_free(d_vis_tile_q_); safe_free(d_vis_win_idx_); safe_free(d_vis_mrg_idx_);
    if (h_vis_pv_pin_) { cudaFreeHost(h_vis_pv_pin_); h_vis_pv_pin_ = nullptr; }

    d_vis_pv_ = d_vis_patch_ = d_vis_h_ = d_vis_h2_ = d_vis_norm_ = d_vis_qkv_ = nullptr;
    d_vis_attn_ = d_vis_mlp_ = d_vis_mrg_in_ = d_vis_mrg_h_ = nullptr;
    d_vis_qkv_fp8_ = nullptr;
    d_vis_q_ = d_vis_sf_mx_ = d_vis_sf_fp4_ = nullptr;
    d_x_ = d_norm_ = d_gdn_in_ = d_gdn_qkv_c_ = d_gdn_out_ = nullptr;
    d_lm_q_ = d_lm_sf_mx_ = d_lm_sf_fp4_ = nullptr;
    d_fa_qkv_ = d_fa_q_ = d_fa_out_ = d_proj_out_ = nullptr;
    d_sh_gu_ = d_sh_act_ = d_sh_out_ = nullptr;
    d_sh_gate_f32_ = nullptr;
    d_router_lgt_ = d_moe_act_ = nullptr;
    d_moe_x_fp4_ = d_moe_x_sf_ = d_moe_act_fp4_ = d_moe_act_sf_ = nullptr;
    d_head_chunk_ = d_last_h_ = nullptr;
    d_topk_idx_ = d_exp_off_ = d_exp_cur_ = d_num_tiles_ = d_sorted_tok_ = d_best_id_ = nullptr;
    d_topk_w_ = d_sorted_w_ = d_moe_accum_ = d_best_val_ = nullptr;
    d_moe_tiles_ = nullptr; d_head_x_q_ = d_head_x_sf_ = nullptr;

    safe_free(d_input_ids_); safe_free(d_vis_slot_idx_);
    safe_free(d_pos_t_); safe_free(d_pos_h_); safe_free(d_pos_w_);
    safe_free(d_kv_page_id_); safe_free(d_kv_page_off_);
    safe_free(d_seq_starts_); safe_free(d_seq_lens_); safe_free(d_seq_slots_);
    safe_free(d_qo_indptr_); safe_free(d_kv_indptr_); safe_free(d_kv_indices_); safe_free(d_kv_last_len_);

    clear_gemm_cache();
    safe_free(cublas_ws_);
    safe_free(cublas_ws_sh_);
    if (lt_handle_) { cublasLtDestroy(lt_handle_); lt_handle_ = nullptr; }
    fi_ws_.destroy();
    fi_ws_prune_.destroy();
    fi_dec_ws_.destroy();
    weights_.destroy();
    if (ev_moe_fork_) { cudaEventDestroy(ev_moe_fork_); ev_moe_fork_ = nullptr; }
    if (ev_moe_join_) { cudaEventDestroy(ev_moe_join_); ev_moe_join_ = nullptr; }
    if (stream_sh_) { cudaStreamDestroy(stream_sh_); stream_sh_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
}

// ============================================================================
// Vision Encoder + vit_merger (insert_layer_id=6) + Merger
// ============================================================================
static void build_attn_tiles(
    const std::vector<int32_t>& cu_seqlens,
    std::vector<int32_t>& tile_seq_id,
    std::vector<int32_t>& tile_q_start,
    int bq = 64
) {
    tile_seq_id.clear();
    tile_q_start.clear();
    int nseq = (int)cu_seqlens.size() - 1;
    for (int s = 0; s < nseq; ++s) {
        int beg = cu_seqlens[s], end = cu_seqlens[s + 1];
        for (int q = beg; q < end; q += bq) {
            tile_seq_id.push_back(s);
            tile_q_start.push_back(q);
        }
    }
}

__nv_bfloat16* MiniCpmV47Engine::encode_vision(
    const VisionBatchInput& vb, int* out_total_vis_tokens, LayerProfile* prof,
    __nv_bfloat16* d_out_override, std::vector<uint8_t>* out_kept_mask
) {
    if (out_kept_mask) out_kept_mask->clear();
    int N = vb.total_patches;
    if (N > cfg_.max_vision_patches) {
        throw std::runtime_error("Vision patches exceed max_vision_patches");
    }
    cudaEvent_t ve0 = nullptr, ve1 = nullptr;
    auto vmark0 = [&]() { if (prof) cudaEventRecord(ve0, stream_); };
    auto vmark1 = [&](double& acc) {
        if (prof) {
            cudaEventRecord(ve1, stream_);
            cudaEventSynchronize(ve1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ve0, ve1);
            acc += ms;
        }
    };
    if (prof) { cudaEventCreate(&ve0); cudaEventCreate(&ve1); }

    // 1. Compute nearest-neighbor position_ids on host (exact match to torch.bucketize(..., right=True))
    std::vector<float> boundaries;
    constexpr int S = ModelSpec::V_POS_SIDE; // 70
    // Match torch.arange(1/70, 1.0, 1/70) in float32
    float step = 1.0f / (float)S;
    for (float b = step; b < 1.0f - 1e-7f; b += step) boundaries.push_back(b);
    std::vector<int32_t> h_pos_ids;
    h_pos_ids.reserve(N);
    std::vector<int32_t> h_cu_seq = {0};
    for (auto [h, w] : vb.target_sizes) {
        for (int r = 0; r < h; ++r) {
            float hc = (float)r / (float)h;
            int bh = (int)(std::upper_bound(boundaries.begin(), boundaries.end(), hc) - boundaries.begin());
            if (bh >= S) bh = S - 1;
            for (int c = 0; c < w; ++c) {
                float wc = (float)c / (float)w;
                int bw = (int)(std::upper_bound(boundaries.begin(), boundaries.end(), wc) - boundaries.begin());
                if (bw >= S) bw = S - 1;
                h_pos_ids.push_back(bh * S + bw);
            }
        }
        h_cu_seq.push_back(h_cu_seq.back() + h * w);
    }

    // Copy pixel_values + pos_ids + initial cu_seqlens to GPU
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_pv_, vb.pixel_values_host, (size_t)3 * 14 * N * 14 * 2, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_pos_ids_, h_pos_ids.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    std::vector<int32_t> tile_seq, tile_q;
    build_attn_tiles(h_cu_seq, tile_seq, tile_q);
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_cu_seq_, h_cu_seq.data(), h_cu_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_seq_, tile_seq.data(), tile_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_q_, tile_q.data(), tile_q.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    int num_tiles = (int)tile_seq.size();

    // 2. Patch embedding + pos_embed
    k_unpack_navit_patches<<<N, 256, 0, stream_>>>(d_vis_pv_, d_vis_patch_, N, nullptr);
    gemm_bf16(N, 1152, 588, d_vis_patch_, weights_.vis_patch_w, d_vis_h_);
    k_add_bias_and_pos_embed<<<N, 256, 0, stream_>>>(d_vis_h_, weights_.vis_patch_b, weights_.vis_pos_w, d_vis_pos_ids_, N, 1152);

    int cur_N = N;
    std::vector<std::pair<int, int>> cur_sizes = vb.target_sizes;

    auto vis_sf_for = [&](LinearFormat fmt) -> uint8_t* {
        return (fmt == LF_MXFP8) ? d_vis_sf_mx_ : d_vis_sf_fp4_;
    };
    auto launch_vis_ln_q = [&](const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                               int rows, int D, LinearFormat fmt) {
        if (fmt == LF_MXFP8) k_layernorm_quant<LF_MXFP8><<<rows, 256, 0, stream_>>>(x, w, b, d_vis_q_, d_vis_sf_mx_, rows, D, ModelSpec::V_LN_EPS);
        else                 k_layernorm_quant<LF_NVFP4><<<rows, 256, 0, stream_>>>(x, w, b, d_vis_q_, d_vis_sf_fp4_, rows, D, ModelSpec::V_LN_EPS);
    };
    auto launch_vis_bf16_q = [&](const __nv_bfloat16* x, int rows, int K, LinearFormat fmt) {
        if (fmt == LF_MXFP8) k_bf16_to_quant_vec<LF_MXFP8><<<rows, 256, 0, stream_>>>(x, d_vis_q_, d_vis_sf_mx_, rows, K);
        else                 k_bf16_to_quant_vec<LF_NVFP4><<<rows, 256, 0, stream_>>>(x, d_vis_q_, d_vis_sf_fp4_, rows, K);
    };
    auto launch_vis_gelu_q = [&](const __nv_bfloat16* x, int rows, int K, bool exact, LinearFormat fmt) {
        if (!exact) {
            if (fmt == LF_MXFP8) k_gelu_quant<false, LF_MXFP8><<<rows, 256, 0, stream_>>>(x, d_vis_q_, d_vis_sf_mx_, rows, K);
            else                 k_gelu_quant<false, LF_NVFP4><<<rows, 256, 0, stream_>>>(x, d_vis_q_, d_vis_sf_fp4_, rows, K);
        } else {
            if (fmt == LF_MXFP8) k_gelu_quant<true,  LF_MXFP8><<<rows, 256, 0, stream_>>>(x, d_vis_q_, d_vis_sf_mx_, rows, K);
            else                 k_gelu_quant<true,  LF_NVFP4><<<rows, 256, 0, stream_>>>(x, d_vis_q_, d_vis_sf_fp4_, rows, K);
        }
    };

    // 3. 27 Vision Encoder Layers (Single-Pass Fused MXFP8 / NVFP4 QMMA + Bias + Residual!)
    bool vit_pruned_contiguous = false;
    const int vis_lim = std::min(ModelSpec::V_LAYERS, std::max(1, cfg_.vis_max_layers));
    for (int l = 0; l < vis_lim; ++l) {
        if (cfg_.vis_skip_to > cfg_.vis_skip_from && l >= cfg_.vis_skip_from && l < cfg_.vis_skip_to) continue;
        if (l >= cfg_.vis_stride_from && l < ModelSpec::V_LAYERS - 1 && ((l - cfg_.vis_stride_from) & 1) == 1) continue;
        const auto& vl = weights_.vis_layers[l];
        vmark0();
        launch_vis_ln_q(d_vis_h_, vl.ln1_w, vl.ln1_b, cur_N, 1152, vl.qkv.fmt);
        vmark1(prof->vis_other_ms);
        vmark0();
        gemm_quant(cur_N, vl.qkv, d_vis_q_, vis_sf_for(vl.qkv.fmt), d_vis_qkv_, 0.0f);
        vmark1(prof->vis_gemm_ms);
        vmark0();
        dim3 agrd(num_tiles, 16);
        if (cfg_.vis_fp8_attn) {
            if (cfg_.vis_attn_v2) {
                uint8_t* q_fp8 = d_vis_qkv_fp8_;
                uint8_t* k_fp8 = q_fp8 + align_up((size_t)cur_N * 16 * 96, 256);
                uint8_t* v_fp8 = k_fp8 + align_up((size_t)cur_N * 16 * 96, 256);
                k_vis_qkv_to_fp8_hm<<<cur_N, 192, 0, stream_>>>(d_vis_qkv_, q_fp8, k_fp8, v_fp8, cur_N);
                k_vision_packed_attn_sm120_fp8_v2<<<agrd, 128, 0, stream_>>>(
                    q_fp8, k_fp8, v_fp8, d_vis_cu_seq_, d_vis_tile_seq_, d_vis_tile_q_, d_vis_attn_, num_tiles, cur_N);
            } else {
                k_vision_packed_attn_sm120_fp8<<<agrd, 128, 0, stream_>>>(
                    d_vis_qkv_, d_vis_cu_seq_, d_vis_tile_seq_, d_vis_tile_q_, d_vis_attn_, num_tiles);
            }
        } else {
            k_vision_packed_attn_tc_bf16<<<agrd, 128, 0, stream_>>>(
                d_vis_qkv_, d_vis_cu_seq_, d_vis_tile_seq_, d_vis_tile_q_, d_vis_attn_, num_tiles, nullptr);
        }
        vmark1(prof->vis_attn_ms);
        vmark0();
        launch_vis_bf16_q(d_vis_attn_, cur_N, 1152, vl.o.fmt);
        vmark1(prof->vis_other_ms);
        vmark0();
        gemm_quant(cur_N, vl.o, d_vis_q_, vis_sf_for(vl.o.fmt), d_vis_h_, 1.0f);
        vmark1(prof->vis_gemm_ms);

        vmark0();
        launch_vis_ln_q(d_vis_h_, vl.ln2_w, vl.ln2_b, cur_N, 1152, vl.fc1.fmt);
        vmark1(prof->vis_other_ms);
        vmark0();
        gemm_quant(cur_N, vl.fc1, d_vis_q_, vis_sf_for(vl.fc1.fmt), d_vis_mlp_, 0.0f);
        vmark1(prof->vis_gemm_ms);
        vmark0();
        launch_vis_gelu_q(d_vis_mlp_, cur_N, vl.fc2.K, false, vl.fc2.fmt);
        vmark1(prof->vis_other_ms);
        vmark0();
        gemm_quant(cur_N, vl.fc2, d_vis_q_, vis_sf_for(vl.fc2.fmt), d_vis_h_, 1.0f);
        vmark1(prof->vis_gemm_ms);

        // V14 ViT Mid-Layer 2x2 Super-Patch Salience Pruning (keeps full 4x resolution on foreground!)
        if (!vb.use_vit_merger && cfg_.vit_prune_layer > 0 && cfg_.vit_prune_ratio > 1 &&
            l == cfg_.vit_prune_layer - 1 && !vit_pruned_contiguous) {
            int ncrops = (int)cur_sizes.size();
            std::vector<int32_t> h_cbase(ncrops), h_ch(ncrops), h_cw(ncrops), h_cspb(ncrops);
            int pb = 0, spb = 0;
            for (int ci = 0; ci < ncrops; ++ci) {
                h_cbase[ci] = pb;
                h_ch[ci]    = cur_sizes[ci].first;
                h_cw[ci]    = cur_sizes[ci].second;
                h_cspb[ci]  = spb;
                pb  += h_ch[ci] * h_cw[ci];
                spb += (h_ch[ci] / 2) * (h_cw[ci] / 2);
            }
            // Reuse d_vis_qkv_fp8_ (free between layers!) for tiny crop metadata + super-patch scores!
            int32_t* d_cb   = reinterpret_cast<int32_t*>(d_vis_qkv_fp8_);
            int32_t* d_ch   = d_cb   + align_up(ncrops, 64);
            int32_t* d_cw   = d_ch   + align_up(ncrops, 64);
            int32_t* d_cspb = d_cw   + align_up(ncrops, 64);
            float*   d_spsc = reinterpret_cast<float*>(d_cspb + align_up(ncrops, 64));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_cb,   h_cbase.data(), ncrops * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_ch,   h_ch.data(),    ncrops * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_cw,   h_cw.data(),    ncrops * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_cspb, h_cspb.data(),  ncrops * 4, cudaMemcpyHostToDevice, stream_));
            k_vit_score_superpatches<<<ncrops, 256, 0, stream_>>>(
                d_vis_h_, d_cb, d_ch, d_cw, d_cspb, d_spsc, ncrops);
            std::vector<float> h_spsc(spb);
            MC_CUDA_CHECK(cudaMemcpyAsync(h_spsc.data(), d_spsc, spb * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            MC_CUDA_CHECK(cudaStreamSynchronize(stream_));

            std::vector<uint8_t> kept_mask(spb, 0);
            std::vector<int32_t> h_kidx;
            h_kidx.reserve(cur_N);
            h_cu_seq.clear();
            h_cu_seq.push_back(0);
            for (int ci = 0; ci < ncrops; ++ci) {
                int H = h_ch[ci], W = h_cw[ci], mh = H / 2, mw = W / 2;
                int nsp = mh * mw;
                int ksp = std::max(1, (nsp + cfg_.vit_prune_ratio - 1) / cfg_.vit_prune_ratio);
                std::vector<int> ord(nsp);
                std::iota(ord.begin(), ord.end(), 0);
                std::nth_element(ord.begin(), ord.begin() + ksp, ord.end(), [&](int a, int b) {
                    return h_spsc[h_cspb[ci] + a] > h_spsc[h_cspb[ci] + b];
                });
                ord.resize(ksp);
                std::sort(ord.begin(), ord.end()); // preserve ascending 2D spatial order!
                for (int sp : ord) {
                    kept_mask[h_cspb[ci] + sp] = 1;
                    int r = sp / mw, c = sp - r * mw;
                    int b0 = h_cbase[ci];
                    h_kidx.push_back(b0 + (2 * r + 0) * W + (2 * c + 0));
                    h_kidx.push_back(b0 + (2 * r + 0) * W + (2 * c + 1));
                    h_kidx.push_back(b0 + (2 * r + 1) * W + (2 * c + 0));
                    h_kidx.push_back(b0 + (2 * r + 1) * W + (2 * c + 1));
                }
                h_cu_seq.push_back(h_cu_seq.back() + ksp * 4);
            }
            int new_N = (int)h_kidx.size();
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_win_idx_, h_kidx.data(), new_N * 4, cudaMemcpyHostToDevice, stream_));
            k_gather_rows_bf16<<<new_N, 256, 0, stream_>>>(d_vis_h_, d_vis_win_idx_, d_vis_h2_, new_N, 1152);
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_h_, d_vis_h2_, (size_t)new_N * 1152 * 2, cudaMemcpyDeviceToDevice, stream_));
            cur_N = new_N;
            build_attn_tiles(h_cu_seq, tile_seq, tile_q);
            num_tiles = (int)tile_seq.size();
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_cu_seq_,   h_cu_seq.data(), h_cu_seq.size() * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_seq_, tile_seq.data(), tile_seq.size() * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_q_,   tile_q.data(),   tile_q.size() * 4,   cudaMemcpyHostToDevice, stream_));
            vit_pruned_contiguous = true;
            if (out_kept_mask) *out_kept_mask = std::move(kept_mask);
        }

        if (vb.use_vit_merger && l == cfg_.vis_merger_layer) {
            const auto& vm = weights_.vit_merger;
            std::vector<int32_t> h_widx;
            h_widx.reserve(cur_N);
            int base_tok = 0;
            for (auto [h, w] : cur_sizes) {
                int wh = h / 2, ww = w / 2;
                for (int r = 0; r < wh; ++r) {
                    for (int c = 0; c < ww; ++c) {
                        h_widx.push_back(base_tok + (2 * r + 0) * w + (2 * c + 0));
                        h_widx.push_back(base_tok + (2 * r + 0) * w + (2 * c + 1));
                        h_widx.push_back(base_tok + (2 * r + 1) * w + (2 * c + 0));
                        h_widx.push_back(base_tok + (2 * r + 1) * w + (2 * c + 1));
                    }
                }
                base_tok += h * w;
            }
            int num_win = cur_N / 4;
            std::vector<int32_t> h_wcu(num_win + 1), h_wtseq(num_win), h_wtq(num_win);
            for (int wi = 0; wi <= num_win; ++wi) h_wcu[wi] = wi * 4;
            for (int wi = 0; wi < num_win; ++wi) { h_wtseq[wi] = wi; h_wtq[wi] = wi * 4; }

            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_win_idx_, h_widx.data(), cur_N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_cu_seq_, h_wcu.data(), (num_win + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_seq_, h_wtseq.data(), num_win * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_q_, h_wtq.data(), num_win * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

            k_layernorm_bf16<<<cur_N, 256, 0, stream_>>>(
                d_vis_h_, vm.ln1_w, vm.ln1_b, d_vis_norm_, cur_N, 1152, ModelSpec::V_LN_EPS, nullptr);
            k_gather_rows_bf16<<<cur_N, 256, 0, stream_>>>(d_vis_norm_, d_vis_win_idx_, d_vis_h2_, cur_N, 1152);
            launch_vis_bf16_q(d_vis_h2_, cur_N, 1152, vm.qkv.fmt);
            gemm_quant(cur_N, vm.qkv, d_vis_q_, vis_sf_for(vm.qkv.fmt), d_vis_qkv_, 0.0f);
            dim3 wgrd(num_win, 16);
            k_vision_packed_attn_bf16<<<wgrd, 128, 0, stream_>>>(
                d_vis_qkv_, nullptr, d_vis_cu_seq_, d_vis_tile_seq_, d_vis_tile_q_, d_vis_attn_, num_win, nullptr);
            launch_vis_bf16_q(d_vis_attn_, cur_N, 1152, vm.o.fmt);
            k_gather_rows_bf16<<<cur_N, 256, 0, stream_>>>(d_vis_h_, d_vis_win_idx_, d_vis_h2_, cur_N, 1152);
            gemm_quant(cur_N, vm.o, d_vis_q_, vis_sf_for(vm.o.fmt), d_vis_h2_, 1.0f);

            k_window4_mean_bf16<<<num_win, 256, 0, stream_>>>(d_vis_h2_, d_vis_h_, num_win, 1152);
            launch_vis_ln_q(d_vis_h2_, vm.pre_ln_w, vm.pre_ln_b, num_win, 4608, vm.l1.fmt);
            gemm_quant(num_win, vm.l1, d_vis_q_, vis_sf_for(vm.l1.fmt), d_vis_mlp_, 0.0f);
            launch_vis_gelu_q(d_vis_mlp_, num_win, 17216, false, vm.l2.fmt);
            gemm_quant(num_win, vm.l2, d_vis_q_, vis_sf_for(vm.l2.fmt), d_vis_h_, 1.0f);

            cur_N = num_win;
            h_cu_seq.clear();
            h_cu_seq.push_back(0);
            for (auto& hw : cur_sizes) {
                hw.first  /= 2;
                hw.second /= 2;
                h_cu_seq.push_back(h_cu_seq.back() + hw.first * hw.second);
            }
            build_attn_tiles(h_cu_seq, tile_seq, tile_q);
            num_tiles = (int)tile_seq.size();
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_cu_seq_, h_cu_seq.data(), h_cu_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_seq_, tile_seq.data(), tile_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_tile_q_, tile_q.data(), tile_q.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        }
    }

    // 4. post_layernorm -> MiniCPMV4_7Merger (Fused MXFP8 / NVFP4 QMMA!)
    k_layernorm_bf16<<<cur_N, 256, 0, stream_>>>(d_vis_h_, weights_.vis_post_ln_w, weights_.vis_post_ln_b, d_vis_h2_, cur_N, 1152, ModelSpec::V_LN_EPS);

    std::vector<int32_t> h_midx;
    h_midx.reserve(cur_N);
    if (vit_pruned_contiguous) {
        for (int idx = 0; idx < cur_N; ++idx) h_midx.push_back(idx);
    } else {
        int base_tok = 0;
        for (auto [h, w] : cur_sizes) {
            int mh = h / 2, mw = w / 2;
            for (int r = 0; r < mh; ++r) {
                for (int c = 0; c < mw; ++c) {
                    h_midx.push_back(base_tok + (2 * r + 0) * w + (2 * c + 0));
                    h_midx.push_back(base_tok + (2 * r + 0) * w + (2 * c + 1));
                    h_midx.push_back(base_tok + (2 * r + 1) * w + (2 * c + 0));
                    h_midx.push_back(base_tok + (2 * r + 1) * w + (2 * c + 1));
                }
            }
            base_tok += h * w;
        }
    }
    int out_N = cur_N / 4;
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_mrg_idx_, h_midx.data(), cur_N * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    k_merger_gather4_bf16<<<out_N, 256, 0, stream_>>>(d_vis_h2_, d_vis_mrg_idx_, d_vis_mrg_in_, out_N, 1152);
    launch_vis_ln_q(d_vis_mrg_in_, weights_.merger.pre_ln_w, weights_.merger.pre_ln_b, out_N, 4608, weights_.merger.l1.fmt);
    gemm_quant(out_N, weights_.merger.l1, d_vis_q_, vis_sf_for(weights_.merger.l1.fmt), d_vis_mrg_in_, 0.0f);
    launch_vis_gelu_q(d_vis_mrg_in_, out_N, 4608, true, weights_.merger.l2.fmt);
    __nv_bfloat16* vis_dst = d_out_override ? d_out_override : d_vis_out_;
    gemm_quant(out_N, weights_.merger.l2, d_vis_q_, vis_sf_for(weights_.merger.l2.fmt), vis_dst, 0.0f);

    if (prof) { cudaEventDestroy(ve0); cudaEventDestroy(ve1); }
    if (out_total_vis_tokens) *out_total_vis_tokens = out_N;
    return vis_dst;
}

// ============================================================================
// Exact Canvas M-RoPE (matches MiniCPMV4_7Model.get_rope_index)
// ============================================================================
void MiniCpmV47Engine::compute_canvas_mrope(
    const std::vector<int32_t>& input_ids,
    const std::vector<int32_t>& mm_token_type_ids,
    const std::vector<std::pair<int, int>>& target_sizes,
    bool downsample_16x,
    std::vector<int32_t>& pos_t,
    std::vector<int32_t>& pos_h,
    std::vector<int32_t>& pos_w,
    int32_t& rope_delta
) {
    int seq_len = (int)input_ids.size();
    int merge_factor = downsample_16x ? 4 : 2;
    pos_t.resize(seq_len);
    pos_h.resize(seq_len);
    pos_w.resize(seq_len);
    for (int i = 0; i < seq_len; ++i) pos_t[i] = pos_h[i] = pos_w[i] = i;

    auto is_marker = [](int32_t id) {
        return id == ModelSpec::SLICE_START_ID || id == ModelSpec::SLICE_END_ID ||
               id == ModelSpec::IMAGE_START_ID || id == ModelSpec::IMAGE_END_ID ||
               id == ModelSpec::NEWLINE_ID;
    };

    struct Frame {
        int thumb_start, thumb_end, frame_end;
        std::vector<std::pair<int, int>> slices;
    };
    struct Group {
        int group_start, group_end;
        std::vector<Frame> frames;
    };

    std::vector<Group> groups;
    int prev_end = 0;
    bool has_open = false;
    int i = 0;
    while (i < seq_len) {
        int mod = mm_token_type_ids[i];
        int j = i + 1;
        while (j < seq_len && mm_token_type_ids[j] == mod) ++j;
        if (mod != 0) {
            if (has_open && i > 0 && input_ids[i - 1] == ModelSpec::SLICE_START_ID) {
                groups.back().frames.back().slices.push_back({i, j});
            } else {
                has_open = true;
                bool adjacent = !groups.empty();
                for (int k = prev_end; k < i - 1 && adjacent; ++k) {
                    if (!is_marker(input_ids[k])) adjacent = false;
                }
                Frame f{i, j, j, {}};
                if (adjacent) {
                    groups.back().frames.push_back(std::move(f));
                } else {
                    Group g;
                    g.group_start = i - 1;
                    g.group_end = j;
                    g.frames.push_back(std::move(f));
                    groups.push_back(std::move(g));
                }
            }
            prev_end = j;
        }
        i = j;
    }

    for (auto& g : groups) {
        for (auto& f : g.frames) {
            int e = f.slices.empty() ? f.thumb_end : f.slices.back().second;
            while (e < seq_len && is_marker(input_ids[e])) ++e;
            f.frame_end = e;
        }
        g.group_end = g.frames.back().frame_end;
    }

    auto fill_vis_grid = [&](int tok_beg, int start_pos, std::pair<int, int> grid,
                             int canvas_h, int canvas_w, int h_off, int w_off) {
        int gh = grid.first / merge_factor;
        int gw = grid.second / merge_factor;
        int ch = canvas_h ? canvas_h : gh;
        int cw = canvas_w ? canvas_w : gw;
        std::vector<int> hc(gh), wc(gw);
        for (int r = 0; r < gh; ++r) {
            double v = (gh > 1) ? ((double)r * (ch - 1) / (gh - 1)) : 0.0;
            hc[r] = (int)std::nearbyint(v) + h_off;
        }
        for (int c = 0; c < gw; ++c) {
            double v = (gw > 1) ? ((double)c * (cw - 1) / (gw - 1)) : 0.0;
            wc[c] = (int)std::nearbyint(v) + w_off;
        }
        int idx = tok_beg;
        for (int r = 0; r < gh; ++r) {
            for (int c = 0; c < gw; ++c) {
                pos_t[idx] = start_pos;
                pos_h[idx] = start_pos + hc[r];
                pos_w[idx] = start_pos + wc[c];
                ++idx;
            }
        }
    };

    size_t grid_cursor = 0;
    int cur_pos = 0, cur_idx = 0;
    for (const auto& g : groups) {
        if (g.group_start > cur_idx) {
            for (int p = cur_idx; p < g.group_start; ++p) {
                pos_t[p] = pos_h[p] = pos_w[p] = cur_pos + (p - cur_idx);
            }
            cur_pos += (g.group_start - cur_idx);
        }
        int fcur = g.group_start;
        for (const auto& f : g.frames) {
            auto ts_thumb = target_sizes[grid_cursor++];
            int fstart = f.thumb_start - 1;
            if (fstart > fcur) {
                for (int p = fcur; p < fstart; ++p) {
                    pos_t[p] = pos_h[p] = pos_w[p] = cur_pos + (p - fcur);
                }
                cur_pos += (fstart - fcur) + 1;
            }
            int fend = std::min(f.frame_end, g.group_end);
            int origin = cur_pos;
            int halo = std::max(origin - 1, 0);

            int llm_sh = 0, llm_sw = 0, nrows = 0, ncols = 0;
            int ch = ts_thumb.first / merge_factor;
            int cw = ts_thumb.second / merge_factor;
            std::pair<int, int> ts_first_slice{0, 0};
            if (!f.slices.empty()) {
                ncols = (int)f.slices.size();
                for (int k = 0; k + 1 < (int)f.slices.size(); ++k) {
                    if (f.slices[k + 1].first - f.slices[k].second > 2) {
                        ncols = k + 1;
                        break;
                    }
                }
                nrows = (ncols > 0) ? ((int)f.slices.size() / ncols) : 1;
                if (nrows * ncols != (int)f.slices.size()) { nrows = 1; ncols = (int)f.slices.size(); }
                ts_first_slice = target_sizes[grid_cursor++];
                llm_sh = ts_first_slice.first / merge_factor;
                llm_sw = ts_first_slice.second / merge_factor;
                ch = nrows * llm_sh;
                cw = ncols * llm_sw;
            }

            for (int p = fstart; p < fend; ++p) pos_t[p] = pos_h[p] = pos_w[p] = origin;
            pos_h[fstart] = halo;
            pos_w[fstart] = halo;
            if (f.thumb_end < fend) {
                pos_h[f.thumb_end] = origin + ch;
                pos_w[f.thumb_end] = origin + cw;
            }
            fill_vis_grid(f.thumb_start, origin, ts_thumb, ch, cw, 0, 0);

            for (int k = 0; k < (int)f.slices.size(); ++k) {
                int hoff = (k / ncols) * llm_sh;
                int woff = (k % ncols) * llm_sw;
                auto ts_s = (k == 0) ? ts_first_slice : target_sizes[grid_cursor++];
                int sh = ts_s.first / merge_factor;
                int sw = ts_s.second / merge_factor;
                int sm_beg = f.slices[k].first - 1;
                int sm_end = f.slices[k].second;
                if (sm_beg >= fstart) { pos_h[sm_beg] = origin + hoff; pos_w[sm_beg] = origin + woff; }
                if (sm_end < fend)    { pos_h[sm_end] = origin + hoff + sh - 1; pos_w[sm_end] = origin + woff + sw - 1; }
                fill_vis_grid(f.slices[k].first, origin, ts_s, 0, 0, hoff, woff);
            }
            for (int k = 0; k + 1 < (int)f.slices.size(); ++k) {
                int gbeg = f.slices[k].second, gend = f.slices[k + 1].first;
                if (gend - gbeg <= 2) continue;
                int bh = (k / ncols + 1) * llm_sh - 1;
                int rw = ncols * llm_sw;
                for (int nl = gbeg + 1; nl < gend - 1; ++nl) {
                    pos_h[nl] = origin + bh;
                    pos_w[nl] = origin + rw;
                }
            }
            cur_pos = origin + std::max(ch, cw) + 1;
            fcur = fend;
        }
        if (fcur < g.group_end) {
            for (int p = fcur; p < g.group_end; ++p) {
                pos_t[p] = pos_h[p] = pos_w[p] = cur_pos + (p - fcur);
            }
            cur_pos += (g.group_end - fcur);
        }
        cur_idx = g.group_end;
    }
    if (cur_idx < seq_len) {
        for (int p = cur_idx; p < seq_len; ++p) {
            pos_t[p] = pos_h[p] = pos_w[p] = cur_pos + (p - cur_idx);
        }
    }
    int max_p = 0;
    for (int p = 0; p < seq_len; ++p) {
        max_p = std::max(max_p, std::max(pos_t[p], std::max(pos_h[p], pos_w[p])));
    }
    rope_delta = max_p + 1 - seq_len;
}

// ============================================================================
// V13 Mid-Layer 4x Vision Token Pruning / Spatial Merging Prefill Planner
// ============================================================================
MiniCpmV47Engine::PrefillPruneContext MiniCpmV47Engine::prepare_prefill_prune(
    const std::vector<const PromptInput*>& chunk_prompts,
    const std::vector<int32_t>& h_starts,
    const std::vector<int32_t>& h_lens,
    const std::vector<int32_t>& h_slots
) {
    PrefillPruneContext ctx{};
    if (cfg_.vis_prune_layer <= 0 || cfg_.vis_prune_layer >= ModelSpec::L_LAYERS ||
        cfg_.vis_prune_mode == VisPruneMode::NONE) {
        return ctx;
    }
    const int nb = (int)chunk_prompts.size();
    const bool fastv = is_fastv_prune_mode(cfg_.vis_prune_mode);
    int T_full = 0;
    for (int j = 0; j < nb; ++j) T_full += h_lens[j];

    std::vector<VisPruneOp> h_ops;
    std::vector<uint8_t> h_is_vis;
    std::vector<int32_t> h_tok_seq, h_keep_vis;
    if (fastv) {
        h_is_vis.assign(T_full, 0);
        h_tok_seq.assign(T_full, 0);
        h_keep_vis.assign(nb, 0);
    } else {
        h_ops.reserve(T_full);
    }

    std::vector<int32_t> h_starts_p(nb), h_lens_p(nb);
    std::vector<int32_t> h_qo_p(nb + 1, 0), h_kvi_p(nb + 1, 0), h_kv_idx_p, h_kvl_p(nb);
    std::vector<int32_t> h_kv_pg_p, h_kv_off_p;
    h_kv_pg_p.reserve(T_full);
    h_kv_off_p.reserve(T_full);

    int T_pruned = 0;
    for (int j = 0; j < nb; ++j) {
        const auto& pr = *chunk_prompts[j];
        int s0  = h_starts[j];
        int len = h_lens[j];
        int sl  = h_slots[j];
        h_starts_p[j] = T_pruned;

        int len_p = 0;
        if (fastv) {
            int n_vis = 0;
            for (int t = 0; t < len; ++t) {
                h_tok_seq[s0 + t] = j;
                if (pr.input_ids[t] == ModelSpec::IMAGE_TOKEN_ID) {
                    h_is_vis[s0 + t] = 1;
                    ++n_vis;
                }
            }
            int ratio = (cfg_.vis_prune_mode == VisPruneMode::FASTV4) ? 4 : 2;
            int n_keep = (n_vis > 0) ? std::max(1, (n_vis + ratio - 1) / ratio) : 0;
            h_keep_vis[j] = n_keep;
            len_p = (len - n_vis) + n_keep;
        } else {
            size_t op_beg = h_ops.size();
            for (int t = 0; t < len; ) {
                if (pr.input_ids[t] != ModelSpec::IMAGE_TOKEN_ID) {
                    h_ops.push_back(VisPruneOp{{s0 + t, 0, 0, 0}, 1});
                    ++t;
                    continue;
                }
                int r1 = t + 1;
                while (r1 < len && pr.input_ids[r1] == ModelSpec::IMAGE_TOKEN_ID) ++r1;
                int rlen = r1 - t;
                // Recover exact 2D (gh, gw) grid from Canvas M-RoPE coordinates!
                int gw = 1;
                while (gw < rlen && pr.pos_w[t + gw] > pr.pos_w[t + gw - 1] && pr.pos_h[t + gw] == pr.pos_h[t]) ++gw;
                int gh = (gw > 0 && (rlen % gw == 0)) ? (rlen / gw) : 1;
                if (gh * gw != rlen) { gh = 1; gw = rlen; }

                if (cfg_.vis_prune_mode == VisPruneMode::DROP2) {
                    for (int r = 0; r < gh; ++r) {
                        for (int c = 0; c < gw; ++c) {
                            if (((r + c) & 1) == 0 || (gh == 1 && gw == 1)) {
                                h_ops.push_back(VisPruneOp{{s0 + t + r * gw + c, 0, 0, 0}, 1});
                            }
                        }
                    }
                } else if (cfg_.vis_prune_mode == VisPruneMode::DROP4) {
                    for (int r = 0; r < gh; r += 2) {
                        for (int c = 0; c < gw; c += 2) {
                            h_ops.push_back(VisPruneOp{{s0 + t + r * gw + c, 0, 0, 0}, 1});
                        }
                    }
                } else if (cfg_.vis_prune_mode == VisPruneMode::POOL2) {
                    for (int r = 0; r < gh; ++r) {
                        for (int c = 0; c < gw; c += 2) {
                            VisPruneOp op{{s0 + t + r * gw + c, 0, 0, 0}, 1};
                            if (c + 1 < gw) { op.src[1] = s0 + t + r * gw + c + 1; op.cnt = 2; }
                            h_ops.push_back(op);
                        }
                    }
                } else if (cfg_.vis_prune_mode == VisPruneMode::POOL4) {
                    for (int r = 0; r < gh; r += 2) {
                        for (int c = 0; c < gw; c += 2) {
                            VisPruneOp op{{0, 0, 0, 0}, 0};
                            for (int dr = 0; dr < 2 && r + dr < gh; ++dr) {
                                for (int dc = 0; dc < 2 && c + dc < gw; ++dc) {
                                    op.src[op.cnt++] = s0 + t + (r + dr) * gw + (c + dc);
                                }
                            }
                            h_ops.push_back(op);
                        }
                    }
                }
                t = r1;
            }
            len_p = (int)(h_ops.size() - op_beg);
        }

        if (len_p > late_max_seq_len_) {
            throw std::runtime_error("Pruned prompt length (" + std::to_string(len_p) +
                                     ") exceeds late_max_seq_len (" + std::to_string(late_max_seq_len_) + ")");
        }
        h_lens_p[j]   = len_p;
        T_pruned     += len_p;
        h_qo_p[j + 1] = T_pruned;

        int np = (len_p + cfg_.page_size - 1) / cfg_.page_size;
        int pg_base = sl * late_pages_per_seq_;
        for (int p = 0; p < np; ++p) h_kv_idx_p.push_back(pg_base + p);
        h_kvi_p[j + 1] = (int)h_kv_idx_p.size();
        h_kvl_p[j] = (len_p % cfg_.page_size == 0) ? cfg_.page_size : (len_p % cfg_.page_size);
        for (int t = 0; t < len_p; ++t) {
            h_kv_pg_p.push_back(pg_base + t / cfg_.page_size);
            h_kv_off_p.push_back(t % cfg_.page_size);
        }
    }

    MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_starts_p_,  h_starts_p.data(), nb * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_p_,    h_lens_p.data(),   nb * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_p_,   h_qo_p.data(),     (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr_p_,   h_kvi_p.data(),    (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices_p_,  h_kv_idx_p.data(), h_kv_idx_p.size() * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len_p_, h_kvl_p.data(),    nb * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_id_p_,  h_kv_pg_p.data(),  T_pruned * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_off_p_, h_kv_off_p.data(), T_pruned * 4, cudaMemcpyHostToDevice, stream_));
    if (fastv) {
        MC_CUDA_CHECK(cudaMemcpyAsync(d_is_vis_tok_,   h_is_vis.data(),   T_full,     cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_tok_seq_id_,   h_tok_seq.data(),  T_full * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_keep_vis_, h_keep_vis.data(), nb * 4,     cudaMemcpyHostToDevice, stream_));
    } else {
        MC_CUDA_CHECK(cudaMemcpyAsync(d_prune_ops_, h_ops.data(), T_pruned * sizeof(VisPruneOp), cudaMemcpyHostToDevice, stream_));
    }

    ctx.active        = true;
    ctx.T_pruned      = T_pruned;
    ctx.h_lens_pruned = std::move(h_lens_p);
    ctx.fa_plan_pruned = fi_plan_paged_fa(
        fi_ws_prune_, h_qo_p.data(), h_kvi_p.data(), T_pruned, nb, cfg_.page_size,
        /*causal=*/true, /*enable_cuda_graph=*/false, /*uniform_q_len=*/-1,
        stream_, /*disable_split_kv=*/false, cfg_.kv_fp8);
    return ctx;
}

// ============================================================================
// Core 40-Layer Language Model Forward (Prefill & Decode)
// ============================================================================
void MiniCpmV47Engine::run_lm_layers(
    int T, int B, bool is_prefill,
    const PrefillPlanHandle& fa_plan,
    bool capture_dumps,
    std::vector<float>* out_l0,
    std::vector<float>* out_l3,
    std::vector<float>* out_l39,
    LayerProfile* prof,
    FlashInferWorkspace* fi_ws_override,
    const PrefillPruneContext* prune_ctx
) {
    const bool do_prune = (is_prefill && prune_ctx && prune_ctx->active);
    const int  prune_L  = do_prune ? cfg_.vis_prune_layer : -1;
    int cur_T = T;
    int tile_m = 8, max_tiles_for_T = 256;
    auto recompute_tile = [&]() {
        // Adaptive TILE_M: W4A4 uses 3.6x less SMEM -> TILE_M=64 for Prefill (T>=1024) & optionally high-B Decode!
        tile_m = (cur_T <= 16) ? 8 : ((cur_T <= 128) ? 16 : ((cfg_.moe_w4a4 && (cur_T >= 1024 || (cfg_.moe_tile64_dec && cur_T >= 384))) ? 64 : 32));
        max_tiles_for_T = std::min(256, 8 * cur_T) + (8 * cur_T + tile_m - 1) / tile_m;
    };
    recompute_tile();

    const bool use_acc16  = (cfg_.moe_w4a4 && cfg_.moe_accum_fp16); // V12: FP16 half2 warp-coalesced accum for BOTH Prefill & Decode!
    const bool use_fa_tc  = (!is_prefill && cfg_.kv_fp8 && cfg_.fa_sm120_dec);
    auto lm_sf_for = [&](LinearFormat fmt) -> uint8_t* {
        return (fmt == LF_MXFP8) ? d_lm_sf_mx_ : d_lm_sf_fp4_;
    };

    FlashInferWorkspace* cur_fi_ws = fi_ws_override ? fi_ws_override : &fi_ws_;
    const PrefillPlanHandle* cur_fa_plan = &fa_plan;
    const int32_t* p_pos_t  = is_prefill ? d_pos_t_       : (d_dec_meta_ + 1 * dec_meta_stride_);
    const int32_t* p_pos_h  = is_prefill ? d_pos_h_       : (d_dec_meta_ + 1 * dec_meta_stride_);
    const int32_t* p_pos_w  = is_prefill ? d_pos_w_       : (d_dec_meta_ + 1 * dec_meta_stride_);
    const int32_t* p_kv_pg  = is_prefill ? d_kv_page_id_  : (d_dec_meta_ + 2 * dec_meta_stride_);
    const int32_t* p_kv_po  = is_prefill ? d_kv_page_off_ : (d_dec_meta_ + 3 * dec_meta_stride_);
    int32_t*       p_kv_ind = is_prefill ? d_kv_indptr_   : (d_dec_meta_ + 4 * dec_meta_stride_);
    int32_t*       p_kv_lst = is_prefill ? d_kv_last_len_ : (d_dec_meta_ + 5 * dec_meta_stride_);
    int32_t*       p_kv_idx = is_prefill ? d_kv_indices_  : (d_dec_meta_ + 6 * dec_meta_stride_);
    const int32_t* p_seq_st = d_seq_starts_;
    const int32_t* p_seq_ln = d_seq_lens_;
    int32_t*       p_qo_ind = d_qo_indptr_;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    auto mark_start = [&]() { if (prof) cudaEventRecord(ev0, stream_); };
    auto mark_add = [&](double& acc) {
        if (prof) {
            cudaEventRecord(ev1, stream_);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            acc += ms;
        }
    };
    if (prof) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
    }

    for (int i = 0; i < ModelSpec::L_LAYERS; ++i) {
        const auto& lay = weights_.layers[i];

        // V13 Mid-Layer Vision Token Compaction / Spatial Merging right BEFORE layer prune_L!
        if (do_prune && i == prune_L) {
            if (is_fastv_prune_mode(cfg_.vis_prune_mode)) {
                if (!weights_.layers[i - 1].is_full_attn) {
                    k_vis_fastv_score_norm<<<cur_T, 256, 0, stream_>>>(d_x_, d_is_vis_tok_, d_vis_scores_, cur_T);
                }
                k_vis_fastv_build_ops<<<B, 256, 0, stream_>>>(
                    d_vis_scores_, d_is_vis_tok_, d_seq_starts_, d_seq_lens_,
                    d_seq_starts_p_, d_seq_keep_vis_, d_vis_keep_flag_, d_prune_ops_, B);
            }
            int Tp = prune_ctx->T_pruned;
            k_vis_prune_compact<<<Tp, 256, 0, stream_>>>(
                d_x_, d_pos_t_, d_pos_h_, d_pos_w_, d_prune_ops_,
                d_fa_q_, d_pos_t_p_, d_pos_h_p_, d_pos_w_p_, Tp);
            MC_CUDA_CHECK(cudaMemcpyAsync(d_x_, d_fa_q_, (size_t)Tp * 2048 * 2, cudaMemcpyDeviceToDevice, stream_));

            cur_T = Tp;
            recompute_tile();
            p_pos_t     = d_pos_t_p_;
            p_pos_h     = d_pos_h_p_;
            p_pos_w     = d_pos_w_p_;
            p_kv_pg     = d_kv_page_id_p_;
            p_kv_po     = d_kv_page_off_p_;
            p_seq_st    = d_seq_starts_p_;
            p_seq_ln    = d_seq_lens_p_;
            p_qo_ind    = d_qo_indptr_p_;
            p_kv_ind    = d_kv_indptr_p_;
            p_kv_lst    = d_kv_last_len_p_;
            p_kv_idx    = d_kv_indices_p_;
            cur_fi_ws   = &fi_ws_prune_;
            cur_fa_plan = &prune_ctx->fa_plan_pruned;

            LinearFormat cur_fmt = lay.is_full_attn ? lay.fa_qkv.fmt : lay.gdn_in.fmt;
            if (cur_fmt == LF_MXFP8) {
                k_rmsnorm_zc_quant<LF_MXFP8><<<cur_T, 256, 0, stream_>>>(d_x_, lay.ln1_w, d_lm_q_, d_lm_sf_mx_, cur_T, 2048, ModelSpec::L_RMS_EPS);
            } else {
                k_rmsnorm_zc_quant<LF_NVFP4><<<cur_T, 256, 0, stream_>>>(d_x_, lay.ln1_w, d_lm_q_, d_lm_sf_fp4_, cur_T, 2048, ModelSpec::L_RMS_EPS);
            }
        }

        // 1 & 2. Pre-Attn LN1 (only layer 0! Layers 1..39 already quantized by prev layer's fused MoE epilogue!)
        if (!lay.is_full_attn) {
            int gi = ModelSpec::gdn_idx(i);
            mark_start();
            if (i == 0) {
                if (lay.gdn_in.fmt == LF_MXFP8) {
                    k_rmsnorm_zc_quant<LF_MXFP8><<<cur_T, 256, 0, stream_>>>(d_x_, lay.ln1_w, d_lm_q_, d_lm_sf_mx_, cur_T, 2048, ModelSpec::L_RMS_EPS);
                } else {
                    k_rmsnorm_zc_quant<LF_NVFP4><<<cur_T, 256, 0, stream_>>>(d_x_, lay.ln1_w, d_lm_q_, d_lm_sf_fp4_, cur_T, 2048, ModelSpec::L_RMS_EPS);
                }
            }
            gemm_quant(cur_T, lay.gdn_in, d_lm_q_, lm_sf_for(lay.gdn_in.fmt), d_gdn_in_, 0.0f);
            mark_add(prof->gdn_proj_ms);

            mark_start();
            GdnStateMode layer_gm = gdn_layer_mode(cfg_.gdn_mode, gi);
            if (is_prefill) {
                dim3 cgrid(4, (cur_T + 31) / 32); // V12 Time-Parallel Conv1d Prefill (100% SM saturation even at B=1..3!)
                if (cfg_.gdn_conv_fp8) {
                    k_gdn_conv1d_silu_prefill_par<true><<<cgrid, 256, 0, stream_>>>(
                        d_gdn_in_, d_gdn_conv_wT_[gi], p_seq_st, p_seq_ln, d_seq_slots_,
                        d_conv_ring_head_, d_gdn_qkv_c_, d_gdn_conv_[gi], B, cur_T);
                } else {
                    k_gdn_conv1d_silu_prefill_par<false><<<cgrid, 256, 0, stream_>>>(
                        d_gdn_in_, d_gdn_conv_wT_[gi], p_seq_st, p_seq_ln, d_seq_slots_,
                        d_conv_ring_head_, d_gdn_qkv_c_, d_gdn_conv_[gi], B, cur_T);
                }
                void* pre_st = (cfg_.gdn_share_group > 1 && cfg_.gdn_share_mode == 2 && gi != gdn_state_owner_[gi])
                             ? d_gdn_dummy_state_ : d_gdn_state_[gi];
                void* pre_sc = (cfg_.gdn_share_group > 1 && cfg_.gdn_share_mode == 2 && gi != gdn_state_owner_[gi])
                             ? d_gdn_dummy_scale_ : d_gdn_scale_[gi];
                launch_gdn_prefill(
                    layer_gm, d_gdn_qkv_c_, d_gdn_in_, lay.gdn_a_log, lay.gdn_dt_bias,
                    p_seq_st, p_seq_ln, d_seq_slots_,
                    d_gdn_out_, pre_st, pre_sc, B, stream_, cfg_.gdn_chunk_prefill);
                if (lay.gdn_o.fmt == LF_MXFP8) {
                    k_gdn_rmsnorm_gated_quant<LF_MXFP8><<<cur_T * 32, 128, 0, stream_>>>(
                        d_gdn_out_, d_gdn_in_, lay.gdn_norm_w, d_lm_q_, d_lm_sf_mx_, cur_T, ModelSpec::L_RMS_EPS);
                } else {
                    k_gdn_rmsnorm_gated_quant<LF_NVFP4><<<cur_T * 32, 128, 0, stream_>>>(
                        d_gdn_out_, d_gdn_in_, lay.gdn_norm_w, d_lm_q_, d_lm_sf_fp4_, cur_T, ModelSpec::L_RMS_EPS);
                }
            } else {
                const bool skip_gdn_write = (cfg_.gdn_share_group > 1 && cfg_.gdn_share_mode != 0 && gi != gdn_state_owner_[gi]);
                if (cfg_.gdn_5in1) {
                    // V10 5-in-1 Dual-Head Packed Prefetch + FP8 E5M2 Scale + Optional FP8 Conv1d!
                    launch_gdn_conv1d_decode_rmsnorm_quant(
                        layer_gm, lay.gdn_o.fmt,
                        d_gdn_in_, d_gdn_conv_wT_[gi], lay.gdn_a_log, lay.gdn_dt_bias,
                        lay.gdn_norm_w, d_seq_slots_, d_conv_ring_head_,
                        d_gdn_conv_[gi], d_gdn_qkv_c_, d_gdn_out_,
                        d_lm_q_, lm_sf_for(lay.gdn_o.fmt),
                        d_gdn_state_[gi], d_gdn_scale_[gi], B, ModelSpec::L_RMS_EPS, stream_, cfg_.gdn_conv_fp8, skip_gdn_write);
                } else {
                    dim3 cgrid(4, B);
                    if (cfg_.gdn_conv_fp8) {
                        k_gdn_conv1d_silu_decode<true><<<cgrid, 256, 0, stream_>>>(
                            d_gdn_in_, d_gdn_conv_wT_[gi], d_seq_slots_, d_conv_ring_head_,
                            d_gdn_qkv_c_, d_gdn_conv_[gi], B);
                    } else {
                        k_gdn_conv1d_silu_decode<false><<<cgrid, 256, 0, stream_>>>(
                            d_gdn_in_, d_gdn_conv_wT_[gi], d_seq_slots_, d_conv_ring_head_,
                            d_gdn_qkv_c_, d_gdn_conv_[gi], B);
                    }
                    launch_gdn_decode_rmsnorm_quant(
                        layer_gm, lay.gdn_o.fmt, d_gdn_qkv_c_, d_gdn_in_, lay.gdn_a_log, lay.gdn_dt_bias,
                        lay.gdn_norm_w, d_seq_slots_, d_gdn_out_, d_lm_q_, lm_sf_for(lay.gdn_o.fmt),
                        d_gdn_state_[gi], d_gdn_scale_[gi], B, ModelSpec::L_RMS_EPS, stream_, skip_gdn_write);
                }
            }
            mark_add(prof->gdn_recur_ms);

            mark_start();
            gemm_quant(cur_T, lay.gdn_o, d_lm_q_, lm_sf_for(lay.gdn_o.fmt), d_x_, 1.0f);
            mark_add(prof->gdn_proj_ms);
        } else {
            int fi = ModelSpec::full_attn_idx(i);
            const bool use_early_dec_kv = (!is_prefill && fi < n_early_fa_ && d_dec_meta_early_ != nullptr);
            const int32_t* fa_kv_pg  = use_early_dec_kv ? (d_dec_meta_early_ + 0 * dec_meta_stride_) : p_kv_pg;
            const int32_t* fa_kv_po  = use_early_dec_kv ? (d_dec_meta_early_ + 1 * dec_meta_stride_) : p_kv_po;
            int32_t*       fa_kv_ind = use_early_dec_kv ? (d_dec_meta_early_ + 2 * dec_meta_stride_) : p_kv_ind;
            int32_t*       fa_kv_lst = use_early_dec_kv ? (d_dec_meta_early_ + 3 * dec_meta_stride_) : p_kv_lst;
            int32_t*       fa_kv_idx = use_early_dec_kv ? (d_dec_meta_early_ + 4 * dec_meta_stride_) : p_kv_idx;

            mark_start();
            if (i == 0) {
                if (lay.fa_qkv.fmt == LF_MXFP8) {
                    k_rmsnorm_zc_quant<LF_MXFP8><<<cur_T, 256, 0, stream_>>>(d_x_, lay.ln1_w, d_lm_q_, d_lm_sf_mx_, cur_T, 2048, ModelSpec::L_RMS_EPS);
                } else {
                    k_rmsnorm_zc_quant<LF_NVFP4><<<cur_T, 256, 0, stream_>>>(d_x_, lay.ln1_w, d_lm_q_, d_lm_sf_fp4_, cur_T, 2048, ModelSpec::L_RMS_EPS);
                }
            }
            gemm_quant(cur_T, lay.fa_qkv, d_lm_q_, lm_sf_for(lay.fa_qkv.fmt), d_fa_qkv_, 0.0f);
            mark_add(prof->fa_proj_ms);

            mark_start();
            dim3 qgrd(cur_T, 18);
            if (use_fa_tc) {
                // V10 SM120 Native D=256 GQA=8 838T MXFP8 Decode Attn + Fused Sigmoid-Gate + Direct Quant!
                k_fa_qkv_norm_mrope_kvwrite<__nv_fp8_e4m3, true><<<qgrd, 256, 0, stream_>>>(
                    d_fa_qkv_, lay.fa_qn_w, lay.fa_kn_w, d_inv_freq_,
                    p_pos_t, p_pos_h, p_pos_w, fa_kv_pg, fa_kv_po,
                    d_fa_q_, nullptr,
                    reinterpret_cast<__nv_fp8_e4m3*>(d_k_cache_[fi]),
                    reinterpret_cast<__nv_fp8_e4m3*>(d_v_cache_[fi]),
                    cur_T, cfg_.page_size, ModelSpec::L_RMS_EPS);
                if (lay.fa_o.fmt == LF_MXFP8) {
                    k_fa_paged_decode_sm120_d256<LF_MXFP8><<<dim3(2, B), 128, 0, stream_>>>(
                        reinterpret_cast<const __nv_fp8_e4m3*>(d_fa_q_),
                        reinterpret_cast<const __nv_fp8_e4m3*>(d_k_cache_[fi]),
                        reinterpret_cast<const __nv_fp8_e4m3*>(d_v_cache_[fi]),
                        d_fa_qkv_, fa_kv_ind, fa_kv_idx, fa_kv_lst, d_lm_q_, d_lm_sf_mx_, B);
                } else {
                    k_fa_paged_decode_sm120_d256<LF_NVFP4><<<dim3(2, B), 128, 0, stream_>>>(
                        reinterpret_cast<const __nv_fp8_e4m3*>(d_fa_q_),
                        reinterpret_cast<const __nv_fp8_e4m3*>(d_k_cache_[fi]),
                        reinterpret_cast<const __nv_fp8_e4m3*>(d_v_cache_[fi]),
                        d_fa_qkv_, fa_kv_ind, fa_kv_idx, fa_kv_lst, d_lm_q_, d_lm_sf_fp4_, B);
                }
            } else {
                const bool score_fastv_fa = (do_prune && i == prune_L - 1 && is_fastv_prune_mode(cfg_.vis_prune_mode));
                if (cfg_.kv_fp8) {
                    k_fa_qkv_norm_mrope_kvwrite<__nv_fp8_e4m3, false><<<qgrd, 256, 0, stream_>>>(
                        d_fa_qkv_, lay.fa_qn_w, lay.fa_kn_w, d_inv_freq_,
                        p_pos_t, p_pos_h, p_pos_w, fa_kv_pg, fa_kv_po,
                        d_fa_q_, nullptr,
                        reinterpret_cast<__nv_fp8_e4m3*>(d_k_cache_[fi]),
                        reinterpret_cast<__nv_fp8_e4m3*>(d_v_cache_[fi]),
                        cur_T, cfg_.page_size, ModelSpec::L_RMS_EPS);
                    if (score_fastv_fa) {
                        k_vis_fastv_score_fa<__nv_fp8_e4m3><<<cur_T, 256, 0, stream_>>>(
                            d_fa_q_, reinterpret_cast<const __nv_fp8_e4m3*>(d_k_cache_[fi]),
                            fa_kv_pg, fa_kv_po, d_is_vis_tok_, d_tok_seq_id_,
                            d_seq_starts_, d_seq_lens_, d_vis_scores_, cur_T, cfg_.page_size);
                    }
                    fi_run_paged_fa_fp8kv(
                        *cur_fi_ws, *cur_fa_plan, d_fa_q_,
                        reinterpret_cast<__nv_fp8_e4m3*>(d_k_cache_[fi]),
                        reinterpret_cast<__nv_fp8_e4m3*>(d_v_cache_[fi]),
                        p_qo_ind, fa_kv_ind, fa_kv_idx, fa_kv_lst,
                        d_fa_out_, cfg_.page_size, stream_);
                } else {
                    k_fa_qkv_norm_mrope_kvwrite<__nv_bfloat16, false><<<qgrd, 256, 0, stream_>>>(
                        d_fa_qkv_, lay.fa_qn_w, lay.fa_kn_w, d_inv_freq_,
                        p_pos_t, p_pos_h, p_pos_w, fa_kv_pg, fa_kv_po,
                        d_fa_q_, nullptr,
                        reinterpret_cast<__nv_bfloat16*>(d_k_cache_[fi]),
                        reinterpret_cast<__nv_bfloat16*>(d_v_cache_[fi]),
                        cur_T, cfg_.page_size, ModelSpec::L_RMS_EPS);
                    if (score_fastv_fa) {
                        k_vis_fastv_score_fa<__nv_bfloat16><<<cur_T, 256, 0, stream_>>>(
                            d_fa_q_, reinterpret_cast<const __nv_bfloat16*>(d_k_cache_[fi]),
                            fa_kv_pg, fa_kv_po, d_is_vis_tok_, d_tok_seq_id_,
                            d_seq_starts_, d_seq_lens_, d_vis_scores_, cur_T, cfg_.page_size);
                    }
                    fi_run_paged_fa_bf16kv(
                        *cur_fi_ws, *cur_fa_plan, d_fa_q_,
                        reinterpret_cast<__nv_bfloat16*>(d_k_cache_[fi]),
                        reinterpret_cast<__nv_bfloat16*>(d_v_cache_[fi]),
                        p_qo_ind, fa_kv_ind, fa_kv_idx, fa_kv_lst,
                        d_fa_out_, cfg_.page_size, stream_);
                }
                if (lay.fa_o.fmt == LF_MXFP8) {
                    k_fa_sigmoid_gate_quant_from_qkv<LF_MXFP8><<<cur_T, 256, 0, stream_>>>(d_fa_out_, d_fa_qkv_, d_lm_q_, d_lm_sf_mx_, cur_T);
                } else {
                    k_fa_sigmoid_gate_quant_from_qkv<LF_NVFP4><<<cur_T, 256, 0, stream_>>>(d_fa_out_, d_fa_qkv_, d_lm_q_, d_lm_sf_fp4_, cur_T);
                }
            }
            mark_add(prof->fa_attn_ms);

            mark_start();
            gemm_quant(cur_T, lay.fa_o, d_lm_q_, lm_sf_for(lay.fa_o.fmt), d_x_, 1.0f);
            mark_add(prof->fa_proj_ms);
        }

        // 3. Fused Single-Pass Post-Attn Norm -> FP16 (Router) + Shared Read-Only NVFP4 d_lm_q_ (sh_gu AND W4A4 MoE!) + sh_gate!
        __half* d_norm_h = reinterpret_cast<__half*>(d_norm_);
        const __half* sh_gw_h = reinterpret_cast<const __half*>(lay.moe_sh_gate_w);
        const bool share_nvfp4_x = cfg_.moe_w4a4 && (lay.moe_sh_gu.fmt == LF_NVFP4);
        uint8_t* w4_x_fp4 = cfg_.moe_w4a4 ? (share_nvfp4_x ? d_lm_q_ : d_moe_x_fp4_) : nullptr;
        uint8_t* w4_x_sf  = cfg_.moe_w4a4 ? d_moe_x_sf_ : nullptr;
        if (lay.moe_sh_gu.fmt == LF_MXFP8) {
            k_rmsnorm_zc_fp16_and_quant<LF_MXFP8><<<cur_T, 256, 0, stream_>>>(
                d_x_, lay.ln2_w, sh_gw_h, d_norm_h, d_lm_q_, d_lm_sf_mx_, d_sh_gate_f32_, cur_T, 2048, ModelSpec::L_RMS_EPS,
                w4_x_fp4, w4_x_sf);
        } else {
            k_rmsnorm_zc_fp16_and_quant<LF_NVFP4><<<cur_T, 256, 0, stream_>>>(
                d_x_, lay.ln2_w, sh_gw_h, d_norm_h, d_lm_q_, d_lm_sf_fp4_, d_sh_gate_f32_, cur_T, 2048, ModelSpec::L_RMS_EPS,
                w4_x_fp4, w4_x_sf);
        }

        // V10 Dual-Stream Fork: sh_gu reads read-only d_lm_q_, k_shared_swiglu_quant writes dedicated d_sh_act_q_/sf_
        // -> 100% buffer-disjoint with W4A4 routed MoE reading d_lm_q_ concurrently on stream_!
        const bool do_sh_overlap = cfg_.moe_sh_overlap && (prof == nullptr) && (cur_T >= 64);
        if (do_sh_overlap) {
            MC_CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
            MC_CUDA_CHECK(cudaStreamWaitEvent(stream_sh_, ev_moe_fork_, 0));
            gemm_quant(cur_T, lay.moe_sh_gu, d_lm_q_, lm_sf_for(lay.moe_sh_gu.fmt), d_sh_gu_, 0.0f,
                       stream_sh_, cublas_ws_sh_, cublas_ws_sh_bytes_);
            if (lay.moe_sh_dn.fmt == LF_MXFP8) {
                k_shared_swiglu_quant<LF_MXFP8><<<cur_T, 64, 0, stream_sh_>>>(d_sh_gu_, d_sh_act_q_, d_sh_act_sf_, cur_T);
            } else {
                k_shared_swiglu_quant<LF_NVFP4><<<cur_T, 64, 0, stream_sh_>>>(d_sh_gu_, d_sh_act_q_, d_sh_act_sf_, cur_T);
            }
            gemm_quant(cur_T, lay.moe_sh_dn, d_sh_act_q_, d_sh_act_sf_, d_sh_out_, 0.0f,
                       stream_sh_, cublas_ws_sh_, cublas_ws_sh_bytes_);
            MC_CUDA_CHECK(cudaEventRecord(ev_moe_join_, stream_sh_));
        }

        // Fast warp-per-token router (native FP16 GEMM!) + 256-thread parallel tile planner
        mark_start();
        gemm_fp16(cur_T, 256, 2048, d_norm_h, reinterpret_cast<const __half*>(lay.moe_router_w), d_router_lgt_);
        k_moe_router_topk8<<<(cur_T + 7) / 8, 256, 0, stream_>>>(d_router_lgt_, d_topk_idx_, d_topk_w_, d_exp_cnt_, cur_T);
        if (tile_m == 8) {
            k_moe_plan_tiles<8><<<1, 256, 0, stream_>>>(
                d_exp_cnt_, d_exp_off_, d_exp_cur_, reinterpret_cast<MoeWorkTile*>(d_moe_tiles_), d_num_tiles_);
        } else if (tile_m == 16) {
            k_moe_plan_tiles<16><<<1, 256, 0, stream_>>>(
                d_exp_cnt_, d_exp_off_, d_exp_cur_, reinterpret_cast<MoeWorkTile*>(d_moe_tiles_), d_num_tiles_);
        } else if (tile_m == 32) {
            k_moe_plan_tiles<32><<<1, 256, 0, stream_>>>(
                d_exp_cnt_, d_exp_off_, d_exp_cur_, reinterpret_cast<MoeWorkTile*>(d_moe_tiles_), d_num_tiles_);
        } else {
            k_moe_plan_tiles<64><<<1, 256, 0, stream_>>>(
                d_exp_cnt_, d_exp_off_, d_exp_cur_, reinterpret_cast<MoeWorkTile*>(d_moe_tiles_), d_num_tiles_);
        }
        k_moe_scatter_tokens<<<(cur_T * 8 + 255) / 256, 256, 0, stream_>>>(
            d_topk_idx_, d_topk_w_, d_exp_cur_, d_sorted_tok_, d_sorted_w_, cur_T);
        mark_add(prof->moe_router_ms);

        // SM120 Native W4A4 NVFP4 (1,676 TFLOPS + Warp-Coalesced FP16/FP32 Accum + L2-Pinned Decode Act!)
        mark_start();
        void* accum_ptr = is_prefill ? static_cast<void*>(d_moe_accum_) : d_moe_accum_dec_;
        if (is_prefill) {
            size_t acc_eb = use_acc16 ? sizeof(__half) : sizeof(float);
            MC_CUDA_CHECK(cudaMemsetAsync(d_moe_accum_, 0, (size_t)cur_T * 2048 * acc_eb, stream_));
        }
        uint8_t* act_fp4_ptr = is_prefill ? d_moe_act_fp4_ : d_moe_act_dec_fp4_;
        uint8_t* act_sf_ptr  = is_prefill ? d_moe_act_sf_  : d_moe_act_dec_sf_;
        dim3 gu_grid(8, max_tiles_for_T);
        dim3 dn_grid(16, max_tiles_for_T);
        auto launch_w4a4_tm = [&](auto tm_tag) {
            constexpr int TM = decltype(tm_tag)::value;
            k_moe_nvfp4_w4a4_gate_up_swiglu<TM><<<gu_grid, 128, 0, stream_>>>(
                w4_x_fp4, d_moe_x_sf_, lay.moe_gu_fp4, lay.moe_gu_sf, lay.moe_gu_gs,
                reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, act_fp4_ptr, act_sf_ptr);
            if (use_acc16) {
                k_moe_nvfp4_w4a4_down_scatter<TM, true><<<dn_grid, 128, 0, stream_>>>(
                    act_fp4_ptr, act_sf_ptr, lay.moe_dn_fp4, lay.moe_dn_sf, lay.moe_dn_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_sorted_w_, accum_ptr);
            } else {
                k_moe_nvfp4_w4a4_down_scatter<TM, false><<<dn_grid, 128, 0, stream_>>>(
                    act_fp4_ptr, act_sf_ptr, lay.moe_dn_fp4, lay.moe_dn_sf, lay.moe_dn_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_sorted_w_, accum_ptr);
            }
        };
        if (cfg_.moe_w4a4) {
            if      (tile_m == 8)  launch_w4a4_tm(std::integral_constant<int, 8>{});
            else if (tile_m == 16) launch_w4a4_tm(std::integral_constant<int, 16>{});
            else if (tile_m == 32) launch_w4a4_tm(std::integral_constant<int, 32>{});
            else                   launch_w4a4_tm(std::integral_constant<int, 64>{});
        } else {
            float* acc_f32 = reinterpret_cast<float*>(accum_ptr);
            if (tile_m == 8) {
                k_moe_nvfp4_tc_gate_up_swiglu<8><<<gu_grid, 128, 0, stream_>>>(
                    d_norm_h, lay.moe_gu_fp4, lay.moe_gu_sf, lay.moe_gu_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_moe_act_);
                k_moe_nvfp4_tc_down_scatter<8><<<dn_grid, 128, 0, stream_>>>(
                    d_moe_act_, lay.moe_dn_fp4, lay.moe_dn_sf, lay.moe_dn_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_sorted_w_, acc_f32);
            } else if (tile_m == 16) {
                k_moe_nvfp4_tc_gate_up_swiglu<16><<<gu_grid, 128, 0, stream_>>>(
                    d_norm_h, lay.moe_gu_fp4, lay.moe_gu_sf, lay.moe_gu_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_moe_act_);
                k_moe_nvfp4_tc_down_scatter<16><<<dn_grid, 128, 0, stream_>>>(
                    d_moe_act_, lay.moe_dn_fp4, lay.moe_dn_sf, lay.moe_dn_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_sorted_w_, acc_f32);
            } else if (tile_m == 32) {
                k_moe_nvfp4_tc_gate_up_swiglu<32><<<gu_grid, 128, 0, stream_>>>(
                    d_norm_h, lay.moe_gu_fp4, lay.moe_gu_sf, lay.moe_gu_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_moe_act_);
                k_moe_nvfp4_tc_down_scatter<32><<<dn_grid, 128, 0, stream_>>>(
                    d_moe_act_, lay.moe_dn_fp4, lay.moe_dn_sf, lay.moe_dn_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_sorted_w_, acc_f32);
            } else {
                k_moe_nvfp4_tc_gate_up_swiglu<64><<<gu_grid, 128, 0, stream_>>>(
                    d_norm_h, lay.moe_gu_fp4, lay.moe_gu_sf, lay.moe_gu_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_moe_act_);
                k_moe_nvfp4_tc_down_scatter<64><<<dn_grid, 128, 0, stream_>>>(
                    d_moe_act_, lay.moe_dn_fp4, lay.moe_dn_sf, lay.moe_dn_gs,
                    reinterpret_cast<const MoeWorkTile*>(d_moe_tiles_), d_num_tiles_, d_sorted_tok_, d_sorted_w_, acc_f32);
            }
        }
        mark_add(prof->moe_nvfp4_ms);

        // Shared expert Join (or sequential run when profiling / tiny batch) + ULTRA-FUSED Epilogue + Next LN1!
        mark_start();
        if (do_sh_overlap) {
            MC_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
        } else {
            gemm_quant(cur_T, lay.moe_sh_gu, d_lm_q_, lm_sf_for(lay.moe_sh_gu.fmt), d_sh_gu_, 0.0f);
            if (lay.moe_sh_dn.fmt == LF_MXFP8) {
                k_shared_swiglu_quant<LF_MXFP8><<<cur_T, 64, 0, stream_>>>(d_sh_gu_, d_sh_act_q_, d_sh_act_sf_, cur_T);
            } else {
                k_shared_swiglu_quant<LF_NVFP4><<<cur_T, 64, 0, stream_>>>(d_sh_gu_, d_sh_act_q_, d_sh_act_sf_, cur_T);
            }
            gemm_quant(cur_T, lay.moe_sh_dn, d_sh_act_q_, d_sh_act_sf_, d_sh_out_, 0.0f);
        }
        const bool skip_next_ln1 = (i + 1 == ModelSpec::L_LAYERS) || (do_prune && i + 1 == prune_L);
        if (!skip_next_ln1) {
            const auto& next_lay = weights_.layers[i + 1];
            LinearFormat next_fmt = next_lay.is_full_attn ? next_lay.fa_qkv.fmt : next_lay.gdn_in.fmt;
            if (use_acc16) {
                if (next_fmt == LF_MXFP8) {
                    k_moe_epilogue_and_next_ln1_quant<LF_MXFP8, true><<<cur_T, 256, 0, stream_>>>(
                        d_x_, accum_ptr, d_sh_out_, d_sh_gate_f32_, next_lay.ln1_w,
                        d_lm_q_, d_lm_sf_mx_, cur_T, ModelSpec::L_RMS_EPS, !is_prefill);
                } else {
                    k_moe_epilogue_and_next_ln1_quant<LF_NVFP4, true><<<cur_T, 256, 0, stream_>>>(
                        d_x_, accum_ptr, d_sh_out_, d_sh_gate_f32_, next_lay.ln1_w,
                        d_lm_q_, d_lm_sf_fp4_, cur_T, ModelSpec::L_RMS_EPS, !is_prefill);
                }
            } else {
                if (next_fmt == LF_MXFP8) {
                    k_moe_epilogue_and_next_ln1_quant<LF_MXFP8, false><<<cur_T, 256, 0, stream_>>>(
                        d_x_, accum_ptr, d_sh_out_, d_sh_gate_f32_, next_lay.ln1_w,
                        d_lm_q_, d_lm_sf_mx_, cur_T, ModelSpec::L_RMS_EPS, !is_prefill);
                } else {
                    k_moe_epilogue_and_next_ln1_quant<LF_NVFP4, false><<<cur_T, 256, 0, stream_>>>(
                        d_x_, accum_ptr, d_sh_out_, d_sh_gate_f32_, next_lay.ln1_w,
                        d_lm_q_, d_lm_sf_fp4_, cur_T, ModelSpec::L_RMS_EPS, !is_prefill);
                }
            }
        } else {
            if (use_acc16) {
                k_moe_epilogue_fast_bf16<true><<<cur_T, 256, 0, stream_>>>(
                    d_x_, accum_ptr, d_sh_out_, d_sh_gate_f32_, cur_T, !is_prefill);
            } else {
                k_moe_epilogue_fast_bf16<false><<<cur_T, 256, 0, stream_>>>(
                    d_x_, accum_ptr, d_sh_out_, d_sh_gate_f32_, cur_T, !is_prefill);
            }
        }
        mark_add(prof->moe_shared_ms);

        if (capture_dumps && (i == 0 || i == 3 || i == 39)) {
            std::vector<float>* dst = (i == 0) ? out_l0 : ((i == 3) ? out_l3 : out_l39);
            if (dst) {
                std::vector<__nv_bfloat16> tmp((size_t)cur_T * 2048);
                MC_CUDA_CHECK(cudaMemcpyAsync(tmp.data(), d_x_, tmp.size() * 2, cudaMemcpyDeviceToHost, stream_));
                MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
                dst->resize(tmp.size());
                for (size_t k = 0; k < tmp.size(); ++k) (*dst)[k] = __bfloat162float(tmp[k]);
            }
        }
    }

    if (prof) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
}

void MiniCpmV47Engine::run_lm_head_async(
    int B, const __nv_bfloat16* d_hidden_B, float* d_full_logits, bool advance_conv_ring
) {
    const auto& hd = weights_.lm_head;
    if (hd.fmt == LF_MXFP8) {
        k_final_rmsnorm_zc_quant<LF_MXFP8><<<B, 256, 0, stream_>>>(
            d_hidden_B, weights_.lm_norm_w, d_head_x_q_, d_head_x_sf_, B, ModelSpec::L_RMS_EPS,
            advance_conv_ring ? d_seq_slots_ : nullptr,
            advance_conv_ring ? d_conv_ring_head_ : nullptr);
    } else {
        k_final_rmsnorm_zc_quant<LF_NVFP4><<<B, 256, 0, stream_>>>(
            d_hidden_B, weights_.lm_norm_w, d_head_x_q_, d_head_x_sf_, B, ModelSpec::L_RMS_EPS,
            advance_conv_ring ? d_seq_slots_ : nullptr,
            advance_conv_ring ? d_conv_ring_head_ : nullptr);
    }

    constexpr int V_REAL = ModelSpec::L_VOCAB;     // 248144
    constexpr int V_PAD  = ModelSpec::L_VOCAB_PAD; // 248192 (multiple of 128!)
    const int CHUNK      = (B <= 768) ? 32768 : 16384; // Keep <= 35 MiB chunk strictly L2-hot @ B=1024+!
    size_t row_bytes     = (hd.fmt == LF_MXFP8) ? 2048ull : 1024ull;
    size_t sf_per_128row = (hd.fmt == LF_MXFP8) ? (16ull * 512ull) : (32ull * 512ull);
    for (int v0 = 0; v0 < V_PAD; v0 += CHUNK) {
        int cv_pad  = std::min(CHUNK, V_PAD - v0);
        int valid_v = std::max(0, std::min(cv_pad, V_REAL - v0));
        const uint8_t* w_sub  = hd.data + (size_t)v0 * row_bytes;
        const uint8_t* sf_sub = hd.sf + (size_t)(v0 >> 7) * sf_per_128row;
        gemm_quant_slice(B, cv_pad, 2048, hd.fmt, w_sub, sf_sub, hd.gs_host,
                         d_head_x_q_, d_head_x_sf_, d_head_chunk_, 0.0f, nullptr);
        k_chunked_argmax_bf16<<<B, 256, 0, stream_>>>(
            d_head_chunk_, d_best_id_, d_best_val_, d_full_logits,
            B, cv_pad, valid_v, v0, V_REAL);
    }
}

void MiniCpmV47Engine::run_lm_head(
    int B, const __nv_bfloat16* d_hidden_B,
    int32_t* h_next_ids, float* d_full_logits, bool advance_conv_ring
) {
    run_lm_head_async(B, d_hidden_B, d_full_logits, advance_conv_ring);
    MC_CUDA_CHECK(cudaMemcpyAsync(h_next_ids, d_best_id_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// ============================================================================
// Batch Generation (Prefill + Greedy Decode)
// ============================================================================
std::vector<GenerationResult> MiniCpmV47Engine::generate_batch(
    const std::vector<PromptInput>& prompts,
    const __nv_bfloat16* d_vis_feats,
    int max_new_tokens,
    bool dump_first_logits,
    bool capture_layer_dumps,
    std::vector<float>* out_layer0,
    std::vector<float>* out_layer3,
    std::vector<float>* out_layer39
) {
    int B = (int)prompts.size();
    if (B <= 0 || B > cfg_.max_batch) throw std::runtime_error("Invalid batch size");
    int pages_per_seq = early_pages_per_seq_;

    std::vector<int32_t> h_ids, h_vslot, h_pt, h_ph, h_pw, h_kv_pg, h_kv_off;
    std::vector<int32_t> h_starts(B), h_lens(B), h_slots(B);
    std::vector<int32_t> h_qo_ind(B + 1, 0), h_kv_ind(B + 1, 0), h_kv_indices, h_kv_last(B);
    std::vector<const PromptInput*> chunk_ptrs(B);

    for (int b = 0; b < B; ++b) {
        const auto& pr = prompts[b];
        chunk_ptrs[b] = &pr;
        int len = (int)pr.input_ids.size();
        h_starts[b] = (int)h_ids.size();
        h_lens[b]   = len;
        h_slots[b]  = b;
        h_qo_ind[b + 1] = h_qo_ind[b] + len;

        int np = (len + cfg_.page_size - 1) / cfg_.page_size;
        int pg_base = b * pages_per_seq;
        for (int p = 0; p < np; ++p) h_kv_indices.push_back(pg_base + p);
        h_kv_ind[b + 1] = (int)h_kv_indices.size();
        h_kv_last[b] = (len % cfg_.page_size == 0) ? cfg_.page_size : (len % cfg_.page_size);

        int vcur = 0;
        for (int t = 0; t < len; ++t) {
            h_ids.push_back(pr.input_ids[t]);
            h_pt.push_back(pr.pos_t[t]);
            h_ph.push_back(pr.pos_h[t]);
            h_pw.push_back(pr.pos_w[t]);
            h_kv_pg.push_back(pg_base + t / cfg_.page_size);
            h_kv_off.push_back(t % cfg_.page_size);
            if (pr.input_ids[t] == ModelSpec::IMAGE_TOKEN_ID && vcur < pr.vis_count) {
                h_vslot.push_back(pr.vis_offset + vcur++);
            } else {
                h_vslot.push_back(-1);
            }
        }
    }
    int T_tot = (int)h_ids.size();

    auto t_pre0 = std::chrono::steady_clock::now();
    MC_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_,    h_ids.data(),    T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_slot_idx_, h_vslot.data(),  T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_t_,        h_pt.data(),     T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_h_,        h_ph.data(),     T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_w_,        h_pw.data(),     T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_id_,   h_kv_pg.data(),  T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_off_,  h_kv_off.data(), T_tot * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_starts_,   h_starts.data(), B * 4,     cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     h_lens.data(),   B * 4,     cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_,    h_slots.data(),  B * 4,     cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_,    h_qo_ind.data(), (B + 1) * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr_,    h_kv_ind.data(), (B + 1) * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices_,   h_kv_indices.data(), h_kv_indices.size() * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len_,  h_kv_last.data(), B * 4, cudaMemcpyHostToDevice, stream_));

    auto prune_ctx = prepare_prefill_prune(chunk_ptrs, h_starts, h_lens, h_slots);
    PrefillPlanHandle prefill_plan{};
    if (!prune_ctx.active || n_early_fa_ > 0) {
        prefill_plan = fi_plan_paged_fa(
            fi_ws_, h_qo_ind.data(), h_kv_ind.data(), T_tot, B, cfg_.page_size,
            /*causal=*/true, /*enable_cuda_graph=*/false, /*uniform_q_len=*/-1,
            stream_, /*disable_split_kv=*/false, cfg_.kv_fp8);
    }

    k_embed_and_scatter_vision<<<T_tot, 256, 0, stream_>>>(
        d_input_ids_, weights_.lm_embed_w, d_vis_feats, d_vis_slot_idx_, d_x_, T_tot, 2048, nullptr);

    run_lm_layers(T_tot, B, /*is_prefill=*/true, prefill_plan,
                  capture_layer_dumps, out_layer0, out_layer3, out_layer39, nullptr, nullptr, &prune_ctx);

    k_gather_last_tokens<<<B, 256, 0, stream_>>>(
        d_x_, prune_ctx.active ? d_seq_starts_p_ : d_seq_starts_,
        prune_ctx.active ? d_seq_lens_p_ : d_seq_lens_, d_last_h_, B);

    float* d_full_lgt = nullptr;
    if (dump_first_logits) {
        MC_CUDA_CHECK(cudaMalloc(&d_full_lgt, (size_t)B * ModelSpec::L_VOCAB * sizeof(float)));
    }
    std::vector<int32_t> next_ids(B);
    run_lm_head(B, d_last_h_, next_ids.data(), d_full_lgt);
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();

    std::vector<GenerationResult> results(B);
    for (int b = 0; b < B; ++b) {
        results[b].prefill_ms = prefill_ms;
        results[b].token_ids.push_back(next_ids[b]);
        if (dump_first_logits) {
            results[b].first_step_logits.resize(ModelSpec::L_VOCAB);
            MC_CUDA_CHECK(cudaMemcpy(
                results[b].first_step_logits.data(),
                d_full_lgt + (size_t)b * ModelSpec::L_VOCAB,
                ModelSpec::L_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    if (d_full_lgt) cudaFree(d_full_lgt);

    // Decode loop (tracks dual early/late KV lengths when V13 mid-layer pruning is active!)
    std::vector<int32_t> cur_len_early = h_lens;
    std::vector<int32_t> cur_len_late  = prune_ctx.active ? prune_ctx.h_lens_pruned : h_lens;
    std::vector<uint8_t> finished(B, 0);
    for (int b = 0; b < B; ++b) {
        if (next_ids[b] == ModelSpec::EOS_IM_END || next_ids[b] == ModelSpec::EOS_ENDOFTEXT) finished[b] = 1;
    }

    std::vector<int32_t> d_qo_h(B + 1);
    for (int b = 0; b <= B; ++b) d_qo_h[b] = b;
    MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_, d_qo_h.data(), (B + 1) * 4, cudaMemcpyHostToDevice, stream_));

    int32_t* h_dtok  = h_dec_meta_ + 0 * dec_meta_stride_;
    int32_t* h_dpos  = h_dec_meta_ + 1 * dec_meta_stride_;
    int32_t* h_dpg   = h_dec_meta_ + 2 * dec_meta_stride_;
    int32_t* h_dpo   = h_dec_meta_ + 3 * dec_meta_stride_;
    int32_t* h_dkvi  = h_dec_meta_ + 4 * dec_meta_stride_;
    int32_t* h_dkvl  = h_dec_meta_ + 5 * dec_meta_stride_;
    int32_t* h_dkvid = h_dec_meta_ + 6 * dec_meta_stride_;
    int32_t* h_epg   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 0 * dec_meta_stride_) : nullptr;
    int32_t* h_epo   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 1 * dec_meta_stride_) : nullptr;
    int32_t* h_ekvi  = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 2 * dec_meta_stride_) : nullptr;
    int32_t* h_ekvl  = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 3 * dec_meta_stride_) : nullptr;
    int32_t* h_ekvid = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 4 * dec_meta_stride_) : nullptr;
    auto t_dec0 = std::chrono::steady_clock::now();

    for (int step = 1; step < max_new_tokens; ++step) {
        bool any_alive = false;
        for (int b = 0; b < B; ++b) if (!finished[b]) { any_alive = true; break; }
        if (!any_alive) break;

        int kv_cur = 0, ekv_cur = 0;
        h_dkvi[0] = 0;
        if (n_early_fa_ > 0) h_ekvi[0] = 0;
        for (int b = 0; b < B; ++b) {
            int pos_early = cur_len_early[b];
            int pos_late  = cur_len_late[b];
            h_dtok[b] = next_ids[b];
            h_dpos[b] = pos_early + prompts[b].rope_delta;
            int l_base = b * late_pages_per_seq_;
            h_dpg[b] = l_base + pos_late / cfg_.page_size;
            h_dpo[b] = pos_late % cfg_.page_size;
            cur_len_late[b]  = pos_late + 1;
            cur_len_early[b] = pos_early + 1;

            int np_l = (cur_len_late[b] + cfg_.page_size - 1) / cfg_.page_size;
            for (int p = 0; p < np_l; ++p) h_dkvid[kv_cur++] = l_base + p;
            h_dkvi[b + 1] = kv_cur;
            h_dkvl[b] = (cur_len_late[b] % cfg_.page_size == 0) ? cfg_.page_size : (cur_len_late[b] % cfg_.page_size);

            if (n_early_fa_ > 0) {
                int e_base = b * early_pages_per_seq_;
                h_epg[b] = e_base + pos_early / cfg_.page_size;
                h_epo[b] = pos_early % cfg_.page_size;
                int np_e = (cur_len_early[b] + cfg_.page_size - 1) / cfg_.page_size;
                for (int p = 0; p < np_e; ++p) h_ekvid[ekv_cur++] = e_base + p;
                h_ekvi[b + 1] = ekv_cur;
                h_ekvl[b] = (cur_len_early[b] % cfg_.page_size == 0) ? cfg_.page_size : (cur_len_early[b] % cfg_.page_size);
            }
        }

        size_t dma_bytes = (6 * dec_meta_stride_ + (size_t)kv_cur) * sizeof(int32_t);
        MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_, h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, stream_));
        if (n_early_fa_ > 0) {
            size_t edma_bytes = (4 * dec_meta_stride_ + (size_t)ekv_cur) * sizeof(int32_t);
            MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_early_, h_dec_meta_early_, edma_bytes, cudaMemcpyHostToDevice, stream_));
        }

        PrefillPlanHandle dec_plan{};
        if (!(cfg_.kv_fp8 && cfg_.fa_sm120_dec)) {
            if (n_early_fa_ > 0) {
                std::vector<int32_t> worst_kvi(B + 1);
                int mp = early_pages_per_seq_ + 2;
                for (int b = 0; b <= B; ++b) worst_kvi[b] = b * mp;
                dec_plan = fi_plan_paged_fa(
                    fi_ws_, d_qo_h.data(), worst_kvi.data(), B, B, cfg_.page_size,
                    /*causal=*/false, /*enable_cuda_graph=*/true, /*uniform_q_len=*/1,
                    stream_, /*disable_split_kv=*/true, cfg_.kv_fp8);
            } else {
                dec_plan = fi_plan_paged_fa(
                    fi_ws_, d_qo_h.data(), h_dkvi, B, B, cfg_.page_size,
                    /*causal=*/false, /*enable_cuda_graph=*/false, /*uniform_q_len=*/1,
                    stream_, /*disable_split_kv=*/(B >= 64), cfg_.kv_fp8);
            }
        }

        k_embed_and_scatter_vision<<<B, 256, 0, stream_>>>(
            d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, B, 2048, nullptr);

        run_lm_layers(B, B, /*is_prefill=*/false, dec_plan, false, nullptr, nullptr, nullptr, nullptr);
        run_lm_head(B, d_x_, next_ids.data(), nullptr, /*advance_conv_ring=*/true);

        for (int b = 0; b < B; ++b) {
            if (!finished[b]) {
                results[b].token_ids.push_back(next_ids[b]);
                if (next_ids[b] == ModelSpec::EOS_IM_END || next_ids[b] == ModelSpec::EOS_ENDOFTEXT) {
                    finished[b] = 1;
                }
            }
        }
    }

    double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    for (int b = 0; b < B; ++b) results[b].decode_ms = decode_ms;
    return results;
}

// ============================================================================
// High-Concurrency Throughput Benchmark (with optional per-component profiling)
// ============================================================================
static void estimate_post_vit_prune_counts(
    const VisionBatchInput& vb, int orig_prompt_len,
    int vit_prune_layer, int vit_prune_ratio,
    int& out_nt, int& out_vc
) {
    int mf = vb.use_vit_merger ? 16 : 4;
    int orig_vc = vb.total_patches / mf;
    if (!vb.use_vit_merger && vit_prune_layer > 0 && vit_prune_ratio > 1) {
        int vc = 0;
        for (auto [h, w] : vb.target_sizes) {
            int nsp = (h / 2) * (w / 2);
            vc += std::max(1, (nsp + vit_prune_ratio - 1) / vit_prune_ratio);
        }
        out_vc = vc;
        out_nt = orig_prompt_len - (orig_vc - vc);
    } else {
        out_vc = orig_vc;
        out_nt = orig_prompt_len;
    }
}

static PromptInput filter_prompt_by_vis_mask(const PromptInput& pr, const uint8_t* mask, int mask_len) {
    PromptInput out;
    out.input_ids.reserve(pr.input_ids.size());
    out.pos_t.reserve(pr.pos_t.size());
    out.pos_h.reserve(pr.pos_h.size());
    out.pos_w.reserve(pr.pos_w.size());
    int vc = 0, kept = 0;
    for (size_t t = 0; t < pr.input_ids.size(); ++t) {
        if (pr.input_ids[t] == ModelSpec::IMAGE_TOKEN_ID) {
            bool keep = (vc < mask_len) ? (mask[vc] != 0) : true;
            ++vc;
            if (!keep) continue;
            ++kept;
        }
        out.input_ids.push_back(pr.input_ids[t]);
        out.pos_t.push_back(pr.pos_t[t]);
        out.pos_h.push_back(pr.pos_h[t]);
        out.pos_w.push_back(pr.pos_w[t]);
    }
    // Preserve exact Canvas M-RoPE start position for Decode tokens!
    out.rope_delta = ((int)pr.input_ids.size() + pr.rope_delta) - (int)out.input_ids.size();
    out.vis_offset = pr.vis_offset;
    out.vis_count  = kept;
    return out;
}

MiniCpmV47Engine::BenchReport MiniCpmV47Engine::benchmark_batch(
    const VisionBatchInput& single_img_vb,
    const PromptInput& single_prompt,
    int B,
    int max_new_tokens,
    bool include_vision_per_img,
    bool profile_decode_step,
    bool diverse_routing
) {
    BenchReport rep{};
    rep.batch_size = B;
    rep.prompt_len = (int)single_prompt.input_ids.size();
    rep.gen_tokens = max_new_tokens;

    // 1. Vision encoding (batched in chunks up to max_vision_patches, pinned H2D staging!)
    MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto tv0 = std::chrono::steady_clock::now();
    int single_vis_tok = 0;
    __nv_bfloat16* d_single_vis = nullptr;
    std::vector<uint8_t> kept_mask_last;
    if (include_vision_per_img) {
        int max_imgs_per_chunk = std::max(1, cfg_.max_vision_patches / single_img_vb.total_patches);
        int done = 0;
        while (done < B) {
            int cur = std::min(max_imgs_per_chunk, B - done);
            VisionBatchInput vbc;
            vbc.total_patches = cur * single_img_vb.total_patches;
            vbc.use_vit_merger = single_img_vb.use_vit_merger;
            vbc.target_sizes.reserve(cur * single_img_vb.target_sizes.size());
            int single_w = single_img_vb.total_patches * 14;
            int chunk_w  = vbc.total_patches * 14;
            for (int c = 0; c < 3; ++c) {
                for (int r = 0; r < 14; ++r) {
                    const __nv_bfloat16* src_row = single_img_vb.pixel_values_host + ((size_t)c * 14 + r) * single_w;
                    __nv_bfloat16* dst_row = h_vis_pv_pin_ + ((size_t)c * 14 + r) * chunk_w;
                    for (int k = 0; k < cur; ++k) {
                        std::memcpy(dst_row + (size_t)k * single_w, src_row, single_w * 2);
                    }
                }
            }
            for (int k = 0; k < cur; ++k) {
                vbc.target_sizes.insert(vbc.target_sizes.end(),
                                        single_img_vb.target_sizes.begin(), single_img_vb.target_sizes.end());
            }
            vbc.pixel_values_host = h_vis_pv_pin_;
            int chunk_vis_tok = 0;
            d_single_vis = encode_vision(vbc, &chunk_vis_tok, profile_decode_step ? &rep.profile : nullptr,
                                         nullptr, &kept_mask_last);
            single_vis_tok = chunk_vis_tok / cur;
            done += cur;
        }
    } else {
        d_single_vis = encode_vision(single_img_vb, &single_vis_tok, profile_decode_step ? &rep.profile : nullptr,
                                     nullptr, &kept_mask_last);
    }
    MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
    rep.vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

    PromptInput eff_prompt = single_prompt;
    if (!kept_mask_last.empty()) {
        int orig_vis_per_img = single_img_vb.total_patches / (single_img_vb.use_vit_merger ? 16 : 4);
        eff_prompt = filter_prompt_by_vis_mask(single_prompt, kept_mask_last.data(), orig_vis_per_img);
        rep.prompt_len = (int)eff_prompt.input_ids.size();
    }

    // 2. Chunked Prefill across all B sequences (up to max_prefill_tokens per chunk!)
    int pages_per_seq = early_pages_per_seq_;
    int plen = (int)eff_prompt.input_ids.size();
    int plen_late = plen;
    int max_pre_seqs = std::max(1, cfg_.max_prefill_tokens / plen);

    auto tp0 = std::chrono::steady_clock::now();
    std::vector<int32_t> next_ids(B, 0);
    for (int s0 = 0; s0 < B; s0 += max_pre_seqs) {
        int nb = std::min(max_pre_seqs, B - s0);
        int T = nb * plen;
        std::vector<int32_t> h_ids(T), h_vslot(T), h_pt(T), h_ph(T), h_pw(T), h_kv_pg(T), h_kv_off(T);
        std::vector<int32_t> h_starts(nb), h_lens(nb), h_slots(nb);
        std::vector<int32_t> h_qo(nb + 1, 0), h_kvi(nb + 1, 0), h_kv_idx, h_kvl(nb);
        std::vector<const PromptInput*> chunk_ptrs(nb, &eff_prompt);
        int np = (plen + cfg_.page_size - 1) / cfg_.page_size;
        for (int j = 0; j < nb; ++j) {
            int b = s0 + j;
            h_starts[j] = j * plen;
            h_lens[j]   = plen;
            h_slots[j]  = b;
            h_qo[j + 1] = (j + 1) * plen;
            int pg_base = b * pages_per_seq;
            for (int p = 0; p < np; ++p) h_kv_idx.push_back(pg_base + p);
            h_kvi[j + 1] = (int)h_kv_idx.size();
            h_kvl[j] = (plen % cfg_.page_size == 0) ? cfg_.page_size : (plen % cfg_.page_size);
            int vc = 0;
            for (int t = 0; t < plen; ++t) {
                int idx = j * plen + t;
                h_ids[idx] = eff_prompt.input_ids[t];
                h_pt[idx]  = eff_prompt.pos_t[t];
                h_ph[idx]  = eff_prompt.pos_h[t];
                h_pw[idx]  = eff_prompt.pos_w[t];
                h_kv_pg[idx]  = pg_base + t / cfg_.page_size;
                h_kv_off[idx] = t % cfg_.page_size;
                h_vslot[idx]  = (h_ids[idx] == ModelSpec::IMAGE_TOKEN_ID && vc < single_vis_tok) ? (vc++) : -1;
            }
        }
        MC_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_,    h_ids.data(),    T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_slot_idx_, h_vslot.data(),  T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_t_,        h_pt.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_h_,        h_ph.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_w_,        h_pw.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_id_,   h_kv_pg.data(),  T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_off_,  h_kv_off.data(), T * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_starts_,   h_starts.data(), nb * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     h_lens.data(),   nb * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_,    h_slots.data(),  nb * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_,    h_qo.data(),     (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr_,    h_kvi.data(),    (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices_,   h_kv_idx.data(), h_kv_idx.size() * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len_,  h_kvl.data(),    nb * 4, cudaMemcpyHostToDevice, stream_));

        auto prune_ctx = prepare_prefill_prune(chunk_ptrs, h_starts, h_lens, h_slots);
        if (prune_ctx.active) plen_late = prune_ctx.h_lens_pruned[0];
        PrefillPlanHandle pplan{};
        if (!prune_ctx.active || n_early_fa_ > 0) {
            pplan = fi_plan_paged_fa(
                fi_ws_, h_qo.data(), h_kvi.data(), T, nb, cfg_.page_size,
                true, false, plen, stream_, false, cfg_.kv_fp8);
        }
        k_embed_and_scatter_vision<<<T, 256, 0, stream_>>>(
            d_input_ids_, weights_.lm_embed_w, d_single_vis, d_vis_slot_idx_, d_x_, T, 2048, nullptr);
        bool do_pprof = profile_decode_step && (s0 == 0);
        if (do_pprof) { rep.prefill_chunk_T = T; rep.prefill_chunk_B = nb; }
        run_lm_layers(T, nb, true, pplan, false, nullptr, nullptr, nullptr,
                      do_pprof ? &rep.prefill_profile : nullptr, nullptr, &prune_ctx);
        k_gather_last_tokens<<<nb, 256, 0, stream_>>>(
            d_x_, prune_ctx.active ? d_seq_starts_p_ : d_seq_starts_,
            prune_ctx.active ? d_seq_lens_p_ : d_seq_lens_, d_last_h_, nb);
        run_lm_head(nb, d_last_h_, next_ids.data() + s0, nullptr);
    }
    MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
    rep.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    // 3. Full-Batch Decode with Static CUDA Graph (zero CPU launch overhead & zero re-plan!)
    std::vector<int32_t> h_slots(B), d_qo_h(B + 1);
    for (int b = 0; b < B; ++b) { h_slots[b] = b; d_qo_h[b] = b; }
    d_qo_h[B] = B;
    MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_, h_slots.data(), B * 4, cudaMemcpyHostToDevice, stream_));
    MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_, d_qo_h.data(), (B + 1) * 4, cudaMemcpyHostToDevice, stream_));

    // Pre-plan static FlashInfer decode using worst-case KV pages so kv_chunk_size >= max_seq_len!
    std::vector<int32_t> init_kv_ind(B + 1);
    int max_pages_per_seq = ((n_early_fa_ > 0) ? early_pages_per_seq_ : late_pages_per_seq_) + 2;
    for (int b = 0; b <= B; ++b) init_kv_ind[b] = b * max_pages_per_seq;
    auto static_dplan = fi_plan_paged_fa(
        fi_dec_ws_, d_qo_h.data(), init_kv_ind.data(), B, B, cfg_.page_size,
        /*causal=*/false, /*enable_cuda_graph=*/true, /*uniform_q_len=*/1,
        stream_, /*disable_split_kv=*/true, cfg_.kv_fp8);

    // Pre-warm & auto-tune all cuBLASLt decode plans (MXFP8 / NVFP4 / FP16) before CUDA Graph capture!
    auto mode_of = [](const QuantLinear& ql) { return (ql.fmt == LF_MXFP8) ? 5 : 7; };
    get_gemm_plan(B, 12352, 2048, mode_of(weights_.layers[0].gdn_in));
    get_gemm_plan(B, 2048,  4096, mode_of(weights_.layers[0].gdn_o));
    get_gemm_plan(B, 9216,  2048, mode_of(weights_.layers[3].fa_qkv));
    get_gemm_plan(B, 2048,  4096, mode_of(weights_.layers[3].fa_o));
    get_gemm_plan(B, 256,   2048, 4);
    get_gemm_plan(B, 1024,  2048, mode_of(weights_.layers[0].moe_sh_gu));
    get_gemm_plan(B, 2048,  512,  mode_of(weights_.layers[0].moe_sh_dn));
    constexpr int V_PAD = ModelSpec::L_VOCAB_PAD;
    for (int v0 = 0; v0 < V_PAD; v0 += 16384) {
        get_gemm_plan(B, std::min(16384, V_PAD - v0), 2048, mode_of(weights_.lm_head));
    }

    // Capture full 40-layer + lm_head decode step into a single CUDA Graph!
    cudaGraph_t dec_graph = nullptr;
    cudaGraphExec_t dec_graph_exec = nullptr;
    if (!profile_decode_step && max_new_tokens > 2) {
        MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        MC_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        k_embed_and_scatter_vision<<<B, 256, 0, stream_>>>(
            d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, B, 2048, nullptr);
        run_lm_layers(B, B, false, static_dplan, false, nullptr, nullptr, nullptr, nullptr, &fi_dec_ws_);
        run_lm_head_async(B, d_x_, nullptr, /*advance_conv_ring=*/true);
        MC_CUDA_CHECK(cudaStreamEndCapture(stream_, &dec_graph));
        MC_CUDA_CHECK(cudaGraphInstantiate(&dec_graph_exec, dec_graph, nullptr, nullptr, 0));
    }

    // V10 1-Shot Contiguous Pinned Decode Metadata DMA (9 DMAs -> 1 DMA!)
    int32_t* p_next_ids = h_dec_meta_ + 0 * dec_meta_stride_;
    int32_t* p_pos      = h_dec_meta_ + 1 * dec_meta_stride_;
    int32_t* p_pg       = h_dec_meta_ + 2 * dec_meta_stride_;
    int32_t* p_po       = h_dec_meta_ + 3 * dec_meta_stride_;
    int32_t* p_kv_ind   = h_dec_meta_ + 4 * dec_meta_stride_;
    int32_t* p_kv_last  = h_dec_meta_ + 5 * dec_meta_stride_;
    int32_t* p_kv_idx   = h_dec_meta_ + 6 * dec_meta_stride_;
    int32_t* pe_pg      = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 0 * dec_meta_stride_) : nullptr;
    int32_t* pe_po      = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 1 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvi     = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 2 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvl     = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 3 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvidx   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 4 * dec_meta_stride_) : nullptr;
    std::memcpy(p_next_ids, next_ids.data(), B * sizeof(int32_t));

    auto td0 = std::chrono::steady_clock::now();

    for (int step = 1; step < max_new_tokens; ++step) {
        int pos_early = plen + step - 1;
        int cur_early = pos_early + 1;
        int pos_late  = plen_late + step - 1;
        int cur_late  = pos_late + 1;
        int mpos      = pos_early + eff_prompt.rope_delta;
        int np_l      = (cur_late + cfg_.page_size - 1) / cfg_.page_size;
        int last_l    = (cur_late % cfg_.page_size == 0) ? cfg_.page_size : (cur_late % cfg_.page_size);
        int np_e      = (cur_early + cfg_.page_size - 1) / cfg_.page_size;
        int last_e    = (cur_early % cfg_.page_size == 0) ? cfg_.page_size : (cur_early % cfg_.page_size);

        p_kv_ind[0] = 0;
        if (n_early_fa_ > 0) pe_kvi[0] = 0;
        for (int b = 0; b < B; ++b) {
            int l_base = b * late_pages_per_seq_;
            p_pos[b] = mpos;
            p_pg[b]  = l_base + pos_late / cfg_.page_size;
            p_po[b]  = pos_late % cfg_.page_size;
            for (int p = 0; p < np_l; ++p) p_kv_idx[(size_t)b * np_l + p] = l_base + p;
            p_kv_ind[b + 1] = (b + 1) * np_l;
            p_kv_last[b] = last_l;

            if (n_early_fa_ > 0) {
                int e_base = b * early_pages_per_seq_;
                pe_pg[b] = e_base + pos_early / cfg_.page_size;
                pe_po[b] = pos_early % cfg_.page_size;
                for (int p = 0; p < np_e; ++p) pe_kvidx[(size_t)b * np_e + p] = e_base + p;
                pe_kvi[b + 1] = (b + 1) * np_e;
                pe_kvl[b] = last_e;
            }
        }
        if (diverse_routing) {
            for (int b = 0; b < B; ++b) {
                p_next_ids[b] = 1000 + ((b * 997 + step * 313) % 120000);
            }
        }
        size_t dma_bytes = (6 * dec_meta_stride_ + (size_t)B * np_l) * sizeof(int32_t);
        MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_, h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, stream_));
        if (n_early_fa_ > 0) {
            size_t edma_bytes = (4 * dec_meta_stride_ + (size_t)B * np_e) * sizeof(int32_t);
            MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_early_, h_dec_meta_early_, edma_bytes, cudaMemcpyHostToDevice, stream_));
        }

        if (dec_graph_exec) {
            MC_CUDA_CHECK(cudaGraphLaunch(dec_graph_exec, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(p_next_ids, d_best_id_, B * 4, cudaMemcpyDeviceToHost, stream_));
            MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            k_embed_and_scatter_vision<<<B, 256, 0, stream_>>>(
                d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, B, 2048, nullptr);
            bool do_prof = profile_decode_step && (step == max_new_tokens / 2);
            LayerProfile step_prof = rep.profile;
            run_lm_layers(B, B, false, static_dplan, false, nullptr, nullptr, nullptr, do_prof ? &step_prof : nullptr, &fi_dec_ws_);
            auto th0 = std::chrono::steady_clock::now();
            run_lm_head(B, d_x_, p_next_ids, nullptr, /*advance_conv_ring=*/true);
            if (do_prof) {
                step_prof.lm_head_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
                rep.profile = step_prof;
            }
        }
    }
    if (dec_graph_exec) cudaGraphExecDestroy(dec_graph_exec);
    if (dec_graph) cudaGraphDestroy(dec_graph);
    rep.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    rep.total_ms  = rep.vision_ms + rep.prefill_ms + rep.decode_ms;
    rep.img_per_sec = (double)B / (rep.total_ms / 1000.0);
    rep.decode_tok_per_sec = (double)B * (max_new_tokens - 1) / (rep.decode_ms / 1000.0);

    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    rep.free_vram_mb = fb / (1024 * 1024);
    rep.used_vram_mb = (tb - fb) / (1024 * 1024);
    return rep;
}

// ============================================================================
// True Continuous Batching across N variable-length images & captions
//   - Chunked Vision + Prefill refills free slots in-place without touching active slots
//   - Static CUDA Graph runs full-batch variable-KV-length decode with 0 re-planning!
// ============================================================================
std::vector<std::vector<int32_t>> MiniCpmV47Engine::run_continuous_batching(
    const std::vector<ContinuousBatchItem>& items,
    int max_new_tokens,
    ContinuousBatchStats* out_stats
) {
    const int N = (int)items.size();
    std::vector<std::vector<int32_t>> outputs(N);
    ContinuousBatchStats st{};
    st.total_images = N;
    if (N == 0) { if (out_stats) *out_stats = st; return outputs; }

    const int B_max = std::min(cfg_.max_batch, N);
    const int pages_per_seq = early_pages_per_seq_;

    // Multi-Bucket Static Decode CUDA Graphs (eliminates tail-wave idle slots!)
    // + Decoupled Full-4096-Token Refill (accumulates Vision sub-chunks into d_vis_out_!)
    std::vector<int32_t> h_all_slots(B_max), h_dec_qo(B_max + 1);
    for (int s = 0; s < B_max; ++s) { h_all_slots[s] = s; h_dec_qo[s] = s; }
    h_dec_qo[B_max] = B_max;

    struct DecBucket {
        int B = 0;
        FlashInferWorkspace ws;
        PrefillPlanHandle plan;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        void destroy() {
            if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
            if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
            ws.destroy();
        }
    };

    auto mode_of = [](const QuantLinear& ql) { return (ql.fmt == LF_MXFP8) ? 5 : 7; };
    auto warm_dec_gemms = [&](int B_bkt) {
        get_gemm_plan(B_bkt, 12352, 2048, mode_of(weights_.layers[0].gdn_in));
        get_gemm_plan(B_bkt, 2048,  4096, mode_of(weights_.layers[0].gdn_o));
        get_gemm_plan(B_bkt, 9216,  2048, mode_of(weights_.layers[3].fa_qkv));
        get_gemm_plan(B_bkt, 2048,  4096, mode_of(weights_.layers[3].fa_o));
        get_gemm_plan(B_bkt, 256,   2048, 4);
        get_gemm_plan(B_bkt, 1024,  2048, mode_of(weights_.layers[0].moe_sh_gu));
        get_gemm_plan(B_bkt, 2048,  512,  mode_of(weights_.layers[0].moe_sh_dn));
        for (int v0 = 0; v0 < ModelSpec::L_VOCAB_PAD; v0 += 16384) {
            get_gemm_plan(B_bkt, std::min(16384, ModelSpec::L_VOCAB_PAD - v0), 2048, mode_of(weights_.lm_head));
        }
    };

    std::vector<int> bkt_sizes;
    if (B_max >= 8 && max_new_tokens > 1) {
        const int cands[] = {64, 128, 256, 384, 512};
        for (int c : cands) if (c < B_max) bkt_sizes.push_back(c);
        bkt_sizes.push_back(B_max);
    } else {
        bkt_sizes.push_back(B_max);
    }

    int max_pages_per_seq = ((n_early_fa_ > 0) ? early_pages_per_seq_ : late_pages_per_seq_) + 2;
    std::vector<DecBucket> buckets(bkt_sizes.size());
    for (size_t bi = 0; bi < bkt_sizes.size(); ++bi) {
        int Bb = bkt_sizes[bi];
        buckets[bi].B = Bb;
        buckets[bi].ws.init(0, 1ull * 1024 * 1024);
        std::vector<int32_t> init_kv_ind(Bb + 1);
        for (int s = 0; s <= Bb; ++s) init_kv_ind[s] = s * max_pages_per_seq;
        buckets[bi].plan = fi_plan_paged_fa(
            buckets[bi].ws, h_dec_qo.data(), init_kv_ind.data(), Bb, Bb, cfg_.page_size,
            /*causal=*/false, /*enable_cuda_graph=*/true, /*uniform_q_len=*/1,
            stream_, /*disable_split_kv=*/true, cfg_.kv_fp8);
        warm_dec_gemms(Bb);
        if (B_max >= 8 && max_new_tokens > 1) {
            MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
            MC_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
            k_embed_and_scatter_vision<<<Bb, 256, 0, stream_>>>(
                d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, Bb, 2048, nullptr);
            run_lm_layers(Bb, Bb, false, buckets[bi].plan, false, nullptr, nullptr, nullptr, nullptr, &buckets[bi].ws);
            run_lm_head_async(Bb, d_x_, nullptr, /*advance_conv_ring=*/true);
            MC_CUDA_CHECK(cudaStreamEndCapture(stream_, &buckets[bi].graph));
            MC_CUDA_CHECK(cudaGraphInstantiate(&buckets[bi].exec, buckets[bi].graph, nullptr, nullptr, 0));
        }
    }

    // V10 1-Shot Contiguous Decode Metadata DMA!
    int32_t* p_tok   = h_dec_meta_ + 0 * dec_meta_stride_;
    int32_t* p_pos   = h_dec_meta_ + 1 * dec_meta_stride_;
    int32_t* p_pg    = h_dec_meta_ + 2 * dec_meta_stride_;
    int32_t* p_po    = h_dec_meta_ + 3 * dec_meta_stride_;
    int32_t* p_kvi   = h_dec_meta_ + 4 * dec_meta_stride_;
    int32_t* p_kvl   = h_dec_meta_ + 5 * dec_meta_stride_;
    int32_t* p_kvidx = h_dec_meta_ + 6 * dec_meta_stride_;
    int32_t* pe_pg   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 0 * dec_meta_stride_) : nullptr;
    int32_t* pe_po   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 1 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvi  = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 2 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvl  = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 3 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvidx= (n_early_fa_ > 0) ? (h_dec_meta_early_ + 4 * dec_meta_stride_) : nullptr;

    struct SlotState {
        int item_idx = -1;
        int cur_len = 0;       // early / full prompt + gen length (also for M-RoPE!)
        int cur_len_late = 0;  // pruned prompt + gen length for late FA layers!
        int rope_delta = 0;
        int32_t next_tok = 0;
        int gen_count = 0;
    };
    std::vector<SlotState> slots(B_max);
    int active_count = 0;
    int next_item = 0;
    int64_t sum_active_slots = 0;
    const int refill_thresh = std::min(B_max, std::max(8, B_max / 8));

    auto t_all0 = std::chrono::steady_clock::now();
    std::vector<__nv_bfloat16> h_chunk_pv;

    auto refill_free_slots = [&]() {
        std::vector<int> free_list;
        for (int s = 0; s < B_max; ++s) if (slots[s].item_idx < 0) free_list.push_back(s);
        size_t f_pos = 0;
        while (f_pos < free_list.size() && next_item < N) {
            // Pack 1 FULL prefill chunk up to max_prefill_tokens (decoupled from max_vision_patches!)
            std::vector<std::pair<int, int>> chunk_pairs; // (item_idx, slot)
            int sum_tokens = 0, sum_vis_toks = 0;
            while (f_pos < free_list.size() && next_item < N) {
                const auto& it_next = items[next_item];
                int nt = 0, vc = 0;
                estimate_post_vit_prune_counts(
                    it_next.vision, (int)it_next.prompt.input_ids.size(),
                    cfg_.vit_prune_layer, cfg_.vit_prune_ratio, nt, vc);
                if (!chunk_pairs.empty() &&
                    (sum_tokens + nt > cfg_.max_prefill_tokens ||
                     sum_vis_toks + vc > (int)vis_out_cap_tokens_ ||
                     it_next.vision.use_vit_merger != items[chunk_pairs[0].first].vision.use_vit_merger)) {
                    break;
                }
                chunk_pairs.push_back({next_item++, free_list[f_pos++]});
                sum_tokens   += nt;
                sum_vis_toks += vc;
            }
            if (chunk_pairs.empty()) break;

            // 1. Sub-chunked Batched Vision Encode accumulating directly into d_vis_out_ (pinned H2D staging!)
            auto tv0 = std::chrono::steady_clock::now();
            std::vector<int> item_vis_off(chunk_pairs.size()), item_vis_cnt(chunk_pairs.size());
            std::vector<PromptInput> eff_prompts(chunk_pairs.size());
            int vis_tok_off = 0;
            size_t k_beg = 0;
            while (k_beg < chunk_pairs.size()) {
                size_t k_end = k_beg;
                int sub_patches = 0;
                while (k_end < chunk_pairs.size()) {
                    int np = items[chunk_pairs[k_end].first].vision.total_patches;
                    if (k_end > k_beg && sub_patches + np > cfg_.max_vision_patches) break;
                    sub_patches += np;
                    ++k_end;
                }
                VisionBatchInput vbc;
                vbc.total_patches = sub_patches;
                vbc.use_vit_merger = items[chunk_pairs[k_beg].first].vision.use_vit_merger;
                int chunk_w = sub_patches * 14;
                int col_off = 0;
                int sub_vis_start = vis_tok_off;
                std::vector<int> orig_vc_sub(k_end - k_beg);
                for (size_t k = k_beg; k < k_end; ++k) {
                    const auto& vb = items[chunk_pairs[k].first].vision;
                    int sw = vb.total_patches * 14;
                    for (int c = 0; c < 3; ++c) {
                        for (int r = 0; r < 14; ++r) {
                            std::memcpy(
                                h_vis_pv_pin_ + ((size_t)c * 14 + r) * chunk_w + col_off,
                                vb.pixel_values_host + ((size_t)c * 14 + r) * sw,
                                (size_t)sw * 2);
                        }
                    }
                    col_off += sw;
                    vbc.target_sizes.insert(vbc.target_sizes.end(), vb.target_sizes.begin(), vb.target_sizes.end());
                    int mf = vb.use_vit_merger ? 16 : 4;
                    orig_vc_sub[k - k_beg] = vb.total_patches / mf;
                }
                vbc.pixel_values_host = h_vis_pv_pin_;
                int n_vis_sub = 0;
                std::vector<uint8_t> sub_kept_mask;
                encode_vision(vbc, &n_vis_sub, nullptr, d_vis_out_ + (size_t)sub_vis_start * 2048, &sub_kept_mask);
                int mask_cursor = 0;
                for (size_t k = k_beg; k < k_end; ++k) {
                    int it_idx = chunk_pairs[k].first;
                    int ovc = orig_vc_sub[k - k_beg];
                    if (!sub_kept_mask.empty()) {
                        eff_prompts[k] = filter_prompt_by_vis_mask(
                            items[it_idx].prompt, sub_kept_mask.data() + mask_cursor, ovc);
                        int kvc = eff_prompts[k].vis_count;
                        item_vis_off[k] = vis_tok_off;
                        item_vis_cnt[k] = kvc;
                        vis_tok_off += kvc;
                        mask_cursor += ovc;
                    } else {
                        eff_prompts[k] = items[it_idx].prompt;
                        item_vis_off[k] = vis_tok_off;
                        item_vis_cnt[k] = ovc;
                        vis_tok_off += ovc;
                    }
                }
                k_beg = k_end;
            }
            MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
            __nv_bfloat16* d_vis = d_vis_out_;
            st.vision_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            // 2. Full-4096-token Chunked Prefill directly into assigned slots
            auto tp0 = std::chrono::steady_clock::now();
            int nb = (int)chunk_pairs.size();
            std::vector<int32_t> h_ids, h_vslot, h_pt, h_ph, h_pw, h_kv_pg, h_kv_off;
            h_ids.reserve(sum_tokens); h_vslot.reserve(sum_tokens);
            h_pt.reserve(sum_tokens);  h_ph.reserve(sum_tokens); h_pw.reserve(sum_tokens);
            h_kv_pg.reserve(sum_tokens); h_kv_off.reserve(sum_tokens);
            std::vector<int32_t> h_starts(nb), h_lens(nb), h_slots(nb);
            std::vector<int32_t> h_qo(nb + 1, 0), h_kvi(nb + 1, 0), h_kv_idx, h_kvl(nb);
            std::vector<const PromptInput*> chunk_ptrs(nb);

            for (int j = 0; j < nb; ++j) {
                int sl     = chunk_pairs[j].second;
                const auto& pr = eff_prompts[j];
                chunk_ptrs[j] = &pr;
                int len = (int)pr.input_ids.size();
                st.total_prompt_tokens += len;
                h_starts[j] = (int)h_ids.size();
                h_lens[j]   = len;
                h_slots[j]  = sl;
                h_qo[j + 1] = h_qo[j] + len;

                int np = (len + cfg_.page_size - 1) / cfg_.page_size;
                int pg_base = sl * pages_per_seq;
                for (int p = 0; p < np; ++p) h_kv_idx.push_back(pg_base + p);
                h_kvi[j + 1] = (int)h_kv_idx.size();
                h_kvl[j] = (len % cfg_.page_size == 0) ? cfg_.page_size : (len % cfg_.page_size);

                int vc = 0;
                for (int t = 0; t < len; ++t) {
                    h_ids.push_back(pr.input_ids[t]);
                    h_pt.push_back(pr.pos_t[t]);
                    h_ph.push_back(pr.pos_h[t]);
                    h_pw.push_back(pr.pos_w[t]);
                    h_kv_pg.push_back(pg_base + t / cfg_.page_size);
                    h_kv_off.push_back(t % cfg_.page_size);
                    if (pr.input_ids[t] == ModelSpec::IMAGE_TOKEN_ID && vc < item_vis_cnt[j]) {
                        h_vslot.push_back(item_vis_off[j] + vc++);
                    } else {
                        h_vslot.push_back(-1);
                    }
                }
            }
            int T = (int)h_ids.size();
            MC_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_,    h_ids.data(),    T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_slot_idx_, h_vslot.data(),  T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_t_,        h_pt.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_h_,        h_ph.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_w_,        h_pw.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_id_,   h_kv_pg.data(),  T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_off_,  h_kv_off.data(), T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_starts_,   h_starts.data(), nb * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     h_lens.data(),   nb * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_,    h_slots.data(),  nb * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_,    h_qo.data(),     (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr_,    h_kvi.data(),    (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices_,   h_kv_idx.data(), h_kv_idx.size() * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len_,  h_kvl.data(),    nb * 4, cudaMemcpyHostToDevice, stream_));

            auto prune_ctx = prepare_prefill_prune(chunk_ptrs, h_starts, h_lens, h_slots);
            PrefillPlanHandle pplan{};
            if (!prune_ctx.active || n_early_fa_ > 0) {
                pplan = fi_plan_paged_fa(
                    fi_ws_, h_qo.data(), h_kvi.data(), T, nb, cfg_.page_size,
                    true, false, -1, stream_, false, cfg_.kv_fp8);
            }
            k_embed_and_scatter_vision<<<T, 256, 0, stream_>>>(
                d_input_ids_, weights_.lm_embed_w, d_vis, d_vis_slot_idx_, d_x_, T, 2048, nullptr);
            run_lm_layers(T, nb, true, pplan, false, nullptr, nullptr, nullptr, nullptr, nullptr, &prune_ctx);
            k_gather_last_tokens<<<nb, 256, 0, stream_>>>(
                d_x_, prune_ctx.active ? d_seq_starts_p_ : d_seq_starts_,
                prune_ctx.active ? d_seq_lens_p_ : d_seq_lens_, d_last_h_, nb);
            std::vector<int32_t> first_toks(nb);
            run_lm_head(nb, d_last_h_, first_toks.data(), nullptr, /*advance_conv_ring=*/false);
            st.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            ++st.prefill_chunks;

            for (int j = 0; j < nb; ++j) {
                int it_idx = chunk_pairs[j].first;
                int sl     = chunk_pairs[j].second;
                int32_t tok = first_toks[j];
                outputs[it_idx].push_back(tok);
                ++st.total_output_tokens;
                bool done = (tok == ModelSpec::EOS_IM_END || tok == ModelSpec::EOS_ENDOFTEXT || max_new_tokens <= 1);
                if (!done) {
                    slots[sl].item_idx     = it_idx;
                    slots[sl].cur_len      = h_lens[j];
                    slots[sl].cur_len_late = prune_ctx.active ? prune_ctx.h_lens_pruned[j] : h_lens[j];
                    slots[sl].rope_delta   = eff_prompts[j].rope_delta;
                    slots[sl].next_tok     = tok;
                    slots[sl].gen_count    = 1;
                    ++active_count;
                }
            }
        }
        // Restore invariant slot & qo_indptr tables shared across ALL decode graph buckets!
        MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_, h_all_slots.data(), B_max * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_, h_dec_qo.data(), (B_max + 1) * 4, cudaMemcpyHostToDevice, stream_));
    };

    while (next_item < N || active_count > 0) {
        int free_cnt = B_max - active_count;
        if (next_item < N && (active_count == 0 || free_cnt >= refill_thresh || (N - next_item <= free_cnt && free_cnt >= 4))) {
            refill_free_slots();
            if (active_count == 0) continue;
        }

        // Select smallest captured Decode CUDA Graph bucket covering all active slots!
        int hi_slot = 0;
        for (int s = 0; s < B_max; ++s) if (slots[s].item_idx >= 0) hi_slot = s + 1;
        size_t bi = buckets.size() - 1;
        for (size_t k = 0; k < buckets.size(); ++k) {
            if (buckets[k].B >= hi_slot) { bi = k; break; }
        }
        auto& bkt = buckets[bi];
        const int B_step = bkt.B;

        auto td0 = std::chrono::steady_clock::now();
        int kv_cursor = 0, ekv_cursor = 0;
        p_kvi[0] = 0;
        if (n_early_fa_ > 0) pe_kvi[0] = 0;
        for (int s = 0; s < B_step; ++s) {
            int l_base = s * late_pages_per_seq_;
            int e_base = s * early_pages_per_seq_;
            if (slots[s].item_idx >= 0) {
                int pos_early = slots[s].cur_len;
                int new_early = pos_early + 1;
                int pos_late  = slots[s].cur_len_late;
                int new_late  = pos_late + 1;
                p_tok[s] = slots[s].next_tok;
                p_pos[s] = pos_early + slots[s].rope_delta;
                p_pg[s]  = l_base + pos_late / cfg_.page_size;
                p_po[s]  = pos_late % cfg_.page_size;
                slots[s].cur_len      = new_early;
                slots[s].cur_len_late = new_late;
                int np_l = (new_late + cfg_.page_size - 1) / cfg_.page_size;
                for (int p = 0; p < np_l; ++p) p_kvidx[kv_cursor++] = l_base + p;
                p_kvi[s + 1] = kv_cursor;
                p_kvl[s] = (new_late % cfg_.page_size == 0) ? cfg_.page_size : (new_late % cfg_.page_size);

                if (n_early_fa_ > 0) {
                    pe_pg[s] = e_base + pos_early / cfg_.page_size;
                    pe_po[s] = pos_early % cfg_.page_size;
                    int np_e = (new_early + cfg_.page_size - 1) / cfg_.page_size;
                    for (int p = 0; p < np_e; ++p) pe_kvidx[ekv_cursor++] = e_base + p;
                    pe_kvi[s + 1] = ekv_cursor;
                    pe_kvl[s] = (new_early % cfg_.page_size == 0) ? cfg_.page_size : (new_early % cfg_.page_size);
                }
            } else {
                p_tok[s] = 0; p_pos[s] = 0; p_pg[s] = l_base; p_po[s] = 0;
                p_kvidx[kv_cursor++] = l_base;
                p_kvi[s + 1] = kv_cursor;
                p_kvl[s] = 1;
                if (n_early_fa_ > 0) {
                    pe_pg[s] = e_base; pe_po[s] = 0;
                    pe_kvidx[ekv_cursor++] = e_base;
                    pe_kvi[s + 1] = ekv_cursor;
                    pe_kvl[s] = 1;
                }
            }
        }
        size_t dma_bytes = (6 * dec_meta_stride_ + (size_t)kv_cursor) * sizeof(int32_t);
        MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_, h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, stream_));
        if (n_early_fa_ > 0) {
            size_t edma_bytes = (4 * dec_meta_stride_ + (size_t)ekv_cursor) * sizeof(int32_t);
            MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_early_, h_dec_meta_early_, edma_bytes, cudaMemcpyHostToDevice, stream_));
        }

        if (bkt.exec) {
            MC_CUDA_CHECK(cudaGraphLaunch(bkt.exec, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(p_tok, d_best_id_, B_step * 4, cudaMemcpyDeviceToHost, stream_));
            MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            k_embed_and_scatter_vision<<<B_step, 256, 0, stream_>>>(
                d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, B_step, 2048, nullptr);
            run_lm_layers(B_step, B_step, false, bkt.plan, false, nullptr, nullptr, nullptr, nullptr, &bkt.ws);
            run_lm_head(B_step, d_x_, p_tok, nullptr, /*advance_conv_ring=*/true);
        }
        st.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        sum_active_slots += active_count;
        ++st.decode_steps;

        for (int s = 0; s < B_step; ++s) {
            if (slots[s].item_idx < 0) continue;
            int32_t tok = p_tok[s];
            outputs[slots[s].item_idx].push_back(tok);
            ++st.total_output_tokens;
            slots[s].next_tok = tok;
            slots[s].gen_count++;
            if (tok == ModelSpec::EOS_IM_END || tok == ModelSpec::EOS_ENDOFTEXT ||
                slots[s].gen_count >= max_new_tokens ||
                slots[s].cur_len + 1 >= cfg_.max_seq_len ||
                slots[s].cur_len_late + 1 >= late_max_seq_len_) {
                slots[s].item_idx = -1;
                --active_count;
            }
        }
    }

    for (auto& bkt : buckets) bkt.destroy();

    st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    st.img_per_sec = (double)N / (st.total_ms / 1000.0);
    st.decode_tok_per_sec = (double)st.total_output_tokens / (std::max(st.decode_ms, 1e-6) / 1000.0);
    st.avg_active_slots = (st.decode_steps > 0) ? ((double)sum_active_slots / st.decode_steps) : 0.0;
    if (out_stats) *out_stats = st;
    return outputs;
}

// ============================================================================
// V10 Offline High-Throughput Phased-Wave Pipeline
//   Sacrifices TTFT intentionally for maximum offline captioning throughput:
//   1. Pulls lookahead wave pool from AsyncImagePrefetcher (disk/nvJPEG overlapped with GPU!)
//   2. Buckets strictly by (use_vit_merger, crop_bucket, prompt_len) so every wave is homogeneous!
//   3. Runs Mega-Batched Vision -> Full-Chunk Prefill (TILE_M=64) -> 100% Saturated Static-Graph Decode
//      with in-place wave slot compaction so tail waves hit exact minimal graph buckets!
// ============================================================================
std::vector<std::vector<int32_t>> MiniCpmV47Engine::run_offline_pipeline(
    int total_expected_images,
    const OfflinePullFn& pull_fn,
    int max_new_tokens,
    int wave_pool_mult,
    OfflineStats* out_stats
) {
    std::vector<std::vector<int32_t>> outputs(std::max(0, total_expected_images));
    OfflineStats st{};
    st.total_images = total_expected_images;
    if (total_expected_images <= 0) { if (out_stats) *out_stats = st; return outputs; }

    const int B_max = std::min(cfg_.max_batch, total_expected_images);
    const int pages_per_seq = early_pages_per_seq_;
    const int pool_target = std::max(B_max, B_max * std::max(1, wave_pool_mult));

    std::vector<int32_t> h_all_slots(B_max), h_dec_qo(B_max + 1);
    for (int s = 0; s < B_max; ++s) { h_all_slots[s] = s; h_dec_qo[s] = s; }
    h_dec_qo[B_max] = B_max;

    struct DecBucket {
        int B = 0;
        bool initialized = false;
        bool warmed_eager = false;
        FlashInferWorkspace ws;
        PrefillPlanHandle plan;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        void destroy() {
            if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
            if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
            ws.destroy();
        }
    };
    auto mode_of = [](const QuantLinear& ql) { return (ql.fmt == LF_MXFP8) ? 5 : 7; };
    auto warm_dec_gemms = [&](int Bb) {
        get_gemm_plan(Bb, 12352, 2048, mode_of(weights_.layers[0].gdn_in));
        get_gemm_plan(Bb, 2048,  4096, mode_of(weights_.layers[0].gdn_o));
        get_gemm_plan(Bb, 9216,  2048, mode_of(weights_.layers[3].fa_qkv));
        get_gemm_plan(Bb, 2048,  4096, mode_of(weights_.layers[3].fa_o));
        get_gemm_plan(Bb, 256,   2048, 4);
        get_gemm_plan(Bb, 1024,  2048, mode_of(weights_.layers[0].moe_sh_gu));
        get_gemm_plan(Bb, 2048,  512,  mode_of(weights_.layers[0].moe_sh_dn));
        for (int v0 = 0; v0 < ModelSpec::L_VOCAB_PAD; v0 += 16384) {
            get_gemm_plan(Bb, std::min(16384, ModelSpec::L_VOCAB_PAD - v0), 2048, mode_of(weights_.lm_head));
        }
    };

    std::vector<int> bkt_sizes;
    if (B_max >= 8 && max_new_tokens > 1) {
        const int cands[] = {128, 256, 512};
        for (int c : cands) if (c < B_max) bkt_sizes.push_back(c);
        bkt_sizes.push_back(B_max);
    } else {
        bkt_sizes.push_back(B_max);
    }
    int max_pages_per_seq = ((n_early_fa_ > 0) ? early_pages_per_seq_ : late_pages_per_seq_) + 2;
    std::vector<DecBucket> buckets(bkt_sizes.size());
    for (size_t bi = 0; bi < bkt_sizes.size(); ++bi) {
        buckets[bi].B = bkt_sizes[bi];
    }
    auto ensure_bucket_plan = [&](DecBucket& bkt) {
        if (bkt.initialized) return;
        int Bb = bkt.B;
        bkt.ws.init(0, 1ull * 1024 * 1024);
        std::vector<int32_t> init_kv_ind(Bb + 1);
        for (int s = 0; s <= Bb; ++s) init_kv_ind[s] = s * max_pages_per_seq;
        bkt.plan = fi_plan_paged_fa(
            bkt.ws, h_dec_qo.data(), init_kv_ind.data(), Bb, Bb, cfg_.page_size,
            false, true, 1, stream_, true, cfg_.kv_fp8);
        warm_dec_gemms(Bb);
        bkt.initialized = true;
    };

    int32_t* p_tok   = h_dec_meta_ + 0 * dec_meta_stride_;
    int32_t* p_pos   = h_dec_meta_ + 1 * dec_meta_stride_;
    int32_t* p_pg    = h_dec_meta_ + 2 * dec_meta_stride_;
    int32_t* p_po    = h_dec_meta_ + 3 * dec_meta_stride_;
    int32_t* p_kvi   = h_dec_meta_ + 4 * dec_meta_stride_;
    int32_t* p_kvl   = h_dec_meta_ + 5 * dec_meta_stride_;
    int32_t* p_kvidx = h_dec_meta_ + 6 * dec_meta_stride_;
    int32_t* pe_pg   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 0 * dec_meta_stride_) : nullptr;
    int32_t* pe_po   = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 1 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvi  = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 2 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvl  = (n_early_fa_ > 0) ? (h_dec_meta_early_ + 3 * dec_meta_stride_) : nullptr;
    int32_t* pe_kvidx= (n_early_fa_ > 0) ? (h_dec_meta_early_ + 4 * dec_meta_stride_) : nullptr;

    // Bucketed lookahead queues: key = (use_vit_merger ? 100 : 0) + crop_bucket (0=1crop, 1=2..4, 2=5..9)
    std::unordered_map<int, std::vector<OfflineItem>> bkt_queues;
    auto bucket_key = [](const OfflineItem& it) -> int {
        int cb = (it.crop_count <= 1) ? 0 : ((it.crop_count <= 4) ? 1 : 2);
        return (it.vision.use_vit_merger ? 100 : 0) + cb;
    };

    bool eof = false;
    int queued_total = 0;
    auto top_up_pool = [&]() {
        while (!eof && queued_total < pool_target) {
            auto tio0 = std::chrono::steady_clock::now();
            std::vector<OfflineItem> pulled;
            bool alive = pull_fn(std::min(512, pool_target - queued_total), pulled);
            st.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
            for (auto& it : pulled) {
                bkt_queues[bucket_key(it)].push_back(std::move(it));
                ++queued_total;
            }
            if (!alive && pulled.empty()) eof = true;
            if (pulled.empty() && !alive) break;
            if (queued_total >= B_max && pulled.empty()) break;
        }
    };

    auto t_all0 = std::chrono::steady_clock::now();
    std::vector<__nv_bfloat16> h_chunk_pv;
    int64_t sum_active_slots = 0;

    while (true) {
        top_up_pool();
        // Pick the fullest bucket (or any full >= B_max bucket immediately!)
        int best_k = -1;
        size_t best_sz = 0;
        for (const auto& kv : bkt_queues) {
            if (kv.second.size() > best_sz) { best_sz = kv.second.size(); best_k = kv.first; }
        }
        if (best_sz == 0) break;

        auto& qvec = bkt_queues[best_k];
        // Sort bucket by prompt length so mega-chunk prefill has minimal variance!
        std::sort(qvec.begin(), qvec.end(), [](const OfflineItem& a, const OfflineItem& b) {
            return a.prompt.input_ids.size() < b.prompt.input_ids.size();
        });
        int B_wave = std::min<int>(B_max, static_cast<int>(qvec.size()));
        std::vector<OfflineItem> wave;
        wave.reserve(B_wave);
        for (int i = 0; i < B_wave; ++i) wave.push_back(std::move(qvec[i]));
        qvec.erase(qvec.begin(), qvec.begin() + B_wave);
        queued_total -= B_wave;
        ++st.num_waves;

        // Phased Wave: Phase 1 (Mega-Vision) + Phase 2 (Full-4096/8192 Chunked Prefill) across all B_wave slots
        struct WaveSlot {
            int orig_idx = -1;
            int cur_len = 0;
            int cur_len_late = 0;
            int rope_delta = 0;
            int32_t next_tok = 0;
            int gen_count = 0;
            bool active = false;
        };
        std::vector<WaveSlot> wslots(B_wave);
        int active_count = 0;

        int w_pos = 0;
        while (w_pos < B_wave) {
            int w_end = w_pos;
            int sum_tokens = 0, sum_vis_toks = 0;
            while (w_end < B_wave) {
                int nt = 0, vc = 0;
                estimate_post_vit_prune_counts(
                    wave[w_end].vision, (int)wave[w_end].prompt.input_ids.size(),
                    cfg_.vit_prune_layer, cfg_.vit_prune_ratio, nt, vc);
                if (w_end > w_pos && (sum_tokens + nt > cfg_.max_prefill_tokens || sum_vis_toks + vc > (int)vis_out_cap_tokens_)) break;
                sum_tokens += nt;
                sum_vis_toks += vc;
                ++w_end;
            }
            int nb = w_end - w_pos;

            // Phase 1: Mega-Batched Vision into d_vis_out_
            auto tv0 = std::chrono::steady_clock::now();
            std::vector<int> item_vis_off(nb), item_vis_cnt(nb);
            std::vector<PromptInput> eff_prompts(nb);
            int vis_tok_off = 0;
            int k_beg = 0;
            while (k_beg < nb) {
                int k_end = k_beg;
                int sub_patches = 0;
                while (k_end < nb) {
                    int np = wave[w_pos + k_end].vision.total_patches;
                    if (k_end > k_beg && sub_patches + np > cfg_.max_vision_patches) break;
                    sub_patches += np;
                    ++k_end;
                }
                VisionBatchInput vbc;
                vbc.total_patches = sub_patches;
                vbc.use_vit_merger = wave[w_pos + k_beg].vision.use_vit_merger;
                int chunk_w = sub_patches * 14;
                int col_off = 0;
                int sub_vis_start = vis_tok_off;
                std::vector<int> orig_vc_sub(k_end - k_beg);
                for (int k = k_beg; k < k_end; ++k) {
                    const auto& vb = wave[w_pos + k].vision;
                    int sw = vb.total_patches * 14;
                    for (int c = 0; c < 3; ++c) {
                        for (int r = 0; r < 14; ++r) {
                            std::memcpy(
                                h_vis_pv_pin_ + ((size_t)c * 14 + r) * chunk_w + col_off,
                                vb.pixel_values_host + ((size_t)c * 14 + r) * sw,
                                (size_t)sw * 2);
                        }
                    }
                    col_off += sw;
                    vbc.target_sizes.insert(vbc.target_sizes.end(), vb.target_sizes.begin(), vb.target_sizes.end());
                    int mf = vb.use_vit_merger ? 16 : 4;
                    orig_vc_sub[k - k_beg] = vb.total_patches / mf;
                }
                vbc.pixel_values_host = h_vis_pv_pin_;
                int n_vis_sub = 0;
                std::vector<uint8_t> sub_kept_mask;
                encode_vision(vbc, &n_vis_sub, nullptr, d_vis_out_ + (size_t)sub_vis_start * 2048, &sub_kept_mask);
                int mask_cursor = 0;
                for (int k = k_beg; k < k_end; ++k) {
                    int ovc = orig_vc_sub[k - k_beg];
                    if (!sub_kept_mask.empty()) {
                        eff_prompts[k] = filter_prompt_by_vis_mask(
                            wave[w_pos + k].prompt, sub_kept_mask.data() + mask_cursor, ovc);
                        int kvc = eff_prompts[k].vis_count;
                        item_vis_off[k] = vis_tok_off;
                        item_vis_cnt[k] = kvc;
                        vis_tok_off += kvc;
                        mask_cursor += ovc;
                    } else {
                        eff_prompts[k] = wave[w_pos + k].prompt;
                        item_vis_off[k] = vis_tok_off;
                        item_vis_cnt[k] = ovc;
                        vis_tok_off += ovc;
                    }
                }
                k_beg = k_end;
            }
            MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
            st.vision_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            // Phase 2: Mega-Chunk Prefill (TILE_M=64 W4A4 1,676T!)
            auto tp0 = std::chrono::steady_clock::now();
            std::vector<int32_t> h_ids, h_vslot, h_pt, h_ph, h_pw, h_kv_pg, h_kv_off;
            h_ids.reserve(sum_tokens); h_vslot.reserve(sum_tokens);
            h_pt.reserve(sum_tokens);  h_ph.reserve(sum_tokens); h_pw.reserve(sum_tokens);
            h_kv_pg.reserve(sum_tokens); h_kv_off.reserve(sum_tokens);
            std::vector<int32_t> h_starts(nb), h_lens(nb), h_slots(nb);
            std::vector<int32_t> h_qo(nb + 1, 0), h_kvi(nb + 1, 0), h_kv_idx, h_kvl(nb);
            std::vector<const PromptInput*> chunk_ptrs(nb);

            for (int j = 0; j < nb; ++j) {
                int sl = w_pos + j;
                const auto& pr = eff_prompts[j];
                chunk_ptrs[j] = &pr;
                int len = (int)pr.input_ids.size();
                st.total_prompt_tokens += len;
                h_starts[j] = (int)h_ids.size();
                h_lens[j]   = len;
                h_slots[j]  = sl;
                h_qo[j + 1] = h_qo[j] + len;

                int np = (len + cfg_.page_size - 1) / cfg_.page_size;
                int pg_base = sl * pages_per_seq;
                for (int p = 0; p < np; ++p) h_kv_idx.push_back(pg_base + p);
                h_kvi[j + 1] = (int)h_kv_idx.size();
                h_kvl[j] = (len % cfg_.page_size == 0) ? cfg_.page_size : (len % cfg_.page_size);

                int vc = 0;
                for (int t = 0; t < len; ++t) {
                    h_ids.push_back(pr.input_ids[t]);
                    h_pt.push_back(pr.pos_t[t]);
                    h_ph.push_back(pr.pos_h[t]);
                    h_pw.push_back(pr.pos_w[t]);
                    h_kv_pg.push_back(pg_base + t / cfg_.page_size);
                    h_kv_off.push_back(t % cfg_.page_size);
                    if (pr.input_ids[t] == ModelSpec::IMAGE_TOKEN_ID && vc < item_vis_cnt[j]) {
                        h_vslot.push_back(item_vis_off[j] + vc++);
                    } else {
                        h_vslot.push_back(-1);
                    }
                }
            }
            int T = (int)h_ids.size();
            MC_CUDA_CHECK(cudaMemcpyAsync(d_input_ids_,    h_ids.data(),    T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_vis_slot_idx_, h_vslot.data(),  T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_t_,        h_pt.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_h_,        h_ph.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_pos_w_,        h_pw.data(),     T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_id_,   h_kv_pg.data(),  T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_page_off_,  h_kv_off.data(), T * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_starts_,   h_starts.data(), nb * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     h_lens.data(),   nb * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_,    h_slots.data(),  nb * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_,    h_qo.data(),     (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indptr_,    h_kvi.data(),    (nb + 1) * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_indices_,   h_kv_idx.data(), h_kv_idx.size() * 4, cudaMemcpyHostToDevice, stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(d_kv_last_len_,  h_kvl.data(),    nb * 4, cudaMemcpyHostToDevice, stream_));

            auto prune_ctx = prepare_prefill_prune(chunk_ptrs, h_starts, h_lens, h_slots);
            PrefillPlanHandle pplan{};
            if (!prune_ctx.active || n_early_fa_ > 0) {
                pplan = fi_plan_paged_fa(
                    fi_ws_, h_qo.data(), h_kvi.data(), T, nb, cfg_.page_size,
                    true, false, -1, stream_, false, cfg_.kv_fp8);
            }
            k_embed_and_scatter_vision<<<T, 256, 0, stream_>>>(
                d_input_ids_, weights_.lm_embed_w, d_vis_out_, d_vis_slot_idx_, d_x_, T, 2048, nullptr);
            run_lm_layers(T, nb, true, pplan, false, nullptr, nullptr, nullptr, nullptr, nullptr, &prune_ctx);
            k_gather_last_tokens<<<nb, 256, 0, stream_>>>(
                d_x_, prune_ctx.active ? d_seq_starts_p_ : d_seq_starts_,
                prune_ctx.active ? d_seq_lens_p_ : d_seq_lens_, d_last_h_, nb);
            std::vector<int32_t> first_toks(nb);
            run_lm_head(nb, d_last_h_, first_toks.data(), nullptr, /*advance_conv_ring=*/false);
            st.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            ++st.prefill_chunks;

            for (int j = 0; j < nb; ++j) {
                int sl = w_pos + j;
                int oi = wave[sl].orig_idx;
                int32_t tok = first_toks[j];
                if (oi >= 0 && oi < (int)outputs.size()) outputs[oi].push_back(tok);
                ++st.total_output_tokens;
                bool done = (tok == ModelSpec::EOS_IM_END || tok == ModelSpec::EOS_ENDOFTEXT || max_new_tokens <= 1);
                if (!done) {
                    wslots[sl].orig_idx     = oi;
                    wslots[sl].cur_len      = h_lens[j];
                    wslots[sl].cur_len_late = prune_ctx.active ? prune_ctx.h_lens_pruned[j] : h_lens[j];
                    wslots[sl].rope_delta   = eff_prompts[j].rope_delta;
                    wslots[sl].next_tok     = tok;
                    wslots[sl].gen_count    = 1;
                    wslots[sl].active       = true;
                    ++active_count;
                }
            }
            w_pos = w_end;
        }

        // Phase 3: 100% Saturated Static-Graph Decode across B_wave (1-shot DMA, auto bucket shrink on EOS!)
        MC_CUDA_CHECK(cudaMemcpyAsync(d_seq_slots_, h_all_slots.data(), B_max * 4, cudaMemcpyHostToDevice, stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(d_qo_indptr_, h_dec_qo.data(), (B_max + 1) * 4, cudaMemcpyHostToDevice, stream_));

        while (active_count > 0) {
            int hi_slot = 0;
            for (int s = 0; s < B_wave; ++s) if (wslots[s].active) hi_slot = s + 1;
            size_t bi = buckets.size() - 1;
            for (size_t k = 0; k < buckets.size(); ++k) {
                if (buckets[k].B >= hi_slot) { bi = k; break; }
            }
            auto& bkt = buckets[bi];
            const int B_step = bkt.B;

            auto td0 = std::chrono::steady_clock::now();
            int kv_cursor = 0, ekv_cursor = 0;
            p_kvi[0] = 0;
            if (n_early_fa_ > 0) pe_kvi[0] = 0;
            for (int s = 0; s < B_step; ++s) {
                int l_base = s * late_pages_per_seq_;
                int e_base = s * early_pages_per_seq_;
                if (s < B_wave && wslots[s].active) {
                    int pos_early = wslots[s].cur_len;
                    int new_early = pos_early + 1;
                    int pos_late  = wslots[s].cur_len_late;
                    int new_late  = pos_late + 1;
                    p_tok[s] = wslots[s].next_tok;
                    p_pos[s] = pos_early + wslots[s].rope_delta;
                    p_pg[s]  = l_base + pos_late / cfg_.page_size;
                    p_po[s]  = pos_late % cfg_.page_size;
                    wslots[s].cur_len      = new_early;
                    wslots[s].cur_len_late = new_late;
                    int np_l = (new_late + cfg_.page_size - 1) / cfg_.page_size;
                    for (int p = 0; p < np_l; ++p) p_kvidx[kv_cursor++] = l_base + p;
                    p_kvi[s + 1] = kv_cursor;
                    p_kvl[s] = (new_late % cfg_.page_size == 0) ? cfg_.page_size : (new_late % cfg_.page_size);

                    if (n_early_fa_ > 0) {
                        pe_pg[s] = e_base + pos_early / cfg_.page_size;
                        pe_po[s] = pos_early % cfg_.page_size;
                        int np_e = (new_early + cfg_.page_size - 1) / cfg_.page_size;
                        for (int p = 0; p < np_e; ++p) pe_kvidx[ekv_cursor++] = e_base + p;
                        pe_kvi[s + 1] = ekv_cursor;
                        pe_kvl[s] = (new_early % cfg_.page_size == 0) ? cfg_.page_size : (new_early % cfg_.page_size);
                    }
                } else {
                    p_tok[s] = 0; p_pos[s] = 0; p_pg[s] = l_base; p_po[s] = 0;
                    p_kvidx[kv_cursor++] = l_base;
                    p_kvi[s + 1] = kv_cursor;
                    p_kvl[s] = 1;
                    if (n_early_fa_ > 0) {
                        pe_pg[s] = e_base; pe_po[s] = 0;
                        pe_kvidx[ekv_cursor++] = e_base;
                        pe_kvi[s + 1] = ekv_cursor;
                        pe_kvl[s] = 1;
                    }
                }
            }
            size_t dma_bytes = (6 * dec_meta_stride_ + (size_t)kv_cursor) * sizeof(int32_t);
            MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_, h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, stream_));
            if (n_early_fa_ > 0) {
                size_t edma_bytes = (4 * dec_meta_stride_ + (size_t)ekv_cursor) * sizeof(int32_t);
                MC_CUDA_CHECK(cudaMemcpyAsync(d_dec_meta_early_, h_dec_meta_early_, edma_bytes, cudaMemcpyHostToDevice, stream_));
            }

            ensure_bucket_plan(bkt);
            if (!bkt.exec && bkt.warmed_eager && B_max >= 8 && max_new_tokens > 2) {
                // Lazy capture AFTER first eager execution has initialized all SM120 cuBLASLt modules!
                MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
                MC_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                k_embed_and_scatter_vision<<<B_step, 256, 0, stream_>>>(
                    d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, B_step, 2048, nullptr);
                run_lm_layers(B_step, B_step, false, bkt.plan, false, nullptr, nullptr, nullptr, nullptr, &bkt.ws);
                run_lm_head_async(B_step, d_x_, nullptr, /*advance_conv_ring=*/true);
                MC_CUDA_CHECK(cudaStreamEndCapture(stream_, &bkt.graph));
                MC_CUDA_CHECK(cudaGraphInstantiate(&bkt.exec, bkt.graph, nullptr, nullptr, 0));
            }
            if (bkt.exec) {
                MC_CUDA_CHECK(cudaGraphLaunch(bkt.exec, stream_));
                MC_CUDA_CHECK(cudaMemcpyAsync(p_tok, d_best_id_, B_step * 4, cudaMemcpyDeviceToHost, stream_));
                MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                k_embed_and_scatter_vision<<<B_step, 256, 0, stream_>>>(
                    d_dec_meta_, weights_.lm_embed_w, nullptr, nullptr, d_x_, B_step, 2048, nullptr);
                run_lm_layers(B_step, B_step, false, bkt.plan, false, nullptr, nullptr, nullptr, nullptr, &bkt.ws);
                run_lm_head(B_step, d_x_, p_tok, nullptr, /*advance_conv_ring=*/true);
                bkt.warmed_eager = true;
            }
            st.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            sum_active_slots += active_count;
            ++st.decode_steps;

            for (int s = 0; s < std::min(B_step, B_wave); ++s) {
                if (!wslots[s].active) continue;
                int32_t tok = p_tok[s];
                if (wslots[s].orig_idx >= 0 && wslots[s].orig_idx < (int)outputs.size()) {
                    outputs[wslots[s].orig_idx].push_back(tok);
                }
                ++st.total_output_tokens;
                wslots[s].next_tok = tok;
                wslots[s].gen_count++;
                if (tok == ModelSpec::EOS_IM_END || tok == ModelSpec::EOS_ENDOFTEXT ||
                    wslots[s].gen_count >= max_new_tokens ||
                    wslots[s].cur_len + 1 >= cfg_.max_seq_len ||
                    wslots[s].cur_len_late + 1 >= late_max_seq_len_) {
                    wslots[s].active = false;
                    --active_count;
                }
            }
        }
    }

    for (auto& bkt : buckets) bkt.destroy();
    st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    st.img_per_sec = (double)total_expected_images / (std::max(st.total_ms, 1e-6) / 1000.0);
    st.decode_tok_per_sec = (double)st.total_output_tokens / (std::max(st.decode_ms, 1e-6) / 1000.0);
    st.avg_active_slots = (st.decode_steps > 0) ? ((double)sum_active_slots / st.decode_steps) : 0.0;
    if (out_stats) *out_stats = st;
    return outputs;
}

void MiniCpmV47Engine::dump_state_similarity(int seq_len_for_fa) {
    MC_CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto cos_f32 = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += (double)a[i] * b[i];
            na  += (double)a[i] * a[i];
            nb  += (double)b[i] * b[i];
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    };
    if (cfg_.gdn_mode == GdnStateMode::FP32) {
        const size_t n_el = 32ull * 128ull * 128ull;
        std::vector<std::vector<float>> states(ModelSpec::L_GDN_LAYERS, std::vector<float>(n_el));
        for (int i = 0; i < ModelSpec::L_GDN_LAYERS; ++i) {
            MC_CUDA_CHECK(cudaMemcpy(states[i].data(), d_gdn_state_[i], n_el * sizeof(float), cudaMemcpyDeviceToHost));
        }
        std::cout << "\n=== CROSS-LAYER GDN STATE COSINE SIMILARITY (FP32, slot 0) ===\n";
        for (int i = 0; i + 1 < ModelSpec::L_GDN_LAYERS; ++i) {
            double c1 = cos_f32(states[i], states[i + 1]);
            double c2 = (i + 2 < ModelSpec::L_GDN_LAYERS) ? cos_f32(states[i], states[i + 2]) : 0.0;
            std::cout << "  gdn[" << std::setw(2) << i << " -> " << std::setw(2) << (i + 1) << "] cos="
                      << std::fixed << std::setprecision(4) << c1;
            if (i + 2 < ModelSpec::L_GDN_LAYERS) std::cout << " | [+2] cos=" << c2;
            if ((i % 3) == 2) std::cout << "  (across FA boundary)";
            std::cout << "\n";
        }
    }
    if (!cfg_.kv_fp8) {
        int np = (seq_len_for_fa + cfg_.page_size - 1) / cfg_.page_size;
        size_t n_el = (size_t)np * cfg_.page_size * ModelSpec::FA_KV_HEADS * ModelSpec::FA_HDIM;
        std::vector<std::vector<float>> ks(ModelSpec::L_FULL_LAYERS, std::vector<float>(n_el));
        std::vector<std::vector<float>> vs(ModelSpec::L_FULL_LAYERS, std::vector<float>(n_el));
        std::vector<__nv_bfloat16> tmp(n_el);
        for (int i = 0; i < ModelSpec::L_FULL_LAYERS; ++i) {
            MC_CUDA_CHECK(cudaMemcpy(tmp.data(), d_k_cache_[i], n_el * 2, cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < n_el; ++k) ks[i][k] = __bfloat162float(tmp[k]);
            MC_CUDA_CHECK(cudaMemcpy(tmp.data(), d_v_cache_[i], n_el * 2, cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < n_el; ++k) vs[i][k] = __bfloat162float(tmp[k]);
        }
        std::cout << "\n=== CROSS-LAYER FA KV COSINE SIMILARITY (BF16, slot 0) ===\n";
        for (int i = 0; i + 1 < ModelSpec::L_FULL_LAYERS; ++i) {
            std::cout << "  fa[" << i << " -> " << (i + 1) << "] K_cos=" << std::fixed << std::setprecision(4)
                      << cos_f32(ks[i], ks[i + 1]) << " | V_cos=" << cos_f32(vs[i], vs[i + 1]) << "\n";
        }
    }
}

} // namespace mc
