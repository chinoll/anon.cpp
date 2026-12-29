#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <vector>

namespace mc {

struct FlashInferWorkspace {
    void* float_ws = nullptr;
    size_t float_ws_bytes = 0;
    void* int_ws = nullptr;
    void* int_ws_host = nullptr;
    size_t int_ws_bytes = 0;

    void init(size_t flt_bytes = 128ull * 1024 * 1024, size_t i_bytes = 16ull * 1024 * 1024);
    void destroy();
};

struct PrefillPlanHandle {
    std::vector<int64_t> plan_vec;
    int32_t batch_size = 0;
    int32_t total_q = 0;
    bool causal = true;
};

// Plan Paged Prefill & Tensor-Core GQA-8 Decode (H_Q=16, H_KV=2, D=256)
PrefillPlanHandle fi_plan_paged_fa(
    FlashInferWorkspace& ws,
    int32_t* qo_indptr_host,
    int32_t* kv_indptr_host,
    int32_t total_q_tokens,
    int32_t batch_size,
    int32_t page_size,
    bool causal,
    bool enable_cuda_graph,
    int32_t uniform_q_len,
    cudaStream_t stream,
    bool disable_split_kv = false,
    bool kv_is_fp8 = true);

// Run Paged Prefill / TC-Decode (BF16 Q + FP8 E4M3 Paged KV -> BF16 O OR Fused Sigmoid-Gate + MXFP8/NVFP4!)
// Returns true if fused gate+quant epilogue wrote directly to o_q_ptr (eliminates d_fa_gate_, d_fa_out_, & gate kernel!)
bool fi_run_paged_fa_fp8kv(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,               // [total_q, 16, 256]
    __nv_fp8_e4m3* k_cache,         // [num_pages, page_size, 2, 256] NHD
    __nv_fp8_e4m3* v_cache,         // [num_pages, page_size, 2, 256] NHD
    int32_t* qo_indptr_dev,         // [batch_size + 1]
    int32_t* kv_indptr_dev,         // [batch_size + 1]
    int32_t* kv_indices_dev,        // [total_pages]
    int32_t* kv_last_page_len_dev,  // [batch_size]
    __nv_bfloat16* o,               // [total_q, 16, 256]
    int32_t page_size,
    cudaStream_t stream,
    int32_t o_quant_mode = 0,       // 0=BF16, 2=MXFP8, 3=NVFP4
    const __nv_bfloat16* fa_qkv_ptr = nullptr,
    uint8_t* o_q_ptr = nullptr,
    uint8_t* o_sf_ptr = nullptr);

// Run Paged Prefill / TC-Decode (BF16 Q + BF16 Paged KV -> BF16 O OR Fused Sigmoid-Gate + MXFP8/NVFP4!)
bool fi_run_paged_fa_bf16kv(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t page_size,
    cudaStream_t stream,
    int32_t o_quant_mode = 0,
    const __nv_bfloat16* fa_qkv_ptr = nullptr,
    uint8_t* o_q_ptr = nullptr,
    uint8_t* o_sf_ptr = nullptr);

} // namespace mc
