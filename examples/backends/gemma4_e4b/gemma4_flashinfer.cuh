#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace gemma4 {

struct FiWorkspace {
    void* float_ws = nullptr;
    size_t float_ws_bytes = 0;
    void* int_ws = nullptr;
    void* int_ws_host = nullptr;
    size_t int_ws_bytes = 0;

    void init(size_t flt_bytes = 64ull << 20, size_t i_bytes = 16ull << 20);
    void destroy();
};

struct FiPlanHandle {
    std::vector<int64_t> plan_vec;
    int32_t batch_size = 0;
    int32_t total_q = 0;
    int32_t head_dim = 256;
    int32_t window_left = -1;
};

FiPlanHandle fi_plan_gemma4(
    FiWorkspace& ws,
    int32_t* qo_indptr_host,
    int32_t* kv_indptr_host,
    int32_t total_q_tokens,
    int32_t batch_size,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t window_left,     // 511 for sliding (window=512), -1 for full
    bool enable_cuda_graph,
    int32_t uniform_q_len,   // 1 for decode, -1 for ragged prefill
    int32_t kv_dtype_bytes,  // 2 for BF16, 1 for FP8
    cudaStream_t stream,
    bool disable_split_kv = false
);

void fi_run_gemma4_bf16(
    FiWorkspace& ws,
    const FiPlanHandle& plan,
    __nv_bfloat16* q,              // [T, HQ, D]
    __nv_bfloat16* k_cache,        // [num_pages, page_size, HKV, D] (kNHD)
    __nv_bfloat16* v_cache,        // [num_pages, page_size, HKV, D] (kNHD)
    int32_t* qo_indptr_dev,        // [B + 1]
    int32_t* kv_indptr_dev,        // [B + 1]
    int32_t* kv_indices_dev,       // [total_pages]
    int32_t* kv_last_page_len_dev, // [B]
    __nv_bfloat16* o,              // [T, HQ, D]
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    float sm_scale,                // 1.0f for Gemma4!
    bool enable_pdl,
    cudaStream_t stream
);

void fi_run_gemma4_fp8kv(
    FiWorkspace& ws,
    const FiPlanHandle& plan,
    __nv_bfloat16* q,              // [T, HQ, D]
    __nv_fp8_e4m3* k_cache,        // [num_pages, page_size, HKV, D] (kNHD)
    __nv_fp8_e4m3* v_cache,        // [num_pages, page_size, HKV, D] (kNHD)
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    float sm_scale,                // 1.0f * kv_scale for Gemma4!
    bool enable_pdl,
    cudaStream_t stream
);

} // namespace gemma4
