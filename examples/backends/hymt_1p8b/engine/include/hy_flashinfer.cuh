#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <vector>

namespace hymt {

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

struct DecodePlanHandle {
    std::vector<int64_t> plan_vec;
    int32_t batch_size = 0;
    bool use_tensor_cores = true;
};

// Plan Paged Prefill (also used for Tensor-Core GQA-4 Decode with uniform_q_len=1!)
PrefillPlanHandle fi_plan_paged_prefill(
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
    bool disable_split_kv = false);

// Run Paged Prefill (BF16 Q + FP8 E4M3 Paged KV -> BF16 O OR Fused Quantized FP8/MXFP8/NVFP4!)
// Returns true if fused quantized epilogue wrote directly to o_q_ptr (caller can skip quant kernel!)
bool fi_run_paged_prefill_fp8kv(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,               // [total_q, 16, 128]
    __nv_fp8_e4m3* k_cache,         // [num_pages, page_size, 4, 128] NHD
    __nv_fp8_e4m3* v_cache,         // [num_pages, page_size, 4, 128] NHD
    int32_t* qo_indptr_dev,         // [batch_size + 1]
    int32_t* kv_indptr_dev,         // [batch_size + 1]
    int32_t* kv_indices_dev,        // [total_pages]
    int32_t* kv_last_page_len_dev,  // [batch_size]
    __nv_bfloat16* o,               // [total_q, 16, 128]
    int32_t page_size,
    cudaStream_t stream,
    bool enable_pdl = false,
    int32_t o_quant_mode = 0,       // 0=BF16, 1=Static-FP8, 2=MXFP8, 3=NVFP4
    float o_inv_scale = 1.0f,
    uint8_t* o_q_ptr = nullptr,
    uint8_t* o_sf_ptr = nullptr);

// Run Paged Prefill (BF16 Q + SM120 Native NVFP4 E2M1 Paged KV + UE4M3 Block-16 SF -> BF16 O OR Fused Quant!)
bool fi_run_paged_prefill_nvfp4kv(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,               // [total_q, 16, 128]
    __nv_fp4x2_e2m1* k_cache,       // [num_pages, page_size, 4, 64] NHD
    __nv_fp4x2_e2m1* v_cache,       // [num_pages, page_size, 4, 64] NHD
    uint8_t* k_cache_sf,            // [num_pages, page_size, 4, 8] NHD UE4M3
    uint8_t* v_cache_sf,            // [num_pages, page_size, 4, 8] NHD UE4M3
    int32_t* qo_indptr_dev,         // [batch_size + 1]
    int32_t* kv_indptr_dev,         // [batch_size + 1]
    int32_t* kv_indices_dev,        // [total_pages]
    int32_t* kv_last_page_len_dev,  // [batch_size]
    __nv_bfloat16* o,               // [total_q, 16, 128]
    int32_t page_size,
    cudaStream_t stream,
    bool enable_pdl = false,
    int32_t o_quant_mode = 0,
    float o_inv_scale = 1.0f,
    uint8_t* o_q_ptr = nullptr,
    uint8_t* o_sf_ptr = nullptr);

// Plan SIMT Paged Decode (fallback / small-batch comparison)
DecodePlanHandle fi_plan_paged_decode(
    FlashInferWorkspace& ws,
    int32_t* kv_indptr_host,
    int32_t batch_size,
    int32_t page_size,
    bool enable_cuda_graph,
    cudaStream_t stream);

// Run SIMT Paged Decode
void fi_run_paged_decode_fp8kv(
    FlashInferWorkspace& ws,
    const DecodePlanHandle& plan,
    __nv_bfloat16* q,               // [batch_size, 16, 128]
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,               // [batch_size, 16, 128]
    int32_t page_size,
    cudaStream_t stream);

} // namespace hymt
