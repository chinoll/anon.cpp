#include "hy_flashinfer.cuh"
#include "hy_common.hpp"

#include <flashinfer/page.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/fastdiv.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/decode.cuh>
#include "hy_fi_prefill.cuh"

#include <cmath>

namespace hymt {

using namespace flashinfer;
using StdAttn = DefaultAttention<false, false, false, false>;

constexpr uint32_t kHQ = 16;
constexpr uint32_t kHKV = 4;
constexpr uint32_t kD = 128;

struct HyDecodeParams {
    using DTypeQ = __nv_bfloat16;
    using DTypeKV = __nv_fp8_e4m3;
    using DTypeO = __nv_bfloat16;
    using IdType = int32_t;

    DTypeQ* q;
    paged_kv_t<DTypeKV, IdType> paged_kv;
    DTypeO* o;
    float* lse;
    float sm_scale;

    uint32_t padded_batch_size;
    uint32_t num_qo_heads;
    IdType q_stride_n;
    IdType q_stride_h;
    int32_t window_left;
    bool enable_pdl;

    IdType* request_indices;
    IdType* kv_tile_indices;
    IdType* o_indptr;
    IdType* kv_chunk_size_ptr;
    bool* block_valid_mask;
    bool partition_kv;

    __host__ __device__ __forceinline__ int32_t get_qo_len(int32_t) const { return 1; }
    __host__ __device__ __forceinline__ int32_t get_kv_len(int32_t batch_idx) const {
        return paged_kv.get_length(batch_idx);
    }
};

struct HyPagedPrefillParams {
    using DTypeQ = __nv_bfloat16;
    using DTypeKV = __nv_fp8_e4m3;
    using DTypeO = __nv_bfloat16;
    using IdType = int32_t;

    DTypeQ* q;
    paged_kv_t<DTypeKV, IdType> paged_kv;
    IdType* q_indptr;
    DTypeO* o;
    float* lse;
    uint_fastdiv group_size;
    float sm_scale;

    uint32_t num_qo_heads;
    IdType q_stride_n;
    IdType q_stride_h;
    uint32_t k_sf_stride_page;
    uint32_t k_sf_stride_n;
    uint32_t k_sf_stride_h;
    uint32_t v_sf_stride_page;
    uint32_t v_sf_stride_n;
    uint32_t v_sf_stride_h;
    int32_t window_left;

    IdType* request_indices;
    IdType* qo_tile_indices;
    IdType* kv_tile_indices;
    IdType* merge_indptr;
    IdType* o_indptr;
    bool* block_valid_mask;
    IdType* kv_chunk_size_ptr;
    uint32_t max_total_num_rows;
    uint32_t* total_num_rows;
    uint32_t padded_batch_size;
    bool partition_kv;

    // Fused quantized epilogue fields (used when !partition_kv && o_quant_mode != 0)
    int32_t  o_quant_mode;
    float    o_inv_scale;
    uint32_t o_stride_n_q;
    uint8_t* o_q_ptr;
    uint8_t* o_sf_ptr;

    __host__ __device__ __forceinline__ uint32_t get_qo_len(uint32_t batch_idx) const {
        return q_indptr[batch_idx + 1] - q_indptr[batch_idx];
    }
    __host__ __device__ __forceinline__ uint32_t get_kv_len(uint32_t batch_idx) const {
        return paged_kv.get_length(batch_idx);
    }
};

struct HyPagedPrefillNvfp4Params {
    using DTypeQ = __nv_bfloat16;
    using DTypeKV = __nv_fp4x2_e2m1;
    using DTypeO = __nv_bfloat16;
    using IdType = int32_t;

    DTypeQ* q;
    paged_kv_t<DTypeKV, IdType> paged_kv;
    IdType* q_indptr;
    DTypeO* o;
    float* lse;
    uint_fastdiv group_size;
    float sm_scale;

    uint32_t num_qo_heads;
    IdType q_stride_n;
    IdType q_stride_h;
    uint8_t* maybe_k_cache_sf;
    uint8_t* maybe_v_cache_sf;
    uint32_t k_sf_stride_page;
    uint32_t k_sf_stride_n;
    uint32_t k_sf_stride_h;
    uint32_t v_sf_stride_page;
    uint32_t v_sf_stride_n;
    uint32_t v_sf_stride_h;
    int32_t window_left;

    IdType* request_indices;
    IdType* qo_tile_indices;
    IdType* kv_tile_indices;
    IdType* merge_indptr;
    IdType* o_indptr;
    bool* block_valid_mask;
    IdType* kv_chunk_size_ptr;
    uint32_t max_total_num_rows;
    uint32_t* total_num_rows;
    uint32_t padded_batch_size;
    bool partition_kv;

    // Fused quantized epilogue fields (used when !partition_kv && o_quant_mode != 0)
    int32_t  o_quant_mode;
    float    o_inv_scale;
    uint32_t o_stride_n_q;
    uint8_t* o_q_ptr;
    uint8_t* o_sf_ptr;

    __host__ __device__ __forceinline__ uint32_t get_qo_len(uint32_t batch_idx) const {
        return q_indptr[batch_idx + 1] - q_indptr[batch_idx];
    }
    __host__ __device__ __forceinline__ uint32_t get_kv_len(uint32_t batch_idx) const {
        return paged_kv.get_length(batch_idx);
    }
};

void FlashInferWorkspace::init(size_t flt_bytes, size_t i_bytes) {
    float_ws_bytes = flt_bytes;
    int_ws_bytes = i_bytes;
    if (float_ws_bytes > 0) HY_CUDA_CHECK(cudaMalloc(&float_ws, float_ws_bytes));
    if (int_ws_bytes > 0) {
        HY_CUDA_CHECK(cudaMalloc(&int_ws, int_ws_bytes));
        HY_CUDA_CHECK(cudaMallocHost(&int_ws_host, int_ws_bytes));
    }
}

void FlashInferWorkspace::destroy() {
    if (float_ws) { cudaFree(float_ws); float_ws = nullptr; }
    if (int_ws) { cudaFree(int_ws); int_ws = nullptr; }
    if (int_ws_host) { cudaFreeHost(int_ws_host); int_ws_host = nullptr; }
}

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
    bool disable_split_kv
) {
    PrefillPlanInfo info{};
    HY_CUDA_CHECK((PrefillPlan<int32_t>(
        ws.float_ws, ws.float_ws_bytes,
        ws.int_ws, ws.int_ws_host, ws.int_ws_bytes,
        info, qo_indptr_host, kv_indptr_host,
        total_q_tokens, batch_size, kHQ, kHKV, kD, kD, page_size,
        enable_cuda_graph, /*sizeof_dtype_o=*/2, /*window_left=*/-1,
        /*fixed_split_size=*/-1, /*disable_split_kv=*/disable_split_kv,
        /*num_colocated_ctas=*/0, uniform_q_len, stream, /*kv_dtype_bytes=*/1)));
    PrefillPlanHandle h;
    h.plan_vec = info.ToVector();
    h.batch_size = batch_size;
    h.total_q = total_q_tokens;
    h.causal = causal;
    return h;
}

bool fi_run_paged_prefill_fp8kv(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t page_size,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t o_quant_mode,
    float o_inv_scale,
    uint8_t* o_q_ptr,
    uint8_t* o_sf_ptr
) {
    PrefillPlanInfo info{};
    info.FromVector(plan.plan_vec);

    int64_t kv_strides[4] = {
        static_cast<int64_t>(page_size) * kHKV * kD,
        static_cast<int64_t>(kHKV) * kD,
        static_cast<int64_t>(kD),
        1
    };
    paged_kv_t<__nv_fp8_e4m3, int32_t> pkv(
        kHKV, page_size, kD, plan.batch_size, QKVLayout::kNHD,
        k_cache, v_cache, kv_strides, kv_strides,
        kv_indices_dev, kv_indptr_dev, kv_last_page_len_dev);

    HyPagedPrefillParams pp{};
    pp.q = q;
    pp.paged_kv = pkv;
    pp.q_indptr = qo_indptr_dev;
    pp.o = o;
    pp.lse = nullptr;
    pp.group_size = uint_fastdiv(kHQ / kHKV);
    pp.sm_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    pp.num_qo_heads = kHQ;
    pp.q_stride_n = kHQ * kD;
    pp.q_stride_h = kD;
    pp.window_left = -1;

    pp.request_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.request_indices_offset);
    pp.qo_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.qo_tile_indices_offset);
    pp.kv_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_tile_indices_offset);
    pp.o_indptr          = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.o_indptr_offset);
    pp.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_chunk_size_ptr_offset);
    pp.partition_kv      = info.split_kv;
    const bool fused_done = (!info.split_kv && o_quant_mode != 0 && o_q_ptr != nullptr);
    pp.o_quant_mode      = fused_done ? o_quant_mode : 0;
    pp.o_inv_scale       = o_inv_scale;
    pp.o_stride_n_q      = kHQ * kD;
    pp.o_q_ptr           = o_q_ptr;
    pp.o_sf_ptr          = o_sf_ptr;
    __nv_bfloat16* tmp_v = nullptr;
    float* tmp_s = nullptr;
    if (info.split_kv) {
        pp.merge_indptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.merge_indptr_offset);
        tmp_v = GetPtrFromBaseOffset<__nv_bfloat16>(ws.float_ws, info.v_offset);
        tmp_s = GetPtrFromBaseOffset<float>(ws.float_ws, info.s_offset);
    }
    pp.padded_batch_size  = info.padded_batch_size;
    pp.max_total_num_rows = info.total_num_rows;
    if (info.enable_cuda_graph) {
        pp.block_valid_mask = GetPtrFromBaseOffset<bool>(ws.int_ws, info.block_valid_mask_offset);
        pp.total_num_rows   = GetPtrFromBaseOffset<uint32_t>(ws.int_ws, info.total_num_rows_offset);
    }

    auto dispatch_cta = [&](auto mask_tag) {
        constexpr MaskMode MM = decltype(mask_tag)::value;
        switch (info.cta_tile_q) {
            case 16:
                HY_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 16, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, HyPagedPrefillParams>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 64:
                HY_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 64, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, HyPagedPrefillParams>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 128:
                HY_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 128, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, HyPagedPrefillParams>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            default:
                throw std::runtime_error("Unsupported FlashInfer cta_tile_q: " + std::to_string(info.cta_tile_q));
        }
    };

    if (plan.causal) {
        dispatch_cta(std::integral_constant<MaskMode, MaskMode::kCausal>{});
    } else {
        dispatch_cta(std::integral_constant<MaskMode, MaskMode::kNone>{});
    }
    return fused_done;
}

bool fi_run_paged_prefill_nvfp4kv(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,
    __nv_fp4x2_e2m1* k_cache,
    __nv_fp4x2_e2m1* v_cache,
    uint8_t* k_cache_sf,
    uint8_t* v_cache_sf,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t page_size,
    cudaStream_t stream,
    bool enable_pdl,
    int32_t o_quant_mode,
    float o_inv_scale,
    uint8_t* o_q_ptr,
    uint8_t* o_sf_ptr
) {
    PrefillPlanInfo info{};
    info.FromVector(plan.plan_vec);

    constexpr uint32_t kPackedD = kD / 2;   // 64 bytes per head
    constexpr uint32_t kSfCols  = kD / 16;  // 8 UE4M3 scale bytes per head
    int64_t kv_strides[4] = {
        static_cast<int64_t>(page_size) * kHKV * kPackedD,
        static_cast<int64_t>(kHKV) * kPackedD,
        static_cast<int64_t>(kPackedD),
        1
    };
    paged_kv_t<__nv_fp4x2_e2m1, int32_t> pkv(
        kHKV, page_size, kD, plan.batch_size, QKVLayout::kNHD,
        k_cache, v_cache, kv_strides, kv_strides,
        kv_indices_dev, kv_indptr_dev, kv_last_page_len_dev);

    HyPagedPrefillNvfp4Params pp{};
    pp.q = q;
    pp.paged_kv = pkv;
    pp.q_indptr = qo_indptr_dev;
    pp.o = o;
    pp.lse = nullptr;
    pp.group_size = uint_fastdiv(kHQ / kHKV);
    pp.sm_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    pp.num_qo_heads = kHQ;
    pp.q_stride_n = kHQ * kD;
    pp.q_stride_h = kD;
    pp.maybe_k_cache_sf = k_cache_sf;
    pp.maybe_v_cache_sf = v_cache_sf;
    pp.k_sf_stride_page = static_cast<uint32_t>(page_size) * kHKV * kSfCols;
    pp.k_sf_stride_n    = kHKV * kSfCols;
    pp.k_sf_stride_h    = kSfCols;
    pp.v_sf_stride_page = pp.k_sf_stride_page;
    pp.v_sf_stride_n    = pp.k_sf_stride_n;
    pp.v_sf_stride_h    = pp.k_sf_stride_h;
    pp.window_left = -1;

    pp.request_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.request_indices_offset);
    pp.qo_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.qo_tile_indices_offset);
    pp.kv_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_tile_indices_offset);
    pp.o_indptr          = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.o_indptr_offset);
    pp.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_chunk_size_ptr_offset);
    pp.partition_kv      = info.split_kv;
    const bool fused_done = (!info.split_kv && o_quant_mode != 0 && o_q_ptr != nullptr);
    pp.o_quant_mode      = fused_done ? o_quant_mode : 0;
    pp.o_inv_scale       = o_inv_scale;
    pp.o_stride_n_q      = kHQ * kD;
    pp.o_q_ptr           = o_q_ptr;
    pp.o_sf_ptr          = o_sf_ptr;
    __nv_bfloat16* tmp_v = nullptr;
    float* tmp_s = nullptr;
    if (info.split_kv) {
        pp.merge_indptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.merge_indptr_offset);
        tmp_v = GetPtrFromBaseOffset<__nv_bfloat16>(ws.float_ws, info.v_offset);
        tmp_s = GetPtrFromBaseOffset<float>(ws.float_ws, info.s_offset);
    }
    pp.padded_batch_size  = info.padded_batch_size;
    pp.max_total_num_rows = info.total_num_rows;
    if (info.enable_cuda_graph) {
        pp.block_valid_mask = GetPtrFromBaseOffset<bool>(ws.int_ws, info.block_valid_mask_offset);
        pp.total_num_rows   = GetPtrFromBaseOffset<uint32_t>(ws.int_ws, info.total_num_rows_offset);
    }

    auto dispatch_cta = [&](auto mask_tag) {
        constexpr MaskMode MM = decltype(mask_tag)::value;
        switch (info.cta_tile_q) {
            case 16:
                HY_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 16, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, HyPagedPrefillNvfp4Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 64:
                HY_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 64, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, HyPagedPrefillNvfp4Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 128:
                HY_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 128, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, HyPagedPrefillNvfp4Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            default:
                throw std::runtime_error("Unsupported FlashInfer NVFP4 cta_tile_q: " + std::to_string(info.cta_tile_q));
        }
    };

    if (plan.causal) {
        dispatch_cta(std::integral_constant<MaskMode, MaskMode::kCausal>{});
    } else {
        dispatch_cta(std::integral_constant<MaskMode, MaskMode::kNone>{});
    }
    return fused_done;
}

DecodePlanHandle fi_plan_paged_decode(
    FlashInferWorkspace& ws,
    int32_t* kv_indptr_host,
    int32_t batch_size,
    int32_t page_size,
    bool enable_cuda_graph,
    cudaStream_t stream
) {
    DecodePlanInfo info{};
    auto work_est = BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
        kHQ / kHKV, kD, PosEncodingMode::kNone, StdAttn, HyDecodeParams>;
    HY_CUDA_CHECK((DecodePlan<kD, PosEncodingMode::kNone, StdAttn, HyDecodeParams>(
        ws.float_ws, ws.float_ws_bytes,
        ws.int_ws, ws.int_ws_host, ws.int_ws_bytes,
        info, kv_indptr_host, batch_size, kHQ, page_size, enable_cuda_graph, stream, work_est)));
    DecodePlanHandle h;
    h.plan_vec = info.ToVector();
    h.batch_size = batch_size;
    h.use_tensor_cores = false;
    return h;
}

void fi_run_paged_decode_fp8kv(
    FlashInferWorkspace& ws,
    const DecodePlanHandle& plan,
    __nv_bfloat16* q,
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t page_size,
    cudaStream_t stream
) {
    DecodePlanInfo info{};
    info.FromVector(plan.plan_vec);

    int64_t kv_strides[4] = {
        static_cast<int64_t>(page_size) * kHKV * kD,
        static_cast<int64_t>(kHKV) * kD,
        static_cast<int64_t>(kD),
        1
    };
    paged_kv_t<__nv_fp8_e4m3, int32_t> pkv(
        kHKV, page_size, kD, plan.batch_size, QKVLayout::kNHD,
        k_cache, v_cache, kv_strides, kv_strides,
        kv_indices_dev, kv_indptr_dev, kv_last_page_len_dev);

    HyDecodeParams dp{};
    dp.q = q;
    dp.paged_kv = pkv;
    dp.o = o;
    dp.lse = nullptr;
    dp.sm_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    dp.padded_batch_size = info.padded_batch_size;
    dp.num_qo_heads = kHQ;
    dp.q_stride_n = kHQ * kD;
    dp.q_stride_h = kD;
    dp.window_left = -1;
    dp.enable_pdl = false;
    dp.request_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.request_indices_offset);
    dp.kv_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_tile_indices_offset);
    dp.o_indptr          = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.o_indptr_offset);
    dp.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_chunk_size_ptr_offset);
    dp.partition_kv      = info.split_kv;
    __nv_bfloat16* tmp_v = nullptr;
    float* tmp_s = nullptr;
    if (info.split_kv) {
        tmp_v = GetPtrFromBaseOffset<__nv_bfloat16>(ws.float_ws, info.v_offset);
        tmp_s = GetPtrFromBaseOffset<float>(ws.float_ws, info.s_offset);
        if (info.enable_cuda_graph) {
            dp.block_valid_mask = GetPtrFromBaseOffset<bool>(ws.int_ws, info.block_valid_mask_offset);
        }
    }

    HY_CUDA_CHECK((BatchDecodeWithPagedKVCacheDispatched<
        kD, PosEncodingMode::kNone, StdAttn, HyDecodeParams>(dp, tmp_v, tmp_s, false, stream)));
}

} // namespace hymt
