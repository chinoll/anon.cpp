#include "mc_flashinfer.cuh"
#include "mc_common.hpp"

#include <flashinfer/page.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/fastdiv.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/prefill.cuh>

#include <cmath>

namespace mc {

using namespace flashinfer;
using StdAttn = DefaultAttention<false, false, false, false>;

constexpr uint32_t kHQ  = ModelSpec::FA_Q_HEADS;   // 16
constexpr uint32_t kHKV = ModelSpec::FA_KV_HEADS;  // 2
constexpr uint32_t kD   = ModelSpec::FA_HDIM;      // 256

template <typename DTypeKV_>
struct McPagedParams {
    using DTypeQ  = __nv_bfloat16;
    using DTypeKV = DTypeKV_;
    using DTypeO  = __nv_bfloat16;
    using IdType  = int32_t;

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

    // Fused Sigmoid-Gate + MXFP8/NVFP4 Epilogue (used when !partition_kv && o_quant_mode != 0)
    int32_t              o_quant_mode;
    const __nv_bfloat16* fa_qkv_ptr;
    uint8_t*             o_q_ptr;
    uint8_t*             o_sf_ptr;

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
    if (float_ws_bytes > 0) MC_CUDA_CHECK(cudaMalloc(&float_ws, float_ws_bytes));
    if (int_ws_bytes > 0) {
        MC_CUDA_CHECK(cudaMalloc(&int_ws, int_ws_bytes));
        MC_CUDA_CHECK(cudaMallocHost(&int_ws_host, int_ws_bytes));
    }
}

void FlashInferWorkspace::destroy() {
    if (float_ws) { cudaFree(float_ws); float_ws = nullptr; }
    if (int_ws) { cudaFree(int_ws); int_ws = nullptr; }
    if (int_ws_host) { cudaFreeHost(int_ws_host); int_ws_host = nullptr; }
}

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
    bool disable_split_kv,
    bool kv_is_fp8
) {
    PrefillPlanInfo info{};
    MC_CUDA_CHECK((PrefillPlan<int32_t>(
        ws.float_ws, ws.float_ws_bytes,
        ws.int_ws, ws.int_ws_host, ws.int_ws_bytes,
        info, qo_indptr_host, kv_indptr_host,
        total_q_tokens, batch_size, kHQ, kHKV, kD, kD, page_size,
        enable_cuda_graph, /*sizeof_dtype_o=*/2, /*window_left=*/-1,
        /*fixed_split_size=*/-1, /*disable_split_kv=*/disable_split_kv,
        /*num_colocated_ctas=*/0, uniform_q_len, stream,
        /*kv_dtype_bytes=*/kv_is_fp8 ? 1 : 2)));
    PrefillPlanHandle h;
    h.plan_vec = info.ToVector();
    h.batch_size = batch_size;
    h.total_q = total_q_tokens;
    h.causal = causal;
    return h;
}

template <typename DTypeKV>
static bool run_paged_fa_impl(
    FlashInferWorkspace& ws,
    const PrefillPlanHandle& plan,
    __nv_bfloat16* q,
    DTypeKV* k_cache,
    DTypeKV* v_cache,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t page_size,
    cudaStream_t stream,
    int32_t o_quant_mode,
    const __nv_bfloat16* fa_qkv_ptr,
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
    paged_kv_t<DTypeKV, int32_t> pkv(
        kHKV, page_size, kD, plan.batch_size, QKVLayout::kNHD,
        k_cache, v_cache, kv_strides, kv_strides,
        kv_indices_dev, kv_indptr_dev, kv_last_page_len_dev);

    McPagedParams<DTypeKV> pp{};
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
    const bool fused_done = (!info.split_kv && o_quant_mode != 0 && fa_qkv_ptr != nullptr && o_q_ptr != nullptr);
    pp.o_quant_mode      = fused_done ? o_quant_mode : 0;
    pp.fa_qkv_ptr        = fa_qkv_ptr;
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
                MC_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 16, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, McPagedParams<DTypeKV>>(
                    pp, tmp_v, tmp_s, false, stream)));
                break;
            case 64:
                MC_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 64, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, McPagedParams<DTypeKV>>(
                    pp, tmp_v, tmp_s, false, stream)));
                break;
            case 128:
                MC_CUDA_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 128, kD, kD, PosEncodingMode::kNone, false, MM, StdAttn, McPagedParams<DTypeKV>>(
                    pp, tmp_v, tmp_s, false, stream)));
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

bool fi_run_paged_fa_fp8kv(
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
    int32_t o_quant_mode,
    const __nv_bfloat16* fa_qkv_ptr,
    uint8_t* o_q_ptr,
    uint8_t* o_sf_ptr
) {
    return run_paged_fa_impl<__nv_fp8_e4m3>(
        ws, plan, q, k_cache, v_cache,
        qo_indptr_dev, kv_indptr_dev, kv_indices_dev, kv_last_page_len_dev,
        o, page_size, stream, o_quant_mode, fa_qkv_ptr, o_q_ptr, o_sf_ptr);
}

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
    int32_t o_quant_mode,
    const __nv_bfloat16* fa_qkv_ptr,
    uint8_t* o_q_ptr,
    uint8_t* o_sf_ptr
) {
    return run_paged_fa_impl<__nv_bfloat16>(
        ws, plan, q, k_cache, v_cache,
        qo_indptr_dev, kv_indptr_dev, kv_indices_dev, kv_last_page_len_dev,
        o, page_size, stream, o_quant_mode, fa_qkv_ptr, o_q_ptr, o_sf_ptr);
}

} // namespace mc
