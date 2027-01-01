#include "gemma4_flashinfer.cuh"

#include <flashinfer/page.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/fastdiv.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/prefill.cuh>

#include <stdexcept>
#include <string>

#define G4_FI_CHECK(call)                                                               \
    do {                                                                                \
        cudaError_t err__ = (call);                                                     \
        if (err__ != cudaSuccess) {                                                     \
            throw std::runtime_error(std::string("[gemma4_fi] CUDA/FlashInfer error at ") + \
                                     __FILE__ + ":" + std::to_string(__LINE__) + ": " + \
                                     cudaGetErrorString(err__));                        \
        }                                                                               \
    } while (0)

namespace gemma4 {

using namespace flashinfer;

using FullAttnVariant  = DefaultAttention<false, false, false, false>;
using SlideAttnVariant = DefaultAttention<false, true,  false, false>;

void FiWorkspace::init(size_t flt_bytes, size_t i_bytes) {
    float_ws_bytes = flt_bytes;
    int_ws_bytes = i_bytes;
    if (float_ws_bytes > 0) G4_FI_CHECK(cudaMalloc(&float_ws, float_ws_bytes));
    if (int_ws_bytes > 0) {
        G4_FI_CHECK(cudaMalloc(&int_ws, int_ws_bytes));
        G4_FI_CHECK(cudaMallocHost(&int_ws_host, int_ws_bytes));
    }
}

void FiWorkspace::destroy() {
    if (float_ws)    { cudaFree(float_ws); float_ws = nullptr; }
    if (int_ws)      { cudaFree(int_ws); int_ws = nullptr; }
    if (int_ws_host) { cudaFreeHost(int_ws_host); int_ws_host = nullptr; }
}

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
    int32_t window_left,
    bool enable_cuda_graph,
    int32_t uniform_q_len,
    int32_t kv_dtype_bytes,
    cudaStream_t stream,
    bool disable_split_kv
) {
    PrefillPlanInfo info{};
    G4_FI_CHECK((PrefillPlan<int32_t>(
        ws.float_ws, ws.float_ws_bytes,
        ws.int_ws, ws.int_ws_host, ws.int_ws_bytes,
        info, qo_indptr_host, kv_indptr_host,
        static_cast<uint32_t>(total_q_tokens),
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(num_qo_heads),
        static_cast<uint32_t>(num_kv_heads),
        static_cast<uint32_t>(head_dim),
        static_cast<uint32_t>(head_dim),
        static_cast<uint32_t>(page_size),
        enable_cuda_graph,
        /*sizeof_dtype_o=*/2,
        window_left,
        /*fixed_split_size=*/-1,
        disable_split_kv,
        /*num_colocated_ctas=*/0,
        static_cast<int64_t>(uniform_q_len),
        stream,
        static_cast<uint32_t>(kv_dtype_bytes))));

    FiPlanHandle h;
    h.plan_vec = info.ToVector();
    h.batch_size = batch_size;
    h.total_q = total_q_tokens;
    h.head_dim = head_dim;
    h.window_left = window_left;
    return h;
}

template <typename DTypeKV>
static void fi_run_gemma4_impl(
    FiWorkspace& ws,
    const FiPlanHandle& plan,
    __nv_bfloat16* q,
    DTypeKV* k_cache,
    DTypeKV* v_cache,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    float sm_scale,
    bool enable_pdl,
    cudaStream_t stream
) {
    PrefillPlanInfo info{};
    info.FromVector(plan.plan_vec);

    const int32_t D = plan.head_dim;
    int64_t kv_strides[4] = {
        static_cast<int64_t>(page_size) * num_kv_heads * D,
        static_cast<int64_t>(num_kv_heads) * D,
        static_cast<int64_t>(D),
        1
    };
    paged_kv_t<DTypeKV, int32_t> pkv(
        static_cast<uint32_t>(num_kv_heads),
        static_cast<uint32_t>(page_size),
        static_cast<uint32_t>(D),
        static_cast<uint32_t>(plan.batch_size),
        QKVLayout::kNHD,
        k_cache, v_cache, kv_strides, kv_strides,
        kv_indices_dev, kv_indptr_dev, kv_last_page_len_dev);

    using Params = BatchPrefillPagedParams<__nv_bfloat16, DTypeKV, __nv_bfloat16, int32_t>;
    Params pp{};
    pp.q = q;
    pp.paged_kv = pkv;
    pp.q_indptr = qo_indptr_dev;
    pp.o = o;
    pp.lse = nullptr;
    pp.group_size = uint_fastdiv(static_cast<uint32_t>(num_qo_heads / num_kv_heads));
    pp.sm_scale = sm_scale;
    pp.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
    pp.q_stride_n = num_qo_heads * D;
    pp.q_stride_h = D;
    pp.window_left = plan.window_left;
    pp.logits_soft_cap = 0.0f;

    pp.request_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.request_indices_offset);
    pp.qo_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.qo_tile_indices_offset);
    pp.kv_tile_indices   = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_tile_indices_offset);
    pp.o_indptr          = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.o_indptr_offset);
    pp.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.kv_chunk_size_ptr_offset);
    pp.partition_kv      = info.split_kv;

    __nv_bfloat16* tmp_v = nullptr;
    float* tmp_s = nullptr;
    if (info.split_kv) {
        pp.merge_indptr = GetPtrFromBaseOffset<int32_t>(ws.int_ws, info.merge_indptr_offset);
        tmp_v = GetPtrFromBaseOffset<__nv_bfloat16>(ws.float_ws, info.v_offset);
        tmp_s = GetPtrFromBaseOffset<float>(ws.float_ws, info.s_offset);
        if (info.enable_cuda_graph) {
            pp.block_valid_mask = GetPtrFromBaseOffset<bool>(ws.int_ws, info.block_valid_mask_offset);
        }
    }
    pp.padded_batch_size  = info.padded_batch_size;
    pp.max_total_num_rows = info.total_num_rows;
    if (info.enable_cuda_graph) {
        pp.total_num_rows   = GetPtrFromBaseOffset<uint32_t>(ws.int_ws, info.total_num_rows_offset);
    }

    if (D == 256) {
        // Sliding attention (window_left = 511)
        switch (info.cta_tile_q) {
            case 16:
                G4_FI_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 16, 256, 256, PosEncodingMode::kNone, false, MaskMode::kCausal, SlideAttnVariant, Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 64:
                G4_FI_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 64, 256, 256, PosEncodingMode::kNone, false, MaskMode::kCausal, SlideAttnVariant, Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 128:
                G4_FI_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 128, 256, 256, PosEncodingMode::kNone, false, MaskMode::kCausal, SlideAttnVariant, Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            default:
                throw std::runtime_error("[gemma4_fi] Unsupported D=256 cta_tile_q=" + std::to_string(info.cta_tile_q));
        }
    } else if (D == 512) {
        // Full attention (no sliding window, VO-split for BF16/32)
        switch (info.cta_tile_q) {
            case 16:
                G4_FI_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 16, 512, 512, PosEncodingMode::kNone, false, MaskMode::kCausal, FullAttnVariant, Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            case 32:
                G4_FI_CHECK((BatchPrefillWithPagedKVCacheDispatched<
                    true, 32, 512, 512, PosEncodingMode::kNone, false, MaskMode::kCausal, FullAttnVariant, Params>(
                    pp, tmp_v, tmp_s, enable_pdl, stream)));
                break;
            default:
                throw std::runtime_error("[gemma4_fi] Unsupported D=512 cta_tile_q=" + std::to_string(info.cta_tile_q));
        }
    } else {
        throw std::runtime_error("[gemma4_fi] Unsupported head_dim=" + std::to_string(D));
    }
}

void fi_run_gemma4_bf16(
    FiWorkspace& ws,
    const FiPlanHandle& plan,
    __nv_bfloat16* q,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    float sm_scale,
    bool enable_pdl,
    cudaStream_t stream
) {
    fi_run_gemma4_impl<__nv_bfloat16>(
        ws, plan, q, k_cache, v_cache, qo_indptr_dev, kv_indptr_dev,
        kv_indices_dev, kv_last_page_len_dev, o,
        num_qo_heads, num_kv_heads, page_size, sm_scale, enable_pdl, stream);
}

void fi_run_gemma4_fp8kv(
    FiWorkspace& ws,
    const FiPlanHandle& plan,
    __nv_bfloat16* q,
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    int32_t* qo_indptr_dev,
    int32_t* kv_indptr_dev,
    int32_t* kv_indices_dev,
    int32_t* kv_last_page_len_dev,
    __nv_bfloat16* o,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    float sm_scale,
    bool enable_pdl,
    cudaStream_t stream
) {
    fi_run_gemma4_impl<__nv_fp8_e4m3>(
        ws, plan, q, k_cache, v_cache, qo_indptr_dev, kv_indptr_dev,
        kv_indices_dev, kv_last_page_len_dev, o,
        num_qo_heads, num_kv_heads, page_size, sm_scale, enable_pdl, stream);
}

} // namespace gemma4
