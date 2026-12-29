#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <type_traits>

namespace flashinfer {

// SFINAE trait: detects whether Params carries fused quantized output fields
template <typename T, typename = void>
struct has_fused_quant_o : std::false_type {};

template <typename T>
struct has_fused_quant_o<T, std::void_t<decltype(std::declval<T>().o_quant_mode)>> : std::true_type {};

template <typename T>
inline constexpr bool has_fused_quant_o_v = has_fused_quant_o<T>::value;

__device__ __forceinline__ int64_t hy_fi_sf_offset_128x4(int row, int k_blk, int num_k_blks) {
    int num_k_tiles = (num_k_blks + 3) >> 2;
    int m_tile  = row >> 7;
    int k_tile  = k_blk >> 2;
    int outer_m = row & 31;
    int inner_m = (row & 127) >> 5;
    int inner_k = k_blk & 3;
    return static_cast<int64_t>(m_tile) * num_k_tiles * 512
         + static_cast<int64_t>(k_tile) * 512
         + outer_m * 16 + inner_m * 4 + inner_k;
}

// ============================================================================
// Fused FlashInfer Output Epilogue: Registers -> o_smem -> Direct Quantized GMEM
//   Eliminates BF16 act_attn_o write+read AND 32x bf16_to_quant_2048 launches!
//   o_quant_mode:
//     1 = Static-Scale FP8 E4M3 (uint2 / 8B coalesced store per lane)
//     2 = SM120 MXFP8 VEC32_UE8M0 (4 lanes = 32 elems -> 2 shuffles -> FP8 + 128x4 UE8M0 SF)
//     3 = SM120 NVFP4 VEC16_UE4M3 (2 lanes = 16 elems -> 1 shuffle  -> FP4 + 128x4 UE4M3 SF)
// ============================================================================
template <typename KTraits, typename Params>
__device__ __forceinline__ void write_o_reg_gmem_quant(
    const Params& params,
    float (*o_frag)[KTraits::NUM_MMA_D_VO_TILE][8],
    smem_t<KTraits::SWIZZLE_MODE_Q>* o_smem,
    uint32_t o_row_base,
    const uint32_t o_packed_idx_base,
    const uint32_t qo_upper_bound,
    const uint32_t kv_head_idx,
    const uint_fastdiv group_size,
    const uint32_t d_base_elems,
    const dim3 tid = threadIdx
) {
    using DTypeO = typename KTraits::DTypeO;
    constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
    constexpr float kNvfp4ActGs = 0.125f;

    const uint32_t warp_idx_kv = (KTraits::NUM_WARPS_KV == 1) ? 0u : tid.z;
    if (warp_idx_kv != 0) return;

    const uint32_t warp_idx_x = (KTraits::NUM_WARPS_Q == 1) ? 0u : tid.y;
    const uint32_t lane_idx = tid.x;
    const uint32_t lane_sub = lane_idx & 7; // 0..7 -> all 8 lanes share identical (q, r)!

    // Step 1: exact same register -> o_smem store as FlashInfer write_o_reg_gmem
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
        for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_VO_TILE; ++mma_d) {
            uint32_t o_frag_f16[8 / 2];
            vec_cast<DTypeO, float>::cast<8>((DTypeO*)o_frag_f16, o_frag[mma_q][mma_d]);
#ifdef FLASHINFER_STMATRIX_M8N8X4_ENABLED
            uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
                (warp_idx_x * KTraits::NUM_MMA_Q + mma_q) * 16 + lane_idx % 16,
                mma_d * 2 + lane_idx / 16);
            o_smem->stmatrix_m8n8x4(o_smem_offset_w, o_frag_f16);
#else
            uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
                (warp_idx_x * KTraits::NUM_MMA_Q + mma_q) * 16 + lane_idx / 4, mma_d * 2);
            ((uint32_t*)(o_smem->base + o_smem_offset_w))[lane_idx % 4] = o_frag_f16[0];
            ((uint32_t*)(o_smem->base + o_smem_offset_w + 8 * UPCAST_STRIDE_O))[lane_idx % 4] = o_frag_f16[1];
            ((uint32_t*)(o_smem->base + (o_smem_offset_w ^ 0x1)))[lane_idx % 4] = o_frag_f16[2];
            ((uint32_t*)(o_smem->base + (o_smem_offset_w ^ 0x1) + 8 * UPCAST_STRIDE_O))[lane_idx % 4] = o_frag_f16[3];
#endif
        }
    }
    __syncwarp();

    uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
        warp_idx_x * KTraits::NUM_MMA_Q * 16 + lane_idx / 8, lane_sub);

    const int qmode = params.o_quant_mode;
    const float inv_s = params.o_inv_scale;
    const uint32_t stride_n = params.o_stride_n_q; // num_qo_heads * HEAD_DIM_VO (e.g. 2048)
    uint8_t* dst_q = params.o_q_ptr;
    uint8_t* dst_sf = params.o_sf_ptr;

#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            uint32_t q, r;
            group_size.divmod(o_packed_idx_base + lane_idx / 8 + mma_q * 16 + j * 4, q, r);
            const uint32_t o_idx = q;
            const uint32_t o_row = o_row_base + q;
            const uint32_t qo_head = kv_head_idx * group_size + r;
            const bool valid = (o_idx < qo_upper_bound);

#pragma unroll
            for (uint32_t mma_do = 0; mma_do < KTraits::NUM_MMA_D_VO_TILE / 4; ++mma_do) {
                uint4 raw = *reinterpret_cast<const uint4*>(o_smem->base + o_smem_offset_w);
                o_smem_offset_w = o_smem->template advance_offset_by_column<8>(o_smem_offset_w, mma_do);

                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                float fv[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f2 = __bfloat1622float2(b2[k]);
                    fv[2 * k + 0] = f2.x;
                    fv[2 * k + 1] = f2.y;
                }
                const uint32_t col = qo_head * KTraits::HEAD_DIM_VO + d_base_elems + mma_do * 64 + lane_sub * 8;

                if (qmode == 1) {
                    if (valid) {
                        uint2 out8;
                        uint16_t* p16 = reinterpret_cast<uint16_t*>(&out8);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            p16[k] = __nv_cvt_float2_to_fp8x2(
                                make_float2(fv[2 * k] * inv_s, fv[2 * k + 1] * inv_s),
                                __NV_SATFINITE, __NV_E4M3);
                        }
                        *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(o_row) * stride_n + col) = out8;
                    }
                } else if (qmode == 2) {
                    float am = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(fv[k]));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    if (valid) {
                        uint32_t exp_bits = 127;
                        float inv_sc = 1.0f;
                        if (am > 1e-30f) {
                            uint32_t u = __float_as_uint(am * (1.0f / 448.0f));
                            exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
                            if (exp_bits < 1) exp_bits = 1;
                            if (exp_bits > 253) exp_bits = 253;
                            inv_sc = __uint_as_float((254u - exp_bits) << 23);
                        }
                        uint2 out8;
                        uint16_t* p16 = reinterpret_cast<uint16_t*>(&out8);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            p16[k] = __nv_cvt_float2_to_fp8x2(
                                make_float2(fv[2 * k] * inv_sc, fv[2 * k + 1] * inv_sc),
                                __NV_SATFINITE, __NV_E4M3);
                        }
                        *reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(o_row) * stride_n + col) = out8;
                        if ((lane_sub & 3) == 0) {
                            dst_sf[hy_fi_sf_offset_128x4(o_row, col >> 5, stride_n >> 5)] = static_cast<uint8_t>(exp_bits);
                        }
                    }
                } else if (qmode == 3) {
                    float am = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(fv[k]));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    if (valid) {
                        uint8_t sf_raw = 0;
                        float inv_eff = 0.0f;
                        if (am > 1e-30f) {
                            float sf_ideal = fminf(am * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f);
                            __nv_fp8_e4m3 sf8(sf_ideal);
                            sf_raw = sf8.__x;
                            if (sf_raw == 0) sf_raw = 1;
                            sf8.__x = sf_raw;
                            inv_eff = 1.0f / (static_cast<float>(sf8) * kNvfp4ActGs);
                        }
                        uint32_t out4 = 0;
                        uint8_t* pb = reinterpret_cast<uint8_t*>(&out4);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            pb[k] = __nv_cvt_float2_to_fp4x2(
                                make_float2(fv[2 * k] * inv_eff, fv[2 * k + 1] * inv_eff),
                                __NV_E2M1, cudaRoundNearest);
                        }
                        *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(o_row) * (stride_n >> 1) + (col >> 1)) = out4;
                        if ((lane_sub & 1) == 0) {
                            dst_sf[hy_fi_sf_offset_128x4(o_row, col >> 4, stride_n >> 4)] = sf_raw;
                        }
                    }
                }
            }
            o_smem_offset_w =
                o_smem->template advance_offset_by_row<4, UPCAST_STRIDE_O>(o_smem_offset_w) -
                2 * KTraits::NUM_MMA_D_VO_TILE;
        }
    }
}

}  // namespace flashinfer
