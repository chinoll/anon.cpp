#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace gemma4 {

// ============================================================================
// Warp Reductions & Activations
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float gelu_pytorch_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * fmaf(0.044715f * x * x, x, x);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
    return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ __nv_fp8_e4m3 f32_to_fp8_e4m3_clamped(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    return __nv_fp8_e4m3(x);
}

// ============================================================================
// SM120 MXFP8 (VEC32_UE8M0) & NVFP4 (VEC16_UE4M3) 128x4 Swizzled Scale Helpers
// Empirically calibrated activation dynamic ranges on real DataComp Gemma4-E4B:
//   pre_ff_ln amax = 58.75   -> kG4Nvfp4GateUpActGs = 0.0625f (covers up to 168.0)
//   down_in   amax = 984.0   -> kG4Nvfp4DownActGs   = 1.0f    (covers up to 2688.0, zero clipping!)
// ============================================================================
static constexpr float kG4Nvfp4GateUpActGs = 0.0625f;
static constexpr float kG4Nvfp4DownActGs   = 1.0f;
static constexpr float kG4Nvfp4KvGs        = 0.03125f; // covers up to 6*448/32 = 84.0 (V amax=14.4, K amax=1.1 -> 5.8x headroom)

__device__ __forceinline__ float g4_fp8_u8_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 t;
    t.__x = raw;
    return static_cast<float>(t);
}

__device__ __forceinline__ float g4_rcp_approx(float x) {
    float y;
    // Stage 6G SASS fix: .ftz eliminates 6-instruction FSETP/FSEL/FMUL denorm guard around every MUFU.RCP!
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float g4_rsqrt_approx_ftz(float x) {
    float y;
    // Stage 6G Round-2 SASS fix: .ftz eliminates 3-instruction FSETP/FMUL denorm guard around every MUFU.RSQ!
    // Safe for all RMSNorm calls since argument is always >= eps (1e-6f).
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Stage 6G SASS fix: direct SM120 packed PTX 8x f32 -> 4x e2m1x2 -> 1 uint32_t!
// Eliminates 14 useless PRMT/LOP3/SHF packing instructions emitted by byte-wise __nv_cvt_float2_to_fp4x2!
__device__ __forceinline__ uint32_t g4_f32x8_to_fp4x8(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
    uint32_t out;
    asm("{ .reg .b8 b0, b1, b2, b3;                  \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;   \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;   \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;   \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;   \n"
        "  mov.b32 %0, {b0, b1, b2, b3};            }\n"
        : "=r"(out)
        : "f"(x0), "f"(x1), "f"(x2), "f"(x3),
          "f"(x4), "f"(x5), "f"(x6), "f"(x7));
    return out;
}

__device__ __forceinline__ uint16_t g4_f32x4_to_fp4x4_u16(float x0, float x1, float x2, float x3) {
    uint16_t out;
    asm("{ .reg .b8 b0, b1;                          \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;   \n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;   \n"
        "  mov.b16 %0, {b0, b1};                    }\n"
        : "=h"(out) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
    return out;
}

// Stage 6G SASS fix: branchless NVFP4 E4M3 scale + rcp.approx.ftz (0 BRA/BSSY/BSYNC, 0 denorm guard!)
__device__ __forceinline__ void g4_nvfp4_scale_branchless(
    float am, float inv_6gs, float act_gs, uint8_t& sf_raw, float& inv_eff
) {
    const float sf_ideal = fminf(am * inv_6gs, 448.0f);
    uint16_t raw16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(raw16) : "f"(sf_ideal), "f"(0.0f));
    const bool nz = (am > 1e-30f);
    uint32_t sf_u32 = static_cast<uint32_t>(raw16) & 0xFFu;
    sf_u32 = nz ? (sf_u32 ? sf_u32 : 1u) : 0u;
    sf_raw = static_cast<uint8_t>(sf_u32);
    uint32_t h2_raw;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_raw) : "h"(static_cast<uint16_t>(sf_u32)));
    const float sf_f = __half2float(__ushort_as_half(static_cast<uint16_t>(h2_raw)));
    const float denom = nz ? (sf_f * act_gs) : 1.0f;
    inv_eff = nz ? g4_rcp_approx(denom) : 0.0f;
}

inline __host__ __device__ int64_t g4_sf_offset_128x4(int row, int k_blk, int num_k_blks) {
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

inline constexpr size_t g4_sf_swizzled_bytes(int rows, int K, int blk_sz) {
    size_t rp = (static_cast<size_t>(rows) + 127) & ~static_cast<size_t>(127);
    size_t kp = (static_cast<size_t>(K / blk_sz) + 3) & ~static_cast<size_t>(3);
    return rp * kp;
}

// 1 thread owns 16 contiguous floats [tid16 * 16 .. tid16 * 16 + 15] multiplied by uniform `pre_scale`:
//   QMode == 1 (MXFP8): 2 adjacent threads (tid16 & 1) form 1 exact 32-elem block (1 shuffle!)
//   QMode == 2 (NVFP4): 1 thread forms 1 exact 16-elem block (0 shuffles, branchless PTX!)
template <int QMode>
__device__ __forceinline__ void g4_quant16_store_scaled(
    const float v[16], float pre_scale, int row, int tid16, int K,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf,
    float act_gs
) {
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));

    if constexpr (QMode == 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1)) * pre_scale;
        uint32_t exp_bits = 127;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            uint32_t u = __float_as_uint(am * (1.0f / 448.0f));
            exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
            if (exp_bits < 1) exp_bits = 1;
            if (exp_bits > 253) exp_bits = 253;
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        const float sc = pre_scale * inv_sc;
        uint4 out16;
        uint16_t* p16 = reinterpret_cast<uint16_t*>(&out16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p16[j] = __nv_cvt_float2_to_fp8x2(
                make_float2(v[2 * j] * sc, v[2 * j + 1] * sc), __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(row) * K)[tid16] = out16;
        if ((tid16 & 1) == 0) {
            dst_sf[g4_sf_offset_128x4(row, tid16 >> 1, K >> 5)] = static_cast<uint8_t>(exp_bits);
        }
    } else {
        uint8_t sf_raw;
        float inv_eff;
        g4_nvfp4_scale_branchless(am * pre_scale, g4_rcp_approx(6.0f * act_gs), act_gs, sf_raw, inv_eff);
        const float sc = pre_scale * inv_eff;
        uint2 out8;
        out8.x = g4_f32x8_to_fp4x8(
            v[0] * sc, v[1] * sc, v[2] * sc, v[3] * sc,
            v[4] * sc, v[5] * sc, v[6] * sc, v[7] * sc);
        out8.y = g4_f32x8_to_fp4x8(
            v[8] * sc, v[9] * sc, v[10] * sc, v[11] * sc,
            v[12] * sc, v[13] * sc, v[14] * sc, v[15] * sc);
        reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * (K >> 1))[tid16] = out8;
        dst_sf[g4_sf_offset_128x4(row, tid16, K >> 4)] = sf_raw;
    }
}

template <int QMode>
__device__ __forceinline__ void g4_quant16_store(
    const float v[16], int row, int tid16, int K,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf,
    float act_gs
) {
    g4_quant16_store_scaled<QMode>(v, 1.0f, row, tid16, K, dst_q, dst_sf, act_gs);
}

template <int QMode>
__device__ __forceinline__ void g4_quant16_store_zero(
    int row, int tid16, int K,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf
) {
    if constexpr (QMode == 1) {
        reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(row) * K)[tid16] = make_uint4(0, 0, 0, 0);
        if ((tid16 & 1) == 0) {
            dst_sf[g4_sf_offset_128x4(row, tid16 >> 1, K >> 5)] = 127;
        }
    } else {
        reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * (K >> 1))[tid16] = make_uint2(0, 0);
        dst_sf[g4_sf_offset_128x4(row, tid16, K >> 4)] = 0;
    }
}

__device__ __forceinline__ float2 g4_fp8x2_to_float2(uint16_t raw) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(__half2(h2));
}

// ============================================================================
// Load-Time GPU Weight Quantizers (BF16 -> 128x4 Swizzled MXFP8 / NVFP4)
// ============================================================================
__global__ void k_bf16_amax(
    const __nv_bfloat16* __restrict__ w, size_t n, uint32_t* __restrict__ out_u32
) {
    float am = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        am = fmaxf(am, fabsf(__bfloat162float(w[i])));
    }
    am = warp_reduce_max(am);
    __shared__ float sm[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        am = warp_reduce_max(am);
        if (lane == 0) atomicMax(out_u32, __float_as_uint(am));
    }
}

__global__ void k_quant_bf16_to_mxfp8_swz(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int N, int K
) {
    const int num_kb = K >> 5;
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= static_cast<size_t>(N) * num_kb) return;
    const int row = static_cast<int>(blk / num_kb);
    const int kb  = static_cast<int>(blk - static_cast<size_t>(row) * num_kb);
    const __nv_bfloat16* s = src + static_cast<size_t>(row) * K + kb * 32;
    float v[32], am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = __bfloat162float(s[j]);
        am = fmaxf(am, fabsf(v[j]));
    }
    uint32_t exp_bits = 127;
    float inv_sc = 1.0f;
    if (am > 1e-30f) {
        uint32_t u = __float_as_uint(am * (1.0f / 448.0f));
        exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
        if (exp_bits < 1) exp_bits = 1;
        if (exp_bits > 253) exp_bits = 253;
        inv_sc = __uint_as_float((254u - exp_bits) << 23);
    }
    dst_sf[g4_sf_offset_128x4(row, kb, num_kb)] = static_cast<uint8_t>(exp_bits);
    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst_q + static_cast<size_t>(row) * K + kb * 32);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        d16[j] = __nv_cvt_float2_to_fp8x2(
            make_float2(v[2 * j] * inv_sc, v[2 * j + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void k_quant_bf16_to_nvfp4_swz(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float gs, int N, int K
) {
    const int num_kb = K >> 4;
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= static_cast<size_t>(N) * num_kb) return;
    const int row = static_cast<int>(blk / num_kb);
    const int kb  = static_cast<int>(blk - static_cast<size_t>(row) * num_kb);
    const __nv_bfloat16* s = src + static_cast<size_t>(row) * K + kb * 16;
    float v[16], am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = __bfloat162float(s[j]);
        am = fmaxf(am, fabsf(v[j]));
    }
    uint8_t sf_raw = 0;
    float inv_eff = 0.0f;
    if (am > 1e-30f && gs > 1e-30f) {
        __nv_fp8_e4m3 sf8(fminf(am / (6.0f * gs), 448.0f));
        sf_raw = sf8.__x;
        if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        inv_eff = 1.0f / (static_cast<float>(sf8) * gs);
    }
    dst_sf[g4_sf_offset_128x4(row, kb, num_kb)] = sf_raw;
    uint8_t* d = dst_q + static_cast<size_t>(row) * (K >> 1) + kb * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = __nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

__global__ void k_quant_bf16_to_fp8_pertensor(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    size_t n_elems,
    float inv_gs
) {
    const size_t n8 = n_elems >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint4 v = s4[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint2 out8;
        uint16_t* o16 = reinterpret_cast<uint16_t*>(&out8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            o16[k] = __nv_cvt_float2_to_fp8x2(make_float2(f.x * inv_gs, f.y * inv_gs), __NV_SATFINITE, __NV_E4M3);
        }
        d2[i] = out8;
    }
}

// ============================================================================
// 1. Main Scaled Word Embedding + PLE Token-Identity Scaled Lookup (uint4 vectorized)
// ============================================================================
__global__ void k_embed_tokens_scaled(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H,
    int vocab_size,
    float scale_bf16_exact
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int tid = token_ids[t];
    const int H8 = H >> 3;
    uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * H);
    if (tid < 0) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < H8; i += blockDim.x) dst4[i] = z;
        return;
    }
    if (tid >= vocab_size) tid = 0;
    const uint4* src4 = reinterpret_cast<const uint4*>(embed_w + static_cast<size_t>(tid) * H);
    const __nv_bfloat162 sc2 = __bfloat162bfloat162(__float2bfloat16(scale_bf16_exact));
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint4 v = src4[i];
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&v);
        b[0] = __hmul2(b[0], sc2);
        b[1] = __hmul2(b[1], sc2);
        b[2] = __hmul2(b[2], sc2);
        b[3] = __hmul2(b[3], sc2);
        dst4[i] = v;
    }
}

__global__ void k_embed_tokens_scaled_fp8(
    const int32_t* __restrict__ token_ids,
    const __nv_fp8_e4m3* __restrict__ embed_w_fp8,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H,
    int vocab_size,
    float eff_scale // embed_scale_bf16 * embed_fp8_gs
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int tid = token_ids[t];
    const int H8 = H >> 3;
    uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * H);
    if (tid < 0) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < H8; i += blockDim.x) dst4[i] = z;
        return;
    }
    if (tid >= vocab_size) tid = 0;
    const uint2* src2 = reinterpret_cast<const uint2*>(embed_w_fp8 + static_cast<size_t>(tid) * H);
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        uint2 v = src2[i];
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&v);
        uint4 out4;
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&out4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = g4_fp8x2_to_float2(p16[k]);
            b[k] = __floats2bfloat162_rn(f.x * eff_scale, f.y * eff_scale);
        }
        dst4[i] = out4;
    }
}

template <typename PleEmbDType = __nv_bfloat16>
__global__ void k_ple_token_lookup(
    const int32_t* __restrict__ token_ids,
    const PleEmbDType* __restrict__ ple_embed_w, // [V, L * ple_dim]
    __nv_bfloat16* __restrict__ ple_tok_out,     // [T, L * ple_dim]
    int T,
    int total_ple,
    int vocab_size,
    float eff_scale
) {
    const int t = blockIdx.y;
    if (t >= T) return;
    const int tot8 = total_ple >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot8) return;
    int tid = token_ids[t];
    uint4* dst4 = reinterpret_cast<uint4*>(ple_tok_out + static_cast<size_t>(t) * total_ple);
    if (tid < 0) {
        dst4[idx] = make_uint4(0, 0, 0, 0);
        return;
    }
    if (tid >= vocab_size) tid = 0;
    if constexpr (sizeof(PleEmbDType) == 2) {
        const uint4* src4 = reinterpret_cast<const uint4*>(ple_embed_w + static_cast<size_t>(tid) * total_ple);
        uint4 v = src4[idx];
        const __nv_bfloat162 sc2 = __bfloat162bfloat162(__float2bfloat16(eff_scale));
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&v);
        b[0] = __hmul2(b[0], sc2);
        b[1] = __hmul2(b[1], sc2);
        b[2] = __hmul2(b[2], sc2);
        b[3] = __hmul2(b[3], sc2);
        dst4[idx] = v;
    } else {
        const uint2* src2 = reinterpret_cast<const uint2*>(ple_embed_w + static_cast<size_t>(tid) * total_ple);
        uint2 v = src2[idx];
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&v);
        uint4 out4;
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&out4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = g4_fp8x2_to_float2(p16[k]);
            b[k] = __floats2bfloat162_rn(f.x * eff_scale, f.y * eff_scale);
        }
        dst4[idx] = out4;
    }
}

// ============================================================================
// 2. Stage 6A/6B: 1-Warp Zero-SMEM Fused PLE Token Lookup + Proj Norm + Combine
//    Launch <<<dim3(T, L), 32>>>: eliminates 168 MiB d_ple_tok_ & supports FP8 PLE table (-2.63 GiB!)
// ============================================================================
template <typename OutDType, typename PleEmbDType = __nv_bfloat16>
__global__ void k_ple_proj_norm_combine_direct(
    const int32_t* __restrict__ token_ids,       // [T] (-1 for padded dummy rows)
    const PleEmbDType* __restrict__ ple_embed_w, // [V, L * 256] (BF16 or Per-Tensor FP8_E4M3!)
    const __nv_bfloat16* __restrict__ ple_proj,  // [T, L * 256]
    const __nv_bfloat16* __restrict__ norm_w,    // [256]
    OutDType* __restrict__ ple_final,            // [L, T, 256]
    int T,
    int L,
    int vocab_size_ple,
    float ple_embed_scale, // 16.0f (BF16) or 16.0f * ple_fp8_gs (FP8)
    float proj_scale,      // H^-0.5
    float comb_scale,      // 2^-0.5
    float eps
) {
    const int t = blockIdx.x;
    const int l = blockIdx.y;
    if (t >= T || l >= L) return;

    const int lane = threadIdx.x; // 0..31 -> owns 8 contiguous elems [lane*8 .. lane*8+7]
    const size_t out_row = (static_cast<size_t>(l) * T + t) * 256;
    int tid = token_ids[t];
    if (tid < 0) {
        if constexpr (sizeof(OutDType) == 2) {
            reinterpret_cast<uint4*>(ple_final + out_row)[lane] = make_uint4(0, 0, 0, 0);
        } else {
            reinterpret_cast<uint2*>(ple_final + out_row)[lane] = make_uint2(0, 0);
        }
        return;
    }
    if (tid >= vocab_size_ple) tid = 0;

    const size_t in_row = (static_cast<size_t>(t) * L + l) * 256;
    uint4 vp = reinterpret_cast<const uint4*>(ple_proj + in_row)[lane];
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&vp);

    float pv[8], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(bp[i]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(f.x * proj_scale, f.y * proj_scale);
        float2 sf = __bfloat1622float2(s2);
        pv[2 * i + 0] = sf.x;
        pv[2 * i + 1] = sf.y;
        ss += sf.x * sf.x + sf.y * sf.y;
    }
    ss = warp_reduce_sum(ss);
    const float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);

    uint4 vw = reinterpret_cast<const uint4*>(norm_w)[lane];
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
    const size_t tok_row = (static_cast<size_t>(tid) * L + l) * 256;

    if constexpr (sizeof(PleEmbDType) == 2) {
        uint4 vt = reinterpret_cast<const uint4*>(ple_embed_w + tok_row)[lane];
        const __nv_bfloat162* bt = reinterpret_cast<const __nv_bfloat162*>(&vt);
        const __nv_bfloat162 esc2 = __bfloat162bfloat162(__float2bfloat16(ple_embed_scale));
        if constexpr (sizeof(OutDType) == 2) {
            uint4 vout;
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vout);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fw = __bfloat1622float2(bw[i]);
                __nv_bfloat162 vn = __floats2bfloat162_rn(pv[2 * i + 0] * inv_rms * fw.x,
                                                         pv[2 * i + 1] * inv_rms * fw.y);
                __nv_bfloat162 tk = __hmul2(bt[i], esc2);
                float2 sm = __bfloat1622float2(__hadd2(vn, tk));
                bo[i] = __floats2bfloat162_rn(sm.x * comb_scale, sm.y * comb_scale);
            }
            reinterpret_cast<uint4*>(ple_final + out_row)[lane] = vout;
        } else {
            uint2 vout;
            uint16_t* p16 = reinterpret_cast<uint16_t*>(&vout);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fw = __bfloat1622float2(bw[i]);
                __nv_bfloat162 vn = __floats2bfloat162_rn(pv[2 * i + 0] * inv_rms * fw.x,
                                                         pv[2 * i + 1] * inv_rms * fw.y);
                __nv_bfloat162 tk = __hmul2(bt[i], esc2);
                float2 sm = __bfloat1622float2(__hadd2(vn, tk));
                p16[i] = __nv_cvt_float2_to_fp8x2(
                    make_float2(sm.x * comb_scale, sm.y * comb_scale), __NV_SATFINITE, __NV_E4M3);
            }
            reinterpret_cast<uint2*>(ple_final + out_row)[lane] = vout;
        }
    } else {
        uint2 vt = reinterpret_cast<const uint2*>(ple_embed_w + tok_row)[lane];
        const uint16_t* t16 = reinterpret_cast<const uint16_t*>(&vt);
        if constexpr (sizeof(OutDType) == 2) {
            uint4 vout;
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vout);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fw = __bfloat1622float2(bw[i]);
                float2 ft = g4_fp8x2_to_float2(t16[i]);
                float s0 = (pv[2 * i + 0] * inv_rms * fw.x + ft.x * ple_embed_scale) * comb_scale;
                float s1 = (pv[2 * i + 1] * inv_rms * fw.y + ft.y * ple_embed_scale) * comb_scale;
                bo[i] = __floats2bfloat162_rn(s0, s1);
            }
            reinterpret_cast<uint4*>(ple_final + out_row)[lane] = vout;
        } else {
            uint2 vout;
            uint16_t* p16 = reinterpret_cast<uint16_t*>(&vout);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fw = __bfloat1622float2(bw[i]);
                float2 ft = g4_fp8x2_to_float2(t16[i]);
                float s0 = (pv[2 * i + 0] * inv_rms * fw.x + ft.x * ple_embed_scale) * comb_scale;
                float s1 = (pv[2 * i + 1] * inv_rms * fw.y + ft.y * ple_embed_scale) * comb_scale;
                p16[i] = __nv_cvt_float2_to_fp8x2(make_float2(s0, s1), __NV_SATFINITE, __NV_E4M3);
            }
            reinterpret_cast<uint2*>(ple_final + out_row)[lane] = vout;
        }
    }
}

// ============================================================================
// 3. Bare BF16 RMSNorm & Residual Add (retained for BF16 mode=0 parity baseline)
// ============================================================================
__global__ void k_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    int T,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * D;
    __nv_bfloat16* yr = out + static_cast<size_t>(t) * D;

    float local_ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        local_ss += v * v;
    }
    local_ss = warp_reduce_sum(local_ss);
    __shared__ float sm[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = local_ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_rms = sm[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv_rms * __bfloat162float(w[i]));
    }
}

__global__ void k_rmsnorm_add_residual(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w,
    int T,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __nv_bfloat16* rr = res + static_cast<size_t>(t) * D;
    const __nv_bfloat16* hr = h + static_cast<size_t>(t) * D;

    float local_ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(hr[i]);
        local_ss += v * v;
    }
    local_ss = warp_reduce_sum(local_ss);
    __shared__ float sm[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = local_ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_rms = sm[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(hr[i]) * inv_rms * __bfloat162float(w[i]));
        rr[i] = __hadd(rr[i], normed);
    }
}

// ============================================================================
// 4. Stage-2 Fused Vectorized Norm / Residual / Activation -> Direct SM120 Quant
//    All H=2560 kernels run 160 threads (5 warps) x 16 contiguous elems (2x uint4)
// ============================================================================
template <int QMode>
__global__ __launch_bounds__(160, 4) void k_rmsnorm_2560_to_quant(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float eps,
    float act_gs,
    int T
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159
    if (row >= T) { g4_quant16_store_zero<QMode>(row, tid, 2560, out_q, out_sf); return; }
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 2560);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4 vx0 = x4[tid * 2 + 0], vx1 = x4[tid * 2 + 1];
    // Stage 6B-2: Issue weight LDG.128 BEFORE __syncthreads() to hide latency behind barrier!
    uint4 vw0 = w4[tid * 2 + 0], vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);

    float fx[16], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bx0[i]);
        float2 f1 = __bfloat1622float2(bx1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sm[5];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv_rms = g4_rsqrt_approx_ftz((sm[0] + sm[1] + sm[2] + sm[3] + sm[4]) * (1.0f / 2560.0f) + eps);

    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);
    float fy[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        fy[i * 2 + 0]     = fx[i * 2 + 0] * fw0.x;
        fy[i * 2 + 1]     = fx[i * 2 + 1] * fw0.y;
        fy[8 + i * 2 + 0] = fx[8 + i * 2 + 0] * fw1.x;
        fy[8 + i * 2 + 1] = fx[8 + i * 2 + 1] * fw1.y;
    }
    g4_quant16_store_scaled<QMode>(fy, inv_rms, row, tid, 2560, out_q, out_sf, act_gs);
}

// Stage 6G-1: Zero-Sync, Zero-Reduction 6-CTA/SM PreFFRMSNorm given precomputed row_ss2 from EpiOProj1Bar256!
template <int QMode = 2>
__global__ __launch_bounds__(160, 6) void k_prenorm_given_ss2_2560_to_quant(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_pre,
    const float* __restrict__ row_ss2,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float eps,
    float act_gs,
    int T
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159
    if (row >= T) { g4_quant16_store_zero<QMode>(row, tid, 2560, out_q, out_sf); return; }

    const float inv2 = g4_rsqrt_approx_ftz(row_ss2[row] * (1.0f / 2560.0f) + eps);
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * 2560);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_pre);
    uint4 vx0 = x4[tid * 2 + 0], vx1 = x4[tid * 2 + 1];
    uint4 vw0 = w4[tid * 2 + 0], vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);
    float fy[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx0 = __bfloat1622float2(bx0[i]), fw0 = __bfloat1622float2(bw0[i]);
        float2 fx1 = __bfloat1622float2(bx1[i]), fw1 = __bfloat1622float2(bw1[i]);
        fy[i * 2 + 0]     = fx0.x * fw0.x;
        fy[i * 2 + 1]     = fx0.y * fw0.y;
        fy[8 + i * 2 + 0] = fx1.x * fw1.x;
        fy[8 + i * 2 + 1] = fx1.y * fw1.y;
    }
    g4_quant16_store_scaled<QMode>(fy, inv2, row, tid, 2560, out_q, out_sf, act_gs);
}

// Fused PostAttnRMSNorm(h) + ResidualAdd(res) + PreFFRMSNorm(new_res) -> Direct MXFP8/NVFP4!
template <int QMode>
__global__ __launch_bounds__(160, 4) void k_postnorm_res_prenorm_2560_to_quant(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ w_pre,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float eps,
    float act_gs,
    int T
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159
    if (row >= T) { g4_quant16_store_zero<QMode>(row, tid, 2560, out_q, out_sf); return; }
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* h4 = reinterpret_cast<const uint4*>(h + static_cast<size_t>(row) * 2560);
    uint4* r4 = reinterpret_cast<uint4*>(res + static_cast<size_t>(row) * 2560);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    uint4 vh0 = h4[tid * 2 + 0], vh1 = h4[tid * 2 + 1];
    // Stage 6B-2: Hoist res & w_post LDG.128 BEFORE barrier #1!
    uint4 vr0 = r4[tid * 2 + 0], vr1 = r4[tid * 2 + 1];
    uint4 vw0 = wp4[tid * 2 + 0], vw1 = wp4[tid * 2 + 1];
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&vh0);
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&vh1);

    float fh[16], ss1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bh0[i]);
        float2 f1 = __bfloat1622float2(bh1[i]);
        fh[i * 2 + 0] = f0.x; fh[i * 2 + 1] = f0.y;
        fh[8 + i * 2 + 0] = f1.x; fh[8 + i * 2 + 1] = f1.y;
        ss1 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    ss1 = warp_reduce_sum(ss1);
    __shared__ float sm1[5];
    if (lane == 0) sm1[warp] = ss1;
    __syncthreads();
    const float inv1 = g4_rsqrt_approx_ftz((sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4]) * (1.0f / 2560.0f) + eps);

    __nv_bfloat162* br0 = reinterpret_cast<__nv_bfloat162*>(&vr0);
    __nv_bfloat162* br1 = reinterpret_cast<__nv_bfloat162*>(&vr1);
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);

    const uint4* wpre4 = reinterpret_cast<const uint4*>(w_pre);
    // Stage 6B-2: Hoist w_pre LDG.128 BEFORE barrier #2!
    uint4 vp0 = wpre4[tid * 2 + 0], vp1 = wpre4[tid * 2 + 1];

    float fx[16], ss2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        __nv_bfloat162 n0 = __floats2bfloat162_rn(fh[i * 2 + 0] * inv1 * fw0.x, fh[i * 2 + 1] * inv1 * fw0.y);
        __nv_bfloat162 n1 = __floats2bfloat162_rn(fh[8 + i * 2 + 0] * inv1 * fw1.x, fh[8 + i * 2 + 1] * inv1 * fw1.y);
        br0[i] = __hadd2(br0[i], n0);
        br1[i] = __hadd2(br1[i], n1);
        float2 f0 = __bfloat1622float2(br0[i]);
        float2 f1 = __bfloat1622float2(br1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
        ss2 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    r4[tid * 2 + 0] = vr0;
    r4[tid * 2 + 1] = vr1;

    ss2 = warp_reduce_sum(ss2);
    __shared__ float sm2[5];
    if (lane == 0) sm2[warp] = ss2;
    __syncthreads();
    const float inv2 = g4_rsqrt_approx_ftz((sm2[0] + sm2[1] + sm2[2] + sm2[3] + sm2[4]) * (1.0f / 2560.0f) + eps);

    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&vp0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&vp1);
    float fy[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bp0[i]);
        float2 f1 = __bfloat1622float2(bp1[i]);
        fy[i * 2 + 0]     = fx[i * 2 + 0] * f0.x;
        fy[i * 2 + 1]     = fx[i * 2 + 1] * f0.y;
        fy[8 + i * 2 + 0] = fx[8 + i * 2 + 0] * f1.x;
        fy[8 + i * 2 + 1] = fx[8 + i * 2 + 1] * f1.y;
    }
    g4_quant16_store_scaled<QMode>(fy, inv2, row, tid, 2560, out_q, out_sf, act_gs);
}

// Fused PostFFRMSNorm(h) + ResidualAdd(res) -> Direct MXFP8 (QMode=1) or NVFP4 (QMode=2) (input to ple_gate_proj!)
template <int QMode = 1>
__global__ __launch_bounds__(160, 4) void k_postnorm_res_2560_to_quant(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w_post,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float eps,
    float act_gs,
    int T
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159
    if (row >= T) { g4_quant16_store_zero<QMode>(row, tid, 2560, out_q, out_sf); return; }
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* h4 = reinterpret_cast<const uint4*>(h + static_cast<size_t>(row) * 2560);
    uint4* r4 = reinterpret_cast<uint4*>(res + static_cast<size_t>(row) * 2560);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    uint4 vh0 = h4[tid * 2 + 0], vh1 = h4[tid * 2 + 1];
    uint4 vr0 = r4[tid * 2 + 0], vr1 = r4[tid * 2 + 1];
    uint4 vw0 = wp4[tid * 2 + 0], vw1 = wp4[tid * 2 + 1];
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&vh0);
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&vh1);

    float fh[16], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bh0[i]);
        float2 f1 = __bfloat1622float2(bh1[i]);
        fh[i * 2 + 0] = f0.x; fh[i * 2 + 1] = f0.y;
        fh[8 + i * 2 + 0] = f1.x; fh[8 + i * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sm[5];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv = g4_rsqrt_approx_ftz((sm[0] + sm[1] + sm[2] + sm[3] + sm[4]) * (1.0f / 2560.0f) + eps);

    __nv_bfloat162* br0 = reinterpret_cast<__nv_bfloat162*>(&vr0);
    __nv_bfloat162* br1 = reinterpret_cast<__nv_bfloat162*>(&vr1);
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);

    float fx[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        __nv_bfloat162 n0 = __floats2bfloat162_rn(fh[i * 2 + 0] * inv * fw0.x, fh[i * 2 + 1] * inv * fw0.y);
        __nv_bfloat162 n1 = __floats2bfloat162_rn(fh[8 + i * 2 + 0] * inv * fw1.x, fh[8 + i * 2 + 1] * inv * fw1.y);
        br0[i] = __hadd2(br0[i], n0);
        br1[i] = __hadd2(br1[i], n1);
        float2 f0 = __bfloat1622float2(br0[i]);
        float2 f1 = __bfloat1622float2(br1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
    }
    r4[tid * 2 + 0] = vr0;
    r4[tid * 2 + 1] = vr1;
    g4_quant16_store<QMode>(fx, row, tid, 2560, out_q, out_sf, act_gs);
}

// Fused PostPLERMSNorm(h) + ResidualAdd(res) + LayerScalar + Optional Next-Layer InputLN -> MXFP8 / NVFP4!
template <int QMode = 1>
__global__ __launch_bounds__(160, 4) void k_postple_res_scalar_nextln_2560(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16 layer_scalar_bf16,
    const __nv_bfloat16* __restrict__ next_input_ln, // nullptr on final layer L-1
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float eps,
    float act_gs,
    int T
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159
    if (row >= T) {
        if (next_input_ln != nullptr) g4_quant16_store_zero<QMode>(row, tid, 2560, out_q, out_sf);
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* h4 = reinterpret_cast<const uint4*>(h + static_cast<size_t>(row) * 2560);
    uint4* r4 = reinterpret_cast<uint4*>(res + static_cast<size_t>(row) * 2560);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    uint4 vh0 = h4[tid * 2 + 0], vh1 = h4[tid * 2 + 1];
    uint4 vr0 = r4[tid * 2 + 0], vr1 = r4[tid * 2 + 1];
    uint4 vw0 = wp4[tid * 2 + 0], vw1 = wp4[tid * 2 + 1];
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&vh0);
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&vh1);

    float fh[16], ss1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bh0[i]);
        float2 f1 = __bfloat1622float2(bh1[i]);
        fh[i * 2 + 0] = f0.x; fh[i * 2 + 1] = f0.y;
        fh[8 + i * 2 + 0] = f1.x; fh[8 + i * 2 + 1] = f1.y;
        ss1 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    ss1 = warp_reduce_sum(ss1);
    __shared__ float sm1[5];
    if (lane == 0) sm1[warp] = ss1;
    __syncthreads();
    const float inv1 = g4_rsqrt_approx_ftz((sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4]) * (1.0f / 2560.0f) + eps);

    __nv_bfloat162* br0 = reinterpret_cast<__nv_bfloat162*>(&vr0);
    __nv_bfloat162* br1 = reinterpret_cast<__nv_bfloat162*>(&vr1);
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);
    const __nv_bfloat162 sc2 = __bfloat162bfloat162(layer_scalar_bf16);

    uint4 vn0{}, vn1{};
    if (next_input_ln != nullptr) {
        const uint4* wn4 = reinterpret_cast<const uint4*>(next_input_ln);
        vn0 = wn4[tid * 2 + 0];
        vn1 = wn4[tid * 2 + 1];
    }

    float fx[16], ss2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        __nv_bfloat162 n0 = __floats2bfloat162_rn(fh[i * 2 + 0] * inv1 * fw0.x, fh[i * 2 + 1] * inv1 * fw0.y);
        __nv_bfloat162 n1 = __floats2bfloat162_rn(fh[8 + i * 2 + 0] * inv1 * fw1.x, fh[8 + i * 2 + 1] * inv1 * fw1.y);
        br0[i] = __hmul2(__hadd2(br0[i], n0), sc2);
        br1[i] = __hmul2(__hadd2(br1[i], n1), sc2);
        if (next_input_ln != nullptr) {
            float2 f0 = __bfloat1622float2(br0[i]);
            float2 f1 = __bfloat1622float2(br1[i]);
            fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
            fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
            ss2 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
    }
    r4[tid * 2 + 0] = vr0;
    r4[tid * 2 + 1] = vr1;

    if (next_input_ln == nullptr) return;

    ss2 = warp_reduce_sum(ss2);
    __shared__ float sm2[5];
    if (lane == 0) sm2[warp] = ss2;
    __syncthreads();
    const float inv2 = g4_rsqrt_approx_ftz((sm2[0] + sm2[1] + sm2[2] + sm2[3] + sm2[4]) * (1.0f / 2560.0f) + eps);

    const __nv_bfloat162* bn0 = reinterpret_cast<const __nv_bfloat162*>(&vn0);
    const __nv_bfloat162* bn1 = reinterpret_cast<const __nv_bfloat162*>(&vn1);
    float fy[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bn0[i]);
        float2 f1 = __bfloat1622float2(bn1[i]);
        fy[i * 2 + 0]     = fx[i * 2 + 0] * f0.x;
        fy[i * 2 + 1]     = fx[i * 2 + 1] * f0.y;
        fy[8 + i * 2 + 0] = fx[8 + i * 2 + 0] * f1.x;
        fy[8 + i * 2 + 1] = fx[8 + i * 2 + 1] * f1.y;
    }
    g4_quant16_store_scaled<QMode>(fy, inv2, row, tid, 2560, out_q, out_sf, act_gs);
}

// Vectorized BF16 [T, K] -> Direct MXFP8 (QMode=1) or NVFP4 (QMode=2) (K in {2048, 2560, 4096}, Block = K/16)
template <int QMode = 1>
__global__ void k_bf16_to_quant_vec(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    int T,
    int K,
    float act_gs = 1.0f
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0 .. K/16 - 1
    if (row >= T) { g4_quant16_store_zero<QMode>(row, tid, K, out_q, out_sf); return; }
    const uint4* s4 = reinterpret_cast<const uint4*>(in_bf16 + static_cast<size_t>(row) * K);
    uint4 v0 = s4[tid * 2 + 0], v1 = s4[tid * 2 + 1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float fv[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b0[i]);
        float2 f1 = __bfloat1622float2(b1[i]);
        fv[i * 2 + 0] = f0.x; fv[i * 2 + 1] = f0.y;
        fv[8 + i * 2 + 0] = f1.x; fv[8 + i * 2 + 1] = f1.y;
    }
    g4_quant16_store<QMode>(fv, row, tid, K, out_q, out_sf, act_gs);
}

// Fused GEGLU [T_sub, 2*10240] -> Direct MXFP8 / NVFP4 at global row `row_off + blockIdx.x`!
// Grid = (T_sub, 2), Block = 320 (10 warps) -> 2 * 320 * 16 = 10240 exact! High SM occupancy!
template <int QMode>
__global__ __launch_bounds__(320, 4) void k_geglu_10240_to_quant(
    const __nv_bfloat16* __restrict__ in_gu,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float act_gs,
    int T_sub,
    int row_off = 0
) {
    const int row_loc = blockIdx.x;
    const int row_glob = row_off + row_loc;
    const int tid16 = blockIdx.y * 320 + threadIdx.x; // 0..639
    if (row_loc >= T_sub) {
        g4_quant16_store_zero<QMode>(row_glob, tid16, 10240, out_q, out_sf);
        return;
    }
    const uint4* g4 = reinterpret_cast<const uint4*>(in_gu + static_cast<size_t>(row_loc) * 20480);
    const uint4* u4 = reinterpret_cast<const uint4*>(in_gu + static_cast<size_t>(row_loc) * 20480 + 10240);

    uint4 vg0 = g4[tid16 * 2 + 0], vg1 = g4[tid16 * 2 + 1];
    uint4 vu0 = u4[tid16 * 2 + 0], vu1 = u4[tid16 * 2 + 1];
    const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&vg0);
    const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&vg1);
    const __nv_bfloat162* bu0 = reinterpret_cast<const __nv_bfloat162*>(&vu0);
    const __nv_bfloat162* bu1 = reinterpret_cast<const __nv_bfloat162*>(&vu1);

    float fv[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg0 = __bfloat1622float2(bg0[i]), fu0 = __bfloat1622float2(bu0[i]);
        float2 fg1 = __bfloat1622float2(bg1[i]), fu1 = __bfloat1622float2(bu1[i]);
        fv[i * 2 + 0]     = gelu_pytorch_tanh_f32(fg0.x) * fu0.x;
        fv[i * 2 + 1]     = gelu_pytorch_tanh_f32(fg0.y) * fu0.y;
        fv[8 + i * 2 + 0] = gelu_pytorch_tanh_f32(fg1.x) * fu1.x;
        fv[8 + i * 2 + 1] = gelu_pytorch_tanh_f32(fg1.y) * fu1.y;
    }
    g4_quant16_store<QMode>(fv, row_glob, tid16, 10240, out_q, out_sf, act_gs);
}

// Fused PLE Gate GELU * PLE[l] [T, 256] (FP8_E4M3 PLE!) -> Direct MXFP8 (QMode=1) or NVFP4 (QMode=2)!
// Grid = (M_pad + 15) / 16, Block = 256 (16 rows per CTA, 16 threads per row -> 0 wasted warp lanes!)
template <int QMode = 1>
__global__ __launch_bounds__(256, 4) void k_ple_gate_act_mul_256_to_quant(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_fp8_e4m3* __restrict__ ple_in_fp8,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float act_gs,
    int T,
    int M_pad = 0
) {
    const int row   = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int tid16 = threadIdx.x & 15; // 0..15 -> 16 * 16 = 256 exact!
    const int m_lim = (M_pad > T) ? M_pad : T;
    const bool valid = (row < T);
    const bool pad_zero = (!valid && row < m_lim);

    float fv[16];
    float am = 0.0f;
    if (valid) {
        const uint4* g4 = reinterpret_cast<const uint4*>(gate_in + static_cast<size_t>(row) * 256);
        uint4 vg0 = g4[tid16 * 2 + 0], vg1 = g4[tid16 * 2 + 1];
        uint4 vp  = reinterpret_cast<const uint4*>(ple_in_fp8 + static_cast<size_t>(row) * 256)[tid16];
        const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&vg0);
        const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&vg1);
        const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(&vp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg0 = __bfloat1622float2(bg0[i]);
            float2 fp0 = g4_fp8x2_to_float2(bp16[i]);
            float2 fg1 = __bfloat1622float2(bg1[i]);
            float2 fp1 = g4_fp8x2_to_float2(bp16[4 + i]);
            fv[i * 2 + 0]     = gelu_pytorch_tanh_f32(fg0.x) * fp0.x;
            fv[i * 2 + 1]     = gelu_pytorch_tanh_f32(fg0.y) * fp0.y;
            fv[8 + i * 2 + 0] = gelu_pytorch_tanh_f32(fg1.x) * fp1.x;
            fv[8 + i * 2 + 1] = gelu_pytorch_tanh_f32(fg1.y) * fp1.y;
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(fv[j]));
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) fv[j] = 0.0f;
    }

    if constexpr (QMode == 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (pad_zero) { g4_quant16_store_zero<1>(row, tid16, 256, out_q, out_sf); return; }
        if (!valid) return;
        uint32_t exp_bits = 127;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            uint32_t u = __float_as_uint(am * (1.0f / 448.0f));
            exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
            if (exp_bits < 1) exp_bits = 1;
            if (exp_bits > 253) exp_bits = 253;
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        uint4 out16;
        uint16_t* p16 = reinterpret_cast<uint16_t*>(&out16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p16[j] = __nv_cvt_float2_to_fp8x2(
                make_float2(fv[2 * j] * inv_sc, fv[2 * j + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint4*>(out_q + static_cast<size_t>(row) * 256)[tid16] = out16;
        if ((tid16 & 1) == 0) {
            out_sf[g4_sf_offset_128x4(row, tid16 >> 1, 256 >> 5)] = static_cast<uint8_t>(exp_bits);
        }
    } else {
        if (pad_zero) { g4_quant16_store_zero<2>(row, tid16, 256, out_q, out_sf); return; }
        if (!valid) return;
        uint8_t sf_raw;
        float inv_eff;
        g4_nvfp4_scale_branchless(am, g4_rcp_approx(6.0f * act_gs), act_gs, sf_raw, inv_eff);
        uint2 out8;
        out8.x = g4_f32x8_to_fp4x8(
            fv[0] * inv_eff, fv[1] * inv_eff, fv[2] * inv_eff, fv[3] * inv_eff,
            fv[4] * inv_eff, fv[5] * inv_eff, fv[6] * inv_eff, fv[7] * inv_eff);
        out8.y = g4_f32x8_to_fp4x8(
            fv[8] * inv_eff, fv[9] * inv_eff, fv[10] * inv_eff, fv[11] * inv_eff,
            fv[12] * inv_eff, fv[13] * inv_eff, fv[14] * inv_eff, fv[15] * inv_eff);
        reinterpret_cast<uint2*>(out_q + static_cast<size_t>(row) * 128)[tid16] = out8;
        out_sf[g4_sf_offset_128x4(row, tid16, 16)] = sf_raw;
    }
}

// Fused Optional Gather + Final RMSNorm(2560) -> Optional BF16 and/or Direct MXFP8 (QMode=1) / NVFP4 (QMode=2)
template <int QMode = 1>
__global__ void k_gather_rmsnorm_2560_to_quant(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const int32_t* __restrict__ gather_rows, // nullptr for decode (0..B-1)
    __nv_bfloat16* __restrict__ opt_out_bf16,
    uint8_t* __restrict__ opt_out_q,
    uint8_t* __restrict__ opt_out_sf,
    float eps,
    float act_gs,
    int B
) {
    const int out_row = blockIdx.x;
    const int tid = threadIdx.x; // 0..159
    if (out_row >= B) {
        if (opt_out_q) g4_quant16_store_zero<QMode>(out_row, tid, 2560, opt_out_q, opt_out_sf);
        return;
    }
    const int src_row = gather_rows ? gather_rows[out_row] : out_row;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(src_row) * 2560);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4 vx0 = x4[tid * 2 + 0], vx1 = x4[tid * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);

    float fx[16], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bx0[i]);
        float2 f1 = __bfloat1622float2(bx1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sm[5];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    const float inv_rms = g4_rsqrt_approx_ftz((sm[0] + sm[1] + sm[2] + sm[3] + sm[4]) * (1.0f / 2560.0f) + eps);

    uint4 vw0 = w4[tid * 2 + 0], vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);
    float fy[16];
    uint4 vo0, vo1;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&vo0);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&vo1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        fy[i * 2 + 0]     = fx[i * 2 + 0] * inv_rms * fw0.x;
        fy[i * 2 + 1]     = fx[i * 2 + 1] * inv_rms * fw0.y;
        fy[8 + i * 2 + 0] = fx[8 + i * 2 + 0] * inv_rms * fw1.x;
        fy[8 + i * 2 + 1] = fx[8 + i * 2 + 1] * inv_rms * fw1.y;
        if (opt_out_bf16) {
            bo0[i] = __floats2bfloat162_rn(fy[i * 2 + 0], fy[i * 2 + 1]);
            bo1[i] = __floats2bfloat162_rn(fy[8 + i * 2 + 0], fy[8 + i * 2 + 1]);
        }
    }
    if (opt_out_bf16) {
        uint4* o4 = reinterpret_cast<uint4*>(opt_out_bf16 + static_cast<size_t>(out_row) * 2560);
        o4[tid * 2 + 0] = vo0;
        o4[tid * 2 + 1] = vo1;
    }
    if (opt_out_q) {
        g4_quant16_store<QMode>(fy, out_row, tid, 2560, opt_out_q, opt_out_sf, act_gs);
    }
}

// ============================================================================
// 5. Vectorized Q / K / V Head-wise RMSNorm + RoPE + Per-Layer kNHD Paged KV Write
//    Stage 5D-1: Launch blockDim.x = D/8 (32 thr = 1 warp for D=256 [0 SMEM, 0 sync!],
//                64 thr = 2 warps for D=512). Each thread processes 4+4 contiguous elems:
//                uint2 BF16 loads -> uint32_t FP8 (1x128B sector!) or uint2 BF16 stores!
// ============================================================================
template <typename DType>
__device__ __forceinline__ void g4_store4_qkv(DType* dst, float f0, float f1, float f2, float f3) {
    if constexpr (sizeof(DType) == 2) {
        uint2 pk;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&pk);
        b2[0] = __floats2bfloat162_rn(f0, f1);
        b2[1] = __floats2bfloat162_rn(f2, f3);
        *reinterpret_cast<uint2*>(dst) = pk;
    } else {
        uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
        uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

// Exact NVFP4 (16-elem block, E4M3 scale, E2M1 payload) fake-quantization across 4 consecutive threads
// (each thread holds 4 contiguous floats -> 4 threads x 4 floats = exact 16-elem block via 2 warp shuffles!)
__device__ __forceinline__ void g4_fake_nvfp4_blk16(float x[4]) {
    constexpr float kKvGs = 0.03125f; // covers up to 6*448/32 = 84.0 (V amax=14.4, K amax=1.1 -> 5.8x headroom)
    float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    if (am <= 1e-30f) {
        x[0] = x[1] = x[2] = x[3] = 0.0f;
        return;
    }
    __nv_fp8_e4m3 sf8(fminf(am * __frcp_rn(6.0f * kKvGs), 448.0f));
    if (sf8.__x == 0) sf8.__x = 1;
    const float eff_sc  = static_cast<float>(sf8) * kKvGs;
    const float inv_eff = __frcp_rn(eff_sc);
    uint8_t p01 = __nv_cvt_float2_to_fp4x2(make_float2(x[0] * inv_eff, x[1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    uint8_t p23 = __nv_cvt_float2_to_fp4x2(make_float2(x[2] * inv_eff, x[3] * inv_eff), __NV_E2M1, cudaRoundNearest);
    float2 d01 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(p01, __NV_E2M1)));
    float2 d23 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(p23, __NV_E2M1)));
    x[0] = d01.x * eff_sc;
    x[1] = d01.y * eff_sc;
    x[2] = d23.x * eff_sc;
    x[3] = d23.y * eff_sc;
}

template <typename DTypeKV, typename DTypeQ = __nv_bfloat16>
__global__ void k_qkv_norm_rope_kvwrite_t(
    const __nv_bfloat16* __restrict__ qkv_in,   // [T_sub, (HQ + 2*HKV)*D] if !kv_shared else [T_sub, HQ*D]
    const __nv_bfloat16* __restrict__ q_norm_w, // [D]
    const __nv_bfloat16* __restrict__ k_norm_w, // [D] (unused if kv_shared)
    const __nv_bfloat16* __restrict__ cos_tab,  // [max_seq, D/2]
    const __nv_bfloat16* __restrict__ sin_tab,  // [max_seq, D/2]
    const int32_t* __restrict__ tok_pos,        // [T_total]
    const int32_t* __restrict__ tok_page_id,    // [T_total] (can be -1 for dummy)
    const int32_t* __restrict__ tok_page_off,   // [T_total]
    DTypeQ* __restrict__ q_out,                 // [T_total, HQ, D]
    DTypeKV* __restrict__ k_cache,              // [num_pages, page_size, HKV, D] (kNHD)
    DTypeKV* __restrict__ v_cache,              // [num_pages, page_size, HKV, D] (kNHD)
    int T_sub,
    int HQ,
    int HKV,
    int D,
    int page_size,
    bool kv_shared,
    float eps,
    int row_off = 0,
    int kv_fake_fp4 = 0  // 0=off, 1=NVFP4 V only, 2=NVFP4 K+V
) {
    const int t = blockIdx.x;
    const int h_idx = blockIdx.y;
    if (t >= T_sub) return;
    const int t_glob = row_off + t;

    const int half_d = D >> 1;
    const int j4 = threadIdx.x << 2; // 0, 4, ..., half_d - 4
    const int stride_in = (kv_shared ? HQ : (HQ + 2 * HKV)) * D;
    const __nv_bfloat16* src = qkv_in + static_cast<size_t>(t) * stride_in + static_cast<size_t>(h_idx) * D;

    uint2 pk0 = *reinterpret_cast<const uint2*>(src + j4);
    uint2 pk1 = *reinterpret_cast<const uint2*>(src + half_d + j4);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&pk0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&pk1);

    float2 fv0_a = __bfloat1622float2(b0[0]), fv0_b = __bfloat1622float2(b0[1]);
    float2 fv1_a = __bfloat1622float2(b1[0]), fv1_b = __bfloat1622float2(b1[1]);
    float v0[4] = {fv0_a.x, fv0_a.y, fv0_b.x, fv0_b.y};
    float v1[4] = {fv1_a.x, fv1_a.y, fv1_b.x, fv1_b.y};

    float ss = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
             + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3];
    ss = warp_reduce_sum(ss);

    float inv_rms;
    if (blockDim.x == 32) {
        // D=256 (35 of 42 layers!): 1 exact warp -> ZERO shared memory, ZERO __syncthreads()!
        inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    } else {
        __shared__ float sm[2];
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(D)) + eps);
    }

    const bool is_q = (h_idx < HQ);
    const bool is_k = (!kv_shared && h_idx >= HQ && h_idx < HQ + HKV);
    const bool is_v = (!kv_shared && h_idx >= HQ + HKV);

    if (is_v) {
        const int pid = tok_page_id[t_glob];
        if (pid < 0) return;
        const int poff = tok_page_off[t_glob];
        const int hkv = h_idx - HQ - HKV;
        const size_t kv_off = ((static_cast<size_t>(pid) * page_size + poff) * HKV + hkv) * D;
        float ov0[4] = {v0[0]*inv_rms, v0[1]*inv_rms, v0[2]*inv_rms, v0[3]*inv_rms};
        float ov1[4] = {v1[0]*inv_rms, v1[1]*inv_rms, v1[2]*inv_rms, v1[3]*inv_rms};
        if (kv_fake_fp4 >= 1) {
            g4_fake_nvfp4_blk16(ov0);
            g4_fake_nvfp4_blk16(ov1);
        }
        g4_store4_qkv(v_cache + kv_off + j4,          ov0[0], ov0[1], ov0[2], ov0[3]);
        g4_store4_qkv(v_cache + kv_off + half_d + j4, ov1[0], ov1[1], ov1[2], ov1[3]);
        return;
    }

    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    uint2 wpk0 = *reinterpret_cast<const uint2*>(nw + j4);
    uint2 wpk1 = *reinterpret_cast<const uint2*>(nw + half_d + j4);
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&wpk0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&wpk1);
    float2 fw0_a = __bfloat1622float2(bw0[0]), fw0_b = __bfloat1622float2(bw0[1]);
    float2 fw1_a = __bfloat1622float2(bw1[0]), fw1_b = __bfloat1622float2(bw1[1]);
    float w0[4] = {fw0_a.x, fw0_a.y, fw0_b.x, fw0_b.y};
    float w1[4] = {fw1_a.x, fw1_a.y, fw1_b.x, fw1_b.y};

    const int pos = tok_pos[t_glob];
    uint2 cpk = *reinterpret_cast<const uint2*>(cos_tab + static_cast<size_t>(pos) * half_d + j4);
    uint2 spk = *reinterpret_cast<const uint2*>(sin_tab + static_cast<size_t>(pos) * half_d + j4);
    const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&cpk);
    const __nv_bfloat162* bs = reinterpret_cast<const __nv_bfloat162*>(&spk);
    float2 fc_a = __bfloat1622float2(bc[0]), fc_b = __bfloat1622float2(bc[1]);
    float2 fs_a = __bfloat1622float2(bs[0]), fs_b = __bfloat1622float2(bs[1]);
    float c[4] = {fc_a.x, fc_a.y, fc_b.x, fc_b.y};
    float s[4] = {fs_a.x, fs_a.y, fs_b.x, fs_b.y};

    float r0[4], r1[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float n0 = __bfloat162float(__float2bfloat16(v0[k] * inv_rms * w0[k]));
        float n1 = __bfloat162float(__float2bfloat16(v1[k] * inv_rms * w1[k]));
        r0[k] = n0 * c[k] - n1 * s[k];
        r1[k] = n1 * c[k] + n0 * s[k];
    }

    if (is_q) {
        DTypeQ* dst = q_out + (static_cast<size_t>(t_glob) * HQ + h_idx) * D;
        g4_store4_qkv(dst + j4,          r0[0], r0[1], r0[2], r0[3]);
        g4_store4_qkv(dst + half_d + j4, r1[0], r1[1], r1[2], r1[3]);
    } else if (is_k) {
        const int pid = tok_page_id[t_glob];
        if (pid < 0) return;
        const int poff = tok_page_off[t_glob];
        const int hkv = h_idx - HQ;
        const size_t kv_off = ((static_cast<size_t>(pid) * page_size + poff) * HKV + hkv) * D;
        if (kv_fake_fp4 >= 2) {
            g4_fake_nvfp4_blk16(r0);
            g4_fake_nvfp4_blk16(r1);
        }
        g4_store4_qkv(k_cache + kv_off + j4,          r0[0], r0[1], r0[2], r0[3]);
        g4_store4_qkv(k_cache + kv_off + half_d + j4, r1[0], r1[1], r1[2], r1[3]);
    }
}

// ============================================================================
// 5B. Stage 6B: Real Packed Per-Page Head-Major NVFP4 KV Writer (0.5625 B/elem!)
//     Page layout per (pid, hkv) [total 9*D bytes, 100% 128B-aligned!]:
//       [0 .. 16*(D/2)-1]        : E2M1 payload [16, D/2] (contiguous all 16 tokens!)
//       [16*(D/2) .. 9*D - 1]    : E4M3 scales  [16, D/16] (1 byte per 16 dims!)
// ============================================================================
__device__ __forceinline__ void g4_pack_store4_nvfp4_blk16(
    uint8_t* __restrict__ data_dst,
    uint8_t* __restrict__ sf_dst,
    const float x[4],
    int col4
) {
    float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    uint8_t sf_raw;
    float inv_eff;
    g4_nvfp4_scale_branchless(am, g4_rcp_approx(6.0f * kG4Nvfp4KvGs), kG4Nvfp4KvGs, sf_raw, inv_eff);
    *reinterpret_cast<uint16_t*>(data_dst + (col4 >> 1)) =
        g4_f32x4_to_fp4x4_u16(x[0] * inv_eff, x[1] * inv_eff, x[2] * inv_eff, x[3] * inv_eff);
    if ((threadIdx.x & 3) == 0) {
        sf_dst[col4 >> 4] = sf_raw;
    }
}

__global__ void k_qkv_norm_rope_kvwrite_nvfp4(
    const __nv_bfloat16* __restrict__ qkv_in,   // [T_sub, (HQ + 2*HKV)*D] if !kv_shared else [T_sub, HQ*D]
    const __nv_bfloat16* __restrict__ q_norm_w, // [D]
    const __nv_bfloat16* __restrict__ k_norm_w, // [D]
    const __nv_bfloat16* __restrict__ cos_tab,  // [max_seq, D/2]
    const __nv_bfloat16* __restrict__ sin_tab,  // [max_seq, D/2]
    const int32_t* __restrict__ tok_pos,        // [T_total]
    const int32_t* __restrict__ tok_page_id,    // [T_total]
    const int32_t* __restrict__ tok_page_off,   // [T_total]
    __nv_fp8_e4m3* __restrict__ q_out,          // [T_total, HQ, D]
    uint8_t* __restrict__ k_cache,              // [num_pages, HKV=2, 9*D] packed NVFP4
    uint8_t* __restrict__ v_cache,              // [num_pages, HKV=2, 9*D] packed NVFP4
    int T_sub,
    int HQ,
    int HKV,
    int D,
    bool kv_shared,
    float eps,
    int row_off = 0
) {
    const int t = blockIdx.x;
    const int h_idx = blockIdx.y;
    if (t >= T_sub) return;
    const int t_glob = row_off + t;

    const int half_d = D >> 1;
    const int j4 = threadIdx.x << 2;
    const int stride_in = (kv_shared ? HQ : (HQ + 2 * HKV)) * D;
    const __nv_bfloat16* src = qkv_in + static_cast<size_t>(t) * stride_in + static_cast<size_t>(h_idx) * D;

    uint2 pk0 = *reinterpret_cast<const uint2*>(src + j4);
    uint2 pk1 = *reinterpret_cast<const uint2*>(src + half_d + j4);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&pk0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&pk1);

    float2 fv0_a = __bfloat1622float2(b0[0]), fv0_b = __bfloat1622float2(b0[1]);
    float2 fv1_a = __bfloat1622float2(b1[0]), fv1_b = __bfloat1622float2(b1[1]);
    float v0[4] = {fv0_a.x, fv0_a.y, fv0_b.x, fv0_b.y};
    float v1[4] = {fv1_a.x, fv1_a.y, fv1_b.x, fv1_b.y};

    float ss = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
             + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3];
    ss = warp_reduce_sum(ss);

    float inv_rms;
    if (blockDim.x == 32) {
        inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(D)) + eps);
    } else {
        __shared__ float sm[2];
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(D)) + eps);
    }

    const bool is_q = (h_idx < HQ);
    const bool is_k = (!kv_shared && h_idx >= HQ && h_idx < HQ + HKV);
    const bool is_v = (!kv_shared && h_idx >= HQ + HKV);

    if (is_v) {
        const int pid = tok_page_id[t_glob];
        if (pid < 0) return;
        const int poff = tok_page_off[t_glob];
        const int hkv = h_idx - HQ - HKV;
        uint8_t* hb = v_cache + (static_cast<size_t>(pid) * HKV + hkv) * (9 * D);
        uint8_t* d_dst = hb + static_cast<size_t>(poff) * half_d;
        uint8_t* s_dst = hb + static_cast<size_t>(16 * half_d) + static_cast<size_t>(poff) * (D >> 4);
        float ov0[4] = {v0[0]*inv_rms, v0[1]*inv_rms, v0[2]*inv_rms, v0[3]*inv_rms};
        float ov1[4] = {v1[0]*inv_rms, v1[1]*inv_rms, v1[2]*inv_rms, v1[3]*inv_rms};
        g4_pack_store4_nvfp4_blk16(d_dst, s_dst, ov0, j4);
        g4_pack_store4_nvfp4_blk16(d_dst, s_dst, ov1, half_d + j4);
        return;
    }

    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    uint2 wpk0 = *reinterpret_cast<const uint2*>(nw + j4);
    uint2 wpk1 = *reinterpret_cast<const uint2*>(nw + half_d + j4);
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&wpk0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&wpk1);
    float2 fw0_a = __bfloat1622float2(bw0[0]), fw0_b = __bfloat1622float2(bw0[1]);
    float2 fw1_a = __bfloat1622float2(bw1[0]), fw1_b = __bfloat1622float2(bw1[1]);
    float w0[4] = {fw0_a.x, fw0_a.y, fw0_b.x, fw0_b.y};
    float w1[4] = {fw1_a.x, fw1_a.y, fw1_b.x, fw1_b.y};

    const int pos = tok_pos[t_glob];
    uint2 cpk = *reinterpret_cast<const uint2*>(cos_tab + static_cast<size_t>(pos) * half_d + j4);
    uint2 spk = *reinterpret_cast<const uint2*>(sin_tab + static_cast<size_t>(pos) * half_d + j4);
    const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&cpk);
    const __nv_bfloat162* bs = reinterpret_cast<const __nv_bfloat162*>(&spk);
    float2 fc_a = __bfloat1622float2(bc[0]), fc_b = __bfloat1622float2(bc[1]);
    float2 fs_a = __bfloat1622float2(bs[0]), fs_b = __bfloat1622float2(bs[1]);
    float c[4] = {fc_a.x, fc_a.y, fc_b.x, fc_b.y};
    float s[4] = {fs_a.x, fs_a.y, fs_b.x, fs_b.y};

    float r0[4], r1[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float n0 = __bfloat162float(__float2bfloat16(v0[k] * inv_rms * w0[k]));
        float n1 = __bfloat162float(__float2bfloat16(v1[k] * inv_rms * w1[k]));
        r0[k] = n0 * c[k] - n1 * s[k];
        r1[k] = n1 * c[k] + n0 * s[k];
    }

    if (is_q) {
        __nv_fp8_e4m3* dst = q_out + (static_cast<size_t>(t_glob) * HQ + h_idx) * D;
        g4_store4_qkv(dst + j4,          r0[0], r0[1], r0[2], r0[3]);
        g4_store4_qkv(dst + half_d + j4, r1[0], r1[1], r1[2], r1[3]);
    } else if (is_k) {
        const int pid = tok_page_id[t_glob];
        if (pid < 0) return;
        const int poff = tok_page_off[t_glob];
        const int hkv = h_idx - HQ;
        uint8_t* hb = k_cache + (static_cast<size_t>(pid) * HKV + hkv) * (9 * D);
        uint8_t* d_dst = hb + static_cast<size_t>(poff) * half_d;
        uint8_t* s_dst = hb + static_cast<size_t>(16 * half_d) + static_cast<size_t>(poff) * (D >> 4);
        g4_pack_store4_nvfp4_blk16(d_dst, s_dst, r0, j4);
        g4_pack_store4_nvfp4_blk16(d_dst, s_dst, r1, half_d + j4);
    }
}

// ============================================================================
// 6. Bare BF16 GEGLU, PLE Gate Mul, Layer Scalar & Gather (for BF16 mode=0)
// ============================================================================
__global__ void k_geglu(
    const __nv_bfloat16* __restrict__ in_gu,
    __nv_bfloat16* __restrict__ out,
    int T,
    int I
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(T) * I;
    if (idx >= tot) return;
    const int t = static_cast<int>(idx / I);
    const int c = static_cast<int>(idx - static_cast<size_t>(t) * I);
    const size_t row = static_cast<size_t>(t) * (2 * I);
    float g = __bfloat162float(in_gu[row + c]);
    float u = __bfloat162float(in_gu[row + I + c]);
    __nv_bfloat16 ag = __float2bfloat16(gelu_pytorch_tanh_f32(g));
    out[idx] = __hmul(ag, __float2bfloat16(u));
}

__global__ void k_ple_gate_act_mul(
    const __nv_bfloat16* gate_in,
    const __nv_bfloat16* __restrict__ ple_in,
    __nv_bfloat16* out,
    int T,
    int ple_dim
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(T) * ple_dim;
    if (idx >= tot) return;
    float g = __bfloat162float(gate_in[idx]);
    __nv_bfloat16 ag = __float2bfloat16(gelu_pytorch_tanh_f32(g));
    out[idx] = __hmul(ag, ple_in[idx]);
}

__global__ void k_mul_scalar(
    __nv_bfloat16* __restrict__ x,
    size_t n,
    __nv_bfloat16 scalar_bf16
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = __hmul(x[idx], scalar_bf16);
    }
}

__global__ void k_gather_rows(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    int B,
    int H
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int r = row_indices[b];
    const __nv_bfloat16* s = src + static_cast<size_t>(r) * H;
    __nv_bfloat16* d = dst + static_cast<size_t>(b) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) d[i] = s[i];
}

// ============================================================================
// 7. Chunked LM Head Softcap + Running Argmax (+ Optional Full FP32 Debug Dump)
// ============================================================================
__global__ void k_init_argmax(float* best_val, int32_t* best_id, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        best_val[b] = -1e30f;
        best_id[b] = 0;
    }
}

__global__ void k_chunk_softcap_argmax(
    const __nv_bfloat16* __restrict__ chunk_logits,
    float* __restrict__ best_val,
    int32_t* __restrict__ best_id,
    float* __restrict__ opt_debug_full_logits,
    int B,
    int chunk_v,
    int v_offset,
    int total_vocab,
    float softcap
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* row = chunk_logits + static_cast<size_t>(b) * chunk_v;
    float* dbg_row = opt_debug_full_logits
        ? (opt_debug_full_logits + static_cast<size_t>(b) * total_vocab + v_offset) : nullptr;

    float lmax = -1e30f;
    int lid = v_offset;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool need_softcap = (dbg_row != nullptr && softcap > 0.0f);

    if (!need_softcap && (chunk_v & 7) == 0) {
        const int v8 = chunk_v >> 3;
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        for (int i = threadIdx.x; i < v8; i += blockDim.x) {
            uint4 pack = r4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
            const int base = v_offset + (i << 3);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b2[k]);
                if (f.x > lmax || (f.x == lmax && (base + 2 * k) < lid)) { lmax = f.x; lid = base + 2 * k; }
                if (f.y > lmax || (f.y == lmax && (base + 2 * k + 1) < lid)) { lmax = f.y; lid = base + 2 * k + 1; }
            }
        }
    } else {
        for (int i = threadIdx.x; i < chunk_v; i += blockDim.x) {
            float v = __bfloat162float(row[i]);
            if (need_softcap) {
                v = softcap * tanhf(v * inv_cap);
                dbg_row[i] = v;
            }
            if (v > lmax || (v == lmax && (v_offset + i) < lid)) {
                lmax = v;
                lid = v_offset + i;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        int   oi = __shfl_xor_sync(0xffffffffu, lid, off);
        if (ov > lmax || (ov == lmax && oi < lid)) { lmax = ov; lid = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int   sm_i[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { sm_v[warp] = lmax; sm_i[warp] = lid; }
    __syncthreads();

    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float fv = (lane < nwarps) ? sm_v[lane] : -1e30f;
        int   fi = (lane < nwarps) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, fv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) {
            if (fv > best_val[b] || (fv == best_val[b] && fi < best_id[b])) {
                best_val[b] = fv;
                best_id[b] = fi;
            }
        }
    }
}

} // namespace gemma4
