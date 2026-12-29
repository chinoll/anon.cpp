#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cmath>

namespace hymt {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_clamped(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(x);
    return *reinterpret_cast<const uint8_t*>(&q);
}

// ============================================================================
// SM120 MXFP8 (VEC32_UE8M0) & NVFP4 (VEC16_UE4M3) 128x4 Swizzled Scale Helpers
// ============================================================================
static constexpr float kNvfp4ActGs = 0.125f; // covers blk_amax in [0.0015, 336.0] with zero amax pass!

inline __host__ __device__ int64_t hy_sf_offset_128x4(int row, int k_blk, int num_k_blks) {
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

inline constexpr size_t hy_sf_swizzled_bytes(int rows, int K, int blk_sz) {
    size_t rp = (static_cast<size_t>(rows) + 127) & ~static_cast<size_t>(127);
    size_t kp = (static_cast<size_t>(K / blk_sz) + 3) & ~static_cast<size_t>(3);
    return rp * kp;
}

// 1 thread owns 16 contiguous floats (tid * 16 .. tid * 16 + 15)!
//   QMode == 1 (MXFP8): 2 adjacent threads (tid & 1) form 1 exact 32-elem block (ONLY 1 shuffle!)
//   QMode == 2 (NVFP4): 1 thread forms 1 exact 16-elem block (ZERO shuffles!)
template <int QMode>
__device__ __forceinline__ void hy_quant16_store(
    const float v[16], int row, int tid16, int K,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf
) {
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
    if constexpr (QMode == 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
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
                make_float2(v[2 * j] * inv_sc, v[2 * j + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(row) * K)[tid16] = out16;
        if ((tid16 & 1) == 0) {
            dst_sf[hy_sf_offset_128x4(row, tid16 >> 1, K >> 5)] = static_cast<uint8_t>(exp_bits);
        }
    } else {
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
        uint2 out8;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&out8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pb[j] = __nv_cvt_float2_to_fp4x2(
                make_float2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
        }
        reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * (K >> 1))[tid16] = out8;
        dst_sf[hy_sf_offset_128x4(row, tid16, K >> 4)] = sf_raw;
    }
}

// Fused RMSNorm(2048) -> Direct MXFP8 (QMode=1) or NVFP4 (QMode=2)!
// Grid: M, Block: 128 (16 contiguous elems/thread -> ZERO shuffles for NVFP4, 1 shuffle for MXFP8!)
template <int QMode>
__global__ void rmsnorm_2048_to_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float eps,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);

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
    __shared__ float smem_ss[4];
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    float inv_rms = rsqrtf((smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3]) * (1.0f / 2048.0f) + eps);

    uint4 vw0 = w4[tid * 2 + 0], vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);
    float fy[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        fy[i * 2 + 0]     = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 0] * inv_rms)) * fw0.x;
        fy[i * 2 + 1]     = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 1] * inv_rms)) * fw0.y;
        fy[8 + i * 2 + 0] = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 0] * inv_rms)) * fw1.x;
        fy[8 + i * 2 + 1] = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 1] * inv_rms)) * fw1.y;
    }
    hy_quant16_store<QMode>(fy, row, tid, 2048, out_q, out_sf);
}

// Fused Final RMSNorm(2048) -> Direct MXFP8 / NVFP4 (with optional gather_rows!)
template <int QMode>
__global__ void final_rmsnorm_2048_to_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    const int32_t* __restrict__ gather_rows,
    float eps,
    int M
) {
    const int out_row = blockIdx.x;
    if (out_row >= M) return;
    const int src_row = gather_rows ? gather_rows[out_row] : out_row;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(src_row) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);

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
    __shared__ float smem_ss[4];
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    float inv_rms = rsqrtf((smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3]) * (1.0f / 2048.0f) + eps);

    uint4 vw0 = w4[tid * 2 + 0], vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);
    float fy[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        fy[i * 2 + 0]     = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 0] * inv_rms)) * fw0.x;
        fy[i * 2 + 1]     = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 1] * inv_rms)) * fw0.y;
        fy[8 + i * 2 + 0] = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 0] * inv_rms)) * fw1.x;
        fy[8 + i * 2 + 1] = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 1] * inv_rms)) * fw1.y;
    }
    hy_quant16_store<QMode>(fy, out_row, tid, 2048, out_q, out_sf);
}

// Vectorized BF16 [M, 2048] -> MXFP8 / NVFP4 (Grid: M, Block: 128)
template <int QMode>
__global__ void bf16_to_quant_2048_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const uint4* s4 = reinterpret_cast<const uint4*>(in_bf16 + static_cast<int64_t>(row) * 2048);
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
    hy_quant16_store<QMode>(fv, row, tid, 2048, out_q, out_sf);
}

// Fused SiLU(gate) * (up * ratio_up) -> Direct MXFP8 / NVFP4 (Grid: M, Block: 384 -> 384*16=6144 exact!)
template <int QMode>
__global__ void fused_silu_mul_to_quant_6144_kernel(
    const __nv_bfloat16* __restrict__ gu,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float ratio_up,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..383
    const uint4* g4 = reinterpret_cast<const uint4*>(gu + static_cast<int64_t>(row) * 12288);
    const uint4* u4 = reinterpret_cast<const uint4*>(gu + static_cast<int64_t>(row) * 12288 + 6144);
    uint4 vg0 = g4[tid * 2 + 0], vg1 = g4[tid * 2 + 1];
    uint4 vu0 = u4[tid * 2 + 0], vu1 = u4[tid * 2 + 1];
    const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&vg0);
    const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&vg1);
    const __nv_bfloat162* bu0 = reinterpret_cast<const __nv_bfloat162*>(&vu0);
    const __nv_bfloat162* bu1 = reinterpret_cast<const __nv_bfloat162*>(&vu1);
    float fv[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg0 = __bfloat1622float2(bg0[i]), fu0 = __bfloat1622float2(bu0[i]);
        float2 fg1 = __bfloat1622float2(bg1[i]), fu1 = __bfloat1622float2(bu1[i]);
        fv[i * 2 + 0]     = (fg0.x / (1.0f + __expf(-fg0.x))) * (fu0.x * ratio_up);
        fv[i * 2 + 1]     = (fg0.y / (1.0f + __expf(-fg0.y))) * (fu0.y * ratio_up);
        fv[8 + i * 2 + 0] = (fg1.x / (1.0f + __expf(-fg1.x))) * (fu1.x * ratio_up);
        fv[8 + i * 2 + 1] = (fg1.y / (1.0f + __expf(-fg1.y))) * (fu1.y * ratio_up);
    }
    hy_quant16_store<QMode>(fv, row, tid, 6144, out_q, out_sf);
}

// Offline/Load-time GPU weight converters (BF16 -> MXFP8 / NVFP4, FP8 -> NVFP4)
__global__ void hy_quant_bf16_mxfp8_swz_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf, int N, int K
) {
    int num_kb = K >> 5;
    size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= static_cast<size_t>(N) * num_kb) return;
    int row = static_cast<int>(blk / num_kb);
    int kb  = static_cast<int>(blk - static_cast<size_t>(row) * num_kb);
    const __nv_bfloat16* s = src + static_cast<size_t>(row) * K + kb * 32;
    float v[32], am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) { v[j] = __bfloat162float(s[j]); am = fmaxf(am, fabsf(v[j])); }
    uint32_t exp_bits = 127; float inv_sc = 1.0f;
    if (am > 1e-30f) {
        uint32_t u = __float_as_uint(am * (1.0f / 448.0f));
        exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
        if (exp_bits < 1) exp_bits = 1;
        if (exp_bits > 253) exp_bits = 253;
        inv_sc = __uint_as_float((254u - exp_bits) << 23);
    }
    dst_sf[hy_sf_offset_128x4(row, kb, num_kb)] = static_cast<uint8_t>(exp_bits);
    __nv_fp8_e4m3* d = reinterpret_cast<__nv_fp8_e4m3*>(dst_q + static_cast<size_t>(row) * K + kb * 32);
    #pragma unroll
    for (int j = 0; j < 32; ++j) d[j] = __nv_fp8_e4m3(v[j] * inv_sc);
}

__global__ void hy_bf16_amax_kernel(const __nv_bfloat16* __restrict__ w, size_t n, uint32_t* __restrict__ out_u32) {
    float am = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        am = fmaxf(am, fabsf(__bfloat162float(w[i])));
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) atomicMax(out_u32, __float_as_uint(am));
    }
}

__global__ void hy_fp8_amax_3slice_kernel(
    const __nv_fp8_e4m3* __restrict__ w, int N, int K,
    int r1, int r2, float s0, float s1, float s2, uint32_t* __restrict__ out_u32
) {
    size_t tot = static_cast<size_t>(N) * K;
    float am = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        int row = static_cast<int>(i / K);
        float sc = (row < r1) ? s0 : ((row < r2) ? s1 : s2);
        am = fmaxf(am, fabsf(static_cast<float>(w[i]) * sc));
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) atomicMax(out_u32, __float_as_uint(am));
    }
}

__global__ void hy_quant_bf16_nvfp4_swz_kernel(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf,
    float gs, int N, int K
) {
    int num_kb = K >> 4;
    size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= static_cast<size_t>(N) * num_kb) return;
    int row = static_cast<int>(blk / num_kb);
    int kb  = static_cast<int>(blk - static_cast<size_t>(row) * num_kb);
    const __nv_bfloat16* s = src + static_cast<size_t>(row) * K + kb * 16;
    float v[16], am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) { v[j] = __bfloat162float(s[j]); am = fmaxf(am, fabsf(v[j])); }
    uint8_t sf_raw = 0; float inv_eff = 0.0f;
    if (am > 1e-30f && gs > 1e-30f) {
        __nv_fp8_e4m3 sf8(fminf(am / (6.0f * gs), 448.0f));
        sf_raw = sf8.__x; if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        inv_eff = 1.0f / (static_cast<float>(sf8) * gs);
    }
    dst_sf[hy_sf_offset_128x4(row, kb, num_kb)] = sf_raw;
    uint8_t* d = dst_q + static_cast<size_t>(row) * (K >> 1) + kb * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = __nv_cvt_float2_to_fp4x2(make_float2(v[2*j] * inv_eff, v[2*j+1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

__global__ void hy_quant_fp8_nvfp4_swz_3slice_kernel(
    const __nv_fp8_e4m3* __restrict__ src, uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf,
    int N, int K, int r1, int r2, float s0, float s1, float s2, float gs
) {
    int num_kb = K >> 4;
    size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= static_cast<size_t>(N) * num_kb) return;
    int row = static_cast<int>(blk / num_kb);
    int kb  = static_cast<int>(blk - static_cast<size_t>(row) * num_kb);
    float sc = (row < r1) ? s0 : ((row < r2) ? s1 : s2);
    const __nv_fp8_e4m3* s = src + static_cast<size_t>(row) * K + kb * 16;
    float v[16], am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) { v[j] = static_cast<float>(s[j]) * sc; am = fmaxf(am, fabsf(v[j])); }
    uint8_t sf_raw = 0; float inv_eff = 0.0f;
    if (am > 1e-30f && gs > 1e-30f) {
        __nv_fp8_e4m3 sf8(fminf(am / (6.0f * gs), 448.0f));
        sf_raw = sf8.__x; if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        inv_eff = 1.0f / (static_cast<float>(sf8) * gs);
    }
    dst_sf[hy_sf_offset_128x4(row, kb, num_kb)] = sf_raw;
    uint8_t* d = dst_q + static_cast<size_t>(row) * (K >> 1) + kb * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = __nv_cvt_float2_to_fp4x2(make_float2(v[2*j] * inv_eff, v[2*j+1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

// ============================================================================
// 1. Embedding Lookup: out[M, 2048] BF16 = embed[token_ids[m], :]
//    1 CTA (256 threads) per token -> 256 * 8 = 2048 BF16s (100% coalesced uint4)
// ============================================================================
__global__ void embedding_lookup_2048_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int64_t tok = static_cast<int64_t>(token_ids[row]);
    const uint4* src = reinterpret_cast<const uint4*>(embed + tok * 2048);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * 2048);
    dst[tid] = src[tid];
}

// ============================================================================
// 2. Fused RMSNorm(2048) -> Static-Scale FP8 E4M3 Quant (ZERO BF16 norm HBM!)
//    1 CTA (128 threads = 4 warps) per token; each thread holds 16 elements (2 x uint4)
// ============================================================================
__global__ void rmsnorm_2048_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float inv_input_scale,
    float eps,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 0..127 -> 2 x uint4 = 16 elems -> 128*16 = 2048
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);

    uint4 vx0 = x4[tid * 2 + 0];
    uint4 vx1 = x4[tid * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);

    float fx[16];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bx0[i]);
        float2 f1 = __bfloat1622float2(bx1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }

    ss = warp_reduce_sum(ss);
    __shared__ float smem_ss[4];
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    float total_ss = smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3];
    float inv_rms = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);

    uint4 vw0 = w4[tid * 2 + 0];
    uint4 vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);

    uint8_t qbytes[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        // Exact match to PyTorch: (xf * inv_rms).to(bf16) * weight -> fp8
        float y0 = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 0] * inv_rms)) * fw0.x;
        float y1 = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 1] * inv_rms)) * fw0.y;
        float y2 = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 0] * inv_rms)) * fw1.x;
        float y3 = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 1] * inv_rms)) * fw1.y;
        qbytes[i * 2 + 0]     = f32_to_fp8_e4m3_clamped(y0 * inv_input_scale);
        qbytes[i * 2 + 1]     = f32_to_fp8_e4m3_clamped(y1 * inv_input_scale);
        qbytes[8 + i * 2 + 0] = f32_to_fp8_e4m3_clamped(y2 * inv_input_scale);
        qbytes[8 + i * 2 + 1] = f32_to_fp8_e4m3_clamped(y3 * inv_input_scale);
    }

    uint4 vout;
    memcpy(&vout, qbytes, 16);
    reinterpret_cast<uint4*>(out_fp8 + static_cast<int64_t>(row) * 2048)[tid] = vout;
}

// ============================================================================
// 3. Final RMSNorm(2048) -> BF16 (exact lm_head) OR Static/Dynamic FP8
// ============================================================================
__global__ void final_rmsnorm_2048_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ gather_rows, // nullptr -> identity 0..M-1
    float eps,
    int M
) {
    const int out_row = blockIdx.x;
    if (out_row >= M) return;
    const int src_row = gather_rows ? gather_rows[out_row] : out_row;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(src_row) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);

    uint4 vx0 = x4[tid * 2 + 0];
    uint4 vx1 = x4[tid * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);

    float fx[16];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bx0[i]);
        float2 f1 = __bfloat1622float2(bx1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }

    ss = warp_reduce_sum(ss);
    __shared__ float smem_ss[4];
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    float inv_rms = rsqrtf((smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3]) * (1.0f / 2048.0f) + eps);

    uint4 vw0 = w4[tid * 2 + 0];
    uint4 vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);

    uint4 vo0, vo1;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&vo0);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&vo1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        bo0[i] = __floats2bfloat162_rn(
            __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 0] * inv_rms)) * fw0.x,
            __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 1] * inv_rms)) * fw0.y);
        bo1[i] = __floats2bfloat162_rn(
            __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 0] * inv_rms)) * fw1.x,
            __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 1] * inv_rms)) * fw1.y);
    }

    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(out_row) * 2048);
    dst[tid * 2 + 0] = vo0;
    dst[tid * 2 + 1] = vo1;
}

// ============================================================================
// 3b. Fused Final RMSNorm(2048) -> Exact Per-Row Dynamic FP8 E4M3!
//     For greedy argmax, dividing each row by its own positive amax/448 is 100%
//     scale-invariant (NEVER changes argmax) and uses 100% of FP8 E4M3 dynamic range!
// ============================================================================
__global__ void final_rmsnorm_2048_dyn_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ row_scales,          // optional [M] (nullptr if argmax-only!)
    const int32_t* __restrict__ gather_rows, // nullptr -> identity 0..M-1
    float eps,
    int M
) {
    const int out_row = blockIdx.x;
    if (out_row >= M) return;
    const int src_row = gather_rows ? gather_rows[out_row] : out_row;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(src_row) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);

    uint4 vx0 = x4[tid * 2 + 0];
    uint4 vx1 = x4[tid * 2 + 1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&vx0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&vx1);

    float fx[16];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(bx0[i]);
        float2 f1 = __bfloat1622float2(bx1[i]);
        fx[i * 2 + 0] = f0.x; fx[i * 2 + 1] = f0.y;
        fx[8 + i * 2 + 0] = f1.x; fx[8 + i * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }

    ss = warp_reduce_sum(ss);
    __shared__ float smem_ss[4];
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    float inv_rms = rsqrtf((smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3]) * (1.0f / 2048.0f) + eps);

    uint4 vw0 = w4[tid * 2 + 0];
    uint4 vw1 = w4[tid * 2 + 1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&vw0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&vw1);

    float fy[16];
    float amax = 1e-6f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        fy[i * 2 + 0]     = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 0] * inv_rms)) * fw0.x;
        fy[i * 2 + 1]     = __bfloat162float(__float2bfloat16_rn(fx[i * 2 + 1] * inv_rms)) * fw0.y;
        fy[8 + i * 2 + 0] = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 0] * inv_rms)) * fw1.x;
        fy[8 + i * 2 + 1] = __bfloat162float(__float2bfloat16_rn(fx[8 + i * 2 + 1] * inv_rms)) * fw1.y;
        amax = fmaxf(amax, fmaxf(fabsf(fy[i * 2 + 0]), fabsf(fy[i * 2 + 1])));
        amax = fmaxf(amax, fmaxf(fabsf(fy[8 + i * 2 + 0]), fabsf(fy[8 + i * 2 + 1])));
    }
    __shared__ float smem_amax[4];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) smem_amax[warp] = amax;
    __syncthreads();
    float row_amax = fmaxf(fmaxf(smem_amax[0], smem_amax[1]), fmaxf(smem_amax[2], smem_amax[3]));
    float inv_s = 448.0f / row_amax;
    if (tid == 0 && row_scales) row_scales[out_row] = row_amax * (1.0f / 448.0f);

    uint8_t qbytes[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) qbytes[i] = f32_to_fp8_e4m3_clamped(fy[i] * inv_s);
    uint4 vout;
    memcpy(&vout, qbytes, 16);
    reinterpret_cast<uint4*>(out_fp8 + static_cast<int64_t>(out_row) * 2048)[tid] = vout;
}

// ============================================================================
// 4. Fused QKV Scale + DynamicNTKAlpha NeoX RoPE + QK-RMSNorm + Paged FP8 KV Write!
//    Replaces 6 separate SGLang kernels + .contiguous() copies with 1 register-only kernel!
//    Input: qkv[M, 3072] BF16 (Q:[0..2047] scaled by 1.0, K:[2048..2559] by ratio_k, V:[2560..3071] by ratio_v)
//    Output:
//      q_out[M, 16, 128] BF16
//      k_cache / v_cache (NHD [num_pages, PAGE_SIZE=16, 4, 128] FP8 E4M3) at (kv_page_ids[t], kv_page_offs[t])
//    1 CTA (256 threads = 8 warps) per token:
//      - Pass 1 (warps 0..7): Q heads 0..7 -> RoPE + query_layernorm -> q_out
//      - Pass 2 (warps 0..7): Q heads 8..15 -> RoPE + query_layernorm -> q_out
//      - Pass 3 (warps 0..3): K heads 0..3 -> *ratio_k -> RoPE + key_layernorm -> FP8 k_cache
//               (warps 4..7): V heads 0..3 -> *ratio_v -> FP8 v_cache
// ============================================================================
template <bool QIsFp8 = false>
__global__ void fused_qkv_rope_qknorm_kvwrite_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, 3072]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [128]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128]
    const float* __restrict__ cos_table,         // [max_pos, 64]
    const float* __restrict__ sin_table,         // [max_pos, 64]
    const int32_t* __restrict__ pos_ids,         // [M]
    const int32_t* __restrict__ kv_page_ids,     // [M] (<0 => skip KV write, e.g. padded slot)
    const int32_t* __restrict__ kv_page_offs,    // [M] (0..PAGE_SIZE-1)
    __nv_bfloat16* __restrict__ q_out,           // [M, 16, 128] BF16 (or FP8 when QIsFp8=true!)
    __nv_fp8_e4m3* __restrict__ k_cache,         // [num_pages, PAGE_SIZE, 4, 128]
    __nv_fp8_e4m3* __restrict__ v_cache,         // [num_pages, PAGE_SIZE, 4, 128]
    float ratio_k,
    float ratio_v,
    float eps,
    int page_size,
    int M
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    const int d0 = lane * 2;        // 0, 2, ..., 62 (coalesced 32-bit bf16x2!)
    const int d1 = d0 + 1;          // 1, 3, ..., 63
    const int d2 = d0 + 64;         // 64, 66, ..., 126

    const int pos = pos_ids[t];
    const float c0 = cos_table[pos * 64 + d0];
    const float s0 = sin_table[pos * 64 + d0];
    const float c1 = cos_table[pos * 64 + d1];
    const float s1 = sin_table[pos * 64 + d1];

    const __nv_bfloat16* row_qkv = qkv + static_cast<int64_t>(t) * 3072;
    __nv_bfloat16* row_qout = q_out + static_cast<int64_t>(t) * 2048;
    __nv_fp8_e4m3* row_qfp8 = reinterpret_cast<__nv_fp8_e4m3*>(q_out) + static_cast<int64_t>(t) * 2048;

    const float2 qw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d0));
    const float2 qw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d2));

    // Pass 1 & 2: 16 Q heads (coalesced bf16x2 or fp8x2!)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int h = pass * 8 + warp;
        const __nv_bfloat16* src = row_qkv + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));

        float r0 = __bfloat162float(__float2bfloat16_rn(x01.x * c0 - x23.x * s0));
        float r2 = __bfloat162float(__float2bfloat16_rn(x23.x * c0 + x01.x * s0));
        float r1 = __bfloat162float(__float2bfloat16_rn(x01.y * c1 - x23.y * s1));
        float r3 = __bfloat162float(__float2bfloat16_rn(x23.y * c1 + x01.y * s1));

        float ss = warp_reduce_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        float qv0 = __bfloat162float(__float2bfloat16_rn(r0 * inv)) * qw01.x;
        float qv1 = __bfloat162float(__float2bfloat16_rn(r1 * inv)) * qw01.y;
        float qv2 = __bfloat162float(__float2bfloat16_rn(r2 * inv)) * qw23.x;
        float qv3 = __bfloat162float(__float2bfloat16_rn(r3 * inv)) * qw23.y;

        if constexpr (QIsFp8) {
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(row_qfp8 + h * 128);
            dst16[lane]      = __nv_cvt_float2_to_fp8x2(make_float2(qv0, qv1), __NV_SATFINITE, __NV_E4M3);
            dst16[lane + 32] = __nv_cvt_float2_to_fp8x2(make_float2(qv2, qv3), __NV_SATFINITE, __NV_E4M3);
        } else {
            __nv_bfloat16* dst = row_qout + h * 128;
            *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(qv0, qv1);
            *reinterpret_cast<__nv_bfloat162*>(dst + d2) = __floats2bfloat162_rn(qv2, qv3);
        }
    }

    // Pass 3: K heads (warps 0..3) and V heads (warps 4..7) -> vectorized fp8x2 Paged KV Write!
    const int pid = kv_page_ids[t];
    if (pid < 0) return;
    const int poff = kv_page_offs[t];
    const int64_t kv_tok_base = (static_cast<int64_t>(pid) * page_size + poff) * (4 * 128);

    if (warp < 4) {
        const int h = warp;
        const __nv_bfloat16* src = row_qkv + 2048 + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
        x01.x *= ratio_k; x01.y *= ratio_k;
        x23.x *= ratio_k; x23.y *= ratio_k;

        float r0 = __bfloat162float(__float2bfloat16_rn(x01.x * c0 - x23.x * s0));
        float r2 = __bfloat162float(__float2bfloat16_rn(x23.x * c0 + x01.x * s0));
        float r1 = __bfloat162float(__float2bfloat16_rn(x01.y * c1 - x23.y * s1));
        float r3 = __bfloat162float(__float2bfloat16_rn(x23.y * c1 + x01.y * s1));

        float ss = warp_reduce_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        const float2 kw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d0));
        const float2 kw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d2));

        uint16_t* dst16 = reinterpret_cast<uint16_t*>(k_cache + kv_tok_base + h * 128);
        dst16[lane]      = __nv_cvt_float2_to_fp8x2(make_float2(
            __bfloat162float(__float2bfloat16_rn(r0 * inv)) * kw01.x,
            __bfloat162float(__float2bfloat16_rn(r1 * inv)) * kw01.y), __NV_SATFINITE, __NV_E4M3);
        dst16[lane + 32] = __nv_cvt_float2_to_fp8x2(make_float2(
            __bfloat162float(__float2bfloat16_rn(r2 * inv)) * kw23.x,
            __bfloat162float(__float2bfloat16_rn(r3 * inv)) * kw23.y), __NV_SATFINITE, __NV_E4M3);
    } else {
        const int h = warp - 4;
        const __nv_bfloat16* src = row_qkv + 2560 + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(v_cache + kv_tok_base + h * 128);
        dst16[lane]      = __nv_cvt_float2_to_fp8x2(make_float2(x01.x * ratio_v, x01.y * ratio_v), __NV_SATFINITE, __NV_E4M3);
        dst16[lane + 32] = __nv_cvt_float2_to_fp8x2(make_float2(x23.x * ratio_v, x23.y * ratio_v), __NV_SATFINITE, __NV_E4M3);
    }
}

// ============================================================================
// 4b. Fused QKV Scale + DynamicNTKAlpha NeoX RoPE + QK-RMSNorm + Paged NVFP4 KV Write!
//     Quantizes K & V per-16-element group to SM120 NVFP4 E2M1 (__nv_fp4x2_e2m1, 64B/head)
//     + UE4M3 block-16 scale factor (8B/head) = 72B/head vs 128B FP8 (-43.75% KV traffic!).
//     8-lane sub-warp mapping: g = lane>>3 (0..3), sub = lane&7 (0..7)
//       - (d0, d1) = (16*g + 2*sub, +1) in [0..63], partners (d2, d3) = (d0+64, d1+64) in [64..127]
//       - 4-way parallel 8-lane XOR reduction computes block-16 amax in 3 shuffles!
// ============================================================================
template <bool QIsFp8 = false>
__global__ void fused_qkv_rope_qknorm_kvwrite_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, 3072]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [128]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128]
    const float* __restrict__ cos_table,         // [max_pos, 64]
    const float* __restrict__ sin_table,         // [max_pos, 64]
    const int32_t* __restrict__ pos_ids,         // [M]
    const int32_t* __restrict__ kv_page_ids,     // [M] (<0 => skip KV write)
    const int32_t* __restrict__ kv_page_offs,    // [M]
    __nv_bfloat16* __restrict__ q_out,           // [M, 16, 128] BF16 (or FP8 when QIsFp8=true!)
    __nv_fp4x2_e2m1* __restrict__ k_cache,       // [num_pages, PAGE_SIZE, 4, 64]
    __nv_fp4x2_e2m1* __restrict__ v_cache,       // [num_pages, PAGE_SIZE, 4, 64]
    uint8_t* __restrict__ k_cache_sf,            // [num_pages, PAGE_SIZE, 4, 8] UE4M3
    uint8_t* __restrict__ v_cache_sf,            // [num_pages, PAGE_SIZE, 4, 8] UE4M3
    float ratio_k,
    float ratio_v,
    float eps,
    int page_size,
    int M
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    const int g   = lane >> 3;         // 0..3 (which 16-elem group in half-head)
    const int sub = lane & 7;          // 0..7 (which pair inside 16-elem group)
    const int d0  = g * 16 + sub * 2;  // 0, 2, ..., 62
    const int d1  = d0 + 1;            // 1, 3, ..., 63
    const int d2  = d0 + 64;           // 64, 66, ..., 126

    const int pos = pos_ids[t];
    const float c0 = cos_table[pos * 64 + d0];
    const float s0 = sin_table[pos * 64 + d0];
    const float c1 = cos_table[pos * 64 + d1];
    const float s1 = sin_table[pos * 64 + d1];

    const __nv_bfloat16* row_qkv = qkv + static_cast<int64_t>(t) * 3072;
    __nv_bfloat16* row_qout = q_out + static_cast<int64_t>(t) * 2048;
    __nv_fp8_e4m3* row_qfp8 = reinterpret_cast<__nv_fp8_e4m3*>(q_out) + static_cast<int64_t>(t) * 2048;

    const float2 qw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d0));
    const float2 qw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d2));

    // Pass 1 & 2: 16 Q heads (coalesced bf16x2 or fp8x2!)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int h = pass * 8 + warp;
        const __nv_bfloat16* src = row_qkv + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));

        float r0 = __bfloat162float(__float2bfloat16_rn(x01.x * c0 - x23.x * s0));
        float r2 = __bfloat162float(__float2bfloat16_rn(x23.x * c0 + x01.x * s0));
        float r1 = __bfloat162float(__float2bfloat16_rn(x01.y * c1 - x23.y * s1));
        float r3 = __bfloat162float(__float2bfloat16_rn(x23.y * c1 + x01.y * s1));

        float ss = warp_reduce_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        float qv0 = __bfloat162float(__float2bfloat16_rn(r0 * inv)) * qw01.x;
        float qv1 = __bfloat162float(__float2bfloat16_rn(r1 * inv)) * qw01.y;
        float qv2 = __bfloat162float(__float2bfloat16_rn(r2 * inv)) * qw23.x;
        float qv3 = __bfloat162float(__float2bfloat16_rn(r3 * inv)) * qw23.y;

        if constexpr (QIsFp8) {
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(row_qfp8 + h * 128);
            dst16[lane]      = __nv_cvt_float2_to_fp8x2(make_float2(qv0, qv1), __NV_SATFINITE, __NV_E4M3);
            dst16[lane + 32] = __nv_cvt_float2_to_fp8x2(make_float2(qv2, qv3), __NV_SATFINITE, __NV_E4M3);
        } else {
            __nv_bfloat16* dst = row_qout + h * 128;
            *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(qv0, qv1);
            *reinterpret_cast<__nv_bfloat162*>(dst + d2) = __floats2bfloat162_rn(qv2, qv3);
        }
    }

    // Pass 3: K (warps 0..3) & V (warps 4..7) -> Block-16 UE4M3 Scale + SM120 NVFP4 E2M1!
    const int pid = kv_page_ids[t];
    if (pid < 0) return;
    const int poff = kv_page_offs[t];
    const int64_t tok_slot = static_cast<int64_t>(pid) * page_size + poff;
    const int64_t kv_fp4_base = tok_slot * (4 * 64);
    const int64_t kv_sf_base  = tok_slot * (4 * 8);

    float y0, y1, y2, y3;
    uint8_t* dst_fp4;
    uint8_t* dst_sf;

    if (warp < 4) {
        const int h = warp;
        const __nv_bfloat16* src = row_qkv + 2048 + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
        x01.x *= ratio_k; x01.y *= ratio_k;
        x23.x *= ratio_k; x23.y *= ratio_k;

        float r0 = __bfloat162float(__float2bfloat16_rn(x01.x * c0 - x23.x * s0));
        float r2 = __bfloat162float(__float2bfloat16_rn(x23.x * c0 + x01.x * s0));
        float r1 = __bfloat162float(__float2bfloat16_rn(x01.y * c1 - x23.y * s1));
        float r3 = __bfloat162float(__float2bfloat16_rn(x23.y * c1 + x01.y * s1));

        float ss = warp_reduce_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

        const float2 kw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d0));
        const float2 kw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d2));

        y0 = __bfloat162float(__float2bfloat16_rn(r0 * inv)) * kw01.x;
        y1 = __bfloat162float(__float2bfloat16_rn(r1 * inv)) * kw01.y;
        y2 = __bfloat162float(__float2bfloat16_rn(r2 * inv)) * kw23.x;
        y3 = __bfloat162float(__float2bfloat16_rn(r3 * inv)) * kw23.y;

        dst_fp4 = reinterpret_cast<uint8_t*>(k_cache + kv_fp4_base + h * 64);
        dst_sf  = k_cache_sf + kv_sf_base + h * 8;
    } else {
        const int h = warp - 4;
        const __nv_bfloat16* src = row_qkv + 2560 + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
        y0 = x01.x * ratio_v;
        y1 = x01.y * ratio_v;
        y2 = x23.x * ratio_v;
        y3 = x23.y * ratio_v;

        dst_fp4 = reinterpret_cast<uint8_t*>(v_cache + kv_fp4_base + h * 64);
        dst_sf  = v_cache_sf + kv_sf_base + h * 8;
    }

    // 8-lane sub-warp block-16 amax reduction (4 parallel groups per warp, ZERO cross-group bleed!)
    float amax_lo = fmaxf(fabsf(y0), fabsf(y1));
    float amax_hi = fmaxf(fabsf(y2), fabsf(y3));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
        amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
    }

    // Clamp to smallest positive E4M3 subnormal (2^-9 = 0.001953125) to prevent zero-scale div-by-zero!
    uint8_t sf_lo_b = f32_to_fp8_e4m3_clamped(fmaxf(amax_lo * (1.0f / 6.0f), 0.001953125f));
    uint8_t sf_hi_b = f32_to_fp8_e4m3_clamped(fmaxf(amax_hi * (1.0f / 6.0f), 0.001953125f));
    __nv_fp8_e4m3 sf_lo_q, sf_hi_q;
    sf_lo_q.__x = sf_lo_b;
    sf_hi_q.__x = sf_hi_b;
    float inv_sf_lo = 1.0f / static_cast<float>(sf_lo_q);
    float inv_sf_hi = 1.0f / static_cast<float>(sf_hi_q);

    uint8_t b_lo = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
        make_float2(y0 * inv_sf_lo, y1 * inv_sf_lo), __NV_E2M1, cudaRoundNearest));
    uint8_t b_hi = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
        make_float2(y2 * inv_sf_hi, y3 * inv_sf_hi), __NV_E2M1, cudaRoundNearest));

    // 100% coalesced 32-byte writes for [0..31] and [32..63]!
    dst_fp4[lane]      = b_lo;
    dst_fp4[lane + 32] = b_hi;
    if (sub == 0) {
        dst_sf[g]     = sf_lo_b;
        dst_sf[g + 4] = sf_hi_b;
    }
}

// ============================================================================
// 5. Vectorized BF16 -> Static-Scale FP8 E4M3 Quant (for o_proj input & optional FP8 lm_head)
//    8 elements per thread (uint4 -> uint2)
// ============================================================================
__global__ void bf16_to_static_fp8_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float inv_scale,
    int64_t numel
) {
    const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx8 * 8 >= numel) return;
    uint4 v = reinterpret_cast<const uint4*>(in_bf16)[idx8];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint8_t q[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        q[i * 2 + 0] = f32_to_fp8_e4m3_clamped(f.x * inv_scale);
        q[i * 2 + 1] = f32_to_fp8_e4m3_clamped(f.y * inv_scale);
    }
    uint2 q2;
    memcpy(&q2, q, 8);
    reinterpret_cast<uint2*>(out_fp8)[idx8] = q2;
}

// ============================================================================
// 6. Fused SiLU(gate) * (up * ratio_up) -> Static-Scale FP8 E4M3 Quant!
//    Input: gu[M, 12288] BF16 (gate=[0..6143], up=[6144..12287])
//    Output: act_fp8[M, 6144] FP8 E4M3
//    Grid: (M * (6144 / 8) + 255) / 256 -> 100% coalesced uint4 loads & uint2 stores!
// ============================================================================
__global__ void fused_silu_mul_to_fp8_6144_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float ratio_up,
    float inv_down_scale,
    int M
) {
    constexpr int H8 = 6144 / 8; // 768
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int row = static_cast<int>(gid / H8);
    if (row >= M) return;
    const int col8 = static_cast<int>(gid - static_cast<int64_t>(row) * H8);

    const uint4* g4 = reinterpret_cast<const uint4*>(gu + static_cast<int64_t>(row) * 12288);
    const uint4* u4 = reinterpret_cast<const uint4*>(gu + static_cast<int64_t>(row) * 12288 + 6144);
    uint4 vg = g4[col8];
    uint4 vu = u4[col8];
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
    const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&vu);

    uint8_t q[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fg = __bfloat1622float2(bg[i]);
        float2 fu = __bfloat1622float2(bu[i]);
        float sg0 = fg.x / (1.0f + __expf(-fg.x));
        float sg1 = fg.y / (1.0f + __expf(-fg.y));
        float a0 = __bfloat162float(__float2bfloat16_rn(sg0 * (fu.x * ratio_up)));
        float a1 = __bfloat162float(__float2bfloat16_rn(sg1 * (fu.y * ratio_up)));
        q[i * 2 + 0] = f32_to_fp8_e4m3_clamped(a0 * inv_down_scale);
        q[i * 2 + 1] = f32_to_fp8_e4m3_clamped(a1 * inv_down_scale);
    }
    uint2 q2;
    memcpy(&q2, q, 8);
    reinterpret_cast<uint2*>(out_fp8 + static_cast<int64_t>(row) * 6144)[col8] = q2;
}

// ============================================================================
// 7. Chunked Vocab Argmax (L2-hot, ZERO 500MB full logits DRAM buffer!)
//    1 CTA (256 threads) per batch row; scans chunk_len BF16 logits [B, chunk_stride]
// ============================================================================
__global__ void chunked_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits_chunk, // [B, chunk_stride]
    float* __restrict__ best_val,                   // [B]
    int32_t* __restrict__ best_id,                  // [B]
    int chunk_offset,
    int chunk_valid,
    int chunk_stride,
    bool is_first_chunk,
    int B
) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* src = logits_chunk + static_cast<int64_t>(row) * chunk_stride;
    float local_max = -1e30f;
    int32_t local_idx = -1;

    // Vectorized 8-element chunks for aligned portion
    const int vec_end = chunk_valid & ~7;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (int c8 = tid; c8 * 8 < vec_end; c8 += 256) {
        uint4 v = src4[c8];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        const int base = chunk_offset + c8 * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(b2[i]);
            if (f.x > local_max) { local_max = f.x; local_idx = base + i * 2; }
            if (f.y > local_max) { local_max = f.y; local_idx = base + i * 2 + 1; }
        }
    }
    for (int c = vec_end + tid; c < chunk_valid; c += 256) {
        float fv = __bfloat162float(src[c]);
        if (fv > local_max) { local_max = fv; local_idx = chunk_offset + c; }
    }

    // Warp reduce max + argmax
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, local_max, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, local_idx, off);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov; local_idx = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) { s_val[warp] = local_max; s_idx[warp] = local_idx; }
    __syncthreads();

    if (warp == 0) {
        float mv = (lane < 8) ? s_val[lane] : -1e30f;
        int32_t mi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) {
            if (is_first_chunk || mv > best_val[row] || (mv == best_val[row] && mi < best_id[row])) {
                best_val[row] = mv;
                best_id[row] = mi;
            }
        }
    }
}

// ============================================================================
// 8. Compute DynamicNTKAlpha RoPE cos/sin table on GPU [max_pos, 64] FP32
//    Exact Hy-MT3-1.8B-FP8: base = rope_theta * alpha^(dim / (dim - 2))
// ============================================================================
__global__ void build_rope_table_kernel(
    float* __restrict__ cos_table,
    float* __restrict__ sin_table,
    double base_ntk,
    int max_pos
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = max_pos * 64;
    if (idx >= total) return;
    const int pos = idx >> 6;
    const int d = idx & 63;
    double inv_freq = 1.0 / pow(base_ntk, static_cast<double>(2 * d) / 128.0);
    double ang = static_cast<double>(pos) * inv_freq;
    cos_table[idx] = static_cast<float>(cos(ang));
    sin_table[idx] = static_cast<float>(sin(ang));
}

// ============================================================================
// 9. GPU-side Decode Step State Update (enables multi-step decode without CPU sync!)
//    Updates pos_ids, kv_page_ids, kv_page_offs, paged_kv_last_page_len, token_ids,
//    and appends newly generated tokens to out_ring[step * B + slot].
// ============================================================================
__global__ void decode_step_advance_kernel(
    const int32_t* __restrict__ sampled_ids,     // [B]
    int32_t* __restrict__ cur_token_ids,         // [B]
    int32_t* __restrict__ pos_ids,               // [B]
    int32_t* __restrict__ kv_page_ids,           // [B] (page for NEXT token write)
    int32_t* __restrict__ kv_page_offs,          // [B] (offset in page for NEXT token write)
    const int32_t* __restrict__ kv_indptr,       // [B + 1]
    const int32_t* __restrict__ kv_indices,      // [total_pages] (pre-allocated page table for slot)
    int32_t* __restrict__ kv_last_page_len,      // [B] (1..page_size for FlashInfer)
    int32_t* __restrict__ out_ring,              // [K_steps, B]
    int8_t* __restrict__ active_mask,            // [B] (1 = active, 0 = finished/padded)
    int32_t* __restrict__ any_finished_flag,     // [1] set to 1 if any active slot hits EOS
    int32_t eos_token_id,
    int page_size,
    int step_in_burst,
    int B
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= B) return;
    const int32_t tok = sampled_ids[s];
    if (active_mask[s] == 0) {
        out_ring[step_in_burst * B + s] = -1;
        kv_page_ids[s] = -1;
        return;
    }
    out_ring[step_in_burst * B + s] = tok;
    if (tok == eos_token_id) {
        active_mask[s] = 0;
        kv_page_ids[s] = -1;
        *any_finished_flag = 1;
        return;
    }
    cur_token_ids[s] = tok;
    const int32_t new_pos = pos_ids[s] + 1;
    pos_ids[s] = new_pos;

    // Next token writes into logical page (new_pos / page_size), offset (new_pos % page_size)
    const int32_t p_rel = new_pos / page_size;
    const int32_t p_off = new_pos - p_rel * page_size;
    const int32_t p_start = kv_indptr[s];
    const int32_t p_end = kv_indptr[s + 1];
    if (p_start + p_rel < p_end) {
        kv_page_ids[s] = kv_indices[p_start + p_rel];
        kv_page_offs[s] = p_off;
        // Note: paged_kv.get_length(s) = (num_pages - 1) * page_size + last_page_len
        // Only safe to advance in-place inside burst when new_pos stays within already-mapped pages!
        // When p_off > 0 (same page), simply increment kv_last_page_len[s] by 1!
        kv_last_page_len[s] = p_off + 1;
    } else {
        // Page boundary crossed -> trigger host page allocation immediately
        active_mask[s] = 0;
        kv_page_ids[s] = -1;
        *any_finished_flag = 1;
    }
}

// ============================================================================
// 10. Static per-tensor FP8 weight quantization helper (for optional --fp8-lm-head!)
// ============================================================================
__global__ void quantize_bf16_to_fp8_e4m3_per_tensor_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float inv_scale,
    int64_t numel
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float v = __bfloat162float(in_bf16[idx]) * inv_scale;
    reinterpret_cast<uint8_t*>(out_fp8)[idx] = f32_to_fp8_e4m3_clamped(v);
}

} // namespace hymt
