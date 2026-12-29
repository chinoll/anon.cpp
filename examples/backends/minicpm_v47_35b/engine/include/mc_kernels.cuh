#pragma once

#include "mc_common.hpp"
#include <cmath>

namespace mc {

// ============================================================================
// Device helpers
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float gelu_exact_f(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// ============================================================================
// SM120 Block-Scaled Online Quantization Helpers (100% Warp-Safe, 128x4 Swizzled!)
//   - MXFP8: 4 consecutive threads x 8 floats = 32 elements -> uint2 FP8 + UE8M0
//   - NVFP4: 2 consecutive threads x 8 floats = 16 elements -> uint32 FP4 + UE4M3
//   Uses __activemask() so D=1152 (D8=144) & D=17216 (D8=2152) are 100% deadlock-free!
// ============================================================================
__device__ __forceinline__ void quant_block32_mxfp8_4t(
    const float v[8], int row, int k_blk32, int num_k_blks32,
    uint8_t* __restrict__ dst_fp8_row, uint8_t* __restrict__ sf_swz
) {
    unsigned mask = __activemask();
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(mask, am, 1));
    am = fmaxf(am, __shfl_xor_sync(mask, am, 2));
    uint32_t exp_bits = 127;
    float inv_sc = 1.0f;
    if (am > 1e-30f) {
        float req = am * (1.0f / 448.0f);
        uint32_t u = __float_as_uint(req);
        exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
        if (exp_bits < 1) exp_bits = 1;
        if (exp_bits > 253) exp_bits = 253;
        inv_sc = __uint_as_float((254u - exp_bits) << 23);
    }
    uint2 packed8;
    uint16_t* p16 = reinterpret_cast<uint16_t*>(&packed8);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        p16[j] = __nv_cvt_float2_to_fp8x2(
            make_float2(v[2 * j] * inv_sc, v[2 * j + 1] * inv_sc), __NV_SATFINITE, __NV_E4M3);
    }
    int sub = threadIdx.x & 3;
    reinterpret_cast<uint2*>(dst_fp8_row)[k_blk32 * 4 + sub] = packed8;
    if (sub == 0) {
        sf_swz[sf_offset_128x4(row, k_blk32, num_k_blks32)] = (uint8_t)exp_bits;
    }
}

__device__ __forceinline__ void quant_block16_nvfp4_2t(
    const float v[8], int row, int k_blk16, int num_k_blks16,
    uint8_t* __restrict__ dst_fp4_row, uint8_t* __restrict__ sf_swz
) {
    unsigned mask = __activemask();
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(mask, am, 1));
    uint8_t sf_raw = 0;
    float inv_eff = 0.0f;
    if (am > 1e-30f) {
        float sf_ideal = am * (1.0f / (6.0f * kNvfp4ActGs));
        if (sf_ideal > 448.0f) sf_ideal = 448.0f;
        __nv_fp8_e4m3 sf8(sf_ideal);
        sf_raw = sf8.__x;
        if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        inv_eff = 1.0f / ((float)sf8 * kNvfp4ActGs);
    }
    uint32_t packed4 = 0;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pb[j] = __nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
    int sub = threadIdx.x & 1;
    reinterpret_cast<uint32_t*>(dst_fp4_row)[k_blk16 * 2 + sub] = packed4;
    if (sub == 0) {
        sf_swz[sf_offset_128x4(row, k_blk16, num_k_blks16)] = sf_raw;
    }
}

template <LinearFormat Fmt>
__device__ __forceinline__ void quant_vec8_store(
    const float v[8], int row, int i8, int K,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf
) {
    if constexpr (Fmt == LF_MXFP8) {
        quant_block32_mxfp8_4t(v, row, i8 >> 2, K >> 5, dst_q + (size_t)row * K, dst_sf);
    } else {
        quant_block16_nvfp4_2t(v, row, i8 >> 1, K >> 4, dst_q + (size_t)row * (K >> 1), dst_sf);
    }
}

// Standalone vectorized BF16 -> MXFP8 / NVFP4 (Grid: M, Block: 256, K multiple of 32)
template <LinearFormat Fmt>
__global__ void k_bf16_to_quant_vec(
    const __nv_bfloat16* __restrict__ src, // [M, K]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int K8 = K >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)row * K);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        uint4 raw = s4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            fv[2 * j] = f2.x; fv[2 * j + 1] = f2.y;
        }
        quant_vec8_store<Fmt>(fv, row, i, K, dst_q, dst_sf);
    }
}

// Fused LayerNorm -> Direct MXFP8 / NVFP4 (ZERO BF16 norm buffer, ZERO amax pass!)
template <LinearFormat Fmt>
__global__ void k_layernorm_quant(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    const uint4* b4  = reinterpret_cast<const uint4*>(b);
    int D8 = D >> 3;

    float sum = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 v = xr4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            sum += f2.x + f2.y;
            sq  += f2.x * f2.x + f2.y * f2.y;
        }
    }
    __shared__ float sm_sum[32], sm_sq[32], sm_mean_out, sm_inv_out;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    sq  = warp_reduce_sum(sq);
    if (lane == 0) { sm_sum[warp] = sum; sm_sq[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        sum = (lane < nw) ? sm_sum[lane] : 0.0f;
        sq  = (lane < nw) ? sm_sq[lane]  : 0.0f;
        sum = warp_reduce_sum(sum);
        sq  = warp_reduce_sum(sq);
        if (lane == 0) {
            float mean = sum / (float)D;
            float var  = fmaxf(sq / (float)D - mean * mean, 0.0f);
            sm_mean_out = mean;
            sm_inv_out  = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = sm_mean_out, inv_std = sm_inv_out;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = xr4[i], wv = w4[i], bv = b4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            float2 bf = __bfloat1622float2(bb[j]);
            fv[2 * j + 0] = (xf.x - mean) * inv_std * wf.x + bf.x;
            fv[2 * j + 1] = (xf.y - mean) * inv_std * wf.y + bf.y;
        }
        quant_vec8_store<Fmt>(fv, row, i, D, dst_q, dst_sf);
    }
}

// Fused GELU -> Direct MXFP8 / NVFP4 (reads src BF16 once, ZERO BF16 write-back!)
// Grid: M, Block: 256 (K multiple of 32: 4352, 4608, 17216)
template <bool ExactGelu, LinearFormat Fmt>
__global__ void k_gelu_quant(
    const __nv_bfloat16* __restrict__ src, // [M, K]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int K8 = K >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)row * K);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        uint4 raw = s4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            fv[2 * j + 0] = ExactGelu ? gelu_exact_f(f2.x) : gelu_tanh_f(f2.x);
            fv[2 * j + 1] = ExactGelu ? gelu_exact_f(f2.y) : gelu_tanh_f(f2.y);
        }
        quant_vec8_store<Fmt>(fv, row, i, K, dst_q, dst_sf);
    }
}

// Fused Zero-Centered RMSNorm -> Direct MXFP8 / NVFP4 (SINGLE-PASS register-cached for D=2048!)
template <LinearFormat Fmt>
__global__ void k_rmsnorm_zc_quant(
    const __nv_bfloat16* __restrict__ x, // [T, 2048]
    const __nv_bfloat16* __restrict__ w, // [2048]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int T, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    int D8 = D >> 3;

    // Fast 1-pass register-cached path when D=2048 & blockDim.x=256 (ZERO L1/L2 re-read!)
    if (D8 == 256 && blockDim.x == 256) {
        uint4 xv = xr4[threadIdx.x];
        uint4 wv = w4[threadIdx.x];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float xf[8];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(xb[j]);
            xf[2 * j + 0] = f2.x; xf[2 * j + 1] = f2.y;
            sq += f2.x * f2.x + f2.y * f2.y;
        }
        __shared__ float sm_sq[8], sm_inv;
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_sq[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            sq = (lane < 8) ? sm_sq[lane] : 0.0f;
            sq = warp_reduce_sum(sq);
            if (lane == 0) sm_inv = rsqrtf(sq * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv = sm_inv;
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            fv[2 * j + 0] = xf[2 * j + 0] * inv * (1.0f + wf.x);
            fv[2 * j + 1] = xf[2 * j + 1] * inv * (1.0f + wf.y);
        }
        quant_vec8_store<Fmt>(fv, row, threadIdx.x, 2048, dst_q, dst_sf);
        return;
    }

    float sq = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 v = xr4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            sq += f2.x * f2.x + f2.y * f2.y;
        }
    }
    __shared__ float sm_sq[32], sm_inv;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < (blockDim.x >> 5)) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv = rsqrtf(sq / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_inv;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = xr4[i], wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            fv[2 * j + 0] = xf.x * inv * (1.0f + wf.x);
            fv[2 * j + 1] = xf.y * inv * (1.0f + wf.y);
        }
        quant_vec8_store<Fmt>(fv, row, i, D, dst_q, dst_sf);
    }
}

// Fused Post-Attn Zero-Centered RMSNorm (SINGLE-PASS!) ->
//   1. native FP16 (Router/MoE),
//   2. MXFP8/NVFP4 (sh_gu),
//   3. scalar sh_gate = sigmoid(dot(norm_fp16, sh_gate_w_fp16))!
// Eliminates 40x re-reads of d_x_ AND 40x re-reads of d_norm_h (81 MB/step!) in epilogue!
template <LinearFormat Fmt>
__global__ void k_rmsnorm_zc_fp16_and_quant(
    const __nv_bfloat16* __restrict__ x,          // [T, 2048]
    const __nv_bfloat16* __restrict__ w,          // [2048]
    const __half* __restrict__ sh_gate_w_fp16,    // [2048] optional (if non-null, writes sh_gate_out[row])
    __half* __restrict__ y_fp16,                  // [T, 2048]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float* __restrict__ sh_gate_out,              // [T] optional scalar sigmoid gate
    int T, int D, float eps,
    uint8_t* __restrict__ moe_x_fp4 = nullptr,    // [T, 1024] optional row-major NVFP4 for W4A4 MoE!
    uint8_t* __restrict__ moe_x_sf  = nullptr     // [T,  128] optional row-major UE4M3 (gs=kNvfp4ActGs)
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    uint4* yr4       = reinterpret_cast<uint4*>(y_fp16 + (size_t)row * D);
    int i = threadIdx.x; // blockDim.x == 256, D == 2048 -> 1 uint4/thread exact!

    uint4 xv = xr4[i];
    uint4 wv = w4[i];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(xb[j]);
        xf[2 * j + 0] = f2.x; xf[2 * j + 1] = f2.y;
        sq += f2.x * f2.x + f2.y * f2.y;
    }
    __shared__ float sm_sq[8], sm_inv, sm_gdot[8];
    int lane = i & 31, warp = i >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < 8) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv = rsqrtf(sq * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = sm_inv;

    uint4 yv;
    __half* yh = reinterpret_cast<__half*>(&yv);
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        float v0 = xf[2 * j + 0] * inv * (1.0f + wf.x);
        float v1 = xf[2 * j + 1] * inv * (1.0f + wf.y);
        fv[2 * j + 0] = v0;
        fv[2 * j + 1] = v1;
        yh[2 * j + 0] = __float2half(fminf(fmaxf(v0, -65504.0f), 65504.0f));
        yh[2 * j + 1] = __float2half(fminf(fmaxf(v1, -65504.0f), 65504.0f));
    }
    yr4[i] = yv;
    if constexpr (Fmt == LF_NVFP4) {
        // V10 Zero-Duplicate NVFP4: compute ONCE -> write dst_q once (shared by sh_gu AND W4A4 MoE!),
        // swizzled dst_sf for cuBLASLt sh_gu, AND linear moe_x_sf for W4A4 MoE (-63M ops & -31.5 MB/step!)
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(fv[j]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sf_raw = 0;
        float inv_eff = 0.0f;
        if (am > 1e-30f) {
            __nv_fp8_e4m3 sf8(fminf(am * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f));
            sf_raw = sf8.__x ? sf8.__x : 1;
            sf8.__x = sf_raw;
            inv_eff = 1.0f / (static_cast<float>(sf8) * kNvfp4ActGs);
        }
        uint32_t pk = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b = __nv_cvt_float2_to_fp4x2(
                make_float2(fv[2 * j] * inv_eff, fv[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
            pk |= (b << (j * 8));
        }
        reinterpret_cast<uint32_t*>(dst_q + (size_t)row * 1024)[i] = pk;
        if (moe_x_fp4 && moe_x_fp4 != dst_q) {
            reinterpret_cast<uint32_t*>(moe_x_fp4 + (size_t)row * 1024)[i] = pk;
        }
        if ((i & 1) == 0) {
            int k_blk16 = i >> 1;
            dst_sf[sf_offset_128x4(row, k_blk16, 128)] = sf_raw;
            if (moe_x_sf) moe_x_sf[(size_t)row * 128 + k_blk16] = sf_raw;
        }
    } else {
        quant_vec8_store<Fmt>(fv, row, i, 2048, dst_q, dst_sf);
        if (moe_x_fp4 && moe_x_sf) {
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(fv[j]));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf_raw = 0;
            float inv_eff = 0.0f;
            if (am > 1e-30f) {
                __nv_fp8_e4m3 sf8(fminf(am * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f));
                sf_raw = sf8.__x ? sf8.__x : 1;
                sf8.__x = sf_raw;
                inv_eff = 1.0f / (static_cast<float>(sf8) * kNvfp4ActGs);
            }
            uint32_t pk = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b = __nv_cvt_float2_to_fp4x2(
                    make_float2(fv[2 * j] * inv_eff, fv[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
                pk |= (b << (j * 8));
            }
            reinterpret_cast<uint32_t*>(moe_x_fp4 + (size_t)row * 1024)[i] = pk;
            if ((i & 1) == 0) moe_x_sf[(size_t)row * 128 + (i >> 1)] = sf_raw;
        }
    }

    if (sh_gate_w_fp16 && sh_gate_out) {
        uint4 gwv = reinterpret_cast<const uint4*>(sh_gate_w_fp16)[i];
        const half2* nh = reinterpret_cast<const half2*>(&yv);
        const half2* wh = reinterpret_cast<const half2*>(&gwv);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 nf = __half22float2(nh[j]);
            float2 wf = __half22float2(wh[j]);
            dot = fmaf(nf.x, wf.x, fmaf(nf.y, wf.y, dot));
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm_gdot[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sm_gdot[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) sh_gate_out[row] = sigmoid_f(s);
        }
    }
}

// Fused Full-Attention Sigmoid Gate (reads gate DIRECTLY from d_fa_qkv_, ZERO d_fa_gate_!) -> MXFP8 / NVFP4
// Only used as fallback during split-KV prefill; Decode & non-split prefill fuse inside FlashInfer!
template <LinearFormat Fmt>
__global__ void k_fa_sigmoid_gate_quant_from_qkv(
    const __nv_bfloat16* __restrict__ attn_out, // [T, 4096]
    const __nv_bfloat16* __restrict__ fa_qkv,   // [T, 9216] (head h gate at h*512 + 256..511)
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int T
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const uint4* o4 = reinterpret_cast<const uint4*>(attn_out + (size_t)row * 4096);
    const __nv_bfloat16* qkv_row = fa_qkv + (size_t)row * 9216;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        int h = i >> 5;           // 0..15 (32 uint4s = 256 elems/head)
        int d = (i & 31) << 3;    // 0..248
        uint4 ov = o4[i];
        uint4 gv = *reinterpret_cast<const uint4*>(qkv_row + h * 512 + 256 + d);
        const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ov);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(ob[j]);
            float2 gf = __bfloat1622float2(gb[j]);
            fv[2 * j + 0] = of.x * sigmoid_f(gf.x);
            fv[2 * j + 1] = of.y * sigmoid_f(gf.y);
        }
        quant_vec8_store<Fmt>(fv, row, i, 4096, dst_q, dst_sf);
    }
}

// ULTRA-FUSED MoE Epilogue + Auto-Clear moe_accum (FP32 or FP16!) + Next Layer LN1 RMSNorm -> Direct MXFP8 / NVFP4!
template <LinearFormat Fmt, bool AccumFp16 = false>
__global__ void k_moe_epilogue_and_next_ln1_quant(
    __nv_bfloat16* __restrict__ x,               // [T, 2048] residual in/out
    void* __restrict__ moe_accum_raw,            // [T, 2048] FP32 or FP16 (__half)
    const __nv_bfloat16* __restrict__ sh_out,    // [T, 2048]
    const float* __restrict__ sh_gate_f32,       // [T] precomputed sigmoid(dot(norm_x, sh_gate_w))
    const __nv_bfloat16* __restrict__ next_ln1_w,// [2048] next layer ln1 weight
    uint8_t* __restrict__ next_dst_q,
    uint8_t* __restrict__ next_dst_sf,
    int T, float eps, bool clear_accum
) {
    int t = blockIdx.x;
    int i = threadIdx.x; // 0..255 -> 8 elems/thread = 2048 exact!
    if (t >= T) return;

    float sg = sh_gate_f32[t];
    size_t idx = (size_t)t * 256 + i;
    uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    uint4 sv = reinterpret_cast<const uint4*>(sh_out)[idx];
    float af[8];
    if constexpr (AccumFp16) {
        uint4* acc_u4 = reinterpret_cast<uint4*>(moe_accum_raw);
        uint4 av = acc_u4[idx];
        if (clear_accum) acc_u4[idx] = make_uint4(0u, 0u, 0u, 0u);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __half22float2(ah[j]);
            af[2 * j + 0] = f2.x; af[2 * j + 1] = f2.y;
        }
    } else {
        float4* acc4 = reinterpret_cast<float4*>(moe_accum_raw);
        float4 a0 = acc4[idx * 2];
        float4 a1 = acc4[idx * 2 + 1];
        if (clear_accum) {
            acc4[idx * 2]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            acc4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        af[0] = a0.x; af[1] = a0.y; af[2] = a0.z; af[3] = a0.w;
        af[4] = a1.x; af[5] = a1.y; af[6] = a1.z; af[7] = a1.w;
    }
    const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sv);

    uint4 out_xv;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_xv);
    float new_x[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xb2[j]);
        float2 sf = __bfloat1622float2(sb2[j]);
        float v0 = xf.x + af[2 * j + 0] + sg * sf.x;
        float v1 = xf.y + af[2 * j + 1] + sg * sf.y;
        __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
        ob2[j] = b2;
        float2 r2 = __bfloat1622float2(b2); // exact BF16 rounded value matching standalone ln1!
        new_x[2 * j + 0] = r2.x;
        new_x[2 * j + 1] = r2.y;
        sq += r2.x * r2.x + r2.y * r2.y;
    }
    reinterpret_cast<uint4*>(x)[idx] = out_xv;

    __shared__ float sm_sq[8], sm_inv;
    int lane = i & 31, warp = i >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < 8) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv = rsqrtf(sq * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = sm_inv;

    uint4 wv = reinterpret_cast<const uint4*>(next_ln1_w)[i];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        fv[2 * j + 0] = new_x[2 * j + 0] * inv * (1.0f + wf.x);
        fv[2 * j + 1] = new_x[2 * j + 1] * inv * (1.0f + wf.y);
    }
    quant_vec8_store<Fmt>(fv, t, i, 2048, next_dst_q, next_dst_sf);
}

// Fused Full-Attention Sigmoid Gate -> Direct MXFP8 / NVFP4 (Grid: T, Block: 256, D=4096)
template <LinearFormat Fmt>
__global__ void k_fa_sigmoid_gate_quant(
    const __nv_bfloat16* __restrict__ attn_out, // [T, 4096]
    const __nv_bfloat16* __restrict__ gate,     // [T, 4096]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int T
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const uint4* o4 = reinterpret_cast<const uint4*>(attn_out + (size_t)row * 4096);
    const uint4* g4 = reinterpret_cast<const uint4*>(gate + (size_t)row * 4096);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        uint4 ov = o4[i], gv = g4[i];
        const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ov);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(ob[j]);
            float2 gf = __bfloat1622float2(gb[j]);
            fv[2 * j + 0] = of.x * sigmoid_f(gf.x);
            fv[2 * j + 1] = of.y * sigmoid_f(gf.y);
        }
        quant_vec8_store<Fmt>(fv, row, i, 4096, dst_q, dst_sf);
    }
}

// Fused Shared Expert SwiGLU -> Direct MXFP8 / NVFP4 (Grid: T, Block: 64 -> 64*8=512 exact!)
template <LinearFormat Fmt>
__global__ void k_shared_swiglu_quant(
    const __nv_bfloat16* __restrict__ sh_gu, // [T, 1024]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int T
) {
    int row = blockIdx.x;
    int i   = threadIdx.x; // 0..63
    if (row >= T || i >= 64) return;
    uint4 gv = reinterpret_cast<const uint4*>(sh_gu + (size_t)row * 1024)[i];
    uint4 uv = reinterpret_cast<const uint4*>(sh_gu + (size_t)row * 1024 + 512)[i];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb[j]);
        float2 uf = __bfloat1622float2(ub[j]);
        fv[2 * j + 0] = silu_f(gf.x) * uf.x;
        fv[2 * j + 1] = silu_f(gf.y) * uf.y;
    }
    quant_vec8_store<Fmt>(fv, row, i, 512, dst_q, dst_sf);
}

// Fused Final Zero-Centered RMSNorm -> Direct MXFP8 / NVFP4 (+ Optional Conv Ring-Head Advance!)
template <LinearFormat Fmt>
__global__ void k_final_rmsnorm_zc_quant(
    const __nv_bfloat16* __restrict__ x, // [B, 2048]
    const __nv_bfloat16* __restrict__ w, // [2048]
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int B, float eps,
    const int32_t* __restrict__ seq_slots = nullptr,
    int32_t* __restrict__ conv_ring_head = nullptr
) {
    int row = blockIdx.x;
    if (row >= B) return;
    if (threadIdx.x == 0 && conv_ring_head && seq_slots) {
        int slot = seq_slots[row];
        int h = conv_ring_head[slot];
        conv_ring_head[slot] = (h == 2) ? 0 : (h + 1);
    }
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * 2048);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);

    uint4 xv = xr4[threadIdx.x]; // blockDim.x == 256 -> 256*8 = 2048 exact!
    uint4 wv = w4[threadIdx.x];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float sq = 0.0f;
    float xf_a[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(xb[j]);
        xf_a[2 * j + 0] = f2.x; xf_a[2 * j + 1] = f2.y;
        sq += f2.x * f2.x + f2.y * f2.y;
    }
    __shared__ float sm_sq[8], sm_inv;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < 8) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv = rsqrtf(sq / 2048.0f + eps);
    }
    __syncthreads();
    float inv = sm_inv;
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        fv[2 * j + 0] = xf_a[2 * j + 0] * inv * (1.0f + wf.x);
        fv[2 * j + 1] = xf_a[2 * j + 1] * inv * (1.0f + wf.y);
    }
    quant_vec8_store<Fmt>(fv, row, threadIdx.x, 2048, dst_q, dst_sf);
}

// Chunked vocab argmax directly on scaled BF16 logits (MXFP8 / NVFP4 lm_head! Ignores padded rows >= V_total)
__global__ void k_chunked_argmax_bf16(
    const __nv_bfloat16* __restrict__ logits, // [B, chunk_stride]
    int32_t* __restrict__ best_id,            // [B]
    float* __restrict__ best_val,             // [B]
    float* __restrict__ out_logits_full,      // optional [B, V_total] or nullptr
    int B, int chunk_stride, int valid_v, int v_offset, int V_total
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* row = logits + (size_t)b * chunk_stride;
    float mx = -1e30f;
    int mid = -1;
    int vv8 = valid_v >> 3;
    const uint4* r4 = reinterpret_cast<const uint4*>(row);
    for (int i = threadIdx.x; i < vv8; i += blockDim.x) {
        uint4 rv = r4[i];
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
        int base_v = i * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(rb[j]);
            if (out_logits_full) {
                out_logits_full[(size_t)b * V_total + (v_offset + base_v + 2 * j + 0)] = f2.x;
                out_logits_full[(size_t)b * V_total + (v_offset + base_v + 2 * j + 1)] = f2.y;
            }
            if (f2.x > mx) { mx = f2.x; mid = v_offset + base_v + 2 * j + 0; }
            if (f2.y > mx) { mx = f2.y; mid = v_offset + base_v + 2 * j + 1; }
        }
    }
    for (int v = vv8 * 8 + threadIdx.x; v < valid_v; v += blockDim.x) {
        float lgt = __bfloat162float(row[v]);
        if (out_logits_full) out_logits_full[(size_t)b * V_total + (v_offset + v)] = lgt;
        if (lgt > mx) { mx = lgt; mid = v_offset + v; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int   oi = __shfl_xor_sync(0xffffffff, mid, off);
        if (ov > mx || (ov == mx && oi < mid)) { mx = ov; mid = oi; }
    }
    if (lane == 0) { sm_v[warp] = mx; sm_i[warp] = mid; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        mx  = (lane < nw) ? sm_v[lane] : -1e30f;
        mid = (lane < nw) ? sm_i[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, mx, off);
            int   oi = __shfl_xor_sync(0xffffffff, mid, off);
            if (ov > mx || (ov == mx && oi < mid)) { mx = ov; mid = oi; }
        }
        if (lane == 0) {
            if (v_offset == 0 || mx > best_val[b]) {
                best_val[b] = mx;
                best_id[b]  = mid;
            }
        }
    }
}

// ============================================================================
// 1. Vision Tower Kernels (MiniCPMV4_7VisionModel + vit_merger + merger)
// ============================================================================

// Unpack NaViT pixel_values [3, 14, total_patches * 14] -> [total_patches, 588]
__global__ void k_unpack_navit_patches(
    const __nv_bfloat16* __restrict__ pv,   // [3, 14, N*14]
    __nv_bfloat16* __restrict__ out,        // [N, 3*14*14]
    int N,
    uint32_t* __restrict__ reset_amax_pair = nullptr
) {
    int p = blockIdx.x;
    if (p >= N) return;
    if (p == 0 && threadIdx.x == 0 && reset_amax_pair) {
        reset_amax_pair[0] = 0u;
        reset_amax_pair[1] = 0u;
    }
    int W = N * 14;
    __nv_bfloat16* dst = out + (size_t)p * 588;
    for (int idx = threadIdx.x; idx < 588; idx += blockDim.x) {
        int c = idx / 196;
        int rem = idx % 196;
        int r = rem / 14;
        int col = rem % 14;
        dst[idx] = pv[((size_t)c * 14 + r) * W + p * 14 + col];
    }
}

// Add patch_embedding bias + nearest-neighbor 2D position embedding
__global__ void k_add_bias_and_pos_embed(
    __nv_bfloat16* __restrict__ x,              // [N, 1152]
    const __nv_bfloat16* __restrict__ bias,     // [1152]
    const __nv_bfloat16* __restrict__ pos_tbl,  // [4900, 1152]
    const int32_t* __restrict__ pos_ids,        // [N]
    int N, int D
) {
    int p = blockIdx.x;
    if (p >= N) return;
    int pid = pos_ids[p];
    __nv_bfloat16* row = x + (size_t)p * D;
    const __nv_bfloat16* pos = pos_tbl + (size_t)pid * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]) + __bfloat162float(bias[d]) + __bfloat162float(pos[d]);
        row[d] = __float2bfloat16(v);
    }
}

// Standard LayerNorm (BF16 -> BF16), vectorized uint4 (D must be multiple of 8: 1152 / 4608)
// Optionally accumulates global absmax into out_amax_u32 for zero-overhead dynamic FP8!
__global__ void k_layernorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int N, int D, float eps,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    int row = blockIdx.x;
    if (row >= N) return;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    const uint4* b4  = reinterpret_cast<const uint4*>(b);
    uint4* yr4       = reinterpret_cast<uint4*>(y + (size_t)row * D);
    int D8 = D >> 3;

    float sum = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 v = xr4[i];
        const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(bf[j]);
            sum += fv;
            sq  += fv * fv;
        }
    }
    __shared__ float sm_sum[32], sm_sq[32], sm_am[32], sm_mean_out, sm_inv_out;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    sq  = warp_reduce_sum(sq);
    if (lane == 0) { sm_sum[warp] = sum; sm_sq[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        sum = (lane < nw) ? sm_sum[lane] : 0.0f;
        sq  = (lane < nw) ? sm_sq[lane]  : 0.0f;
        sum = warp_reduce_sum(sum);
        sq  = warp_reduce_sum(sq);
        if (lane == 0) {
            float mean = sum / (float)D;
            float var  = fmaxf(sq / (float)D - mean * mean, 0.0f);
            sm_mean_out = mean;
            sm_inv_out  = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = sm_mean_out;
    float inv_std = sm_inv_out;
    float am = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = xr4[i], wv = w4[i], bv = b4[i], yv;
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&bv);
        __nv_bfloat16* yb       = reinterpret_cast<__nv_bfloat16*>(&yv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = (__bfloat162float(xb[j]) - mean) * inv_std * __bfloat162float(wb[j]) + __bfloat162float(bb[j]);
            am = fmaxf(am, fabsf(fv));
            yb[j] = __float2bfloat16(fv);
        }
        yr4[i] = yv;
    }
    if (out_amax_u32) {
        am = warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
            am = warp_reduce_max(am);
            if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
        }
    }
}

// Vectorized in-place GELU (bias already fused in FP8 GEMM!) + optional absmax
template <bool ExactGelu>
__global__ void k_gelu_bf16(
    __nv_bfloat16* __restrict__ x,
    size_t n,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    size_t n8 = n >> 3;
    uint4* x4 = reinterpret_cast<uint4*>(x);
    float am = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = x4[i];
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(b[j]);
            fv = ExactGelu ? gelu_exact_f(fv) : gelu_tanh_f(fv);
            am = fmaxf(am, fabsf(fv));
            b[j] = __float2bfloat16(fv);
        }
        x4[i] = v;
    }
    if (out_amax_u32) {
        __shared__ float sm_am[32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        am = warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
            am = warp_reduce_max(am);
            if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
        }
    }
}

// Fast vectorized BF16 absmax reduction -> atomicMax(out_amax_u32)
__global__ void k_amax_bf16(
    const __nv_bfloat16* __restrict__ x,
    size_t n,
    uint32_t* __restrict__ out_amax_u32
) {
    size_t n8 = n >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    float am = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = x4[i];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(__bfloat162float(b[j])));
    }
    __shared__ float sm_am[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    am = warp_reduce_max(am);
    if (lane == 0) sm_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
        am = warp_reduce_max(am);
        if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
    }
}

// Hardware-packed vectorized BF16 -> Per-Tensor Dynamic FP8 E4M3 (8 BF16 -> 8 FP8 via __nv_cvt_float2_to_fp8x2)
// Reads *d_amax_cur, writes *d_act_sc, and auto-zeros *d_amax_next for ping-pong reuse!
__global__ void k_bf16_to_fp8_pertensor(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    const uint32_t* __restrict__ d_amax_cur,
    float* __restrict__ d_act_sc,
    uint32_t* __restrict__ d_amax_next,
    size_t n
) {
    float amax = __uint_as_float(*d_amax_cur);
    float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_act_sc = sc;
        if (d_amax_next) *d_amax_next = 0u;
    }
    size_t n8 = n >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = s4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint2 out_p;
        uint16_t* o16 = reinterpret_cast<uint16_t*>(&out_p);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            f2.x *= inv; f2.y *= inv;
            o16[j] = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
        }
        d2[i] = out_p;
    }
}

// Hardware-packed vectorized FP16 -> Per-Tensor Dynamic FP8 E4M3 (single cvt.rn.satfinite.e4m3x2.f16x2!)
__global__ void k_fp16_to_fp8_pertensor(
    const __half* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    const uint32_t* __restrict__ d_amax_cur,
    float* __restrict__ d_act_sc,
    uint32_t* __restrict__ d_amax_next,
    size_t n
) {
    float amax = __uint_as_float(*d_amax_cur);
    float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    half2 inv2 = __float2half2_rn(1.0f / sc);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_act_sc = sc;
        if (d_amax_next) *d_amax_next = 0u;
    }
    size_t n8 = n >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = s4[i];
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        uint2 out_p;
        uint16_t* o16 = reinterpret_cast<uint16_t*>(&out_p);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 scaled = __hmul2(h2[j], inv2);
            __half2_raw raw = *reinterpret_cast<const __half2_raw*>(&scaled);
            o16[j] = __nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E4M3);
        }
        d2[i] = out_p;
    }
}

// Convert BF16 tensor to FP16 in-place (for moe_router_w & moe_sh_gate_w at init(), 0 extra VRAM!)
__global__ void k_bf16_to_fp16_inplace(__nv_bfloat16* p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(p[i]);
        reinterpret_cast<__half*>(p)[i] = __float2half(v);
    }
}

// Add bias + gelu_tanh or gelu_exact (in-place)
template <bool ExactGelu>
__global__ void k_add_bias_gelu_bf16(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ b,
    int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    float v = __bfloat162float(x[idx]) + __bfloat162float(b[d]);
    x[idx] = __float2bfloat16(ExactGelu ? gelu_exact_f(v) : gelu_tanh_f(v));
}

// Residual add with bias: res[i] = res[i] + x[i] + b[i % D]
__global__ void k_add_bias_residual_bf16(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ b,
    int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    float v = __bfloat162float(res[idx]) + __bfloat162float(x[idx]) + __bfloat162float(b[d]);
    res[idx] = __float2bfloat16(v);
}

// Add bias only (in-place)
__global__ void k_add_bias_bf16(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ b,
    int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(b[d]));
}

// Bidirectional packed Vision Attention: H=16, D=72, varlen cu_seqlens
// Input qkv: [N_tot, 3456] (Q:0..1151, K:1152..2303, V:2304..3455) + qkv_b[3456]
// Grid: (total_q_tiles, 16), where each CTA has 4 warps = 4 query tokens (tile_q = 4)
// Tile-to-seq mapping passed via tile_seq_id[num_tiles] and tile_q_start[num_tiles]
__global__ void k_vision_packed_attn_bf16(
    const __nv_bfloat16* __restrict__ qkv,      // [N_tot, 3456]
    const __nv_bfloat16* __restrict__ qkv_b,    // [3456] or nullptr when fused in GEMM
    const int32_t* __restrict__ cu_seqlens,     // [num_seqs + 1]
    const int32_t* __restrict__ tile_seq_id,    // [num_tiles]
    const int32_t* __restrict__ tile_q_start,   // [num_tiles] (absolute token idx)
    __nv_bfloat16* __restrict__ out,            // [N_tot, 1152]
    int num_tiles,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    constexpr int D = 72;
    constexpr int DIM = 1152;
    constexpr int BK = 32;
    const float scale = 1.0f / sqrtf((float)D);

    int tid = blockIdx.x;
    int head = blockIdx.y;
    if (tid >= num_tiles) return;

    int seq = tile_seq_id[tid];
    int seq_beg = cu_seqlens[seq];
    int seq_end = cu_seqlens[seq + 1];
    int q_base  = tile_q_start[tid];

    int warp = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;  // 0..31
    int q_idx = q_base + warp;
    bool q_valid = (q_idx < seq_end);

    int h_off = head * D;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_valid) {
        const __nv_bfloat16* qr = qkv + (size_t)q_idx * (3 * DIM) + h_off;
        q0 = (__bfloat162float(qr[lane])      + (qkv_b ? __bfloat162float(qkv_b[h_off + lane])      : 0.0f)) * scale;
        q1 = (__bfloat162float(qr[lane + 32]) + (qkv_b ? __bfloat162float(qkv_b[h_off + lane + 32]) : 0.0f)) * scale;
        if (lane + 64 < D) {
            q2 = (__bfloat162float(qr[lane + 64]) + (qkv_b ? __bfloat162float(qkv_b[h_off + lane + 64]) : 0.0f)) * scale;
        }
    }

    __shared__ float sm_k[BK][D];
    __shared__ float sm_v[BK][D];
    __shared__ float sm_am[4];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int k_beg = seq_beg; k_beg < seq_end; k_beg += BK) {
        int bk = min(BK, seq_end - k_beg);
        for (int idx = threadIdx.x; idx < bk * D; idx += blockDim.x) {
            int j = idx / D;
            int d = idx % D;
            const __nv_bfloat16* row = qkv + (size_t)(k_beg + j) * (3 * DIM);
            sm_k[j][d] = __bfloat162float(row[DIM + h_off + d])     + (qkv_b ? __bfloat162float(qkv_b[DIM + h_off + d])     : 0.0f);
            sm_v[j][d] = __bfloat162float(row[2 * DIM + h_off + d]) + (qkv_b ? __bfloat162float(qkv_b[2 * DIM + h_off + d]) : 0.0f);
        }
        __syncthreads();

        if (q_valid) {
            for (int j = 0; j < bk; ++j) {
                float dot = q0 * sm_k[j][lane] + q1 * sm_k[j][lane + 32];
                if (lane + 64 < D) dot += q2 * sm_k[j][lane + 64];
                dot = warp_reduce_sum(dot);
                float m_new = fmaxf(m_i, dot);
                float alpha = __expf(m_i - m_new);
                float p     = __expf(dot - m_new);
                l_i = l_i * alpha + p;
                o0  = o0  * alpha + p * sm_v[j][lane];
                o1  = o1  * alpha + p * sm_v[j][lane + 32];
                if (lane + 64 < D) o2 = o2 * alpha + p * sm_v[j][lane + 64];
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    float local_am = 0.0f;
    if (q_valid) {
        float inv_l = 1.0f / l_i;
        __nv_bfloat16* dst = out + (size_t)q_idx * DIM + h_off;
        float v0 = o0 * inv_l, v1 = o1 * inv_l;
        dst[lane]      = __float2bfloat16(v0);
        dst[lane + 32] = __float2bfloat16(v1);
        local_am = fmaxf(fabsf(v0), fabsf(v1));
        if (lane + 64 < D) {
            float v2 = o2 * inv_l;
            dst[lane + 64] = __float2bfloat16(v2);
            local_am = fmaxf(local_am, fabsf(v2));
        }
    }
    if (out_amax_u32) {
        local_am = warp_reduce_max(local_am);
        if (lane == 0) sm_am[warp] = local_am;
        __syncthreads();
        if (threadIdx.x == 0) {
            float bm = fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3]));
            atomicMax(out_amax_u32, __float_as_uint(bm));
        }
    }
}

// Gather rows by index: dst[i, :] = src[indices[i], :]
__global__ void k_gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst,
    int N, int D
) {
    int i = blockIdx.x;
    if (i >= N) return;
    int s = indices[i];
    const __nv_bfloat16* sr = src + (size_t)s * D;
    __nv_bfloat16* dr = dst + (size_t)i * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dr[d] = sr[d];
}

// Compute mean over 4 consecutive window tokens: mean_out[w, d] = 0.25 * sum_{k=0..3} x[4*w+k, d]
// Note: flat [N/4, 4608] is already identical in memory to x [N, 1152]!
__global__ void k_window4_mean_bf16(
    const __nv_bfloat16* __restrict__ x, // [N, 1152]
    __nv_bfloat16* __restrict__ mean_out,// [N/4, 1152]
    int num_win, int D
) {
    int w = blockIdx.x;
    if (w >= num_win) return;
    const __nv_bfloat16* base = x + (size_t)w * 4 * D;
    __nv_bfloat16* dst = mean_out + (size_t)w * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = __bfloat162float(base[0 * D + d])
                + __bfloat162float(base[1 * D + d])
                + __bfloat162float(base[2 * D + d])
                + __bfloat162float(base[3 * D + d]);
        dst[d] = __float2bfloat16(0.25f * s);
    }
}

// Spatial 2x2 pack for MiniCPMV4_7Merger across all crops
// Each output token `out_idx` pulls 4 source tokens src_idx[4*out_idx + 0..3]
__global__ void k_merger_gather4_bf16(
    const __nv_bfloat16* __restrict__ src,   // [N_in, 1152]
    const int32_t* __restrict__ gather_idx,  // [N_out * 4]
    __nv_bfloat16* __restrict__ dst,         // [N_out, 4608]
    int N_out, int D
) {
    int o = blockIdx.x;
    if (o >= N_out) return;
    for (int k = 0; k < 4; ++k) {
        int s = gather_idx[o * 4 + k];
        const __nv_bfloat16* sr = src + (size_t)s * D;
        __nv_bfloat16* dr = dst + (size_t)o * (4 * D) + k * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dr[d] = sr[d];
    }
}

// ============================================================================
// 2. Language Model Core Kernels (Zero-Centered RMSNorm, Embed, Scatter, FA)
// ============================================================================

__global__ void k_embed_and_scatter_vision(
    const int32_t* __restrict__ input_ids,      // [T]
    const __nv_bfloat16* __restrict__ embed_w,  // [vocab, D]
    const __nv_bfloat16* __restrict__ vis_feats,// [N_vis, D] (or nullptr)
    const int32_t* __restrict__ vis_slot_idx,   // [T]: >=0 -> vis_feats[slot], -1 -> embed
    __nv_bfloat16* __restrict__ out,            // [T, D]
    int T, int D,
    uint32_t* __restrict__ reset_amax_pair = nullptr
) {
    int t = blockIdx.x;
    if (t >= T) return;
    if (t == 0 && threadIdx.x == 0 && reset_amax_pair) {
        reset_amax_pair[0] = 0u;
        reset_amax_pair[1] = 0u;
    }
    int vs = vis_slot_idx ? vis_slot_idx[t] : -1;
    const uint4* src = reinterpret_cast<const uint4*>((vs >= 0)
        ? (vis_feats + (size_t)vs * D)
        : (embed_w + (size_t)input_ids[t] * D));
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * D);
    int D8 = D >> 3;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) dst[i] = src[i];
}

// Zero-centered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + w), vectorized uint4 + optional absmax
__global__ void k_rmsnorm_zc_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int T, int D, float eps,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    uint4* yr4       = reinterpret_cast<uint4*>(y + (size_t)row * D);
    int D8 = D >> 3;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 v = xr4[i];
        const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(bf[j]);
            sq += fv * fv;
        }
    }
    __shared__ float sm_sq[32], sm_am[32], sm_inv;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < (blockDim.x >> 5)) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv = rsqrtf(sq / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_inv;
    float am = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = xr4[i], wv = w4[i], yv;
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        __nv_bfloat16* yb       = reinterpret_cast<__nv_bfloat16*>(&yv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(xb[j]) * inv * (1.0f + __bfloat162float(wb[j]));
            am = fmaxf(am, fabsf(fv));
            yb[j] = __float2bfloat16(fv);
        }
        yr4[i] = yv;
    }
    if (out_amax_u32) {
        am = warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
            am = warp_reduce_max(am);
            if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
        }
    }
}

// Zero-centered RMSNorm -> native FP16 (for ln2 before FP16 MoE/Router/Shared!) + absmax
__global__ void k_rmsnorm_zc_fp16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __half* __restrict__ y,
    int T, int D, float eps,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* w4  = reinterpret_cast<const uint4*>(w);
    uint4* yr4       = reinterpret_cast<uint4*>(y + (size_t)row * D);
    int D8 = D >> 3;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 v = xr4[i];
        const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(bf[j]);
            sq += fv * fv;
        }
    }
    __shared__ float sm_sq[32], sm_am[32], sm_inv;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < (blockDim.x >> 5)) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv = rsqrtf(sq / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_inv;
    float am = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 xv = xr4[i], wv = w4[i], yv;
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        __half* yh              = reinterpret_cast<__half*>(&yv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(xb[j]) * inv * (1.0f + __bfloat162float(wb[j]));
            fv = fminf(fmaxf(fv, -65504.0f), 65504.0f);
            am = fmaxf(am, fabsf(fv));
            yh[j] = __float2half(fv);
        }
        yr4[i] = yv;
    }
    if (out_amax_u32) {
        am = warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
            am = warp_reduce_max(am);
            if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
        }
    }
}

// Residual add: res[i] += x[i]
__global__ void k_add_residual_bf16(
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ x,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) res[i] = __float2bfloat16(__bfloat162float(res[i]) + __bfloat162float(x[i]));
}

// Fused Full Attention Prep:
//   Input qkv [T, 9216]: q+gate [16, 512] | k [2, 256] | v [2, 256]
//   Applies zero-centered q_norm/k_norm (1+w), interleaved Canvas M-RoPE [11,11,10] on dims 0..63,
//   writes q_out [T, 16, 256] BF16 (or direct FP8 E4M3 when QIsFp8=true!), and K/V into Paged KV cache!
template <typename KVType, bool QIsFp8 = false>
__global__ void k_fa_qkv_norm_mrope_kvwrite(
    const __nv_bfloat16* __restrict__ qkv,      // [T, 9216]
    const __nv_bfloat16* __restrict__ qn_w,     // [256] zero-centered
    const __nv_bfloat16* __restrict__ kn_w,     // [256] zero-centered
    const float* __restrict__ inv_freq,         // [32]
    const int32_t* __restrict__ pos_t,          // [T]
    const int32_t* __restrict__ pos_h,          // [T]
    const int32_t* __restrict__ pos_w,          // [T]
    const int32_t* __restrict__ kv_page_id,     // [T]
    const int32_t* __restrict__ kv_page_off,    // [T]
    __nv_bfloat16* __restrict__ q_out,          // [T, 16, 256] BF16 (or FP8 when QIsFp8=true!)
    __nv_bfloat16* __restrict__ gate_out,       // [T, 16, 256]
    KVType* __restrict__ k_cache,               // [num_pages, page_size, 2, 256]
    KVType* __restrict__ v_cache,               // [num_pages, page_size, 2, 256]
    int T, int page_size, float eps
) {
    // Grid: (T, 18) -> blockIdx.y 0..15 = Q heads, 16..17 = KV heads; blockDim.x = 256 (1 thread/dim!)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..255
    if (t >= T) return;

    const __nv_bfloat16* row = qkv + (size_t)t * 9216;
    __shared__ float sm_buf[256];
    __shared__ float sm_red[8];
    __shared__ float sm_inv;

    if (h < 16) {
        // Q head h: q is at h*512 .. h*512+255; gate stays in-place in qkv when gate_out == nullptr!
        float qv = __bfloat162float(row[h * 512 + d]);
        if (gate_out) gate_out[((size_t)t * 16 + h) * 256 + d] = row[h * 512 + 256 + d];

        float sq = warp_reduce_sum(qv * qv);
        int lane = d & 31, warp = d >> 5;
        if (lane == 0) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sm_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) sm_inv = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float qn = qv * sm_inv * (1.0f + __bfloat162float(qn_w[d]));
        sm_buf[d] = qn;
        __syncthreads();

        float out_v = qn;
        if (d < 64) {
            int j = d & 31;
            int m = j % 3;
            int pos = (m == 0) ? pos_t[t] : ((m == 1) ? pos_h[t] : pos_w[t]);
            float ang = (float)pos * inv_freq[j];
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sm_buf[j];
            float x1 = sm_buf[j + 32];
            out_v = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        if constexpr (QIsFp8) {
            reinterpret_cast<__nv_fp8_e4m3*>(q_out)[((size_t)t * 16 + h) * 256 + d] =
                __nv_fp8_e4m3(fminf(fmaxf(out_v, -448.0f), 448.0f));
        } else {
            q_out[((size_t)t * 16 + h) * 256 + d] = __float2bfloat16(out_v);
        }
    } else {
        int kh = h - 16; // 0..1
        float kv = __bfloat162float(row[8192 + kh * 256 + d]);
        float vv = __bfloat162float(row[8704 + kh * 256 + d]);

        float sq = warp_reduce_sum(kv * kv);
        int lane = d & 31, warp = d >> 5;
        if (lane == 0) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sm_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) sm_inv = rsqrtf(s / 256.0f + eps);
        }
        __syncthreads();
        float kn = kv * sm_inv * (1.0f + __bfloat162float(kn_w[d]));
        sm_buf[d] = kn;
        __syncthreads();

        float k_rot = kn;
        if (d < 64) {
            int j = d & 31;
            int m = j % 3;
            int pos = (m == 0) ? pos_t[t] : ((m == 1) ? pos_h[t] : pos_w[t]);
            float ang = (float)pos * inv_freq[j];
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sm_buf[j];
            float x1 = sm_buf[j + 32];
            k_rot = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }

        int pg = kv_page_id[t];
        int po = kv_page_off[t];
        size_t kv_idx = (((size_t)pg * page_size + po) * 2 + kh) * 256 + d;
        if constexpr (std::is_same_v<KVType, __nv_fp8_e4m3>) {
            k_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(k_rot, -448.0f), 448.0f));
            v_cache[kv_idx] = __nv_fp8_e4m3(fminf(fmaxf(vv,    -448.0f), 448.0f));
        } else {
            k_cache[kv_idx] = __float2bfloat16(k_rot);
            v_cache[kv_idx] = __float2bfloat16(vv);
        }
    }
}

// Full Attention output sigmoid gate: attn_out[i] *= sigmoid(gate[i]), vectorized uint4 + optional absmax
__global__ void k_fa_sigmoid_gate_bf16(
    __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    size_t n,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    size_t n8 = n >> 3;
    uint4* o4 = reinterpret_cast<uint4*>(attn_out);
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    float am = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 ov = o4[i], gv = g4[i];
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __bfloat162float(ob[j]) * sigmoid_f(__bfloat162float(gb[j]));
            am = fmaxf(am, fabsf(fv));
            ob[j] = __float2bfloat16(fv);
        }
        o4[i] = ov;
    }
    if (out_amax_u32) {
        __shared__ float sm_am[32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        am = warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
            am = warp_reduce_max(am);
            if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
        }
    }
}

// ============================================================================
// 3. SM120 NVFP4 Sparse MoE Kernels (256 experts, top-8, W4A16 Fused)
// ============================================================================

// Fast Warp-per-Token Router: 1 warp (32 lanes x 8 experts) per token, ZERO SMEM, ZERO __syncthreads!
// V10 Algebraic Opt: picks top-8 directly on logits (strictly monotonic!), computes ONLY 8 expf instead of 256!
// Grid: (T + 7) / 8, Block: 256 (8 warps = 8 tokens per CTA), native FP16 logits!
__global__ void k_moe_router_topk8(
    const __half* __restrict__ logits,        // [T, 256] native FP16!
    int32_t* __restrict__ topk_idx,           // [T, 8]
    float* __restrict__ topk_w,               // [T, 8]
    int32_t* __restrict__ expert_counts,      // [256] (zeroed before launch / auto-cleared by planner)
    int T
) {
    int t = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (t >= T) return;

    uint4 raw = *reinterpret_cast<const uint4*>(logits + (size_t)t * 256 + lane * 8);
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __half22float2(h2[j]);
        v[2 * j + 0] = f2.x;
        v[2 * j + 1] = f2.y;
    }

    int chosen_e[8];
    float chosen_lgt[8];
    int base_e = lane * 8;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bl = -1e30f;
        int be = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int ej = base_e + j;
            if (v[j] > bl || (v[j] == bl && ej < be)) {
                bl = v[j];
                be = ej;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ol = __shfl_xor_sync(0xffffffff, bl, off);
            int   oe = __shfl_xor_sync(0xffffffff, be, off);
            if (ol > bl || (ol == bl && oe < be)) { bl = ol; be = oe; }
        }
        if (be >= base_e && be < base_e + 8) v[be - base_e] = -1e30f;
        if (lane == 0) {
            chosen_e[k]   = be;
            chosen_lgt[k] = bl;
        }
    }
    if (lane == 0) {
        float lmax = chosen_lgt[0];
        float p[8];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            p[k] = __expf(chosen_lgt[k] - lmax);
            wsum += p[k];
        }
        float inv = 1.0f / (wsum + 1e-12f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_idx[t * 8 + k] = chosen_e[k];
            topk_w[t * 8 + k]   = p[k] * inv;
            atomicAdd(&expert_counts[chosen_e[k]], 1);
        }
    }
}

struct MoeWorkTile {
    int32_t expert_id;
    int32_t m_start; // offset in sorted arrays
    int32_t m_len;   // 1..TILE_M
};

// 256-thread parallel prefix scan + tile planner + auto-zero expert_counts for next layer!
// Grid: 1, Block: 256
template <int TILE_M>
__global__ void k_moe_plan_tiles(
    int32_t* __restrict__ expert_counts,       // [256] (read & cleared to 0!)
    int32_t* __restrict__ expert_offsets,      // [257]
    int32_t* __restrict__ expert_cursors,      // [256]
    MoeWorkTile* __restrict__ tiles,           // [max_tiles]
    int32_t* __restrict__ num_tiles_out        // [1]
) {
    int e = threadIdx.x; // 0..255
    int warp = e >> 5;   // 0..7
    int lane = e & 31;   // 0..31

    int c = expert_counts[e];
    expert_counts[e] = 0; // auto-clear for next layer!
    int nt_e = (c + TILE_M - 1) / TILE_M;

    int sc = c, sn = nt_e;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int tc = __shfl_up_sync(0xffffffff, sc, off);
        int tn = __shfl_up_sync(0xffffffff, sn, off);
        if (lane >= off) { sc += tc; sn += tn; }
    }
    __shared__ int sm_c_tot[8], sm_n_tot[8];
    __shared__ int sm_c_pre[8], sm_n_pre[8];
    if (lane == 31) { sm_c_tot[warp] = sc; sm_n_tot[warp] = sn; }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 8) ? sm_c_tot[lane] : 0;
        int wn = (lane < 8) ? sm_n_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int tc = __shfl_up_sync(0xffffffff, wc, off);
            int tn = __shfl_up_sync(0xffffffff, wn, off);
            if (lane >= off) { wc += tc; wn += tn; }
        }
        if (lane < 8) {
            sm_c_pre[lane] = wc - sm_c_tot[lane];
            sm_n_pre[lane] = wn - sm_n_tot[lane];
        }
    }
    __syncthreads();

    int off_e  = sm_c_pre[warp] + (sc - c);
    int toff_e = sm_n_pre[warp] + (sn - nt_e);
    expert_offsets[e] = off_e;
    expert_cursors[e] = off_e;

    for (int t = 0; t < nt_e; ++t) {
        int m_off = t * TILE_M;
        tiles[toff_e + t] = MoeWorkTile{e, off_e + m_off, min(TILE_M, c - m_off)};
    }
    if (e == 255) {
        expert_offsets[256] = off_e + c;
        *num_tiles_out = toff_e + nt_e;
    }
}

// Scatter (token_idx, weight) into sorted per-expert arrays
__global__ void k_moe_scatter_tokens(
    const int32_t* __restrict__ topk_idx,   // [T, 8]
    const float* __restrict__ topk_w,       // [T, 8]
    int32_t* __restrict__ expert_cursors,   // [256]
    int32_t* __restrict__ sorted_tok,       // [T*8]
    float* __restrict__ sorted_w,           // [T*8]
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 8) return;
    int t = idx >> 3;
    int e = topk_idx[idx];
    float w = topk_w[idx];
    int pos = atomicAdd(&expert_cursors[e], 1);
    sorted_tok[pos] = t;
    sorted_w[pos]   = w;
}

// Helper: unpack 16 NVFP4 weights (8 bytes = uint2) + UE4M3 scale * gscale -> 16 floats & FMA
// Fused SM120 NVFP4 Gate+Up+SwiGLU kernel (K=2048, N_inter=512 -> gate_up=[1024, 2048])
// Grid: (64, max_tiles_grid) or dynamic via num_tiles; blockDim = 256 (8 warps -> 8 inter channels/CTA)
// Each warp computes BOTH gate[n] and up[n] (n + 512) for all m_len <= TILE_M tokens in SMEM!
template <int TILE_M>
__global__ void k_moe_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ x,          // [T, 2048]
    const uint8_t* __restrict__ w_fp4,            // [256, 1024, 1024]
    const uint8_t* __restrict__ w_sf,             // [256, 1024, 128]
    const float* __restrict__ w_gs,               // [256]
    const MoeWorkTile* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_dev,
    const int32_t* __restrict__ sorted_tok,       // [T*8]
    __nv_bfloat16* __restrict__ act_out           // [T*8, 512]
) {
    constexpr int K = 2048;
    constexpr int INTER = 512;
    constexpr int WARPS = 8; // 8 channels per block -> 64 blocks along N

    int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_dev) return;
    MoeWorkTile tile = tiles[tile_idx];
    int e = tile.expert_id;
    int m_len = tile.m_len;

    // Load m_len input vectors [m_len, 2048] into SMEM (TILE_M=8 -> 32 KiB)
    __shared__ __nv_bfloat16 sm_x[TILE_M][K];
    for (int m = 0; m < m_len; ++m) {
        int tok = sorted_tok[tile.m_start + m];
        const uint4* src4 = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
        uint4* dst4 = reinterpret_cast<uint4*>(sm_x[m]);
        for (int i = threadIdx.x; i < K / 8; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS + warp; // 0..511
    if (n >= INTER) return;

    float gs = w_gs[e];
    size_t row_g = (size_t)e * 1024 + n;
    size_t row_u = (size_t)e * 1024 + (n + INTER);

    const uint2* fp4_g = reinterpret_cast<const uint2*>(w_fp4 + row_g * (K / 2));
    const uint2* fp4_u = reinterpret_cast<const uint2*>(w_fp4 + row_u * (K / 2));
    const uint8_t* sf_g = w_sf + row_g * (K / 16);
    const uint8_t* sf_u = w_sf + row_u * (K / 16);

    float acc_g[TILE_M];
    float acc_u[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    // 128 block-16 chunks along K=2048 -> 4 iterations of 32 lanes
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int blk = it * 32 + lane; // 0..127 (each blk = 16 elements along K)
        int k0 = blk * 16;

        // Decode 16 gate weights
        uint2 pg = fp4_g[blk];
        uint8_t sgr = sf_g[blk];
        float sg = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sgr)) * gs;

        uint2 pu = fp4_u[blk];
        uint8_t sur = sf_u[blk];
        float su = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sur)) * gs;

        float wg[16], wu[16];
        const uint8_t* bg = reinterpret_cast<const uint8_t*>(&pg);
        const uint8_t* bu = reinterpret_cast<const uint8_t*>(&pu);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            __half2_raw hg = __nv_cvt_fp4x2_to_halfraw2(bg[j], __NV_E2M1);
            half2 hgv = *reinterpret_cast<half2*>(&hg);
            wg[2 * j]     = __half2float(__low2half(hgv))  * sg;
            wg[2 * j + 1] = __half2float(__high2half(hgv)) * sg;

            __half2_raw hu = __nv_cvt_fp4x2_to_halfraw2(bu[j], __NV_E2M1);
            half2 huv = *reinterpret_cast<half2*>(&hu);
            wu[2 * j]     = __half2float(__low2half(huv))  * su;
            wu[2 * j + 1] = __half2float(__high2half(huv)) * su;
        }

        // Accumulate across m_len tokens in SMEM
        for (int m = 0; m < m_len; ++m) {
            const __nv_bfloat16* xm = &sm_x[m][k0];
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float xv = __bfloat162float(xm[j]);
                dg = fmaf(xv, wg[j], dg);
                du = fmaf(xv, wu[j], du);
            }
            acc_g[m] += dg;
            acc_u[m] += du;
        }
    }

    for (int m = 0; m < m_len; ++m) {
        float g = warp_reduce_sum(acc_g[m]);
        float u = warp_reduce_sum(acc_u[m]);
        if (lane == 0) {
            act_out[(size_t)(tile.m_start + m) * INTER + n] = __float2bfloat16(silu_f(g) * u);
        }
    }
}

// Fused SM120 NVFP4 Down + Weighted Scatter-Add into FP32 moe_accum [T, 2048]
// K = 512 (32 lanes x 16 elems = 1 iteration!!), N = 2048
template <int TILE_M>
__global__ void k_moe_nvfp4_down_scatter(
    const __nv_bfloat16* __restrict__ act_in,     // [T*8, 512]
    const uint8_t* __restrict__ w_fp4,            // [256, 2048, 256]
    const uint8_t* __restrict__ w_sf,             // [256, 2048, 32]
    const float* __restrict__ w_gs,               // [256]
    const MoeWorkTile* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles_dev,
    const int32_t* __restrict__ sorted_tok,       // [T*8]
    const float* __restrict__ sorted_w,           // [T*8]
    float* __restrict__ moe_accum                 // [T, 2048] (zeroed before launch)
) {
    constexpr int K = 512;
    constexpr int N = 2048;
    constexpr int WARPS = 8; // 8 output dims/block -> 256 blocks along N

    int tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_dev) return;
    MoeWorkTile tile = tiles[tile_idx];
    int e = tile.expert_id;
    int m_len = tile.m_len;

    // Load m_len act vectors [m_len, 512] into SMEM (TILE_M=8 -> 8 KiB)
    __shared__ __nv_bfloat16 sm_a[TILE_M][K];
    __shared__ int32_t sm_tok[TILE_M];
    __shared__ float sm_rw[TILE_M];
    if (threadIdx.x < m_len) {
        sm_tok[threadIdx.x] = sorted_tok[tile.m_start + threadIdx.x];
        sm_rw[threadIdx.x]  = sorted_w[tile.m_start + threadIdx.x];
    }
    for (int m = 0; m < m_len; ++m) {
        const uint4* src4 = reinterpret_cast<const uint4*>(act_in + (size_t)(tile.m_start + m) * K);
        uint4* dst4 = reinterpret_cast<uint4*>(sm_a[m]);
        for (int i = threadIdx.x; i < K / 8; i += blockDim.x) dst4[i] = src4[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS + warp; // 0..2047
    if (n >= N) return;

    float gs = w_gs[e];
    size_t row = (size_t)e * N + n;
    uint2 p = reinterpret_cast<const uint2*>(w_fp4 + row * (K / 2))[lane];
    uint8_t sr = w_sf[row * (K / 16) + lane];
    float sc = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(&sr)) * gs;

    float wv[16];
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&p);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(bp[j], __NV_E2M1);
        half2 hv = *reinterpret_cast<half2*>(&hr);
        wv[2 * j]     = __half2float(__low2half(hv))  * sc;
        wv[2 * j + 1] = __half2float(__high2half(hv)) * sc;
    }

    int k0 = lane * 16;
    for (int m = 0; m < m_len; ++m) {
        const __nv_bfloat16* am = &sm_a[m][k0];
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            dot = fmaf(__bfloat162float(am[j]), wv[j], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            atomicAdd(&moe_accum[(size_t)sm_tok[m] * N + n], dot * sm_rw[m]);
        }
    }
}

// Shared expert SwiGLU: act[t, d] = silu(gu[t, d]) * gu[t, d + 512], vectorized uint4 + optional absmax
__global__ void k_shared_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gu, // [T, 1024]
    __nv_bfloat16* __restrict__ act,      // [T, 512]
    int T,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    size_t tot8 = (size_t)T * 64; // 512 / 8 = 64 vecs per row
    uint4* act4 = reinterpret_cast<uint4*>(act);
    float am = 0.0f;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot8; idx += (size_t)gridDim.x * blockDim.x) {
        int t  = (int)(idx >> 6);
        int d8 = (int)(idx & 63);
        const uint4* row4 = reinterpret_cast<const uint4*>(gu + (size_t)t * 1024);
        uint4 gv = row4[d8];
        uint4 uv = row4[d8 + 64];
        uint4 ov;
        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
        const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
        __nv_bfloat16* ob       = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = silu_f(__bfloat162float(gb[j])) * __bfloat162float(ub[j]);
            am = fmaxf(am, fabsf(fv));
            ob[j] = __float2bfloat16(fv);
        }
        act4[idx] = ov;
    }
    if (out_amax_u32) {
        __shared__ float sm_am[32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        am = warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (warp == 0) {
            am = (lane < (blockDim.x >> 5)) ? sm_am[lane] : 0.0f;
            am = warp_reduce_max(am);
            if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
        }
    }
}

// Fast MoE Epilogue (reads precomputed scalar sh_gate_f32 -> ZERO d_norm_h re-read! Supports FP32 or FP16 accum!)
template <bool AccumFp16 = false>
__global__ void k_moe_epilogue_fast_bf16(
    __nv_bfloat16* __restrict__ x,               // [T, 2048] residual in/out
    void* __restrict__ moe_accum_raw,            // [T, 2048] FP32 or FP16 (__half)
    const __nv_bfloat16* __restrict__ sh_out,    // [T, 2048]
    const float* __restrict__ sh_gate_f32,       // [T] precomputed sigmoid gate
    int T,
    bool clear_accum = false
) {
    int t = blockIdx.x;
    int i = threadIdx.x; // 0..255 -> 8 elements/thread = 2048 exact!
    if (t >= T) return;

    float sg = sh_gate_f32[t];
    size_t idx = (size_t)t * 256 + i;
    uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    uint4 sv = reinterpret_cast<const uint4*>(sh_out)[idx];
    float af[8];
    if constexpr (AccumFp16) {
        uint4* acc_u4 = reinterpret_cast<uint4*>(moe_accum_raw);
        uint4 av = acc_u4[idx];
        if (clear_accum) acc_u4[idx] = make_uint4(0u, 0u, 0u, 0u);
        const half2* ah = reinterpret_cast<const half2*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __half22float2(ah[j]);
            af[2 * j + 0] = f2.x; af[2 * j + 1] = f2.y;
        }
    } else {
        float4* acc4 = reinterpret_cast<float4*>(moe_accum_raw);
        float4 a0 = acc4[idx * 2];
        float4 a1 = acc4[idx * 2 + 1];
        if (clear_accum) {
            acc4[idx * 2]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            acc4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        af[0] = a0.x; af[1] = a0.y; af[2] = a0.z; af[3] = a0.w;
        af[4] = a1.x; af[5] = a1.y; af[6] = a1.z; af[7] = a1.w;
    }
    __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
    const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = __bfloat162float(xb[j]) + af[j] + sg * __bfloat162float(sb[j]);
        xb[j] = __float2bfloat16(v);
    }
    reinterpret_cast<uint4*>(x)[idx] = xv;
}

// On-GPU Load-Time MXFP8 (UE8M0, block-32) -> NVFP4 (UE4M3, block-16, 128x4 swizzled) Converter
// Used for optional --lm-head-nvfp4 (-238 MiB VRAM & -238 MB/step weight read, in-place zero extra VRAM!)
__global__ void k_mxfp8_amax_kernel(
    const uint8_t* __restrict__ src_fp8, // [N, K]
    const uint8_t* __restrict__ src_sf,  // 128x4 swizzled UE8M0
    int N, int K, uint32_t* __restrict__ out_amax_u32
) {
    int num_kb32 = K >> 5;
    size_t tot_blk = static_cast<size_t>(N) * num_kb32;
    float am = 0.0f;
    for (size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x; blk < tot_blk; blk += (size_t)gridDim.x * blockDim.x) {
        int row = (int)(blk / num_kb32);
        int kb  = (int)(blk - (size_t)row * num_kb32);
        uint32_t exp_b = src_sf[sf_offset_128x4(row, kb, num_kb32)];
        float sc = __uint_as_float(exp_b << 23);
        const uint8_t* s = src_fp8 + (size_t)row * K + kb * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            __nv_fp8_e4m3 q; q.__x = s[j];
            am = fmaxf(am, fabsf((float)q * sc));
        }
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    am = warp_reduce_max(am);
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        am = warp_reduce_max(am);
        if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
    }
}

__global__ void k_mxfp8_to_nvfp4_swz_rows(
    const uint8_t* __restrict__ src_fp8, // [N_chunk, K] (row offset r0 inside full N)
    const uint8_t* __restrict__ src_sf,  // full 128x4 swizzled UE8M0
    uint8_t* __restrict__ dst_fp4,       // [N_chunk, K/2]
    uint8_t* __restrict__ dst_sf,        // [N_chunk, ...] 128x4 swizzled UE4M3 (row 0 = r0!)
    int r0, int N_chunk, int K, float gs
) {
    int num_kb32 = K >> 5;
    int num_kb16 = K >> 4;
    size_t blk16 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk16 >= (size_t)N_chunk * num_kb16) return;
    int lr = (int)(blk16 / num_kb16);
    int kb16 = (int)(blk16 - (size_t)lr * num_kb16);
    int gr = r0 + lr;
    uint32_t exp_b = src_sf[sf_offset_128x4(gr, kb16 >> 1, num_kb32)];
    float sc = __uint_as_float(exp_b << 23);
    const uint8_t* s = src_fp8 + (size_t)lr * K + kb16 * 16;
    float v[16], am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        __nv_fp8_e4m3 q; q.__x = s[j];
        v[j] = (float)q * sc;
        am = fmaxf(am, fabsf(v[j]));
    }
    uint8_t sf_raw = 0; float inv_eff = 0.0f;
    if (am > 1e-30f && gs > 1e-30f) {
        __nv_fp8_e4m3 sf8(fminf(am / (6.0f * gs), 448.0f));
        sf_raw = sf8.__x ? sf8.__x : 1; sf8.__x = sf_raw;
        inv_eff = 1.0f / ((float)sf8 * gs);
    }
    dst_sf[sf_offset_128x4(lr, kb16, num_kb16)] = sf_raw;
    uint8_t* d = dst_fp4 + (size_t)lr * (K >> 1) + kb16 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = __nv_cvt_float2_to_fp4x2(make_float2(v[2*j] * inv_eff, v[2*j+1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

// Legacy Fused MoE Epilogue (kept for test_sanitizer compatibility)
//   Eliminates 40x N=1 cuBLASLt GEMMs AND 40x cudaMemsetAsync(d_moe_accum_dec_) during Decode!
__global__ void k_moe_epilogue_bf16(
    __nv_bfloat16* __restrict__ x,               // [T, 2048] residual in/out
    float* __restrict__ moe_accum,               // [T, 2048] (auto-cleared when clear_accum=true!)
    const __nv_bfloat16* __restrict__ sh_out,    // [T, 2048]
    const __half* __restrict__ norm_x_fp16,      // [T, 2048] native FP16 (L2-hot!)
    const __half* __restrict__ sh_gate_w_fp16,   // [2048] native FP16 (L1-hot!)
    int T,
    bool clear_accum = false
) {
    int t = blockIdx.x;
    int i = threadIdx.x; // 0..255 -> 8 elements/thread = 2048 exact!
    if (t >= T) return;

    uint4 nv = reinterpret_cast<const uint4*>(norm_x_fp16 + (size_t)t * 2048)[i];
    uint4 wv = reinterpret_cast<const uint4*>(sh_gate_w_fp16)[i];
    const half2* nh = reinterpret_cast<const half2*>(&nv);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 nf = __half22float2(nh[j]);
        float2 wf = __half22float2(wh[j]);
        dot = fmaf(nf.x, wf.x, fmaf(nf.y, wf.y, dot));
    }

    __shared__ float sm_dot[8], sm_sg;
    int lane = i & 31, warp = i >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) sm_dot[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm_dot[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_sg = sigmoid_f(s);
    }
    __syncthreads();
    float sg = sm_sg;

    size_t idx = (size_t)t * 256 + i;
    uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    uint4 sv = reinterpret_cast<const uint4*>(sh_out)[idx];
    float4* acc4 = reinterpret_cast<float4*>(moe_accum);
    float4 a0 = acc4[idx * 2];
    float4 a1 = acc4[idx * 2 + 1];
    if (clear_accum) {
        acc4[idx * 2]     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc4[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
    const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
    float af[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = __bfloat162float(xb[j]) + af[j] + sg * __bfloat162float(sb[j]);
        xb[j] = __float2bfloat16(v);
    }
    reinterpret_cast<uint4*>(x)[idx] = xv;
}

// ============================================================================
// 4. Final Zero-Centered RMSNorm -> Dynamic FP8 (+ Optional Ring-Head Advance!)
// ============================================================================
__global__ void k_final_rmsnorm_zc_to_fp8(
    const __nv_bfloat16* __restrict__ x, // [B, 2048]
    const __nv_bfloat16* __restrict__ w, // [2048] zero-centered
    __nv_fp8_e4m3* __restrict__ out_fp8, // [B, 2048]
    float* __restrict__ out_sc,          // [B]
    int B, float eps,
    const int32_t* __restrict__ seq_slots = nullptr,
    int32_t* __restrict__ conv_ring_head = nullptr
) {
    int b = blockIdx.x;
    if (b >= B) return;
    if (threadIdx.x == 0 && conv_ring_head && seq_slots) {
        int slot = seq_slots[b];
        int h = conv_ring_head[slot];
        conv_ring_head[slot] = (h == 2) ? 0 : (h + 1);
    }
    const __nv_bfloat16* xr = x + (size_t)b * 2048;
    __nv_fp8_e4m3* yr = out_fp8 + (size_t)b * 2048;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    __shared__ float sm_sq[32], sm_inv_rms;
    __shared__ float sm_amax[32], sm_sc; // separate SMEM -> zero WAR race!
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        sq = (lane < (blockDim.x >> 5)) ? sm_sq[lane] : 0.0f;
        sq = warp_reduce_sum(sq);
        if (lane == 0) sm_inv_rms = rsqrtf(sq / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = sm_inv_rms;

    float amax = 0.0f;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv_rms * (1.0f + __bfloat162float(w[d]));
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) sm_amax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (blockDim.x >> 5)) ? sm_amax[lane] : 0.0f;
        amax = warp_reduce_max(amax);
        if (lane == 0) sm_sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    }
    __syncthreads();
    float sc = sm_sc;
    float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) out_sc[b] = sc;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv_rms * (1.0f + __bfloat162float(w[d])) * inv_sc;
        yr[d] = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
    }
}

// Chunked vocab argmax with per-row weight scale (vectorized uint4 + float4!)
__global__ void k_chunked_argmax_fp8head(
    const __nv_bfloat16* __restrict__ raw_logits, // [B, chunk_v]
    const float* __restrict__ w_sc,               // [chunk_v]
    const float* __restrict__ x_sc,               // [B]
    int32_t* __restrict__ best_id,                // [B]
    float* __restrict__ best_val,                 // [B]
    float* __restrict__ out_logits_full,          // optional [B, V_total] or nullptr
    int B, int chunk_v, int v_offset, int V_total
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* row = raw_logits + (size_t)b * chunk_v;
    float xs = x_sc[b];
    float mx = -1e30f;
    int mid = -1;
    int cv8 = chunk_v >> 3;
    const uint4* r4 = reinterpret_cast<const uint4*>(row);
    const float4* s4 = reinterpret_cast<const float4*>(w_sc);
    for (int i = threadIdx.x; i < cv8; i += blockDim.x) {
        uint4 rv = r4[i];
        float4 w0 = s4[i * 2];
        float4 w1 = s4[i * 2 + 1];
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
        float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        int base_v = i * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float lgt = __bfloat162float(rb[j]) * ws[j] * xs;
            if (out_logits_full) out_logits_full[(size_t)b * V_total + (v_offset + base_v + j)] = lgt;
            if (lgt > mx) { mx = lgt; mid = v_offset + base_v + j; }
        }
    }
    for (int v = cv8 * 8 + threadIdx.x; v < chunk_v; v += blockDim.x) {
        float lgt = __bfloat162float(row[v]) * w_sc[v] * xs;
        if (out_logits_full) out_logits_full[(size_t)b * V_total + (v_offset + v)] = lgt;
        if (lgt > mx) { mx = lgt; mid = v_offset + v; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int   oi = __shfl_xor_sync(0xffffffff, mid, off);
        if (ov > mx || (ov == mx && oi < mid)) { mx = ov; mid = oi; }
    }
    if (lane == 0) { sm_v[warp] = mx; sm_i[warp] = mid; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        mx  = (lane < nw) ? sm_v[lane] : -1e30f;
        mid = (lane < nw) ? sm_i[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, mx, off);
            int   oi = __shfl_xor_sync(0xffffffff, mid, off);
            if (ov > mx || (ov == mx && oi < mid)) { mx = ov; mid = oi; }
        }
        if (lane == 0) {
            if (v_offset == 0 || mx > best_val[b]) {
                best_val[b] = mx;
                best_id[b]  = mid;
            }
        }
    }
}

// ============================================================================
// 4. V13 Mid-Layer 4x Vision Token Pruning / Spatial Merging Kernels
// ============================================================================

// Compact/pool BF16 hidden states [T_full, 2048] -> [T_pruned, 2048] + Canvas M-RoPE positions
// Grid: T_pruned, Block: 256 (1 uint4 = 8 BF16 per thread -> 256 * 8 = 2048)
__global__ void k_vis_prune_compact(
    const __nv_bfloat16* __restrict__ src_x,   // [T_full, 2048]
    const int32_t* __restrict__ src_pt,        // [T_full]
    const int32_t* __restrict__ src_ph,        // [T_full]
    const int32_t* __restrict__ src_pw,        // [T_full]
    const VisPruneOp* __restrict__ ops,        // [T_pruned]
    __nv_bfloat16* __restrict__ dst_x,         // [T_pruned, 2048]
    int32_t* __restrict__ dst_pt,              // [T_pruned]
    int32_t* __restrict__ dst_ph,              // [T_pruned]
    int32_t* __restrict__ dst_pw,              // [T_pruned]
    int T_pruned
) {
    int o = blockIdx.x;
    if (o >= T_pruned) return;
    VisPruneOp op = ops[o];
    int d8 = threadIdx.x; // 0..255
    uint4* dst4 = reinterpret_cast<uint4*>(dst_x + (size_t)o * 2048);
    if (op.cnt == 1) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_x + (size_t)op.src[0] * 2048);
        dst4[d8] = s4[d8];
    } else {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int c = op.cnt;
        for (int k = 0; k < c; ++k) {
            uint4 v = reinterpret_cast<const uint4*>(src_x + (size_t)op.src[k] * 2048)[d8];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __bfloat1622float2(b2[j]);
                acc[2 * j + 0] += f2.x;
                acc[2 * j + 1] += f2.y;
            }
        }
        float inv_c = 1.0f / (float)c;
        uint4 out_v;
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob2[j] = __floats2bfloat162_rn(acc[2 * j + 0] * inv_c, acc[2 * j + 1] * inv_c);
        }
        dst4[d8] = out_v;
    }
    if (threadIdx.x == 0) {
        int s0 = op.src[0];
        dst_pt[o] = src_pt[s0];
        dst_ph[o] = src_ph[s0];
        dst_pw[o] = src_pw[s0];
    }
}

// FastV FA attention-affinity scorer (runs right after k_fa_qkv_norm_mrope_kvwrite in FA layer L_drop-1)
// Scores each vision token by cross-head mean dot(Q_last_prompt_tok, K_t) across all 16 Q heads!
// Grid: T_full, Block: 256 (1 thread per head_dim d=0..255)
template <typename KVType>
__global__ void k_vis_fastv_score_fa(
    const __nv_bfloat16* __restrict__ fa_q,    // [T_full, 16, 256]
    const KVType* __restrict__ k_cache,        // [num_pages, page_size, 2, 256]
    const int32_t* __restrict__ kv_pg,         // [T_full]
    const int32_t* __restrict__ kv_po,         // [T_full]
    const uint8_t* __restrict__ is_vis,        // [T_full]
    const int32_t* __restrict__ tok_seq,       // [T_full]
    const int32_t* __restrict__ seq_starts,    // [B]
    const int32_t* __restrict__ seq_lens,      // [B]
    float* __restrict__ scores,                // [T_full]
    int T_full, int page_size
) {
    int t = blockIdx.x;
    if (t >= T_full) return;
    if (!is_vis[t]) {
        if (threadIdx.x == 0) scores[t] = 1e9f;
        return;
    }
    int d = threadIdx.x; // 0..255
    int b = tok_seq[t];
    int q_tok = seq_starts[b] + seq_lens[b] - 1;
    size_t k_base = ((size_t)kv_pg[t] * page_size + kv_po[t]) * (2 * 256);
    float k0, k1;
    if constexpr (std::is_same_v<KVType, __nv_fp8_e4m3>) {
        k0 = (float)k_cache[k_base + d];
        k1 = (float)k_cache[k_base + 256 + d];
    } else {
        k0 = __bfloat162float(k_cache[k_base + d]);
        k1 = __bfloat162float(k_cache[k_base + 256 + d]);
    }
    const __nv_bfloat16* qp = fa_q + (size_t)q_tok * 4096 + d;
    float acc = 0.0f;
    #pragma unroll
    for (int h = 0; h < 8; ++h) acc += __bfloat162float(qp[h * 256]) * k0;
    #pragma unroll
    for (int h = 8; h < 16; ++h) acc += __bfloat162float(qp[h * 256]) * k1;

    __shared__ float sm[8];
    int lane = d & 31, warp = d >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) scores[t] = v * (1.0f / 256.0f);
    }
}

// FastV L2-energy scorer when pruning right after a GDN layer (no FA attention matrix available)
// Grid: T_full, Block: 256
__global__ void k_vis_fastv_score_norm(
    const __nv_bfloat16* __restrict__ x,       // [T_full, 2048]
    const uint8_t* __restrict__ is_vis,        // [T_full]
    float* __restrict__ scores,                // [T_full]
    int T_full
) {
    int t = blockIdx.x;
    if (t >= T_full) return;
    if (!is_vis[t]) {
        if (threadIdx.x == 0) scores[t] = 1e9f;
        return;
    }
    uint4 v = reinterpret_cast<const uint4*>(x + (size_t)t * 2048)[threadIdx.x];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(b2[j]);
        sq += f2.x * f2.x + f2.y * f2.y;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) scores[t] = s;
    }
}

// FastV exact deterministic-count Top-K order-preserving VisPruneOp builder (ZERO GPU->CPU sync!)
// Grid: B (1 CTA per sequence in chunk), Block: 256
__global__ void k_vis_fastv_build_ops(
    const float* __restrict__ scores,          // [T_full]
    const uint8_t* __restrict__ is_vis,        // [T_full]
    const int32_t* __restrict__ seq_starts,    // [B]
    const int32_t* __restrict__ seq_lens,      // [B]
    const int32_t* __restrict__ pruned_starts, // [B]
    const int32_t* __restrict__ seq_keep_vis,  // [B]
    uint8_t* __restrict__ keep_flag,           // [T_full] per-seq disjoint scratch
    VisPruneOp* __restrict__ ops,              // [T_pruned]
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int s0 = seq_starts[b];
    int len = seq_lens[b];
    int p0 = pruned_starts[b];
    int n_keep = seq_keep_vis[b];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    // 1. Find min/max score over vision tokens in [s0, s0 + len)
    float lmin = 1e30f, lmax = -1e30f;
    for (int t = threadIdx.x; t < len; t += 256) {
        if (is_vis[s0 + t]) {
            float sc = scores[s0 + t];
            lmin = fminf(lmin, sc);
            lmax = fmaxf(lmax, sc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffff, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, off));
    }
    __shared__ float sm_min[8], sm_max[8], sm_lo, sm_hi;
    __shared__ int32_t sm_cnt[8], sm_tot;
    if (lane == 0) { sm_min[warp] = lmin; sm_max[warp] = lmax; }
    __syncthreads();
    if (warp == 0) {
        float mn = (lane < 8) ? sm_min[lane] : 1e30f;
        float mx = (lane < 8) ? sm_max[lane] : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffff, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        }
        if (lane == 0) { sm_lo = mn; sm_hi = mx; }
    }
    __syncthreads();
    float lo = sm_lo, hi = sm_hi;

    // 2. 28-step binary search for threshold hi such that count(score > hi) <= n_keep <= count(score >= lo)
    if (n_keep > 0 && hi > lo) {
        for (int it = 0; it < 28; ++it) {
            float mid = 0.5f * (lo + hi);
            int c = 0;
            for (int t = threadIdx.x; t < len; t += 256) {
                if (is_vis[s0 + t] && scores[s0 + t] > mid) ++c;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xffffffff, c, off);
            if (lane == 0) sm_cnt[warp] = c;
            __syncthreads();
            if (warp == 0) {
                int tot = (lane < 8) ? sm_cnt[lane] : 0;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
                if (lane == 0) sm_tot = tot;
            }
            __syncthreads();
            if (sm_tot > n_keep) lo = mid; else hi = mid;
            __syncthreads();
        }
    }

    // 3. Mark strictly-greater vision tokens in parallel and count strict_gt
    int scnt = 0;
    for (int t = threadIdx.x; t < len; t += 256) {
        uint8_t k = (n_keep > 0 && is_vis[s0 + t] && scores[s0 + t] > hi) ? 1 : 0;
        keep_flag[s0 + t] = k;
        scnt += k;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) scnt += __shfl_xor_sync(0xffffffff, scnt, off);
    if (lane == 0) sm_cnt[warp] = scnt;
    __syncthreads();
    if (warp == 0) {
        int tot = (lane < 8) ? sm_cnt[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
        if (lane == 0) sm_tot = tot;
    }
    __syncthreads();

    // 4. Thread 0 resolves exact ties and emits ops in ascending original token order
    if (threadIdx.x == 0) {
        int need = n_keep - sm_tot;
        if (need > 0) {
            for (int t = 0; t < len && need > 0; ++t) {
                if (is_vis[s0 + t] && !keep_flag[s0 + t] && scores[s0 + t] >= lo) {
                    keep_flag[s0 + t] = 1;
                    --need;
                }
            }
            for (int t = 0; t < len && need > 0; ++t) {
                if (is_vis[s0 + t] && !keep_flag[s0 + t]) {
                    keep_flag[s0 + t] = 1;
                    --need;
                }
            }
        }
        int out_pos = 0;
        for (int t = 0; t < len; ++t) {
            if (!is_vis[s0 + t] || keep_flag[s0 + t]) {
                VisPruneOp op;
                op.src[0] = s0 + t;
                op.src[1] = op.src[2] = op.src[3] = 0;
                op.cnt = 1;
                ops[p0 + out_pos++] = op;
            }
        }
    }
}

} // namespace mc
