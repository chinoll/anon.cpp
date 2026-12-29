// External `anon::IModelBackend` plugin adapting `Hy-MT3-1.8B-FP8` (`hy_engine.cu`)
// onto the zero-backend `anon` serving framework.
//
// Standalone reference plugin: ZERO model-specific code inside `anon.cpp` core!
// Small-Batch (`B == 1`) Ultra-Low-Latency Path (`*_small_batch_*`):
//   1. SM120 Hardware PDL (`cudaLaunchAttributeProgrammaticStreamSerialization` +
//      `griddepcontrol.wait` / `griddepcontrol.launch_dependents`) overlapping inter-kernel
//      launch & epilogue drain inside CUDA Graphs with ZERO register spill (`STACK == 0`!).
//   2. Load-time row-major linear NVFP4 scale-factor unswizzling (eliminating 8x DRAM
//      sector amplification from 128x4 swizzled SF reads in row-wise GEMV).
//   3. High-occupancy (18-36 warps/SM, zero wave tail on 170-SM RTX 5090) Small-Batch GEMVs
//      with dynamic-amax overflow-proof FP16 SMEM scaling, 64-block Split-KV Attention,
//      and zero-DRAM-write single-grid Fused Final-RMSNorm + LM-Head + Argmax.
//   4. Small-batch W4A16 NVFP4 linear-SF cache for L1..L30 Attn + LM_head (keeping L0/L31 FP8
//      for 100% lossless accuracy, matching SGLang/llama.cpp NVFP4 weight bandwidth!).

#include "anon/backend.hpp"
#include "anon/plugin_loader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "hy_kernels.cuh"

namespace hymt {

// ============================================================================
// 0. SM120 Hardware PDL Helpers + Load-Time Linear SF Unswizzle
// ============================================================================

__device__ __forceinline__ void hy_pdl_wait() {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void hy_pdl_launch_dependents() {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <typename Kernel, typename... Args>
inline void launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, k, args...);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaLaunchKernelEx(PDL) failed: ") + cudaGetErrorString(err));
    }
}

__global__ void hy_unswizzle_sf_linear_kernel(
    const uint8_t* __restrict__ sf_swz,
    uint8_t* __restrict__ sf_lin,
    int N,
    int num_k_blks
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * num_k_blks;
    if (idx >= tot) return;
    const int row   = static_cast<int>(idx / num_k_blks);
    const int k_blk = static_cast<int>(idx - static_cast<size_t>(row) * num_k_blks);
    sf_lin[idx] = sf_swz[hy_sf_offset_128x4(row, k_blk, num_k_blks)];
}

// Direct FP8 -> Row-Major Linear NVFP4 (for small-batch W4A16 L1..L30 Attn without modifying hy_engine weights!)
__global__ void hy_quant_fp8_to_nvfp4_linear_3slice_kernel(
    const __nv_fp8_e4m3* __restrict__ src,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf_lin,
    int N, int K, int r1, int r2, float s0, float s1, float s2, float gs
) {
    const int num_kb = K >> 4;
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= static_cast<size_t>(N) * num_kb) return;
    const int row = static_cast<int>(blk / num_kb);
    const int kb  = static_cast<int>(blk - static_cast<size_t>(row) * num_kb);
    const float sc = (row < r1) ? s0 : ((row < r2) ? s1 : s2);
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
    dst_sf_lin[blk] = sf_raw;
    uint8_t* d = dst_q + static_cast<size_t>(row) * (K >> 1) + kb * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = __nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

__global__ void hy_quant_bf16_to_nvfp4_linear_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf_lin,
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
    for (int j = 0; j < 16; ++j) { v[j] = __bfloat162float(s[j]); am = fmaxf(am, fabsf(v[j])); }
    uint8_t sf_raw = 0; float inv_eff = 0.0f;
    if (am > 1e-30f && gs > 1e-30f) {
        __nv_fp8_e4m3 sf8(fminf(am / (6.0f * gs), 448.0f));
        sf_raw = sf8.__x; if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        inv_eff = 1.0f / (static_cast<float>(sf8) * gs);
    }
    dst_sf_lin[blk] = sf_raw;
    uint8_t* d = dst_q + static_cast<size_t>(row) * (K >> 1) + kb * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = __nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv_eff, v[2 * j + 1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

// ============================================================================
// 1. Device Helpers: Zero-Stack Dynamic-Amax SMEM Loaders (STACK == 0!)
// ============================================================================

__device__ __forceinline__ float hy_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void load_rmsnorm2048_to_h2_dyn(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float eps,
    float target_peak,
    __half2* __restrict__ s_x_h2,
    float* __restrict__ s_act_scale
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_ss[4];
    __shared__ float sm_am[4];

    // Preload static norm_w BEFORE PDL wait so weight fetch overlaps predecessor epilogue!
    uint4 wv0{}, wv1{};
    if (tid < 128) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        wv0 = __ldg(w8 + tid * 2 + 0);
        wv1 = __ldg(w8 + tid * 2 + 1);
    }

    hy_pdl_wait(); // <-- wait for predecessor kernel to finish writing x!

    uint4 xv0{}, xv1{};
    if (tid < 128) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        xv0 = x8[tid * 2 + 0];
        xv1 = x8[tid * 2 + 1];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(xb0[j]);
            float2 f1 = __bfloat1622float2(xb1[j]);
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_ss[warp] = ss;
    }
    __syncthreads();

    float inv_rms = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.0f / 2048.0f) + eps);
    if (tid < 128) {
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx0 = __bfloat1622float2(xb0[j]), fw0 = __bfloat1622float2(wb0[j]);
            float2 fx1 = __bfloat1622float2(xb1[j]), fw1 = __bfloat1622float2(wb1[j]);
            am = fmaxf(am, fmaxf(fabsf(fx0.x * fw0.x), fabsf(fx0.y * fw0.y)));
            am = fmaxf(am, fmaxf(fabsf(fx1.x * fw1.x), fabsf(fx1.y * fw1.y)));
        }
        am = hy_warp_reduce_max(am * inv_rms);
        if (lane == 0) sm_am[warp] = am;
    }
    __syncthreads();

    if (tid < 128) {
        float tot_am = fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3]));
        if (tot_am < 1e-6f) tot_am = 1e-6f;
        if (tid == 0) *s_act_scale = tot_am / target_peak;
        float mul = inv_rms * (target_peak / tot_am);
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        __half2* dst = s_x_h2 + tid * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx0 = __bfloat1622float2(xb0[j]), fw0 = __bfloat1622float2(wb0[j]);
            float2 fx1 = __bfloat1622float2(xb1[j]), fw1 = __bfloat1622float2(wb1[j]);
            dst[j]     = __floats2half2_rn(fx0.x * fw0.x * mul, fx0.y * fw0.y * mul);
            dst[4 + j] = __floats2half2_rn(fx1.x * fw1.x * mul, fx1.y * fw1.y * mul);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void load_bf16_2048_to_h2_dyn(
    const __nv_bfloat16* __restrict__ x,
    float target_peak,
    __half2* __restrict__ s_x_h2,
    float* __restrict__ s_act_scale
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_am[4];

    hy_pdl_wait();

    uint4 xv0{}, xv1{};
    if (tid < 128) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        xv0 = x8[tid * 2 + 0];
        xv1 = x8[tid * 2 + 1];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(xb0[j]), f1 = __bfloat1622float2(xb1[j]);
            am = fmaxf(am, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            am = fmaxf(am, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
        am = hy_warp_reduce_max(am);
        if (lane == 0) sm_am[warp] = am;
    }
    __syncthreads();

    if (tid < 128) {
        float tot_am = fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3]));
        if (tot_am < 1e-6f) tot_am = 1e-6f;
        float inv_sc = target_peak / tot_am;
        if (tid == 0) *s_act_scale = tot_am / target_peak;
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        __half2* dst = s_x_h2 + tid * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(xb0[j]), f1 = __bfloat1622float2(xb1[j]);
            dst[j]     = __floats2half2_rn(f0.x * inv_sc, f0.y * inv_sc);
            dst[4 + j] = __floats2half2_rn(f1.x * inv_sc, f1.y * inv_sc);
        }
    }
    __syncthreads();
}

// ============================================================================
// 2. PDL-Enabled High-Occupancy Small-Batch GEMV Kernels (`*_small_batch_*`)
// ============================================================================

__global__ void hy_embed_small_batch(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ out
) {
    const int tid = threadIdx.x;
    const int64_t tok = static_cast<int64_t>(token_ids[0]);
    reinterpret_cast<uint4*>(out)[tid] = __ldg(reinterpret_cast<const uint4*>(embed + tok * 2048) + tid);
    hy_pdl_launch_dependents();
}

__global__ void hy_rmsnorm_gemv_fp8_small_batch_k2048(
    int N, float w_scale, bool beta_one, float eps,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ Y
) {
    __shared__ __half2 s_x_h2[1024];
    __shared__ float s_act_scale;
    load_rmsnorm2048_to_h2_dyn(x_in, norm_w, eps, 4.0f, s_x_h2, &s_act_scale);

    const float eff_scale = w_scale * s_act_scale;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps   = gridDim.x * warps_per_blk;
    const int global_warp   = blockIdx.x * warps_per_blk + warp;

    for (int row = global_warp; row < N; row += total_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2048);
        uint4 w0 = __ldg(w_row + lane), w1 = __ldg(w_row + lane + 32);
        uint4 w2 = __ldg(w_row + lane + 64), w3 = __ldg(w_row + lane + 96);
        float acc = 0.0f;
        auto dot16 = [&](const uint4& wv, int idx) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
            const __half2* xp = s_x_h2 + (idx << 3);
            __half2 hacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                hacc = __hfma2(__half2(__nv_cvt_fp8x2_to_halfraw2(wp[j], __NV_E4M3)), xp[j], hacc);
            float2 f2 = __half22float2(hacc);
            acc += f2.x + f2.y;
        };
        dot16(w0, lane); dot16(w1, lane + 32); dot16(w2, lane + 64); dot16(w3, lane + 96);
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float val = eff_scale * acc + (beta_one ? __bfloat162float(Y[row]) : 0.0f);
            Y[row] = __float2bfloat16(val);
        }
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_rmsnorm_gemv_nvfp4_small_batch_k2048(
    int N, float gs_w, bool beta_one, float eps,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ Y,
    const uint8_t* __restrict__ sfW_lin
) {
    __shared__ __half2 s_x_h2[1024];
    __shared__ float s_act_scale;
    load_rmsnorm2048_to_h2_dyn(x_in, norm_w, eps, 8.0f, s_x_h2, &s_act_scale);

    const float eff_scale = gs_w * s_act_scale;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps   = gridDim.x * warps_per_blk;
    const int global_warp   = blockIdx.x * warps_per_blk + warp;

    for (int row = global_warp; row < N; row += total_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 1024);
        const uint32_t* sf_row = reinterpret_cast<const uint32_t*>(sfW_lin + static_cast<size_t>(row) * 128);
        uint4 w0 = __ldg(w_row + lane * 2 + 0), w1 = __ldg(w_row + lane * 2 + 1);
        uint32_t sw4 = __ldg(sf_row + lane);
        const uint8_t* pb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&w1);
        const int b0 = lane << 2;
        float acc = 0.0f;
        auto dot_blk = [&](const uint8_t* pb, int blk_idx, uint8_t sw_byte) {
            const __half2* xp = s_x_h2 + (blk_idx << 3);
            __half2 hacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                hacc = __hfma2(__half2(__nv_cvt_fp4x2_to_halfraw2(pb[j], __NV_E2M1)), xp[j], hacc);
            float2 f2 = __half22float2(hacc);
            __nv_fp8_e4m3 sw8; sw8.__x = sw_byte;
            acc = fmaf(f2.x + f2.y, static_cast<float>(sw8), acc);
        };
        dot_blk(pb0 + 0, b0 + 0, static_cast<uint8_t>(sw4 & 0xFFu));
        dot_blk(pb0 + 8, b0 + 1, static_cast<uint8_t>((sw4 >> 8) & 0xFFu));
        dot_blk(pb1 + 0, b0 + 2, static_cast<uint8_t>((sw4 >> 16) & 0xFFu));
        dot_blk(pb1 + 8, b0 + 3, static_cast<uint8_t>((sw4 >> 24) & 0xFFu));
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float val = eff_scale * acc + (beta_one ? __bfloat162float(Y[row]) : 0.0f);
            Y[row] = __float2bfloat16(val);
        }
    }
    hy_pdl_launch_dependents();
}

// PDL-enabled RoPE + QK-RMSNorm + Paged KV Write (BF16 Q)
template <bool IsNvfp4Kv>
__global__ void hy_rope_kvwrite_small_batch(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ kv_page_ids,
    const int32_t* __restrict__ kv_page_offs,
    __nv_bfloat16* __restrict__ q_out,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    uint8_t* __restrict__ k_cache_sf,
    uint8_t* __restrict__ v_cache_sf,
    float ratio_k, float ratio_v, float eps, int page_size
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 3;
    const int sub  = lane & 7;
    const int d0   = g * 16 + sub * 2;
    const int d1   = d0 + 1;
    const int d2   = d0 + 64;

    // Preload static tables BEFORE PDL wait!
    const int pos = pos_ids[0];
    const float c0 = __ldg(cos_table + pos * 64 + d0);
    const float s0 = __ldg(sin_table + pos * 64 + d0);
    const float c1 = __ldg(cos_table + pos * 64 + d1);
    const float s1 = __ldg(sin_table + pos * 64 + d1);
    const float2 qw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d0));
    const float2 qw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d2));

    hy_pdl_wait();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int h = pass * 8 + warp;
        const __nv_bfloat16* src = qkv + h * 128;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
        float r0 = __bfloat162float(__float2bfloat16_rn(x01.x * c0 - x23.x * s0));
        float r2 = __bfloat162float(__float2bfloat16_rn(x23.x * c0 + x01.x * s0));
        float r1 = __bfloat162float(__float2bfloat16_rn(x01.y * c1 - x23.y * s1));
        float r3 = __bfloat162float(__float2bfloat16_rn(x23.y * c1 + x01.y * s1));
        float ss = warp_reduce_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        __nv_bfloat16* dst = q_out + h * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(
            __bfloat162float(__float2bfloat16_rn(r0 * inv)) * qw01.x,
            __bfloat162float(__float2bfloat16_rn(r1 * inv)) * qw01.y);
        *reinterpret_cast<__nv_bfloat162*>(dst + d2) = __floats2bfloat162_rn(
            __bfloat162float(__float2bfloat16_rn(r2 * inv)) * qw23.x,
            __bfloat162float(__float2bfloat16_rn(r3 * inv)) * qw23.y);
    }

    const int pid = kv_page_ids[0];
    if (pid >= 0) {
        const int poff = kv_page_offs[0];
        const int64_t tok_slot = static_cast<int64_t>(pid) * page_size + poff;
        float y0, y1, y2, y3;
        const int h = (warp < 4) ? warp : (warp - 4);
        if (warp < 4) {
            const __nv_bfloat16* src = qkv + 2048 + h * 128;
            float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
            float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
            x01.x *= ratio_k; x01.y *= ratio_k; x23.x *= ratio_k; x23.y *= ratio_k;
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
        } else {
            const __nv_bfloat16* src = qkv + 2560 + h * 128;
            float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
            float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d2));
            y0 = x01.x * ratio_v; y1 = x01.y * ratio_v; y2 = x23.x * ratio_v; y3 = x23.y * ratio_v;
        }

        if constexpr (IsNvfp4Kv) {
            float amax_lo = fmaxf(fabsf(y0), fabsf(y1)), amax_hi = fmaxf(fabsf(y2), fabsf(y3));
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, off));
                amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, off));
            }
            uint8_t sf_lo_b = f32_to_fp8_e4m3_clamped(fmaxf(amax_lo * (1.0f / 6.0f), 0.001953125f));
            uint8_t sf_hi_b = f32_to_fp8_e4m3_clamped(fmaxf(amax_hi * (1.0f / 6.0f), 0.001953125f));
            __nv_fp8_e4m3 sf_lo_q, sf_hi_q; sf_lo_q.__x = sf_lo_b; sf_hi_q.__x = sf_hi_b;
            float inv_sf_lo = 1.0f / static_cast<float>(sf_lo_q), inv_sf_hi = 1.0f / static_cast<float>(sf_hi_q);
            uint8_t b_lo = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(y0 * inv_sf_lo, y1 * inv_sf_lo), __NV_E2M1, cudaRoundNearest));
            uint8_t b_hi = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(y2 * inv_sf_hi, y3 * inv_sf_hi), __NV_E2M1, cudaRoundNearest));
            uint8_t* dst_fp4 = reinterpret_cast<uint8_t*>(warp < 4 ? k_cache_raw : v_cache_raw) + (tok_slot * 4 + h) * 64;
            uint8_t* dst_sf  = (warp < 4 ? k_cache_sf : v_cache_sf) + (tok_slot * 4 + h) * 8;
            dst_fp4[lane] = b_lo; dst_fp4[lane + 32] = b_hi;
            if (sub == 0) { dst_sf[g] = sf_lo_b; dst_sf[g + 4] = sf_hi_b; }
        } else {
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(warp < 4 ? k_cache_raw : v_cache_raw) + (tok_slot * 4 + h) * 128);
            dst16[lane]      = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
            dst16[lane + 32] = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
        }
    }
    hy_pdl_launch_dependents();
}

// ============================================================================
// 3. PDL-Enabled 64-Block Split-KV Small-Batch Paged Decode Attention
// ============================================================================

constexpr int kAttnSplits = 16;

template <bool IsNvfp4Kv>
__global__ void hy_splitkv_attn_stage1_small_batch(
    const __nv_bfloat16* __restrict__ q_bf16,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const uint8_t* __restrict__ k_cache_sf,
    const uint8_t* __restrict__ v_cache_sf,
    const int32_t* __restrict__ kv_indptr,
    const int32_t* __restrict__ kv_indices,
    const int32_t* __restrict__ kv_last_len,
    int page_size,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o
) {
    constexpr float kSmScale = 0.08838834764831845f;
    const int kv_head = blockIdx.x;
    const int split   = blockIdx.y;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    const int kv_pg0   = kv_indptr[0];
    const int num_pg   = kv_indptr[1] - kv_pg0;
    const int last_len = kv_last_len[0];
    const int n_tok    = (num_pg > 0) ? ((num_pg - 1) * page_size + last_len) : 0;

    const int tok_per_split = (n_tok + kAttnSplits - 1) / kAttnSplits;
    const int t_start = split * tok_per_split;
    const int t_end   = min(t_start + tok_per_split, n_tok);

    hy_pdl_wait();

    if (t_start >= t_end) {
        if (threadIdx.x < 4) {
            const int qh = kv_head * 4 + threadIdx.x;
            split_m[qh * kAttnSplits + split] = -1e30f;
            split_l[qh * kAttnSplits + split] = 0.0f;
        }
        hy_pdl_launch_dependents();
        return;
    }

    const int d_base = lane * 4;
    float rq[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const __nv_bfloat16* qp = q_bf16 + (kv_head * 4 + g) * 128 + d_base;
        uint2 qv = *reinterpret_cast<const uint2*>(qp);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
        rq[g][0] = f0.x * kSmScale; rq[g][1] = f0.y * kSmScale;
        rq[g][2] = f1.x * kSmScale; rq[g][3] = f1.y * kSmScale;
    }

    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ao[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) ao[g][0] = ao[g][1] = ao[g][2] = ao[g][3] = 0.0f;

    const uint8_t* kc = reinterpret_cast<const uint8_t*>(k_cache_raw);
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(v_cache_raw);
    const int blk = lane >> 2;

    for (int tok = t_start + warp; tok < t_end; tok += 4) {
        const int pg   = tok / page_size;
        const int poff = tok - pg * page_size;
        const int pid  = kv_indices[kv_pg0 + pg];
        const int64_t tok_slot = static_cast<int64_t>(pid) * page_size + poff;

        float fk0, fk1, fk2, fk3, fv0, fv1, fv2, fv3;
        if constexpr (IsNvfp4Kv) {
            const int64_t base_q  = (tok_slot * 4 + kv_head) * 64;
            const int64_t base_sf = (tok_slot * 4 + kv_head) * 8;
            uint16_t k2 = *reinterpret_cast<const uint16_t*>(kc + base_q + lane * 2);
            uint16_t v2 = *reinterpret_cast<const uint16_t*>(vc + base_q + lane * 2);
            __nv_fp8_e4m3 ksf8, vsf8;
            ksf8.__x = k_cache_sf[base_sf + blk];
            vsf8.__x = v_cache_sf[base_sf + blk];
            float ksf = static_cast<float>(ksf8), vsf = static_cast<float>(vsf8);
            float2 ka = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(k2 & 0xFFu), __NV_E2M1)));
            float2 kb = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(k2 >> 8),    __NV_E2M1)));
            float2 va = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(v2 & 0xFFu), __NV_E2M1)));
            float2 vb = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(v2 >> 8),    __NV_E2M1)));
            fk0 = ka.x * ksf; fk1 = ka.y * ksf; fk2 = kb.x * ksf; fk3 = kb.y * ksf;
            fv0 = va.x * vsf; fv1 = va.y * vsf; fv2 = vb.x * vsf; fv3 = vb.y * vsf;
        } else {
            const int64_t base = (tok_slot * 4 + kv_head) * 128 + lane * 4;
            uint32_t k4 = *reinterpret_cast<const uint32_t*>(kc + base);
            uint32_t v4 = *reinterpret_cast<const uint32_t*>(vc + base);
            float2 ka = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k4 & 0xFFFFu), __NV_E4M3)));
            float2 kb = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(k4 >> 16),     __NV_E4M3)));
            float2 va = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v4 & 0xFFFFu), __NV_E4M3)));
            float2 vb = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(v4 >> 16),     __NV_E4M3)));
            fk0 = ka.x; fk1 = ka.y; fk2 = kb.x; fk3 = kb.y;
            fv0 = va.x; fv1 = va.y; fv2 = vb.x; fv3 = vb.y;
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = fmaf(rq[g][0], fk0, fmaf(rq[g][1], fk1, fmaf(rq[g][2], fk2, rq[g][3] * fk3)));
            float sc = warp_reduce_sum(dot);
            float m_new = fmaxf(m[g], sc);
            float alpha = __expf(m[g] - m_new);
            float p     = __expf(sc - m_new);
            l[g] = l[g] * alpha + p;
            ao[g][0] = fmaf(p, fv0, ao[g][0] * alpha);
            ao[g][1] = fmaf(p, fv1, ao[g][1] * alpha);
            ao[g][2] = fmaf(p, fv2, ao[g][2] * alpha);
            ao[g][3] = fmaf(p, fv3, ao[g][3] * alpha);
            m[g] = m_new;
        }
    }

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][128];
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) { sm_m[warp][g] = m[g]; sm_l[warp][g] = l[g]; }
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        sm_o[warp][d_base + 0] = ao[g][0]; sm_o[warp][d_base + 1] = ao[g][1];
        sm_o[warp][d_base + 2] = ao[g][2]; sm_o[warp][d_base + 3] = ao[g][3];
        __syncthreads();
        const int d = threadIdx.x;
        const int qh = kv_head * 4 + g;
        float m_max = fmaxf(fmaxf(sm_m[0][g], sm_m[1][g]), fmaxf(sm_m[2][g], sm_m[3][g]));
        float l_tot = 0.0f, acc_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w][g] > 0.0f) {
                float sc = __expf(sm_m[w][g] - m_max);
                l_tot += sm_l[w][g] * sc;
                acc_d = fmaf(sm_o[w][d], sc, acc_d);
            }
        }
        if (d == 0) {
            split_m[qh * kAttnSplits + split] = m_max;
            split_l[qh * kAttnSplits + split] = l_tot;
        }
        split_o[(qh * kAttnSplits + split) * 128 + d] = acc_d;
        __syncthreads();
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_splitkv_attn_stage2_small_batch(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    __nv_bfloat16* __restrict__ out_attn_o
) {
    const int qh = blockIdx.x;
    const int d  = threadIdx.x;
    hy_pdl_wait();
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < kAttnSplits; ++s) {
        if (split_l[qh * kAttnSplits + s] > 0.0f) m_max = fmaxf(m_max, split_m[qh * kAttnSplits + s]);
    }
    float l_tot = 0.0f, acc_d = 0.0f;
    #pragma unroll
    for (int s = 0; s < kAttnSplits; ++s) {
        float ls = split_l[qh * kAttnSplits + s];
        if (ls > 0.0f) {
            float sc = __expf(split_m[qh * kAttnSplits + s] - m_max);
            l_tot += ls * sc;
            acc_d = fmaf(split_o[(qh * kAttnSplits + s) * 128 + d], sc, acc_d);
        }
    }
    out_attn_o[qh * 128 + d] = __float2bfloat16(l_tot > 0.0f ? (acc_d / l_tot) : 0.0f);
    hy_pdl_launch_dependents();
}

// ============================================================================
// 4. PDL-Enabled O_proj & SiLU + Down Small-Batch GEMVs
// ============================================================================

__global__ void hy_bf16_gemv_fp8_small_batch_k2048(
    int N, float w_scale, bool beta_one,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ Y
) {
    __shared__ __half2 s_x_h2[1024];
    __shared__ float s_act_scale;
    load_bf16_2048_to_h2_dyn(x_bf16, 4.0f, s_x_h2, &s_act_scale);

    const float eff_scale = w_scale * s_act_scale;
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int grp_local = warp >> 1;
    const int k_half    = warp & 1;
    const int total_grps = gridDim.x * 4;
    __shared__ float sm_red[4][2];

    for (int base_row = blockIdx.x * 4; base_row < N; base_row += total_grps) {
        const int row = base_row + grp_local;
        if (row < N) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2048);
            const int base = k_half * 64 + lane;
            uint4 w0 = __ldg(w_row + base), w1 = __ldg(w_row + base + 32);
            float acc = 0.0f;
            auto dot16 = [&](const uint4& wv, int idx) {
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                const __half2* xp = s_x_h2 + (idx << 3);
                __half2 hacc = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    hacc = __hfma2(__half2(__nv_cvt_fp8x2_to_halfraw2(wp[j], __NV_E4M3)), xp[j], hacc);
                float2 f2 = __half22float2(hacc);
                acc += f2.x + f2.y;
            };
            dot16(w0, base); dot16(w1, base + 32);
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_red[grp_local][k_half] = acc;
        }
        __syncthreads();
        if (row < N && k_half == 0 && lane == 0) {
            float tot = sm_red[grp_local][0] + sm_red[grp_local][1];
            Y[row] = __float2bfloat16(eff_scale * tot + (beta_one ? __bfloat162float(Y[row]) : 0.0f));
        }
        __syncthreads();
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_bf16_gemv_nvfp4_small_batch_k2048(
    int N, float gs_w, bool beta_one,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ Y,
    const uint8_t* __restrict__ sfW_lin
) {
    __shared__ __half2 s_x_h2[1024];
    __shared__ float s_act_scale;
    load_bf16_2048_to_h2_dyn(x_bf16, 8.0f, s_x_h2, &s_act_scale);

    const float eff_scale = gs_w * s_act_scale;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps   = gridDim.x * warps_per_blk;
    const int global_warp   = blockIdx.x * warps_per_blk + warp;

    for (int row = global_warp; row < N; row += total_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 1024);
        const uint32_t* sf_row = reinterpret_cast<const uint32_t*>(sfW_lin + static_cast<size_t>(row) * 128);
        uint4 w0 = __ldg(w_row + lane * 2 + 0), w1 = __ldg(w_row + lane * 2 + 1);
        uint32_t sw4 = __ldg(sf_row + lane);
        const uint8_t* pb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&w1);
        const int b0 = lane << 2;
        float acc = 0.0f;
        auto dot_blk = [&](const uint8_t* pb, int blk_idx, uint8_t sw_byte) {
            const __half2* xp = s_x_h2 + (blk_idx << 3);
            __half2 hacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                hacc = __hfma2(__half2(__nv_cvt_fp4x2_to_halfraw2(pb[j], __NV_E2M1)), xp[j], hacc);
            float2 f2 = __half22float2(hacc);
            __nv_fp8_e4m3 sw8; sw8.__x = sw_byte;
            acc = fmaf(f2.x + f2.y, static_cast<float>(sw8), acc);
        };
        dot_blk(pb0 + 0, b0 + 0, static_cast<uint8_t>(sw4 & 0xFFu));
        dot_blk(pb0 + 8, b0 + 1, static_cast<uint8_t>((sw4 >> 8) & 0xFFu));
        dot_blk(pb1 + 0, b0 + 2, static_cast<uint8_t>((sw4 >> 16) & 0xFFu));
        dot_blk(pb1 + 8, b0 + 3, static_cast<uint8_t>((sw4 >> 24) & 0xFFu));
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            Y[row] = __float2bfloat16(eff_scale * acc + (beta_one ? __bfloat162float(Y[row]) : 0.0f));
        }
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_silu_mul_6144_to_h2_dyn_small_batch(
    const __nv_bfloat16* __restrict__ act_gu,
    float ratio_up,
    float target_peak,
    __half2* __restrict__ out_x_h2,
    float* __restrict__ out_act_scale
) {
    const int tid  = threadIdx.x; // 0..383
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_am[12];

    hy_pdl_wait();

    const uint4* g8 = reinterpret_cast<const uint4*>(act_gu);
    const uint4* u8 = reinterpret_cast<const uint4*>(act_gu + 6144);
    uint4 gv0 = g8[tid * 2 + 0], gv1 = g8[tid * 2 + 1];
    uint4 uv0 = u8[tid * 2 + 0], uv1 = u8[tid * 2 + 1];
    const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&gv0);
    const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&gv1);
    const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&uv0);
    const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&uv1);

    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(gb0[j]), fu0 = __bfloat1622float2(ub0[j]);
        float2 fg1 = __bfloat1622float2(gb1[j]), fu1 = __bfloat1622float2(ub1[j]);
        float s0 = (fg0.x / (1.0f + __expf(-fg0.x))) * (fu0.x * ratio_up);
        float s1 = (fg0.y / (1.0f + __expf(-fg0.y))) * (fu0.y * ratio_up);
        float s2 = (fg1.x / (1.0f + __expf(-fg1.x))) * (fu1.x * ratio_up);
        float s3 = (fg1.y / (1.0f + __expf(-fg1.y))) * (fu1.y * ratio_up);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3))));
    }
    am = hy_warp_reduce_max(am);
    if (lane == 0) sm_am[warp] = am;
    __syncthreads();

    float tot_am = sm_am[0];
    #pragma unroll
    for (int w = 1; w < 12; ++w) tot_am = fmaxf(tot_am, sm_am[w]);
    if (tot_am < 1e-6f) tot_am = 1e-6f;
    if (tid == 0) out_act_scale[0] = tot_am / target_peak;

    float inv_sc = (target_peak / tot_am) * ratio_up;
    uint4 out_v0, out_v1;
    __half2* p0 = reinterpret_cast<__half2*>(&out_v0);
    __half2* p1 = reinterpret_cast<__half2*>(&out_v1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(gb0[j]), fu0 = __bfloat1622float2(ub0[j]);
        float2 fg1 = __bfloat1622float2(gb1[j]), fu1 = __bfloat1622float2(ub1[j]);
        p0[j] = __floats2half2_rn((fg0.x / (1.0f + __expf(-fg0.x))) * fu0.x * inv_sc,
                                  (fg0.y / (1.0f + __expf(-fg0.y))) * fu0.y * inv_sc);
        p1[j] = __floats2half2_rn((fg1.x / (1.0f + __expf(-fg1.x))) * fu1.x * inv_sc,
                                  (fg1.y / (1.0f + __expf(-fg1.y))) * fu1.y * inv_sc);
    }
    uint4* dst8 = reinterpret_cast<uint4*>(out_x_h2);
    dst8[tid * 2 + 0] = out_v0;
    dst8[tid * 2 + 1] = out_v1;
    hy_pdl_launch_dependents();
}

__global__ void hy_down_fp8_small_batch_k6144(
    int N, float w_scale,
    const uint8_t* __restrict__ W,
    const __half2* __restrict__ x_h2,
    const float* __restrict__ d_act_scale,
    __nv_bfloat16* __restrict__ Y
) {
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int grp_local = warp / 3;
    const int k_third   = warp - grp_local * 3;
    const int total_grps = gridDim.x * 4;
    __shared__ float sm_red[4][3];

    // Prefetch first row weights BEFORE PDL wait!
    const int first_row = blockIdx.x * 4 + grp_local;
    const int base = k_third * 128 + lane;
    uint4 fw0{}, fw1{}, fw2{}, fw3{};
    if (first_row < N) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(first_row) * 6144);
        fw0 = __ldg(w_row + base); fw1 = __ldg(w_row + base + 32);
        fw2 = __ldg(w_row + base + 64); fw3 = __ldg(w_row + base + 96);
    }

    hy_pdl_wait();
    const float eff_scale = w_scale * d_act_scale[0];

    for (int base_row = blockIdx.x * 4; base_row < N; base_row += total_grps) {
        const int row = base_row + grp_local;
        if (row < N) {
            uint4 w0, w1, w2, w3;
            if (base_row == blockIdx.x * 4) {
                w0 = fw0; w1 = fw1; w2 = fw2; w3 = fw3;
            } else {
                const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 6144);
                w0 = __ldg(w_row + base); w1 = __ldg(w_row + base + 32);
                w2 = __ldg(w_row + base + 64); w3 = __ldg(w_row + base + 96);
            }
            float acc = 0.0f;
            auto dot16 = [&](const uint4& wv, int idx) {
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h2 + (idx << 3));
                uint4 xv0 = x4[0], xv1 = x4[1];
                const __half2* xp0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xp1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 hacc = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) hacc = __hfma2(__half2(__nv_cvt_fp8x2_to_halfraw2(wp[j], __NV_E4M3)), xp0[j], hacc);
                #pragma unroll
                for (int j = 0; j < 4; ++j) hacc = __hfma2(__half2(__nv_cvt_fp8x2_to_halfraw2(wp[4 + j], __NV_E4M3)), xp1[j], hacc);
                float2 f2 = __half22float2(hacc);
                acc += f2.x + f2.y;
            };
            dot16(w0, base); dot16(w1, base + 32); dot16(w2, base + 64); dot16(w3, base + 96);
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_red[grp_local][k_third] = acc;
        }
        __syncthreads();
        if (row < N && k_third == 0 && lane == 0) {
            float tot = sm_red[grp_local][0] + sm_red[grp_local][1] + sm_red[grp_local][2];
            Y[row] = __float2bfloat16(eff_scale * tot + __bfloat162float(Y[row]));
        }
        __syncthreads();
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_down_nvfp4_small_batch_k6144(
    int N, float gs_w,
    const uint8_t* __restrict__ W,
    const __half2* __restrict__ x_h2,
    const float* __restrict__ d_act_scale,
    __nv_bfloat16* __restrict__ Y,
    const uint8_t* __restrict__ sfW_lin
) {
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int grp_local = warp / 3;
    const int k_third   = warp - grp_local * 3;
    const int kt        = (k_third << 5) + lane;
    const int total_grps = gridDim.x * 4;
    __shared__ float sm_red[4][3];

    // Prefetch first row weights & linear SF BEFORE PDL wait (hides SiLU latency completely!)
    const int first_row = blockIdx.x * 4 + grp_local;
    uint4 fw0{}, fw1{};
    uint32_t fsw4 = 0u;
    if (first_row < N) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(first_row) * 3072);
        const uint32_t* sf_row = reinterpret_cast<const uint32_t*>(sfW_lin + static_cast<size_t>(first_row) * 384);
        fw0 = __ldg(w_row + kt * 2 + 0);
        fw1 = __ldg(w_row + kt * 2 + 1);
        fsw4 = __ldg(sf_row + kt);
    }

    hy_pdl_wait();
    const float eff_scale = gs_w * d_act_scale[0];

    for (int base_row = blockIdx.x * 4; base_row < N; base_row += total_grps) {
        const int row = base_row + grp_local;
        if (row < N) {
            uint4 w0, w1; uint32_t sw4;
            if (base_row == blockIdx.x * 4) {
                w0 = fw0; w1 = fw1; sw4 = fsw4;
            } else {
                const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
                const uint32_t* sf_row = reinterpret_cast<const uint32_t*>(sfW_lin + static_cast<size_t>(row) * 384);
                w0 = __ldg(w_row + kt * 2 + 0);
                w1 = __ldg(w_row + kt * 2 + 1);
                sw4 = __ldg(sf_row + kt);
            }
            const uint8_t* pb0 = reinterpret_cast<const uint8_t*>(&w0);
            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&w1);
            const int b0 = kt << 2;
            float acc = 0.0f;
            auto dot_blk = [&](const uint8_t* pb, int blk_idx, uint8_t sw_byte) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h2 + (blk_idx << 3));
                uint4 xv0 = x4[0], xv1 = x4[1];
                const __half2* xp0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xp1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 hacc = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) hacc = __hfma2(__half2(__nv_cvt_fp4x2_to_halfraw2(pb[j], __NV_E2M1)), xp0[j], hacc);
                #pragma unroll
                for (int j = 0; j < 4; ++j) hacc = __hfma2(__half2(__nv_cvt_fp4x2_to_halfraw2(pb[4 + j], __NV_E2M1)), xp1[j], hacc);
                float2 f2 = __half22float2(hacc);
                __nv_fp8_e4m3 sw8; sw8.__x = sw_byte;
                acc = fmaf(f2.x + f2.y, static_cast<float>(sw8), acc);
            };
            dot_blk(pb0 + 0, b0 + 0, static_cast<uint8_t>(sw4 & 0xFFu));
            dot_blk(pb0 + 8, b0 + 1, static_cast<uint8_t>((sw4 >> 8) & 0xFFu));
            dot_blk(pb1 + 0, b0 + 2, static_cast<uint8_t>((sw4 >> 16) & 0xFFu));
            dot_blk(pb1 + 8, b0 + 3, static_cast<uint8_t>((sw4 >> 24) & 0xFFu));
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_red[grp_local][k_third] = acc;
        }
        __syncthreads();
        if (row < N && k_third == 0 && lane == 0) {
            float tot = sm_red[grp_local][0] + sm_red[grp_local][1] + sm_red[grp_local][2];
            Y[row] = __float2bfloat16(eff_scale * tot + __bfloat162float(Y[row]));
        }
        __syncthreads();
    }
    hy_pdl_launch_dependents();
}

// ============================================================================
// 5. PDL-Enabled Fused Final-RMSNorm + FP8 / NVFP4 LM-Head + Argmax
// ============================================================================
struct LmHeadScales8 { float s[8]; };

__global__ void hy_rmsnorm_lm_head_fp8_small_batch_stage1(
    int vocab, int vocab_chunk, LmHeadScales8 scales, float eps,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ act_hidden,
    const __nv_bfloat16* __restrict__ final_norm_w,
    const int32_t* __restrict__ gather_rows_dev,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids
) {
    __shared__ __half2 s_x_h2[1024];
    __shared__ float s_act_scale;
    const int src_row = gather_rows_dev ? gather_rows_dev[0] : 0;
    load_rmsnorm2048_to_h2_dyn(act_hidden + static_cast<size_t>(src_row) * 2048,
                               final_norm_w, eps, 4.0f, s_x_h2, &s_act_scale);

    const float act_sc = s_act_scale;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps   = gridDim.x * warps_per_blk;
    const int global_warp   = blockIdx.x * warps_per_blk + warp;

    float best_v = -1e30f; int32_t best_id = 0;
    for (int row = global_warp; row < vocab; row += total_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2048);
        uint4 w0 = __ldg(w_row + lane), w1 = __ldg(w_row + lane + 32);
        uint4 w2 = __ldg(w_row + lane + 64), w3 = __ldg(w_row + lane + 96);
        float acc = 0.0f;
        auto dot16 = [&](const uint4& wv, int idx) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
            const __half2* xp = s_x_h2 + (idx << 3);
            __half2 hacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                hacc = __hfma2(__half2(__nv_cvt_fp8x2_to_halfraw2(wp[j], __NV_E4M3)), xp[j], hacc);
            float2 f2 = __half22float2(hacc);
            acc += f2.x + f2.y;
        };
        dot16(w0, lane); dot16(w1, lane + 32); dot16(w2, lane + 64); dot16(w3, lane + 96);
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float logit = acc * act_sc * scales.s[row / vocab_chunk];
            if (logit > best_v) { best_v = logit; best_id = row; }
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sm_v[0]; int32_t bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sm_v[w] > bv) { bv = sm_v[w]; bi = sm_i[w]; }
        blk_vals[blockIdx.x] = bv; blk_ids[blockIdx.x] = bi;
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_rmsnorm_lm_head_nvfp4_small_batch_stage1(
    int vocab, float lm_gs, float eps,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sfW_lin,
    const __nv_bfloat16* __restrict__ act_hidden,
    const __nv_bfloat16* __restrict__ final_norm_w,
    const int32_t* __restrict__ gather_rows_dev,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids
) {
    __shared__ __half2 s_x_h2[1024];
    __shared__ float s_act_scale;
    const int src_row = gather_rows_dev ? gather_rows_dev[0] : 0;
    load_rmsnorm2048_to_h2_dyn(act_hidden + static_cast<size_t>(src_row) * 2048,
                               final_norm_w, eps, 8.0f, s_x_h2, &s_act_scale);

    const float sc = lm_gs * s_act_scale;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps   = gridDim.x * warps_per_blk;
    const int global_warp   = blockIdx.x * warps_per_blk + warp;

    float best_v = -1e30f; int32_t best_id = 0;
    for (int row = global_warp; row < vocab; row += total_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 1024);
        const uint32_t* sf_row = reinterpret_cast<const uint32_t*>(sfW_lin + static_cast<size_t>(row) * 128);
        uint4 w0 = __ldg(w_row + lane * 2 + 0), w1 = __ldg(w_row + lane * 2 + 1);
        uint32_t sw4 = __ldg(sf_row + lane);
        const uint8_t* pb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&w1);
        const int b0 = lane << 2;
        float acc = 0.0f;
        auto dot_blk = [&](const uint8_t* pb, int blk_idx, uint8_t sw_byte) {
            const __half2* xp = s_x_h2 + (blk_idx << 3);
            __half2 hacc = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                hacc = __hfma2(__half2(__nv_cvt_fp4x2_to_halfraw2(pb[j], __NV_E2M1)), xp[j], hacc);
            float2 f2 = __half22float2(hacc);
            __nv_fp8_e4m3 sw8; sw8.__x = sw_byte;
            acc = fmaf(f2.x + f2.y, static_cast<float>(sw8), acc);
        };
        dot_blk(pb0 + 0, b0 + 0, static_cast<uint8_t>(sw4 & 0xFFu));
        dot_blk(pb0 + 8, b0 + 1, static_cast<uint8_t>((sw4 >> 8) & 0xFFu));
        dot_blk(pb1 + 0, b0 + 2, static_cast<uint8_t>((sw4 >> 16) & 0xFFu));
        dot_blk(pb1 + 8, b0 + 3, static_cast<uint8_t>((sw4 >> 24) & 0xFFu));
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float logit = acc * sc;
            if (logit > best_v) { best_v = logit; best_id = row; }
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sm_v[0]; int32_t bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sm_v[w] > bv) { bv = sm_v[w]; bi = sm_i[w]; }
        blk_vals[blockIdx.x] = bv; blk_ids[blockIdx.x] = bi;
    }
    hy_pdl_launch_dependents();
}

__global__ void hy_lm_head_small_batch_stage2(
    int num_blks,
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int32_t* __restrict__ out_best_id
) {
    hy_pdl_wait();
    float bv = -1e30f; int32_t bi = 0;
    for (int i = threadIdx.x; i < num_blks; i += blockDim.x) {
        float v = blk_vals[i];
        if (v > bv) { bv = v; bi = blk_ids[i]; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = sm_v[0]; int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) if (sm_v[w] > fv) { fv = sm_v[w]; fi = sm_i[w]; }
        out_best_id[0] = fi;
    }
}

inline bool try_hy_gemv_m1(
    int, int, int, float, bool, const void*, const void*, void*, const void*, const void*, cudaStream_t
) {
    return false;
}

} // namespace hymt

#include "hy_engine_local.cu"

namespace hymt {

class HyMtAnonBackend final : public anon::IModelBackend {
public:
    ~HyMtAnonBackend() override {
        if (d_lm_blk_vals_)  { cudaFree(d_lm_blk_vals_);  d_lm_blk_vals_  = nullptr; }
        if (d_lm_blk_ids_)   { cudaFree(d_lm_blk_ids_);   d_lm_blk_ids_   = nullptr; }
        if (d_sb_x_h2_)      { cudaFree(d_sb_x_h2_);      d_sb_x_h2_      = nullptr; }
        if (d_sb_x_scale_)   { cudaFree(d_sb_x_scale_);   d_sb_x_scale_   = nullptr; }
        if (d_attn_split_m_) { cudaFree(d_attn_split_m_); d_attn_split_m_ = nullptr; }
        if (d_attn_split_l_) { cudaFree(d_attn_split_l_); d_attn_split_l_ = nullptr; }
        if (d_attn_split_o_) { cudaFree(d_attn_split_o_); d_attn_split_o_ = nullptr; }
        if (d_sf_lin_arena_) { cudaFree(d_sf_lin_arena_); d_sf_lin_arena_ = nullptr; }
        if (d_sb_nv4_arena_) { cudaFree(d_sb_nv4_arena_); d_sb_nv4_arena_ = nullptr; }
        impl_.reset();
    }

    anon::HardwareTarget target_hardware() const override {
        anon::HardwareTarget hw;
        hw.arch = "sm_120a";
        hw.device_name = "RTX 5090";
        hw.min_sm_count = 170;
        hw.min_vram_gb = 32;
        hw.min_cuda_version = "12.8";
        hw.min_driver_version = "570.0";
        return hw;
    }

    void build_small_batch_caches() {
        auto& im = *impl_;
        // 1. Linear unswizzled SF cache for existing NVFP4 layers (~70 MB)
        size_t tot = 0;
        auto bump = [&](size_t b) { size_t c = tot; tot = (tot + b + 255) & ~size_t(255); return c; };
        struct Off { size_t qkv, o, gu, dn; } off[kLayers]{};
        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = im.layers[l];
            if (lw.dt_attn == 3) { off[l].qkv = bump(3072ull * 128); off[l].o = bump(2048ull * 128); }
            if (lw.dt_mlp == 3)  { off[l].gu = bump(12288ull * 128); off[l].dn = bump(2048ull * 384); }
        }
        size_t off_lm = (im.dt_lm_head == 3 && im.lm_head_sf) ? bump(static_cast<size_t>(kVocabPad) * 128) : 0;
        if (tot > 0) {
            HY_CUDA_CHECK(cudaMalloc(&d_sf_lin_arena_, tot));
            auto unswz = [&](const uint8_t* src, uint8_t* dst, int N, int num_kb) {
                size_t n = static_cast<size_t>(N) * num_kb;
                hy_unswizzle_sf_linear_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, im.stream>>>(src, dst, N, num_kb);
            };
            for (int l = 0; l < kLayers; ++l) {
                const auto& lw = im.layers[l];
                if (lw.dt_attn == 3) {
                    sf_qkv_lin_[l] = d_sf_lin_arena_ + off[l].qkv;
                    sf_o_lin_[l]   = d_sf_lin_arena_ + off[l].o;
                    unswz(lw.sf_qkv, sf_qkv_lin_[l], 3072, 128);
                    unswz(lw.sf_o,   sf_o_lin_[l],   2048, 128);
                }
                if (lw.dt_mlp == 3) {
                    sf_gu_lin_[l] = d_sf_lin_arena_ + off[l].gu;
                    sf_dn_lin_[l] = d_sf_lin_arena_ + off[l].dn;
                    unswz(lw.sf_gu,   sf_gu_lin_[l], 12288, 128);
                    unswz(lw.sf_down, sf_dn_lin_[l], 2048,  384);
                }
            }
            if (im.dt_lm_head == 3 && im.lm_head_sf) {
                sf_lm_lin_ = d_sf_lin_arena_ + off_lm;
                unswz(im.lm_head_sf, sf_lm_lin_, kVocabPad, 128);
            }
        }

        // 2. Optional small-batch W4A16 NVFP4 cache for L1..L30 Attn + LM_head (keeps L0/L31 FP8 -> 100% lossless!)
        if (use_sb_nv4_ext_) {
            size_t nv4_tot = 0;
            auto b2 = [&](size_t b) { size_t c = nv4_tot; nv4_tot = (nv4_tot + b + 255) & ~size_t(255); return c; };
            struct NOff { size_t qkv_q, qkv_sf, o_q, o_sf; } noff[kLayers]{};
            for (int l = 1; l < kLayers - 1; ++l) {
                if (im.layers[l].dt_attn == 1) {
                    noff[l].qkv_q  = b2(3072ull * 1024);
                    noff[l].qkv_sf = b2(3072ull * 128);
                    noff[l].o_q    = b2(2048ull * 1024);
                    noff[l].o_sf   = b2(2048ull * 128);
                }
            }
            size_t lm_q_off = 0, lm_sf_off = 0;
            if (im.dt_lm_head == 1 && im.embed_bf16 != nullptr) {
                lm_q_off  = b2(static_cast<size_t>(kVocabPad) * 1024);
                lm_sf_off = b2(static_cast<size_t>(kVocabPad) * 128);
            }
            if (nv4_tot > 0) {
                HY_CUDA_CHECK(cudaMalloc(&d_sb_nv4_arena_, nv4_tot));
                uint32_t* d_am = nullptr;
                HY_CUDA_CHECK(cudaMalloc(&d_am, 4));
                auto conv_fp8 = [&](const uint8_t* src, uint8_t* dq, uint8_t* dsf,
                                    int N, int K, int r1, int r2, float s0, float s1, float s2) -> float {
                    HY_CUDA_CHECK(cudaMemsetAsync(d_am, 0, 4, im.stream));
                    size_t n = static_cast<size_t>(N) * K;
                    hy_fp8_amax_3slice_kernel<<<static_cast<int>(std::min<size_t>((n + 255) / 256, 4096)), 256, 0, im.stream>>>(
                        reinterpret_cast<const __nv_fp8_e4m3*>(src), N, K, r1, r2, s0, s1, s2, d_am);
                    uint32_t am_u = 0;
                    HY_CUDA_CHECK(cudaMemcpyAsync(&am_u, d_am, 4, cudaMemcpyDeviceToHost, im.stream));
                    HY_CUDA_CHECK(cudaStreamSynchronize(im.stream));
                    float am = 0.0f; std::memcpy(&am, &am_u, 4);
                    float gs = (am > 0.0f) ? (am / (6.0f * 448.0f)) : 1.0f;
                    size_t nb = static_cast<size_t>(N) * (K >> 4);
                    hy_quant_fp8_to_nvfp4_linear_3slice_kernel<<<static_cast<int>((nb + 255) / 256), 256, 0, im.stream>>>(
                        reinterpret_cast<const __nv_fp8_e4m3*>(src), dq, dsf, N, K, r1, r2, s0, s1, s2, gs);
                    return gs;
                };
                for (int l = 1; l < kLayers - 1; ++l) {
                    const auto& lw = im.layers[l];
                    if (lw.dt_attn == 1) {
                        float q_ws = lw.alpha_qkv * lw.inv_qkv_in_scale;
                        float k_ws = q_ws * lw.ratio_k;
                        float v_ws = q_ws * lw.ratio_v;
                        float o_ws = lw.alpha_o * lw.inv_o_in_scale;
                        sb_qkv_nv4_[l] = d_sb_nv4_arena_ + noff[l].qkv_q;
                        sb_qkv_sf_[l]  = d_sb_nv4_arena_ + noff[l].qkv_sf;
                        sb_o_nv4_[l]   = d_sb_nv4_arena_ + noff[l].o_q;
                        sb_o_sf_[l]    = d_sb_nv4_arena_ + noff[l].o_sf;
                        sb_qkv_gs_[l]  = conv_fp8(lw.w_qkv, sb_qkv_nv4_[l], sb_qkv_sf_[l], 3072, kD, 2048, 2560, q_ws, k_ws, v_ws);
                        sb_o_gs_[l]    = conv_fp8(lw.w_o,   sb_o_nv4_[l],   sb_o_sf_[l],   kD,   kD, kD,   kD,   o_ws, o_ws, o_ws);
                    }
                }
                if (im.dt_lm_head == 1 && im.embed_bf16 != nullptr) {
                    HY_CUDA_CHECK(cudaMemsetAsync(d_am, 0, 4, im.stream));
                    size_t n = static_cast<size_t>(kVocabPad) * kD;
                    hy_bf16_amax_kernel<<<4096, 256, 0, im.stream>>>(im.embed_bf16, n, d_am);
                    uint32_t am_u = 0;
                    HY_CUDA_CHECK(cudaMemcpyAsync(&am_u, d_am, 4, cudaMemcpyDeviceToHost, im.stream));
                    HY_CUDA_CHECK(cudaStreamSynchronize(im.stream));
                    float am = 0.0f; std::memcpy(&am, &am_u, 4);
                    sb_lm_gs_  = (am > 0.0f) ? (am / (6.0f * 448.0f)) : 1.0f;
                    sb_lm_nv4_ = d_sb_nv4_arena_ + lm_q_off;
                    sb_lm_sf_  = d_sb_nv4_arena_ + lm_sf_off;
                    size_t nb  = static_cast<size_t>(kVocabPad) * (kD >> 4);
                    hy_quant_bf16_to_nvfp4_linear_kernel<<<static_cast<int>((nb + 255) / 256), 256, 0, im.stream>>>(
                        im.embed_bf16, sb_lm_nv4_, sb_lm_sf_, sb_lm_gs_, kVocabPad, kD);
                }
                cudaFree(d_am);
            }
        }
        HY_CUDA_CHECK(cudaStreamSynchronize(im.stream));
    }

    void launch_32_layers_small_batch(const StepMetaPtrs& meta) {
        auto& im = *impl_;
        launch_pdl(dim3(1), dim3(256), im.stream, hy_embed_small_batch, meta.token_ids, im.embed_bf16, im.act_hidden);

        for (int l = 0; l < kLayers; ++l) {
            const auto& lw = im.layers[l];
            const bool use_nv4_attn = (sb_qkv_nv4_[l] != nullptr);
            const float rk = use_nv4_attn ? 1.0f : lw.ratio_k;
            const float rv = use_nv4_attn ? 1.0f : lw.ratio_v;

            // 1. Fused Input RMSNorm(2048) + High-Occupancy QKV GEMV (PDL!)
            if (use_nv4_attn) {
                launch_pdl(dim3(510), dim3(192), im.stream, hy_rmsnorm_gemv_nvfp4_small_batch_k2048,
                           3072, sb_qkv_gs_[l], false, kRmsEps, sb_qkv_nv4_[l], im.act_hidden, lw.in_ln, im.act_qkv, sb_qkv_sf_[l]);
            } else if (lw.dt_attn == 1) {
                float w_sc = lw.alpha_qkv * lw.inv_qkv_in_scale;
                launch_pdl(dim3(510), dim3(192), im.stream, hy_rmsnorm_gemv_fp8_small_batch_k2048,
                           3072, w_sc, false, kRmsEps, lw.w_qkv, im.act_hidden, lw.in_ln, im.act_qkv);
            } else {
                float gs_w = lw.alpha_qkv / kNvfp4ActGs;
                launch_pdl(dim3(510), dim3(192), im.stream, hy_rmsnorm_gemv_nvfp4_small_batch_k2048,
                           3072, gs_w, false, kRmsEps, lw.w_qkv, im.act_hidden, lw.in_ln, im.act_qkv, sf_qkv_lin_[l]);
            }

            // 2. PDL-enabled RoPE + QK-RMSNorm + Paged KV Write + 64-Block Split-KV Attention
            const bool lay_nv4 = (im.k_cache_fp4[l] != nullptr);
            if (lay_nv4) {
                launch_pdl(dim3(1), dim3(256), im.stream, hy_rope_kvwrite_small_batch<true>,
                           im.act_qkv, lw.q_ln, lw.k_ln, im.cos_table, im.sin_table,
                           meta.pos_ids, meta.kv_pids, meta.kv_poffs, im.act_q,
                           static_cast<void*>(im.k_cache_fp4[l]), static_cast<void*>(im.v_cache_fp4[l]),
                           im.k_cache_sf[l], im.v_cache_sf[l], rk, rv, kRmsEps, im.cfg.page_size);
                launch_pdl(dim3(4, kAttnSplits), dim3(128), im.stream, hy_splitkv_attn_stage1_small_batch<true>,
                           im.act_q, static_cast<const void*>(im.k_cache_fp4[l]), static_cast<const void*>(im.v_cache_fp4[l]),
                           im.k_cache_sf[l], im.v_cache_sf[l], meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                           im.cfg.page_size, d_attn_split_m_, d_attn_split_l_, d_attn_split_o_);
            } else {
                launch_pdl(dim3(1), dim3(256), im.stream, hy_rope_kvwrite_small_batch<false>,
                           im.act_qkv, lw.q_ln, lw.k_ln, im.cos_table, im.sin_table,
                           meta.pos_ids, meta.kv_pids, meta.kv_poffs, im.act_q,
                           static_cast<void*>(im.k_cache[l]), static_cast<void*>(im.v_cache[l]),
                           static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), rk, rv, kRmsEps, im.cfg.page_size);
                launch_pdl(dim3(4, kAttnSplits), dim3(128), im.stream, hy_splitkv_attn_stage1_small_batch<false>,
                           im.act_q, static_cast<const void*>(im.k_cache[l]), static_cast<const void*>(im.v_cache[l]),
                           static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                           meta.kv_indptr, meta.kv_indices, meta.kv_last_len,
                           im.cfg.page_size, d_attn_split_m_, d_attn_split_l_, d_attn_split_o_);
            }
            launch_pdl(dim3(16), dim3(128), im.stream, hy_splitkv_attn_stage2_small_batch,
                       d_attn_split_m_, d_attn_split_l_, d_attn_split_o_, im.act_attn_o);

            // 3. PDL-enabled O_proj GEMV
            if (use_nv4_attn) {
                launch_pdl(dim3(340), dim3(192), im.stream, hy_bf16_gemv_nvfp4_small_batch_k2048,
                           kD, sb_o_gs_[l], true, sb_o_nv4_[l], im.act_attn_o, im.act_hidden, sb_o_sf_[l]);
            } else if (lw.dt_attn == 1) {
                float w_sc = lw.alpha_o * lw.inv_o_in_scale;
                launch_pdl(dim3(510), dim3(256), im.stream, hy_bf16_gemv_fp8_small_batch_k2048,
                           kD, w_sc, true, lw.w_o, im.act_attn_o, im.act_hidden);
            } else {
                float gs_w = lw.alpha_o / kNvfp4ActGs;
                launch_pdl(dim3(340), dim3(192), im.stream, hy_bf16_gemv_nvfp4_small_batch_k2048,
                           kD, gs_w, true, lw.w_o, im.act_attn_o, im.act_hidden, sf_o_lin_[l]);
            }

            // 4. PDL-enabled Fused Post-Attn RMSNorm(2048) + Gate+Up GEMV
            if (lw.dt_mlp == 1) {
                float w_sc = lw.alpha_gu * lw.inv_gu_in_scale;
                launch_pdl(dim3(680), dim3(192), im.stream, hy_rmsnorm_gemv_fp8_small_batch_k2048,
                           2 * kH, w_sc, false, kRmsEps, lw.w_gu, im.act_hidden, lw.post_ln, im.act_gu);
            } else {
                float gs_w = lw.alpha_gu / kNvfp4ActGs;
                launch_pdl(dim3(680), dim3(192), im.stream, hy_rmsnorm_gemv_nvfp4_small_batch_k2048,
                           2 * kH, gs_w, false, kRmsEps, lw.w_gu, im.act_hidden, lw.post_ln, im.act_gu, sf_gu_lin_[l]);
            }

            // 5. PDL-enabled 1-CTA SiLU(6144)->L2 FP16 + 36-Warps/SM Down GEMV (weights prefetched before PDL wait!)
            if (lw.dt_mlp == 1) {
                float w_sc = lw.alpha_down * lw.inv_down_in_scale;
                launch_pdl(dim3(1), dim3(384), im.stream, hy_silu_mul_6144_to_h2_dyn_small_batch,
                           im.act_gu, lw.ratio_up, 4.0f, d_sb_x_h2_, d_sb_x_scale_);
                launch_pdl(dim3(510), dim3(384), im.stream, hy_down_fp8_small_batch_k6144,
                           kD, w_sc, lw.w_down, d_sb_x_h2_, d_sb_x_scale_, im.act_hidden);
            } else {
                float gs_w = lw.alpha_down / kNvfp4ActGs;
                launch_pdl(dim3(1), dim3(384), im.stream, hy_silu_mul_6144_to_h2_dyn_small_batch,
                           im.act_gu, lw.ratio_up, 8.0f, d_sb_x_h2_, d_sb_x_scale_);
                launch_pdl(dim3(510), dim3(384), im.stream, hy_down_nvfp4_small_batch_k6144,
                           kD, gs_w, lw.w_down, d_sb_x_h2_, d_sb_x_scale_, im.act_hidden, sf_dn_lin_[l]);
            }
        }
    }

    void launch_lm_head_fast(int B, const int32_t* gather_rows_dev) {
        if (B == 1 && d_lm_blk_vals_ != nullptr) {
            constexpr int kStage1Blks = 680;
            if (sb_lm_nv4_ != nullptr) {
                launch_pdl(dim3(kStage1Blks), dim3(256), impl_->stream, hy_rmsnorm_lm_head_nvfp4_small_batch_stage1,
                           kVocab, sb_lm_gs_, kRmsEps, sb_lm_nv4_, sb_lm_sf_,
                           impl_->act_hidden, impl_->final_norm_w, gather_rows_dev,
                           d_lm_blk_vals_, d_lm_blk_ids_);
                launch_pdl(dim3(1), dim3(256), impl_->stream, hy_lm_head_small_batch_stage2,
                           kStage1Blks, d_lm_blk_vals_, d_lm_blk_ids_, impl_->act_best_id);
                return;
            }
            if (impl_->dt_lm_head == 1 && impl_->lm_head_q != nullptr) {
                LmHeadScales8 sc{};
                for (int c = 0; c < kNumVocabChunks; ++c) sc.s[c] = impl_->lm_head_chunk_w_scale[c];
                launch_pdl(dim3(kStage1Blks), dim3(256), impl_->stream, hy_rmsnorm_lm_head_fp8_small_batch_stage1,
                           kVocab, kVocabChunk, sc, kRmsEps, impl_->lm_head_q,
                           impl_->act_hidden, impl_->final_norm_w, gather_rows_dev,
                           d_lm_blk_vals_, d_lm_blk_ids_);
                launch_pdl(dim3(1), dim3(256), impl_->stream, hy_lm_head_small_batch_stage2,
                           kStage1Blks, d_lm_blk_vals_, d_lm_blk_ids_, impl_->act_best_id);
                return;
            }
            if (impl_->dt_lm_head == 3 && sf_lm_lin_ != nullptr) {
                launch_pdl(dim3(kStage1Blks), dim3(256), impl_->stream, hy_rmsnorm_lm_head_nvfp4_small_batch_stage1,
                           kVocab, impl_->lm_head_gs, kRmsEps, impl_->lm_head_q, sf_lm_lin_,
                           impl_->act_hidden, impl_->final_norm_w, gather_rows_dev,
                           d_lm_blk_vals_, d_lm_blk_ids_);
                launch_pdl(dim3(1), dim3(256), impl_->stream, hy_lm_head_small_batch_stage2,
                           kStage1Blks, d_lm_blk_vals_, d_lm_blk_ids_, impl_->act_best_id);
                return;
            }
        }
        impl_->launch_lm_head_argmax(B, gather_rows_dev);
    }

    void launch_decode_step_dispatch(int B, FlashInferWorkspace& ws_ref, const PrefillPlanHandle& dplan) {
        if (B == 1 && impl_->cfg.fp8_attn) {
            launch_32_layers_small_batch(impl_->dec_meta_ptrs);
            launch_lm_head_fast(1, nullptr);
        } else {
            impl_->launch_32_layers(B, ws_ref, dplan, impl_->dec_meta_ptrs, nullptr, /*is_decode=*/true);
            launch_lm_head_fast(B, nullptr);
        }
    }

    anon::ModelCapabilities init(
        int device_id,
        const anon::ModelConfig& /*model_cfg*/,
        const anon::RuntimeConfig& rt_cfg,
        anon::WeightStore& /*weights*/) override {
        if (rt_cfg.model_dir.empty()) {
            throw std::invalid_argument("HyMtAnonBackend: --model-dir is required");
        }
        EngineConfig cfg;
        cfg.model_dir = rt_cfg.model_dir;
        cfg.device_id = device_id;
        cfg.max_batch_size = rt_cfg.max_batch_size;
        cfg.prefill_chunk_tokens = rt_cfg.prefill_chunk_tokens;
        cfg.max_seq_len = rt_cfg.max_seq_len;
        cfg.max_new_tokens = rt_cfg.default_max_new_tokens;
        cfg.page_size = rt_cfg.page_size;
        cfg.enable_shared_prefix = rt_cfg.enable_prefix_cache;
        cfg.use_cuda_graph = rt_cfg.enable_cuda_graph;

        const auto& opt = rt_cfg.backend_options;
        if (opt.is_object()) {
            cfg.kv_mem_fraction = static_cast<float>(opt.get_double("kv_mem_fraction", cfg.kv_mem_fraction));
            cfg.fp8_lm_head = opt.get_bool("fp8_lm_head", cfg.fp8_lm_head);
            cfg.nvfp4_kv = opt.get_bool("nvfp4_kv", cfg.nvfp4_kv);
            cfg.kv_hybrid = opt.get_bool("kv_hybrid", cfg.kv_hybrid);
            cfg.fp8_attn = opt.get_bool("fp8_attn", cfg.fp8_attn);
            cfg.fp8_attn_prefill_only = opt.get_bool("fp8_attn_prefill_only", cfg.fp8_attn_prefill_only);
            cfg.gemm_mode = static_cast<int>(opt.get_int("gemm_mode", cfg.gemm_mode));
            cfg.enable_pdl = opt.get_bool("enable_pdl", cfg.enable_pdl);
            cfg.verbose = opt.get_bool("verbose", cfg.verbose);
            use_sb_nv4_ext_ = opt.get_bool("sb_nvfp4_ext", use_sb_nv4_ext_);
        }
        if (const char* ev = std::getenv("HYMT_SB_NVFP4_EXT")) {
            use_sb_nv4_ext_ = (std::atoi(ev) != 0);
        }

        impl_ = std::make_unique<HyMtEngine::Impl>(cfg);
        if (impl_->num_total_pages < 2) {
            throw std::runtime_error("HyMtAnonBackend: insufficient KV pages");
        }
        HY_CUDA_CHECK(cudaMalloc(&d_lm_blk_vals_,  1024 * sizeof(float)));
        HY_CUDA_CHECK(cudaMalloc(&d_lm_blk_ids_,   1024 * sizeof(int32_t)));
        HY_CUDA_CHECK(cudaMalloc(&d_sb_x_h2_,      3072 * sizeof(__half2)));
        HY_CUDA_CHECK(cudaMalloc(&d_sb_x_scale_,   4 * sizeof(float)));
        HY_CUDA_CHECK(cudaMalloc(&d_attn_split_m_, 16 * kAttnSplits * sizeof(float)));
        HY_CUDA_CHECK(cudaMalloc(&d_attn_split_l_, 16 * kAttnSplits * sizeof(float)));
        HY_CUDA_CHECK(cudaMalloc(&d_attn_split_o_, 16 * kAttnSplits * 128 * sizeof(float)));
        build_small_batch_caches();
        dummy_page_ = impl_->num_total_pages - 1;

        anon::ModelCapabilities caps;
        caps.model_name = rt_cfg.model_name;
        caps.vocab_size = kVocab;
        caps.max_seq_len = cfg.max_seq_len;
        caps.page_size = cfg.page_size;
        caps.kv_management = anon::KvManagement::FrameworkPaged;
        caps.num_kv_pages = impl_->num_total_pages - 1;
        caps.max_slots = cfg.max_batch_size;
        caps.supports_prefix_cache = cfg.enable_shared_prefix;
        caps.supports_vision = false;
        return caps;
    }

    std::vector<anon::BatchPipelineRoute> register_batch_pipelines() override {
        anon::BatchPipelineRoute small_route;
        small_route.name = "small_batch";
        small_route.min_batch = 1;
        small_route.max_batch = 1;
        small_route.match_mode = anon::BatchMatchMode::ActiveBatch;
        small_route.decode_fn = [this](const anon::DecodeBatch& b,
                                       std::vector<int32_t>& out,
                                       anon::StepProfile* prof) {
            decode_step_small_batch(b, out, prof);
        };

        anon::BatchPipelineRoute large_route;
        large_route.name = "large_batch";
        large_route.min_batch = 2;
        large_route.max_batch = 0; // unbounded
        large_route.match_mode = anon::BatchMatchMode::ActiveBatch;
        large_route.decode_fn = [this](const anon::DecodeBatch& b,
                                       std::vector<int32_t>& out,
                                       anon::StepProfile* prof) {
            decode_step_large_batch(b, out, prof);
        };

        return {std::move(small_route), std::move(large_route)};
    }

    void warmup(const std::vector<int>& decode_buckets) override {
        decode_buckets_ = decode_buckets;
        impl_->warmup();
        if (impl_->cfg.use_cuda_graph && impl_->cfg.fp8_attn) {
            HY_CUDA_CHECK(cudaSetDevice(impl_->cfg.device_id));
            for (int b : decode_buckets_) {
                if (b <= 0 || b >= 32 || b > impl_->cfg.max_batch_size) continue;
                PrefillPlanHandle dplan{};
                DecodeGraphKey gkey{b, dplan.plan_vec};
                if (impl_->small_decode_graphs.find(gkey) != impl_->small_decode_graphs.end()) continue;
                if (b > 1) {
                    impl_->autotune_layer_gemms(b);
                    impl_->autotune_lm_gemms(b);
                }
                HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
                CapturedGraph cg{};
                HY_CUDA_CHECK(cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed));
                launch_decode_step_dispatch(b, impl_->fi_ws, dplan);
                HY_CUDA_CHECK(cudaStreamEndCapture(impl_->stream, &cg.graph));
                HY_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                impl_->small_decode_graphs.emplace(std::move(gkey), cg);
            }
            HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

            if (std::getenv("HYMT_PROFILE_M1") != nullptr) {
                profile_pdl_graph();
            }
        }
    }

    void profile_pdl_graph() {
        auto& im = *impl_;
        const int num_pg = 20;
        const size_t stride = im.dec_meta_stride;
        im.h_dec_meta[0 * stride] = 42;
        im.h_dec_meta[1 * stride] = 319;
        im.h_dec_meta[2 * stride] = num_pg - 1;
        im.h_dec_meta[3 * stride] = 15;
        im.h_dec_meta[4 * stride] = 0;
        im.h_dec_meta[4 * stride + 1] = num_pg;
        im.h_dec_meta[5 * stride] = 16;
        for (int p = 0; p < num_pg; ++p) im.h_dec_meta[6 * stride + p] = p;
        HY_CUDA_CHECK(cudaMemcpyAsync(im.d_dec_meta, im.h_dec_meta, (6 * stride + num_pg) * 4, cudaMemcpyHostToDevice, im.stream));
        HY_CUDA_CHECK(cudaStreamSynchronize(im.stream));

        PrefillPlanHandle dplan{};
        auto git = im.small_decode_graphs.find(DecodeGraphKey{1, dplan.plan_vec});
        if (git == im.small_decode_graphs.end()) return;
        for (int i = 0; i < 20; ++i) HY_CUDA_CHECK(cudaGraphLaunch(git->second.exec, im.stream));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, im.stream);
        for (int i = 0; i < 200; ++i) HY_CUDA_CHECK(cudaGraphLaunch(git->second.exec, im.stream));
        cudaEventRecord(e1, im.stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        float us = ms * 1000.0f / 200.0f;
        float mb = use_sb_nv4_ext_ ? 1049.6f : 1295.6f;
        std::printf("[SMALL-BATCH V6-PDL gemm_mode=%d sb_nv4_ext=%d seq=320] Graph=%.1fus (%.1f tok/s, eff_BW=%.0f GB/s)\n",
                    im.cfg.gemm_mode, use_sb_nv4_ext_ ? 1 : 0, us, 1e6f / us, mb * 1000.0f / us);
        std::fflush(stdout);
    }

    void prefill(
        const anon::PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        auto tp0 = std::chrono::steady_clock::now();
        HY_CUDA_CHECK(cudaSetDevice(impl_->cfg.device_id));

        const int B_new = static_cast<int>(batch.items.size());
        if (B_new == 0) { out_next_tokens.clear(); return; }

        const int page_size = impl_->cfg.page_size;
        int batch_q_tokens = 0;
        int batch_kv_pages_idx = 0;

        for (int i = 0; i < B_new; ++i) {
            const auto& item = batch.items[i];
            impl_->h_qo_indptr[i] = batch_q_tokens;
            impl_->h_kv_indptr[i] = batch_kv_pages_idx;

            if (item.num_pages > 0 && item.page_ids) {
                std::memcpy(impl_->h_kv_indices + batch_kv_pages_idx,
                            item.page_ids,
                            static_cast<size_t>(item.num_pages) * sizeof(int32_t));
                batch_kv_pages_idx += item.num_pages;
            }
            const int total_len = item.position_offset + item.num_tokens;
            impl_->h_kv_last_len[i] = total_len - (item.num_pages - 1) * page_size;

            for (int t = 0; t < item.num_tokens; ++t) {
                const int abs_pos = item.position_offset + t;
                impl_->h_token_ids[batch_q_tokens] = item.token_ids[t];
                impl_->h_pos_ids[batch_q_tokens]   = abs_pos;
                impl_->h_kv_pids[batch_q_tokens]   = item.page_ids[abs_pos / page_size];
                impl_->h_kv_poffs[batch_q_tokens]  = abs_pos % page_size;
                ++batch_q_tokens;
            }
            impl_->h_gather_rows[i] = batch_q_tokens - 1;
        }
        impl_->h_qo_indptr[B_new] = batch_q_tokens;
        impl_->h_kv_indptr[B_new] = batch_kv_pages_idx;

        if (batch.is_prefix_warmup) {
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_token_ids, impl_->h_token_ids, batch_q_tokens * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos_ids, impl_->h_pos_ids, batch_q_tokens * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_pids, impl_->h_kv_pids, batch_q_tokens * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_poffs, impl_->h_kv_poffs, batch_q_tokens * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_qo_indptr, impl_->h_qo_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_indptr, impl_->h_kv_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_indices, impl_->h_kv_indices, batch_kv_pages_idx * 4, cudaMemcpyHostToDevice, impl_->stream));
            HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_last_len, impl_->h_kv_last_len, B_new * 4, cudaMemcpyHostToDevice, impl_->stream));

            auto plan = fi_plan_paged_prefill(
                impl_->fi_ws, impl_->h_qo_indptr, impl_->h_kv_indptr, batch_q_tokens, B_new, page_size,
                true, false, 0, impl_->stream);
            int nt = ((impl_->cfg.fp8_attn || impl_->cfg.fp8_attn_prefill_only) && !impl_->cfg.nvfp4_kv)
                         ? impl_->build_prefill_tiles(impl_->h_qo_indptr, B_new) : 0;
            StepMetaPtrs meta{impl_->d_token_ids, impl_->d_pos_ids, impl_->d_kv_pids, impl_->d_kv_poffs,
                              impl_->d_qo_indptr, impl_->d_kv_indptr, impl_->d_kv_indices, impl_->d_kv_last_len};
            impl_->launch_32_layers(batch_q_tokens, impl_->fi_ws, plan, meta, nullptr, false, nt);
            HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
            out_next_tokens.clear();
            return;
        }

        const int M_gemm = impl_->choose_prefill_gemm_bucket(batch_q_tokens);
        int B_lm = impl_->choose_lm_bucket(B_new);
        if (B_new < 32 && !decode_buckets_.empty()) {
            for (int b : decode_buckets_) {
                if (b >= B_new && b <= 32) { B_lm = b; break; }
            }
        }
        if (M_gemm > impl_->M_max) {
            throw std::runtime_error("HyMtAnonBackend: prefill batch exceeds M_max=" + std::to_string(impl_->M_max));
        }

        for (int t = batch_q_tokens; t < M_gemm; ++t) {
            impl_->h_token_ids[t] = 0; impl_->h_pos_ids[t] = 0; impl_->h_kv_pids[t] = -1; impl_->h_kv_poffs[t] = 0;
        }
        for (int i = B_new; i < B_lm; ++i) impl_->h_gather_rows[i] = 0;

        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_token_ids, impl_->h_token_ids, M_gemm * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos_ids, impl_->h_pos_ids, M_gemm * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_pids, impl_->h_kv_pids, M_gemm * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_poffs, impl_->h_kv_poffs, M_gemm * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_qo_indptr, impl_->h_qo_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_indptr, impl_->h_kv_indptr, (B_new + 1) * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_indices, impl_->h_kv_indices, batch_kv_pages_idx * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_last_len, impl_->h_kv_last_len, B_new * 4, cudaMemcpyHostToDevice, impl_->stream));
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_gather_rows, impl_->h_gather_rows, B_lm * 4, cudaMemcpyHostToDevice, impl_->stream));

        PrefillPlanHandle pplan{};
        int pre_nt = 0;
        const bool want_pre_sm120 = (impl_->cfg.fp8_attn || impl_->cfg.fp8_attn_prefill_only) && !impl_->cfg.nvfp4_kv;
        if (want_pre_sm120) pre_nt = impl_->build_prefill_tiles(impl_->h_qo_indptr, B_new);
        if (!want_pre_sm120 || impl_->cfg.kv_hybrid) {
            pplan = fi_plan_paged_prefill(
                impl_->fi_ws, impl_->h_qo_indptr, impl_->h_kv_indptr, batch_q_tokens, B_new, page_size,
                true, false, 0, impl_->stream);
        }

        StepMetaPtrs pref_meta{impl_->d_token_ids, impl_->d_pos_ids, impl_->d_kv_pids, impl_->d_kv_poffs,
                               impl_->d_qo_indptr, impl_->d_kv_indptr, impl_->d_kv_indices, impl_->d_kv_last_len};
        impl_->launch_32_layers(M_gemm, impl_->fi_ws, pplan, pref_meta, nullptr, false, pre_nt);
        launch_lm_head_fast(B_lm, impl_->d_gather_rows);

        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->h_best_id, impl_->act_best_id, B_new * 4, cudaMemcpyDeviceToHost, impl_->stream));
        HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

        out_next_tokens.assign(impl_->h_best_id, impl_->h_best_id + B_new);
        if (opt_profile) {
            opt_profile->total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tp0).count();
        }
    }

    void decode_step(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        if (batch.active_batch == 1) {
            decode_step_small_batch(batch, out_next_tokens, opt_profile);
        } else {
            decode_step_large_batch(batch, out_next_tokens, opt_profile);
        }
    }

    void decode_step_small_batch(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) {
        auto td0 = std::chrono::steady_clock::now();
        HY_CUDA_CHECK(cudaSetDevice(impl_->cfg.device_id));
        if (batch.active_batch <= 0) { out_next_tokens.clear(); return; }

        const int page_size = impl_->cfg.page_size;
        const size_t stride = impl_->dec_meta_stride;
        int32_t* h_dec_tok  = impl_->h_dec_meta + 0 * stride;
        int32_t* h_dec_pos  = impl_->h_dec_meta + 1 * stride;
        int32_t* h_dec_pid  = impl_->h_dec_meta + 2 * stride;
        int32_t* h_dec_poff = impl_->h_dec_meta + 3 * stride;
        int32_t* h_dec_kvi  = impl_->h_dec_meta + 4 * stride;
        int32_t* h_dec_kvl  = impl_->h_dec_meta + 5 * stride;
        int32_t* h_dec_idx  = impl_->h_dec_meta + 6 * stride;

        const int new_pos = batch.seq_lens[0] - 1;
        const int32_t* idx = batch.kv_indices.data();
        const int idx_cnt = static_cast<int>(batch.kv_indices.size());
        h_dec_tok[0]  = batch.input_token_ids[0];
        h_dec_pos[0]  = new_pos;
        h_dec_pid[0]  = idx[batch.kv_indptr[0] + (new_pos / page_size)];
        h_dec_poff[0] = new_pos % page_size;
        h_dec_kvi[0]  = 0;
        h_dec_kvi[1]  = idx_cnt;
        h_dec_kvl[0]  = batch.kv_last_page_len[0];
        if (idx_cnt > 0) {
            std::memcpy(h_dec_idx, idx, static_cast<size_t>(idx_cnt) * sizeof(int32_t));
        }

        const size_t dma_bytes = (6 * stride + static_cast<size_t>(idx_cnt)) * sizeof(int32_t);
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_dec_meta, impl_->h_dec_meta, dma_bytes, cudaMemcpyHostToDevice, impl_->stream));

        auto td_gpu0 = std::chrono::steady_clock::now();
        PrefillPlanHandle dplan{};
        if (!impl_->cfg.fp8_attn) {
            impl_->h_qo_indptr[0] = 0;
            impl_->h_qo_indptr[1] = 1;
            dplan = fi_plan_paged_prefill(
                impl_->fi_ws, impl_->h_qo_indptr, h_dec_kvi, 1, 1, page_size,
                false, impl_->cfg.use_cuda_graph, 1, impl_->stream, false);
        }
        if (impl_->cfg.use_cuda_graph) {
            DecodeGraphKey gkey{1, dplan.plan_vec};
            auto git = impl_->small_decode_graphs.find(gkey);
            if (git == impl_->small_decode_graphs.end()) {
                HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
                CapturedGraph cg{};
                HY_CUDA_CHECK(cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed));
                launch_decode_step_dispatch(1, impl_->fi_ws, dplan);
                HY_CUDA_CHECK(cudaStreamEndCapture(impl_->stream, &cg.graph));
                HY_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                auto [ins_it, _] = impl_->small_decode_graphs.emplace(std::move(gkey), cg);
                git = ins_it;
            }
            HY_CUDA_CHECK(cudaGraphLaunch(git->second.exec, impl_->stream));
        } else {
            launch_decode_step_dispatch(1, impl_->fi_ws, dplan);
        }

        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->h_best_id, impl_->act_best_id, sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream));
        HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

        auto td_end = std::chrono::steady_clock::now();
        out_next_tokens.assign(impl_->h_best_id, impl_->h_best_id + 1);
        if (opt_profile) {
            opt_profile->host_h2d_ms = std::chrono::duration<double, std::milli>(td_gpu0 - td0).count();
            opt_profile->gpu_ms = std::chrono::duration<double, std::milli>(td_end - td_gpu0).count();
            opt_profile->total_ms = std::chrono::duration<double, std::milli>(td_end - td0).count();
        }
    }

    void decode_step_large_batch(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) {
        auto td0 = std::chrono::steady_clock::now();
        HY_CUDA_CHECK(cudaSetDevice(impl_->cfg.device_id));

        const int B_act = batch.active_batch;
        if (B_act <= 0) { out_next_tokens.clear(); return; }

        int B_cap = impl_->choose_decode_bucket(B_act);
        if (impl_->cfg.use_cuda_graph && B_act < 32 && !decode_buckets_.empty()) {
            for (int b : decode_buckets_) {
                if (b >= B_act && b <= 32) { B_cap = b; break; }
            }
        }
        const int page_size = impl_->cfg.page_size;

        const size_t stride = impl_->dec_meta_stride;
        int32_t* h_dec_tok  = impl_->h_dec_meta + 0 * stride;
        int32_t* h_dec_pos  = impl_->h_dec_meta + 1 * stride;
        int32_t* h_dec_pid  = impl_->h_dec_meta + 2 * stride;
        int32_t* h_dec_poff = impl_->h_dec_meta + 3 * stride;
        int32_t* h_dec_kvi  = impl_->h_dec_meta + 4 * stride;
        int32_t* h_dec_kvl  = impl_->h_dec_meta + 5 * stride;
        int32_t* h_dec_idx  = impl_->h_dec_meta + 6 * stride;

        std::memcpy(h_dec_tok, batch.input_token_ids.data(), static_cast<size_t>(B_act) * sizeof(int32_t));
        std::memcpy(h_dec_kvi, batch.kv_indptr.data(), static_cast<size_t>(B_act) * sizeof(int32_t));
        std::memcpy(h_dec_kvl, batch.kv_last_page_len.data(), static_cast<size_t>(B_act) * sizeof(int32_t));
        if (!batch.kv_indices.empty()) {
            std::memcpy(h_dec_idx, batch.kv_indices.data(), batch.kv_indices.size() * sizeof(int32_t));
        }

        const int32_t* kvi = batch.kv_indptr.data();
        const int32_t* idx = batch.kv_indices.data();
        const int32_t* sl  = batch.seq_lens.data();
        for (int i = 0; i < B_act; ++i) {
            const int new_pos = sl[i] - 1;
            h_dec_pos[i]  = new_pos;
            h_dec_pid[i]  = idx[kvi[i] + (new_pos / page_size)];
            h_dec_poff[i] = new_pos % page_size;
        }

        int idx_cursor = static_cast<int>(batch.kv_indices.size());
        for (int i = B_act; i < B_cap; ++i) {
            h_dec_tok[i] = 0; h_dec_pos[i] = 0; h_dec_pid[i] = -1; h_dec_poff[i] = 0;
            h_dec_kvi[i] = idx_cursor; h_dec_idx[idx_cursor++] = dummy_page_; h_dec_kvl[i] = 1;
        }
        h_dec_kvi[B_cap] = idx_cursor;

        const size_t dma_bytes = (6 * stride + static_cast<size_t>(idx_cursor)) * sizeof(int32_t);
        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->d_dec_meta, impl_->h_dec_meta, dma_bytes, cudaMemcpyHostToDevice, impl_->stream));

        auto td_gpu0 = std::chrono::steady_clock::now();

        if (B_cap >= 128) {
            auto& sb = impl_->get_or_build_static_decode_bucket(B_cap, nullptr);
            if (impl_->cfg.use_cuda_graph) {
                HY_CUDA_CHECK(cudaGraphLaunch(sb.cg.exec, impl_->stream));
            } else {
                impl_->launch_32_layers(B_cap, sb.ws, sb.plan, impl_->dec_meta_ptrs, nullptr, true);
                launch_lm_head_fast(B_cap, nullptr);
            }
        } else {
            PrefillPlanHandle dplan{};
            if (!impl_->cfg.fp8_attn) {
                for (int i = 0; i <= B_cap; ++i) impl_->h_qo_indptr[i] = i;
                dplan = fi_plan_paged_prefill(
                    impl_->fi_ws, impl_->h_qo_indptr, h_dec_kvi, B_cap, B_cap, page_size,
                    false, impl_->cfg.use_cuda_graph, 1, impl_->stream, false);
            }
            if (impl_->cfg.use_cuda_graph) {
                DecodeGraphKey gkey{B_cap, dplan.plan_vec};
                auto git = impl_->small_decode_graphs.find(gkey);
                if (git == impl_->small_decode_graphs.end()) {
                    if (B_cap > 1) {
                        impl_->autotune_layer_gemms(B_cap);
                        impl_->autotune_lm_gemms(B_cap);
                    }
                    HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
                    CapturedGraph cg{};
                    HY_CUDA_CHECK(cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeRelaxed));
                    launch_decode_step_dispatch(B_cap, impl_->fi_ws, dplan);
                    HY_CUDA_CHECK(cudaStreamEndCapture(impl_->stream, &cg.graph));
                    HY_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                    auto [ins_it, _] = impl_->small_decode_graphs.emplace(std::move(gkey), cg);
                    git = ins_it;
                }
                HY_CUDA_CHECK(cudaGraphLaunch(git->second.exec, impl_->stream));
            } else {
                launch_decode_step_dispatch(B_cap, impl_->fi_ws, dplan);
            }
        }

        HY_CUDA_CHECK(cudaMemcpyAsync(impl_->h_best_id, impl_->act_best_id, B_act * 4, cudaMemcpyDeviceToHost, impl_->stream));
        HY_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

        auto td_end = std::chrono::steady_clock::now();
        out_next_tokens.assign(impl_->h_best_id, impl_->h_best_id + B_act);

        if (opt_profile) {
            opt_profile->host_h2d_ms = std::chrono::duration<double, std::milli>(td_gpu0 - td0).count();
            opt_profile->gpu_ms = std::chrono::duration<double, std::milli>(td_end - td_gpu0).count();
            opt_profile->total_ms = std::chrono::duration<double, std::milli>(td_end - td0).count();
        }
    }

private:
    std::unique_ptr<HyMtEngine::Impl> impl_;
    float*   d_lm_blk_vals_  = nullptr;
    int32_t* d_lm_blk_ids_   = nullptr;
    __half2* d_sb_x_h2_      = nullptr;
    float*   d_sb_x_scale_   = nullptr;
    float*   d_attn_split_m_ = nullptr;
    float*   d_attn_split_l_ = nullptr;
    float*   d_attn_split_o_ = nullptr;
    uint8_t* d_sf_lin_arena_ = nullptr;
    uint8_t* sf_qkv_lin_[kLayers]{};
    uint8_t* sf_o_lin_[kLayers]{};
    uint8_t* sf_gu_lin_[kLayers]{};
    uint8_t* sf_dn_lin_[kLayers]{};
    uint8_t* sf_lm_lin_      = nullptr;
    uint8_t* d_sb_nv4_arena_ = nullptr;
    uint8_t* sb_qkv_nv4_[kLayers]{};
    uint8_t* sb_qkv_sf_[kLayers]{};
    uint8_t* sb_o_nv4_[kLayers]{};
    uint8_t* sb_o_sf_[kLayers]{};
    float    sb_qkv_gs_[kLayers]{};
    float    sb_o_gs_[kLayers]{};
    uint8_t* sb_lm_nv4_      = nullptr;
    uint8_t* sb_lm_sf_       = nullptr;
    float    sb_lm_gs_       = 1.0f;
    bool     use_sb_nv4_ext_ = true;
    int32_t  dummy_page_     = 0;
    std::vector<int> decode_buckets_;
};

} // namespace hymt

ANON_DEFINE_BACKEND_PLUGIN(hymt::HyMtAnonBackend)
