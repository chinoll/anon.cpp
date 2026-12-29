#pragma once

#include "mc_common.hpp"
#include "mc_kernels.cuh"

namespace mc {

// ============================================================================
// Gated DeltaNet (GDN) Kernels V5 (1.55 TB/s GDDR7, Zero Wasted R/W!):
//   - Vectorized uint4 Ring-Buffer Conv1d+SiLU Decode (-67% conv_state writes
//     and bit-flips, 2.02x faster via transposed conv_w [4, 8192]!)
//   - k4-packed internal state layout [slot, head(32), k_grp4(32), v(128), 4]:
//       FP32 -> float4 (128b) | FP16/BF16 -> uint2 (64b)
//       INT8_*/FP8_* -> char4/uchar4 (32b = 128B/warp!) | INT4_G16 -> uint16_t
//       -> 4x fewer LDG/STG instructions (major J/TF reduction!)
//   - Fused GDN Decode + Qwen3_5MoeRMSNormGated + Dynamic FP8 Amax (1 CTA of
//     512 threads = 1 full v_head for B >= 8): eliminates 30 kernel launches,
//     244 MB/step intermediate global R/W, and 75% redundant Q/K reads!
// ============================================================================

// Transpose conv_w [8192, 4] -> [4, 8192] once at init() for 100% coalesced uint4 loads!
__global__ void k_transpose_conv_w(
    const __nv_bfloat16* __restrict__ src, // [8192, 4]
    __nv_bfloat16* __restrict__ dst        // [4, 8192]
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    dst[0 * 8192 + c] = src[c * 4 + 0];
    dst[1 * 8192 + c] = src[c * 4 + 1];
    dst[2 * 8192 + c] = src[c * 4 + 2];
    dst[3 * 8192 + c] = src[c * 4 + 3];
}

// V11: Transpose conv_w [8192, 4] BF16 -> [4, 8192] FP16 (__half) for native __hfma2 FP8-conv decode!
__global__ void k_transpose_conv_w_fp16(
    const __nv_bfloat16* __restrict__ src, // [8192, 4]
    __half* __restrict__ dst               // [4, 8192]
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    dst[0 * 8192 + c] = __float2half(__bfloat162float(src[c * 4 + 0]));
    dst[1 * 8192 + c] = __float2half(__bfloat162float(src[c * 4 + 1]));
    dst[2 * 8192 + c] = __float2half(__bfloat162float(src[c * 4 + 2]));
    dst[3 * 8192 + c] = __float2half(__bfloat162float(src[c * 4 + 3]));
}

// Vectorized uint4 Conv1d Prefill (writes last 3 vectors into conv_state[slot, 0..2] & sets ring_head[slot]=0)
// Supports ConvFp8=false (BF16, 16B/vec) and ConvFp8=true (FP8 E4M3, 8B/vec -> -50% conv VRAM & traffic!)
// Grid: (1024/256 = 4, B), Block: 256
template <bool ConvFp8 = false>
__global__ void k_gdn_conv1d_silu_prefill(
    const __nv_bfloat16* __restrict__ in_all,   // [T_tot, 12352]
    const __nv_bfloat16* __restrict__ conv_w_T, // [4, 8192]
    const int32_t* __restrict__ seq_starts,     // [B]
    const int32_t* __restrict__ seq_lens,       // [B]
    const int32_t* __restrict__ seq_slots,      // [B]
    int32_t* __restrict__ conv_ring_head,       // [max_slots] (reset to 0)
    __nv_bfloat16* __restrict__ qkv_out,        // [T_tot, 8192]
    void* __restrict__ conv_state_raw,          // [max_slots, 3, 8192] BF16 or FP8 E4M3
    int B
) {
    int c8 = blockIdx.x * blockDim.x + threadIdx.x; // 0..1023
    int b  = blockIdx.y;
    if (b >= B || c8 >= 1024) return;

    int beg  = seq_starts[b];
    int len  = seq_lens[b];
    int slot = seq_slots[b];
    if (c8 == 0 && conv_ring_head) conv_ring_head[slot] = 0;

    uint4 vw0 = reinterpret_cast<const uint4*>(conv_w_T + 0 * 8192)[c8];
    uint4 vw1 = reinterpret_cast<const uint4*>(conv_w_T + 1 * 8192)[c8];
    uint4 vw2 = reinterpret_cast<const uint4*>(conv_w_T + 2 * 8192)[c8];
    uint4 vw3 = reinterpret_cast<const uint4*>(conv_w_T + 3 * 8192)[c8];

    float w0[8], w1[8], w2[8], w3[8];
    float h0[8], h1[8], h2[8];
    if constexpr (ConvFp8) {
        const __half *pw0 = reinterpret_cast<const __half*>(&vw0);
        const __half *pw1 = reinterpret_cast<const __half*>(&vw1);
        const __half *pw2 = reinterpret_cast<const __half*>(&vw2);
        const __half *pw3 = reinterpret_cast<const __half*>(&vw3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = __half2float(pw0[j]); w1[j] = __half2float(pw1[j]);
            w2[j] = __half2float(pw2[j]); w3[j] = __half2float(pw3[j]);
            h0[j] = h1[j] = h2[j] = 0.0f;
        }
    } else {
        const __nv_bfloat16 *pw0 = reinterpret_cast<const __nv_bfloat16*>(&vw0);
        const __nv_bfloat16 *pw1 = reinterpret_cast<const __nv_bfloat16*>(&vw1);
        const __nv_bfloat16 *pw2 = reinterpret_cast<const __nv_bfloat16*>(&vw2);
        const __nv_bfloat16 *pw3 = reinterpret_cast<const __nv_bfloat16*>(&vw3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = __bfloat162float(pw0[j]); w1[j] = __bfloat162float(pw1[j]);
            w2[j] = __bfloat162float(pw2[j]); w3[j] = __bfloat162float(pw3[j]);
            h0[j] = h1[j] = h2[j] = 0.0f;
        }
    }

    for (int t = 0; t < len; ++t) {
        uint4 vx = reinterpret_cast<const uint4*>(in_all + (size_t)(beg + t) * 12352)[c8];
        const __nv_bfloat16* bx = reinterpret_cast<const __nv_bfloat16*>(&vx);
        uint4 vo;
        __nv_bfloat16* bo = reinterpret_cast<__nv_bfloat16*>(&vo);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = __bfloat162float(bx[j]);
            float y = h0[j] * w0[j] + h1[j] * w1[j] + h2[j] * w2[j] + x * w3[j];
            bo[j] = __float2bfloat16(silu_f(y));
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x;
        }
        reinterpret_cast<uint4*>(qkv_out + (size_t)(beg + t) * 8192)[c8] = vo;
    }

    if constexpr (ConvFp8) {
        auto pack8_fp8 = [](const float f[8]) -> uint2 {
            uint2 p;
            uint16_t* o = reinterpret_cast<uint16_t*>(&p);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j] = __nv_cvt_float2_to_fp8x2(make_float2(f[2 * j], f[2 * j + 1]), __NV_SATFINITE, __NV_E4M3);
            }
            return p;
        };
        uint8_t* cs = reinterpret_cast<uint8_t*>(conv_state_raw) + (size_t)slot * 3 * 8192;
        reinterpret_cast<uint2*>(cs + 0 * 8192)[c8] = pack8_fp8(h0);
        reinterpret_cast<uint2*>(cs + 1 * 8192)[c8] = pack8_fp8(h1);
        reinterpret_cast<uint2*>(cs + 2 * 8192)[c8] = pack8_fp8(h2);
    } else {
        uint4 vh0, vh1, vh2;
        __nv_bfloat16 *bh0 = reinterpret_cast<__nv_bfloat16*>(&vh0);
        __nv_bfloat16 *bh1 = reinterpret_cast<__nv_bfloat16*>(&vh1);
        __nv_bfloat16 *bh2 = reinterpret_cast<__nv_bfloat16*>(&vh2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bh0[j] = __float2bfloat16(h0[j]);
            bh1[j] = __float2bfloat16(h1[j]);
            bh2[j] = __float2bfloat16(h2[j]);
        }
        __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(conv_state_raw) + (size_t)slot * 3 * 8192;
        reinterpret_cast<uint4*>(cs + 0 * 8192)[c8] = vh0;
        reinterpret_cast<uint4*>(cs + 1 * 8192)[c8] = vh1;
        reinterpret_cast<uint4*>(cs + 2 * 8192)[c8] = vh2;
    }
}

// V12 Time-Parallel Vectorized uint4 Conv1d Prefill (100% SM saturation even at B=1..3 long 4x 9-crop!)
//   Eliminates the 12-CTA serial 2,349-step bottleneck -> launches dim3(4, (T + 31) / 32) CTAs!
//   Bit-exact identical to k_gdn_conv1d_silu_prefill (also writes final 3-tap conv_state & ring_head=0).
template <bool ConvFp8 = false>
__global__ void k_gdn_conv1d_silu_prefill_par(
    const __nv_bfloat16* __restrict__ in_all,   // [T_tot, 12352]
    const __nv_bfloat16* __restrict__ conv_w_T, // [4, 8192] (BF16 or FP16 when ConvFp8=true)
    const int32_t* __restrict__ seq_starts,     // [B]
    const int32_t* __restrict__ seq_lens,       // [B]
    const int32_t* __restrict__ seq_slots,      // [B]
    int32_t* __restrict__ conv_ring_head,       // [max_slots] (reset to 0)
    __nv_bfloat16* __restrict__ qkv_out,        // [T_tot, 8192]
    void* __restrict__ conv_state_raw,          // [max_slots, 3, 8192] BF16 or FP8 E4M3
    int B, int T_tot
) {
    const int c8    = blockIdx.x * blockDim.x + threadIdx.x; // 0..1023
    const int t_beg = blockIdx.y * 32;
    if (c8 >= 1024 || t_beg >= T_tot) return;
    const int t_end = min(t_beg + 32, T_tot);

    // Binary search sequence b owning t_beg (B <= 128 -> <= 7 steps!)
    int lo = 0, hi = B - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (seq_starts[mid] <= t_beg) lo = mid;
        else hi = mid - 1;
    }
    int b    = lo;
    int sbeg = seq_starts[b];
    int send = sbeg + seq_lens[b];
    int slot = seq_slots[b];

    uint4 vw0 = reinterpret_cast<const uint4*>(conv_w_T + 0 * 8192)[c8];
    uint4 vw1 = reinterpret_cast<const uint4*>(conv_w_T + 1 * 8192)[c8];
    uint4 vw2 = reinterpret_cast<const uint4*>(conv_w_T + 2 * 8192)[c8];
    uint4 vw3 = reinterpret_cast<const uint4*>(conv_w_T + 3 * 8192)[c8];
    float w0[8], w1[8], w2[8], w3[8];
    if constexpr (ConvFp8) {
        const __half *pw0 = reinterpret_cast<const __half*>(&vw0);
        const __half *pw1 = reinterpret_cast<const __half*>(&vw1);
        const __half *pw2 = reinterpret_cast<const __half*>(&vw2);
        const __half *pw3 = reinterpret_cast<const __half*>(&vw3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = __half2float(pw0[j]); w1[j] = __half2float(pw1[j]);
            w2[j] = __half2float(pw2[j]); w3[j] = __half2float(pw3[j]);
        }
    } else {
        const __nv_bfloat16 *pw0 = reinterpret_cast<const __nv_bfloat16*>(&vw0);
        const __nv_bfloat16 *pw1 = reinterpret_cast<const __nv_bfloat16*>(&vw1);
        const __nv_bfloat16 *pw2 = reinterpret_cast<const __nv_bfloat16*>(&vw2);
        const __nv_bfloat16 *pw3 = reinterpret_cast<const __nv_bfloat16*>(&vw3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = __bfloat162float(pw0[j]); w1[j] = __bfloat162float(pw1[j]);
            w2[j] = __bfloat162float(pw2[j]); w3[j] = __bfloat162float(pw3[j]);
        }
    }

    auto load_tap = [&](int t_pos, float dst[8]) {
        if (t_pos >= sbeg) {
            uint4 v = reinterpret_cast<const uint4*>(in_all + (size_t)t_pos * 12352)[c8];
            const __nv_bfloat16* bptr = reinterpret_cast<const __nv_bfloat16*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = __bfloat162float(bptr[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = 0.0f;
        }
    };

    float h0[8], h1[8], h2[8];
    load_tap(t_beg - 3, h0);
    load_tap(t_beg - 2, h1);
    load_tap(t_beg - 1, h2);

    for (int t = t_beg; t < t_end; ++t) {
        if (t >= send) {
            while (b + 1 < B && t >= send) {
                ++b;
                sbeg = seq_starts[b];
                send = sbeg + seq_lens[b];
                slot = seq_slots[b];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) h0[j] = h1[j] = h2[j] = 0.0f;
        }
        uint4 vx = reinterpret_cast<const uint4*>(in_all + (size_t)t * 12352)[c8];
        const __nv_bfloat16* bx = reinterpret_cast<const __nv_bfloat16*>(&vx);
        uint4 vo;
        __nv_bfloat16* bo = reinterpret_cast<__nv_bfloat16*>(&vo);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = __bfloat162float(bx[j]);
            float y = h0[j] * w0[j] + h1[j] * w1[j] + h2[j] * w2[j] + x * w3[j];
            bo[j] = __float2bfloat16(silu_f(y));
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x;
        }
        reinterpret_cast<uint4*>(qkv_out + (size_t)t * 8192)[c8] = vo;

        if (t == send - 1) {
            if (c8 == 0 && conv_ring_head) conv_ring_head[slot] = 0;
            if constexpr (ConvFp8) {
                auto pack8_fp8 = [](const float f[8]) -> uint2 {
                    uint2 p;
                    uint16_t* o = reinterpret_cast<uint16_t*>(&p);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o[j] = __nv_cvt_float2_to_fp8x2(make_float2(f[2 * j], f[2 * j + 1]), __NV_SATFINITE, __NV_E4M3);
                    }
                    return p;
                };
                uint8_t* cs = reinterpret_cast<uint8_t*>(conv_state_raw) + (size_t)slot * 3 * 8192;
                reinterpret_cast<uint2*>(cs + 0 * 8192)[c8] = pack8_fp8(h0);
                reinterpret_cast<uint2*>(cs + 1 * 8192)[c8] = pack8_fp8(h1);
                reinterpret_cast<uint2*>(cs + 2 * 8192)[c8] = pack8_fp8(h2);
            } else {
                uint4 vh0, vh1, vh2;
                __nv_bfloat16 *bh0 = reinterpret_cast<__nv_bfloat16*>(&vh0);
                __nv_bfloat16 *bh1 = reinterpret_cast<__nv_bfloat16*>(&vh1);
                __nv_bfloat16 *bh2 = reinterpret_cast<__nv_bfloat16*>(&vh2);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    bh0[j] = __float2bfloat16(h0[j]);
                    bh1[j] = __float2bfloat16(h1[j]);
                    bh2[j] = __float2bfloat16(h2[j]);
                }
                __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(conv_state_raw) + (size_t)slot * 3 * 8192;
                reinterpret_cast<uint4*>(cs + 0 * 8192)[c8] = vh0;
                reinterpret_cast<uint4*>(cs + 1 * 8192)[c8] = vh1;
                reinterpret_cast<uint4*>(cs + 2 * 8192)[c8] = vh2;
            }
        }
    }
}

// Vectorized uint4 Ring-Buffer Conv1d Decode (writes ONLY 1/3 conv_state slots -> -67% writes & bit-flips!)
// Grid: (1024/256 = 4, B), Block: 256
template <bool ConvFp8 = false>
__global__ void k_gdn_conv1d_silu_decode(
    const __nv_bfloat16* __restrict__ in_all,   // [B, 12352]
    const __nv_bfloat16* __restrict__ conv_w_T, // [4, 8192]
    const int32_t* __restrict__ seq_slots,      // [B]
    const int32_t* __restrict__ conv_ring_head, // [max_slots] (0, 1, or 2)
    __nv_bfloat16* __restrict__ qkv_out,        // [B, 8192]
    void* __restrict__ conv_state_raw,          // [max_slots, 3, 8192] BF16 or FP8 E4M3
    int B
) {
    int c8 = blockIdx.x * blockDim.x + threadIdx.x; // 0..1023
    int b  = blockIdx.y;
    if (b >= B || c8 >= 1024) return;

    int slot = seq_slots[b];
    int s0 = conv_ring_head[slot];
    int s1 = (s0 == 2) ? 0 : (s0 + 1);
    int s2 = (s1 == 2) ? 0 : (s1 + 1);

    uint4 vx = reinterpret_cast<const uint4*>(in_all + (size_t)b * 12352)[c8];
    uint4 w0 = reinterpret_cast<const uint4*>(conv_w_T + 0 * 8192)[c8];
    uint4 w1 = reinterpret_cast<const uint4*>(conv_w_T + 1 * 8192)[c8];
    uint4 w2 = reinterpret_cast<const uint4*>(conv_w_T + 2 * 8192)[c8];
    uint4 w3 = reinterpret_cast<const uint4*>(conv_w_T + 3 * 8192)[c8];

    const __nv_bfloat162 *bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162 *pw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162 *pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    const __nv_bfloat162 *pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
    const __nv_bfloat162 *pw3 = reinterpret_cast<const __nv_bfloat162*>(&w3);

    uint4 vo;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
    if constexpr (ConvFp8) {
        uint8_t* cs = reinterpret_cast<uint8_t*>(conv_state_raw) + (size_t)slot * 3 * 8192;
        uint2 v0 = reinterpret_cast<const uint2*>(cs + (size_t)s0 * 8192)[c8];
        uint2 v1 = reinterpret_cast<const uint2*>(cs + (size_t)s1 * 8192)[c8];
        uint2 v2 = reinterpret_cast<const uint2*>(cs + (size_t)s2 * 8192)[c8];
        const uint16_t* h0 = reinterpret_cast<const uint16_t*>(&v0);
        const uint16_t* h1 = reinterpret_cast<const uint16_t*>(&v1);
        const uint16_t* h2 = reinterpret_cast<const uint16_t*>(&v2);
        const __half2* hw0 = reinterpret_cast<const __half2*>(&w0);
        const __half2* hw1 = reinterpret_cast<const __half2*>(&w1);
        const __half2* hw2 = reinterpret_cast<const __half2*>(&w2);
        const __half2* hw3 = reinterpret_cast<const __half2*>(&w3);
        uint2 vx_q;
        uint16_t* oq = reinterpret_cast<uint16_t*>(&vx_q);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h0[j]), __NV_E4M3);
            __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h1[j]), __NV_E4M3);
            __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h2[j]), __NV_E4M3);
            float2 fx = __bfloat1622float2(bx[j]);
            __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&r0), hw0[j]);
            acc = __hfma2(*reinterpret_cast<const __half2*>(&r1), hw1[j], acc);
            acc = __hfma2(*reinterpret_cast<const __half2*>(&r2), hw2[j], acc);
            acc = __hfma2(__float22half2_rn(fx), hw3[j], acc);
            float2 fy = __half22float2(acc);
            bo[j] = __floats2bfloat162_rn(silu_f(fy.x), silu_f(fy.y));
            oq[j] = __nv_cvt_float2_to_fp8x2(fx, __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint2*>(cs + (size_t)s0 * 8192)[c8] = vx_q;
    } else {
        __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(conv_state_raw) + (size_t)slot * 3 * 8192;
        uint4 v0 = reinterpret_cast<const uint4*>(cs + (size_t)s0 * 8192)[c8];
        uint4 v1 = reinterpret_cast<const uint4*>(cs + (size_t)s1 * 8192)[c8];
        uint4 v2 = reinterpret_cast<const uint4*>(cs + (size_t)s2 * 8192)[c8];
        const __nv_bfloat162 *b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162 *b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]), fx = __bfloat1622float2(bx[j]);
            float2 u0 = __bfloat1622float2(pw0[j]), u1 = __bfloat1622float2(pw1[j]);
            float2 u2 = __bfloat1622float2(pw2[j]), u3 = __bfloat1622float2(pw3[j]);
            float y0 = f0.x * u0.x + f1.x * u1.x + f2.x * u2.x + fx.x * u3.x;
            float y1 = f0.y * u0.y + f1.y * u1.y + f2.y * u2.y + fx.y * u3.y;
            bo[j] = __floats2bfloat162_rn(silu_f(y0), silu_f(y1));
        }
        reinterpret_cast<uint4*>(cs + (size_t)s0 * 8192)[c8] = vx;
    }
    reinterpret_cast<uint4*>(qkv_out + (size_t)b * 8192)[c8] = vo;
}

// ============================================================================
// Vectorized Coalesced State Load / Store helpers for all 9 GDN state modes
//   Global layout:
//     - FP32:                  [head, k_grp4(32),  v(128), 4]  float4   (128b)
//     - BF16 / FP16:           [head, k_grp4(32),  v(128), 4]  uint2    (64b)
//     - FP8_* / INT8_*:        [head, k_grp16(8),  v(128), 16] uint4    (128b -> 2x LDG.128/STG.128!)
//       + FP8_COL/INT8_COL scale shrunk from FP32 -> __half (-50% scale traffic!)
//       + Hardware __nv_cvt_fp8x2_to_halfraw2 & __nv_cvt_float2_to_fp8x2!
//     - INT4_G16:              [head, k_grp4(32),  v(128), 4]  uint16_t (16b)
//     - NVFP4_G16:             [head, kg(4),       v(128), 16] uint4    (1x LDG.128 + 1x LDG.32 __half2, ZERO barrier!)
//   Thread owns k = kg*32 .. kg*32+31 (32 k-elements) at column v_col!
// ============================================================================
template <GdnStateMode Mode>
__device__ __forceinline__ void gdn_load_state_k4(
    const void* __restrict__ state_base,
    const void* __restrict__ scale_base,
    int slot, int v_head, int kg, int v_col,
    float s_reg[32]
) {
    const size_t head_idx = (size_t)slot * 32 + v_head;
    const int k4_base = kg * 8;

    if constexpr (Mode == GdnStateMode::FP32) {
        const float4* p = reinterpret_cast<const float4*>(state_base) + head_idx * 4096;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float4 v = p[(k4_base + g) * 128 + v_col];
            s_reg[g * 4 + 0] = v.x; s_reg[g * 4 + 1] = v.y;
            s_reg[g * 4 + 2] = v.z; s_reg[g * 4 + 3] = v.w;
        }
    } else if constexpr (Mode == GdnStateMode::BF16) {
        const uint2* p = reinterpret_cast<const uint2*>(state_base) + head_idx * 4096;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint2 v = p[(k4_base + g) * 128 + v_col];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            s_reg[g * 4 + 0] = f0.x; s_reg[g * 4 + 1] = f0.y;
            s_reg[g * 4 + 2] = f1.x; s_reg[g * 4 + 3] = f1.y;
        }
    } else if constexpr (Mode == GdnStateMode::FP16) {
        const uint2* p = reinterpret_cast<const uint2*>(state_base) + head_idx * 4096;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint2 v = p[(k4_base + g) * 128 + v_col];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            float2 f0 = __half22float2(h2[0]);
            float2 f1 = __half22float2(h2[1]);
            s_reg[g * 4 + 0] = f0.x; s_reg[g * 4 + 1] = f0.y;
            s_reg[g * 4 + 2] = f1.x; s_reg[g * 4 + 3] = f1.y;
        }
    } else if constexpr (Mode == GdnStateMode::FP8_COL) {
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 1024;
        float sc = __half2float(reinterpret_cast<const __half*>(scale_base)[head_idx * 128 + v_col]);
        uint4 u0 = p[(kg * 2 + 0) * 128 + v_col];
        uint4 u1 = p[(kg * 2 + 1) * 128 + v_col];
        const uint16_t* h0 = reinterpret_cast<const uint16_t*>(&u0);
        const uint16_t* h1 = reinterpret_cast<const uint16_t*>(&u1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h0[i]), __NV_E4M3);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
            s_reg[i * 2 + 0] = f0.x * sc;
            s_reg[i * 2 + 1] = f0.y * sc;
            __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h1[i]), __NV_E4M3);
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
            s_reg[16 + i * 2 + 0] = f1.x * sc;
            s_reg[16 + i * 2 + 1] = f1.y * sc;
        }
    } else if constexpr (Mode == GdnStateMode::INT8_COL) {
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 1024;
        float sc = __half2float(reinterpret_cast<const __half*>(scale_base)[head_idx * 128 + v_col]);
        uint4 u0 = p[(kg * 2 + 0) * 128 + v_col];
        uint4 u1 = p[(kg * 2 + 1) * 128 + v_col];
        const int8_t* c0 = reinterpret_cast<const int8_t*>(&u0);
        const int8_t* c1 = reinterpret_cast<const int8_t*>(&u1);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_reg[i]      = (float)c0[i] * sc;
            s_reg[16 + i] = (float)c1[i] * sc;
        }
    } else if constexpr (Mode == GdnStateMode::INT8_G16) {
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 1024;
        const __half* sp = reinterpret_cast<const __half*>(scale_base) + head_idx * 1024;
        float sc0 = __half2float(sp[(kg * 2 + 0) * 128 + v_col]);
        float sc1 = __half2float(sp[(kg * 2 + 1) * 128 + v_col]);
        uint4 u0 = p[(kg * 2 + 0) * 128 + v_col];
        uint4 u1 = p[(kg * 2 + 1) * 128 + v_col];
        const int8_t* c0 = reinterpret_cast<const int8_t*>(&u0);
        const int8_t* c1 = reinterpret_cast<const int8_t*>(&u1);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_reg[i]      = (float)c0[i] * sc0;
            s_reg[16 + i] = (float)c1[i] * sc1;
        }
    } else if constexpr (Mode == GdnStateMode::FP8_G16) {
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 1024;
        const __half* sp = reinterpret_cast<const __half*>(scale_base) + head_idx * 1024;
        float sc0 = __half2float(sp[(kg * 2 + 0) * 128 + v_col]);
        float sc1 = __half2float(sp[(kg * 2 + 1) * 128 + v_col]);
        uint4 u0 = p[(kg * 2 + 0) * 128 + v_col];
        uint4 u1 = p[(kg * 2 + 1) * 128 + v_col];
        const uint16_t* h0 = reinterpret_cast<const uint16_t*>(&u0);
        const uint16_t* h1 = reinterpret_cast<const uint16_t*>(&u1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h0[i]), __NV_E4M3);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
            s_reg[i * 2 + 0] = f0.x * sc0;
            s_reg[i * 2 + 1] = f0.y * sc0;
            __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h1[i]), __NV_E4M3);
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
            s_reg[16 + i * 2 + 0] = f1.x * sc1;
            s_reg[16 + i * 2 + 1] = f1.y * sc1;
        }
    } else if constexpr (Mode == GdnStateMode::INT4_G16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(state_base) + head_idx * 4096;
        const __half* sp = reinterpret_cast<const __half*>(scale_base) + head_idx * 1024;
        float sc0 = __half2float(sp[(kg * 2 + 0) * 128 + v_col]);
        float sc1 = __half2float(sp[(kg * 2 + 1) * 128 + v_col]);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint16_t pk = p[(k4_base + g) * 128 + v_col];
            float sc = (g < 4) ? sc0 : sc1;
            s_reg[g * 4 + 0] = (float)((int8_t)((pk & 0x0F) << 4) >> 4) * sc;
            s_reg[g * 4 + 1] = (float)((int8_t)(((pk >> 4) & 0x0F) << 4) >> 4) * sc;
            s_reg[g * 4 + 2] = (float)((int8_t)(((pk >> 8) & 0x0F) << 4) >> 4) * sc;
            s_reg[g * 4 + 3] = (float)((int8_t)(((pk >> 12) & 0x0F) << 4) >> 4) * sc;
        }
    } else if constexpr (Mode == GdnStateMode::NVFP4_G16) {
        // V10/V11 SM120 Native E2M1 + FP8 E5M2 scale: 1x LDG.CS.128 (32 FP4) + 1x LDG.CS.16 (2x E5M2)
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 512;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(scale_base) + head_idx * 512;
        uint4 pk = __ldcs(&p[kg * 128 + v_col]);
        uint16_t raw_sc = __ldcs(&sp[kg * 128 + v_col]);
        __half2_raw hrs = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw_sc), __NV_E5M2);
        float2 sc2 = __half22float2(*reinterpret_cast<const __half2*>(&hrs));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[i]), __NV_E2M1);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
            s_reg[i * 2 + 0] = f0.x * sc2.x;
            s_reg[i * 2 + 1] = f0.y * sc2.x;
            __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[8 + i]), __NV_E2M1);
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
            s_reg[16 + i * 2 + 0] = f1.x * sc2.y;
            s_reg[16 + i * 2 + 1] = f1.y * sc2.y;
        }
    } else if constexpr (Mode == GdnStateMode::NVFP4_G32) {
        // V11 SM120 Native E2M1 + Block-32 FP8 E5M2 scale: 1x LDG.CS.128 + 1x LDG.CS.8 (-50% scale VRAM/traffic!)
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 512;
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(scale_base) + head_idx * 512;
        uint4 pk = __ldcs(&p[kg * 128 + v_col]);
        uint8_t raw_sc = __ldcs(&sp[kg * 128 + v_col]);
        __half_raw hrs = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw_sc), __NV_E5M2);
        float sc = __half2float(*reinterpret_cast<const __half*>(&hrs));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[i]), __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            s_reg[i * 2 + 0] = f.x * sc;
            s_reg[i * 2 + 1] = f.y * sc;
        }
    } else if constexpr (Mode == GdnStateMode::NVFP4_COL) {
        // V11.2 SM120 Native E2M1 + Per-Col-128 FP8 E5M2 scale (4 KiB/layer, 4x fewer scale loads!)
        const uint4* p = reinterpret_cast<const uint4*>(state_base) + head_idx * 512;
        uint4 pk = __ldcs(&p[kg * 128 + v_col]);
        uint8_t raw_sc = reinterpret_cast<const uint8_t*>(scale_base)[head_idx * 128 + v_col];
        __half_raw hrs = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw_sc), __NV_E5M2);
        float sc = __half2float(*reinterpret_cast<const __half*>(&hrs));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[i]), __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            s_reg[i * 2 + 0] = f.x * sc;
            s_reg[i * 2 + 1] = f.y * sc;
        }
    }
}

template <GdnStateMode Mode, int V_STRIDE>
__device__ __forceinline__ void gdn_store_state_k4(
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    int slot, int v_head, int kg, int local_v, int v_col,
    const float s_reg[32],
    float sm_amax[4][V_STRIDE],
    bool amax_already_synced = false
) {
    const size_t head_idx = (size_t)slot * 32 + v_head;
    const int k4_base = kg * 8;

    if constexpr (Mode == GdnStateMode::FP32) {
        float4* p = reinterpret_cast<float4*>(state_base) + head_idx * 4096;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            p[(k4_base + g) * 128 + v_col] = make_float4(s_reg[g*4+0], s_reg[g*4+1], s_reg[g*4+2], s_reg[g*4+3]);
        }
    } else if constexpr (Mode == GdnStateMode::BF16) {
        uint2* p = reinterpret_cast<uint2*>(state_base) + head_idx * 4096;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint2 v;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
            b2[0] = __floats2bfloat162_rn(s_reg[g*4+0], s_reg[g*4+1]);
            b2[1] = __floats2bfloat162_rn(s_reg[g*4+2], s_reg[g*4+3]);
            p[(k4_base + g) * 128 + v_col] = v;
        }
    } else if constexpr (Mode == GdnStateMode::FP16) {
        uint2* p = reinterpret_cast<uint2*>(state_base) + head_idx * 4096;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint2 v;
            __half2* h2 = reinterpret_cast<__half2*>(&v);
            h2[0] = __floats2half2_rn(s_reg[g*4+0], s_reg[g*4+1]);
            h2[1] = __floats2half2_rn(s_reg[g*4+2], s_reg[g*4+3]);
            p[(k4_base + g) * 128 + v_col] = v;
        }
    } else if constexpr (Mode == GdnStateMode::FP8_COL || Mode == GdnStateMode::INT8_COL) {
        if (!amax_already_synced) {
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(s_reg[j]));
            sm_amax[kg][local_v] = am;
            __syncthreads();
        }
        float gmax = fmaxf(fmaxf(sm_amax[0][local_v], sm_amax[1][local_v]),
                           fmaxf(sm_amax[2][local_v], sm_amax[3][local_v]));
        constexpr float QMAX = (Mode == GdnStateMode::FP8_COL) ? 448.0f : 127.0f;
        __half hsc = __float2half((gmax > 1e-7f) ? (gmax * (1.0f / QMAX)) : 0.0f);
        float sc = __half2float(hsc);
        if (gmax > 0.0f && sc == 0.0f) { hsc = __ushort_as_half(1); sc = __half2float(hsc); }
        if (kg == 0) reinterpret_cast<__half*>(scale_base)[head_idx * 128 + v_col] = hsc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        uint4* p = reinterpret_cast<uint4*>(state_base) + head_idx * 1024;
        uint4 u0, u1;
        if constexpr (Mode == GdnStateMode::FP8_COL) {
            uint16_t* o0 = reinterpret_cast<uint16_t*>(&u0);
            uint16_t* o1 = reinterpret_cast<uint16_t*>(&u1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o0[i] = __nv_cvt_float2_to_fp8x2(make_float2(s_reg[i*2+0] * inv, s_reg[i*2+1] * inv), __NV_SATFINITE, __NV_E4M3);
                o1[i] = __nv_cvt_float2_to_fp8x2(make_float2(s_reg[16+i*2+0] * inv, s_reg[16+i*2+1] * inv), __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            int8_t* c0 = reinterpret_cast<int8_t*>(&u0);
            int8_t* c1 = reinterpret_cast<int8_t*>(&u1);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                c0[i] = (int8_t)fminf(fmaxf(rintf(s_reg[i] * inv), -127.0f), 127.0f);
                c1[i] = (int8_t)fminf(fmaxf(rintf(s_reg[16 + i] * inv), -127.0f), 127.0f);
            }
        }
        p[(kg * 2 + 0) * 128 + v_col] = u0;
        p[(kg * 2 + 1) * 128 + v_col] = u1;
    } else if constexpr (Mode == GdnStateMode::INT8_G16 || Mode == GdnStateMode::FP8_G16) {
        __half* sp = reinterpret_cast<__half*>(scale_base) + head_idx * 1024;
        uint4* p   = reinterpret_cast<uint4*>(state_base) + head_idx * 1024;
        constexpr float QMAX = (Mode == GdnStateMode::FP8_G16) ? 448.0f : 127.0f;
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            int base_j = grp * 16;
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(s_reg[base_j + j]));
            __half hsc = __float2half((am > 1e-7f) ? (am * (1.0f / QMAX)) : 0.0f);
            float sc = __half2float(hsc);
            if (am > 0.0f && sc == 0.0f) { hsc = __ushort_as_half(1); sc = __half2float(hsc); }
            sp[(kg * 2 + grp) * 128 + v_col] = hsc;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint4 u;
            if constexpr (Mode == GdnStateMode::FP8_G16) {
                uint16_t* o = reinterpret_cast<uint16_t*>(&u);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[i] = __nv_cvt_float2_to_fp8x2(make_float2(s_reg[base_j + i*2 + 0] * inv, s_reg[base_j + i*2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                }
            } else {
                int8_t* c = reinterpret_cast<int8_t*>(&u);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    c[i] = (int8_t)fminf(fmaxf(rintf(s_reg[base_j + i] * inv), -127.0f), 127.0f);
                }
            }
            p[(kg * 2 + grp) * 128 + v_col] = u;
        }
    } else if constexpr (Mode == GdnStateMode::INT4_G16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(state_base) + head_idx * 4096;
        __half* sp = reinterpret_cast<__half*>(scale_base) + head_idx * 1024;
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            int base_j = grp * 16;
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(s_reg[base_j + j]));
            __half hsc = __float2half((am > 1e-7f) ? (am * (1.0f / 7.0f)) : 0.0f);
            float sc = __half2float(hsc);
            if (am > 0.0f && sc == 0.0f) { hsc = __ushort_as_half(1); sc = __half2float(hsc); }
            sp[(kg * 2 + grp) * 128 + v_col] = hsc;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                int jb = base_j + g * 4;
                uint16_t q0 = (uint16_t)((int)fminf(fmaxf(rintf(s_reg[jb+0] * inv), -7.0f), 7.0f) & 0x0F);
                uint16_t q1 = (uint16_t)((int)fminf(fmaxf(rintf(s_reg[jb+1] * inv), -7.0f), 7.0f) & 0x0F);
                uint16_t q2 = (uint16_t)((int)fminf(fmaxf(rintf(s_reg[jb+2] * inv), -7.0f), 7.0f) & 0x0F);
                uint16_t q3 = (uint16_t)((int)fminf(fmaxf(rintf(s_reg[jb+3] * inv), -7.0f), 7.0f) & 0x0F);
                p[(k4_base + grp * 4 + g) * 128 + v_col] = (uint16_t)(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
            }
        }
    } else if constexpr (Mode == GdnStateMode::NVFP4_G16) {
        // V10/V11 SM120 Native E2M1 + FP8 E5M2 scale: ZERO barriers, 1x STG.CS.128 + 1x STG.CS.16 (L1/L2 streaming!)
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            am0 = fmaxf(am0, fabsf(s_reg[j]));
            am1 = fmaxf(am1, fabsf(s_reg[16 + j]));
        }
        float req0 = (am0 > 1e-7f) ? (am0 * (1.0f / 6.0f)) : 0.0f;
        float req1 = (am1 > 1e-7f) ? (am1 * (1.0f / 6.0f)) : 0.0f;
        uint16_t raw_sc = __nv_cvt_float2_to_fp8x2(make_float2(req0, req1), __NV_SATFINITE, __NV_E5M2);
        if (am0 > 0.0f && (raw_sc & 0x007Fu) == 0u) raw_sc = (raw_sc & 0xFF00u) | 0x0001u;
        if (am1 > 0.0f && (raw_sc & 0x7F00u) == 0u) raw_sc = (raw_sc & 0x00FFu) | 0x0100u;
        __stcs(&reinterpret_cast<uint16_t*>(scale_base)[head_idx * 512 + kg * 128 + v_col], raw_sc);
        __half2_raw hrs = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw_sc), __NV_E5M2);
        float2 sc2 = __half22float2(*reinterpret_cast<const __half2*>(&hrs));
        float inv0 = (sc2.x > 0.0f) ? (1.0f / sc2.x) : 0.0f;
        float inv1 = (sc2.y > 0.0f) ? (1.0f / sc2.y) : 0.0f;
        uint4 pk;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&pk);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            pb[i]     = __nv_cvt_float2_to_fp4x2(make_float2(s_reg[i*2+0] * inv0, s_reg[i*2+1] * inv0), __NV_E2M1, cudaRoundNearest);
            pb[8 + i] = __nv_cvt_float2_to_fp4x2(make_float2(s_reg[16+i*2+0] * inv1, s_reg[16+i*2+1] * inv1), __NV_E2M1, cudaRoundNearest);
        }
        __stcs(&reinterpret_cast<uint4*>(state_base)[head_idx * 512 + kg * 128 + v_col], pk);
    } else if constexpr (Mode == GdnStateMode::NVFP4_G32) {
        // V11 SM120 Native E2M1 + Block-32 FP8 E5M2 scale: 1 amax, 1 rcp, 1x STG.CS.128 + 1x STG.CS.8!
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(s_reg[j]));
        float req = (am > 1e-7f) ? (am * (1.0f / 6.0f)) : 0.0f;
        uint8_t raw_sc = static_cast<uint8_t>(__nv_cvt_float_to_fp8(req, __NV_SATFINITE, __NV_E5M2));
        if (am > 0.0f && (raw_sc & 0x7Fu) == 0u) raw_sc = 0x01u;
        __stcs(&reinterpret_cast<uint8_t*>(scale_base)[head_idx * 512 + kg * 128 + v_col], raw_sc);
        __half_raw hrs = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw_sc), __NV_E5M2);
        float sc = __half2float(*reinterpret_cast<const __half*>(&hrs));
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint4 pk;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&pk);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            pb[i] = __nv_cvt_float2_to_fp4x2(make_float2(s_reg[i*2+0] * inv, s_reg[i*2+1] * inv), __NV_E2M1, cudaRoundNearest);
        }
        __stcs(&reinterpret_cast<uint4*>(state_base)[head_idx * 512 + kg * 128 + v_col], pk);
    } else if constexpr (Mode == GdnStateMode::NVFP4_COL) {
        // V11.2 Per-Col-128 E5M2 scale: ZERO extra barrier (uses sm_out barrier!), 4 KiB/layer scale!
        if (!amax_already_synced) {
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(s_reg[j]));
            sm_amax[kg][local_v] = am;
            __syncthreads();
        }
        float gmax = fmaxf(fmaxf(sm_amax[0][local_v], sm_amax[1][local_v]),
                           fmaxf(sm_amax[2][local_v], sm_amax[3][local_v]));
        float req = (gmax > 1e-7f) ? (gmax * (1.0f / 6.0f)) : 0.0f;
        uint8_t raw_sc = static_cast<uint8_t>(__nv_cvt_float_to_fp8(req, __NV_SATFINITE, __NV_E5M2));
        if (gmax > 0.0f && (raw_sc & 0x7Fu) == 0u) raw_sc = 0x01u;
        if (kg == 0) reinterpret_cast<uint8_t*>(scale_base)[head_idx * 128 + v_col] = raw_sc;
        __half_raw hrs = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw_sc), __NV_E5M2);
        float sc = __half2float(*reinterpret_cast<const __half*>(&hrs));
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint4 pk;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&pk);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            pb[i] = __nv_cvt_float2_to_fp4x2(make_float2(s_reg[i*2+0] * inv, s_reg[i*2+1] * inv), __NV_E2M1, cudaRoundNearest);
        }
        __stcs(&reinterpret_cast<uint4*>(state_base)[head_idx * 512 + kg * 128 + v_col], pk);
    }
}

// ============================================================================
// V8 CHUNKWISE PARALLEL WY TENSOR CORE GDN PREFILL (C=32, 419 TFLOPS BF16 MMA!)
//   Replaces 627-step sequential CUDA-core loop (2,508 barriers/layer!) with
//   exact algebraic WY chunked recurrence (20 chunks x 9 barriers, 100% TC!).
//   Grid: (32 * 2, B) [64 CTAs/seq, each owning 64 V-cols], Block: 256 (8 warps)
//   SMEM: 42.6 KiB static (aliased with final_s[128][65] for unified state store!)
// ============================================================================
__device__ __forceinline__ void gdn_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t gdn_pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 v(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <GdnStateMode Mode>
__global__ void k_gdn_prefill_chunk32_tc(
    const __nv_bfloat16* __restrict__ qkv_c,
    const __nv_bfloat16* __restrict__ in_all,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ seq_slots,
    __nv_bfloat16* __restrict__ out,
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    int B
) {
    const int v_head = blockIdx.x >> 1; // 0..31
    const int v_half = blockIdx.x & 1;  // 0..1
    const int v_off  = v_half * 64;
    const int k_head = v_head >> 1;     // 0..15
    const int b      = blockIdx.y;
    if (b >= B) return;

    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int gid  = lane >> 2;         // 0..7
    const int tid  = lane & 3;          // 0..3

    const int beg  = seq_starts[b];
    const int len  = seq_lens[b];
    const int slot = seq_slots[b];

    const float neg_exp_A = -expf(a_log[v_head]);
    const float dtb       = dt_bias[v_head];
    constexpr float kQScale = 0.08838834764831845f;

    // Persistent FP32 state S[128, 64] in warp MMA registers:
    //   warp w owns rows k = w*16 .. w*16+15, all 64 V cols (8 tiles of m16n8)!
    float s_acc[8][4];
    #pragma unroll
    for (int vn = 0; vn < 8; ++vn) s_acc[vn][0] = s_acc[vn][1] = s_acc[vn][2] = s_acc[vn][3] = 0.0f;

    union GdnChunkSmem {
        struct {
            __nv_bfloat16 q[32][136];    // 8,704 B
            __nv_bfloat16 k[32][136];    // 8,704 B
            __nv_bfloat16 w[32][136];    // 8,704 B
            __nv_bfloat16 v[32][72];     // 4,608 B (reused as s_tile[32][72] in Step 5!)
            __nv_bfloat16 vnew[32][72];  // 4,608 B (holds U then V_new = U - W S!)
            float         A[32][36];     // 4,608 B (strictly-lower A -> in-place T=(I+A)^-1!)
            __nv_bfloat16 M[32][36];     // 2,304 B (causal exp(G_i-G_j) Q K^T!)
            float         g[32];         //   128 B
            float         G[32];         //   128 B
            float         beta[32];      //   128 B
        } c;
        struct {
            float final_s[128][65];      // 33,280 B
            float amax[4][64];           //  1,024 B
        } st;
    };
    __shared__ GdnChunkSmem sm;

    for (int t_beg = 0; t_beg < len; t_beg += 32) {
        const int L = min(32, len - t_beg);

        // 1. Load & L2-normalize Q, K, load V, compute beta & g (8 warps x 4 rows = 32 rows!)
        for (int r = warp; r < 32; r += 8) {
            if (r < L) {
                const size_t tidx = (size_t)(beg + t_beg + r);
                const __nv_bfloat16* row_qkv = qkv_c + tidx * 8192;
                const __nv_bfloat16* row_in  = in_all + tidx * 12352;

                // 32 lanes x 4 elems = 128 elems -> 1-warp L2 norm (ZERO CTA barrier!)
                uint2 q_raw = *reinterpret_cast<const uint2*>(row_qkv + k_head * 128 + lane * 4);
                uint2 k_raw = *reinterpret_cast<const uint2*>(row_qkv + 2048 + k_head * 128 + lane * 4);
                const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
                const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
                float2 qf0 = __bfloat1622float2(qb2[0]), qf1 = __bfloat1622float2(qb2[1]);
                float2 kf0 = __bfloat1622float2(kb2[0]), kf1 = __bfloat1622float2(kb2[1]);
                float qsq = warp_reduce_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
                float ksq = warp_reduce_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
                float inv_q = rsqrtf(qsq + 1e-6f) * kQScale;
                float inv_k = rsqrtf(ksq + 1e-6f);

                uint2 qo_raw, ko_raw;
                __nv_bfloat162* qo2 = reinterpret_cast<__nv_bfloat162*>(&qo_raw);
                __nv_bfloat162* ko2 = reinterpret_cast<__nv_bfloat162*>(&ko_raw);
                qo2[0] = __floats2bfloat162_rn(qf0.x * inv_q, qf0.y * inv_q);
                qo2[1] = __floats2bfloat162_rn(qf1.x * inv_q, qf1.y * inv_q);
                ko2[0] = __floats2bfloat162_rn(kf0.x * inv_k, kf0.y * inv_k);
                ko2[1] = __floats2bfloat162_rn(kf1.x * inv_k, kf1.y * inv_k);
                *reinterpret_cast<uint2*>(&sm.c.q[r][lane * 4]) = qo_raw;
                *reinterpret_cast<uint2*>(&sm.c.k[r][lane * 4]) = ko_raw;

                // 32 lanes x 2 elems = 64 V cols
                *reinterpret_cast<uint32_t*>(&sm.c.v[r][lane * 2]) =
                    *reinterpret_cast<const uint32_t*>(row_qkv + 4096 + v_head * 128 + v_off + lane * 2);

                if (lane == 0) {
                    float b_raw = __bfloat162float(row_in[12288 + v_head]);
                    float a_raw = __bfloat162float(row_in[12320 + v_head]);
                    float sp_x  = a_raw + dtb;
                    float softp = (sp_x > 20.0f) ? sp_x : log1pf(__expf(sp_x));
                    sm.c.beta[r] = sigmoid_f(b_raw);
                    sm.c.g[r]    = neg_exp_A * softp;
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.c.q[r][lane * 4]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&sm.c.k[r][lane * 4]) = make_uint2(0, 0);
                *reinterpret_cast<uint32_t*>(&sm.c.v[r][lane * 2]) = 0;
                if (lane == 0) { sm.c.beta[r] = 0.0f; sm.c.g[r] = 0.0f; }
            }
        }
        __syncthreads();

        // Warp-0 inclusive prefix sum G[i] = sum_{r=0}^i g[r] (<= 0!)
        if (warp == 0) {
            float gv = sm.c.g[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) gv += up;
            }
            sm.c.G[lane] = gv;
        }
        __syncthreads();

        // 2. Simultaneous Tensor Core K@K^T -> A[32,32] and Q@K^T -> M_attn[32,32] (8 warps = 2x4 tiles!)
        {
            const int m = warp >> 2; // 0..1
            const int n = warp & 3;  // 0..3
            const int r0 = m * 16 + gid, r1 = r0 + 8;
            const int kr = n * 8 + gid;
            float kk0 = 0.0f, kk1 = 0.0f, kk2 = 0.0f, kk3 = 0.0f;
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const int k0 = kb * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.c.k[kr][k0 + tid * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.c.k[kr][k0 + tid * 2 + 8]);
                uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&sm.c.k[r0][k0 + tid * 2]);
                uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&sm.c.k[r1][k0 + tid * 2]);
                uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&sm.c.k[r0][k0 + tid * 2 + 8]);
                uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&sm.c.k[r1][k0 + tid * 2 + 8]);
                gdn_mma_bf16_m16n8k16(kk0, kk1, kk2, kk3, ka0, ka1, ka2, ka3, b0, b1);

                uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sm.c.q[r0][k0 + tid * 2]);
                uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sm.c.q[r1][k0 + tid * 2]);
                uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sm.c.q[r0][k0 + tid * 2 + 8]);
                uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sm.c.q[r1][k0 + tid * 2 + 8]);
                gdn_mma_bf16_m16n8k16(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, b0, b1);
            }
            const int c0 = n * 8 + tid * 2;
            const int c1 = c0 + 1;
            const float Gr0 = sm.c.G[r0], Gr1 = sm.c.G[r1];
            const float Gc0 = sm.c.G[c0], Gc1 = sm.c.G[c1];
            const float br0 = sm.c.beta[r0], br1 = sm.c.beta[r1];

            float e00 = (r0 >= c0) ? __expf(Gr0 - Gc0) : 0.0f;
            float e01 = (r0 >= c1) ? __expf(Gr0 - Gc1) : 0.0f;
            float e10 = (r1 >= c0) ? __expf(Gr1 - Gc0) : 0.0f;
            float e11 = (r1 >= c1) ? __expf(Gr1 - Gc1) : 0.0f;

            sm.c.A[r0][c0] = (r0 > c0) ? (kk0 * br0 * e00) : 0.0f;
            sm.c.A[r0][c1] = (r0 > c1) ? (kk1 * br0 * e01) : 0.0f;
            sm.c.A[r1][c0] = (r1 > c0) ? (kk2 * br1 * e10) : 0.0f;
            sm.c.A[r1][c1] = (r1 > c1) ? (kk3 * br1 * e11) : 0.0f;

            sm.c.M[r0][c0] = __float2bfloat16((r0 >= c0) ? (qk0 * e00) : 0.0f);
            sm.c.M[r0][c1] = __float2bfloat16((r0 >= c1) ? (qk1 * e01) : 0.0f);
            sm.c.M[r1][c0] = __float2bfloat16((r1 >= c0) ? (qk2 * e10) : 0.0f);
            sm.c.M[r1][c1] = __float2bfloat16((r1 >= c1) ? (qk3 * e11) : 0.0f);
        }
        __syncthreads();

        // 3. V12 8-Warp Parallel Block-8/16/32 FP32 Exact Inversion (I + A)^-1 -> T (90x fewer critical-path FMAs!)
        //    Phase 3a: Warps 0..3 invert the four 8x8 diagonal blocks in registers (ZERO __syncwarp!),
        //              CONCURRENTLY Warps 4..7 prepare Q_scaled, K_beta_eg, K_decay, V_beta!
        if (warp < 4) {
            const int base = warp * 8;
            if (lane < 8) {
                float t_col[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) t_col[r] = (r == lane) ? 1.0f : 0.0f;
                #pragma unroll
                for (int i = 1; i < 8; ++i) {
                    if (lane < i) {
                        float s = -sm.c.A[base + i][base + lane];
                        #pragma unroll
                        for (int m = 1; m < i; ++m) {
                            if (m > lane) s = fmaf(-sm.c.A[base + i][base + m], t_col[m], s);
                        }
                        t_col[i] = s;
                    }
                }
                __syncwarp(0xFFu); // All lanes 0..7 finish reading sm.c.A before in-place overwrite!
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r >= lane) sm.c.A[base + r][base + lane] = t_col[r];
                }
            }
        } else {
            const float G_end = sm.c.G[31];
            for (int r = warp - 4; r < 32; r += 4) {
                const float eg  = __expf(sm.c.G[r]);
                const float bt  = sm.c.beta[r];
                const float beg = bt * eg;
                const float kd  = (r < L) ? __expf(G_end - sm.c.G[r]) : 0.0f;

                uint2 qr = *reinterpret_cast<const uint2*>(&sm.c.q[r][lane * 4]);
                uint2 kr = *reinterpret_cast<const uint2*>(&sm.c.k[r][lane * 4]);
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qr);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kr);
                float2 q0 = __bfloat1622float2(qb[0]), q1 = __bfloat1622float2(qb[1]);
                float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);

                uint2 q_sc, k_w, k_dec;
                reinterpret_cast<__nv_bfloat162*>(&q_sc)[0]  = __floats2bfloat162_rn(q0.x * eg,  q0.y * eg);
                reinterpret_cast<__nv_bfloat162*>(&q_sc)[1]  = __floats2bfloat162_rn(q1.x * eg,  q1.y * eg);
                reinterpret_cast<__nv_bfloat162*>(&k_w)[0]   = __floats2bfloat162_rn(k0.x * beg, k0.y * beg);
                reinterpret_cast<__nv_bfloat162*>(&k_w)[1]   = __floats2bfloat162_rn(k1.x * beg, k1.y * beg);
                reinterpret_cast<__nv_bfloat162*>(&k_dec)[0] = __floats2bfloat162_rn(k0.x * kd,  k0.y * kd);
                reinterpret_cast<__nv_bfloat162*>(&k_dec)[1] = __floats2bfloat162_rn(k1.x * kd,  k1.y * kd);
                *reinterpret_cast<uint2*>(&sm.c.q[r][lane * 4]) = q_sc;
                *reinterpret_cast<uint2*>(&sm.c.w[r][lane * 4]) = k_w;
                *reinterpret_cast<uint2*>(&sm.c.k[r][lane * 4]) = k_dec;

                uint32_t vr = *reinterpret_cast<const uint32_t*>(&sm.c.v[r][lane * 2]);
                float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr));
                __nv_bfloat162 vb = __floats2bfloat162_rn(vf.x * bt, vf.y * bt);
                *reinterpret_cast<uint32_t*>(&sm.c.v[r][lane * 2]) = *reinterpret_cast<const uint32_t*>(&vb);
            }
        }
        __syncthreads();

        // Phase 3b: Two 8x8 off-diagonals T_10 = -T_11 * A_10 * T_00 and T_32 = -T_33 * A_32 * T_22 (128 threads, 1 elem/thread!)
        //   Uses unused strictly-upper triangle sm.c.A[0..15][16..31] as temp scratch (ZERO extra SMEM!)
        if (threadIdx.x < 128) {
            const int blk = threadIdx.x >> 6; // 0 -> (1,0), 1 -> (3,2)
            const int idx = threadIdx.x & 63;
            const int r   = idx >> 3;         // 0..7
            const int c   = idx & 7;          // 0..7
            const int rb  = blk * 16 + 8;
            const int cb  = blk * 16;
            float s = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= c) s = fmaf(sm.c.A[rb + r][cb + m], sm.c.A[cb + m][cb + c], s);
            }
            sm.c.A[blk * 8 + r][16 + c] = s;
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            const int blk = threadIdx.x >> 6;
            const int idx = threadIdx.x & 63;
            const int r   = idx >> 3;
            const int c   = idx & 7;
            const int rb  = blk * 16 + 8;
            const int cb  = blk * 16;
            float s = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m <= r) s = fmaf(sm.c.A[rb + r][rb + m], sm.c.A[blk * 8 + m][16 + c], s);
            }
            sm.c.A[rb + r][cb + c] = -s;
        }
        __syncthreads();

        // Phase 3c: Full 16x16 bottom-left block T_21 = -T_22 * A_21 * T_11 (ALL 256 threads, 1 elem/thread!)
        {
            const int r = threadIdx.x >> 4; // 0..15
            const int c = threadIdx.x & 15; // 0..15
            float s = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= c) s = fmaf(sm.c.A[16 + r][m], sm.c.A[m][c], s);
            }
            sm.c.A[r][16 + c] = s;
        }
        __syncthreads();
        {
            const int r = threadIdx.x >> 4;
            const int c = threadIdx.x & 15;
            float s = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m <= r) s = fmaf(sm.c.A[16 + r][16 + m], sm.c.A[m][16 + c], s);
            }
            sm.c.A[16 + r][c] = -s;
        }
        __syncthreads();
        // Restore strictly-upper triangle sm.c.A[0..15][16..31] to 0.0f before Step 4 TC MMA!
        sm.c.A[threadIdx.x >> 4][16 + (threadIdx.x & 15)] = 0.0f;
        __syncthreads();

        // 4. Tensor Core U = T @ V_beta (-> sm.c.vnew) AND W = T @ K_beta_eg (-> regs -> sm.c.w)!
        {
            const int m    = warp >> 2; // 0..1
            const int ngrp = warp & 3;  // 0..3
            const int r0   = m * 16 + gid, r1 = r0 + 8;

            float w_acc[4][4], u_acc[2][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) w_acc[i][0] = w_acc[i][1] = w_acc[i][2] = w_acc[i][3] = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) u_acc[i][0] = u_acc[i][1] = u_acc[i][2] = u_acc[i][3] = 0.0f;

            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int k0 = kb * 16;
                uint32_t a0 = gdn_pack_bf16x2(__float2bfloat16(sm.c.A[r0][k0 + tid * 2]),     __float2bfloat16(sm.c.A[r0][k0 + tid * 2 + 1]));
                uint32_t a1 = gdn_pack_bf16x2(__float2bfloat16(sm.c.A[r1][k0 + tid * 2]),     __float2bfloat16(sm.c.A[r1][k0 + tid * 2 + 1]));
                uint32_t a2 = gdn_pack_bf16x2(__float2bfloat16(sm.c.A[r0][k0 + tid * 2 + 8]), __float2bfloat16(sm.c.A[r0][k0 + tid * 2 + 9]));
                uint32_t a3 = gdn_pack_bf16x2(__float2bfloat16(sm.c.A[r1][k0 + tid * 2 + 8]), __float2bfloat16(sm.c.A[r1][k0 + tid * 2 + 9]));

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = ngrp * 32 + nt * 8 + gid;
                    uint32_t b0 = gdn_pack_bf16x2(sm.c.w[k0 + tid * 2][col],     sm.c.w[k0 + tid * 2 + 1][col]);
                    uint32_t b1 = gdn_pack_bf16x2(sm.c.w[k0 + tid * 2 + 8][col], sm.c.w[k0 + tid * 2 + 9][col]);
                    gdn_mma_bf16_m16n8k16(w_acc[nt][0], w_acc[nt][1], w_acc[nt][2], w_acc[nt][3], a0, a1, a2, a3, b0, b1);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = ngrp * 16 + nt * 8 + gid;
                    uint32_t b0 = gdn_pack_bf16x2(sm.c.v[k0 + tid * 2][col],     sm.c.v[k0 + tid * 2 + 1][col]);
                    uint32_t b1 = gdn_pack_bf16x2(sm.c.v[k0 + tid * 2 + 8][col], sm.c.v[k0 + tid * 2 + 9][col]);
                    gdn_mma_bf16_m16n8k16(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            // Write U to sm.c.vnew immediately (disjoint from sm.c.w & sm.c.v!)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = ngrp * 16 + nt * 8 + tid * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.c.vnew[r0][c0]) = __floats2bfloat162_rn(u_acc[nt][0], u_acc[nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.c.vnew[r1][c0]) = __floats2bfloat162_rn(u_acc[nt][2], u_acc[nt][3]);
            }
            __syncthreads();
            // Now safe to overwrite sm.c.w with W!
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = ngrp * 32 + nt * 8 + tid * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.c.w[r0][c0]) = __floats2bfloat162_rn(w_acc[nt][0], w_acc[nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.c.w[r1][c0]) = __floats2bfloat162_rn(w_acc[nt][2], w_acc[nt][3]);
            }
        }
        __syncthreads();

        // 5. Simultaneous Tensor Core WS = W @ S_prev (warps 0..3) AND QS = Q_scaled @ S_prev (warps 4..7)!
        //    Streams S_prev in 4 slices of K=32 through dead sm.c.v[32][72] (ZERO extra SMEM!)
        const int sub_w = warp & 3;
        const int om    = sub_w >> 1; // 0..1
        const int ongrp = sub_w & 1;  // 0..1 (32 V cols per warp!)
        const int or0   = om * 16 + gid, or1 = or0 + 8;

        float oq_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) oq_acc[nt][0] = oq_acc[nt][1] = oq_acc[nt][2] = oq_acc[nt][3] = 0.0f;

        if (t_beg > 0) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (warp == ks * 2 || warp == ks * 2 + 1) {
                    const int sr0 = (warp - ks * 2) * 16 + gid;
                    const int sr1 = sr0 + 8;
                    #pragma unroll
                    for (int vn = 0; vn < 8; ++vn) {
                        const int vc = vn * 8 + tid * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&sm.c.v[sr0][vc]) = __floats2bfloat162_rn(s_acc[vn][0], s_acc[vn][1]);
                        *reinterpret_cast<__nv_bfloat162*>(&sm.c.v[sr1][vc]) = __floats2bfloat162_rn(s_acc[vn][2], s_acc[vn][3]);
                    }
                }
                __syncthreads();

                const __nv_bfloat16 (*srcA)[136] = (warp < 4) ? sm.c.w : sm.c.q;
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    const int k_src = ks * 32 + kb * 16;
                    const int k_st  = kb * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&srcA[or0][k_src + tid * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&srcA[or1][k_src + tid * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&srcA[or0][k_src + tid * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&srcA[or1][k_src + tid * 2 + 8]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int col = ongrp * 32 + nt * 8 + gid;
                        uint32_t b0 = gdn_pack_bf16x2(sm.c.v[k_st + tid * 2][col],     sm.c.v[k_st + tid * 2 + 1][col]);
                        uint32_t b1 = gdn_pack_bf16x2(sm.c.v[k_st + tid * 2 + 8][col], sm.c.v[k_st + tid * 2 + 9][col]);
                        gdn_mma_bf16_m16n8k16(oq_acc[nt][0], oq_acc[nt][1], oq_acc[nt][2], oq_acc[nt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncthreads();
            }

            // Warps 0..3 update sm.c.vnew = U - WS in-place (disjoint elements per thread!)
            if (warp < 4) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = ongrp * 32 + nt * 8 + tid * 2;
                    float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.c.vnew[or0][c0]));
                    float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.c.vnew[or1][c0]));
                    *reinterpret_cast<__nv_bfloat162*>(&sm.c.vnew[or0][c0]) = __floats2bfloat162_rn(u0.x - oq_acc[nt][0], u0.y - oq_acc[nt][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sm.c.vnew[or1][c0]) = __floats2bfloat162_rn(u1.x - oq_acc[nt][2], u1.y - oq_acc[nt][3]);
                }
            }
            __syncthreads();
        }

        // 6a. Output O = QS + M_attn @ V_new (warps 4..7 already hold QS in oq_acc!)
        if (warp >= 4) {
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int k0 = kb * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.c.M[or0][k0 + tid * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.c.M[or1][k0 + tid * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.c.M[or0][k0 + tid * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.c.M[or1][k0 + tid * 2 + 8]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = ongrp * 32 + nt * 8 + gid;
                    uint32_t b0 = gdn_pack_bf16x2(sm.c.vnew[k0 + tid * 2][col],     sm.c.vnew[k0 + tid * 2 + 1][col]);
                    uint32_t b1 = gdn_pack_bf16x2(sm.c.vnew[k0 + tid * 2 + 8][col], sm.c.vnew[k0 + tid * 2 + 9][col]);
                    gdn_mma_bf16_m16n8k16(oq_acc[nt][0], oq_acc[nt][1], oq_acc[nt][2], oq_acc[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = ongrp * 32 + nt * 8 + tid * 2;
                if (or0 < L) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out + (size_t)(beg + t_beg + or0) * 4096 + v_head * 128 + v_off + c0) =
                        __floats2bfloat162_rn(oq_acc[nt][0], oq_acc[nt][1]);
                }
                if (or1 < L) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        out + (size_t)(beg + t_beg + or1) * 4096 + v_head * 128 + v_off + c0) =
                        __floats2bfloat162_rn(oq_acc[nt][2], oq_acc[nt][3]);
                }
            }
        }

        // 6b. State Update S_next = exp(G_end) * S_prev + K_decay^T @ V_new (ALL 8 warps in parallel!)
        const float decay_end = __expf(sm.c.G[31]);
        #pragma unroll
        for (int vn = 0; vn < 8; ++vn) {
            s_acc[vn][0] *= decay_end; s_acc[vn][1] *= decay_end;
            s_acc[vn][2] *= decay_end; s_acc[vn][3] *= decay_end;
        }
        const int kr0 = warp * 16 + gid, kr1 = kr0 + 8;
        #pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int t0 = tb * 16;
            uint32_t a0 = gdn_pack_bf16x2(sm.c.k[t0 + tid * 2][kr0],     sm.c.k[t0 + tid * 2 + 1][kr0]);
            uint32_t a1 = gdn_pack_bf16x2(sm.c.k[t0 + tid * 2][kr1],     sm.c.k[t0 + tid * 2 + 1][kr1]);
            uint32_t a2 = gdn_pack_bf16x2(sm.c.k[t0 + tid * 2 + 8][kr0], sm.c.k[t0 + tid * 2 + 9][kr0]);
            uint32_t a3 = gdn_pack_bf16x2(sm.c.k[t0 + tid * 2 + 8][kr1], sm.c.k[t0 + tid * 2 + 9][kr1]);
            #pragma unroll
            for (int vn = 0; vn < 8; ++vn) {
                const int col = vn * 8 + gid;
                uint32_t b0 = gdn_pack_bf16x2(sm.c.vnew[t0 + tid * 2][col],     sm.c.vnew[t0 + tid * 2 + 1][col]);
                uint32_t b1 = gdn_pack_bf16x2(sm.c.vnew[t0 + tid * 2 + 8][col], sm.c.vnew[t0 + tid * 2 + 9][col]);
                gdn_mma_bf16_m16n8k16(s_acc[vn][0], s_acc[vn][1], s_acc[vn][2], s_acc[vn][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 7. Store final FP32 state via unified gdn_store_state_k4 (bit-exact layout for ALL 9 modes!)
    {
        const int kr0 = warp * 16 + gid, kr1 = kr0 + 8;
        #pragma unroll
        for (int vn = 0; vn < 8; ++vn) {
            const int vc = vn * 8 + tid * 2;
            sm.st.final_s[kr0][vc + 0] = s_acc[vn][0];
            sm.st.final_s[kr0][vc + 1] = s_acc[vn][1];
            sm.st.final_s[kr1][vc + 0] = s_acc[vn][2];
            sm.st.final_s[kr1][vc + 1] = s_acc[vn][3];
        }
    }
    __syncthreads();

    const int kg = threadIdx.x >> 6; // 0..3
    const int lv = threadIdx.x & 63; // 0..63
    const int v_col = v_off + lv;
    float s_reg[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_reg[j] = sm.st.final_s[kg * 32 + j][lv];
    gdn_store_state_k4<Mode, 64>(state_base, scale_base, slot, v_head, kg, lv, v_col, s_reg, sm.st.amax);
}

// ============================================================================
// Register-Resident Fused GDN Prefill + Direct k4-Packed Low-Bit State Store
// Grid: (4 * 32, B), Block: 128
// ============================================================================
template <GdnStateMode Mode>
__global__ void k_gdn_prefill_fused(
    const __nv_bfloat16* __restrict__ qkv_c,
    const __nv_bfloat16* __restrict__ in_all,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ seq_slots,
    __nv_bfloat16* __restrict__ out,
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    int B,
    bool skip_state_write = false
) {
    int v_head = blockIdx.x >> 2;
    int v_tile = blockIdx.x & 3;
    int k_head = v_head >> 1;
    int b = blockIdx.y;
    if (b >= B) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_col = v_tile * 32 + lane;

    int beg = seq_starts[b];
    int len = seq_lens[b];
    int slot = seq_slots[b];

    float neg_exp_A = -expf(a_log[v_head]);
    float dtb = dt_bias[v_head];
    constexpr float kQScale = 0.08838834764831845f;

    float s_reg[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_reg[j] = 0.0f;

    __shared__ float sm_q[128], sm_k[128], sm_v[32];
    __shared__ float sm_qnorm[4], sm_knorm[4];
    __shared__ float sm_red[4][32], sm_out[4][32], sm_amax[4][32];

    for (int t = 0; t < len; ++t) {
        size_t tidx = (size_t)(beg + t);
        const __nv_bfloat16* row_qkv = qkv_c + tidx * 8192;
        const __nv_bfloat16* row_in  = in_all + tidx * 12352;

        float qv = __bfloat162float(row_qkv[k_head * 128 + threadIdx.x]);
        float kv = __bfloat162float(row_qkv[2048 + k_head * 128 + threadIdx.x]);
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if (lane == 0) { sm_qnorm[warp] = qsq; sm_knorm[warp] = ksq; }
        if (warp == 0) sm_v[lane] = __bfloat162float(row_qkv[4096 + v_head * 128 + v_col]);
        __syncthreads();

        float inv_q = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * kQScale;
        float inv_k = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
        sm_q[threadIdx.x] = qv * inv_q;
        sm_k[threadIdx.x] = kv * inv_k;
        __syncthreads();

        float b_raw = __bfloat162float(row_in[12288 + v_head]);
        float a_raw = __bfloat162float(row_in[12320 + v_head]);
        float beta  = sigmoid_f(b_raw);
        float sp_x  = a_raw + dtb;
        float softp = (sp_x > 20.0f) ? sp_x : log1pf(__expf(sp_x));
        float decay = __expf(neg_exp_A * softp);

        int k0 = warp * 32;
        float p_kv = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float sv = s_reg[j] * decay;
            s_reg[j] = sv;
            p_kv = fmaf(sv, sm_k[k0 + j], p_kv);
        }
        sm_red[warp][lane] = p_kv;
        __syncthreads();

        float kv_mem = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
        float delta  = (sm_v[lane] - kv_mem) * beta;

        float p_out = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float sv = fmaf(sm_k[k0 + j], delta, s_reg[j]);
            s_reg[j] = sv;
            p_out = fmaf(sv, sm_q[k0 + j], p_out);
        }
        sm_out[warp][lane] = p_out;
        __syncthreads();

        if (warp == 0) {
            float ov = sm_out[0][lane] + sm_out[1][lane] + sm_out[2][lane] + sm_out[3][lane];
            out[tidx * 4096 + v_head * 128 + v_col] = __float2bfloat16(ov);
        }
        __syncthreads();
    }

    gdn_store_state_k4<Mode, 32>(state_base, scale_base, slot, v_head, warp, lane, v_col, s_reg, sm_amax);
}

// ============================================================================
// Low-Batch GDN Decode (B < 8): 4 CTAs/head for full SM occupancy on B=1
// ============================================================================
template <GdnStateMode Mode>
__global__ void k_gdn_decode_fused(
    const __nv_bfloat16* __restrict__ qkv_c,
    const __nv_bfloat16* __restrict__ in_all,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ seq_slots,
    __nv_bfloat16* __restrict__ out,
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    int B,
    bool skip_state_write = false
) {
    int v_head = blockIdx.x >> 2;
    int v_tile = blockIdx.x & 3;
    int k_head = v_head >> 1;
    int b = blockIdx.y;
    if (b >= B) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_col = v_tile * 32 + lane;
    int slot = seq_slots[b];

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_qkv = qkv_c + (size_t)b * 8192;
    const __nv_bfloat16* row_in  = in_all + (size_t)b * 12352;

    __shared__ float sm_q[128], sm_k[128], sm_v[32];
    __shared__ float sm_qnorm[4], sm_knorm[4];
    __shared__ float sm_red[4][32], sm_out[4][32], sm_amax[4][32];

    float qv = __bfloat162float(row_qkv[k_head * 128 + threadIdx.x]);
    float kv = __bfloat162float(row_qkv[2048 + k_head * 128 + threadIdx.x]);
    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if (lane == 0) { sm_qnorm[warp] = qsq; sm_knorm[warp] = ksq; }
    if (warp == 0) sm_v[lane] = __bfloat162float(row_qkv[4096 + v_head * 128 + v_col]);

    float s_reg[32];
    gdn_load_state_k4<Mode>(state_base, scale_base, slot, v_head, warp, v_col, s_reg);
    __syncthreads();

    float inv_q = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * kQScale;
    float inv_k = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
    sm_q[threadIdx.x] = qv * inv_q;
    sm_k[threadIdx.x] = kv * inv_k;
    __syncthreads();

    float neg_exp_A = -expf(a_log[v_head]);
    float b_raw = __bfloat162float(row_in[12288 + v_head]);
    float a_raw = __bfloat162float(row_in[12320 + v_head]);
    float beta  = sigmoid_f(b_raw);
    float sp_x  = a_raw + dt_bias[v_head];
    float softp = (sp_x > 20.0f) ? sp_x : log1pf(__expf(sp_x));
    float decay = __expf(neg_exp_A * softp);

    int k0 = warp * 32;
    float p_kv = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float sv = s_reg[j] * decay;
        s_reg[j] = sv;
        p_kv = fmaf(sv, sm_k[k0 + j], p_kv);
    }
    sm_red[warp][lane] = p_kv;
    __syncthreads();

    float kv_mem = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
    float delta  = (sm_v[lane] - kv_mem) * beta;

    float p_out = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float sv = fmaf(sm_k[k0 + j], delta, s_reg[j]);
        s_reg[j] = sv;
        p_out = fmaf(sv, sm_q[k0 + j], p_out);
    }
    sm_out[warp][lane] = p_out;
    __syncthreads();

    if (warp == 0) {
        float ov = sm_out[0][lane] + sm_out[1][lane] + sm_out[2][lane] + sm_out[3][lane];
        out[(size_t)b * 4096 + v_head * 128 + v_col] = __float2bfloat16(ov);
    }
    if (!skip_state_write) {
        gdn_store_state_k4<Mode, 32>(state_base, scale_base, slot, v_head, warp, lane, v_col, s_reg, sm_amax);
    }
}

// ============================================================================
// High-Batch FUSED GDN Decode + RMSNormGated + Dynamic FP8 Amax (B >= 8!)
//   Grid: (32, B), Block: 512 (4 k-groups x 128 v-cols = 1 full v_head/CTA!)
//   Eliminates 30 k_gdn_rmsnorm_gated launches, 244 MB/step global R/W, and
//   75% redundant Q/K/a/b global reads -> 1.55 TB/s GDDR7!
// ============================================================================
template <GdnStateMode Mode>
__global__ void k_gdn_decode_fused_rmsnorm(
    const __nv_bfloat16* __restrict__ qkv_c,    // [B, 8192]
    const __nv_bfloat16* __restrict__ in_all,   // [B, 12352]
    const float* __restrict__ a_log,            // [32]
    const float* __restrict__ dt_bias,          // [32]
    const __nv_bfloat16* __restrict__ norm_w,   // [128] 1-centered!
    const int32_t* __restrict__ seq_slots,      // [B]
    __nv_bfloat16* __restrict__ out,            // [B, 4096] (post-RMSNormGated!)
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    uint32_t* __restrict__ out_amax_u32,        // dynamic FP8 amax!
    int B, float eps
) {
    int v_head = blockIdx.x;       // 0..31
    int k_head = v_head >> 1;      // 0..15
    int b      = blockIdx.y;
    if (b >= B) return;

    int kg    = threadIdx.x >> 7;  // 0..3
    int v_col = threadIdx.x & 127; // 0..127
    int slot  = seq_slots[b];

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_qkv = qkv_c + (size_t)b * 8192;
    const __nv_bfloat16* row_in  = in_all + (size_t)b * 12352;

    __shared__ float sm_q[128], sm_k[128], sm_v[128];
    __shared__ float sm_qnorm[4], sm_knorm[4];
    __shared__ float sm_red[4][128];
    __shared__ float sm_out[4][128];
    __shared__ float sm_amax[4][128];
    __shared__ float sm_rn_sq[4], sm_rn_am[4];

    float qv = 0.0f, kv = 0.0f;
    if (kg == 0) {
        qv = __bfloat162float(row_qkv[k_head * 128 + v_col]);
        kv = __bfloat162float(row_qkv[2048 + k_head * 128 + v_col]);
        sm_v[v_col] = __bfloat162float(row_qkv[4096 + v_head * 128 + v_col]);
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((v_col & 31) == 0) {
            sm_qnorm[v_col >> 5] = qsq;
            sm_knorm[v_col >> 5] = ksq;
        }
    }

    float s_reg[32];
    gdn_load_state_k4<Mode>(state_base, scale_base, slot, v_head, kg, v_col, s_reg);
    __syncthreads();

    if (kg == 0) {
        float inv_q = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * kQScale;
        float inv_k = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
        sm_q[v_col] = qv * inv_q;
        sm_k[v_col] = kv * inv_k;
    }
    __syncthreads();

    float neg_exp_A = -expf(a_log[v_head]);
    float b_raw = __bfloat162float(row_in[12288 + v_head]);
    float a_raw = __bfloat162float(row_in[12320 + v_head]);
    float beta  = sigmoid_f(b_raw);
    float sp_x  = a_raw + dt_bias[v_head];
    float softp = (sp_x > 20.0f) ? sp_x : log1pf(__expf(sp_x));
    float decay = __expf(neg_exp_A * softp);

    int k0 = kg * 32;
    float p_kv = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float sv = s_reg[j] * decay;
        s_reg[j] = sv;
        p_kv = fmaf(sv, sm_k[k0 + j], p_kv);
    }
    sm_red[kg][v_col] = p_kv;
    __syncthreads();

    float kv_mem = sm_red[0][v_col] + sm_red[1][v_col] + sm_red[2][v_col] + sm_red[3][v_col];
    float delta  = (sm_v[v_col] - kv_mem) * beta;

    float p_out = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float sv = fmaf(sm_k[k0 + j], delta, s_reg[j]);
        s_reg[j] = sv;
        p_out = fmaf(sv, sm_q[k0 + j], p_out);
    }
    sm_out[kg][v_col] = p_out;

    if constexpr (Mode == GdnStateMode::FP8_COL || Mode == GdnStateMode::INT8_COL || Mode == GdnStateMode::NVFP4_COL) {
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(s_reg[j]));
        sm_amax[kg][v_col] = am;
    }
    __syncthreads();

    // Store k4-packed state (amax already synced for COL modes -> saves a barrier!)
    gdn_store_state_k4<Mode, 128>(state_base, scale_base, slot, v_head, kg, v_col, v_col, s_reg, sm_amax, true);

    // Fused RMSNormGated + dynamic FP8 amax (zero intermediate global R/W on d_gdn_out_!)
    float ov = 0.0f;
    if (kg == 0) {
        ov = sm_out[0][v_col] + sm_out[1][v_col] + sm_out[2][v_col] + sm_out[3][v_col];
        // Match exact bf16 rounding before RMSNormGated!
        ov = __bfloat162float(__float2bfloat16(ov));
        float sq = warp_reduce_sum(ov * ov);
        if ((v_col & 31) == 0) sm_rn_sq[v_col >> 5] = sq;
    }
    __syncthreads();
    if (kg == 0) {
        float inv_rms = rsqrtf((sm_rn_sq[0] + sm_rn_sq[1] + sm_rn_sq[2] + sm_rn_sq[3]) / 128.0f + eps);
        float z = __bfloat162float(row_in[8192 + v_head * 128 + v_col]);
        float norm_x = __bfloat162float(__float2bfloat16(ov * inv_rms));
        float y = __bfloat162float(norm_w[v_col]) * norm_x * silu_f(z);
        out[(size_t)b * 4096 + v_head * 128 + v_col] = __float2bfloat16(y);
        if (out_amax_u32) {
            float am = warp_reduce_max(fabsf(y));
            if ((v_col & 31) == 0) sm_rn_am[v_col >> 5] = am;
        }
    }
    __syncthreads();
    if (out_amax_u32 && threadIdx.x == 0) {
        float bm = fmaxf(fmaxf(sm_rn_am[0], sm_rn_am[1]), fmaxf(sm_rn_am[2], sm_rn_am[3]));
        atomicMax(out_amax_u32, __float_as_uint(bm));
    }
}

// Device helper: 128 threads (4 full warps, v_col=0..127) write 128 floats directly to MXFP8 / NVFP4 [B, 4096] + 128x4 SF!
template <LinearFormat Fmt>
__device__ __forceinline__ void gdn_store_head128_quant(
    float y, int row, int v_head, int v_col,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_sf
) {
    if constexpr (Fmt == LF_MXFP8) {
        // 1 warp (32 lanes) = 1 exact 32-element MXFP8 block along K=4096!
        float am = warp_reduce_max(fabsf(y));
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
        dst_q[(size_t)row * 4096 + v_head * 128 + v_col] = __nv_fp8_e4m3(y * inv_sc).__x;
        if ((v_col & 31) == 0) {
            dst_sf[sf_offset_128x4(row, v_head * 4 + (v_col >> 5), 128)] = (uint8_t)exp_bits;
        }
    } else {
        // 1 half-warp (16 lanes) = 1 exact 16-element NVFP4 block along K=4096!
        float am = fabsf(y);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, off, 16));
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
        float y_scaled = y * inv_eff;
        float y_odd = __shfl_down_sync(0xffffffff, y_scaled, 1, 16);
        if ((v_col & 1) == 0) {
            dst_q[(size_t)row * 2048 + v_head * 64 + (v_col >> 1)] =
                __nv_cvt_float2_to_fp4x2(make_float2(y_scaled, y_odd), __NV_E2M1, cudaRoundNearest);
        }
        if ((v_col & 15) == 0) {
            dst_sf[sf_offset_128x4(row, v_head * 8 + (v_col >> 4), 256)] = sf_raw;
        }
    }
}

// V6 Ultra-Fused GDN Decode + RMSNormGated + Direct MXFP8 / NVFP4 Output (B >= 8!)
//   Eliminates d_gdn_out_ BF16 write (244 MB/step), quant kernel, AND atomicMax!
template <GdnStateMode Mode, LinearFormat Fmt>
__global__ void k_gdn_decode_fused_rmsnorm_quant(
    const __nv_bfloat16* __restrict__ qkv_c,
    const __nv_bfloat16* __restrict__ in_all,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ seq_slots,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    int B, float eps,
    bool skip_state_write = false
) {
    int v_head = blockIdx.x;
    int k_head = v_head >> 1;
    int b      = blockIdx.y;
    if (b >= B) return;

    int kg    = threadIdx.x >> 7;
    int v_col = threadIdx.x & 127;
    int slot  = seq_slots[b];

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_qkv = qkv_c + (size_t)b * 8192;
    const __nv_bfloat16* row_in  = in_all + (size_t)b * 12352;

    __shared__ float sm_q[128], sm_k[128], sm_v[128];
    __shared__ float sm_qnorm[4], sm_knorm[4];
    __shared__ float sm_red[4][128];
    __shared__ float sm_out[4][128];
    __shared__ float sm_amax[4][128];
    __shared__ float sm_rn_sq[4];

    float qv = 0.0f, kv = 0.0f;
    if (kg == 0) {
        qv = __bfloat162float(row_qkv[k_head * 128 + v_col]);
        kv = __bfloat162float(row_qkv[2048 + k_head * 128 + v_col]);
        sm_v[v_col] = __bfloat162float(row_qkv[4096 + v_head * 128 + v_col]);
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((v_col & 31) == 0) {
            sm_qnorm[v_col >> 5] = qsq;
            sm_knorm[v_col >> 5] = ksq;
        }
    }

    float s_reg[32];
    gdn_load_state_k4<Mode>(state_base, scale_base, slot, v_head, kg, v_col, s_reg);
    __syncthreads();

    if (kg == 0) {
        float inv_q = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * kQScale;
        float inv_k = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
        sm_q[v_col] = qv * inv_q;
        sm_k[v_col] = kv * inv_k;
    }
    __syncthreads();

    float neg_exp_A = -expf(a_log[v_head]);
    float b_raw = __bfloat162float(row_in[12288 + v_head]);
    float a_raw = __bfloat162float(row_in[12320 + v_head]);
    float beta  = sigmoid_f(b_raw);
    float sp_x  = a_raw + dt_bias[v_head];
    float softp = (sp_x > 20.0f) ? sp_x : log1pf(__expf(sp_x));
    float decay = __expf(neg_exp_A * softp);

    int k0 = kg * 32;
    float p_kv = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float sv = s_reg[j] * decay;
        s_reg[j] = sv;
        p_kv = fmaf(sv, sm_k[k0 + j], p_kv);
    }
    sm_red[kg][v_col] = p_kv;
    __syncthreads();

    float kv_mem = sm_red[0][v_col] + sm_red[1][v_col] + sm_red[2][v_col] + sm_red[3][v_col];
    float delta  = (sm_v[v_col] - kv_mem) * beta;

    float p_out = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float sv = fmaf(sm_k[k0 + j], delta, s_reg[j]);
        s_reg[j] = sv;
        p_out = fmaf(sv, sm_q[k0 + j], p_out);
    }
    sm_out[kg][v_col] = p_out;

    if constexpr (Mode == GdnStateMode::FP8_COL || Mode == GdnStateMode::INT8_COL || Mode == GdnStateMode::NVFP4_COL) {
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(s_reg[j]));
        sm_amax[kg][v_col] = am;
    }
    __syncthreads();

    if (!skip_state_write) {
        gdn_store_state_k4<Mode, 128>(state_base, scale_base, slot, v_head, kg, v_col, v_col, s_reg, sm_amax, true);
    }

    float ov = 0.0f;
    if (kg == 0) {
        ov = sm_out[0][v_col] + sm_out[1][v_col] + sm_out[2][v_col] + sm_out[3][v_col];
        ov = __bfloat162float(__float2bfloat16(ov));
        float sq = warp_reduce_sum(ov * ov);
        if ((v_col & 31) == 0) sm_rn_sq[v_col >> 5] = sq;
    }
    __syncthreads();
    if (kg == 0) {
        float inv_rms = rsqrtf((sm_rn_sq[0] + sm_rn_sq[1] + sm_rn_sq[2] + sm_rn_sq[3]) / 128.0f + eps);
        float z = __bfloat162float(row_in[8192 + v_head * 128 + v_col]);
        float norm_x = __bfloat162float(__float2bfloat16(ov * inv_rms));
        float y = __bfloat162float(norm_w[v_col]) * norm_x * silu_f(z);
        gdn_store_head128_quant<Fmt>(y, b, v_head, v_col, dst_q, dst_sf);
    }
}

// Fused Qwen3_5MoeRMSNormGated -> Direct MXFP8 / NVFP4 (Prefill & low-batch B < 8!)
template <LinearFormat Fmt>
__global__ void k_gdn_rmsnorm_gated_quant(
    const __nv_bfloat16* __restrict__ core_out,
    const __nv_bfloat16* __restrict__ in_all,
    const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    int T, float eps
) {
    int th = blockIdx.x;
    int d  = threadIdx.x;
    if (th >= T * 32) return;
    int t = th >> 5;
    int h = th & 31;

    float x = __bfloat162float(core_out[(size_t)t * 4096 + h * 128 + d]);
    float z = __bfloat162float(in_all[(size_t)t * 12352 + 8192 + h * 128 + d]);

    float sq = warp_reduce_sum(x * x);
    __shared__ float sm_sq[4];
    int lane = d & 31, warp = d >> 5;
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    float inv = rsqrtf((sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3]) / 128.0f + eps);

    float norm_x = __bfloat162float(__float2bfloat16(x * inv));
    float y = __bfloat162float(norm_w[d]) * norm_x * silu_f(z);
    gdn_store_head128_quant<Fmt>(y, t, h, d, dst_q, dst_sf);
}

// Standalone Qwen3_5MoeRMSNormGated (used for Prefill and low-batch B < 8 Decode)
__global__ void k_gdn_rmsnorm_gated_bf16(
    __nv_bfloat16* __restrict__ core_out,
    const __nv_bfloat16* __restrict__ in_all,
    const __nv_bfloat16* __restrict__ norm_w,
    int T, float eps,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    int th = blockIdx.x;
    int d  = threadIdx.x;
    if (th >= T * 32) return;
    int t = th >> 5;
    int h = th & 31;

    __nv_bfloat16* ptr = core_out + (size_t)t * 4096 + h * 128;
    float x = __bfloat162float(ptr[d]);
    float z = __bfloat162float(in_all[(size_t)t * 12352 + 8192 + h * 128 + d]);

    float sq = warp_reduce_sum(x * x);
    __shared__ float sm_sq[4], sm_am[4];
    int lane = d & 31, warp = d >> 5;
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    float inv = rsqrtf((sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3]) / 128.0f + eps);

    float norm_x = __bfloat162float(__float2bfloat16(x * inv));
    float y = __bfloat162float(norm_w[d]) * norm_x * silu_f(z);
    ptr[d] = __float2bfloat16(y);

    if (out_amax_u32) {
        float am = warp_reduce_max(fabsf(y));
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        if (d == 0) {
            float bm = fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3]));
            atomicMax(out_amax_u32, __float_as_uint(bm));
        }
    }
}

// Runtime dispatchers
inline void launch_gdn_prefill(
    GdnStateMode mode,
    const __nv_bfloat16* qkv_c, const __nv_bfloat16* in_all,
    const float* a_log, const float* dt_bias,
    const int32_t* seq_starts, const int32_t* seq_lens, const int32_t* seq_slots,
    __nv_bfloat16* out, void* state_base, void* scale_base, int B, cudaStream_t stream,
    bool use_chunk_tc = true
) {
    if (use_chunk_tc) {
        dim3 grid(32 * 2, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_prefill_chunk32_tc<GdnStateMode::FP32>     <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::BF16:      k_gdn_prefill_chunk32_tc<GdnStateMode::BF16>     <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP16:      k_gdn_prefill_chunk32_tc<GdnStateMode::FP16>     <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP8_COL:   k_gdn_prefill_chunk32_tc<GdnStateMode::FP8_COL>  <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT8_COL:  k_gdn_prefill_chunk32_tc<GdnStateMode::INT8_COL> <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT8_G16:  k_gdn_prefill_chunk32_tc<GdnStateMode::INT8_G16> <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP8_G16:   k_gdn_prefill_chunk32_tc<GdnStateMode::FP8_G16>  <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT4_G16:  k_gdn_prefill_chunk32_tc<GdnStateMode::INT4_G16> <<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_G16: k_gdn_prefill_chunk32_tc<GdnStateMode::NVFP4_G16><<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_G32: k_gdn_prefill_chunk32_tc<GdnStateMode::NVFP4_G32><<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_COL: k_gdn_prefill_chunk32_tc<GdnStateMode::NVFP4_COL><<<grid, 256, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            default: break;
        }
    } else {
        dim3 grid(32 * 4, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_prefill_fused<GdnStateMode::FP32>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::BF16:      k_gdn_prefill_fused<GdnStateMode::BF16>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP16:      k_gdn_prefill_fused<GdnStateMode::FP16>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP8_COL:   k_gdn_prefill_fused<GdnStateMode::FP8_COL>  <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT8_COL:  k_gdn_prefill_fused<GdnStateMode::INT8_COL> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT8_G16:  k_gdn_prefill_fused<GdnStateMode::INT8_G16> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP8_G16:   k_gdn_prefill_fused<GdnStateMode::FP8_G16>  <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT4_G16:  k_gdn_prefill_fused<GdnStateMode::INT4_G16> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_G16: k_gdn_prefill_fused<GdnStateMode::NVFP4_G16><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_G32: k_gdn_prefill_fused<GdnStateMode::NVFP4_G32><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_COL: k_gdn_prefill_fused<GdnStateMode::NVFP4_COL><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_starts, seq_lens, seq_slots, out, state_base, scale_base, B); break;
            default: break;
        }
    }
}

inline void launch_gdn_decode_rmsnorm(
    GdnStateMode mode,
    const __nv_bfloat16* qkv_c, const __nv_bfloat16* in_all,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    const int32_t* seq_slots,
    __nv_bfloat16* out, void* state_base, void* scale_base,
    uint32_t* out_amax_u32, int B, float eps, cudaStream_t stream
) {
    if (B >= 8) {
        dim3 grid(32, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_decode_fused_rmsnorm<GdnStateMode::FP32>     <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::BF16:      k_gdn_decode_fused_rmsnorm<GdnStateMode::BF16>     <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::FP16:      k_gdn_decode_fused_rmsnorm<GdnStateMode::FP16>     <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::FP8_COL:   k_gdn_decode_fused_rmsnorm<GdnStateMode::FP8_COL>  <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::INT8_COL:  k_gdn_decode_fused_rmsnorm<GdnStateMode::INT8_COL> <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::INT8_G16:  k_gdn_decode_fused_rmsnorm<GdnStateMode::INT8_G16> <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::FP8_G16:   k_gdn_decode_fused_rmsnorm<GdnStateMode::FP8_G16>  <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::INT4_G16:  k_gdn_decode_fused_rmsnorm<GdnStateMode::INT4_G16> <<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::NVFP4_G16: k_gdn_decode_fused_rmsnorm<GdnStateMode::NVFP4_G16><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::NVFP4_G32: k_gdn_decode_fused_rmsnorm<GdnStateMode::NVFP4_G32><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            case GdnStateMode::NVFP4_COL: k_gdn_decode_fused_rmsnorm<GdnStateMode::NVFP4_COL><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, out, state_base, scale_base, out_amax_u32, B, eps); break;
            default: break;
        }
    } else {
        dim3 grid(32 * 4, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_decode_fused<GdnStateMode::FP32>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::BF16:      k_gdn_decode_fused<GdnStateMode::BF16>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP16:      k_gdn_decode_fused<GdnStateMode::FP16>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP8_COL:   k_gdn_decode_fused<GdnStateMode::FP8_COL>  <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT8_COL:  k_gdn_decode_fused<GdnStateMode::INT8_COL> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT8_G16:  k_gdn_decode_fused<GdnStateMode::INT8_G16> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::FP8_G16:   k_gdn_decode_fused<GdnStateMode::FP8_G16>  <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::INT4_G16:  k_gdn_decode_fused<GdnStateMode::INT4_G16> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_G16: k_gdn_decode_fused<GdnStateMode::NVFP4_G16><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_G32: k_gdn_decode_fused<GdnStateMode::NVFP4_G32><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            case GdnStateMode::NVFP4_COL: k_gdn_decode_fused<GdnStateMode::NVFP4_COL><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, out, state_base, scale_base, B); break;
            default: break;
        }
        k_gdn_rmsnorm_gated_bf16<<<B * 32, 128, 0, stream>>>(out, in_all, norm_w, B, eps, out_amax_u32);
    }
}

template <LinearFormat Fmt>
inline void launch_gdn_decode_rmsnorm_quant_impl(
    GdnStateMode mode,
    const __nv_bfloat16* qkv_c, const __nv_bfloat16* in_all,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    const int32_t* seq_slots, __nv_bfloat16* tmp_out_lowb,
    uint8_t* dst_q, uint8_t* dst_sf, void* state_base, void* scale_base,
    int B, float eps, cudaStream_t stream, bool skip_state_write = false
) {
    if (B >= 8) {
        dim3 grid(32, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::FP32,      Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::BF16:      k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::BF16,      Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::FP16:      k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::FP16,      Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::FP8_COL:   k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::FP8_COL,   Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::INT8_COL:  k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::INT8_COL,  Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::INT8_G16:  k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::INT8_G16,  Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::FP8_G16:   k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::FP8_G16,   Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::INT4_G16:  k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::INT4_G16,  Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::NVFP4_G16: k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::NVFP4_G16, Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::NVFP4_G32: k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::NVFP4_G32, Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::NVFP4_COL: k_gdn_decode_fused_rmsnorm_quant<GdnStateMode::NVFP4_COL, Fmt><<<grid, 512, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            default: break;
        }
    } else {
        dim3 grid(32 * 4, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_decode_fused<GdnStateMode::FP32>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::BF16:      k_gdn_decode_fused<GdnStateMode::BF16>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::FP16:      k_gdn_decode_fused<GdnStateMode::FP16>     <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::FP8_COL:   k_gdn_decode_fused<GdnStateMode::FP8_COL>  <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::INT8_COL:  k_gdn_decode_fused<GdnStateMode::INT8_COL> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::INT8_G16:  k_gdn_decode_fused<GdnStateMode::INT8_G16> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::FP8_G16:   k_gdn_decode_fused<GdnStateMode::FP8_G16>  <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::INT4_G16:  k_gdn_decode_fused<GdnStateMode::INT4_G16> <<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::NVFP4_G16: k_gdn_decode_fused<GdnStateMode::NVFP4_G16><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::NVFP4_G32: k_gdn_decode_fused<GdnStateMode::NVFP4_G32><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            case GdnStateMode::NVFP4_COL: k_gdn_decode_fused<GdnStateMode::NVFP4_COL><<<grid, 128, 0, stream>>>(qkv_c, in_all, a_log, dt_bias, seq_slots, tmp_out_lowb, state_base, scale_base, B, skip_state_write); break;
            default: break;
        }
        k_gdn_rmsnorm_gated_quant<Fmt><<<B * 32, 128, 0, stream>>>(tmp_out_lowb, in_all, norm_w, dst_q, dst_sf, B, eps);
    }
}

inline void launch_gdn_decode_rmsnorm_quant(
    GdnStateMode mode, LinearFormat fmt,
    const __nv_bfloat16* qkv_c, const __nv_bfloat16* in_all,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    const int32_t* seq_slots, __nv_bfloat16* tmp_out_lowb,
    uint8_t* dst_q, uint8_t* dst_sf, void* state_base, void* scale_base,
    int B, float eps, cudaStream_t stream, bool skip_state_write = false
) {
    if (fmt == LF_MXFP8) {
        launch_gdn_decode_rmsnorm_quant_impl<LF_MXFP8>(mode, qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
    } else {
        launch_gdn_decode_rmsnorm_quant_impl<LF_NVFP4>(mode, qkv_c, in_all, a_log, dt_bias, norm_w, seq_slots, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
    }
}

// ============================================================================
// V10 ULTRA-FUSED 5-IN-1 GDN DECODE:
//   Ring-Buffer Conv1d (BF16 or FP8!) + SiLU + L2Norm + GDN Recurrence + RMSNormGated + Direct MXFP8/NVFP4!
//   - NVFP4_G16 uses dual-head RAW PACKED prefetch (10 regs vs 64 regs -> 2 CTAs/SM + full vh0/vh1 HBM overlap!)
//   - Hoisted beta/decay scalars (computed in 2 threads instead of 512 redundant expf/log1pf!)
//   Grid: (16, B) [1 CTA = 1 k_head + BOTH v_head0/v_head1!], Block: 512 (4 x 128 threads)
// ============================================================================
template <GdnStateMode Mode, LinearFormat Fmt, bool ConvFp8 = false>
__global__ void k_gdn_conv1d_decode_rmsnorm_quant(
    const __nv_bfloat16* __restrict__ in_all,   // [B, 12352]
    const __nv_bfloat16* __restrict__ conv_w_T, // [4, 8192]
    const float* __restrict__ a_log,            // [32]
    const float* __restrict__ dt_bias,          // [32]
    const __nv_bfloat16* __restrict__ norm_w,   // [128]
    const int32_t* __restrict__ seq_slots,      // [B]
    const int32_t* __restrict__ conv_ring_head, // [max_slots]
    void* __restrict__ conv_state_raw,          // [max_slots, 3, 8192] BF16 or FP8 E4M3
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    void* __restrict__ state_base,
    void* __restrict__ scale_base,
    int B, float eps,
    bool skip_state_write = false
) {
    const int k_head = blockIdx.x;    // 0..15
    const int b      = blockIdx.y;    // 0..B-1
    if (b >= B) return;

    const int kg    = threadIdx.x >> 7;  // 0..3
    const int v_col = threadIdx.x & 127; // 0..127
    const int slot  = seq_slots[b];

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_in = in_all + (size_t)b * 12352;

    const int s0 = conv_ring_head[slot];
    const int s1 = (s0 == 2) ? 0 : (s0 + 1);
    const int s2 = (s1 == 2) ? 0 : (s1 + 1);

    __shared__ float sm_q[128], sm_k[128], sm_v[2][128];
    __shared__ float sm_qnorm[4], sm_knorm[4];
    __shared__ float sm_red[4][128];
    __shared__ float sm_out[4][128];
    __shared__ float sm_amax[4][128];
    __shared__ float sm_ov[2][128];
    __shared__ float sm_rn_sq[2][4];
    __shared__ float sm_beta[2], sm_decay[2];

    // V11.2 Cycle-0 Dual-Head Streaming (__ldcs) Prefetch BEFORE Phase-1 Conv1d (overlaps 100% of GDDR7 latency!)
    const int vh0 = k_head * 2;
    constexpr bool kIsNvfp4 = (Mode == GdnStateMode::NVFP4_G16 || Mode == GdnStateMode::NVFP4_G32 || Mode == GdnStateMode::NVFP4_COL);
    uint4 pk_nv4[2];
    uint16_t sc_nv4[2];
    float s_reg0_legacy[kIsNvfp4 ? 1 : 32];
    if constexpr (Mode == GdnStateMode::NVFP4_G16) {
        const size_t hi0 = (size_t)slot * 32 + vh0;
        const size_t hi1 = hi0 + 1;
        const uint4* st_p    = reinterpret_cast<const uint4*>(state_base);
        const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(scale_base);
        pk_nv4[0] = __ldcs(&st_p[hi0 * 512 + kg * 128 + v_col]);
        sc_nv4[0] = __ldcs(&sc_p[hi0 * 512 + kg * 128 + v_col]);
        pk_nv4[1] = __ldcs(&st_p[hi1 * 512 + kg * 128 + v_col]);
        sc_nv4[1] = __ldcs(&sc_p[hi1 * 512 + kg * 128 + v_col]);
    } else if constexpr (Mode == GdnStateMode::NVFP4_G32) {
        const size_t hi0 = (size_t)slot * 32 + vh0;
        const size_t hi1 = hi0 + 1;
        const uint4* st_p   = reinterpret_cast<const uint4*>(state_base);
        const uint8_t* sc_p = reinterpret_cast<const uint8_t*>(scale_base);
        pk_nv4[0] = __ldcs(&st_p[hi0 * 512 + kg * 128 + v_col]);
        sc_nv4[0] = __ldcs(&sc_p[hi0 * 512 + kg * 128 + v_col]);
        pk_nv4[1] = __ldcs(&st_p[hi1 * 512 + kg * 128 + v_col]);
        sc_nv4[1] = __ldcs(&sc_p[hi1 * 512 + kg * 128 + v_col]);
    } else if constexpr (Mode == GdnStateMode::NVFP4_COL) {
        const size_t hi0 = (size_t)slot * 32 + vh0;
        const size_t hi1 = hi0 + 1;
        const uint4* st_p   = reinterpret_cast<const uint4*>(state_base);
        const uint8_t* sc_p = reinterpret_cast<const uint8_t*>(scale_base);
        pk_nv4[0] = __ldcs(&st_p[hi0 * 512 + kg * 128 + v_col]);
        sc_nv4[0] = sc_p[hi0 * 128 + v_col];
        pk_nv4[1] = __ldcs(&st_p[hi1 * 512 + kg * 128 + v_col]);
        sc_nv4[1] = sc_p[hi1 * 128 + v_col];
    }

    // Phase 1: Vectorized uint4 Conv1d + SiLU (threads 0..63 = Q/K/V0/V1, 0 spill / 60 regs!) + Hoisted beta/decay (threads 64..65)!
    if (threadIdx.x < 64) {
        const int g      = threadIdx.x >> 4; // 0=Q, 1=K, 2=V0, 3=V1
        const int c8_loc = threadIdx.x & 15; // 0..15 -> 16*8 = 128 channels exact!
        const int c8     = ((g == 0) ? (k_head * 16)
                          : (g == 1) ? (256 + k_head * 16)
                          : (g == 2) ? (512 + vh0 * 16)
                                     : (512 + (vh0 + 1) * 16)) + c8_loc;
        uint4 vx = reinterpret_cast<const uint4*>(row_in)[c8];
        uint4 w0 = reinterpret_cast<const uint4*>(conv_w_T + 0 * 8192)[c8];
        uint4 w1 = reinterpret_cast<const uint4*>(conv_w_T + 1 * 8192)[c8];
        uint4 w2 = reinterpret_cast<const uint4*>(conv_w_T + 2 * 8192)[c8];
        uint4 w3 = reinterpret_cast<const uint4*>(conv_w_T + 3 * 8192)[c8];
        const __nv_bfloat162 *bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162 *pw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162 *pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        const __nv_bfloat162 *pw2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
        const __nv_bfloat162 *pw3 = reinterpret_cast<const __nv_bfloat162*>(&w3);
        float* sm_dst = (g == 0) ? sm_q : ((g == 1) ? sm_k : ((g == 2) ? sm_v[0] : sm_v[1]));

        if constexpr (ConvFp8) {
            uint8_t* cs = reinterpret_cast<uint8_t*>(conv_state_raw) + (size_t)slot * 3 * 8192;
            uint2 v0 = reinterpret_cast<const uint2*>(cs + (size_t)s0 * 8192)[c8];
            uint2 v1 = reinterpret_cast<const uint2*>(cs + (size_t)s1 * 8192)[c8];
            uint2 v2 = reinterpret_cast<const uint2*>(cs + (size_t)s2 * 8192)[c8];
            const uint16_t* h0 = reinterpret_cast<const uint16_t*>(&v0);
            const uint16_t* h1 = reinterpret_cast<const uint16_t*>(&v1);
            const uint16_t* h2 = reinterpret_cast<const uint16_t*>(&v2);
            const __half2* hw0 = reinterpret_cast<const __half2*>(&w0);
            const __half2* hw1 = reinterpret_cast<const __half2*>(&w1);
            const __half2* hw2 = reinterpret_cast<const __half2*>(&w2);
            const __half2* hw3 = reinterpret_cast<const __half2*>(&w3);
            uint2 vx_q;
            uint16_t* oq = reinterpret_cast<uint16_t*>(&vx_q);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h0[j]), __NV_E4M3);
                __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h1[j]), __NV_E4M3);
                __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(h2[j]), __NV_E4M3);
                float2 fx = __bfloat1622float2(bx[j]);
                __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&r0), hw0[j]);
                acc = __hfma2(*reinterpret_cast<const __half2*>(&r1), hw1[j], acc);
                acc = __hfma2(*reinterpret_cast<const __half2*>(&r2), hw2[j], acc);
                acc = __hfma2(__float22half2_rn(fx), hw3[j], acc);
                float2 fy = __half22float2(acc);
                sm_dst[c8_loc * 8 + 2 * j + 0] = __bfloat162float(__float2bfloat16(silu_f(fy.x)));
                sm_dst[c8_loc * 8 + 2 * j + 1] = __bfloat162float(__float2bfloat16(silu_f(fy.y)));
                oq[j] = __nv_cvt_float2_to_fp8x2(fx, __NV_SATFINITE, __NV_E4M3);
            }
            reinterpret_cast<uint2*>(cs + (size_t)s0 * 8192)[c8] = vx_q;
        } else {
            __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(conv_state_raw) + (size_t)slot * 3 * 8192;
            uint4 v0 = reinterpret_cast<const uint4*>(cs + (size_t)s0 * 8192)[c8];
            uint4 v1 = reinterpret_cast<const uint4*>(cs + (size_t)s1 * 8192)[c8];
            uint4 v2 = reinterpret_cast<const uint4*>(cs + (size_t)s2 * 8192)[c8];
            reinterpret_cast<uint4*>(cs + (size_t)s0 * 8192)[c8] = vx;
            const __nv_bfloat162 *b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162 *b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                float2 f2 = __bfloat1622float2(b2[j]), fx = __bfloat1622float2(bx[j]);
                float2 u0 = __bfloat1622float2(pw0[j]), u1 = __bfloat1622float2(pw1[j]);
                float2 u2 = __bfloat1622float2(pw2[j]), u3 = __bfloat1622float2(pw3[j]);
                float y0 = f0.x * u0.x + f1.x * u1.x + f2.x * u2.x + fx.x * u3.x;
                float y1 = f0.y * u0.y + f1.y * u1.y + f2.y * u2.y + fx.y * u3.y;
                sm_dst[c8_loc * 8 + 2 * j + 0] = __bfloat162float(__float2bfloat16(silu_f(y0)));
                sm_dst[c8_loc * 8 + 2 * j + 1] = __bfloat162float(__float2bfloat16(silu_f(y1)));
            }
        }
    } else if (threadIdx.x < 66) {
        const int sub = threadIdx.x - 64;
        const int vh  = vh0 + sub;
        float neg_exp_A = -expf(a_log[vh]);
        float b_raw = __bfloat162float(row_in[12288 + vh]);
        float a_raw = __bfloat162float(row_in[12320 + vh]);
        float sp_x  = a_raw + dt_bias[vh];
        float softp = (sp_x > 20.0f) ? sp_x : log1pf(__expf(sp_x));
        sm_beta[sub]  = sigmoid_f(b_raw);
        sm_decay[sub] = __expf(neg_exp_A * softp);
    }

    if constexpr (!kIsNvfp4) {
        gdn_load_state_k4<Mode>(state_base, scale_base, slot, vh0, kg, v_col, s_reg0_legacy);
    }
    __syncthreads();

    // L2-normalize Q (kg=0) & K (kg=1) in parallel!
    float qk_val = 0.0f;
    if (kg == 0) {
        qk_val = sm_q[v_col];
        float qsq = warp_reduce_sum(qk_val * qk_val);
        if ((v_col & 31) == 0) sm_qnorm[v_col >> 5] = qsq;
    } else if (kg == 1) {
        qk_val = sm_k[v_col];
        float ksq = warp_reduce_sum(qk_val * qk_val);
        if ((v_col & 31) == 0) sm_knorm[v_col >> 5] = ksq;
    }
    __syncthreads();

    if (kg == 0) {
        float inv_q = rsqrtf(sm_qnorm[0] + sm_qnorm[1] + sm_qnorm[2] + sm_qnorm[3] + 1e-6f) * kQScale;
        sm_q[v_col] = qk_val * inv_q;
    } else if (kg == 1) {
        float inv_k = rsqrtf(sm_knorm[0] + sm_knorm[1] + sm_knorm[2] + sm_knorm[3] + 1e-6f);
        sm_k[v_col] = qk_val * inv_k;
    }
    __syncthreads();

    const int k0 = kg * 32;

    // Phase 2: Process both v_head = 2*k_head and 2*k_head + 1 reusing sm_q & sm_k!
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int v_head = vh0 + sub;
        const float beta  = sm_beta[sub];
        const float decay = sm_decay[sub];
        float s_reg[32];
        float p_kv = 0.0f;

        if constexpr (Mode == GdnStateMode::NVFP4_G16) {
            // V11 Fused (sc * decay) + p_kv dot directly inside E2M1 unpack (-64 FP32 muls/thread!)
            __half2_raw hrs = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sc_nv4[sub]), __NV_E5M2);
            float2 sc2 = __half22float2(*reinterpret_cast<const __half2*>(&hrs));
            const float sd0 = sc2.x * decay;
            const float sd1 = sc2.y * decay;
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk_nv4[sub]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                __half2_raw hr0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[i]), __NV_E2M1);
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
                float v00 = f0.x * sd0, v01 = f0.y * sd0;
                s_reg[i * 2 + 0] = v00; s_reg[i * 2 + 1] = v01;
                p_kv = fmaf(v00, sm_k[k0 + i * 2 + 0], fmaf(v01, sm_k[k0 + i * 2 + 1], p_kv));
                __half2_raw hr1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[8 + i]), __NV_E2M1);
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
                float v10 = f1.x * sd1, v11 = f1.y * sd1;
                s_reg[16 + i * 2 + 0] = v10; s_reg[16 + i * 2 + 1] = v11;
                p_kv = fmaf(v10, sm_k[k0 + 16 + i * 2 + 0], fmaf(v11, sm_k[k0 + 16 + i * 2 + 1], p_kv));
            }
        } else if constexpr (Mode == GdnStateMode::NVFP4_G32 || Mode == GdnStateMode::NVFP4_COL) {
            // V11/V11.2 Block-32 & Per-Col-128 Fused (sc * decay) + p_kv dot directly inside E2M1 unpack!
            __half_raw hrs = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sc_nv4[sub] & 0xFFu), __NV_E5M2);
            const float sd = __half2float(*reinterpret_cast<const __half*>(&hrs)) * decay;
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk_nv4[sub]);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pb[i]), __NV_E2M1);
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                float v0 = f.x * sd, v1 = f.y * sd;
                s_reg[i * 2 + 0] = v0; s_reg[i * 2 + 1] = v1;
                p_kv = fmaf(v0, sm_k[k0 + i * 2 + 0], fmaf(v1, sm_k[k0 + i * 2 + 1], p_kv));
            }
        } else {
            if (sub == 0) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) s_reg[j] = s_reg0_legacy[j];
            } else {
                gdn_load_state_k4<Mode>(state_base, scale_base, slot, v_head, kg, v_col, s_reg);
            }
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float sv = s_reg[j] * decay;
                s_reg[j] = sv;
                p_kv = fmaf(sv, sm_k[k0 + j], p_kv);
            }
        }
        sm_red[kg][v_col] = p_kv;
        __syncthreads();

        float kv_mem = sm_red[0][v_col] + sm_red[1][v_col] + sm_red[2][v_col] + sm_red[3][v_col];
        float delta  = (sm_v[sub][v_col] - kv_mem) * beta;

        float p_out = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float sv = fmaf(sm_k[k0 + j], delta, s_reg[j]);
            s_reg[j] = sv;
            p_out = fmaf(sv, sm_q[k0 + j], p_out);
        }
        sm_out[kg][v_col] = p_out;

        if constexpr (Mode == GdnStateMode::FP8_COL || Mode == GdnStateMode::INT8_COL || Mode == GdnStateMode::NVFP4_COL) {
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(s_reg[j]));
            sm_amax[kg][v_col] = am;
        }
        __syncthreads();

        if (!skip_state_write) {
            gdn_store_state_k4<Mode, 128>(state_base, scale_base, slot, v_head, kg, v_col, v_col, s_reg, sm_amax, true);
        }

        if (kg == 0) {
            float ov = sm_out[0][v_col] + sm_out[1][v_col] + sm_out[2][v_col] + sm_out[3][v_col];
            sm_ov[sub][v_col] = __bfloat162float(__float2bfloat16(ov));
        }
        // sub==0 sm_out/sm_amax are already protected by sub==1's sm_red barrier -> saves 30 CTA barriers/step!
        if (sub == 1) __syncthreads();
    }

    // Phase 3: Parallel Dual-Head RMSNormGated + Direct MXFP8 / NVFP4 Quant (kg=0 -> v0, kg=1 -> v1)!
    if (kg < 2) {
        const int sub = kg;
        float ov = sm_ov[sub][v_col];
        float sq = warp_reduce_sum(ov * ov);
        if ((v_col & 31) == 0) sm_rn_sq[sub][v_col >> 5] = sq;
    }
    __syncthreads();

    if (kg < 2) {
        const int sub = kg;
        const int v_head = vh0 + sub;
        float ov = sm_ov[sub][v_col];
        float inv_rms = rsqrtf((sm_rn_sq[sub][0] + sm_rn_sq[sub][1] + sm_rn_sq[sub][2] + sm_rn_sq[sub][3]) / 128.0f + eps);
        float z = __bfloat162float(row_in[8192 + v_head * 128 + v_col]);
        float norm_x = __bfloat162float(__float2bfloat16(ov * inv_rms));
        float y = __bfloat162float(norm_w[v_col]) * norm_x * silu_f(z);
        gdn_store_head128_quant<Fmt>(y, b, v_head, v_col, dst_q, dst_sf);
    }
}

template <LinearFormat Fmt, bool ConvFp8 = false>
inline void launch_gdn_conv1d_decode_rmsnorm_quant_impl(
    GdnStateMode mode,
    const __nv_bfloat16* in_all, const __nv_bfloat16* conv_w_T,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    const int32_t* seq_slots, const int32_t* conv_ring_head,
    void* conv_state_raw, __nv_bfloat16* tmp_qkv_lowb, __nv_bfloat16* tmp_out_lowb,
    uint8_t* dst_q, uint8_t* dst_sf, void* state_base, void* scale_base,
    int B, float eps, cudaStream_t stream, bool skip_state_write = false
) {
    if (B >= 8) {
        dim3 grid(16, B);
        switch (mode) {
            case GdnStateMode::FP32:      k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::FP32,      Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::BF16:      k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::BF16,      Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::FP16:      k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::FP16,      Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::FP8_COL:   k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::FP8_COL,   Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::INT8_COL:  k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::INT8_COL,  Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::INT8_G16:  k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::INT8_G16,  Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::FP8_G16:   k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::FP8_G16,   Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::INT4_G16:  k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::INT4_G16,  Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::NVFP4_G16: k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::NVFP4_G16, Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::NVFP4_G32: k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::NVFP4_G32, Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            case GdnStateMode::NVFP4_COL: k_gdn_conv1d_decode_rmsnorm_quant<GdnStateMode::NVFP4_COL, Fmt, ConvFp8><<<grid, 512, 0, stream>>>(in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, dst_q, dst_sf, state_base, scale_base, B, eps, skip_state_write); break;
            default: break;
        }
    } else {
        dim3 cgrid(4, B);
        k_gdn_conv1d_silu_decode<ConvFp8><<<cgrid, 256, 0, stream>>>(in_all, conv_w_T, seq_slots, conv_ring_head, tmp_qkv_lowb, conv_state_raw, B);
        launch_gdn_decode_rmsnorm_quant_impl<Fmt>(mode, tmp_qkv_lowb, in_all, a_log, dt_bias, norm_w, seq_slots, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
    }
}

inline void launch_gdn_conv1d_decode_rmsnorm_quant(
    GdnStateMode mode, LinearFormat fmt,
    const __nv_bfloat16* in_all, const __nv_bfloat16* conv_w_T,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    const int32_t* seq_slots, const int32_t* conv_ring_head,
    void* conv_state_raw, __nv_bfloat16* tmp_qkv_lowb, __nv_bfloat16* tmp_out_lowb,
    uint8_t* dst_q, uint8_t* dst_sf, void* state_base, void* scale_base,
    int B, float eps, cudaStream_t stream, bool conv_fp8 = false, bool skip_state_write = false
) {
    if (conv_fp8) {
        if (fmt == LF_MXFP8) {
            launch_gdn_conv1d_decode_rmsnorm_quant_impl<LF_MXFP8, true>(mode, in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, tmp_qkv_lowb, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
        } else {
            launch_gdn_conv1d_decode_rmsnorm_quant_impl<LF_NVFP4, true>(mode, in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, tmp_qkv_lowb, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
        }
    } else {
        if (fmt == LF_MXFP8) {
            launch_gdn_conv1d_decode_rmsnorm_quant_impl<LF_MXFP8, false>(mode, in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, tmp_qkv_lowb, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
        } else {
            launch_gdn_conv1d_decode_rmsnorm_quant_impl<LF_NVFP4, false>(mode, in_all, conv_w_T, a_log, dt_bias, norm_w, seq_slots, conv_ring_head, conv_state_raw, tmp_qkv_lowb, tmp_out_lowb, dst_q, dst_sf, state_base, scale_base, B, eps, stream, skip_state_write);
        }
    }
}

} // namespace mc
