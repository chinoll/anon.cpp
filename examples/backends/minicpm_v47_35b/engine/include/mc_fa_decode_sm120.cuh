#pragma once

#include "mc_common.hpp"
#include "mc_kernels.cuh"

namespace mc {

// ============================================================================
// V10 SM120 Native 838-TFLOPS MXFP8-QMMA Paged Decode Attention for MiniCPM-V-4.7
//   Exact model shape: H_Q = 16, H_KV = 2 (GQA = 8 -> 100% N=8 TC utilization!),
//                      D = 256, page_size = 16, KV = FP8 E4M3
//   Grid: (2, B) [1 CTA = 1 kv_head x 1 seq, ALL 8 GQA Q heads resident in regs!]
//   Block: 128 threads (4 warps split KV pages independently, ZERO loop barriers!)
//   - Overlapped cp.async.cg.L2::128B: K finishes while V streams in during Q@K^T!
//   - SWAP-AB K[16, 256] @ Q^T[256, 8] via 8 x mma_mxf8_m16n8k32 (838 TFLOPS, 0 idle cols!)
//   - Block-16 Online Softmax + Full-FP32 P@V (zero attention-sink underflow!)
//   - Fused Epilogue: 4-warp merge + direct sigmoid(gate) from d_fa_qkv_ + direct
//     MXFP8 / NVFP4 quantization -> ELIMINATES d_fa_out_ (126 MB/step) + 10 launches!
// ============================================================================

__device__ __forceinline__ void fa_mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    constexpr uint32_t kOne = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32"
        ".row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(kOne), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)),
          "r"(kOne), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ void fa_cp_async_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void fa_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ float2 fa_fp8x2_to_f2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

template <LinearFormat Fmt>
__global__ void k_fa_paged_decode_sm120_d256(
    const __nv_fp8_e4m3* __restrict__ q_fp8,        // [B, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,      // [num_pages, 16, 2, 256] NHD
    const __nv_fp8_e4m3* __restrict__ v_cache,      // [num_pages, 16, 2, 256] NHD
    const __nv_bfloat16* __restrict__ fa_qkv,       // [B, 9216] (gate for head h at h*512+256..511)
    const int32_t* __restrict__ kv_indptr,          // [B + 1]
    const int32_t* __restrict__ kv_indices,         // [total_pages]
    const int32_t* __restrict__ kv_last_len,        // [B]
    uint8_t* __restrict__ dst_q,                    // [B, 4096] (MXFP8) or [B, 2048] (NVFP4)
    uint8_t* __restrict__ dst_sf,                   // swizzled 128x4 SF
    int B
) {
    constexpr float kSmScale = 0.0625f; // 1.0f / sqrt(256.0f), exact power-of-2!

    const int kv_head = blockIdx.x; // 0..1
    const int b       = blockIdx.y; // 0..B-1
    if (b >= B) return;

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int gid  = lane >> 2;        // 0..7 (maps 1-to-1 to ALL 8 GQA Q heads!)
    const int tid  = lane & 3;         // 0..3

    // Aliased SMEM: 34.1 KiB total -> 2 CTAs/SM on SM120!
    union FaDecSmem {
        struct {
            alignas(16) uint8_t k[4][16][256]; // 16,384 B
            alignas(16) uint8_t v[4][16][256]; // 16,384 B
            float scores[4][8][16];            //  2,048 B (reused in-place for FP32 P!)
            float alpha[4][8];                 //    128 B
        } pipe;
        struct {
            float m[4][8];
            float l[4][8];
            float o[4][8][256];                // 32,768 B
        } merge;
    };
    __shared__ FaDecSmem sm;

    // 1. Load ALL 8 GQA Q heads permanently into B-operand MMA registers (100% N=8 fill!)
    const uint8_t* q_row = reinterpret_cast<const uint8_t*>(
        q_fp8 + (static_cast<size_t>(b) * 16 + kv_head * 8 + gid) * 256);
    uint32_t qb0[8], qb1[8];
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        qb0[kb] = *reinterpret_cast<const uint32_t*>(q_row + kb * 32 + tid * 4);
        qb1[kb] = *reinterpret_cast<const uint32_t*>(q_row + kb * 32 + 16 + tid * 4);
    }

    float m[8], l[8];
    float o[8][8]; // 8 GQA heads x 8 D-dims/lane (32 lanes x 8 = 256 exact!)
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        m[g] = -1e30f;
        l[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[g][j] = 0.0f;
    }

    const int kv_pg0   = kv_indptr[b];
    const int num_pg   = kv_indptr[b + 1] - kv_pg0;
    const int last_len = kv_last_len[b];
    const uint8_t* kc  = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* vc  = reinterpret_cast<const uint8_t*>(v_cache);

    // 16 toks x 256 B = 256 x 16B -> 32 lanes x 8 cp.async.cg (16 lanes = 1 full 256B token!)
    const int d16   = (lane & 15) * 16; // 0, 16, ..., 240
    const int t_sub = lane >> 4;        // 0..1

    for (int p = warp; p < num_pg; p += 4) {
        const int pid     = kv_indices[kv_pg0 + p];
        const int tok_lim = (p == num_pg - 1) ? last_len : 16;
        const size_t pg_base = (static_cast<size_t>(pid) * 16 * 2 + kv_head) * 256;

        // Group A: async prefetch K page
        #pragma unroll
        for (int tg = 0; tg < 8; ++tg) {
            const int tok = tg * 2 + t_sub;
            const int sb  = (tok < tok_lim) ? 16 : 0;
            const int st  = (tok < tok_lim) ? tok : 0;
            fa_cp_async_16(&sm.pipe.k[warp][tok][d16], kc + pg_base + static_cast<size_t>(st) * 512 + d16, sb);
        }
        fa_cp_async_commit();

        // Group B: async prefetch V page (overlaps completely with Q@K^T + Online Softmax!)
        #pragma unroll
        for (int tg = 0; tg < 8; ++tg) {
            const int tok = tg * 2 + t_sub;
            const int sb  = (tok < tok_lim) ? 16 : 0;
            const int st  = (tok < tok_lim) ? tok : 0;
            fa_cp_async_16(&sm.pipe.v[warp][tok][d16], vc + pg_base + static_cast<size_t>(st) * 512 + d16, sb);
        }
        fa_cp_async_commit();

        // Wait ONLY for K while V continues streaming from GDDR7!
        fa_cp_async_wait<1>();
        __syncwarp();

        // 2a. SWAP-AB Tensor Core K[16, 256] @ Q^T[256, 8] (838 TFLOPS, 100% M=16 x N=8!)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k0 = kb * 32;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid][k0 + tid * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid + 8][k0 + tid * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid][k0 + 16 + tid * 4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][gid + 8][k0 + 16 + tid * 4]);
            fa_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, qb0[kb], qb1[kb]);
        }

        const int g0 = tid * 2;
        const int g1 = g0 + 1;
        sm.pipe.scores[warp][g0][gid]     = (gid < tok_lim)     ? (s0 * kSmScale) : -1e30f;
        sm.pipe.scores[warp][g1][gid]     = (gid < tok_lim)     ? (s1 * kSmScale) : -1e30f;
        sm.pipe.scores[warp][g0][gid + 8] = (gid + 8 < tok_lim) ? (s2 * kSmScale) : -1e30f;
        sm.pipe.scores[warp][g1][gid + 8] = (gid + 8 < tok_lim) ? (s3 * kSmScale) : -1e30f;
        __syncwarp();

        // 2b. Block-16 Online Softmax across ALL 8 GQA heads (2 heads/iter via 16-lane sub-warps!)
        const int sub = lane >> 4; // 0..1
        const int tk  = lane & 15; // 0..15
        #pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
            const int g = gp * 2 + sub;
            float sc = sm.pipe.scores[warp][g][tk];
            float mb = sc;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off, 16));
            float mn = fmaxf(m[g], mb);
            float al = (m[g] > -1e20f) ? __expf(m[g] - mn) : 0.0f;
            float pw = (tk < tok_lim) ? __expf(sc - mn) : 0.0f;
            float lb = pw;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) lb += __shfl_xor_sync(0xffffffffu, lb, off, 16);
            sm.pipe.scores[warp][g][tk] = pw;
            if (tk == 0) sm.pipe.alpha[warp][g] = al;
            float l_new = l[g] * al + lb;
            m[gp * 2 + 0] = __shfl_sync(0xffffffffu, mn,    0);
            m[gp * 2 + 1] = __shfl_sync(0xffffffffu, mn,    16);
            l[gp * 2 + 0] = __shfl_sync(0xffffffffu, l_new, 0);
            l[gp * 2 + 1] = __shfl_sync(0xffffffffu, l_new, 16);
        }
        __syncwarp();

        // Rescale FP32 accumulators ONCE per 16-token page
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float al = sm.pipe.alpha[warp][g];
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[g][j] *= al;
        }

        // Wait for V prefetch (already landed during Q@K^T + Softmax!)
        fa_cp_async_wait<0>();
        __syncwarp();

        // 2c. Full-FP32 Block-16 P @ V (32 lanes x 8 FP8 = 256 dims exact!)
        #pragma unroll 4
        for (int t = 0; t < 16; ++t) {
            if (t < tok_lim) {
                uint2 vr = *reinterpret_cast<const uint2*>(&sm.pipe.v[warp][t][lane * 8]);
                const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vr);
                float2 vf0 = fa_fp8x2_to_f2(v16[0]);
                float2 vf1 = fa_fp8x2_to_f2(v16[1]);
                float2 vf2 = fa_fp8x2_to_f2(v16[2]);
                float2 vf3 = fa_fp8x2_to_f2(v16[3]);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    float pw = sm.pipe.scores[warp][g][t];
                    o[g][0] = fmaf(pw, vf0.x, o[g][0]);
                    o[g][1] = fmaf(pw, vf0.y, o[g][1]);
                    o[g][2] = fmaf(pw, vf1.x, o[g][2]);
                    o[g][3] = fmaf(pw, vf1.y, o[g][3]);
                    o[g][4] = fmaf(pw, vf2.x, o[g][4]);
                    o[g][5] = fmaf(pw, vf2.y, o[g][5]);
                    o[g][6] = fmaf(pw, vf3.x, o[g][6]);
                    o[g][7] = fmaf(pw, vf3.y, o[g][7]);
                }
            }
        }
        __syncwarp();
    }

    // Drain any async ops & sync before reusing aliased SMEM for 4-warp merge
    fa_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (lane == 0) {
            sm.merge.m[warp][g] = m[g];
            sm.merge.l[warp][g] = l[g];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sm.merge.o[warp][g][lane * 8 + j] = o[g][j];
        }
    }
    __syncthreads();

    // 3. 4-Warp Merge + Direct Sigmoid Gate (from fa_qkv) + Direct MXFP8 / NVFP4 Quant!
    const __nv_bfloat16* qkv_row = fa_qkv + static_cast<size_t>(b) * 9216;
    #pragma unroll
    for (int h_sub = 0; h_sub < 2; ++h_sub) {
        const int g = warp * 2 + h_sub; // 0..7
        const int q_head = kv_head * 8 + g;

        float m_tot = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm.merge.l[w][g] > 0.0f) m_tot = fmaxf(m_tot, sm.merge.m[w][g]);
        }
        float l_tot = 0.0f;
        float out_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lw = sm.merge.l[w][g];
            if (lw > 0.0f) {
                float sc = __expf(sm.merge.m[w][g] - m_tot);
                l_tot += lw * sc;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out_v[j] = fmaf(sm.merge.o[w][g][lane * 8 + j], sc, out_v[j]);
                }
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        uint4 gv = *reinterpret_cast<const uint4*>(qkv_row + q_head * 512 + 256 + lane * 8);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gb[j]);
            out_v[2 * j + 0] = (out_v[2 * j + 0] * inv_l) * sigmoid_f(gf.x);
            out_v[2 * j + 1] = (out_v[2 * j + 1] * inv_l) * sigmoid_f(gf.y);
        }
        // lane = 0..31 -> threadIdx.x & 1 / & 3 matches quant_vec8_store 100%!
        quant_vec8_store<Fmt>(out_v, b, q_head * 32 + lane, 4096, dst_q, dst_sf);
    }
}

} // namespace mc
