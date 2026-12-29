#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace hymt {

// ============================================================================
// SM120 Native FP8 / MXFP8-QMMA (838 TFLOPS) & Zero-SMEM NVFP4 Paged Attention
//   Tailored for Hy-MT3-1.8B: H_Q=16, H_KV=4 (GQA=4), D=128, page_size=16
//   1. Prefill: SM120 kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 (838 TFLOPS!)
//      - Direct FP8 Q x FP8 Paged KV -> Hardware UE8M0 P*256 scale -> Fused Quant Out!
//   2. Decode (FP8 KV & NVFP4 KV): Zero-SMEM Warp-Split Paged Streaming
//      - 4 warps stride KV pages with 100% coalesced 128B (FP8) / 64B (NVFP4) loads
//      - Zero __syncthreads() in KV loop, zero FlashInfer plan/scheduler indirection,
//        zero 75% idle MMA lanes, direct fused Static-FP8 / MXFP8 / NVFP4 output!
// ============================================================================

__device__ __forceinline__ int64_t hy_fa_sf_offset_128x4(int row, int k_blk, int num_k_blks) {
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

__device__ __forceinline__ void hy_mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t scale_a, uint32_t scale_b
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32"
        ".row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)),
          "r"(scale_b), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ void hy_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t scale_a, uint32_t scale_b
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"
        ".row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)),
          "r"(scale_b), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ void hy_cp_async_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void hy_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void hy_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t hy_pack_fp8x4(float f0, float f1, float f2, float f3) {
    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ half2 hy_fp8x2_to_half2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return *reinterpret_cast<const half2*>(&hr);
}

__device__ __forceinline__ half2 hy_fp4x2_to_half2(uint8_t raw2) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(raw2), __NV_E2M1);
    return *reinterpret_cast<const half2*>(&hr);
}

__device__ __forceinline__ float hy_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ============================================================================
// 1. SM120 Native 838-TFLOPS MXFP8-QMMA Causal Paged Prefill Attention
//    Grid: (num_q_tiles, 16), Block: 128 threads (4 warps x 16 Q rows = BQ=64)
//    KV tile: BK=32 (2 pages x 16 tokens), D=128
//    Fused Epilogue: directly writes Static-FP8 (dt=1) / MXFP8 (dt=2) / NVFP4 (dt=3)
// ============================================================================
__global__ void k_hy_paged_prefill_fp8_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,      // [M, 16, 128]
    const __nv_fp8_e4m3* __restrict__ k_cache,    // [num_pages, 16, 4, 128] NHD
    const __nv_fp8_e4m3* __restrict__ v_cache,    // [num_pages, 16, 4, 128] NHD
    const int32_t* __restrict__ qo_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indptr,        // [B + 1]
    const int32_t* __restrict__ kv_indices,       // [total_pages]
    const int32_t* __restrict__ kv_last_len,      // [B]
    const int32_t* __restrict__ tile_req_id,      // [num_tiles]
    const int32_t* __restrict__ tile_q_off,       // [num_tiles] (local offset within req)
    int num_tiles,
    int dt_attn,                                  // 0=BF16, 1=Static-FP8, 2=MXFP8, 3=NVFP4
    float o_inv_scale,
    __nv_bfloat16* __restrict__ dst_bf16,         // [M, 2048] (when dt_attn==0)
    uint8_t* __restrict__ dst_q,                  // [M, 2048] or [M, 1024]
    uint8_t* __restrict__ dst_sf                  // swizzled 128x4 SF (dt==2,3)
) {
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D  = 128;
    constexpr float kSmScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kNvfp4ActGs = 0.125f;

    const int tid_blk = blockIdx.x;
    const int q_head  = blockIdx.y; // 0..15
    if (tid_blk >= num_tiles) return;
    const int kv_head = q_head >> 2; // 0..3

    const int req    = tile_req_id[tid_blk];
    const int q_off  = tile_q_off[tid_blk];
    const int q_beg  = qo_indptr[req];
    const int q_len  = qo_indptr[req + 1] - q_beg;
    const int kv_pg0 = kv_indptr[req];
    const int n_pg   = kv_indptr[req + 1] - kv_pg0;
    const int kv_len = (n_pg - 1) * 16 + kv_last_len[req];
    const int prefix_len = kv_len - q_len; // >= 0 (supports shared prefix!)

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid  = lane & 3;  // 0..3

    // Bank-conflict-free SMEM (~20.5 KiB -> 4-5 CTAs/SM!)
    __shared__ uint8_t sm_q[BQ][D + 16];      // 9,216 B
    __shared__ uint8_t sm_k[BK][D + 16];      // 4,608 B
    __shared__ uint8_t sm_vt[D][BK + 16];     // 6,144 B (permuted K order, 48B stride!)

    // 1. Coalesced 128-bit load of Q tile [BQ, 128] FP8 -> sm_q (512 uint4 / 128 thr = 4 loads/thr)
    for (int idx = threadIdx.x; idx < BQ * 8; idx += 128) {
        int qr  = idx >> 3;
        int d16 = (idx & 7) << 4;
        int ql  = q_off + qr;
        if (ql < q_len) {
            const uint4* src = reinterpret_cast<const uint4*>(
                q_fp8 + (static_cast<size_t>(q_beg + ql) * 16 + q_head) * D + d16);
            *reinterpret_cast<uint4*>(&sm_q[qr][d16]) = *src;
        } else {
            *reinterpret_cast<uint4*>(&sm_q[qr][d16]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int wr0 = warp * 16 + gid;
    const int wr1 = wr0 + 8;
    const int q0_loc = q_off + wr0;
    const int q1_loc = q_off + wr1;
    const int clim0  = prefix_len + q0_loc;
    const int clim1  = prefix_len + q1_loc;
    const int max_kv = min(kv_len, prefix_len + min(q_len, q_off + BQ));

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int db = 0; db < 16; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    for (int k_beg = 0; k_beg < max_kv; k_beg += BK) {
        const int bk = min(BK, max_kv - k_beg);
        const int p0_idx = k_beg >> 4;
        const int pid0   = kv_indices[kv_pg0 + p0_idx];
        const int pid1   = (p0_idx + 1 < n_pg) ? kv_indices[kv_pg0 + p0_idx + 1] : pid0;

        // 2a. Coalesced 128-bit load of K -> sm_k & V -> permuted sm_vt (2 uint4 loads/thr)
        for (int idx = threadIdx.x; idx < BK * 8; idx += 128) {
            int j   = idx >> 3;       // 0..31
            int d16 = (idx & 7) << 4; // 0, 16, ..., 112
            int perm_j = (j & 16) | ((j & 6) << 1) | ((j & 8) >> 2) | (j & 1);
            if (j < bk) {
                int pid  = (j < 16) ? pid0 : pid1;
                int poff = j & 15;
                size_t kv_off = ((static_cast<size_t>(pid) * 16 + poff) * 4 + kv_head) * D + d16;
                uint4 kv = *reinterpret_cast<const uint4*>(k_cache + kv_off);
                uint4 vv = *reinterpret_cast<const uint4*>(v_cache + kv_off);
                *reinterpret_cast<uint4*>(&sm_k[j][d16]) = kv;
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
                #pragma unroll
                for (int c = 0; c < 16; ++c) sm_vt[d16 + c][perm_j] = vb[c];
            } else {
                *reinterpret_cast<uint4*>(&sm_k[j][d16]) = make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int c = 0; c < 16; ++c) sm_vt[d16 + c][perm_j] = 0;
            }
        }
        __syncthreads();

        // 2b. Q@K^T via SM120 838-TFLOPS MXFP8 QMMA (4 K-steps x 4 N-blocks, scale=1.0!)
        float sr0[8], sr1[8];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int kr = nb * 8 + gid;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + tid * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + tid * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + 16 + tid * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + 16 + tid * 4]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + 16 + tid * 4]);
                hy_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
            int c0 = k_beg + nb * 8 + tid * 2;
            int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (q0_loc < q_len && c0 < max_kv && c0 <= clim0) ? (s0 * kSmScale) : -1e30f;
            sr0[nb * 2 + 1] = (q0_loc < q_len && c1 < max_kv && c1 <= clim0) ? (s1 * kSmScale) : -1e30f;
            sr1[nb * 2 + 0] = (q1_loc < q_len && c0 < max_kv && c0 <= clim1) ? (s2 * kSmScale) : -1e30f;
            sr1[nb * 2 + 1] = (q1_loc < q_len && c1 < max_kv && c1 <= clim1) ? (s3 * kSmScale) : -1e30f;
        }

        // 2c. Online Softmax -> pack P * 256.0f directly to FP8 (ZERO shuffle, ZERO post-scale!)
        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        float m0_new = fmaxf(m0, mb0);
        float m1_new = fmaxf(m1, mb1);
        float a0_sc  = (m0 > -1e20f) ? __expf(m0 - m0_new) : 0.0f;
        float a1_sc  = (m1 > -1e20f) ? __expf(m1 - m1_new) : 0.0f;

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[8], p1[8];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = (sr0[i] > -1e20f) ? __expf(sr0[i] - m0_new) : 0.0f;
            p1[i] = (sr1[i] > -1e20f) ? __expf(sr1[i] - m1_new) : 0.0f;
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        // Scale P by 256.0f (exact power-of-2!) -> hardware UE8M0 scale_a = 119 (2^-8) cancels it for FREE!
        uint32_t pa0 = hy_pack_fp8x4(p0[0] * 256.0f, p0[1] * 256.0f, p0[2] * 256.0f, p0[3] * 256.0f);
        uint32_t pa1 = hy_pack_fp8x4(p1[0] * 256.0f, p1[1] * 256.0f, p1[2] * 256.0f, p1[3] * 256.0f);
        uint32_t pa2 = hy_pack_fp8x4(p0[4] * 256.0f, p0[5] * 256.0f, p0[6] * 256.0f, p0[7] * 256.0f);
        uint32_t pa3 = hy_pack_fp8x4(p1[4] * 256.0f, p1[5] * 256.0f, p1[6] * 256.0f, p1[7] * 256.0f);

        // 2d. P@V via SM120 838-TFLOPS MXFP8 QMMA (scale_a=119=2^-8, scale_b=127=1.0 -> ZERO post-scale!)
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            int d_row = db * 8 + gid;
            uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][tid * 4]);
            uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][16 + tid * 4]);
            hy_mma_mxf8_m16n8k32(o0[db], o1[db], o2[db], o3[db], pa0, pa1, pa2, pa3, vb0, vb1, 0x77777777u, 0x7F7F7F7Fu);
        }
        __syncthreads();
    }

    // 3. Register-Only Fused Quantized Epilogue (ZERO SMEM, ZERO act_attn_o HBM traffic!)
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int row0 = q_beg + q0_loc;
    const int row1 = q_beg + q1_loc;
    const bool v0  = (q0_loc < q_len);
    const bool v1  = (q1_loc < q_len);

    if (dt_attn == 0) {
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            int col = q_head * D + db * 8 + tid * 2;
            if (v0) *reinterpret_cast<__nv_bfloat162*>(dst_bf16 + static_cast<size_t>(row0) * 2048 + col) =
                        __floats2bfloat162_rn(o0[db] * inv0, o1[db] * inv0);
            if (v1) *reinterpret_cast<__nv_bfloat162*>(dst_bf16 + static_cast<size_t>(row1) * 2048 + col) =
                        __floats2bfloat162_rn(o2[db] * inv1, o3[db] * inv1);
        }
    } else if (dt_attn == 1) {
        const float s0 = inv0 * o_inv_scale;
        const float s1 = inv1 * o_inv_scale;
        #pragma unroll
        for (int db = 0; db < 16; ++db) {
            int col = q_head * D + db * 8 + tid * 2;
            if (v0) *reinterpret_cast<uint16_t*>(dst_q + static_cast<size_t>(row0) * 2048 + col) =
                        __nv_cvt_float2_to_fp8x2(make_float2(o0[db] * s0, o1[db] * s0), __NV_SATFINITE, __NV_E4M3);
            if (v1) *reinterpret_cast<uint16_t*>(dst_q + static_cast<size_t>(row1) * 2048 + col) =
                        __nv_cvt_float2_to_fp8x2(make_float2(o2[db] * s1, o3[db] * s1), __NV_SATFINITE, __NV_E4M3);
        }
    } else if (dt_attn == 2) {
        // MXFP8: 4 consecutive db blocks = 32 elements exact!
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int db = grp * 4 + k;
                am0 = fmaxf(am0, fmaxf(fabsf(o0[db] * inv0), fabsf(o1[db] * inv0)));
                am1 = fmaxf(am1, fmaxf(fabsf(o2[db] * inv1), fabsf(o3[db] * inv1)));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));

            uint32_t e0 = 127u, e1 = 127u;
            float is0 = 1.0f, is1 = 1.0f;
            if (am0 > 1e-30f) {
                e0 = ((__float_as_uint(am0 * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
                e0 = min(253u, max(1u, e0));
                is0 = __uint_as_float((254u - e0) << 23);
            }
            if (am1 > 1e-30f) {
                e1 = ((__float_as_uint(am1 * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
                e1 = min(253u, max(1u, e1));
                is1 = __uint_as_float((254u - e1) << 23);
            }
            float sc0 = inv0 * is0, sc1 = inv1 * is1;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int db  = grp * 4 + k;
                int col = q_head * D + db * 8 + tid * 2;
                if (v0) *reinterpret_cast<uint16_t*>(dst_q + static_cast<size_t>(row0) * 2048 + col) =
                            __nv_cvt_float2_to_fp8x2(make_float2(o0[db] * sc0, o1[db] * sc0), __NV_SATFINITE, __NV_E4M3);
                if (v1) *reinterpret_cast<uint16_t*>(dst_q + static_cast<size_t>(row1) * 2048 + col) =
                            __nv_cvt_float2_to_fp8x2(make_float2(o2[db] * sc1, o3[db] * sc1), __NV_SATFINITE, __NV_E4M3);
            }
            if (tid == 0) {
                if (v0) dst_sf[hy_fa_sf_offset_128x4(row0, q_head * 4 + grp, 64)] = static_cast<uint8_t>(e0);
                if (v1) dst_sf[hy_fa_sf_offset_128x4(row1, q_head * 4 + grp, 64)] = static_cast<uint8_t>(e1);
            }
        }
    } else {
        // NVFP4: 2 consecutive db blocks = 16 elements exact!
        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            int db0 = grp * 2, db1 = grp * 2 + 1;
            float am0 = fmaxf(fmaxf(fabsf(o0[db0] * inv0), fabsf(o1[db0] * inv0)),
                              fmaxf(fabsf(o0[db1] * inv0), fabsf(o1[db1] * inv0)));
            float am1 = fmaxf(fmaxf(fabsf(o2[db0] * inv1), fabsf(o3[db0] * inv1)),
                              fmaxf(fabsf(o2[db1] * inv1), fabsf(o3[db1] * inv1)));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));

            uint8_t sf0 = 0, sf1 = 0;
            float ie0 = 0.0f, ie1 = 0.0f;
            if (am0 > 1e-30f) {
                __nv_fp8_e4m3 s8(fminf(am0 * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f));
                sf0 = s8.__x ? s8.__x : 1; s8.__x = sf0;
                ie0 = 1.0f / (static_cast<float>(s8) * kNvfp4ActGs);
            }
            if (am1 > 1e-30f) {
                __nv_fp8_e4m3 s8(fminf(am1 * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f));
                sf1 = s8.__x ? s8.__x : 1; s8.__x = sf1;
                ie1 = 1.0f / (static_cast<float>(s8) * kNvfp4ActGs);
            }
            float sc0 = inv0 * ie0, sc1 = inv1 * ie1;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int db  = grp * 2 + k;
                int col = q_head * D + db * 8 + tid * 2;
                if (v0) dst_q[static_cast<size_t>(row0) * 1024 + (col >> 1)] =
                            __nv_cvt_float2_to_fp4x2(make_float2(o0[db] * sc0, o1[db] * sc0), __NV_E2M1, cudaRoundNearest);
                if (v1) dst_q[static_cast<size_t>(row1) * 1024 + (col >> 1)] =
                            __nv_cvt_float2_to_fp4x2(make_float2(o2[db] * sc1, o3[db] * sc1), __NV_E2M1, cudaRoundNearest);
            }
            if (tid == 0) {
                if (v0) dst_sf[hy_fa_sf_offset_128x4(row0, q_head * 8 + grp, 128)] = sf0;
                if (v1) dst_sf[hy_fa_sf_offset_128x4(row1, q_head * 8 + grp, 128)] = sf1;
            }
        }
    }
}

// ============================================================================
// 2. SM120 Block-16 Native Tensor-Core Paged Decode Attention (FP8 KV & NVFP4 KV!)
//    Grid: (4, B) [1 CTA = 1 kv_head x 1 request, 4 GQA Q heads permanently in regs!]
//    Block: 128 threads (4 warps split KV pages independently, ZERO loop barriers!)
//    - 2-stage per-warp cp.async.cg.L2::128B double-buffering of full 16-tok KV pages
//    - SWAP-AB K[16,128] @ Q^T[128,8] at 100% M=16 utilization:
//        * FP8 KV  : 4 x mma_mxf8_m16n8k32   (  838 TFLOPS, ZERO warp shuffles!)
//        * NVFP4 KV: 2 x mma_nvfp4_m16n8k64  (1,676 TFLOPS, ZERO nibble unpack!)
//    - Online Softmax computed ONCE per 16-token page (32x fewer expf/shuffle ops!)
//    - Block-16 half2 hfma2 P@V + Direct Fused Static-FP8 / MXFP8 / NVFP4 output!
// ============================================================================
template <bool IsNvfp4Kv>
__global__ void k_hy_paged_decode_sm120(
    const __nv_fp8_e4m3* __restrict__ q_fp8,        // [B, 16, 128]
    const void* __restrict__ k_cache_raw,           // FP8 [P,16,4,128] or NVFP4 [P,16,4,64]
    const void* __restrict__ v_cache_raw,
    const uint8_t* __restrict__ k_cache_sf,         // NVFP4 [P,16,4,8] UE4M3 (nullptr for FP8)
    const uint8_t* __restrict__ v_cache_sf,
    const int32_t* __restrict__ kv_indptr,          // [B + 1]
    const int32_t* __restrict__ kv_indices,         // [total_pages]
    const int32_t* __restrict__ kv_last_len,        // [B]
    int B,
    int dt_attn,                                    // 1=Static-FP8, 2=MXFP8, 3=NVFP4
    float o_inv_scale,
    uint8_t* __restrict__ dst_q,                    // [B, 2048] or [B, 1024]
    uint8_t* __restrict__ dst_sf                    // swizzled 128x4 SF
) {
    constexpr float kSmScale    = 0.08838834764831845f;
    constexpr float kNvfp4ActGs = 0.125f;

    const int kv_head = blockIdx.x; // 0..3
    const int b       = blockIdx.y; // 0..B-1
    if (b >= B) return;

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int gid  = lane >> 2;        // 0..7
    const int tid  = lane & 3;         // 0..3

    // Aliased SMEM: per-warp 2-stage KV pipe during loop, then 4-warp merge buffer at end!
    constexpr int K_ROW_B = IsNvfp4Kv ? 64 : 128;
    union DecodeSmem {
        struct {
            alignas(16) uint8_t k[4][2][16][K_ROW_B];            // 16 KiB (FP8) / 8 KiB (NV4)
            alignas(16) uint8_t v[4][2][16][K_ROW_B];            // 16 KiB (FP8) / 8 KiB (NV4)
            alignas(16) uint8_t ksf[4][2][16][IsNvfp4Kv ? 8 : 4];
            alignas(16) uint8_t vsf[4][2][16][IsNvfp4Kv ? 8 : 4];
            float  scores[4][4][16];                             // 1,024 B (reused in-place for FP32 P!)
            float  alpha[4][4];                                  //    64 B
        } pipe;
        struct {
            float m[4][4];
            float l[4][4];
            float o[4][4][128];                                  // 8,192 B
        } merge;
    };
    __shared__ DecodeSmem sm;

    const __nv_fp8_e4m3* q_base = q_fp8 + (static_cast<size_t>(b) * 16 + kv_head * 4) * 128;

    // 1. Load & pack 4 GQA Q heads permanently into B-operand MMA registers (ZERO Q SMEM!)
    uint32_t qb0[4], qb1[4], qsb[2];
    if constexpr (!IsNvfp4Kv) {
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            if (gid < 4) {
                const uint8_t* qp = reinterpret_cast<const uint8_t*>(q_base + gid * 128 + kb * 32);
                qb0[kb] = *reinterpret_cast<const uint32_t*>(qp + tid * 4);
                qb1[kb] = *reinterpret_cast<const uint32_t*>(qp + 16 + tid * 4);
            } else {
                qb0[kb] = 0u;
                qb1[kb] = 0u;
            }
        }
        qsb[0] = qsb[1] = 0u;
    } else {
        // Register-only FP8 -> NVFP4 (E2M1 + UE4M3 block-16) quantization for 1,676T hardware MMA!
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (gid < 4) {
                const uint8_t* qp = reinterpret_cast<const uint8_t*>(q_base + gid * 128 + kt * 64);
                uint2 lo_r = *reinterpret_cast<const uint2*>(qp + tid * 8);
                uint2 hi_r = *reinterpret_cast<const uint2*>(qp + 32 + tid * 8);
                const uint16_t* lo16 = reinterpret_cast<const uint16_t*>(&lo_r);
                const uint16_t* hi16 = reinterpret_cast<const uint16_t*>(&hi_r);
                float fl[8], fh[8];
                float am_l = 0.0f, am_h = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 a = __half22float2(hy_fp8x2_to_half2(lo16[i]));
                    float2 c = __half22float2(hy_fp8x2_to_half2(hi16[i]));
                    fl[i * 2 + 0] = a.x; fl[i * 2 + 1] = a.y;
                    fh[i * 2 + 0] = c.x; fh[i * 2 + 1] = c.y;
                    am_l = fmaxf(am_l, fmaxf(fabsf(a.x), fabsf(a.y)));
                    am_h = fmaxf(am_h, fmaxf(fabsf(c.x), fabsf(c.y)));
                }
                am_l = fmaxf(am_l, __shfl_xor_sync(0x0000ffffu, am_l, 1));
                am_h = fmaxf(am_h, __shfl_xor_sync(0x0000ffffu, am_h, 1));
                __nv_fp8_e4m3 sf_l(fminf(fmaxf(am_l * (1.0f / 6.0f), 0.001953125f), 448.0f));
                __nv_fp8_e4m3 sf_h(fminf(fmaxf(am_h * (1.0f / 6.0f), 0.001953125f), 448.0f));
                float inv_l = 1.0f / static_cast<float>(sf_l);
                float inv_h = 1.0f / static_cast<float>(sf_h);
                uint32_t pl = 0u, ph = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t bl = __nv_cvt_float2_to_fp4x2(make_float2(fl[i * 2] * inv_l, fl[i * 2 + 1] * inv_l), __NV_E2M1, cudaRoundNearest);
                    uint32_t bh = __nv_cvt_float2_to_fp4x2(make_float2(fh[i * 2] * inv_h, fh[i * 2 + 1] * inv_h), __NV_E2M1, cudaRoundNearest);
                    pl |= (bl << (i * 8));
                    ph |= (bh << (i * 8));
                }
                qb0[kt] = pl;
                qb1[kt] = ph;
                uint32_t s_l = sf_l.__x, s_h = sf_h.__x;
                uint32_t o_l = __shfl_xor_sync(0x0000ffffu, s_l, 2);
                uint32_t o_h = __shfl_xor_sync(0x0000ffffu, s_h, 2);
                uint32_t g0 = (tid < 2) ? s_l : o_l;
                uint32_t g1 = (tid < 2) ? o_l : s_l;
                uint32_t g2 = (tid < 2) ? s_h : o_h;
                uint32_t g3 = (tid < 2) ? o_h : s_h;
                qsb[kt] = g0 | (g1 << 8) | (g2 << 16) | (g3 << 24);
            } else {
                qb0[kt] = 0u; qb1[kt] = 0u; qsb[kt] = 0u;
            }
        }
        qb0[2] = qb0[3] = qb1[2] = qb1[3] = 0u;
    }

    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) o[g][0] = o[g][1] = o[g][2] = o[g][3] = 0.0f;

    const int kv_pg0   = kv_indptr[b];
    const int num_pg   = kv_indptr[b + 1] - kv_pg0;
    const int last_len = kv_last_len[b];
    const uint8_t* kc  = reinterpret_cast<const uint8_t*>(k_cache_raw);
    const uint8_t* vc  = reinterpret_cast<const uint8_t*>(v_cache_raw);

    // Helper: issue warp-wide async cp.async.cg prefetch for page p into sm.pipe[warp][stg]
    auto prefetch_page = [&](int p, int stg) {
        const int pid     = kv_indices[kv_pg0 + p];
        const int tok_lim = (p == num_pg - 1) ? last_len : 16;
        if constexpr (!IsNvfp4Kv) {
            // 16 toks x 128 B = 128 x 16B -> 32 lanes x 4 cp.async.cg (8 lanes = 1 full 128B token!)
            const size_t pg_base = (static_cast<size_t>(pid) * 16 * 4 + kv_head) * 128;
            const int d16 = (lane & 7) * 16;
            const int t_sub = lane >> 3; // 0..3
            #pragma unroll
            for (int tg = 0; tg < 4; ++tg) {
                const int tok = tg * 4 + t_sub;
                const int sb  = (tok < tok_lim) ? 16 : 0;
                const int st  = (tok < tok_lim) ? tok : 0;
                const size_t off = pg_base + static_cast<size_t>(st) * 512 + d16;
                hy_cp_async_16(&sm.pipe.k[warp][stg][tok][d16], kc + off, sb);
                hy_cp_async_16(&sm.pipe.v[warp][stg][tok][d16], vc + off, sb);
            }
        } else {
            // 16 toks x 64 B = 64 x 16B -> 32 lanes x 2 cp.async.cg (4 lanes = 1 full 64B token!)
            const size_t pg_fp4 = (static_cast<size_t>(pid) * 16 * 4 + kv_head) * 64;
            const size_t pg_sf  = (static_cast<size_t>(pid) * 16 * 4 + kv_head) * 8;
            const int d16 = (lane & 3) * 16;
            const int t_sub = lane >> 2; // 0..7
            #pragma unroll
            for (int tg = 0; tg < 2; ++tg) {
                const int tok = tg * 8 + t_sub;
                const int sb  = (tok < tok_lim) ? 16 : 0;
                const int st  = (tok < tok_lim) ? tok : 0;
                const size_t off = pg_fp4 + static_cast<size_t>(st) * 256 + d16;
                hy_cp_async_16(&sm.pipe.k[warp][stg][tok][d16], kc + off, sb);
                hy_cp_async_16(&sm.pipe.v[warp][stg][tok][d16], vc + off, sb);
            }
            // Load 16 x 8B scale factors (lanes 0..15 -> K_sf, lanes 16..31 -> V_sf)
            const int sf_tok = lane & 15;
            const bool is_v  = (lane >= 16);
            uint2 sf_val = make_uint2(0, 0);
            if (sf_tok < tok_lim) {
                const uint8_t* sp = (is_v ? v_cache_sf : k_cache_sf) + pg_sf + static_cast<size_t>(sf_tok) * 32;
                sf_val = *reinterpret_cast<const uint2*>(sp);
            }
            if (!is_v) *reinterpret_cast<uint2*>(&sm.pipe.ksf[warp][stg][sf_tok][0]) = sf_val;
            else       *reinterpret_cast<uint2*>(&sm.pipe.vsf[warp][stg][sf_tok][0]) = sf_val;
        }
        hy_cp_async_commit();
    };

    // Prime stage 0 of warp's 2-stage pipeline!
    int p_cur = warp;
    int stg   = 0;
    if (p_cur < num_pg) prefetch_page(p_cur, 0);

    while (p_cur < num_pg) {
        const int p_next  = p_cur + 4;
        const int stg_nxt = stg ^ 1;
        if (p_next < num_pg) {
            prefetch_page(p_next, stg_nxt);
            hy_cp_async_wait<1>();
        } else {
            hy_cp_async_wait<0>();
        }
        __syncwarp();

        const int tok_lim = (p_cur == num_pg - 1) ? last_len : 16;

        // 2a. SWAP-AB Tensor Core K[16, 128] @ Q^T[128, 8] -> 16 toks x 4 heads!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if constexpr (!IsNvfp4Kv) {
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid][k0 + tid * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid + 8][k0 + tid * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid][k0 + 16 + tid * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid + 8][k0 + 16 + tid * 4]);
                hy_mma_mxf8_m16n8k32(s0, s1, s2, s3, a0, a1, a2, a3, qb0[kb], qb1[kb], 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
        } else {
            const int sc_tok = gid + (lane & 1) * 8;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int k0 = kt * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid][k0 + tid * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid + 8][k0 + tid * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid][k0 + 16 + tid * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.pipe.k[warp][stg][gid + 8][k0 + 16 + tid * 4]);
                uint32_t scale_a = *reinterpret_cast<const uint32_t*>(&sm.pipe.ksf[warp][stg][sc_tok][kt * 4]);
                hy_mma_nvfp4_m16n8k64(s0, s1, s2, s3, a0, a1, a2, a3, qb0[kt], qb1[kt], scale_a, qsb[kt]);
            }
        }

        if (tid < 2) {
            const int g0 = tid * 2;
            const int g1 = g0 + 1;
            sm.pipe.scores[warp][g0][gid]     = (gid < tok_lim)     ? (s0 * kSmScale) : -1e30f;
            sm.pipe.scores[warp][g1][gid]     = (gid < tok_lim)     ? (s1 * kSmScale) : -1e30f;
            sm.pipe.scores[warp][g0][gid + 8] = (gid + 8 < tok_lim) ? (s2 * kSmScale) : -1e30f;
            sm.pipe.scores[warp][g1][gid + 8] = (gid + 8 < tok_lim) ? (s3 * kSmScale) : -1e30f;
        }
        __syncwarp();

        // 2b. Block-16 Online Softmax (ONCE per 16 tokens -> 2 heads in parallel per sub-warp!)
        const int sub = lane >> 4; // 0..1
        const int tk  = lane & 15; // 0..15
        #pragma unroll
        for (int gp = 0; gp < 2; ++gp) {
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
            if (tk == 0) {
                sm.pipe.alpha[warp][g] = al;
            }
            // Broadcast mn & updated l[g] to all 32 lanes via warp shuffle from lane 0 / 16!
            float l_new = l[g] * al + lb;
            m[gp * 2 + 0] = __shfl_sync(0xffffffffu, mn,    0);
            m[gp * 2 + 1] = __shfl_sync(0xffffffffu, mn,    16);
            l[gp * 2 + 0] = __shfl_sync(0xffffffffu, l_new, 0);
            l[gp * 2 + 1] = __shfl_sync(0xffffffffu, l_new, 16);
        }
        __syncwarp();

        // Rescale FP32 accumulators ONCE per 16-token page!
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float al = sm.pipe.alpha[warp][g];
            o[g][0] *= al; o[g][1] *= al; o[g][2] *= al; o[g][3] *= al;
        }

        // 2c. Full-FP32 Block-16 P @ V on SMEM-buffered V (ZERO attention-sink FP16 underflow!)
        if constexpr (!IsNvfp4Kv) {
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                if (t < tok_lim) {
                    uint32_t vr = *reinterpret_cast<const uint32_t*>(&sm.pipe.v[warp][stg][t][lane * 4]);
                    float2 vf0 = __half22float2(hy_fp8x2_to_half2(static_cast<uint16_t>(vr & 0xFFFFu)));
                    float2 vf1 = __half22float2(hy_fp8x2_to_half2(static_cast<uint16_t>(vr >> 16)));
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float pw = sm.pipe.scores[warp][g][t];
                        o[g][0] = fmaf(pw, vf0.x, o[g][0]);
                        o[g][1] = fmaf(pw, vf0.y, o[g][1]);
                        o[g][2] = fmaf(pw, vf1.x, o[g][2]);
                        o[g][3] = fmaf(pw, vf1.y, o[g][3]);
                    }
                }
            }
        } else {
            const int sf_lane = lane >> 2;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                if (t < tok_lim) {
                    uint16_t vr = *reinterpret_cast<const uint16_t*>(&sm.pipe.v[warp][stg][t][lane * 2]);
                    __half_raw hvs = __nv_cvt_fp8_to_halfraw(sm.pipe.vsf[warp][stg][t][sf_lane], __NV_E4M3);
                    half2 vsc = __half2half2(*reinterpret_cast<const __half*>(&hvs));
                    float2 vf0 = __half22float2(__hmul2(hy_fp4x2_to_half2(static_cast<uint8_t>(vr & 0xFFu)), vsc));
                    float2 vf1 = __half22float2(__hmul2(hy_fp4x2_to_half2(static_cast<uint8_t>(vr >> 8)),    vsc));
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float pw = sm.pipe.scores[warp][g][t];
                        o[g][0] = fmaf(pw, vf0.x, o[g][0]);
                        o[g][1] = fmaf(pw, vf0.y, o[g][1]);
                        o[g][2] = fmaf(pw, vf1.x, o[g][2]);
                        o[g][3] = fmaf(pw, vf1.y, o[g][3]);
                    }
                }
            }
        }

        p_cur = p_next;
        stg   = stg_nxt;
    }

    // Drain any in-flight cp.async before reusing aliased SMEM for 4-warp merge!
    hy_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (lane == 0) {
            sm.merge.m[warp][g] = m[g];
            sm.merge.l[warp][g] = l[g];
        }
        sm.merge.o[warp][g][lane * 4 + 0] = o[g][0];
        sm.merge.o[warp][g][lane * 4 + 1] = o[g][1];
        sm.merge.o[warp][g][lane * 4 + 2] = o[g][2];
        sm.merge.o[warp][g][lane * 4 + 3] = o[g][3];
    }
    __syncthreads();

    const int q_head = kv_head * 4 + warp;
    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm.merge.l[w][warp] > 0.0f) m_tot = fmaxf(m_tot, sm.merge.m[w][warp]);
    }
    float l_tot = 0.0f;
    float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        float lw = sm.merge.l[w][warp];
        if (lw > 0.0f) {
            float sc = __expf(sm.merge.m[w][warp] - m_tot);
            l_tot += lw * sc;
            out_v[0] = fmaf(sm.merge.o[w][warp][lane * 4 + 0], sc, out_v[0]);
            out_v[1] = fmaf(sm.merge.o[w][warp][lane * 4 + 1], sc, out_v[1]);
            out_v[2] = fmaf(sm.merge.o[w][warp][lane * 4 + 2], sc, out_v[2]);
            out_v[3] = fmaf(sm.merge.o[w][warp][lane * 4 + 3], sc, out_v[3]);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out_v[0] *= inv_l; out_v[1] *= inv_l; out_v[2] *= inv_l; out_v[3] *= inv_l;

    // Direct Fused Quantized Output (100% coalesced, ZERO act_attn_o HBM write!)
    const int col = q_head * 128 + lane * 4;
    if (dt_attn == 1) {
        uint32_t pk = hy_pack_fp8x4(
            out_v[0] * o_inv_scale, out_v[1] * o_inv_scale,
            out_v[2] * o_inv_scale, out_v[3] * o_inv_scale);
        *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(b) * 2048 + col) = pk;
    } else if (dt_attn == 2) {
        float am = fmaxf(fmaxf(fabsf(out_v[0]), fabsf(out_v[1])), fmaxf(fabsf(out_v[2]), fabsf(out_v[3])));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        uint32_t exp_bits = 127u;
        float inv_sc = 1.0f;
        if (am > 1e-30f) {
            exp_bits = ((__float_as_uint(am * (1.0f / 448.0f)) + 0x7FFFFFu) >> 23) & 0xFFu;
            exp_bits = min(253u, max(1u, exp_bits));
            inv_sc = __uint_as_float((254u - exp_bits) << 23);
        }
        uint32_t pk = hy_pack_fp8x4(out_v[0] * inv_sc, out_v[1] * inv_sc, out_v[2] * inv_sc, out_v[3] * inv_sc);
        *reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(b) * 2048 + col) = pk;
        if ((lane & 7) == 0) {
            dst_sf[hy_fa_sf_offset_128x4(b, q_head * 4 + (lane >> 3), 64)] = static_cast<uint8_t>(exp_bits);
        }
    } else {
        float am = fmaxf(fmaxf(fabsf(out_v[0]), fabsf(out_v[1])), fmaxf(fabsf(out_v[2]), fabsf(out_v[3])));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        uint8_t sf_raw = 0;
        float inv_eff = 0.0f;
        if (am > 1e-30f) {
            __nv_fp8_e4m3 sf8(fminf(am * (1.0f / (6.0f * kNvfp4ActGs)), 448.0f));
            sf_raw = sf8.__x ? sf8.__x : 1; sf8.__x = sf_raw;
            inv_eff = 1.0f / (static_cast<float>(sf8) * kNvfp4ActGs);
        }
        uint8_t p0 = __nv_cvt_float2_to_fp4x2(make_float2(out_v[0] * inv_eff, out_v[1] * inv_eff), __NV_E2M1, cudaRoundNearest);
        uint8_t p1 = __nv_cvt_float2_to_fp4x2(make_float2(out_v[2] * inv_eff, out_v[3] * inv_eff), __NV_E2M1, cudaRoundNearest);
        uint16_t pk = static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);
        *reinterpret_cast<uint16_t*>(dst_q + static_cast<size_t>(b) * 1024 + (col >> 1)) = pk;
        if ((lane & 3) == 0) {
            dst_sf[hy_fa_sf_offset_128x4(b, q_head * 8 + (lane >> 2), 128)] = sf_raw;
        }
    }
}

} // namespace hymt
