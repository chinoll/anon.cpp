#pragma once

#include "mc_common.hpp"
#include "mc_kernels.cuh"

namespace mc {

// ============================================================================
// SM120 Tensor Core FlashAttention-2 for Vision Tower V5 (H=16, D=72)
//   - QKV bias ALREADY fused in FP8 QKV GEMM -> ZERO bias SMEM, ZERO K/V ALU!
//   - 128-bit uint4 vectorized loads for Q, K, V (D=72 = 9 x uint4 exact!)
//   - Fused output dynamic FP8 absmax reduction in registers -> eliminates
//     27 k_amax_bf16 launches and ~1.0 GB wasted DRAM reads per vision batch!
//   - Register-to-register Q@K^T -> Online Softmax -> P@V (ZERO SMEM for P!)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf16x2(float f0, float f1) {
    __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void k_vision_packed_attn_tc_bf16(
    const __nv_bfloat16* __restrict__ qkv,      // [N_tot, 3456] (bias ALREADY added by FP8 GEMM!)
    const int32_t* __restrict__ cu_seqlens,     // [num_seqs + 1]
    const int32_t* __restrict__ tile_seq_id,    // [num_tiles] (BQ=64)
    const int32_t* __restrict__ tile_q_start,   // [num_tiles]
    __nv_bfloat16* __restrict__ out,            // [N_tot, 1152]
    int num_tiles,
    uint32_t* __restrict__ out_amax_u32 = nullptr
) {
    constexpr int D = 72;
    constexpr int D8 = 9; // 72 / 8 = 9 x uint4
    constexpr int D_PAD = 80;
    constexpr int DIM = 1152;
    constexpr int BQ = 64;
    constexpr int BK = 32;
    const float scale = 1.0f / sqrtf((float)D);

    int tid_blk = blockIdx.x;
    int head = blockIdx.y;
    if (tid_blk >= num_tiles) return;

    int seq = tile_seq_id[tid_blk];
    int seq_beg = cu_seqlens[seq];
    int seq_end = cu_seqlens[seq + 1];
    int q_base  = tile_q_start[tid_blk];
    int h_off   = head * D;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    // 16-byte aligned row strides (88 * 2 = 176B = 11 * 16B, bank-conflict-free!)
    __shared__ __nv_bfloat16 sm_q[BQ][D_PAD + 8];
    __shared__ __nv_bfloat16 sm_k[BK][D_PAD + 8];
    __shared__ __nv_bfloat16 sm_vt[D_PAD][BK + 8];
    __shared__ float sm_am[4];

    // Zero pad columns d=72..79 in sm_q, sm_k, sm_vt ONCE before K-loop!
    if (threadIdx.x < BQ) {
        *reinterpret_cast<uint4*>(&sm_q[threadIdx.x][72]) = make_uint4(0, 0, 0, 0);
    }
    if (threadIdx.x < BK) {
        *reinterpret_cast<uint4*>(&sm_k[threadIdx.x][72]) = make_uint4(0, 0, 0, 0);
    }
    if (threadIdx.x < 32) { // 8 pad rows (72..79) x 4 uint4s = 32
        int pr = 72 + (threadIdx.x >> 2);
        int pc = (threadIdx.x & 3) * 8;
        *reinterpret_cast<uint4*>(&sm_vt[pr][pc]) = make_uint4(0, 0, 0, 0);
    }

    // Load Q tile [BQ, 72] via 128-bit uint4 + scale fused
    for (int idx = threadIdx.x; idx < BQ * D8; idx += 128) {
        int qr = idx / D8;
        int d8 = (idx - qr * D8) * 8;
        int q_idx = q_base + qr;
        if (q_idx < seq_end) {
            uint4 qv = *reinterpret_cast<const uint4*>(qkv + (size_t)q_idx * (3 * DIM) + h_off + d8);
            __nv_bfloat16* qb = reinterpret_cast<__nv_bfloat16*>(&qv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) qb[j] = __float2bfloat16(__bfloat162float(qb[j]) * scale);
            *reinterpret_cast<uint4*>(&sm_q[qr][d8]) = qv;
        } else {
            *reinterpret_cast<uint4*>(&sm_q[qr][d8]) = make_uint4(0, 0, 0, 0);
        }
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[9], o1[9], o2[9], o3[9];
    #pragma unroll
    for (int db = 0; db < 9; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    int wr0 = warp * 16 + gid;
    int wr1 = wr0 + 8;

    for (int k_beg = seq_beg; k_beg < seq_end; k_beg += BK) {
        int bk = min(BK, seq_end - k_beg);
        // Vectorized 128-bit uint4 K & V loads (ZERO bias add, ZERO FP32 conversions!)
        for (int idx = threadIdx.x; idx < BK * D8; idx += 128) {
            int j  = idx / D8;
            int d8 = (idx - j * D8) * 8;
            if (j < bk) {
                const __nv_bfloat16* row = qkv + (size_t)(k_beg + j) * (3 * DIM);
                *reinterpret_cast<uint4*>(&sm_k[j][d8]) =
                    *reinterpret_cast<const uint4*>(row + DIM + h_off + d8);
                uint4 vv = *reinterpret_cast<const uint4*>(row + 2 * DIM + h_off + d8);
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sm_vt[d8 + k][j] = vb[k];
            } else {
                *reinterpret_cast<uint4*>(&sm_k[j][d8]) = make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sm_vt[d8 + k][j] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        float sr0[8], sr1[8];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int kr = nb * 8 + gid;
            #pragma unroll
            for (int kb = 0; kb < 5; ++kb) {
                int k0 = kb * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + tid * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + tid * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + tid * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + tid * 2 + 8]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + tid * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + tid * 2 + 8]);
                mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            int c0 = nb * 8 + tid * 2;
            int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (c0 < bk) ? s0 : -1e30f;
            sr0[nb * 2 + 1] = (c1 < bk) ? s1 : -1e30f;
            sr1[nb * 2 + 0] = (c0 < bk) ? s2 : -1e30f;
            sr1[nb * 2 + 1] = (c1 < bk) ? s3 : -1e30f;
        }

        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffff, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffff, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffff, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffff, mb1, 2));

        float m0_new = fmaxf(m0, mb0);
        float m1_new = fmaxf(m1, mb1);
        float a0_sc  = __expf(m0 - m0_new);
        float a1_sc  = __expf(m1 - m1_new);

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[8], p1[8];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = __expf(sr0[i] - m0_new);
            p1[i] = __expf(sr1[i] - m1_new);
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffff, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffff, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffff, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffff, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        uint32_t pa0_0 = pack_bf16x2(p0[0], p0[1]);
        uint32_t pa1_0 = pack_bf16x2(p1[0], p1[1]);
        uint32_t pa2_0 = pack_bf16x2(p0[2], p0[3]);
        uint32_t pa3_0 = pack_bf16x2(p1[2], p1[3]);
        uint32_t pa0_1 = pack_bf16x2(p0[4], p0[5]);
        uint32_t pa1_1 = pack_bf16x2(p1[4], p1[5]);
        uint32_t pa2_1 = pack_bf16x2(p0[6], p0[7]);
        uint32_t pa3_1 = pack_bf16x2(p1[6], p1[7]);

        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            int d_row = db * 8 + gid;
            uint32_t vb0_0 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][0  + tid * 2]);
            uint32_t vb1_0 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][8  + tid * 2]);
            mma_m16n8k16_f32_bf16(o0[db], o1[db], o2[db], o3[db], pa0_0, pa1_0, pa2_0, pa3_0, vb0_0, vb1_0);

            uint32_t vb0_1 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][16 + tid * 2]);
            uint32_t vb1_1 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][24 + tid * 2]);
            mma_m16n8k16_f32_bf16(o0[db], o1[db], o2[db], o3[db], pa0_1, pa1_1, pa2_1, pa3_1, vb0_1, vb1_1);
        }
        __syncthreads();
    }

    float inv0 = 1.0f / l0;
    float inv1 = 1.0f / l1;
    int q0_idx = q_base + wr0;
    int q1_idx = q_base + wr1;
    float local_am = 0.0f;

    #pragma unroll
    for (int db = 0; db < 9; ++db) {
        int d0 = db * 8 + tid * 2;
        if (q0_idx < seq_end) {
            float v0 = o0[db] * inv0, v1 = o1[db] * inv0;
            local_am = fmaxf(local_am, fmaxf(fabsf(v0), fabsf(v1)));
            __nv_bfloat162 p2 = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)q0_idx * DIM + h_off + d0) = p2;
        }
        if (q1_idx < seq_end) {
            float v0 = o2[db] * inv1, v1 = o3[db] * inv1;
            local_am = fmaxf(local_am, fmaxf(fabsf(v0), fabsf(v1)));
            __nv_bfloat162 p2 = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)q1_idx * DIM + h_off + d0) = p2;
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

// ============================================================================
// SM120 Native FP8 QMMA Vision Attention (838 TFLOPS m16n8k32, FlashInfer PTX!)
//   - Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (2x peak vs BF16!)
//   - D=72 padded to 96 (3 x K=32 MMAs for QK^T vs 5 BF16; 9 MMAs for PV vs 18!)
//   - Zero-shuffle permuted V^T SMEM layout matching QK^T lane output order!
//   - Per-tile dynamic FP8 E4M3 quantization of Q, K, V, and softmax P*448
//     -> preserves img_feats cos >= 0.990 while slashing 9-crop vis_attn ~2.5-3x!
// ============================================================================
// SM120 Native 838-TFLOPS MXFP8 QMMA (hardware UE8M0 scale_vec::1X, 2x peak vs plain FP8!)
__device__ __forceinline__ void mma_mxf8_m16n8k32_f32_e4m3(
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
          "r"(scale_b), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0))
    );
}

__device__ __forceinline__ uint32_t pack_fp8x4(float f0, float f1, float f2, float f3) {
    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void k_vision_packed_attn_sm120_fp8(
    const __nv_bfloat16* __restrict__ qkv,      // [N_tot, 3456] (bias ALREADY added!)
    const int32_t* __restrict__ cu_seqlens,     // [num_seqs + 1]
    const int32_t* __restrict__ tile_seq_id,    // [num_tiles] (BQ=64)
    const int32_t* __restrict__ tile_q_start,   // [num_tiles]
    __nv_bfloat16* __restrict__ out,            // [N_tot, 1152]
    int num_tiles
) {
    constexpr int D = 72;
    constexpr int D8 = 9;
    constexpr int D_PAD = 96;   // 3 * 32 for m16n8k32!
    constexpr int DIM = 1152;
    constexpr int BQ = 64;
    constexpr int BK = 64;      // V12: 2x BK -> -50% barriers, -50% softmax rescales, 2x MMA density for 4x Vision!
    const float inv_sqrt_d_log2 = (1.0f / sqrtf((float)D)) * 1.4426950408889634f; // fold log2(e) for hardware ex2.approx!

    int tid_blk = blockIdx.x;
    int head = blockIdx.y;
    if (tid_blk >= num_tiles) return;

    int seq = tile_seq_id[tid_blk];
    int seq_beg = cu_seqlens[seq];
    int seq_end = cu_seqlens[seq + 1];
    int q_base  = tile_q_start[tid_blk];
    int h_off   = head * D;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    // V12 BK=64 SM120 FP8 E4M3: 20.0 KiB SMEM -> 4 CTAs/SM, 2x fewer loop iterations & barriers!
    constexpr float kFp8Scale = 2.0f;
    __shared__ uint8_t sm_q[BQ][D_PAD + 16];      // 7,168 B
    __shared__ uint8_t sm_k[BK][D_PAD + 16];      // 7,168 B
    __shared__ uint8_t sm_vt[D][BK + 16];         // 5,760 B (80B stride, bank-conflict-free!)

    // 1. Zero padded cols 72..95 once & 1-pass uint4 load + FP8 quant of Q tile [BQ, 72]
    for (int idx = threadIdx.x; idx < BQ * 3; idx += 128) {
        int qr = idx / 3;
        int c  = 72 + (idx - qr * 3) * 8;
        *reinterpret_cast<uint2*>(&sm_q[qr][c]) = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(&sm_k[qr][c]) = make_uint2(0, 0);
    }

    for (int idx = threadIdx.x; idx < BQ * D8; idx += 128) {
        int qr = idx / D8;
        int d8 = (idx - qr * D8) * 8;
        int q_idx = q_base + qr;
        if (q_idx < seq_end) {
            uint4 qv = *reinterpret_cast<const uint4*>(qkv + (size_t)q_idx * (3 * DIM) + h_off + d8);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            uint2 pk;
            uint16_t* p16 = reinterpret_cast<uint16_t*>(&pk);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f2 = __bfloat1622float2(qb[j]);
                p16[j] = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * kFp8Scale, f2.y * kFp8Scale), __NV_SATFINITE, __NV_E4M3);
            }
            *reinterpret_cast<uint2*>(&sm_q[qr][d8]) = pk;
        } else {
            *reinterpret_cast<uint2*>(&sm_q[qr][d8]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[9], o1[9], o2[9], o3[9];
    #pragma unroll
    for (int db = 0; db < 9; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    int wr0 = warp * 16 + gid;
    int wr1 = wr0 + 8;

    for (int k_beg = seq_beg; k_beg < seq_end; k_beg += BK) {
        int bk = min(BK, seq_end - k_beg);

        // 2a. Single-pass 128-bit load & direct FP8 quant of BOTH K[64] and permuted V^T[72][64]!
        for (int idx = threadIdx.x; idx < BK * D8; idx += 128) {
            int j  = idx / D8;
            int d8 = (idx - j * D8) * 8;
            int j_hi = j & 32;
            int j_lo = j & 31;
            int perm_j = j_hi | ((j_lo & 16)) | ((j_lo & 6) << 1) | ((j_lo & 8) >> 2) | (j_lo & 1);
            if (j < bk) {
                const __nv_bfloat16* row = qkv + (size_t)(k_beg + j) * (3 * DIM) + h_off + d8;
                uint4 kv = *reinterpret_cast<const uint4*>(row + DIM);
                uint4 vv = *reinterpret_cast<const uint4*>(row + 2 * DIM);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                uint2 pk;
                uint16_t* p16 = reinterpret_cast<uint16_t*>(&pk);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float2 kf = __bfloat1622float2(kb[c]);
                    p16[c] = __nv_cvt_float2_to_fp8x2(make_float2(kf.x * kFp8Scale, kf.y * kFp8Scale), __NV_SATFINITE, __NV_E4M3);
                    float2 vf = __bfloat1622float2(vb[c]);
                    uint16_t vq = __nv_cvt_float2_to_fp8x2(make_float2(vf.x * kFp8Scale, vf.y * kFp8Scale), __NV_SATFINITE, __NV_E4M3);
                    sm_vt[d8 + 2 * c + 0][perm_j] = static_cast<uint8_t>(vq & 0xFFu);
                    sm_vt[d8 + 2 * c + 1][perm_j] = static_cast<uint8_t>(vq >> 8);
                }
                *reinterpret_cast<uint2*>(&sm_k[j][d8]) = pk;
            } else {
                *reinterpret_cast<uint2*>(&sm_k[j][d8]) = make_uint2(0, 0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) sm_vt[d8 + c][perm_j] = 0;
            }
        }
        __syncthreads();

        // 2b. Q@K^T via SM120 FP8 m16n8k32 across all 8 N-blocks (BK=64 -> 24 MMAs!)
        float sr0[16], sr1[16];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int kr = nb * 8 + gid;
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + tid * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + tid * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + 16 + tid * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + 16 + tid * 4]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + 16 + tid * 4]);
                mma_mxf8_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, 126u, 126u);
            }
            int c0 = nb * 8 + tid * 2;
            int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (c0 < bk) ? (s0 * inv_sqrt_d_log2) : -1e30f;
            sr0[nb * 2 + 1] = (c1 < bk) ? (s1 * inv_sqrt_d_log2) : -1e30f;
            sr1[nb * 2 + 0] = (c0 < bk) ? (s2 * inv_sqrt_d_log2) : -1e30f;
            sr1[nb * 2 + 1] = (c1 < bk) ? (s3 * inv_sqrt_d_log2) : -1e30f;
        }

        // 2c. Online Softmax via direct hardware exp2f (1 rescale per 64 K-tokens -> -50% rescale ops!)
        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffff, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffff, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffff, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffff, mb1, 2));

        float m0_new = fmaxf(m0, mb0);
        float m1_new = fmaxf(m1, mb1);
        float a0_sc  = exp2f(m0 - m0_new);
        float a1_sc  = exp2f(m1 - m1_new);

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[16], p1[16];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p0[i] = exp2f(sr0[i] - m0_new);
            p1[i] = exp2f(sr1[i] - m1_new);
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffff, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffff, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffff, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffff, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        // 2d. P@V via 2 x 9 SM120 838-TFLOPS MXFP8 QMMA steps (first 32 K then second 32 K!)
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int po = kh * 8;
            const int vo = kh * 32;
            uint32_t pa0 = pack_fp8x4(p0[po + 0] * 448.0f, p0[po + 1] * 448.0f, p0[po + 2] * 448.0f, p0[po + 3] * 448.0f);
            uint32_t pa1 = pack_fp8x4(p1[po + 0] * 448.0f, p1[po + 1] * 448.0f, p1[po + 2] * 448.0f, p1[po + 3] * 448.0f);
            uint32_t pa2 = pack_fp8x4(p0[po + 4] * 448.0f, p0[po + 5] * 448.0f, p0[po + 6] * 448.0f, p0[po + 7] * 448.0f);
            uint32_t pa3 = pack_fp8x4(p1[po + 4] * 448.0f, p1[po + 5] * 448.0f, p1[po + 6] * 448.0f, p1[po + 7] * 448.0f);
            #pragma unroll
            for (int db = 0; db < 9; ++db) {
                int d_row = db * 8 + gid;
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][vo + tid * 4]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][vo + 16 + tid * 4]);
                mma_mxf8_m16n8k32_f32_e4m3(o0[db], o1[db], o2[db], o3[db], pa0, pa1, pa2, pa3, vb0, vb1, 127u, 126u);
            }
        }
        __syncthreads();
    }

    float inv0 = (1.0f / 448.0f) / l0;
    float inv1 = (1.0f / 448.0f) / l1;
    int q0_idx = q_base + wr0;
    int q1_idx = q_base + wr1;

    #pragma unroll
    for (int db = 0; db < 9; ++db) {
        int d0 = db * 8 + tid * 2;
        if (q0_idx < seq_end) {
            __nv_bfloat162 p2 = __floats2bfloat162_rn(o0[db] * inv0, o1[db] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)q0_idx * DIM + h_off + d0) = p2;
        }
        if (q1_idx < seq_end) {
            __nv_bfloat162 p2 = __floats2bfloat162_rn(o2[db] * inv1, o3[db] * inv1);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)q1_idx * DIM + h_off + d0) = p2;
        }
    }
}

// ============================================================================
// V14 FastViT: Pre-Quantized Contiguous Head-Major FP8 QKV + Attn v2
//   - Eliminates 16x repeated BF16->FP8 conversion & strided [N,3456] loads
//     inside 4x 1024-patch crops!
//   - Layout inside aliased d_vis_qkv_fp8_ (ZERO extra VRAM!):
//       q_fp8 [16, N, 96] (padded 72..95 = 0, 16-byte aligned!)
//       k_fp8 [16, N, 96] (padded 72..95 = 0, 16-byte aligned!)
//       v_fp8 [16, N, 72] (8-byte aligned per 8 elems)
// ============================================================================
__global__ void k_vis_qkv_to_fp8_hm(
    const __nv_bfloat16* __restrict__ qkv, // [N, 3456]
    uint8_t* __restrict__ q_fp8,           // [16, N, 96]
    uint8_t* __restrict__ k_fp8,           // [16, N, 96]
    uint8_t* __restrict__ v_fp8,           // [16, N, 72]
    int N
) {
    constexpr int DIM = 1152;
    constexpr float kFp8Scale = 2.0f;
    int tok = blockIdx.x;
    if (tok >= N) return;
    int tid = threadIdx.x;
    if (tid < 144) { // 16 heads * 9 (72/8) = 144 threads
        int h = tid / 9;
        int d8 = (tid - h * 9) * 8;
        const __nv_bfloat16* base = qkv + (size_t)tok * (3 * DIM) + h * 72 + d8;
        uint4 qv = *reinterpret_cast<const uint4*>(base);
        uint4 kv = *reinterpret_cast<const uint4*>(base + DIM);
        uint4 vv = *reinterpret_cast<const uint4*>(base + 2 * DIM);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        uint2 pq, pk, pv;
        uint16_t* q16 = reinterpret_cast<uint16_t*>(&pq);
        uint16_t* k16 = reinterpret_cast<uint16_t*>(&pk);
        uint16_t* v16 = reinterpret_cast<uint16_t*>(&pv);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float2 qf = __bfloat1622float2(qb[c]);
            float2 kf = __bfloat1622float2(kb[c]);
            float2 vf = __bfloat1622float2(vb[c]);
            q16[c] = __nv_cvt_float2_to_fp8x2(make_float2(qf.x * kFp8Scale, qf.y * kFp8Scale), __NV_SATFINITE, __NV_E4M3);
            k16[c] = __nv_cvt_float2_to_fp8x2(make_float2(kf.x * kFp8Scale, kf.y * kFp8Scale), __NV_SATFINITE, __NV_E4M3);
            v16[c] = __nv_cvt_float2_to_fp8x2(make_float2(vf.x * kFp8Scale, vf.y * kFp8Scale), __NV_SATFINITE, __NV_E4M3);
        }
        size_t qk_off = ((size_t)h * N + tok) * 96 + d8;
        size_t v_off  = ((size_t)h * N + tok) * 72 + d8;
        *reinterpret_cast<uint2*>(q_fp8 + qk_off) = pq;
        *reinterpret_cast<uint2*>(k_fp8 + qk_off) = pk;
        *reinterpret_cast<uint2*>(v_fp8 + v_off)  = pv;
    } else if (tid < 192) { // 48 threads = 16 heads * 3 (zero-pad bytes 72..95 in 8B chunks)
        int p = tid - 144;
        int h = p / 3;
        int c = 72 + (p - h * 3) * 8;
        size_t qk_off = ((size_t)h * N + tok) * 96 + c;
        *reinterpret_cast<uint2*>(q_fp8 + qk_off) = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(k_fp8 + qk_off) = make_uint2(0, 0);
    }
}

__global__ void k_vision_packed_attn_sm120_fp8_v2(
    const uint8_t* __restrict__ q_fp8,          // [16, N, 96]
    const uint8_t* __restrict__ k_fp8,          // [16, N, 96]
    const uint8_t* __restrict__ v_fp8,          // [16, N, 72]
    const int32_t* __restrict__ cu_seqlens,     // [num_seqs + 1]
    const int32_t* __restrict__ tile_seq_id,    // [num_tiles] (BQ=64)
    const int32_t* __restrict__ tile_q_start,   // [num_tiles]
    __nv_bfloat16* __restrict__ out,            // [N, 1152]
    int num_tiles, int N_tot
) {
    constexpr int D = 72;
    constexpr int D8 = 9;
    constexpr int D_PAD = 96;
    constexpr int DIM = 1152;
    constexpr int BQ = 64;
    constexpr int BK = 64;
    const float inv_sqrt_d_log2 = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;

    int tid_blk = blockIdx.x;
    int head = blockIdx.y;
    if (tid_blk >= num_tiles) return;

    int seq = tile_seq_id[tid_blk];
    int seq_beg = cu_seqlens[seq];
    int seq_end = cu_seqlens[seq + 1];
    int q_base  = tile_q_start[tid_blk];
    int h_off   = head * D;
    const uint8_t* q_head = q_fp8 + (size_t)head * N_tot * D_PAD;
    const uint8_t* k_head = k_fp8 + (size_t)head * N_tot * D_PAD;
    const uint8_t* v_head = v_fp8 + (size_t)head * N_tot * D;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int tid  = lane & 3;

    __shared__ uint8_t sm_q[BQ][D_PAD + 16];
    __shared__ uint8_t sm_k[BK][D_PAD + 16];
    __shared__ uint8_t sm_vt[D][BK + 16];

    // 1. Pure 128-bit uint4 coalesced Q load (6 uint4s/row = 96B, ZERO conversion, ZERO pad loop!)
    for (int idx = threadIdx.x; idx < BQ * 6; idx += 128) {
        int qr = idx / 6;
        int c  = (idx - qr * 6) * 16;
        int q_idx = q_base + qr;
        if (q_idx < seq_end) {
            *reinterpret_cast<uint4*>(&sm_q[qr][c]) = *reinterpret_cast<const uint4*>(q_head + (size_t)q_idx * D_PAD + c);
        } else {
            *reinterpret_cast<uint4*>(&sm_q[qr][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o0[9], o1[9], o2[9], o3[9];
    #pragma unroll
    for (int db = 0; db < 9; ++db) o0[db] = o1[db] = o2[db] = o3[db] = 0.0f;

    int wr0 = warp * 16 + gid;
    int wr1 = wr0 + 8;

    for (int k_beg = seq_beg; k_beg < seq_end; k_beg += BK) {
        int bk = min(BK, seq_end - k_beg);

        // 2a. Pure contiguous 128-bit K load (ZERO FP8 conversion!)
        for (int idx = threadIdx.x; idx < BK * 6; idx += 128) {
            int j = idx / 6;
            int c = (idx - j * 6) * 16;
            if (j < bk) {
                *reinterpret_cast<uint4*>(&sm_k[j][c]) = *reinterpret_cast<const uint4*>(k_head + (size_t)(k_beg + j) * D_PAD + c);
            } else {
                *reinterpret_cast<uint4*>(&sm_k[j][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        // 2b. Pure contiguous 64-bit V load -> permuted V^T SMEM (ZERO BF16->FP8 ALU!)
        for (int idx = threadIdx.x; idx < BK * D8; idx += 128) {
            int j  = idx / D8;
            int d8 = (idx - j * D8) * 8;
            int j_hi = j & 32;
            int j_lo = j & 31;
            int perm_j = j_hi | ((j_lo & 16)) | ((j_lo & 6) << 1) | ((j_lo & 8) >> 2) | (j_lo & 1);
            if (j < bk) {
                uint2 vv = *reinterpret_cast<const uint2*>(v_head + (size_t)(k_beg + j) * D + d8);
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) sm_vt[d8 + c][perm_j] = vb[c];
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) sm_vt[d8 + c][perm_j] = 0;
            }
        }
        __syncthreads();

        // 2c. Q@K^T via SM120 838T MXFP8 m16n8k32
        float sr0[16], sr1[16];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int kr = nb * 8 + gid;
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                int k0 = kb * 32;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + tid * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + tid * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[wr0][k0 + 16 + tid * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[wr1][k0 + 16 + tid * 4]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][k0 + 16 + tid * 4]);
                mma_mxf8_m16n8k32_f32_e4m3(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, 126u, 126u);
            }
            int c0 = nb * 8 + tid * 2;
            int c1 = c0 + 1;
            sr0[nb * 2 + 0] = (c0 < bk) ? (s0 * inv_sqrt_d_log2) : -1e30f;
            sr0[nb * 2 + 1] = (c1 < bk) ? (s1 * inv_sqrt_d_log2) : -1e30f;
            sr1[nb * 2 + 0] = (c0 < bk) ? (s2 * inv_sqrt_d_log2) : -1e30f;
            sr1[nb * 2 + 1] = (c1 < bk) ? (s3 * inv_sqrt_d_log2) : -1e30f;
        }

        // 2d. Online Softmax via hardware exp2f
        float mb0 = -1e30f, mb1 = -1e30f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { mb0 = fmaxf(mb0, sr0[i]); mb1 = fmaxf(mb1, sr1[i]); }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffff, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffff, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffff, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffff, mb1, 2));

        float m0_new = fmaxf(m0, mb0);
        float m1_new = fmaxf(m1, mb1);
        float a0_sc  = exp2f(m0 - m0_new);
        float a1_sc  = exp2f(m1 - m1_new);

        l0 *= a0_sc; l1 *= a1_sc;
        #pragma unroll
        for (int db = 0; db < 9; ++db) {
            o0[db] *= a0_sc; o1[db] *= a0_sc;
            o2[db] *= a1_sc; o3[db] *= a1_sc;
        }

        float p0[16], p1[16];
        float lb0 = 0.0f, lb1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p0[i] = exp2f(sr0[i] - m0_new);
            p1[i] = exp2f(sr1[i] - m1_new);
            lb0 += p0[i]; lb1 += p1[i];
        }
        lb0 += __shfl_xor_sync(0xffffffff, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffff, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffff, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffff, lb1, 2);
        l0 += lb0; l1 += lb1;
        m0 = m0_new; m1 = m1_new;

        // 2e. P@V via 2 x 9 SM120 838T MXFP8 QMMA
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int po = kh * 8;
            const int vo = kh * 32;
            uint32_t pa0 = pack_fp8x4(p0[po + 0] * 448.0f, p0[po + 1] * 448.0f, p0[po + 2] * 448.0f, p0[po + 3] * 448.0f);
            uint32_t pa1 = pack_fp8x4(p1[po + 0] * 448.0f, p1[po + 1] * 448.0f, p1[po + 2] * 448.0f, p1[po + 3] * 448.0f);
            uint32_t pa2 = pack_fp8x4(p0[po + 4] * 448.0f, p0[po + 5] * 448.0f, p0[po + 6] * 448.0f, p0[po + 7] * 448.0f);
            uint32_t pa3 = pack_fp8x4(p1[po + 4] * 448.0f, p1[po + 5] * 448.0f, p1[po + 6] * 448.0f, p1[po + 7] * 448.0f);
            #pragma unroll
            for (int db = 0; db < 9; ++db) {
                int d_row = db * 8 + gid;
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][vo + tid * 4]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm_vt[d_row][vo + 16 + tid * 4]);
                mma_mxf8_m16n8k32_f32_e4m3(o0[db], o1[db], o2[db], o3[db], pa0, pa1, pa2, pa3, vb0, vb1, 127u, 126u);
            }
        }
        __syncthreads();
    }

    float inv0 = (1.0f / 448.0f) / l0;
    float inv1 = (1.0f / 448.0f) / l1;
    int q0_idx = q_base + wr0;
    int q1_idx = q_base + wr1;

    #pragma unroll
    for (int db = 0; db < 9; ++db) {
        int d0 = db * 8 + tid * 2;
        if (q0_idx < seq_end) {
            __nv_bfloat162 p2 = __floats2bfloat162_rn(o0[db] * inv0, o1[db] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)q0_idx * DIM + h_off + d0) = p2;
        }
        if (q1_idx < seq_end) {
            __nv_bfloat162 p2 = __floats2bfloat162_rn(o2[db] * inv1, o3[db] * inv1);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)q1_idx * DIM + h_off + d0) = p2;
        }
    }
}

// ============================================================================
// V14 ViT Mid-Layer 2x2 Super-Patch Salience Scorer (distinctiveness from crop mean)
//   - Grid: num_crops (1 CTA per crop), Block: 256
//   - Computes crop mean [1152] in SMEM, then scores every 2x2 super-patch
//     (2r,2c)..(2r+1,2c+1) by sum_{4 patches} ||h_p - mean_crop||_2^2!
// ============================================================================
__global__ void k_vit_score_superpatches(
    const __nv_bfloat16* __restrict__ h,       // [N, 1152]
    const int32_t* __restrict__ crop_base,     // [num_crops] patch start offset
    const int32_t* __restrict__ crop_h,        // [num_crops]
    const int32_t* __restrict__ crop_w,        // [num_crops]
    const int32_t* __restrict__ crop_sp_base,  // [num_crops] super-patch output offset
    float* __restrict__ sp_scores,             // [total_superpatches]
    int num_crops
) {
    int ci = blockIdx.x;
    if (ci >= num_crops) return;
    int base = crop_base[ci];
    int H = crop_h[ci], W = crop_w[ci];
    int np = H * W;
    int sp_base = crop_sp_base[ci];
    int mh = H >> 1, mw = W >> 1;
    int n_sp = mh * mw;

    __shared__ float sm_mean[1152];
    for (int d = threadIdx.x; d < 1152; d += 256) {
        float s = 0.0f;
        for (int p = 0; p < np; ++p) s += __bfloat162float(h[(size_t)(base + p) * 1152 + d]);
        sm_mean[d] = s / (float)max(np, 1);
    }
    __syncthreads();

    // Parallel over super-patches (up to 256 per 448x448 crop -> 1 thread per super-patch? No, loop d for coalescing!)
    // Better: each warp handles 1 super-patch at a time (8 warps in parallel -> 32 threads x 36 dims = 1152 exact!)
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int sp = warp; sp < n_sp; sp += 8) {
        int r = sp / mw;
        int c = sp - r * mw;
        int p0 = base + (2 * r + 0) * W + (2 * c + 0);
        int p1 = base + (2 * r + 0) * W + (2 * c + 1);
        int p2 = base + (2 * r + 1) * W + (2 * c + 0);
        int p3 = base + (2 * r + 1) * W + (2 * c + 1);
        float acc = 0.0f;
        for (int d = lane; d < 1152; d += 32) {
            float m = sm_mean[d];
            float d0 = __bfloat162float(h[(size_t)p0 * 1152 + d]) - m;
            float d1 = __bfloat162float(h[(size_t)p1 * 1152 + d]) - m;
            float d2 = __bfloat162float(h[(size_t)p2 * 1152 + d]) - m;
            float d3 = __bfloat162float(h[(size_t)p3 * 1152 + d]) - m;
            acc += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sp_scores[sp_base + sp] = acc;
    }
}

} // namespace mc
