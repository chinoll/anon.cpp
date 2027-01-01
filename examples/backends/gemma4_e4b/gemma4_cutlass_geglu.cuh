#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace gemma4 {

// Stage 6C / 6F-2: SM120 CUTLASS 4.x NVFP4 Fused gate_up + GEGLU + NVFP4 Quant + 128x4 Swizzle SF!
//   Requires w_gate_up_q / w_gate_up_sf quantized from 32-row interleaved BF16 weights:
//     [gate 0..31, up 0..31, gate 32..63, up 32..63, ...] (N_gemm = 2 * N_out).
//   Eliminates d_gu_ (13.4 GB x 2 L2/HBM traffic) and k_geglu_10240_to_quant completely!
//   Stage 6F-2 upgrades ALL M_aligned >= 256 && (M_aligned % 256 == 0) to Coop_256x128x128_Stat (AlongN, 0 ws!),
//   beating Stage 6C (128x128x256 / StreamK) at every M from 512 to 8192 with 100.0000% bit-exact parity!
void g4_cutlass_fused_gate_up_geglu_nvfp4(
    int device_id,
    int M_aligned,
    int valid_M,
    int N_out,
    int K,
    const uint8_t* dA_q,
    const uint8_t* dA_sf,
    const uint8_t* dB_q,
    const uint8_t* dB_sf,
    uint8_t* dOut_q,
    uint8_t* dOut_sf,
    float alpha,
    float out_act_gs,
    void* d_workspace,
    size_t ws_bytes,
    cudaStream_t stream
);

// Returns true if device_id has enough SMs (>= N/128) for deadlock-free 20-CTA group-cooperative fused down_proj.
bool g4_cutlass_can_fused_down_postnorm(int device_id, int N);

// Stage 6F-1: SM120 CUTLASS 4.x Coop_256x128x128_Stat Group-Cooperative Fused
//   down_proj + PostFFRMSNorm (FP32!) + ResidualAdd(d_res) -> NVFP4 (dOut_q, dOut_sf)!
//   Uses hardware SM90_TMA_STORE_2D (32x128 BF16 & 32x64 U8), cp.async.cg d_res prefetch,
//   and 20-CTA AlongN release/acquire reduction on pre-zeroed per-layer sync buffers.
//   Eliminates 40 MiB d_norm_ write/read + k_postnorm_res_2560_to_quant completely!
void g4_cutlass_fused_down_postnorm_res_nvfp4(
    int device_id,
    int M_aligned,
    int valid_M,
    int N,
    int K,
    const uint8_t* dA_q,
    const uint8_t* dA_sf,
    const uint8_t* dB_q,
    const uint8_t* dB_sf,
    __nv_bfloat16* d_res,
    const __nv_bfloat16* d_w_post,
    uint8_t* dOut_q,
    uint8_t* dOut_sf,
    float* d_row_ss,
    int32_t* d_group_done,
    float alpha,
    float eps,
    float out_act_gs,
    cudaStream_t stream
);

// Stage 6G-1: SM120 CUTLASS 4.x Coop_256x128x128_Stat 1-Barrier Group-Cooperative Fused
//   o_proj + PostAttnRMSNorm (FP32!) + ResidualAdd(d_res) + PreFF row_ss2 accumulation!
//   Eliminates 40 MiB d_norm_ write/read per layer (-3.36 GB/Prefill chunk at M=8192!)
//   with zero local stack bloat (9,728 B epilogue SMEM -> full 3 TMA stages!).
//   Followed by zero-sync k_prenorm_given_ss2_2560_to_quant.
void g4_cutlass_fused_oproj_postnorm_res_ss2(
    int device_id,
    int M_aligned,
    int valid_M,
    int N,
    int K,
    const uint8_t* dA_q,
    const uint8_t* dA_sf,
    const uint8_t* dB_q,
    const uint8_t* dB_sf,
    __nv_bfloat16* d_res,
    const __nv_bfloat16* d_w_post,
    float* d_row_ss1,
    float* d_row_ss2,
    int32_t* d_group_done,
    float alpha,
    float eps,
    cudaStream_t stream
);

} // namespace gemma4
