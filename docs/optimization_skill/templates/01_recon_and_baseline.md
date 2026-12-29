> [← 返回主状态机](../SKILL.md) | [所属阶段：Phase 0 侦察与基线锁死](../workflows/phase0_recon_and_baseline.md)

# 模板 01：侦察建档与基线锁死（`opt_state/`）

在 Phase 0 结束前，Harness 必须在项目目录 `opt_state/` 下生成以下 4 份结构化文件（禁止口头估算后直接写优化核）。

---

## 1. `opt_state/hw_spec.json`（目标 GPU 实测物理铭牌）

```json
{
  "gpu_name": "NVIDIA GeForce RTX 5090",
  "compute_capability": "sm_120a",
  "sm_count": 170,
  "vram_usable_gib": 31.36,
  "l2_cache_mib": 96,
  "l2_effective_mib": 64,
  "smem_max_per_sm_kb": 100,
  "regs_per_sm": 65536,
  "tdp_watts": 575,
  "tdp_throttled": true,
  "bw_sustained_gbps": 1580.0,
  "mma_sustained_tflops": {
    "bf16_fp32acc": 209.5,
    "fp8_pertensor_fp32acc": 690.0,
    "mxfp8_fp32acc": 785.0,
    "nvfp4_fp32acc": 1440.0
  },
  "ridge_point_flops_per_byte": {
    "bf16": 132.3,
    "fp8": 265.2,
    "mxfp8": 530.4,
    "nvfp4": 1060.8
  },
  "isa_caps": {
    "has_cp_async": true,
    "has_tma": true,
    "has_wgmma": false,
    "has_tcgen05": false,
    "has_mxf8_mma": true,
    "has_nvfp4_mma": true,
    "has_native_half2_atomic": true,
    "allow_l2_pinning": true
  },
  "required_nvcc_arch_flag": "-gencode=arch=compute_120a,code=sm_120a"
}
```

---

## 2. `opt_state/model_dag.md`（单层静态数据流与 HBM 字节账单）

```markdown
# Model Static DAG & Byte Ledger: <ModelName>

- Architecture Family: <Dense GQA | MoE | Hybrid GDN+FullAttn | ViT+LLM>
- Core Dims: L=<num_layers>, D=<hidden>, I=<ffn>, H_q=<hq>, H_kv=<hkv>, HD=<head_dim>, V=<vocab>
- Special Modules: <QK-Norm | Gated Attn | GDN Conv1d+State | Top-K MoE | Vision Merger>
- Dataset Length Profile (real samples): prompt P50/P95/max = <...>, out P50/P95/max = <...>, tight max_seq_len = <...>

## Single-Layer Operator DAG (Decode @ B=<target_B>, L_avg=<avg_seq>)

| # | Operator / Stage | Input Shape & Dtype | Output Shape & Dtype | FanOut | Ideal HBM R+W (MB/layer) | Bound Type | Fusion Candidate Edge? |
| :-: | :--- | :--- | :--- | :-: | :---: | :---: | :--- |
| 1 | Input RMSNorm | [B, D] bf16 | [B, D] bf16 | 1 | ... | Memory | YES -> fuse w/ prev residual + QKV quant |
| 2 | QKV(+Gate) GEMM | [B, D] fp8, W[N,D] | [B, N] bf16 | 1 | ... | Compute/Mem | Merge Q/K/V(+Gate) |
| 3 | QK-Norm + RoPE + KV Write | [B, N] bf16 | KV Page | 1 | ... | Memory | YES -> 4-in-1 Prep |
| ... | ... | ... | ... | ... | ... | ... | ... |

## Physical Roofline Floor (Full Model)
- Decode Ideal Minimum Bytes/Step @ B=<B>, L=<L>: Weights (<X> GB) + KV (<Y> GB) + State (<Z> GB) = <Total> GB
- Decode Pure BW Floor: <Total_GB> / <bw_sustained_gbps> = <t_decode_floor_ms> ms/step
- Prefill Ideal Floor @ T_chunk=<T>: max(FLOPs / Peak_TF, Bytes / BW) = <t_prefill_floor_ms> ms/chunk
```

---

## 3. `opt_state/vram_budget.md`（显存与并发天花板账本）

```markdown
# VRAM & Concurrency Ceiling

- Usable VRAM: <X> GiB
- Static Weights: <W> GiB (<precision breakdown>)
- ScratchArena + cuBLASLt Workspace + CUDA Graph Pool: <S> GiB
- Remaining KV / State Budget: <K> GiB

| KV / State Format | Bytes / Token / All Layers | Total Capacity (Tokens) | Safe max_batch @ L_avg=<L> (zero_preempt=false / true) |
| :--- | :---: | :---: | :---: |
| BF16 KV | ... | ... | ... |
| FP8 KV | ... | ... | ... |
| NVFP4 KV | ... | ... | ... |
```

---

## 4. `opt_state/baseline.json`（不可篡改的 `v0` 基准与黄金质量记录）

```json
{
  "version": "v0_baseline",
  "git_commit": "<hash>",
  "gpu_id": 7,
  "dataset": "<path_and_N>",
  "max_seq_len": 1280,
  "max_batch": 2048,
  "golden_ref": {
    "b1_prefill_cos_vs_hf": 0.99998,
    "b1_top1_match_rate": 1.0,
    "adversarial_n": 20,
    "quality_metric_name": "placeholder_retention",
    "quality_metric_value": 0.9991,
    "max_8gram_rep": 0.04,
    "avg_output_tokens": 197.0
  },
  "throughput_hot_steady": {
    "wall_sec": 0.0,
    "prefill_sec": 0.0,
    "prefill_batches": 0,
    "prefill_tps": 0.0,
    "decode_sec": 0.0,
    "decode_steps": 0,
    "decode_ms_per_step": 0.0,
    "decode_tps": 0.0,
    "avg_active_slots": 0.0,
    "fw_host_overhead_pct": 0.0,
    "total_wall_tps": 0.0,
    "req_per_sec": 0.0
  },
  "latency_live_http": {
    "c1_short_ttft_p50_ms": 0.0,
    "c1_long_ttft_p50_ms": 0.0,
    "c32_ttft_p50_ms": 0.0,
    "c64_ttft_p50_ms": 0.0
  },
  "power_clock_steady": {
    "avg_power_w": 0.0,
    "avg_sm_mhz": 0
  }
}
```
