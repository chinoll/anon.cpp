---
name: transformer-inference-optimization-workflow
description: High-density state-machine workflow and empirical GPU/CUDA knowledge base for building and optimizing custom Transformer inference backends (anon::IModelBackend .so plugins or general LLM engines).
---

# `anon.cpp` Transformer 推理构建与极限优化 Skill

面向 [`anon.cpp`](../../README.md) 自定义 `IModelBackend`（`.so`）与通用 LLM 推理引擎的多轮数据驱动调优工作流（覆盖 Dense MHA/GQA、异构头宽/KV 共享、PLE、稀疏 MoE、GDN/线性注意力、ViT+LLM 多模态）。

**按需加载（严禁一次全读）**：
- 状态机/门禁/排障 → [`workflows/loop_and_gates.md`](workflows/loop_and_gates.md)
- 执行 Playbook A/B/C → [`workflows/playbooks.md`](workflows/playbooks.md)
- 硬件架构与 SM120/PTX/SASS 实战 → [`knowledge/hardware_sm120_and_cross_arch.md`](knowledge/hardware_sm120_and_cross_arch.md)
- 模型层与融合/GEMM 工艺 → [`knowledge/layers_and_fusion_craft.md`](knowledge/layers_and_fusion_craft.md)
- Profile/SASS/排障速查 → [`knowledge/profiling_and_debug.md`](knowledge/profiling_and_debug.md)
- 环境探测脚本 → [`scripts/probe_env.py`](scripts/probe_env.py)

---

## 一、启动前必问：工作负载画像与大小 Batch 分轨路由

动工前先确认三要素：**并发形态**（`BS=1` 极低延迟 / 小并发 / 大并发离线或在线）、**真实序列分布**（`in/out` 分位数、是否多模态或共享前缀）、**核心 SLA**（`TTFT` / 单流 `Decode TPS` / 整卡 `req/s & tok/s`）。

小 Batch 与大 Batch 处于相反 Roofline 区间，**必须通过 `anon::IModelBackend::register_batch_pipelines()` / `CompositeBatchBackend` 分轨路由**，且用 `target_hardware()` 声明目标卡/CUDA/驱动硬约束。边界 $M_{\text{cross}}$ **严禁拍脑袋硬编码**，以 Phase 0 实测交叉点 `t_small_batch(M) < t_tc_gemm(M)` 为准（估算 $M_{\text{ridge,vec}} = \frac{\text{TF}_{\text{FP16\_vec}} \cdot \text{BytesPerWeight}}{2 \cdot \text{BW}_{\text{sustained}}}$）：

| 负载区间 | 核心瓶颈 | 最优算子与调度策略 | 严禁负优化 |
| :--- | :--- | :--- | :--- |
| **小 Batch ($M \le M_{\text{cross}}$)** | 显存带宽 + 启动/栅栏开销 + SM 占用率 | `*_small_batch_*` 专用路径：高占用率无波尾 GEMV、轻 RMSNorm 融合（动态 `amax` 缩放防 FP16 溢出）、行主序线性 SF 副本消 `8×` 扇区放大、Split-KV Decode Attn、零落盘融合 Argmax、硬件 `PDL`（或零栈溢出 Megakernel） | 大 M `cuBLASLt`（pad 浪费带宽）；每层拆 8–10 微核；仅开 `H_kv` 个 CTA 跑 Attn；跨数百 CTA 重复算重 SFU（如 SiLU） |
| **大 Batch ($M > M_{\text{cross}}$)** | Tensor Core 算力 + KV/State 容量 + TDP 功耗墙 + 调度空泡 | 独立/Epilogue 融合量化 → 满速低比特 MMA（`cuBLASLt`/CUTLASS 4.x）；低比特 KV/State 扩 `maxB`；Continuous Batching + 水位线回填 + 共享前缀 + 静态 Graph + `O(1)` 调度 | 把 Norm/SiLU 融进大 GEMM 读循环反复读激活；用向量 FMA 替 Tensor Core；不查 TDP 墙盲目降瓦压低 Occupancy |

---

## 二、状态机与硬指标路由（自上而下匹配首条命中规则）

```text
Phase 0 (probe_env -> 5m HW建档 -> transformers对齐V1 -> 锁baseline.json)
   │
   ▼
Phase 1 (<40行 nsys/ncu/ptxas/dmon 摘要 -> 更新 bottleneck_ledger.md)
   ├── 达标 或 连续2轮剩余理论收益 < 3% ──► 输出验收报告收官
   ├── 越界/NaN/乱码/sanitizer>0 ────────► Phase 4 Part B 中断二分排障
   ├── 空泡>10% | avgB/maxB<0.70 | FW>3% | preempt>0 ──► Playbook C (管线/调度/Host)
   ├── GEMM>45% | 算力满 | 撞TDP墙降频 ────────────────► Playbook B (GEMM/分层精度/J/TF)
   ├── 小核>12% | 带宽<65% | Spill>0 | 跨寄存器悬崖 ───► Playbook A (融合/SMEM/L2/寄存器)
   └── 单核>80–85%物理极限仍需倍增 ────────────────────► Phase 2 五层高维跃迁树
   │
   ▼ (Phase 2: 查 dead_ends -> ≥3维正交发散+10m证伪探针+Critic4问 -> 选唯一Top-1 -> Playbook A/B/C)
   ▼
Phase 4 (G1安全/0-Spill · G2独占热稳态 · G3多样本直读质检 · G4裁决)
   ├── 全绿且净胜 ──► git commit + 更新 baseline/opt_ledger ──► 回 Phase 1
   └── 任一失败/倒退 ──► 立即回滚 + 根因写 dead_ends.md ───────► 回 Phase 1
```

---

## 三、不可妥协的六条核心铁律

1. **先查环境再算下界**：Phase 0 必先跑 `python3 docs/optimization_skill/scripts/probe_env.py --model-dir <DIR>` 锁定 GPU PyTorch / 现成引擎（禁止盲用 CPU Python 或未查环境直接 `pip install`）。按 `actual_ms / ideal_ms` 定尺度：`>1.8×` 改精度/并发/大融合；`<1.2×` 抠微架构或跳往五层高维跃迁树。
2. **单变量 + 证伪优先 + 防死循环**：每轮只改 1 个变量；写完整代码前必先跑 ≤10 分钟探针（20–32 样本精度扫描 / 单核 microbench + `ptxas -v`）；候选假设须覆盖 ≥3 正交维度（`[Alg/Prec]`、`[GEMM/ISA]`、`[Fusion/Mem]`、`[Pipe/Sched]`），同一 `(Target, Axis)` 连续 2 轮收益 `< 2%` 或失败即标 `EXHAUSTED` 强制切维。
3. **纯净热稳态测速**：独占空闲 GPU，剥离 Warmup 后连续满载 `>= 5s`，`N >= 2 × max_batch` 100% 唯一真实分布样本（MoE 必 `--diverse`，防重复样本触发假缓存/假 L2 命中）；分列汇报 `Prefill TPS / Decode TPS / Wall TPS / FW% / TTFT / dmon W & MHz`；监控 `total_output_tokens`（±2% 内，防早吐 EOS 伪提速）。
4. **直接人工/脚本核验质量，拒绝重型慢裁判**：在 `N=20..120` Holdout 集上直接对比 BF16 Golden 导出差异项（颜色/数字/占位符/8-gram `MaxRep < 0.25`）并**直接肉眼审读最低 F1 / 差异样本**，不要为评几十条输出拉起 27B/12B 裁判模型浪费数分钟且易漏细节。
5. **零溢栈、资源红线与奇数边界清零**：所有热核强制 `0 B STACK / 0 spill`（CUTLASS Cooperative 核例外须实证 `<0.2%` 影响）、显式 `__launch_bounds__(T, minBlocks)`、跨架构复核寄存器天花板/Occupancy 悬崖与 `.cubin` I-Cache 体积（单核 `> 128 KiB` 告警）；`compute-sanitizer` 四件套必测奇数尺寸（`M=17,51,137`, `L=1,15,16,17`）与 CUDA Graph 全绿。
6. **诚实归因，不恋战**：手写核热稳态打不赢调优 `cuBLASLt`、或融合/降精出现哪怕 `+0.5 ms` 倒退或单条真幻觉，立即回滚并把工具级根因记入 `opt_state/dead_ends.md`。

---

## 四、`opt_state/` 轻量化状态契约（落盘即证，拒写空话）

在项目目录维护 6 个紧凑文件（无固定冗长模板，只写硬数据）：
- `hw_spec.json`：`gpu_name, compute_capability, sm_count, vram_usable_gib, l2_cache_mib, l2_effective_mib, smem_max_per_sm_kb, regs_per_sm, tdp_watts, tdp_throttled, bw_sustained_gbps, mma_sustained_tflops{}, ridge_point{}, isa_caps{}, required_nvcc_arch_flag, gpu_python_bin, detected_ref_engines`。
- `model_dag.md`：架构参数、真实长度分位数、单层算子字节账、Prefill/Decode 理论下界与各 KV/State 格式的 VRAM 并发上限表。
- `baseline.json`：`version, git_commit, dataset, max_seq_len, max_batch, golden_ref{b1_cos, top1, adv_metric, max_8gram_rep, avg_out_tok}, throughput_hot_steady{wall, prefill_tps, decode_tps, decode_ms, avg_B, fw_pct, req_s}, ttft_ms, dmon{w, mhz}`。
- `bottleneck_ledger.md`：每轮 Phase 1 刷新的 `<40` 行摘要（Prefill/Decode/Host 占比、Top-5 核及 `ptxas/ncu` 诊断、Excess Bytes、命中路由规则）。
- `opt_ledger.md`：只追加的全周期实验表（`Round | Hyp | Axis | Change | Prefill | Decode | Wall | Quality | Verdict | Commit`）。
- `dead_ends.md`：`EXHAUSTED` 维度列表 + 每次 `REVERTED` 的实测症状、工具级根因（`ptxas`/SASS/`ncu`/二分层号）与防复发红线。
