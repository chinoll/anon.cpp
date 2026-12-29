---
name: transformer-inference-optimization-workflow
description: State-machine workflow and on-demand knowledge base for building and iteratively optimizing custom open-source Transformer inference backends (anon::IModelBackend .so plugins).
---

# Transformer 推理后端构建与调优 Workflow Skill

面向 [`anon.cpp`](../../README.md) 的自定义 `IModelBackend`（`.so`）构建与多轮性能迭代工作流，覆盖开源 Transformer 推理架构（Dense MHA/GQA、稀疏 MoE、GDN/线性注意力混合架构、ViT+LLM 多模态）。

- **按需加载原则**：`workflows/` 只加载当前所处阶段的一篇；`templates/` 规定落盘到 `opt_state/` 的状态契约；`knowledge/` 仅在步骤或具体症状命中时按节检索，**禁止一次性全读**。

---

## 一、启动前必问：工作负载画像与大小 Batch 分轨优化

开始任何架构选型或算子优化前，**必须先向用户确认目标工作负载**（勿在未明确负载时默认按大 BS 或 BS=1 一刀切）：

- **并发 / Batch 形态**：单请求极低延迟（`BS=1`）、小并发、还是高吞吐离线/在线大并发？
- **序列与分布特征**：真实输入/输出长度分布、是否多模态（图像分辨率/切片数）、是否有共享前缀？
- **核心优化指标**：首字延迟 `TTFT` / 单流 `Decode TPS` / 端到端 `E2E`，还是整卡吞吐 `req/s` & `total tok/s`？

**小 Batch 与大 Batch 处于完全相反的 Roofline 区间，必须分开设计与路由**。二者边界 $M_{\text{cross}}$ **严禁拍脑袋硬编码，必须以 Phase 0 实际 GPU 探测（`hw_spec.json` 的持续带宽、Tensor Core / 向量 FMA 算力与 `cuBLASLt` pad 粒度）及实测微基准交叉点 `t_small_batch(M) < t_tc_gemm(M)` 为准**（估算参考：$M_{\text{ridge,vec}} = \frac{\text{TFLOPS}_{\text{FP16\_vec}} \times \text{BytesPerWeight}}{2 \times \text{BW}_{\text{sustained}}}$）：

| 负载区间（按实测 $M_{\text{cross}}$ 划分） | 核心瓶颈 | 最优算子与调度策略 | 禁忌 / 负优化 |
| :--- | :--- | :--- | :--- |
| **小 Batch ($M \le M_{\text{cross}}$)** | **显存带宽 + Kernel 启动/栅栏开销 + SM 占用率** | 专用 `*_small_batch_*` 融合/持久化路径：全网持久化 Megakernel 或高占用率无波尾 GEMV、轻 `RMSNorm` 融合（动态 `amax` 缩放到 FP16 防溢出）、线性 SF 缓存消 `8×` 扇区放大、Split-KV 并行 Decode Attn、零落盘融合 Argmax | 套用大 M `cuBLASLt`（pad 浪费带宽）；每层拆 8～10 个微核导致硬件栅栏开销占 40%+；仅开 `num_kv_heads` 个 CTA 跑 Attention 闲置绝大多数 SM |
| **大 Batch ($M > M_{\text{cross}}$)** | **Tensor Core 算力 + KV 显存容量 + 功耗墙 + 调度空泡** | 独立 `Fused RMSNorm/SiLU + 量化` → `cuBLASLt / CUTLASS` Tensor Core；低比特 KV 压状态扩 `maxB`；Continuous Batching + 水位线回填 + 异步预处理消除宿主空泡 | 把 `RMSNorm/SiLU` 融进 GEMM CTA（会把激活重复读几十倍反亏带宽）；用向量 FMA GEMV 替代 Tensor Core |

---

## 二、工作流状态机与指标路由

```mermaid
flowchart TD
    P0["Phase 0: 硬件建档 & 对照 transformers 快速搭通 V1 后端\n(直觉级简单优化尽力即可 -> 锁死 baseline.json)"] --> P1
    P1["Phase 1: 采集 <40 行 nsys/ncu/ptxas 摘要\n更新 bottleneck_ledger.md"] --> DONE{"已达目标 或\n连续 2 轮余量 < 3%?"}
    DONE -- "是" --> END["输出验收报告收官"]
    DONE -- "否" --> P2["Phase 2: 查 dead_ends -> 4 维正交发散\n10min 证伪探针 + Pre-Code Critic -> 选唯一 Top-1"]
    P2 --> ROUTE{"按 Phase 1 硬指标路由"}
    ROUTE -- "空泡>10% / 槽未满 / Host>3%" --> PC["Playbook C: 管线 · cbatch · 尾波 · Host"]
    ROUTE -- "GEMM>45% / 算力或功耗墙" --> PB["Playbook B: GEMM · 分层精度 · J/TF"]
    ROUTE -- "小核>12% / 带宽<65% / Spill" --> PA["Playbook A: 算子融合 · SMEM/L2 · 寄存器"]
    ROUTE -- "单核>80%极限仍需倍增" --> ESC["Phase 2 §2.5: 五层高维跃迁树\n(压状态扩maxB / 剪枝 / 跨流重叠 / 负载整形)"]
    PA & PB & PC & ESC --> P4["Phase 4: G1-G4 硬门禁裁决"]
    P4 -- "通过且净胜" --> KEEP["Git Commit + 刷新 baseline.json"] --> P1
    P4 -- "崩盘/乱码/倒退" --> INT["二分排障或立即回滚 -> 记入 dead_ends.md"] --> P1
```

### 硬指标路由优先级（自上而下匹配首条命中规则）

| 优先级 | Phase 1 实测触发信号 | 跳转目标 |
| :---: | :--- | :--- |
| **1** | 尚无 `hw_spec.json` / `golden_ref` / `baseline.json` | [`workflows/phase0_recon_and_baseline.md`](workflows/phase0_recon_and_baseline.md) |
| **2** | 越界崩溃、NaN/乱码、精度退化或 `sanitizer > 0` | [`workflows/phase4_gates_and_interrupts.md`](workflows/phase4_gates_and_interrupts.md) *(Part B 中断排障)* |
| **3** | `nsys` 空泡 `> 10%`、`avg_slots/maxB < 0.70`、`fw_overhead > 3%` 或 `preemptions > 0` | [`workflows/playbook_c_pipeline_and_serving.md`](workflows/playbook_c_pipeline_and_serving.md) |
| **4** | 单步 GEMM `> 45%`、算力打满或撞 TDP 功耗墙降频 | [`workflows/playbook_b_gemm_and_compute.md`](workflows/playbook_b_gemm_and_compute.md) |
| **5** | 小核合计 `> 12%`、有效带宽 `< 65%`、`Spill > 0` 或跨寄存器悬崖 | [`workflows/playbook_a_memory_and_fusion.md`](workflows/playbook_a_memory_and_fusion.md) |
| **6** | 单核 `> 80%` 极限、空泡 `< 5%`、满槽 `> 95%` 仍未达目标 | [`workflows/phase2_diverge_and_prioritize.md`](workflows/phase2_diverge_and_prioritize.md) *(§Step 2.5 高维跃迁)* |

---

## 三、核心执行约束

1. **先算下界再定幅度**：实测 / 理论下界 `> 1.8×` 做跨层/精度/并发改动；`< 1.3×` 只抠微架构或跳往高维跃迁树。
2. **正交发散与防死循环**：候选假设须覆盖至少 3 个维度（`[Alg/Prec]`、`[GEMM/ISA]`、`[Fusion/Mem]`、`[Pipe/Sched]`）；同一维度连续 2 轮净收益 `< 2%` 标为 `EXHAUSTED` 并强制切维。
3. **单变量 + 证伪优先**：每轮只改一个变量，先跑 10 分钟低成本探针（32 样本精度扫描 / 单核 microbench）并过 [`03_gate_and_critic_report.md`](templates/03_gate_and_critic_report.md) 自检。
4. **纯净真实分布测速**：独占 GPU、热稳态 `>= 5s`、`N >= 2 × max_batch` 无重复真实分布样本（热身严格隔离），分列汇报 Prefill / Decode / 端到端 / TTFT，校验输出长度与质量防早吐 EOS。

---

## 四、模板与按需知识库索引

- **状态模板（`templates/`）**：[`01_recon_and_baseline.md`](templates/01_recon_and_baseline.md)（Phase 0） · [`02_hypothesis_and_ledger.md`](templates/02_hypothesis_and_ledger.md)（Phase 1–2） · [`03_gate_and_critic_report.md`](templates/03_gate_and_critic_report.md)（Phase 2 Critic & Phase 4 门禁）
- **按需知识库（`knowledge/` — 仅在命中对应时机时查阅）**：
  - [`knowledge/hardware/cross_arch_recon_and_redlines.md`](knowledge/hardware/cross_arch_recon_and_redlines.md)：Phase 0 新卡建档或核对跨代 GPU 指令边界时
  - [`knowledge/hardware/sm120_blackwell.md`](knowledge/hardware/sm120_blackwell.md)：目标 GPU 为 `SM120`（Blackwell）时
  - [`knowledge/layers/gdn_linear_attention.md`](knowledge/layers/gdn_linear_attention.md)：模型含 `GDN / 线性注意力` 层时
  - [`knowledge/layers/attention_and_gated_attn.md`](knowledge/layers/attention_and_gated_attn.md)：优化 `MHA / GQA / Gated Attention` 或多模态剪枝时
  - [`knowledge/layers/mlp_moe_and_norm_head.md`](knowledge/layers/mlp_moe_and_norm_head.md)：优化 `FFN / MoE / Norm / LM Head` 时
  - [`knowledge/general/fusion_memory_and_gemm_craft.md`](knowledge/general/fusion_memory_and_gemm_craft.md)：执行 Playbook A/B 编写融合核或定制 GEMM 时
  - [`knowledge/general/profiling_sass_and_debug_ref.md`](knowledge/general/profiling_sass_and_debug_ref.md)：解读异常 Profile / SASS 或进入中断排障时
