> [← 返回主状态机](../SKILL.md) | [Phase 1](../workflows/phase1_profile_and_route.md) | [Phase 2](../workflows/phase2_diverge_and_prioritize.md)

# 模板 02：瓶颈账本、4 维正交假设卡与防死循环黑名单

Harness 每完成一轮 Profiling（Phase 1）、发散排序（Phase 2）与实验裁决（Phase 4），必须按以下格式更新 `opt_state/` 中的 4 份账本文件。

---

## 1. `opt_state/bottleneck_ledger.md`（每轮 Phase 1 刷新）

```markdown
# Bottleneck Ledger — Round <R> (Baseline: <commit>, Wall=<X>s)

## 1. Macro Time Split (Prefill vs Decode vs Host)
- Prefill GPU: <X>s (<P>%) | batches=<N> | Prefill TPS=<...> | Roofline Ratio = <actual / ideal>x
- Decode GPU : <Y>s (<D>%) | steps=<M> | avg_B=<B>/<maxB> (<fill>%) | ms/step=<...> | Roofline Ratio = <actual / ideal>x
- Host/FW/H2D: <Z>s (<H>%) | GPU Idle Gap (nsys)=<I>% | kv_preemptions=<0>
- Steady Power/Clock: <W>W @ <MHz> MHz

## 2. Top-5 GPU Kernels (from nsys cuda_gpu_kern_sum)
| Rank | Kernel Name | % Total GPU | Avg us | Calls | Bound Diagnosis (ncu/ptxas) | Regs / Spill / SMEM |
| :-: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | ... | ...% | ... | ... | Compute / Mem / Latency / Stall | ... |
| 2 | ... | ...% | ... | ... | ... | ... |

## 3. Hard Routing Decision
- Triggered Rule (SKILL.md Section 3): Rule #<k> -> Target Playbook: <Playbook A | B | C | Phase 2 Arch>
- Exhausted Axes (from dead_ends.md): [<none or axis list>]
```

---

## 2. `opt_state/hypothesis_queue.md`（每轮 Phase 2 产出 3–5 条正交假设）

> **硬约束**：每轮必须覆盖至少 **3 个不同正交维度**（`[Alg/Prec]`、`[GEMM/ISA]`、`[Fusion/Mem]`、`[Pipe/Sched]`），严禁把全部名额浪费在同一层或已被标为 `EXHAUSTED` 的方向！

```markdown
# Hypothesis Queue — Round <R> (Target Bottleneck: <Top-1 from ledger>)

### H<R>.1 [<Axis: Alg/Prec | GEMM/ISA | Fusion/Mem | Pipe/Sched>] <一句话改动名称>
- **Targeting**: <具体模块/核，当前占总耗时 X%>
- **Physical Mechanism**: <明确算出省掉多少 MB HBM 读写 / 多少 TFLOPS / 多少 us 空泡>
- **Theoretical Ceiling Gain**: 最多省 <Y> ms/step 或 <Z>% 端到端时间
- **10-Min Falsification Probe (证伪优先)**: <在写完整代码前，如何用最便宜的脚本/微基准在 10 分钟内证明它无效或精度崩?>
- **Risk & Blast Radius**: <Low | Med | High> — <精度风险 / 寄存器悬崖风险 / 边界风险>
- **Target Playbook**: <Playbook A | B | C>
- **Priority Score**: Ceiling=<Z>% | Cost=<1..5> | Decision: **[SELECTED TOP-1 | BACKLOG | PRUNED]**

### H<R>.2 [<Different Axis>] ...
### H<R>.3 [<Different Axis>] ...
```

---

## 3. `opt_state/opt_ledger.md`（全周期累计实验账本，只追加不删改）

```markdown
# Optimization Ledger (Cumulative History)

| Round | Hyp ID | Axis | Change Summary | Prefill TPS | Decode TPS | Wall Total TPS | C=1 TTFT | Quality / G3 | Verdict | Commit |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | v0 | — | Correct baseline | ... | ... | ... | ... | PASS | BASELINE | `abc123` |
| 1 | H1.1 | Pipe/Sched | Fix refill watermark + saturate loop | ... (+11%) | ... (+3%) | ... (+6%) | ... | PASS | **KEPT** | `def456` |
| 2 | H2.2 | Fusion/Mem | Separate QKV->FP8 head-major pre-kernel | ... (-10%) | ... | ... (-10%) | ... | PASS | **REVERTED** | — |
```

---

## 4. `opt_state/dead_ends.md`（失败归因与防死循环黑名单）

> **强制规则**：① 每次 `REVERTED` 必须立刻在此登记；② 进入 Phase 2 前必须先读本文件，**严禁重复尝试同类已证伪方案**；③ 同一 `(Target, Axis)` 连续出现 2 条失败/收益 `< 2%` 记录，立刻在顶部标为 `EXHAUSTED` 强制切层！

```markdown
# Dead Ends & Exhausted Directions

## Exhausted Axes (DO NOT RE-TRY until upstream bottleneck changes!)
- [ ] `<Target / Axis>` — Reason: ...

## Reverted Experiment Post-Mortems
### [Round <R> / H<R>.<k>] <改动名称> — REVERTED
- **Symptom**: <实测倒退了多少 ms / 哪项精度指标失败 / sanitizer 报了什么错>
- **Verified Root Cause (Tool Evidence)**: <贴出 ptxas regs/spill、SASS 指令、ncu 指标或二分精度层号>
- **Lesson for Future Rounds**: <一句话防复发红线>
```
