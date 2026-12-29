> [← 返回主状态机](../SKILL.md) | [所属阶段：Phase 4 硬门禁与中断排障](../workflows/phase4_gates_and_interrupts.md)

# 模板 03：落码前 Critic 自检表与 G1–G4 硬门禁验收单

> **铁律**：Harness **禁止口头宣称“应该没问题/已经通过”**。任何实质性改动（新 CUDA Kernel、量化降精、调度逻辑改动）落码前必须过 **Part A Critic 自检**；合入前必须把实跑命令输出完整填入 **Part B G1–G4 验收单**。

---

## Part A：Pre-Code Critic 四问自检（落码前必填）

```markdown
# Pre-Code Critic Check — <Hyp ID: Hx.y>

1. **[ISA 合法性]** 本改动使用的 PTX/CUDA 指令是否全部在 `opt_state/hw_spec.json` 的 `isa_caps` 中为 `true`？
   - Checked: <列出新增指令及目标 -arch 标志> -> [PASS / BLOCK]
2. **[指标纯净性]** 验收脚本是否严格分离 Prefill TPS、Decode TPS 与 Wall TPS？样本数是否满足 `N >= 2 * max_batch` 且热稳态连续满载 >= 5s？
   - Checked: <列出测速命令与样本数> -> [PASS / BLOCK]
3. **[边界完备性]** 是否已考虑 `L=1, page-1, page, page+1`、奇数 `M=17, 51, 137`、CUDA Graph Padding 槽位 `kv_pid=-1 + dummy_page`、以及多流同步？
   - Checked: <列出边界处理方式> -> [PASS / BLOCK]
4. **[收益代价与防重复]** 理论收益上限是否 > 5%（或 > 3% 且低复杂度）？是否核对过 `opt_state/dead_ends.md` 确认未重复已证伪路线？
   - Checked: <ceiling=X%, dead_ends=clear> -> [PASS / BLOCK]
```

---

## Part B：Phase 4 — G1–G4 不可绕过硬门禁验收单（合入前必填）

```markdown
# Merge Gate Report — Round <R> / <Hyp ID>

## G1: 底层安全与编译资源（0 容忍）
- `ptxas -v` / `cuobjdump --dump-resource-usage`:
  - Kernel `<name>`: `regs=<N>`, `smem=<B> B`, `stack=<0> B`, `spill_stores=<0> B`, `spill_loads=<0> B`, `CTAs/SM=<K>`
- `cuobjdump -sass` Spill 扫描 (`LDL/STL` count in main loop): `0`
- `compute-sanitizer`（必喂奇数尺寸 `M=17,51,137`, `L=15,16,17`）:
  - `memcheck`: `0 errors`
  - `racecheck`: `0 hazards`
  - `initcheck`: `0 errors`
  - `synccheck`: `0 errors`
- `B=1` & 奇数批数值一致性 vs Reference: `cosine_sim = <0.9999+>`, `top1_match = <100%>`
- **G1 Verdict**: **[PASS / FAIL]**

## G2: 独占卡满槽热稳态纯净测速
- GPU 独占检查 (`nvidia-smi` 无其他进程): CONFIRMED
- 测试规模: `N = <>= 2*maxB>`, `avg_active_slots = <B_avg> / <maxB> (<pct>%)`
- 热稳态功耗/主频 (`nvidia-smi dmon`): `<W> W @ <MHz> MHz`
- A/B 对照（Baseline -> Candidate）:
  - `Prefill TPS`: `<old> -> <new> (<delta>%)`
  - `Decode TPS` : `<old> -> <new> (<delta>%)` (`ms/step: <old> -> <new>`)
  - `Wall Total TPS`: `<old> -> <new> (<delta>%)` (`cap/s: <old> -> <new>`)
  - `FW/Host Overhead`: `<old>% -> <new>%`
  - `Live C=1 TTFT P50`: `<old> ms -> <new> ms`
- **G2 Verdict**: **[PASS (Net Gain) / FAIL (No Gain or Regressed)]**

## G3: 多样本对抗质检（N >= 20，严防早吐 EOS 伪提速）
- `total_output_tokens` 变化: `<old> -> <new> (<delta>%, 正常应在 ±2% 内)`
- 核心业务质量指标（如占位符保留率 / OCR 准确 / 计数）: `<old> -> <new>`
- 8-gram 最大复读率 `MaxRep`: `<val> (< 0.25)`
- 抽检 Sample[0] / Sample[1] 人工/脚本可读性确认: `OK`
- **G3 Verdict**: **[PASS / FAIL]**

## G4: 最终裁决（Commit 或无条件回滚）
- Decision: **[MERGE & UPDATE BASELINE | REVERT & LOG TO dead_ends.md]**
- Git Commit / Rollback Note: `<hash or dead_end ref>`
```
