> [← 返回主状态机](../SKILL.md) | [模板：03_gate_and_critic_report.md](../templates/03_gate_and_critic_report.md) | [下一轮：返回 Phase 1](phase1_profile_and_route.md)

# Phase 4：G1–G4 硬门禁裁决与故障中断处理器（Gates & Interrupt Handler）

> **双模式职责**：
> - **正常模式（Phase 4 验收）**：每完成一个单变量 Playbook 实验，强制过 **G1–G4 四道不可绕过门禁**，填入 [`templates/03_gate_and_critic_report.md`](../templates/03_gate_and_critic_report.md) 并落盘 Commit 或无条件回滚 + 写入 `dead_ends.md`。
> - **中断模式（Interrupt Handler）**：在任何阶段遇到**越界崩溃、数值错误/乱码、或端到端倒退/伪提速**，立即挂起主优化循环，按 Part B 三大故障二分树定位并清零！  
> **按需查阅知识库**：6 大边界排雷表与 Top-6 数值陷阱详解 → [`knowledge/general/profiling_sass_and_debug_ref.md`](../knowledge/general/profiling_sass_and_debug_ref.md)。

---

## Part A：Phase 4 — 四道不可绕过的硬验收门禁（Merge Redlines）

Harness 必须**实跑命令并粘贴原始输出**到验收单（任何 1 项为 `FAIL`，禁止合入）：

| 门禁 | 硬验收标准 | 必跑命令 / 校验项 |
| :---: | :--- | :--- |
| **G1：底层安全与资源** | 内循环 **`0 B STACK / 0 spill`**；未意外踩破 Occupancy 悬崖；`compute-sanitizer` 四件套在**奇数尺寸**（`M=17,51,137`, `L=15,16,17`）下 **0 errors / 0 hazards**；`B=1` 与多并发 `cos > 0.9999` | `nvcc --ptxas-options=-v`、`cuobjdump -sass \| grep -E "LDL\|STL"`、`compute-sanitizer --tool memcheck/racecheck/initcheck/synccheck` |
| **G2：满槽热稳态纯净测速** | 独占空闲 GPU；连续满载 ≥ 5s 热稳态；**`N >= 2 × max_batch`** 且 `avg_active_slots >= 0.98 × max_batch`（MoE 强制 `--diverse`）；**分列汇报纯 Prefill TPS / 纯 Decode TPS / Wall TPS / FW 开销 / Live TTFT**，且净胜当前 `baseline.json` | 完整压测 + `nvidia-smi dmon -s pucm -d 1` 核验功耗与主频 |
| **G3：多样本对抗质检** | `N >= 20` 对抗压力集（密集小字 OCR、暗光、计数、占位符保留率、极短输入）全绿；8-gram `MaxRep < 0.25`；**`total_output_tokens` 变化在 ±2% 内（严防早吐 EOS 伪提速！）** | 自动化质量脚本 + 抽检 `Sample[0..1]` 文本 |
| **G4：裁决与账本沉淀** | **G1–G3 全绿且净胜** → `git commit` + 刷新 `opt_state/baseline.json` + 追加 `opt_state/opt_ledger.md`；**任意失败或慢于基线（哪怕 +0.5 ms）** → **立刻 `git checkout` 回滚** + 写明工具级根因到 `opt_state/dead_ends.md`！ | 检查同一 `(Target, Axis)` 是否连续 2 次收益 `< 2%` 或失败 → 若是，标为 **`EXHAUSTED`**！ |

> 完成 G4 落盘后 → **无条件回到 [Phase 1：重新采集 Profile](phase1_profile_and_route.md)**（因为旧瓶颈解决后，新瓶颈已经漂移！）。

---

## Part B：故障中断处理器（Interrupt Handler — 三大故障机械二分法）

### 中断 1：样本边界与崩溃/越界（Boundary & Crash）
1. 立即喂最小奇数复现用例（`B=1, 3`, `L=1, 15, 16, 17`, `M=17, 51`）跑 `compute-sanitizer --tool memcheck,racecheck,initcheck,synccheck`（Host 端段错误/堆破坏用 `-fsanitize=address,undefined` 并确认 `Makefile` 开了 `-MMD -MP`）；
2. 逐条核对 [`general/profiling_sass_and_debug_ref.md`](../knowledge/general/profiling_sass_and_debug_ref.md) 的 **6 大边界排雷表**（跨页 `((L-1)%page)+1`、Graph `dummy_page` 与 `kv_pid=-1`、多模态 RGB3/剪枝元数据、共享前缀 `step_mu_`、UTF-8 与全角 Special Token、`RTLD_NODELETE`）。

### 中断 2：数值不正确 / 乱码 / 精度退化（五步二分锁定法）
**严禁对着满屏乱码猜原因！** 10 分钟内按以下 5 步钉死到具体 1 行代码：
- **Step 0（核对 Tokenizer）**：逐元素比对 C++ `prompt_ids` vs HF `tokenizer.encode()`，要求 **0 差异**（核对全角 Special Token 与 `eos_token_ids`）。
- **Step 1（退回 `B=1` 朴素 Prefill）**：关 CUDA Graph / Prefix / 双流，比对 `golden_ref`：
  - `B=1` Prefill 对但 `B > 1` 错 → 查 `qo_indptr / gather_rows` / Padding / SMEM 跨样本串扰；
  - `B=1` Prefill 对但 Decode 第 2 步起错 → 查 `pos_id / kv_pid / kv_poff`、`last_page_len`、GDN Ring 交接、Decode Attention `causal = false`；
  - `B=1` Prefill 第 1 步就错 → 进 Step 2！
- **Step 2（逐层二分）**：对比 Layer `0 / L/2 / L-1 / final_norm` 出口 `(cos, max_abs_err)`，锁定首个分叉层 `k`。
- **Step 3（层内逐算子打点）**：按 `in_ln → QKV → QK-Norm/RoPE → KV Write → Attn/GDN → O-Proj → Post-LN → MLP/MoE → Residual` 钉死单个算子，并核对 [`general/profiling_sass_and_debug_ref.md`](../knowledge/general/profiling_sass_and_debug_ref.md) **Top-6 数值陷阱**（大 K FP16 累加溢出、Scale 方向/Swizzle 错位、非法 `0xFF/0x7F` Scale、GDN 状态错位、归约未用 FP32）。
- **Step 4（软退化单因子回退）**：多样本对抗集退化时，逐模块/逐层二分切回高精度定位敏感层。

### 中断 3：速度不达标或“合完反慢”（五步决策树）
1. **查伪提速/假退化**：确认没混算 TTFT 与 Decode、没漏 `cudaStreamSynchronize`、没早吐 EOS、GPU 独占无干扰；
2. **查 `T_host_fw > 3%`** → 立刻转 [`Playbook C`](playbook_c_pipeline_and_serving.md)；
3. **查 `avg_B << max_batch`** → 查 KV/State 显存瓶颈、`kv_preemptions` 与尾波缩桶；
4. **单步 `ms/step` 慢于 Roofline** → 对新核跑 `ptxas -v` + `cuobjdump -sass` + `ncu` 查 Spill / 寄存器占用率悬崖 / 选错 MMA 通道 / Bank Conflict / 写放大（对照 `knowledge/hardware/` 与 `knowledge/layers/` 中的真实慢核复盘！）；
5. **微基准猛但满载反慢** → 盯 `nvidia-smi dmon` 排查 **TDP 功耗墙降频**（冷测欺骗！）。

> 若为当前实验引入的新故障且 2 轮微修未清零 → **果断回滚，记录根因至 `opt_state/dead_ends.md`，返回 [Phase 1](phase1_profile_and_route.md) 切其他方向！**
