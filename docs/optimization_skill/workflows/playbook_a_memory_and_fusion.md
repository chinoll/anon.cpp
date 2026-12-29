> [← 返回主状态机](../SKILL.md) | [上一阶段：Phase 2](phase2_diverge_and_prioritize.md) | [下一阶段：Phase 4 硬门禁](phase4_gates_and_interrupts.md)

# Playbook A：Memory-Bound / 融合与访存迭代子流程

> **入口触发条件**：Phase 1 命中“小核合计 `> 12%`”、“有效带宽 `< 65% BW_real`”、“`ptxas` 见 `Spill > 0` 或跨过寄存器占用率悬崖”，或 Phase 2 选中 `[Fusion/Mem]` 假设。  
> **按需查阅知识库**：
> - 融合工艺、SMEM/Bank/L2 与寄存器悬崖详解 → [`knowledge/general/fusion_memory_and_gemm_craft.md`](../knowledge/general/fusion_memory_and_gemm_craft.md)
> - 真实层融合与“合完反慢”翻车复盘 → [`knowledge/hardware/sm120_blackwell.md`](../knowledge/hardware/sm120_blackwell.md) · [`knowledge/layers/gdn_linear_attention.md`](../knowledge/layers/gdn_linear_attention.md) · [`knowledge/layers/attention_and_gated_attn.md`](../knowledge/layers/attention_and_gated_attn.md) · [`knowledge/layers/mlp_moe_and_norm_head.md`](../knowledge/layers/mlp_moe_and_norm_head.md)

---

## Step A.1：填 HBM 字节消去账 + 过三条反融合红线（动代码前 3 分钟）

1. **列前后字节账**：写清楚融合前每个子核的 `Read + Write MB` vs 融合后的 `Read + Write MB`，确认净省字节 $\Delta\text{Bytes} > 0$ 且理论省时 $\Delta t = \Delta\text{Bytes} / \text{BW}_{\text{sustained}}$ 值得做。
2. **排查隐形三类垃圾流量**（详见 [`general/fusion_memory_and_gemm_craft.md`](../knowledge/general/fusion_memory_and_gemm_craft.md)）：
   - 红旗 A：写完下一行即唯一消费的短命中间张量 → 必融合零落盘；
   - 红旗 B：同一张量连读 $\ge 2$ 次 → 改单读双吐 / 跨层尾部核 / Stride 原位直读；
   - 红旗 C：热路径出现 `D2D memcpy / memmove / split / transpose` → 改 Ring Buffer / Stride 直读 / Aliased `ScratchArena`。
3. **三条反融合红线预检（任一命中立刻放弃该融合！）**：
   - ① 合并后是否会把大带宽核顶过寄存器占用率悬崖（按 `hw_spec.json` 的 `regs_per_sm` 计算 CTA/SM 直接跌档，参见 [`layers/attention_and_gated_attn.md`](../knowledge/layers/attention_and_gated_attn.md) 中 `D=256` Prefill Epilogue 融合回退记录）？
   - ② 是否需要新增一次全张量跨步转置写回 HBM 来迎合下游布局？（参见 [`layers/attention_and_gated_attn.md`](../knowledge/layers/attention_and_gated_attn.md) 中 ViT 2-Pass 转置反慢 `+10.3%` 复盘！）
   - ③ 是否试图手写朴素核强行吞掉大尺寸规整 Dense GEMM？（大 GEMM 留给调优库，只融 Prologue/Epilogue！）

---

## Step A.2：选定映射模板并先跑独立微基准（证伪优先！）

**严禁直接把未验证的新核塞进 32 层整网盲测！** 先写/跑独立单算子 microbench（< 80 行）：
1. **按实测 GPU 探测分界 $M_{\text{cross}}$ 选模板**（**判别标准**：以 `hw_spec.json` 实测持续带宽、向量 FMA / Tensor Core 算力与小 M 微基准交叉点 `t_small_batch_gemv(M) < t_tc_gemm(M)` 为准——典型估算 $M_{\text{cross}} \approx \min\!\left(\left\lfloor\frac{\text{TFLOPS}_{\text{FP16\_vec}} \cdot \text{BytesPerWeight}}{2 \cdot \text{BW}_{\text{sustained}}}\right\rfloor,\; M_{\text{pad,TC}}\right)$，不同显卡与精度以实测为准；工艺细节见 [`general/fusion_memory_and_gemm_craft.md`](../knowledge/general/fusion_memory_and_gemm_craft.md)）：
   - **大 Batch ($M > M_{\text{cross}}$，算力 / TC 占优) 逐行归约/量化/Argmax** → **Row-per-Block**（128–256t，单遍 `uint4` 载入寄存器，Warp `__shfl_xor_sync` 归约 + 极小 SMEM，出口在线块量化 + 硬件 Swizzle Scale 直落位；大 GEMM 留给 Tensor Core 库）；
   - **大 Batch ($M > M_{\text{cross}}$) 2D Tile/Attn/MoE Epilogue** → **Tile-per-Block**（复用已失效的权重 SMEM 加 `+1/+4` Padding 或 XOR Swizzle 消 Bank Conflict，出口打包原生 `half2` 原子）；
   - **小 Batch ($M \le M_{\text{cross}}$，带宽与启动受限) 极低延迟专用路径（`*_small_batch_*`，详见 [`fusion_memory_and_gemm_craft.md §7`](../knowledge/general/fusion_memory_and_gemm_craft.md#7-小-batchm--m_cross极低延迟推理专用工艺与实测踩坑)）** →
     - 轻 Norm（`RMSNorm`）融进高占用率持久化 GEMV，SMEM 必做**动态 `amax` 缩放防 FP16 溢出**；
     - 重 SFU（`SiLU`）严禁跨数百 CTA 重复计算，改单 CTA 写 L1/L2 热缓冲 → 零 SMEM `Split-K` GEMV；
     - 低比特块缩放权重加载期建行主序线性 SF 副本（消灭 `128×4` swizzled SF 步进 `8×` 扇区放大）；
     - Decode Attention 必走 **Split-KV** 拉高 SM 利用率，`LM Head` 走零落盘单网格融合 Argmax；若单步启动次数 $> 100$ 且硬件栅栏占比 $> 25\%$，升级为**单次启动持久化 Megakernel**（配合 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 探测最大驻留 CTA 数 + 锁无关 `grid_barrier`）。
2. **微基准双验收**：
   - 精度：对 **奇数尺寸**（`M=17, 51, 137`、`L=15, 16, 17`）逐元素对比 FP32/原版输出，确认 `cos > 0.9999`；
   - 速度：实测新融合核耗时 `< 0.85 × sum(原分拆核耗时)` 且测出有效带宽占比 `BW_eff / BW_sustained`。

---

## Step A.3：2 秒 `ptxas` + SASS 强制体检（过不了不准进整网！）

```bash
nvcc -O3 -std=c++20 <required_nvcc_arch_flag> -lineinfo --ptxas-options=-v -c target.cu -o target.o
cuobjdump --dump-resource-usage target.o
cuobjdump --dump-sass -fun <kernel_name> target.o | grep -E "\b(LDL|STL|ATOMG\.CAS|LDG\.E\.32|STG\.E\.CS)\b" | head -n 20
```
- **硬要求**：`STACK == 0`、`spill == 0`、无内循环 `LDL/STL`、无 `ATOMG.CAS` 自旋、向量加载命中 `LDG.E.128 / LDGSTS.E.128`、SMEM 未挤掉目标 `CTAs/SM`、未踩破 `regs_per_sm` 悬崖。

---

## Step A.4：微基准未达预期时的「微架构发散分支树」

如果 Step A.2/A.3 测出来**不够快、或反慢**，**严禁瞎猜乱改 `blockDim`**，严格按以下分支树单步诊断（最多试 2 轮，仍无收益立刻回滚记入 `dead_ends.md`！）：

1. **见 `LDL/STL` 或 `STACK > 0`** → 查动态下标局部数组/`lut[16]`（改位操作/硬件转换或全展开）→ 查内循环子函数漏 `__forceinline__` → 把预载大数组改为流式标量临时变量 → 外层大 K-loop 加 `#pragma unroll 1`。
2. **见跨过寄存器占用率悬崖（按 `regs_per_sm` 跌档）** → 查冷分支（哪怕仅少量线程走！）是否拉高全 CTA 寄存器 → 缩窄中间活变量精度（如离线 FP16 权重 + `__hfma2`，参见 [`layers/gdn_linear_attention.md`](../knowledge/layers/gdn_linear_attention.md) 中 `--conv-fp8` `69-reg` 悬崖排雷）→ 合理用 `__launch_bounds__`（**必复查是否引入 Spill！**）。
3. **无 Spill 但有效带宽仍 `< 70%`** → 跑单核 `ncu` 查 Top-1 Stall：
   - `stall_long_scoreboard` 高 → 换 `uint4` 128-bit 向量化、提前在 Cycle-0 发射预取、或改 2-Stage `cp.async`；
   - `l1tex__data_bank_conflicts > 0` → SMEM 加 `+1/+4/+16` Padding 或 XOR Swizzle；
   - `stall_lg_throttle` 高 → 查是否有近距同地址 `LDG→STG`（间隔 `< 8` 指令，参见 [`hardware/sm120_blackwell.md`](../knowledge/hardware/sm120_blackwell.md) `7.2×` 停顿案例）或 1 字节散读 Scale；
   - 发现 32B 非整行写加了 `.cs` → **立即删掉 `.cs`**（参见 [`hardware/sm120_blackwell.md`](../knowledge/hardware/sm120_blackwell.md) `-17.7%` 写放大复盘）。
4. **总 CTA 数远小于 `sm_count`（波次吃不满）** → 拆时间维/K 维并行，把活跃 CTA 拉到 $\ge 2 \times \text{sm\_count}$。

---

## 退出条件

微基准净胜 + `ptxas/SASS` 全绿 → 接入端到端引擎 → 立刻跳转 **[Phase 4：G1–G4 硬门禁与裁决](phase4_gates_and_interrupts.md)**！
