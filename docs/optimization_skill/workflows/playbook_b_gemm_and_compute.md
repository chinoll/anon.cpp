> [← 返回主状态机](../SKILL.md) | [上一阶段：Phase 2](phase2_diverge_and_prioritize.md) | [下一阶段：Phase 4 硬门禁](phase4_gates_and_interrupts.md)

# Playbook B：GEMM / Compute-Bound 与分层精度迭代子流程

> **入口触发条件**：Phase 1 命中“GEMM 占单步总耗时 `> 45%`”、“Prefill 算力打满或撞 TDP 功耗墙降频”，或 Phase 2 选中 `[GEMM/ISA]` / `[Alg/Prec]` 假设。  
> **核心铁律**：① **能靠厂商库 + 分层精度赢的，绝不盲目手写 GEMM！** ② **搜索必须设预算上限**（防止快模型陷入无限调参）；③ **绝不靠冷测单核 TFLOPS 裁决，必须热稳态（≥ 5s）+ 功耗/主频验真！**  
> **按需查阅知识库**：
> - 跨代 GPU 指令红线与 FP16 累加爆炸红线 → [`knowledge/hardware/cross_arch_recon_and_redlines.md`](../knowledge/hardware/cross_arch_recon_and_redlines.md)
> - **SM120 实测 `QMMA.SF` (`MXFP8/NVFP4`) 算力数据、`35B vs 1.8B` 真实取舍、`0x7F` Scale NaN 坑与 `128×4` Swizzle 公式** → [`knowledge/hardware/sm120_blackwell.md`](../knowledge/hardware/sm120_blackwell.md)
> - 手写 GEMM 8 条工艺与 `Dual-B` 降功耗涨频 → [`knowledge/general/fusion_memory_and_gemm_craft.md`](../knowledge/general/fusion_memory_and_gemm_craft.md)
> - Dense FFN 分层精度与 MoE 3 代演进真实记录（`99.07 → 7.97 ms`） → [`knowledge/layers/mlp_moe_and_norm_head.md`](../knowledge/layers/mlp_moe_and_norm_head.md)

---

## Step B.1：独立 GEMM Roofline 体检（先看离硅片真实峰值差多远）

1. 抽出当前耗时最高的真实 GEMM 形状 `(M_bucket, N, K)`，跑 30 秒独立微基准测出：
   - 当前实现 TFLOPS / 带宽达成率 vs `opt_state/hw_spec.json` 对应通道的真实峰值；
   - 同步运行 `cuobjdump -sass` 核查**是否误入了非最优 MMA 通道**（对照 `opt_state/hw_spec.json`、[`hardware/cross_arch_recon_and_redlines.md`](../knowledge/hardware/cross_arch_recon_and_redlines.md) 与目标架构知识库如 [`hardware/sm120_blackwell.md`](../knowledge/hardware/sm120_blackwell.md)）。
2. 检查厂商库 4 项压榨是否做满（未做满先做完再谈手写！）：
   - [ ] `cublasLtMatmulAlgoGetHeuristic(32..64)` 离线实测选冠军并固化 `CuBlasLtPlanCache`；
   - [ ] `MAX_WORKSPACE_BYTES >= 32–64 MiB`（解锁低 `M` Split-K！）；
   - [ ] `O-Proj` / `Down-Proj` 设 `beta = 1.0f` 吸收残差加；`LM Head` 切片压进 `hw_spec.json` 实测 `l2_effective_mib` 以内；
   - [ ] 动态 `M` 对齐预调优 128/256 桶表。

---

## Step B.2：低风险高收益分叉——32 样本逐层精度敏感度探针（升级更高速 MMA）

若当前处于高精度且 `hw_spec.json` 显示目标卡存在更高算力的原生 MMA 通道（如块缩放 FP8 / NVFP4 / INT8），**先做 10 分钟单因子精度探针，绝不一刀切全模型压低比特！**

1. 按普适敏感度阶梯（`Router/Norm/Embed > Projector > L0 & L_last > Attn QKV/O & GDN State >> 中段 FFN/MoE/ViT MLP`），写 30 行脚本只替换一个模块组，在 `N >= 20–32` 真实对抗样本上测业务指标（如占位符保留率 / OCR / 复读率）与 `cos`；
2. 画出“模块 vs 精度退化表”，锁定安全分层方案（例：`Hy-MT3` 的 `hybrid_safe`：`L1..L30 MLP` 走 NVFP4，首尾层/Attn/LM Head 留 FP8 → 零质量损失直接提速 `+33%`！）；
3. **硬红线**：任何 `K >= 2048` 的 MMA **严禁使用 FP16 累加器**（必爆 `65504` 吐乱码，必须用 `FP32` 累加！）。

---

## Step B.3：「库 vs 手写」硬门槛决策

- **若压榨后的 `cuBLASLt`（配合 Step B.2 最优精度）在热稳态下已达到硅片对应通道峰值的 `>= 75%`（或带宽 `>= 80%`）**：**立刻停止折腾手写 GEMM！** 直接把改动送去 Phase 4 验收并切往其他瓶颈层！
- **只有明确命中以下 4 类之一，才准进入 Step B.4 手写 / CUTLASS 定制**：
  1. **稀疏 MoE 分组 GEMM**：需 `plan_tiles` 单次大 Grid Launch + Pass 1 `SwiGLU+Quant` Epilogue + Pass 2 死 SMEM 合并 `half2` 原子 + 高 B `TILE_M=64`；
  2. **功耗墙受限的多输出同输入复用（`Dual-B`）**：连续满载已顶死 TDP 降频，需 CTA 内单读 `A` 喂两列 `B` 降 `J/TF` 换主频；
  3. **超瘦 `M <= 16` GEMV**：厂商库仍填不满 SM，需细粒度 Split-K 吃满 `> 90%` 带宽；
  4. **厂商库不支持的融合 Epilogue**：如 GEMM 出口寄存器直出硬件 Swizzle 块缩放量化，或 Swap-AB 整页原生 Tensor Core Attention。

---

## Step B.4：受约束 3 轴剪枝自动搜索协议（硬预算上限：单 Shape ≤ 24 组！）

**禁止盲搜上百组配置！** 先跑物理剪枝过滤器把非法/高尾亏配置 0 秒淘汰，只留波次效率最高的前 6–8 组进入实测：

```python
def prune_gemm_configs(M, N, K, sm_count, smem_max, elem_bytes_a, elem_bytes_b, candidates):
    valid = []
    for BM, BN, BK, stages, wm, wn, cta_per_sm in candidates:
        smem_bytes = stages * (BM * BK * elem_bytes_a + BN * BK * elem_bytes_b) + 4096
        if smem_bytes > smem_max // cta_per_sm:
            continue
        acc_regs = ((BM // wm) // 16) * ((BN // wn) // 8) * 4
        if acc_regs + 48 > 255:
            continue
        total_ctas = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
        waves = (total_ctas + sm_count * cta_per_sm - 1) // (sm_count * cta_per_sm)
        wave_eff = total_ctas / (waves * sm_count * cta_per_sm)
        valid.append((wave_eff, (BM, BN, BK, stages, wm, wn, cta_per_sm)))
    return sorted(valid, key=lambda x: -x[0])[:8]
```

**按 3 轴坐标逐级收敛（总实测 ≤ 15–24 组）**：
- **轴 1（Tile 形状 `BM × BN × BK`）**：固定 `stages=2` 测剪枝后的 4–6 组（瘦矩阵 `M <= 64` 紧贴 `BM` 并开 `Split-K ∈ {2,4,8,16}`；大矩阵放大大 Tile 关 `Split-K`），只留 **Top-2**；
- **轴 2（流水 `stages ∈ {2,3,4}` × `Warps ∈ {4,8}`）**：同步查 `ptxas -v`，**凡 `spill > 0` 或跨 Occupancy 悬崖直接淘汰**，留 **Top-1**；
- **轴 3（L2 与尾波：`GROUP_M/N ∈ {4,8}`、`Serpentine`、`Tail-Split`）**：微调 L2 复用与波次填平；
- **三级数值对齐（手写必过）**：① 单原子 MMA 尺寸（`16×8×64` 或 `16×8×32`）逐元素验寄存器映射 → ② 多 Warp 多 K-Tile → ③ 奇数尺寸 `M=17, 51, 137` + `memcheck/racecheck` 0 错。
- **热稳态终裁**：用真实非零高斯/模型数据连续满载 **≥ 5 秒** + 功耗/主频监控对比“调优后厂商库 + 外部融合”。**赢不了库立刻回滚换回库并写入 `dead_ends.md`，绝不恋战！**

---

## Step B.5：TDP 功耗墙受限时的 `J/TF`（每 TFLOP 焦耳能耗）通用优化协议

现代高算力 GPU（消费级旗舰与数据中心大卡同理）在跑真实非零激活时，矩阵乘与访存通路的**比特翻转动态功耗**往往比全 `0` 冷测高出 `2.5×–3.5×`，直接撞上 TDP 功耗墙迫使核心大幅降频。此步骤**完全独立于具体显卡型号与模型架构**：

1. **前置生效门禁（防无效折腾！）**：
   - 先核对 `opt_state/hw_spec.json` 与当前算子热稳态监控：**仅当该重核稳态功耗 `>= 0.95 × TDP` 且核心主频较顶频发生实质压降（`> 100 MHz`）时，才执行本节降 `J/TF` 优化！**
   - **反面红线**：若某算子稳态功耗 `< TDP`、主频已跑满上限，即便省下瓦数也换不回 `1 MHz` 提频（墙钟收益必为 `0 ms`），此时**严禁为了降功耗而牺牲 Occupancy 或强塞复杂逻辑**！
2. **双态分离验证法（Lock-Clock → Unlock-TDP）**：
   - **锁频定性**：先用锁频命令（如 `nvidia-smi -lgc <clk>,<clk>`）消除 DVFS 波动，在完全同频下测出精确的 `ΔW` 与 `Δ(J/TF)`；
   - **解锁验真**：恢复默认 TDP 功耗墙跑 `>= 5s` 热稳态（首尾夹逼基线防热漂移），确认省下的瓦数真实转化为了更高的稳态主频与更短的墙钟耗时。
3. **跨 GPU / 跨模型通用的 4 把降 `J/TF` 手术刀**：
   - **① 单读 `A` 双路复用（`Dual-B` 双投影 & 单矩阵相邻列 `Dual-N` + 大小侧翻转）**：凡共享同一输入的多分支投影（如 `Gate+Up`、`Q+K/Gate`）或单张大矩阵（只要 `N >= 2 × BN`），均可在单 CTA 内只加载 1 次 `A` Tile 并在寄存器中复用给两列 `B` Tile，将 `A` 侧全局/SMEM 加载翻转能耗砍半；若两操作数总字节悬殊，可**翻转 `A/B` 角色**让体积更大的张量走 2× 复用侧（注：通常止步于 `Dual`，盲目扩到 `Tri` 极易挤爆寄存器/Stage 反慢）；
   - **② CTA 光栅轴向适配本卡 `l2_effective_mib`（`GROUP_M ↔ GROUP_N`）+ 2D 蛇形折返（`Serpentine`）**：分别核算 `GROUP_M` 与 `GROUP_N` 下单组 CTA 的总活跃工作集 $\text{WS}$，选择满足 $\text{WS} < \text{l2\_effective\_mib}$ 的轴向并加 ~10 行蛇形折返扫描，防止每组重复击穿 L2 引发高功耗 DRAM 翻转；
   - **③ 尾波切分（`Tail-Split`）匹配本卡 `sm_count`**：当 `total_tiles % sm_count` 落在低效小余数区时，仅对末尾余数波沿 K 维切分填满全卡 SM；
   - **④ 清零内循环冗余类型转换**：在进入 K-loop 前对齐目标 MMA 原生输入格式，并用本卡支持的硬件双路打包转换指令替代内循环标量 ALU 转换。

---

## 退出条件

冠军配置（库调优 / 分层精度 / 净胜库的手写核）已接入端到端 → 立刻跳转 **[Phase 4：G1–G4 硬门禁与裁决](phase4_gates_and_interrupts.md)**！
