> [← 返回主状态机](../SKILL.md) | [上一阶段：Phase 0](phase0_recon_and_baseline.md) | [下一阶段：Phase 2 正交发散](phase2_diverge_and_prioritize.md)

# Phase 1：证据采集与硬指标路由（Profile & Hard Metric Routing）

> **入口条件**：Phase 0 已锁死基线，或上一轮优化刚完成 Commit / 回滚准备开启新一轮。  
> **核心纪律**：**严禁把几万行 raw profile 塞进上下文！** 使用下方固定压缩解析命令，只提取 **`< 40 行` 结构化关键指标** 填入 `opt_state/bottleneck_ledger.md`，再按硬路由表决定下一步。  
> **按需查阅知识库**：指标异常根因与 SASS 犯罪现场速查见 [`knowledge/general/profiling_sass_and_debug_ref.md`](../knowledge/general/profiling_sass_and_debug_ref.md)。

---

## Step 1.1：宏观时间账本 + `nsys` 压缩采集（1 分钟内定位主战场）

先从引擎日志拿到宏观时间拆解（`T_prefill_gpu`、`T_decode_gpu`、`T_host_fw`、`prefill_batches`、`avg_active_slots / max_batch`、`kv_preemptions`），再运行压缩版 `nsys` 摘要（限制输出 `< 25` 行）：

```bash
# 采集代表性短批次（避免生成数 GB 轨迹；务必覆盖热稳态 Prefill + Decode）
nsys profile \
  --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none --force-overwrite=true \
  -o /tmp/opt_round_r ./your_bench --limit 256

# 只吐出 Top-12 最耗时 GPU Kernel + Top-8 CUDA API + 显存拷贝摘要（<35 行！）
nsys stats --report cuda_gpu_kern_sum /tmp/opt_round_r.nsys-rep | head -n 20
nsys stats --report cuda_api_sum /tmp/opt_round_r.nsys-rep | head -n 12
nsys stats --report cuda_gpu_mem_time_sum /tmp/opt_round_r.nsys-rep | head -n 10
```

**立刻检查 3 个宏观红旗**：
1. 算 **GPU 空泡率**：`(wall_sec - sum_gpu_kern_sec) / wall_sec`（若 `> 10%` 立即记录！）；
2. 算 **Roofline 达成比**：对比 `opt_state/model_dag.md` 的理论下界，计算 Prefill 与 Decode 各自的 `Ratio = actual_ms / ideal_ms`；
3. 看 `cuda_gpu_kern_sum` 中 **GEMM 合计占比** 与 **小核（Norm/RoPE/Quant/SwiGLU/Copy/Memset）合计占比**。

---

## Step 1.2：对 Top-2 耗时核做快速微架构体检（`ptxas` + `cuobjdump` + 精简 `ncu`）

仅针对 `nsys` 排名第 1、第 2 的热点核（**绝不对全程序跑 `ncu`！**）：

```bash
# A. 2 秒查编译资源与 Spill（所有自研核必跑！）
cuobjdump --dump-resource-usage build/*.o build/*.so 2>/dev/null | grep -E "Function|REG:|STACK:|SMEM:" | head -n 30
cuobjdump --dump-sass build/*.o 2>/dev/null | awk '/Function :/{f=$0} /\b(LDL|STL)\b/{c[f]++} END{for(k in c) print c[k], k}'

# B. 30 秒单核核心 12 指标（跳过前 2 次冷调用，只采 2 次）
ncu --kernel-name regex:"<TOP1_KERNEL_REGEX>" --launch-skip 2 --launch-count 2 --csv \
  --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
  gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
  lts__t_sector_hit_rate.pct,\
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
  sm__warps_active.avg.pct_of_peak_sustained_active,\
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
  smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
  smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
  smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct \
  ./your_bench | tail -n 15
```

同步查看 `nvidia-smi dmon -s pucm -d 1 -c 8` 确认满载稳态下是否触碰 **TDP 功耗墙降频**。

---

## Step 1.3：算 Excess Bytes & 填写 `opt_state/bottleneck_ledger.md`

若热点在 Memory-Bound 阶段，必须用实测耗时反推**隐形多余搬运字节**：
$$\text{Bytes}_{\text{excess}} = \text{BW}_{\text{sustained}} \times t_{\text{actual}} - \text{Bytes}_{\text{ideal}}$$
并计算有效带宽利用率 $\text{BW}_{\text{eff}} / \text{BW}_{\text{sustained}}$。将全部压缩证据填入 [`opt_state/bottleneck_ledger.md`](../templates/02_hypothesis_and_ledger.md)。

---

## Step 1.4：停止条件与硬路由裁决

先检查**停止条件**：
- 若已达到用户的性能/延迟目标，**或** `Prefill / Decode` 均已逼近物理天花板且连续 **2 轮**最高剩余理论收益 `< 3%` → 停止优化循环，汇总 `opt_state/opt_ledger.md` 输出最终交付报告！

未达停止条件时，按 `SKILL.md` 第三节硬路由表**自上而下匹配第一条命中规则**，记入 `bottleneck_ledger.md`：
1. 发现任何越界/乱码/精度退化 → 立刻中断跳转 **[Phase 4 中断排障](phase4_gates_and_interrupts.md)**；
2. GPU 空泡 `> 10%` / `avg_active_slots / max_batch < 0.70` / `fw_overhead > 3%` / `kv_preemptions > 0` → 路由锁定 **Playbook C（管线与调度）**；
3. GEMM 合计耗时 `> 45%`（或算力打满 / 撞功耗墙降频） → 路由锁定 **Playbook B（GEMM 与精度）**；
4. 小核合计 `> 12%` / 有效带宽 `< 65%` / 发现 `Spill > 0` 或跨过寄存器占用率悬崖（按 `hw_spec.json` 的 `regs_per_sm` 跌档） → 路由锁定 **Playbook A（融合与访存）**；
5. 单核、空泡、并发均已健康但仍需倍增吞吐 → 路由锁定 **Phase 2（强制侧重维度 ① 算法/架构减算力）**。

> 填写完 `opt_state/bottleneck_ledger.md` → 立即进入 **[Phase 2：4 维正交发散与证伪排序](phase2_diverge_and_prioritize.md)**！
