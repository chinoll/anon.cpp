> [← 返回主路由](../SKILL.md) | [Playbooks A/B/C](playbooks.md) | [硬件/SM120](../knowledge/hardware_sm120_and_cross_arch.md) | [排障参考](../knowledge/profiling_and_debug.md)

# 核心工作流：Phase 0 建档 → Phase 1 采样 → Phase 2 发散 → Phase 4 门禁与中断排障

---

## Phase 0：快速侦察与对照 `transformers` 搭通 V1 后端

### 0A. 环境、硬件与架构真源（≤ 15 min）
1. **一键环境探测（必先执行）**：
   ```bash
   python3 docs/optimization_skill/scripts/probe_env.py --model-dir <MODEL_DIR> [--json]
   ```
   记录 `recommended_python` 与已有参考引擎至 `opt_state/hw_spec.json`。仅当 `has_gpu_pytorch: false` 时用脚本输出的国内镜像命令装隔离环境并重跑确认 `GPU-OK`。
2. **5 分钟实测硬件建档 → `hw_spec.json`**：按 [`hardware_sm120_and_cross_arch.md §2`](../knowledge/hardware_sm120_and_cross_arch.md) 实测 `BW_sustained`、各精度冷/热稳态 TFLOPS、2 秒全 `0` vs 高斯 `tdp_throttled` 探针、原生 `half2` 原子、真实 `l2_effective_mib` 与小/大 Batch 交叉点 $M_{\text{cross}}$。
3. **读齐 4 份模型真源 → `model_dag.md`**：
   - `config.json` + `safetensors` header + `tokenizer.json`/`chat_template.jinja` + **`modeling_*.py` 源码**；
   - **必核非标准细节**：Embed 缩放是否为 `bf16(sqrt(D))`（注意 BF16 截断与 FP32 常数差异）、RMSNorm 是否有 `+1` 偏移或无缩放权重（`with_scale=False`）、Attention `scale` 是否为 `1.0`、RoPE 是否为 `proportional` 部分旋转、是否存在跨层 KV 共享或 PLE 残差、`final_logit_softcapping`（贪心可省 `tanhf`）、Gated Attn 是否头内交错 `[Q_h|Gate_h]`；
   - 统计真实数据集 `P50/P95/P99/max` 锁定紧致 `max_seq_len`，核算理论下界与显存并发上限。
4. **分级导出 `golden_ref`（禁退全 CPU 慢跑）**：
   - 单空闲卡装得下 BF16 → 直接导出 `Sample 0` 的精确 `prompt_ids`、`Layer 0/Mid/Last` 隐状态（**Prefill 后立刻 `h.remove()` 防 Decode 钩子覆写！**）、`prefill_logits`、前 32 步贪心 token IDs，以及 `N >= 20–120` 真实对抗/Holdout 集（含 `L=1, 15, 16, 17`）；
   - 单卡装不下但多空闲卡拼得下 → `device_map="auto"` 原生 BF16；
   - 超总空闲显存 → 吞吐/多样本基线用 `vllm`/`sglang`/`llama.cpp`；逐层对齐用 `accelerate` GPU+CPU 混合卸载仅跑 1 短 + 1 真实长序列（`4–8` 步）。

### 0B. 搭牢 V1 模块化骨架（直觉顺带、尽力即可，不卡进度）
- **4 根承重柱**：① `ANON_DEFINE_BACKEND_PLUGIN` 选 `FrameworkPaged` 或 `BackendManaged`，声明 `target_hardware()`，需要高低并发分轨时实现 `register_batch_pipelines()`；② 权重加载 / `ScratchArena` / 单层前向 / LM Head 解耦，预留 `rt_cfg.backend_options` JSON 开关；③ 严格对齐 `modeling_*.py`；④ 顺手带上 `QKV/GateUp` 横向合并、`cuBLASLt (64 MiB WS, beta=1.0)`、成熟 Attn 库、紧致 `max_seq_len` 与分块 LM Head（复杂手写融合/低比特魔改留给 Phase 1–4）。
- **三步点亮锁 `v1_baseline.json`**：① Eager `B=1` `prompt_ids` 0 差、`logits cos > 0.9999`、32 步对齐；② 奇数边界 `B=1,3,17`, `L=15,16,17` + `memcheck/racecheck 0`；③ 独占卡跑 `N >= 2*maxB` 压测（注意 `anon.cpp` 需 `stream_tokens=true` 才填充 `output_tokens`）写 `baseline.json` 并 `git commit`。

---

## Phase 1：`< 40` 行压缩 Profiling 与硬指标路由

**严禁把海量 raw profile 贴进上下文！** 固定用以下压缩命令采集并刷新 `opt_state/bottleneck_ledger.md`：

```bash
# 1. 宏观时间线（短代表性批，覆盖热稳态 Prefill + Decode）
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true -o /tmp/opt_r ./bench --limit 256
nsys stats --report cuda_gpu_kern_sum /tmp/opt_r.nsys-rep | head -n 20
nsys stats --report cuda_api_sum /tmp/opt_r.nsys-rep | head -n 12

# 2. 2秒全量编译资源体检：Spill + 寄存器天花板/悬崖 + I-Cache 代码体积（跨架构通用，支持 .cubin/.o/.so）
cuobjdump --dump-resource-usage build/*.cubin build/*.o build/*.so 2>/dev/null \
  | awk '/Function /{f=$2} /REG:/{print f, $0}' | grep -E "STACK:[1-9]|REG:(2[2-5][0-9]|19[2-9])" | head -n 30
cuobjdump --dump-sass build/*.cubin build/*.o build/*.so 2>/dev/null \
  | awk '/Function :/{if(f) printf "%6d insns (%5.1f KiB) spill=%d %s\n",n,n*16/1024,sp,f; f=$3; n=0; sp=0} \
         /\/\*[0-9a-f]+\*\//{n++; if($0~/\b(LDL|STL)\b/) sp++} \
         END{if(f) printf "%6d insns (%5.1f KiB) spill=%d %s\n",n,n*16/1024,sp,f}' | sort -nr | head -n 15

# 3. 仅针对 Top-1/Top-2 热点核跑 10 指标精简 ncu（绝不对全程序跑！）
ncu --kernel-name regex:"<TOP1_REGEX>" --launch-skip 2 --launch-count 2 --csv --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
  lts__t_sector_hit_rate.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,sm__warps_active.avg.pct_of_peak_sustained_active,\
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
  smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct \
  ./bench | tail -n 15

# 4. 同步盯功耗墙与 Boost 主频
nvidia-smi dmon -i <GPU> -s pucm -d 1 -c 8
```

计算 **GPU 空泡率** `(wall - sum_kern) / wall`、**Roofline 比值** `actual / ideal` 与 **Excess Bytes** `BW_sustained * t_actual - Bytes_ideal`，按 `SKILL.md §二` 硬路由表决定本轮 Playbook 或停止条件。

---

## Phase 2：4 维正交发散、10 分钟证伪与五层高维跃迁

1. **读 `dead_ends.md` → 按 Roofline 定尺度 → 产出 3–5 条假设（跨 ≥ 3 维度）**：每条必须给出**物理公式算出的收益上限**（算不出省了多少字节/FLOPs/空泡直接删）与 **≤10 分钟证伪探针**（精度扫描 / 单核 microbench / 日志计数）。
2. **选唯一 `TOP-1` + 落码前 Critic 4 问自检（任一 `BLOCK` 即淘汰）**：
   - ① **ISA 合法**：新增 PTX/CUDA 指令全部命中 `hw_spec.json` `isa_caps` 且编译 flag 匹配？
   - ② **指标纯净**：严格拆分 Prefill/Decode/Wall TPS（剥离 Warmup）、`N >= 2*maxB`、热稳态 `>= 5s`？
   - ③ **边界完备**：覆盖 `L=1, page-1, page, page+1`、奇数 `M=17,51,137`、Graph `kv_pid=-1 + dummy_page`、ITS `shfl` 无分支、多流同步？
   - ④ **收益与黑名单**：理论上限 `> 5%`（或 `> 3%` 且低风险）且未撞 `dead_ends.md`？
3. **五层高维跃迁树（当单核 `> 80–85%` 极限、`Spill==0`、空泡 `< 5%` 时停抠单核，按序切入）**：
   - **① 压状态扩 `maxB`**：KV/GDN State 非对称低比特（如 NVFP4 KV、E5M2+NVFP4 GDN State 大幅扩容）+ `P99.9` 紧致 `max_seq_len` + 动态零抢占页池；超大权重走独立流 Pinned PCIe 双缓冲预取（`wait < 1%`）。
   - **② 算法级减算力**：首全局锚点层之后中层视觉 Token 剪枝（同步重建 M-RoPE 与调度器有效 token 预算）；对抗集单因子模块混合精度；页表级 Shared Prefix；Prefill 仅末 token 算 LM Head；低并发（`B<=32`）探索 MTP / Prompt-Lookup（**注意：600W 满载大 Batch 算力墙下 MTP 反是负收益！**）。
   - **③ 跨流重叠与 IO 隐藏**：`NonBlocking` 双流跑独立分支（如 Shared Expert，必扫描防抢 SM 倒退）；跨流大缓冲必在主流/静态 `ScratchArena` 分配防副流 `Allocator Retry`；客户端二进制协议 + 多线程解码。
   - **④ 全周期负载整形**：Refill Watermark + `O(1)` Swap-and-Pop 自动缩桶 + 跨分片零停顿续填 + 请求层局部**降序长度分桶（`desc` 长在前）**。
   - **⑤ 硅片物理工作点**：散热/供电核查 + 按单卡逐档 `bit-exact (diff==0)` 双烤校准显存/核心频偏。

---

## Phase 4：G1–G4 硬门禁与三大故障中断二分树

### Part A：G1–G4 不可绕过硬门禁（任一 FAIL 禁止合入）
- **G1 安全与资源**：`ptxas/cuobjdump` 确认热核 `STACK==0, spill==0`、所有 `__global__` 显式标注 `__launch_bounds__(T, minBlocks)`（防省略 `minBlocks` 诱发溢栈）、无非预期寄存器天花板/Occupancy 跌档、无 I-Cache 代码体积失控膨胀（单核 `> 128 KiB` 须复核展开因子与重复内联）；`compute-sanitizer` 四件套（`memcheck/racecheck/initcheck/synccheck`）在奇数尺寸（`M=17,51,137`, `L=15,16,17`）+ CUDA Graph 下 **0 errors / 0 hazards**；`B=1` & 奇数批 `cos > 0.9999`。
- **G2 独占热稳态纯净测速**：`nvidia-smi` 确认独占；热稳态 `>= 5s`（剥离 Warmup 算 Delta TPS）；`N >= 2*maxB` 且 `avg_active_slots >= 0.98*maxB`（MoE 开 `--diverse`）；记录 `dmon` 功耗与主频，净胜当前 `baseline.json`。
- **G3 多样本直接质检**：`N=20..120` 对抗/Holdout 集直对比 BF16 Golden，**直接审读最低 F1 / 差异样本**确认 0 颜色/数字/事实幻觉；`total_output_tokens` 变动在 `±2%` 内；8-gram `MaxRep < 0.25`。
- **G4 裁决**：全绿净胜 → `git commit` + 更新 `baseline.json` & `opt_ledger.md`；否则立即 `git checkout` 回滚 + 工具级根因写入 `dead_ends.md`（连续 2 轮 `<2%` 或失败标 `EXHAUSTED`）。**完成后无条件回 Phase 1 重采 Profile！**

### Part B：三大故障机械二分法（严禁盲猜！）
1. **崩溃/越界**：喂 `B=1,3`, `L=1,15,16,17`, `M=17,51` 跑 `compute-sanitizer` 四件套（Host 段错误开 `-fsanitize=address,undefined` 并确认 `Makefile` 含 `-MMD -MP`）；核对 [`profiling_and_debug.md §3`](../knowledge/profiling_and_debug.md) 6 大边界表。
2. **数值错/乱码（10 分钟 5 步二分）**：
   - `S0` 逐元素比 C++ `prompt_ids` vs HF（0 差异，查全角 Special Token & `eos_token_ids`）；
   - `S1` 关 Graph/Prefix/双流退回 `B=1` Prefill：`B=1` 对 `B>1` 错查 `qo_indptr`/Padding/SMEM 串扰；Prefill 对 Decode 第 2 步错查 `pos_id/kv_pid/last_page_len`/GDN Ring/`causal=false`；
   - `S2` 逐层二分 `Layer 0 / L/2 / L-1 / final_norm` `(cos, max_abs)` 钉死首个分叉层 `k`；
   - `S3` 层内逐算子打点（`in_ln→QKV→RoPE→KV→Attn/GDN→O→PostLN→MLP→Res`）对照 [`profiling_and_debug.md §3`](../knowledge/profiling_and_debug.md) Top-7 数值陷阱；
   - `S4` 软退化单因子逐模块/逐层切回高精度定位敏感层。
3. **不达标或合完反慢**：① 排伪提速/热漂移（A-B-A 夹逼）；② `FW > 3%` → 转 Playbook C；③ `avg_B << maxB` → 查 KV/State 容量、抢占与尾波缩桶；④ 单核慢 → 跑 `ptxas/cuobjdump/ncu` 查 Spill/悬崖/错 MMA/Bank Conflict/写放大；⑤ 微基准快满载慢 → 盯 `dmon` 查 TDP 降频与 L2 溢流。**2 轮微修不清零即果断回滚！**
