> [← 返回主路由](../SKILL.md) | [Phase 0/1/2/4](loop_and_gates.md) | [硬件/SM120](../knowledge/hardware_sm120_and_cross_arch.md) | [层与融合工艺](../knowledge/layers_and_fusion_craft.md)

# 执行 Playbooks：A（融合与访存）· B（GEMM/精度/功耗墙）· C（管线与服务）

---

## Playbook A：Memory-Bound / 融合与访存迭代

**触发**：小核合计 `> 12%`、有效带宽 `< 65%`、`Spill > 0` 或跨过寄存器占用率悬崖。

1. **算 HBM 字节账 + 三条反融合红线（动码前 3 分钟）**：
   - 确认净省字节 $\Delta\text{Bytes} > 0$：专杀短命唯一消费张量（红旗 A）、同张量连读 $\ge 2$ 次（红旗 B，改单读双吐 / Stride 原位直读）、`D2D memcpy/split/transpose`（红旗 C，改 Ring Buffer / Aliased `ScratchArena`）。
   - **三条红线（任一命中即弃）**：① 融合把大带宽核顶过 `regs_per_sm` 占用率悬崖或触发 Spill（例：`D=256` Prefill FlashInfer Epilogue 强融 Gate 导致 Spill 回退）；② 为迎合布局新增整张量非合并转置落盘核（例：ViT 2-Pass 转置反而降速）；③ 手写朴素核硬吞规整大 Dense GEMM。
2. **按实测 $M_{\text{cross}}$ 选映射模板并先跑独立微基准（奇数尺寸 `M=17,51,137`）**：
   - **大 Batch ($M > M_{\text{cross}}$)**：逐行归约/量化/Argmax 走 **Row-per-Block**（128–256t `uint4` 单遍进寄存器 + Warp Shuffle + 出口在线块量化 Swizzle；`D <= 2560` 轻量核优先 **单 Warp 0-SMEM 0-sync**！）；2D Tile/Attn/MoE Epilogue 走 **Tile-per-Block**（复用死 SMEM `+1/+4` padding 消 Bank Conflict + 原生 `half2` 原子；CUTLASS 4.x Epilogue 用 `NamedBarrier::sync(256)` 严禁 `__syncthreads()` 阻塞 TMA Producer）。
   - **大宽表 L2 Micro-Tiling 判别**：对极宽中间态（如大宽度 `gate_up`）可按 `M_sub` 切片压进 `l2_effective_mib`，**但窄 `N`（如 `qkv`）切片会喂不饱 SM 反慢！**
   - **小 Batch ($M \le M_{\text{cross}}$, `*_small_batch_*`)**：高占用率无波尾（多 CTA/SM）GEMV；轻 `RMSNorm` 融进 GEMV 时必做 **动态 `amax` 归一化防 FP16 溢出**；重 SFU（如大维 `SiLU`）拆单 CTA 算 1 遍写 L1/L2 热缓冲再接 Split-K GEMV；块缩放权重加载期建**行主序线性 SF 副本**消 `8×` 扇区放大；Decode Attn 必走 **Split-KV**；`LM Head` 零落盘单网格融合 Argmax；栅栏 wall >25% 时对比零栈溢出分核 + 硬件 **PDL (`griddepcontrol`)** vs 持久化 Megakernel（高 SM 卡单地址 `atomicAdd` 易 L2 争抢，实测裁决）。
3. **2 秒 `ptxas` + SASS 强制体检（跨架构通用，不过不准进整网）**：
   ```bash
   nvcc -O3 -std=c++20 <arch_flag> -lineinfo --ptxas-options=-v -c target.cu -o target.o
   cuobjdump --dump-resource-usage target.o
   cuobjdump --dump-sass -fun <kern> target.o | grep -E "\b(LDL|STL|ATOMG\.CAS|LDG\.E\.32|STG\.E\.CS)\b" | head -n 20
   cuobjdump --dump-sass -fun <kern> target.o | awk '/\/\*[0-9a-f]+\*\//{n++} END{printf "insns=%d (%.1f KiB)\n", n, n*16/1024}'
   ```
   硬要求：`STACK == 0`, `spill == 0`, 显式 `__launch_bounds__(T, minBlocks)`（避免省略 `minBlocks` 触发压寄存器溢栈）, 核对寄存器天花板与 Occupancy 悬崖（按 `SMEM` 与 `regs_per_sm` 判真掉档 vs 满占用安全区）, I-Cache 体积健康（`> 80–128 KiB` 须查重复内联/过度展开）, 无 `ATOMG.CAS`, 命中 `LDG.E.128/LDGSTS.E.128`, 无 `.cs` 写放大。
4. **微基准未达预期时的诊断树（最多 2 轮，无收益立刻回滚写 `dead_ends.md`）**：
   - 见 `LDL/STL` / `STACK > 0` → 查动态下标数组（如 `m[gp*2+sub]` 改静态三目、`lut[16]` 改硬件转换）、漏 `__forceinline__`、预载大数组 `b0[8]` 改流式标量、外层大循环加 `#pragma unroll 1`；
   - 跨寄存器悬崖 → 查冷分支（哪怕少数线程走！）抬高全 CTA 寄存器，缩窄中间精度（如离线 FP16 权重 + `__hfma2` 将寄存器压回悬崖线以下）；
   - 无 Spill 但带宽 `< 70%` → `ncu` 查 Stall：`long_scoreboard` 改 `uint4`/Cycle-0 预取/2-Stage `cp.async`；`bank_conflicts` 加 `+1/+16` padding 或 XOR Swizzle；`lg_throttle` 查近距同址 `LDG→STG` 或 1B 散读 Scale；删非整行 `.cs` 写；CTA 远小于 `sm_count` 则拆时间/K 维。

---

## Playbook B：GEMM / Compute-Bound、分层精度与 `J/TF` 功耗墙

**触发**：GEMM `> 45%`、算力打满或撞 TDP 功耗墙降频。**铁律：库+分层精度能赢绝不盲手写；热稳态 ≥ 5s 终裁。**

1. **先榨干厂商库 4 件套**：① `cublasLtMatmulAlgoGetHeuristic(32..64)` **热稳态**实测固化 `CuBlasLtPlanCache`（同步扩充 `warmup()` 桶表，配合 `snap_gemm_m` 256 步长 + **零功耗 Padding 行** 100% 命中已调优 Plan）；② `MAX_WORKSPACE_BYTES >= 64 MiB` 解锁低 `M` Split-K；③ `O/Down` 设 `beta=1.0f` 吸收残差；④ `cuobjdump -sass` 核查是否命中满速 MMA（如 SM120 应见 `QMMA.SF / OMMA.SF` 而非半速 `HMMA` 或标量 `QMMA`）。
2. **10 分钟单因子精度敏感度扫描（绝不一刀切全 4-bit！）**：
   - 按普适阶梯在 `N=20..32` 对抗集逐模块压低比特：`Router/Norm/Embed > Projector > L0/L1 & KV-Source(共享KV源层) & L_last > Attn QKV/O & GDN State >> 中段 MLP/MoE`；
   - **四项通用精度规律**：① `K >= 2048` 严禁 FP16 累加（不仅溢出 `65504`，大矩阵归一态还会触发 `<5.96e-8` subnormal 下溢与抵消爆炸，**一律 FP32 累加！**）；② 低离群点查表权重（`Embed / PLE`，`row_amax max/med <= 6×`）**Per-Tensor FP8 精度反而高于 MXFP8 `UE8M0`** 且零 scale 访存；③ 强长尾激活下的 NVFP4 权重量化用**精确 Pure-Amax**，勿用削峰 Min-SSE 裁剪峰值权重（会显著放大下游激活尖峰诱发发散）；④ 为每个 NVFP4 入口节点按真实激活 `amax` 独立校准 `act_gs`（防 `E4M3` 块缩放饱和截断）。
3. **「库 vs 手写/CUTLASS」硬门槛**：
   - 调优库 + 最优精度热稳态已达硅片通道峰值 `>= 75%`（或带宽 `>= 80%`）→ **停手转他层**！
   - 仅 4 类值得定制：① 稀疏 MoE Grouped W4A4；② TDP 功耗墙 `Dual-B / Dual-N` 复用 `A`；③ 瘦 `M <= 16` Split-K GEMV；④ 库不支持的融合 Epilogue（如 CUTLASS 4.x 32 列交错 `gate_up + GEGLU + NVFP4 Quant + 128×4 Swizzle`、多 CTA `SM90_TMA_STORE_2D` 融合 `down/o_proj + PostNorm + Res`、Swap-AB 原生 QMMA Attention）。**注意**：长流水 `Coop_256x128` 仅赢在长 `K` 大矩阵（`MLP / O_proj`），短 `K` / 窄 `N` 投影往往输给 `cuBLASLt`！
4. **3 轴剪枝搜索（单 Shape ≤ 24 组）**：先过滤 `smem > smem_max/cta`、`acc_regs + 48 > 255`、低波次效率，留 Top-8；依次搜 **轴 1 `BM×BN×BK`（瘦 M 贴 `BM` + Split-K）→ 轴 2 `stages × Warps`（`spill > 0` 立即淘汰）→ 轴 3 `GROUP_M/N + Serpentine + Tail-Split`**；三级数值验（单原子 MMA → 多 Warp → 奇数 `M=17,51,137` + `memcheck 0`）；热稳态 `>= 5s` 赢不了库立即回滚！
5. **TDP 功耗墙 `J/TF` 优化协议（仅当稳态 `>= 0.95 TDP` 且降频 `> 100 MHz` 启用！）**：
   - **双态验真**：先锁频（`nvidia-smi -lgc`）测纯净 `ΔW / Δ(J/TF)`，再解锁跑 `>= 5s` 确认换回真实 Boost `+MHz`（未撞墙核降瓦换不回 1 MHz，禁止折腾！）；
   - **4 把手术刀**：① `Dual-B / Dual-N` 单读 `A` 喂双列 `B`（砍半 `A` 翻转，止步于 Dual 勿盲扩 Tri）；② 翻转 `GROUP_M ↔ GROUP_N` 使单组工作集 `< l2_effective_mib` + `Serpentine`；③ 砍冗余 HBM 读写（如 MLP/Norm 中间态、低比特 KV）降 `dmon mem%` 直接换回 Boost 主频；④ `Tail-Split` 填平 `total_tiles % sm_count` 尾波 + 清零 K-loop 内类型转换。

---

## Playbook C：Pipeline、`cbatch`、尾波与零开销服务

**触发（优先抢占，暂停写新核！）**：`nsys` 空泡 `> 10%`、`avgB/maxB < 0.70`、`FW > 3%`、`kv_preemptions > 0`。

1. **零 Launch 空泡**：Decode 全覆盖 **Bucketed Static CUDA Graph**（覆盖至满并发高位桶）；高并发桶 `disable_split_kv=true` 静态 Plan（**FlashInfer 必加 `if (info.split_kv)` 守卫防 `block_valid_mask_offset==0` 别名踩踏！**）；Padding 槽 `[B_act..B_cap)` 置 `kv_pid=-1` + 独占 `dummy_page = num_pages - 1`；元数据合并为 **1-Shot Contiguous `cudaMallocHost` DMA**（查 `nsys` 确认 0 pageable 同步、0 副流动态分配触发 `Allocator Retry`）。
2. **治碎片 Prefill、精准预算与零抢占**：
   - **Refill Watermark**：高饱和期攒够 `wm = max(64, max_slots/16)` 空槽再集中 Prefill，低负载 `0 ms` 直入保 TTFT；启动/突发期 `while (try_admit_and_prefill()) {}` 一次喂满；
   - **真实长度预算**：Shared Prefix 按 `prompt - cached_prefix`、视觉剪枝按**剪枝后真实长度**计 chunk 预算（防半空 chunk 白读 2× 权重）；离线大并发可用 `--no-zero-preemption` + 安全页缓冲（`free_pages >= new + active*4`），在线 SLA 开 `zero_preemption`。
3. **共享前缀与尾波消灭**：
   - 对齐 `page_size` 的公共前缀启动期仅 Prefill 1 次并钉死 `ref_count >= 1`；`register_shared_prefix()` 与 `worker_loop()` 必须用 **`step_mu_` 互斥**；匹配前缀永远留 `>= 1` 未缓存 token（防 `q_len == 0`）；
   - `O(1)` Swap-and-Pop 槽位紧致化自动缩 Graph 桶（0 字节搬移 KV/State）；离线刷库用跨分片环形预读 + **请求层局部降序长度排序（`desc`）**（按 Row-Group 长在前，写回 1:1 还原行序）+ **异常超长输入前置拦截**（`skipped_overlong.jsonl`，绝不发往 GPU 卡死/OOM）。
4. **压杀 Host 与服务开销（目标 `FW < 1%–2%`）**：
   - 调度器 `pending_` 用 **`O(1)` `std::deque`**（同优先级 FIFO 零排序，`int64_t max_kv_len` 防溢出）；
   - 加载期预建 `O(1)` `id_to_raw_bytes_` 词表数组；循环缓冲升格常驻成员每步 `.clear()` 零堆分配；
   - 高吞吐批刷走裸二进制 **`POST /batch_tokens`**（客户端用 Rust `tokenizers` 预分词 + 100% HF parity 校验，零 JSON/分词开销）；HTTP 开 `--io-threads >= 并发数` + `TCP_NODELAY`；多模态走 `/generate_bin` 禁 Base64 + 懒初始化 `nvJPEG`。
