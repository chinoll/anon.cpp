> [← 返回主路由](../SKILL.md) | [Playbooks](../workflows/playbooks.md) | [硬件/SM120](hardware_sm120_and_cross_arch.md) | [排障参考](profiling_and_debug.md)

# 模型层专项与通用 CUDA 融合/GEMM 工艺库

---

## 1. Attention 专项（Paged GQA / 异构头宽 / NVFP4 KV / Gated Attn / ViT）

1. **Swap-AB 整页 16-Token 原生 QMMA Decode（反杀现成库 `1.63×`）**：
   - 现成库在 4-bit KV 下若内循环软件解包成 BF16，带宽减半仍仅快 `3%`；逐 token CUDA Core 点积又卡死在 20 次 `shfl` + 4 次 `expf`。
   - **最优架构**：将同一 `kv_head` 下全部 `GQA` Q 头一次性驻留 MMA `B` 寄存器（0 字节 Q SMEM）；按整页 16 token 用 `union DecodeSmem`（阶段 1 `2-Stage cp.async.cg.L2::128B` 双缓冲拉 KV，阶段 2 原地复用归并）直接打 `K[16,D] @ Q^T[D,8]` 原生 **`QMMA.SF (838T)` / `OMMA.SF (1,676T)`**；Online Softmax 每页仅做 1 次（`expf/shfl` 降 `32×`），Epilogue 直接融出 `O_proj` 量化输入。`GQA=8` 时 `mma.m16n8` 8 列 100% 满载无空转！
2. **真打包 `NVFP4 KV` + 原地尾部 `cp.async` Ping-Pong（`-43.75%` 显存 + Decode `+22.8%`）**：
   - 打包后 `D=256` Decode SMEM 仅 **`27,712 B`（`REG:122, STACK:0`）→ 真 `3 CTA/SM`**（比 FP8 `34,880 B` `2 CTA/SM` 高 **+50% 占用率**！）；原地尾部解包仅需 2 个 `__syncwarp()` 即严密免疫 SM120 ITS 竞态；
   - **共享前缀双段 Cascade 分治**：Prefill 阶段 `GQA` 单趟已在多 Q 行复用前缀命中 L2，开 Cascade 多出 `casc_o` 往返反亏 → **锁定 `cascade_prefill=false, cascade_decode=true`**；Decode 侧进一步把共享前缀**预解包为 L2-Hot Flat-FP8**（跳过 KV-Shared 层）+ **`FP8 casc_o`**（`-490 MiB/step`）+ `D=256` 动态 **`BQ=32`**（`T>=1536`）+ `D=512` `cp.async` K/V Ping-Pong（`46 KiB`, 保 `2 CTA/SM`）+ 原生 **`half2 __hfma2` P@V**。
3. **Prefill 零 Bank Conflict 行主序转置（`2.82×` 提速）**：
   - 绝不用 `sm_vt[D][48]`（`16×48 ≡ 0 mod 128` 导致 16-way Bank Conflict）；改为行主序 **`sm_v[32][D+16]`**（`+16B` padding 32/32 零冲突）+ `cp.async` Ping-Pong + 寄存器 **`__byte_perm` 4×4 转置**；`GQA` 按 `(tiles_16, H_kv)` 启 Grid 避 `4×` K/V 重复加载。
   - **反面教训**：`D=256` Prefill 用 `BQ=32` 会跌成 `1 CTA/SM` 反慢；双向 ViT 拆出 2-Pass 预量化转置核因跨 head 非合并写反慢 `+10.3%`（单遍核在线 `cvt` 被 838T MMA 完全隐藏）。
4. **Gated Attention 排雷**：
   - 必核 `q_proj` 为头内交错 `[Q_h|Gate_h]`（步长 `2*D`），横向拼进 `QKV` 保持原行序，后处理按 Stride `uint4` 原位直读 `Gate`（**0 字节 `d_gate_`**）；
   - `D=256` Prefill FlashInfer 核寄存器已顶满，勿把 Gate+Quant 硬塞其 Epilogue（会 Spill 回退），改接轻量带宽核；自研 Decode 核掌控寄存器后干净融合进 Epilogue。
5. **跨层 KV 共享与中层视觉剪枝锚点保护**：
   - 绝对不可将**第 1 个全局 Full-Attention 锚点层**并入免训练共享组或在其之前剪枝视觉 Token；剪枝后必须同步重建 M-RoPE `pos_t/h/w` 与调度器有效 token 预算（漏改会导致半空 chunk 翻倍）。优先用零重训 `NVFP4 KV`（`-43.75%` 显存）替代有损 3-组跨层共享。

---

## 2. GDN / 线性注意力专项（实测 `107.7 → 33.1 ms`, 并发 `B=96 → 960`）

- **初始化必做两项**：`conv_w [C,4]` 转置为 tap-major **`__half [4, C]`**（100% `uint4` 合并读 + 省寄存器）；按 GVA 比例（`1 k_head : 2 v_head`）配对 CTA 砍 `75%` 冗余 `q/k` 读。门控衰减 $g_t, \alpha_t, \beta_t$ **全程 FP32**。
- **Prefill**：① 时间维切片并行 Conv1d 铺满全卡 SM（解决小 B 仅 7% SM 墙），末时间块写 `conv_state[0..2]` 置 `ring_head=0`；② 改 **Chunkwise Parallel WY (`C=32`) + 8-Warp 并行求逆 $(I+L)^{-1}$**（严禁 Warp 0 单干；补 `__syncwarp(0xFFu)` 保 `racecheck 0`）+ Tensor Core 状态传播，末段复用死 SMEM `final_s[128][65]` 量化落盘。
- **Decode `5-in-1` 单核**：① 无取模 3 槽 Ring Buffer（`s1=(s0==2?0:s0+1)`，砍 `-67%` 写流量）；② Cycle-0 `__ldcs` 预取状态藏在 Conv1d 延迟下；③ 512t CTA 严防 **`64-reg` 悬崖**（FP8 `conv_state` 用离线 FP16 `conv_w` + `__hfma2` 压回 `60–64 regs` 保 `2 CTA/SM`）；④ 核尾内联 `RMSNormGated + 在线块量化`。
- **状态压缩与两条硬禁区**：`nvfp4_col` 状态 + **`FP8 E5M2` Scale**（5-bit 指数防衰减下溢，`gmax>0 && (raw&0x7F)==0` 钳位 `0x01` 防除零 NaN）+ `__stcs` 写回，可把单卡并发推高 **`10×`**；**硬禁区**：① 相邻层 GDN 状态实测 `cos ∈ [-0.0012, +0.0018]` 严格正交，**严禁跨层共享**；② MTP **严禁每步深拷贝 GDN 状态快照**，仅限验证后一次性推进的 Deferred Commit。

---

## 3. 稀疏 MoE、Dense MLP、Norm/Embed 与大词表 LM Head

- **稀疏 MoE（W4A4 `99.1 → 7.97 ms`）**：`plan_tiles` 单次 Grouped Launch + 离线 MMA 预排 + 2-Stage `cp.async` + `OMMA.SF`；**高 B (`>=128`) 切 `TILE_M=64` 时删去 `b0[]/b1[]` 预载数组改流式标量读（0 Spill！）**；Pass 1 Epilogue 寄存器直出 `SwiGLU + NVFP4`；Pass 2 `__syncthreads()` 后原地复用死 `sm_w` 为 `float[8][33]`（+1 padding 零冲突）排成连续行，前 16 lane 发 **原生打包 `__half2 atomicAdd`**（L2 冲突 `-4×`）；Shared Expert 放 `NonBlocking` 副流重叠。
- **Dense MLP（CUTLASS 4.x 融合天花板）**：
  - 加载期将 `W_gate / W_up` 按 **32 列交错重排 `[g0..31, u0..31]`**，消费者寄存器零 `SHFL` / 零 SMEM 完成 GEGLU + NVFP4 + `128×4` Swizzle（`Coop_256x128x128 AlongN`，零 `StreamK`/零 ws，彻底消灭十余 GB `d_gu_` 往返）；
  - `down_proj` / `o_proj`（`M >= 4096/8192`）用 20-CTA 行组协同 + `SM90_TMA_STORE_2D` 融合 `PostNorm(FP32) + Res -> NVFP4`（单缓冲 `EpiOProj1Bar256` 控 SMEM `<= 99 KiB` 保 3 TMA stages，再接零同步 `k_prenorm_given_ss2`）；
  - 未融合时 `gate_up` 按 `M_sub=1024` 切片将 `d_gu_` 压进 `l2_effective_mib`（`40 MiB < 64 MiB`；`2048` 溢流反慢 `-3.5%`）。
- **RMSNorm / Embed / PLE / LM Head**：
  - `RMSNorm + Quant` 的 `smem_amax[4]` 必须与 `smem_ss[4]` 物理分开（消灭 `racecheck` WAR 竞态！）；`D<=2560` 优先 1-Warp 0-SMEM 0-sync；
  - 查表型 `Embed / PLE` 首选 **Per-Tensor FP8**（省 `50%` 显存且精度胜过 MXFP8 `UE8M0`）；极限省显存选 `NVFP4 blk16 TensorGS`（胜 INT4/MXFP4）；
  - 大词表 `LM Head` 切 `NVFP4`（按真实 `lm_in amax` 校 `act_gs`），切片宽度在 L2 驻留与 SM 并行/启动数间实测平衡（如 `16K` vs `32K`）；Argmax 必带确定性平局规则 `(v > best || (v == best && id < best_id))`；贪心解码跳过单调 `final_logit_softcapping`。

---

## 4. 通用 CUDA 融合与手写 GEMM 八条黄金工艺

1. **SMEM 精确预算与零 Bank Conflict**：按 `floor(SMEM_max / target_CTAs)` 严格 `union` 复用互斥阶段；仅放跨线程复用 `>= 2×` 的数据，单次消费数据 Cycle-0 直进寄存器；按目标硬件 Bank 数（NVIDIA `32×4B=128B`，AMD `32/64×4B`）配 `+1/+4/+16` Padding 或 XOR Swizzle `col ^ (row & (B-1))`。
2. **去物化广播与单读双吐**：条件向量/小表常驻 L2 按索引直读，严禁物化百 MB 级 `expand` 张量；单读输入同步吐双格式（如 Router FP16 + Expert NVFP4）砍半读流量。
3. **寄存器占用率悬崖公式**：$\text{CTAs/SM} = \min(\text{Max}, \lfloor \text{Regs}_{\text{SM}} / (\text{align}_{256}(\text{Regs}\cdot 32) \cdot \text{Warps}) \rfloor)$；高占用率 Decode 核精准标 `__launch_bounds__(T, K)`，重载 Prefill 核先减活变量绝不强压致 Spill。
4. **手写 GEMM 铁律**：三级数值验（单 MMA → 多 Warp → 奇数 `M`）；权重/Scale 离线按 fragment 预排（SASS `0 PRMT`）；`cp.async` 用 `src_bytes = in_bounds ? 16 : 0` 硬件零填充消 K-loop 分支；Scale 合并 `LDS.32` 禁 1B 散读；Prologue `stages-1` 预填 + 外层 `#pragma unroll 1` + 内层小 `k_sub` `#pragma unroll`。
5. **纯驱动与零依赖纪律（可选进阶）**：定制训练/推理引擎可直连 `libcuda.so.1`（零 `libcudart`/`libcublas` 依赖）并将 `0 B STACK / 0 B spill` 设为 ELF 构建硬门禁。
