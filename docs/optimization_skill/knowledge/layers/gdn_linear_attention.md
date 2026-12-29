> [← 返回主状态机](../../SKILL.md) | [同目录：Attention 与 Gated Attn](attention_and_gated_attn.md) · [MLP/MoE/Norm/Head](mlp_moe_and_norm_head.md) | [硬件库：SM120](../hardware/sm120_blackwell.md)

# 模型层知识库：GDN（Gated DeltaNet / 混合线性注意力）真实调优与踩坑全记录

> **真实性声明**：本篇全部数据、演进版本（`V1 → V4 → V5 → V7.1 → V8 → V10.1/V11`）与踩坑回退均 **100% 源自我们在 `MiniCPM-V-4.7-35B-A3B`（40 层中包含 30 层 GDN，`H_k=16, H_v=32, D_k=D_v=128`，`conv_kernel=4, C_conv=8192`）上的真实调优记录**。

---

## 1. GDN 层数据流与初始化期两项必做重排

单层 GDN 的真实计算链：
1. `InProj` 融合 GEMM（如 `[T, 2048] → [T, 12352]`）：一次性算出 `[q, k, v, z, a, b]`；
2. 因果深度卷积 `Causal Conv1d (kernel=4) + SiLU`（作用于 `q, k, v` 共 `8192` 维）+ `q, k` 头内 `L2-Norm`；
3. 门控系数（**必须全程 FP32**）：$g_t = -\exp(A_{\text{log}}) \cdot \text{softplus}(a_t + b_{\text{dt}}),\ \alpha_t = e^{g_t},\ \beta_t = \sigma(b_t)$；
4. 二维状态矩阵 $S \in \mathbb{R}^{128 \times 128}$ 的 Delta 递推与查询：$S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top,\ o_t = S_t q_t$；
5. `RMSNormGated(o_t, z_t)`（归一化后乘 `SiLU(z_t)`）→ 在线量化 → `OutProj`（`beta=1.0` 直接累加残差）。

**初始化期（`init()`）两项立竿见影的零成本设计**：
- **离线转置 `conv_w [8192, 4] → [4, 8192]`**：HF 原始权重按通道行主序存储 `[8192, 4]`，直接按 8 通道向量化加载会被迫拆散；初始化时用 10 行小核转置为 tap-major `[4, 8192]`，运行时 4 个 tap 全部走 100% 合并 `uint4` 128-bit 读，**配合无移位 Ring Buffer 实测使 Conv1d Decode 提速 `2.02×`**！
- **按 GVA 头共享分组（`1 k_head : 2 v_head`）映射 CTA**：`H_k=16, H_v=32` 下，每两个 `v_head` 共享同一组 `q, k`；Decode 让 1 个 512 线程 CTA 同时处理同一 `k_head` 下的一对 `v_head`（或共享已归一化的 `q, k`），**直接砍掉 75% 的冗余 `q/k` 读取**！

---

## 2. Prefill 真实演进与两连踩坑：从 `107.70 ms`（7% SM 墙）杀到 `33.12 ms`（`3.25×`）

### 踩坑 1：按序列逐 Token 串行循环（仅吃 7% SM + 每层 2,508 次 Barrier！）
- **真实翻车现象**：第一版 GDN Prefill 为了快速对齐 `transformers`，让 32 个 FP32 寄存器常驻状态、沿 `t = 0 .. seq_len-1` 逐 token 循环跑 CUDA Core 更新。在单小图短序列上看似能跑，一旦测多图高分场景（`B=3, seq_len=2349`），`gdn_recur` 单项飙到 **`107.70 ms`（占整网 Prefill 61.8%！）**。
- **真实根因**：① `k_gdn_conv1d_silu_prefill` 按 `(1024/256=4, B)` 起 Grid，`B=3` 时全卡只启动了 **`12` 个 CTA**（在 170 SM 上 **SM 利用率仅 7%**！）；② 627~2,349 步逐 token 串行递推每步要同步 4 次（每层高达 **2,508+ 次 barrier**），且完全没用上 Tensor Core！

### 踩坑 2：初版 `Chunkwise WY (C=32)` 块求逆只让 Warp 0 单干
- 改用代数等价的 **Chunkwise Parallel WY 表示**（把序列按 `C=32` 切成小块，块内相关性与状态更新全部转成矩阵乘喂给 `mma.sync.aligned.m16n8k16` BF16 Tensor Core，把 627 步 2,508 次 barrier 压成 **20 chunks × 9 barriers**）。
- **初版隐患**：WY 公式中需要求 $32 \times 32$ 单位下三角矩阵 $(I + L)^{-1}$；早期偷懒只让 `if (warp == 0)` 串行跑 4,960 次 SMEM FMA，其余 7 个 Warp 全部停在 `__syncthreads()` 干等！

### 最终生产方案（`k_gdn_conv1d_silu_prefill_par` + `k_gdn_prefill_chunk32_tc`）
1. **时间维切片并行 Conv1d**：把时间维一并拆入 Grid（`12 CTA → 884 CTA` 铺满全卡），并由每条序列最后一个时间块把末尾 3 帧写入 `conv_state[slot, 0..2]`、置 `conv_ring_head[slot] = 0`；
2. **8-Warp 并行 WY 下三角求逆 + Tensor Core 状态传播**：Grid `(32*2, B)`（每序列 64 个 256t/8-Warp CTA，各管 64 列 `D_v`，静态 SMEM `42.6 KiB` 稳拿 `2 CTA/SM`），8 个 Warp 协同并行求逆（补齐 `__syncwarp(0xFFu)` 实测通过 `compute-sanitizer --tool racecheck` 0 hazards），末尾复用死 SMEM `final_s[128][65]`（`+1` 列 padding 零 Bank Conflict）一次性量化落盘状态——**`gdn_recur` 从 `107.70 ms` 直降至 `33.12 ms`（实测 `3.25×` 提速）**！

---

## 3. Decode 真实演进与「64 寄存器悬崖」翻车修复记录

### 阶段 1：`V4 → V5/V7.1` 从 3 个独立核合并为 `5-in-1` 单核
- **V4 基线**：`conv(shift3) + gdn_decode + rmsnorm_gated` 拆成 3 个核，30 层每步多发 60 次核、多读写 `244 MB/step` 中间张量，30 层耗时 `12.69 ms`；
- **V5/V7.1 `5-in-1` 融合**：
  1. **无取模 3 槽 Ring Buffer**：废除每步前移两帧的 `shift3`，只用 `s0 = ring_head; s1 = (s0==2?0:s0+1); s2 = (s1==2?0:s1+1)`，每步仅覆写最老槽 `s0`（**`conv_state` 写流量直降 `-67%`**，且无 `% 3` 除法指令）；
  2. **Cycle-0 `__ldcs` 状态预取**：核入口第 1 行先对两路 `v_head` 状态矩阵发 `__ldcs` 流式加载，把 GDDR7 延迟藏在 64 线程的 Conv1d 计算之下；
  3. **核尾内联 `RMSNormGated + 在线块量化`**：直接吐出 `OutProj` 所需的 `128×4` Swizzled `MXFP8 / NVFP4`。

### 阶段 2：真实翻车记录 — `--conv-fp8` 省了一半带宽反而变慢 `+1.16 ms`！
- **翻车经过（V10 → V10.1）**：在 512 线程/CTA 的 `5-in-1` 核里，我们把 `conv_state` 从 BF16 压成 FP8（`--conv-fp8`，立省 `540 MiB` 显存与一半 Conv1d 流量）。本以为稳赚，实测单步反而**倒退 `+1.05 ~ +1.16 ms`**！
- **`ptxas -v` 10 秒抓真凶**：原本 `ConvFp8=false` 用 `61 registers`（`65536 / (512 × 64) = 2 CTA/SM` 满载）；打开 `ConvFp8=true` 后，虽然**只有前 64 个线程**进 `if (threadIdx.x < 64)` 分支跑 `FP8 → FP16 → FP32` 乘加，但多出的几个临时变量把**全 CTA 512 线程**静态寄存器顶到了 **`69 registers`**（`ptxas info: Used 69 registers, 7248 bytes smem`）！一脚跌穿 `64-reg` 悬崖变成 **`1 CTA/SM`**，直接把后面占 95% 耗时的 `13.6 GB/step` 状态搬运并行度腰斩！
- **根治（V10.1 / V11）**：初始化期把 `conv_w` 直接转置保存为 **FP16 (`__half [4, 8192]`)**，核内用 `__nv_cvt_fp8x2_to_halfraw2` + 原生打包 **`__hfma2`** 直接完成 4-tap 乘加，省掉整套 FP32 权重寄存器——`ptxas` 立刻从 `69 regs` 压回 **`60–64 regs`（恢复 `2 CTA/SM` 满占用）**，既白拿了 `540 MiB` 显存又消除了回退！

---

## 4. GDN 状态矩阵压缩的真实并发倍增记录（`B=96 → B=960`！）与两条硬禁区

30 层 × 32 头 × `128×128` 的 GDN 二维状态是混合模型在单卡上扩并发的头号显存墙（30 层真实激活统计：`min_of_max = 0.9709, max_of_max = 18.2884, mean_std = 0.0239`）。我们按 `k4-packed` 合并访存布局实测演进了 4 代状态格式：

| GDN State 格式 | 单卡最大并发 (`448×448`) | Decode 吞吐演进 (`--diverse` / `cbatch`) | 真实精度与工程要点 |
| :--- | :---: | :---: | :--- |
| **`fp32`** | `B = 96 → 144` | `4,163 → 6,442 tok/s` | 黄金参考基线，状态占满显存无法扩批 |
| **`fp16`** | `B = 176 → 272` | `6,924 → 10,665 tok/s` | 近无损基线 |
| **`int8_col / int8_g16 / fp8_col`** | `B = 368 → 496` | `9,692 → 18,833 → 20,147 tok/s` | `32/32` 样本对齐，GDN 核实测带宽打到 **`1.31–1.55 TB/s`** |
| **`nvfp4_g16 / nvfp4_col`（`E5M2` Scale）** | **`B = 848 → 960`（10× 并发！）** | **`34,487 tok/s`** (`--diverse`) / **`36,106 tok/s`** (`cbatch`) | 状态带宽 `-72%`；Scale **必用 5-bit 指数的 `FP8 E5M2`** 防衰减下溢，且当 `gmax > 0 && (raw_sc & 0x7F)==0` 时钳位 `0x01` 防除零 NaN；用 `__stcs` 流式写回 |

### 两条经真机证伪的 GDN 硬禁区
1. **禁区 1 — 严禁免训练跨层共享 GDN 状态**：我们对真实图片推理出的 30 层 GDN 状态矩阵逐层计算了 `cos(S[i], S[i+1])`（及 `S[i+2]`），实测值全部落在 **`-0.0012 ~ +0.0018`**（`±0.0025` 以内），**相邻层状态近乎严格正交（0 相关）**！强行跨层共享状态直接吐乱码。
2. **禁区 2 — 投机解码（MTP）严禁每步深拷贝多份 GDN 状态快照**：单请求 GDN 状态达 `~10–60 MiB`，备份 $K$ 步草稿状态会瞬间撑爆显存与带宽，探索 MTP 时只能走验证通过后一次性推进的 `Deferred Commit-and-Verify`。
