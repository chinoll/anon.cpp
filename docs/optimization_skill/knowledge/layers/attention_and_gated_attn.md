> [← 返回主状态机](../../SKILL.md) | [同目录：GDN 线性注意力](gdn_linear_attention.md) · [MLP/MoE/Norm/Head](mlp_moe_and_norm_head.md) | [硬件库：SM120](../hardware/sm120_blackwell.md)

# 模型层知识库：Attention 专项（朴素 Paged GQA、Gated Attention 与双向 ViT Attention）真实调优与踩坑记录

> **真实性声明**：本篇汇总我们在 **朴素 Paged GQA（`Hy-MT3-1.8B`, 32 层 `H_Q=16, H_KV=4, D=128`）**、**Gated Attention（`MiniCPM-V-4.7`, 10 层 `H_Q=16, H_KV=2, D=256`）** 与 **双向 ViT Attention（27 层 `H=16, D=72`）** 上的真实调优数字与三次极具代表性的踩坑/回退复盘。

---

## 1. 朴素 Paged GQA Decode Attention：从 FlashInfer 瓶颈 → 初版手写败北 → Swap-AB 整页原生 QMMA 反杀 `1.63×`

在 `Hy-MT3-1.8B`（`B=2048, avg_kv=251, page_size=16`）上，当 GEMM 压到 `9.02 ms` 后，32 层 Paged Decode Attention（`9.87 ms`，占整步 **44.5%**）成了头号瓶颈。真实三折演进如下：

1. **第一折（现成库带宽打满与 4-bit KV 假提速陷阱）**：
   - FlashInfer 0.7.2 在 `FP8 KV` 下实测 `9.87 ms`（搬运 `16.87 GB` KV，有效带宽高达 **`1,709–1,726 GB/s`，达 GDDR7 物理上限的 `95.4%–96.3%`**——在不减 KV 字节的前提下已近物理极限）；
   - **踩坑**：切到 FlashInfer 原生 `NVFP4 KV` 后，每 token KV 字节明明从 `128 B/head` 降到 `72 B/head`（**-43.75%**），但实测 `32L_Attn` 只从 **`9.87 ms → 9.58 ms`（仅快 3%！）**。追查源码确认 FlashInfer `CTA_TILE_Q=16` 核在 MMA 内循环里**实时把 NVFP4 软件解包成 BF16 再乘微缩放因子**，瓶颈从 GDDR7 带宽转移到了 ALU 解包指令墙！
2. **第二折（第 1 版手写逐 Token CUDA Core 核全面败给 FlashInfer）**：
   - 为了省去 SMEM，先写了一版“4 Warp 按页流式读取 + 逐 Token CUDA Core 点积 + Warp Shuffle Online Softmax”核；
   - **实测打脸**：FP8 KV 跑出 **`12.04 ms`**、NVFP4 KV **`13.45 ms`**，比 FlashInfer（`9.87 / 9.58 ms`）还慢 22%–40%！根因是每扫 1 个 KV token 就要执行 **20 次 `__shfl_xor_sync` + 4 次 `expf`**，彻底卡死在 shuffle 与超越函数延迟上。
3. **第三折（终局翻盘：`k_hy_paged_decode_sm120` Swap-AB 整页 16-Token 原生 QMMA）**：
   - 彻底改用 **Swap-AB 矩阵视角**：把同一 `kv_head` 下的 4 个 GQA `Q` 头一次性加载（NVFP4 路径在循环外顺手转好 `E2M1 + UE4M3`），**永久驻留在 MMA `B` 操作数寄存器 `qb0/qb1/qsb`（0 字节 Q SMEM）**；
   - 用 `union DecodeSmem`（阶段 1 `2-Stage cp.async` 双缓冲拉整页 16-token KV，阶段 2 原地复用做 4-Warp 归并），每页直接打 `K[16, 128] @ Q^T[128, 8]` 原生 **`sm120_mma_mxf8_m16n8k32`（838T，传常量 `127u` Scale）** 或 **`sm120_mma_nvfp4_m16n8k64`（1,676T，0 nibble 软件解包！）**；
   - Online Softmax 变成**每 16 个 token（整页）才做 1 次**（`expf` 与 shuffle 次数直降 **32×**），核尾直接融合写出下一层 `O-Proj` 的量化输入！
   - **实测战果**：`32L_Attn` 从 `9.87 ms` 直杀至 **`6.06 ms`（`1.63×` 提速）**，把单卡 `N=4096` 总吞吐推上 **`311.46–318.83 cap/s`（`137K–140.5K tok/s`）**！
- *(补充：Prefill 侧同步实现 `k_hy_paged_prefill_fp8_sm120`，直接用 FP8 Q × FP8 Paged KV 走 `mxf8f6f4` 838T QMMA + 硬件 `UE8M0` 吸收 `P*256` 缩放 + Epilogue 直出量化输出。)*

---

## 2. Gated Attention（门控全注意力）：头内交错排雷、零 `d_fa_gate_` 与 V7→V7.1 寄存器膨胀回退实录

在 `MiniCPM-V-4.7`（Qwen3.5 同源混合架构，10 层 Full-Attention，`H_Q=16, H_KV=2, head_dim=256`）中，输出带逐元素 Sigmoid 门控 $\text{Out} = W_O (\text{Attn}(Q, K, V) \odot \sigma(\text{Gate}))$。以下是真实踩过的 4 个关键节点：

### 2.1 权重交错布局排雷（防第 0 层吐乱码）
- `q_proj` 输出 `8192` 维（`16 头 × 512`），参考 `modeling_qwen3_5_moe.py` 是 `.view(B, L, 16, 512).chunk(2, dim=-1)`——即物理内存里**按每个 Head 内部交错存放 `[256 Q | 256 Gate]`（每头步长 `512`）**，绝非 `[4096 Q | 4096 Gate]`！
- 横向拼成 `fa_qkv [T, 9216]`（`8192 Q+Gate + 512 K + 512 V`）时**保持原权重行序不动**，前处理与后处理均按 `row * 9216 + h * 512` 寻址，零离线重排错位风险。

### 2.2 彻底砍掉 `d_fa_gate_[T, 4096]` 中间缓冲（Zero-Copy Stride Read）
- 早期 `V5` 曾分配 `d_fa_gate_ [max_T, 4096]` 先把 Gate 切出来再喂给后处理核；
- 升级后全程 **0 字节 `d_fa_gate_`**：前置 QK-Norm+M-RoPE 只读每头 `h*512 + 0..255` 的 `Q`；后处理直接从 `d_fa_qkv_` 按偏移 `h*512 + 256 + d` 用 `uint4` 128-bit 原位直读 `Gate`！

### 2.3 【真实回退记录】V7 强融进 `D=256` FlashInfer Prefill Epilogue 引发寄存器膨胀 → V7.1 果断拆回！
- **踩坑经过（`V7 → V7.1`）**：我们在 `D=128` 模型上把在线量化融进 FlashInfer Epilogue 很成功，于是在 `V7` 顺手把 `Gate Sigmoid + MXFP8/NVFP4 量化` 也硬塞进了 **`D=256`** FlashInfer Prefill 模板核的 Epilogue。
- **实测回退**：`D=256` 的 FlashInfer 主核本来寄存器就已经顶在边缘，Epilogue 多塞进 `fa_qkv` 64-bit 指针寻址 + Sigmoid + 块缩放 Swizzle 后触发**尾声寄存器膨胀与 Spill 回退**！
- **V7.1 正确解法（Prefill 与 Decode 分治）**：
  - **Prefill（`D=256` 大核）**：果断设回 `o_quant_mode = 0` 保持 FlashInfer 寄存器精简，后面接一个极轻量的单遍 `k_fa_sigmoid_gate_quant_from_qkv<<<T, 256>>>`（高 Occupancy 带宽核，同时 `uint4` 读 `d_fa_out_` 与 Stride 直读 `d_fa_qkv_` 里的 Gate 直出量化格式，**依然零 `d_fa_gate_` 拷贝**！）；
  - **Decode（`V10` 自研 `k_fa_paged_decode_sm120_d256`）**：自己掌控寄存器预算，把 `Gate Sigmoid + 在线 MXFP8/NVFP4 量化` 干净融进 Decode Attention 核尾，一次性消灭 `d_fa_gate_`、`d_fa_out_` 和 10 次 `k_fa_sigmoid_gate_quant` Launch！

### 2.4 `D=256, GQA=8` 自研 Decode 核的两项巧思（`V10` 单步立省 `-1.93 ms`）
在 `k_fa_paged_decode_sm120_d256`（Grid `(2, B)`，128 线程 = 4 Warps）中：
1. **8 列 Tensor Core 100% 无空转映射**：`GQA = 16 / 2 = 8`，而 `mma.m16n8k32` 的 `N = 8` 维里 `gid = lane >> 2` 恰好是 `0..7`——**1 对 1 塞满全部 8 个 GQA Query 头，0 条空转 lane**（且 `1 / sqrt(256) = 0.0625f` 恰好是精确 2 的幂）！
2. **`union FaDecSmem` 压进 `34.9 KiB` 保 `2 CTA/SM`**：将循环期 `k[4][16][256] + v[4][16][256] + scores`（`34.9 KiB`）与归并期 `m + l + o[4][8][256]`（`33.0 KiB`）用 `union` 原地叠加，避免 `67 KiB` 跌成 `1 CTA/SM`，配合其他 V10 优化把 `B=768` 单步从 `26.03 ms` 压到 **`24.07 ms`（`31,902 tok/s`）**！

---

## 3. 双向 ViT Attention 真实回退记录：拆出两段式预量化转置核反慢 `+11.02 ms`（+10.3%）

- **实验背景**（27 层 ViT 双向 Attention，`H=16, D=72`，输入融合 `qkv [N, 3456]` BF16）：怀疑主核每个 Q-tile 重复在线把 BF16 K/V 转 FP8 有冗余，于是写了一个两段式方案——先跑 `k_vis_qkv_to_fp8_hm` 把 Q/K/V 一次性转成 FP8 并转置为 Head-Major `[16, N, 96]` 落盘 HBM，再跑纯 FP8 主核。
- **实测结果**：`memcheck` 0 错、输出 bit-exact，但耗时从 **`106.66 ms` 退化至 `117.68 ms`（反慢 `+11.02 ms`）**！
- **根因与果断回滚**：预处理核同一 Warp 内相邻线程跨不同 head 以 `N × 96` 大步幅离散写 HBM（严重非合并写）且平白多出一整趟 QKV 全量 HBM 写+读；而单遍核里几条 `__nv_cvt_float2_to_fp8x2` 完全被 `838T` `mxf8f6f4` MMA（且用 `BK=64` 比 `BK=32` 减半 barrier 与 softmax 重缩放）藏住了。**当场回滚删掉预处理核！**
- *(另注：V7 曾在 `vis_attn` 里做过 3 遍 amax 扫描导致轻微回退，V7.1 改为单遍固定/硬件 `UE8M0` 指数缩放 `scale=126u` 后立即消除。)*

---

## 4. Full-Attention 跨层 KV 共享（CLA）与中层剪枝的「首层锚点保护」实测记录

在混合架构（30 层 GDN + 10 层 Full-Attn）上实测免训练跨层 Full-Attn KV 共享（`--fa-share-group`）与视觉 Token 剪枝时，验证出两条重要规律：
1. **共享组度上限与锚点保护**：
   - `--fa-share-group 3`（10 层压成 4 份，`-60%` FA KV）：在 5 张真实测试图上语义虽通顺，但**视觉细节开始发虚**（例如把画面里的覆盆子猜成 *“可能是织物、纸或覆盆子形状的糖果”*）；
   - `--fa-share-group 2`（`-50%` FA KV）可用，但**绝对不能把第 1 个全局 Full-Attention 锚点层并入共享组**（否则高分大图批跑会出现复读退化）；同理，用 **NVFP4 KV** 零重训平替可直接无损省下 **`-43.75%`** FA KV 显存（9-crop 立省 `1.89 GiB`，并发 `608 → ~736`）而无需冒跨层共享掉细节的风险！
2. **中层视觉 Token 剪枝位置**：必须放在**首个全局 Full-Attention 锚点层之后**（让文本 Query 先做完一次完整全局看图汇聚再裁背景冗余 Token），且剪枝后必须同步更新调度器的 `estimate_effective_prefill_tokens()` 预算（曾因漏改预算导致剪掉 50% Token 后 `prefill_chunks` 仍卡在 `148` 纹丝不动，修完降至 `66~92` 立省 `500+ ms`！）。
