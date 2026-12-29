> [← 返回主状态机](../../SKILL.md) | [同目录：跨架构指令红线](cross_arch_recon_and_redlines.md) | [关联层库：GDN](../layers/gdn_linear_attention.md) · [Attention](../layers/attention_and_gated_attn.md) · [MLP/MoE](../layers/mlp_moe_and_norm_head.md)

# 硬件架构知识库：NVIDIA Blackwell `SM120`（RTX 5090）真实调优与踩坑记录

> **真实性声明**：本篇每一条硬件结论、吞吐数字与反面踩坑均 **100% 源自我们在 RTX 5090（`SM120 / GB202`, 170 SMs, 96 MiB L2, 31.36 GiB 可用 GDDR7, 标称 `1,792 GB/s`, `575–600W` TDP, CUDA 13.2）上的真实实测与排错日志**，包含正向收益与诚实的负向回退记录。

---

## 1. 真实硅片测绘 vs 白皮书误区：为什么 `MXFP8 (QMMA.SF)` 与 `NVFP4` 才是满血通道？

在早期调优中，NVIDIA 官方消费卡白皮书把“FP8 + FP32 累加”印成了 `419 TFLOPS`（`1024 FLOPs/clk/SM @ 2.407 GHz`）。我们在真机上抓取实际 SASS 指令并做算力+精度双验证后，测出了 `SM120` 真实硅片分级：

| 格式与指令路径 | 实测 SASS / PTX | 真实硬件速率与实测表现 | 真实踩坑与边界结论 |
| :--- | :--- | :--- | :--- |
| **BF16 / FP16（FP32 累加）** | `HMMA.16816.F32` | **真被消费卡砍半**：锁死 `512 FLOPs/clk/SM` ≈ **`209.5 TFLOPS`** | 仅适合极小矩阵、敏感锚点或 Golden 对照 |
| **普通 Per-Tensor FP8（FP32 累加）** | `QMMA.16832` / cuBLASLt 13 `nvjet_sm120_qqtst` | 传统标量 `QMMA` 限 `419 TF`；cuBLASLt 13 `qqtst` 核实测跑到 `1,425 F/clk/SM`（**`563–705 TFLOPS`**） | **仍跑不满硬件上限**（比原生 `QMMA.SF` 低 `12%–29%`） |
| **普通 Per-Tensor FP8（FP16 `FAST_ACCUM=1`）** | `mma...m16n8k32.f16` | 大 M 下约 **`~700–737 TFLOPS`** | **⚠️ 真实乱码事故**：在 `Hy-MT3-1.8B` (`K=2048`) 手写 `Gate+Up` 核时单步虽快 `-0.97 ms`，但真实权激活 `[-448,+448]` 下累加直接溢出 `65504` 吐全篇乱码！**`K >= 2048` 严禁 FP16 累加！** |
| **✅ 块缩放 MXFP8（FP32 累加）** | `kind::mxf8f6f4.block_scale` (**`QMMA.SF.16832.F32.E4M3.E4M3.E8`**) | **完全未限速！** 满血 `2,048 FLOPs/clk/SM`（`@2.407 GHz = 838.2 TF`；纯寄存器微基准 `@2,902 MHz` 实测 **`1,016.7 TF/s`**，零时钟拉伸；600W 满载稠密大矩阵实测 **`622–796 TF/s`**，真实 23-bit FP32 累加 `rel_L2 = 2.62e-7`） | **SM120 上兼顾满速 FP8 吞吐与严格 FP32 累加的唯一正道** |
| **✅ 块缩放 NVFP4（FP32 累加）** | `kind::mxf4nvf4.block_scale` (**`OMMA.SF.16864`**) | `4,096 FLOPs/clk/SM`（标称 **`1,676 TFLOPS`**；真实 `[4096, 9216..12352, 2048]` cuBLASLt 大矩阵实测 **`1,387–1,449 TFLOPS`**！） | **SM120 绝对算力王牌**（注意：单条 MMA 双操作数必须同为 FP4 才走 1,676T；若一边 FP8 一边 FP4 会回落到 `mxf8f6f4` 838T 速率） |

**架构硬边界（实测血泪）**：
- `SM120` **物理上没有** B200 (`SM100`) 的 `tcgen05.mma` / TMEM、**没有** H100 (`SM90`) 的 `wgmma`、也**没有** 2-CTA Cluster Multicast；所有自定义 Tensor Core 核全部基于 Warp 级 `mma.sync.aligned` 编写。
- 编译块缩放指令必须写 **`-gencode=arch=compute_120a,code=sm_120a`**（漏掉 `a` 在 `ptxas` 直接编译失败）。

---

## 2. `MXFP8` vs `FP8` vs `NVFP4` 在两套真实模型上的正反调优记录（不夸大、不隐瞒！）

### 记录 A：35B 多模态模型（`MiniCPM-V-4.7`，大矩阵 `M=1024..4096, N=9216..17216`）—— **MXFP8 与 NVFP4 全面大胜**
1. **单 Shape cuBLASLt 实测摸底（GPU 7）**：
   - `Vision Merger l1 [1024, 17216, 4608]`：普通 FP8 (Top-8) `240 µs (678 TF)` → **MXFP8 `220 µs (737 TF)`** → **NVFP4 `117 µs (1,387 TF)`**；
   - `Prefill gdn_in [4096, 12352, 2048]`：普通 FP8 `294 µs (705 TF)` → **MXFP8 `260 µs (796 TF)`** → **NVFP4 `144 µs (1,440 TF)`**；
   - `Prefill fa_qkv [4096, 9216, 2048]`：普通 FP8 `222 µs (697 TF)` → **MXFP8 `197 µs (784 TF)`** → **NVFP4 `107 µs (1,449 TF)`**。
   - **关键踩坑发现**：如果开独立量化核，动态 MXFP8/NVFP4 量化本身要花 `39–48 µs`，差点把 MXFP8 省下的 `25–34 µs` 吃光！**把 `128×4` Swizzled 块量化直接内联进前置 `LayerNorm / RMSNorm / GELU / SwiGLU / GDN-Decode / FA-Gate` 出口（零全局 amax、零中间 BF16 落盘）后，加速红利才 100% 兑现！**
2. **端到端整网实测（`B=496` `448×448` / `B=368` `9-crop`）**：
   - `V5` 普通 Per-Tensor FP8：`86.31 img/s`（`17,462 tok/s`）| 9-crop `23.29 img/s`（`vision = 5.81 s`）；
   - `V6 mxfp8`（274 个非专家投影全切 MXFP8）：**`91.34 img/s`（`17,864 tok/s`, `vision 896 → 688 ms`）** | 9-crop **`25.86 img/s`（`vision 5.81 → 4.57 s`）**，且 **`img_feats cos=0.9902` 及 `layer_0/3/39` 精度全部优于普通 Per-Tensor FP8**（块级 32 元素指数比整张量单标量更抗离群值）！
   - `V6 nvfp4 / inv_hybrid`（Vision 保 MXFP8 保 `cos=0.990+` OCR 精度，LM 走 NVFP4）：进一步冲上 **`99.87+ img/s`** 并省出 `1.47 GB` 显存扩并发！

### 记录 B：1.8B 翻译模型（`Hy-MT3-1.8B-FP8`，小维度 `K=2048`）—— **全 `127` 无损 MXFP8 技巧与诚实的端到端权衡**
- **无损复用官方 Per-Tensor FP8 权重的 `d_sf_ones_ue8m0` 技巧**：官方权重是静态 Per-Tensor FP8，重定量会有二次损失。我们只分配了一张**全填 `127` (`0x7F`, 即 $2^{127-127}=1.0$) 的 `2.3 MiB` 共享 `UE8M0` Scale 表 `d_sf_ones_ue8m0`** 给所有 FP8 权重共用，原标量 `w_scale` 传给 `cuBLASLt` 的 `alpha`，激活侧在线直出 `VEC32_UE8M0`——**零权重精度损失直接解锁 `QMMA.SF`**！
- **诚实实测结果（`hybrid_safe_mx8` vs `hybrid_safe`）**：
  - 在满载大 Batch `B=2048` 单步 Profile 上：`hybrid_safe_mx8` 确实把单步从 `18.59 ms` 压到了 **`18.43 ms`**（`32L_GEMM` 从 `9.19 ms → 8.84 ms`，快 `-0.35 ms`）；
  - **但在 `N=4096` 连续批处理端到端墙钟上**：`hybrid_safe_mx8` 实测 `307.50 cap/s`，反而比保留静态 Scale FP8 的 `hybrid_safe`（`311.46–315.01 cap/s`）**略慢 ~1.3%**！根因是在 1.8B 窄 `K=2048` 的中低 Batch 爬坡/尾波区，动态计算 32 元素 `UE8M0`（多 1 次 shuffle + Swizzle Scale 写）的微小开销超过了小矩阵 `QMMA.SF` 省下的几微秒。因此生产版我们**实事求是保留了 `hybrid_safe`（`L1..L30 MLP` NVFP4 + 其余静态 FP8）**！

---

## 3. SM120 块缩放 `128×4` Swizzle 代码、PTX 模板与 6 个真实底层踩坑

### 3.1 硬件 `128×4` Swizzle 偏移与已验证 PTX 封装
`cuBLASLt` 的 `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`（MXFP8）与 `VEC16_UE4M3`（NVFP4）均要求 Scale 按 `128 行 × 4 K-块 = 512B` Tile 交错存储：

```cpp
inline __host__ __device__ int64_t sm120_sf_offset_128x4(int row, int k_blk, int num_k_blks) {
    int num_k_tiles = (num_k_blks + 3) >> 2;
    return static_cast<int64_t>(row >> 7) * num_k_tiles * 512
         + static_cast<int64_t>(k_blk >> 2) * 512
         + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (k_blk & 3);
}

// 838 TFLOPS MXFP8 (m16n8k32, FP32 accum, UE8M0) — 必编 -arch=sm_120a
__device__ __forceinline__ void sm120_mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32"
        ".row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "n"(uint16_t(0)), "n"(uint16_t(0)),
          "r"(scale_b), "n"(uint16_t(0)), "n"(uint16_t(0)));
}

// 1,676 TFLOPS NVFP4 (m16n8k64, FP32 accum, 4x UE4M3 packed in uint32_t) — 必编 -arch=sm_120a
__device__ __forceinline__ void sm120_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"
        ".row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "n"(uint16_t(0)), "n"(uint16_t(0)),
          "r"(scale_b), "n"(uint16_t(0)), "n"(uint16_t(0)));
}
```

### 3.2 我们在 RTX 5090 (`SM120`) 上亲手踩过的 7 个底层专属大坑

1. **【致命 NaN 炸弹】MXFP8 与 NVFP4 共享激活 Scale Buffer 引发 `0x7F` 编码碰撞！**
   - 在 MXFP8 (`UE8M0`) 中，缩放因子 `1.0` 的字节编码是 **`0x7F` (`127`)**；而在 NVFP4 (`UE4M3 / E4M3`) 中，**`0x7F` 恰好代表 `NaN`（指数与尾数全 1）**！
   - V6 初版为了省几 MB 显存让混合精度的 MXFP8 层和 NVFP4 层复用同一块 `act_sf` 缓冲，结果 `128×4` Padding 区残留的 MXFP8 `0x7F` 被下一层 NVFP4 Tensor Core 读入后直接整块污染成 **`NaN`**！
   - **铁律**：必须物理隔离为两块独立缓冲 `act_sf_mx`（初始化为 `0x7F`，在线写出钳位 `[1, 253]` 禁写 `0xFF`）与 `act_sf_fp4`（初始化为 `0x00`，`fminf(..., 448.0f)` 禁写 `0x7F/0xFF`）！
2. **【维度非整除拒绝执行】ViT `4304` 与词表 `248144` 未对齐 32/64**：
   - `MiniCPM-V-4.7` 视觉 MLP 中间维为 `4304`（`4304 % 32 == 16`，既不满足 MXFP8 block-32 也不满足 NVFP4 K-64 对齐），词表 `248144` 亦非 64 对齐。离线打包时将权重零填充到 **`4352`** 与 **`248192`** 后一次跑通全套块缩放 cuBLASLt。
3. **【575W/600W 功耗墙、推理 `J/TF`（每 TFLOP 焦耳能耗）优化与 170-SM 波次量化】**：
   - **硅片比特翻转功耗基线（为什么 Prefill 大矩阵满载算力远低于冷测？）**：在同一 `11008×4608×12288` MXFP8 大矩阵核上锁频 `1800 MHz` 实测：全 `0` 输入仅 **`148.6 W (0.273 J/TF)`**（解锁直冲 `2505 MHz / 802.9 TF`），全 `1.0` 升至 `303.2 W`，真实高斯分布升至 `391.8 W (0.728 J/TF)`，全随机字节翻转暴涨 **3.51×** 至 **`522.1 W (0.970 J/TF)`**（解锁被 575W 墙硬压到 `1875 MHz`）。**双态测量铁律**：先锁频（`nvidia-smi -lgc 1800,1800`）测纯净 `ΔW / Δ(J/TF)`，再解锁 TDP 热稳态跑 5s 测换回的 MHz——在撞满功耗墙的 Prefill / 高并发大 GEMM 上，每省 `~25–30 W` 数据翻转功耗可换回 **`+80 ~ +100 MHz`** 主频！
   - **前向 `Dual-B / Dual-N 256t (128×256)` 与内循环降翻转**：前向同输入双投影（如 `FWD DualGateUp+SwiGLU`、`Attn FWD Q+Gate`）及单矩阵相邻两列 `128`-tile（`Dual-N 256t`, `N % 256 == 0`）在单 CTA 内只读 1 遍输入激活 `A` 喂双列权重 `B`，把 `A` 侧 TMA + SMEM + `ldmatrix` 翻转功耗砍半（实测 `Attn FWD Dual-B Q+Gate` 锁频省 **`-33.0 W` (`J/TF -3.1%`)**、解锁涨频 **`+112 MHz`**；`Qwen3.5-4B` 纯前向 32 层 `Dual-GateUp+SwiGLU / Dual-N` 净省 **`-116.2 ms`**；注：扩到 `Tri-N 128×384` 因挤压 Stage/寄存器实测反慢）。在推理自定义核中也同样生效：`MiniCPM-V-4.7` MoE V5 激活保持原生 FP16 砍掉 K-loop 内每步 **`~8.37 亿次`** `BF16→FP16` ALU 翻转，GDN V5 无取模 3 槽 Ring Buffer 砍掉 **`67%`** 状态写翻转、`uchar4/uint16_t` 合并访存砍掉 **`4×`** `LDG/STG`。
   - **~10 行翻转 CTA 光栅轴（`GROUP_M → GROUP_N`）+ `Serpentine` 锁死 96 MiB L2**：纯前向推理 `FWD_DualGateUp` 用 `GROUP_M=8` 时单组工作集（`101 MiB`）超出 `96 MiB L2`；翻转为 `GROUP_N=2` 将活跃权重切片压到 `2.25 MiB` 后，锁频直接省 **`-42.8 W` (`502.9 → 460.0 W`, `J/TF -9.58%`)**、解锁涨频 **`+143 ~ +158 MHz` (`+7.32% ~ +8.10%`)**；`GatedRes W_down` 收紧 `GROUP_M=8 → 4` 涨频 `+68 MHz (+3.10%)`，加 2D 蛇形扫描（`Serpentine`）再赢 `+0.5%`。
   - **⚠️ 推理 `J/TF` 反面踩坑（未撞墙的核省瓦不提速）**：Decode 阶段的低 M 带宽核与 RMSNorm / 门控等轻量核稳态功耗通常 `< 500 W < 575 W`、主频已跑满 `2850+ MHz`——实测在这类未撞墙核上改 `uint4` SMEM 合并即便真省了瓦数，墙钟收益也是 **`0.0 ms`**；若为省功耗压低了 Occupancy 反而会直接变慢。**降 `J/TF` 换主频严格只用于撞满 TDP 降频的 Prefill / 大 Batch 重核！**
   - **170-SM 波次对齐与 `Tail-Split`**：5090 共 **`170` 个 SM**，前向 `W_o / W_down` 在 `1728 = 10×170 + 28` 尾波上实测吃 `+8.2%` 尾波惩罚（开启 `tail_split_s=6` 填平赚 `-26.8 ms`）；在 `MiniCPM` 高并发推理扫批中也实测观察到 `B=896 (34,297 tok/s) → B=928 (34,057 tok/s，掉速！) → B=960 (34,487 tok/s)` 的波次对齐抖动！
4. **【L2 缓存提示与 Pinning 过犹不及】**：
   - 对 **32B 非整行转置写** 加 `st.global.cs` 流式提示，因提前逐出未拼满的 128B L2 缓存行造成 GDDR7 写放大，实测**反慢 `-7.09%`**（叠 `ld.global.cs` 暴跌 **`-17.69%`**）；
   - V7 曾把 L2 Persistence Window 贪多设到 **`36 MiB`**（占 96 MiB L2 近 40%），反而挤占了权重/KV 正常 L2 空间导致回退；V7.1/V10 收缩到只钉最热的 **`7.7–9.3 MiB`** 激活前缀后，100% 命中正向加速！
5. **【同地址近距 `LDG → STG` 7.2× 硬件停顿】**：
   - 消费完累加缓冲 `LDG.E.128 [R46]` 后仅隔 4 条指令顺手 `STG.E.128 [R46], RZ` 原地清零，直接触发 SM120 LSU 硬件同址冒险，单核耗时从 **`0.315 ms` 暴涨至 `2.274 ms`（慢 7.2×）**！跨大步幅清零改回独立线性 `cudaMemsetAsync`（实测 `1,636 GB/s`）更快。
6. **【动态下标 `lut[16]` 掉 Stack 与 `288t` 9-Warp Spill】**：
   - 局部 `constexpr uint16_t lut[16]` 动态下标解码 FP4 被 `ptxas` 扔进 32B Local Stack（每元素多一条高延迟 `LDL`），换硬件 `__nv_cvt_fp4x2_to_halfraw2` 清零；
   - `288t`（9-Warp）TMA 核未配 `setmaxnreg` 让渡生产者寄存器，双累加器暴 Spill 掉速 **`-34.7% ~ -39.1%`**（`534 → 336 TF`），改 `256t` 8-Warp 0 Spill 即愈。
7. **【小 Batch `BS=1` 四大实测陷阱：`128×4` SF 8× 放大、重 SFU 跨块复制、`888 B` 栈溢出与 `510` 块原子栅栏争抢 vs 硬件 `PDL`】**：
   - 在 `Hy-MT3-1.8B` (`BS=1`) 实测中，单核 `LM Head`（`680` blks × `256t` = `4` blks/SM = `32` warps/SM）已跑出 **`1,716 GB/s`（96% GDDR7 峰值）**，而整网曾被四个具体坑卡死：
     1. **占用率不足**：仅开 `170` blocks（`1` blk/SM、`9–12` warps/SM）带宽卡死在 `~1,020 GB/s`（`57%`），提到 `3–4` blks/SM（`24–36` warps/SM）立回满带宽；
     2. **重 SFU 跨块复制**：把 `SiLU(6144)` 融进 `1,024` 个 Down block 导致单层 630 万次 `__expf`，`Down` 暴涨至 **`463 µs`**（降速 `3×`）；拆成单 CTA `<<<1, 384>>>` 写 `12 KB` L1/L2 `half2` 解决；
     3. **`128×4` Swizzled SF 步进 `8×` 放大**：GEMV 32 个 lane 按 `k_tile` 步进读 swizzled SF 时每 lane 跨 `+512 B` 落入不同 32B DRAM 扇区，触发 `8×` 读放大；加载期反重排成行主序线性副本（1.8B 模型仅 `~70 MB`）后合并为单条 `128B` 读；
     4. **单地址 `atomicAdd` Megakernel 翻车 vs 硬件 `PDL`**：全网 `510` 块持久化 Megakernel 初版因 `__launch_bounds__(256, 3)` + 大局部数组触发 **`STACK: 888 B`**（带宽跌至 **`674 GB/s`**），清零局部数组后又暴露 **`510` 块争抢单条 L2 缓存行 `atomicAdd` × 258 次（约 `4.0 µs`/栅栏）** 导致整步仅 `520 tok/s`；最终切回零栈溢出（`STACK == 0`）+ SM120 硬件 `PDL`（`griddepcontrol`）+ 线性 SF + 64-block Split-KV + 小 Batch W4A16，实测达到 **`665.7 tok/s` GPU / `633.4 tok/s` HTTP**。

```cpp
// ❌ SM120 反例：510 块单地址 atomicAdd 全网栅栏（170-SM 争抢单条 L2 行 -> 实测 ~4.0 us/次，整步跌至 520 tok/s）
__device__ __forceinline__ void bad_grid_barrier_sm120(uint32_t* cnt, uint32_t& sense, uint32_t num_blks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        uint32_t target = sense + num_blks;
        atomicAdd(cnt, 1u);
        while (true) {
            uint32_t cur;
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(cnt) : "memory");
            if (cur >= target) break;
        }
    }
    sense += num_blks;
    __syncthreads();
}

// ✅ SM120 推荐：零 STACK 溢出分核 + 硬件 PDL（先预取只读权重/线性 SF，再 griddepcontrol.wait）
template <typename Kernel, typename... Args>
inline void launch_pdl_sm120(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{grid, block, 0, stream, &attr, 1};
    cudaLaunchKernelEx(&cfg, k, args...);
}

__global__ void good_pdl_nvfp4_gemv_small_batch(
    const uint4* __restrict__ W, const uint32_t* __restrict__ sf_lin,
    const __half2* x_h2, __nv_bfloat16* Y
) {
    // 1. 在 wait 前预取只读权重与行主序线性 SF（100% 合并 128B 读，掩盖前核尾波）
    uint4 w0 = __ldg(W + threadIdx.x * 2), w1 = __ldg(W + threadIdx.x * 2 + 1);
    uint32_t sw4 = __ldg(sf_lin + threadIdx.x);
    asm volatile("griddepcontrol.wait;");              // 2. 硬件等待前核写完 x_h2
    // ... 用 w0/w1/sw4 与 x_h2 完成 HFMA2 点积并写回 Y ...
    asm volatile("griddepcontrol.launch_dependents;"); // 3. 提前放行下一依赖核启动
}
```
