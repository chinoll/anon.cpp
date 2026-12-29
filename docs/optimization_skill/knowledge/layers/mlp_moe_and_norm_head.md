> [← 返回主状态机](../../SKILL.md) | [同目录：GDN 线性注意力](gdn_linear_attention.md) · [Attention 与 Gated Attn](attention_and_gated_attn.md) | [硬件库：SM120](../hardware/sm120_blackwell.md)

# 模型层知识库：MLP、稀疏 MoE、RMSNorm 与大词表 LM Head 真实调优与踩坑记录

> **真实性声明**：本篇汇总我们在 **256 专家稀疏 MoE（`MiniCPM-V-4.7`, 32.21B 专家参数占全模型 91.5%）**、**Dense MLP 分层混合精度（`Hy-MT3-1.8B`）**、**融合 `RMSNorm + 在线量化`** 与 **120K–248K 大词表 `LM Head`** 上的真实演进数据与踩坑修复。

---

## 1. 稀疏 MoE 层真实三代演进：`99.07 ms` → `10.53 ms` → `7.97 ms`（及 `TILE_M=64` Spill 踩坑）

在 `MiniCPM-V-4.7` 中，40 层 × 256 个 Routed Experts（Top-8）占了全模型 91.5% 参数量，离线全部打包为 NVFP4。真实三代调优记录如下：

1. **第 1 代 V1 标量 SIMT 核（`99.07 ms/step`，占整步 Decode 86.6%！）**：
   - V1 为了先跑通对齐 `transformers`，把 NVFP4 解包到 `float wg[16], wu[16]` 跑 CUDA Core `fmaf`；
   - **病灶**：完全没用 Tensor Core，且读取块 Scale `w_sf` 时跨 128B 步幅只读 1B 引发 8× GDDR7 扇区浪费。
2. **第 2 代 W4A16 Tensor Core 核（`10.53 ms/step`，提速 `9.4×`）**：
   - 改为 `plan_tiles` 单次 Grouped Launch + K-Tiled 权重预排 + 2-Stage `cp.async` + `mma.m16n8k16.f32.f16`；
   - **剩余三大瓶颈**：① 内循环每步仍需软件解包 `FP4 → FP16`；② 提前把全部 `M_CHUNKS` 激活预载进数组 `uint32_t b0[M_CHUNKS], b1[M_CHUNKS]` 占掉 16+ 活跃寄存器；③ Pass 1 写出 FP16 中间激活（体积是 NVFP4 的 3.6×），Pass 2 散射用标量 FP32 `atomicAdd`。
3. **第 3 代 SM120 原生 1,676T W4A4 核（`10.53 → 7.97 ms`，`-24.3%`，Prefill `-31.0%`）**：
   - **真实踩坑（V7 `TILE_M=64` 初版寄存器溢出回退）**：高并发（`B >= 128`）下把 `TILE_M` 从 32 扩到 `64` 可让热专家权重重读减半，但 V7 初版直接放大 `M_CHUNKS=8` 时保留了预载数组 `b0[8], b1[8]`，触发寄存器 Spill 导致回退！
   - **V7.1 / V10 根治组合拳**：
     - 权重 fragment `ag0..3 / au0..3` 载入一次复用给全部 `mc = 0..M_CHUNKS-1`，**删掉 `b0[]/b1[]` 数组改为循环内流式标量临时读取（仅占 3 个寄存器，0 Spill！）**；
     - 切 `SM120` 原生 **`mma.kind::mxf4nvf4.m16n8k64`（1,676T）**，零软件解包，激活 `sm_x` 缩小 3.6×；
     - Pass 1 Epilogue 寄存器内直出 `SwiGLU + NVFP4`（消灭百 MB 中间态）；
     - Pass 2（`k_moe_nvfp4_w4a4_down_scatter`）在 `__syncthreads()` 后**原地将已失效的 8 KB 权重缓冲 `sm_w` 强转为 `float (*sm_out)[8][33]`（+1 padding 零 Bank Conflict）**，排成连续行后由前 16 lane 发 **原生打包 `__half2` `atomicAdd`**，原子事务与 L2 流量减半、冲突直降 **4×**！
     - Shared Expert 放到独立 `cudaStreamNonBlocking` 副流与 Routed MoE 并行重叠（`sh2s`）。

```cpp
// 真实生产核节选（k_moe_nvfp4_w4a4_down_scatter 尾部）：死 sm_w 原地复用 + half2 打包原子
__syncthreads();
float (*sm_out)[8][33] = reinterpret_cast<float (*)[8][33]>(&sm_w[0][0][0]); // +1 padding 消 bank conflict
#pragma unroll
for (int mc = 0; mc < M_CHUNKS; ++mc) {
    if (mc * 8 >= m_len) break;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = nt * 16 + gid, col1 = col0 + 8, m0 = tid * 2, m1 = m0 + 1;
        sm_out[warp][m0][col0] = c0[nt][mc]; sm_out[warp][m0][col1] = c2[nt][mc];
        sm_out[warp][m1][col0] = c1[nt][mc]; sm_out[warp][m1][col1] = c3[nt][mc];
    }
    __syncwarp();
    const int n_col_base = n_block + warp * 32, lim = min(8, m_len - mc * 8);
    for (int ms = 0; ms < lim; ++ms) {
        const float sc = gs * sm_rw[mc * 8 + ms];
        const size_t base = static_cast<size_t>(sm_tok[mc * 8 + ms]) * N + n_col_base;
        if (lane < 16) {
            float v0 = sm_out[warp][ms][lane * 2] * sc, v1 = sm_out[warp][ms][lane * 2 + 1] * sc;
            atomicAdd(reinterpret_cast<__half2*>(moe_accum_fp16 + base + lane * 2), __floats2half2_rn(v0, v1));
        }
    }
    __syncwarp();
}
```

---

## 2. Dense MLP 分层混合精度规律与 `f16` 累加器乱码实录

1. **大 `K` 严禁 FP16 累加**：在 `Hy-MT3-1.8B` (`K=2048`) 曾测过 `mma...f16.e4m3.e4m3.f16` 融合 `Gate+Up+SwiGLU`，微基准虽达 `737 TF`、单步快 `-0.97 ms`，但真权重下直接溢出 `65504` 生成乱码，当场废弃并锁死 **FP32 累加红线**。
2. **分层混合精度（`hybrid_safe`）跨模型实测铁律**：
   - 全模型一刀切 `nvfp4`（连 `L0/L_last`、Attn `QKV/O`、ViT 塔、`lm_head` 全压 4-bit）虽最快，但会让翻译占位符漏损或 ViT `img_feats` 掉点；
   - 按敏感度阶梯（`Router/Norm/Embed > Projector > ViT & L0/L_last > Attn QKV/O >> 中段 MLP/MoE`），只把 **`L1..L30` 的 MLP**（或 35B 的 MoE + LM MLP）压到 **NVFP4**，其余保留 **FP8 / MXFP8**：
     - `Hy-MT3-1.8B` `hybrid_safe`：单步 `32L_GEMM` 从 `12.38 ms → 9.02 ms`，端到端吞吐 **`+22% ~ +33%`**，2,048 条样本占位符保真 **`99.76%`**（配合 `<x0>` 提示词格式后残留率直接清零至 **`0/2048 = 0.00%`**！）；
     - `MiniCPM-V-4.7` `inv_hybrid`：Vision 塔保 MXFP8（`img_feats cos = 0.9902`），LM 与 MoE 走 NVFP4，兼得满血 OCR 精度与单卡 `960` 并发。

---

## 3. `RMSNorm + 在线量化` 真实 `racecheck` WAR 竞态修复

在 `final_rmsnorm_2048_dyn_fp8_kernel` 中，4 个 Warp 把平方和写入 `__shared__ float smem_ss[4]` 并 `__syncthreads()` 算出 `inv_rms` 后，紧接着又把局部 `amax` 写回同一个 `smem_ss[4]`——中间少了一次 `__syncthreads()`，被 `compute-sanitizer --tool racecheck` 与代码审查抓出**快 Warp 提前覆写慢 Warp 尚未读完的 `smem_ss`（WAR 竞态）**！

```cpp
// ❌ 错误：中间无 barrier 直接覆写同一块 smem_ss[4]！
if (lane == 0) smem_ss[warp] = amax;

// ✅ 修复：拆出独立 16 字节 smem_amax[4]，0 额外 __syncthreads() 开销，racecheck 0 hazards！
__shared__ float smem_amax[4];
if (lane == 0) smem_amax[warp] = amax;
__syncthreads();
```

---

## 4. 大词表 `LM Head` L2 驻留分块与确定性 `Chunked Argmax`

面对 `120,818`（Hy-MT3）或 `248,192`（MiniCPM-V4.7）大词表，高并发 `B=768..2048` 若一次性算出整张 `[B, V]` BF16 logits（高达 **`380–540 MB`**），会彻底写穿 96 MiB L2 缓存变成沉重的 GDDR7 往返！
- **真实调优收益**：将 `kVocabChunk` 设为 **`16,384`**（在 `B=768` BF16 下每块仅 **`25 MiB`**、在 `B=2048` 下 **`64 MiB`**，均稳稳装进 96 MiB L2 内不溢出到 DRAM！），按 `for (chunk = 0 .. num_chunks-1)` 轮询执行 `cuBLASLt LM_Head_Chunk → k_chunk_argmax_update`；
- **平局打破确定性铁律**：跨线程/跨 chunk 归约 `(max_val, best_id)` 时，比较条件必须写 `(val > best_val || (val == best_val && id < best_id))`，确保 BF16 同分 logit 下贪心解码 100% 确定性不抖动！
