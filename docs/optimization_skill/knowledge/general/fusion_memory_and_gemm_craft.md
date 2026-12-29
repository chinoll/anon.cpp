> [← 返回主状态机](../../SKILL.md) | [同目录：Profiling/SASS/排障参考](profiling_sass_and_debug_ref.md) | [调用方：Playbook A](../../workflows/playbook_a_memory_and_fusion.md) · [Playbook B](../../workflows/playbook_b_gemm_and_compute.md)

# 通用工艺知识库：Kernel Fusion、SMEM/L2、寄存器悬崖与手写 GEMM 工艺

> **按需加载说明**：本篇汇总与具体硬件型号解耦的通用 CUDA 融合核与定制 GEMM 微架构工艺。在 **Playbook A** 或 **Playbook B** 准备落码、或排查带宽低/Spill/Bank Conflict 时按节查阅。

---

## 1. 两大融合核黄金线程映射模板

1. **Row-per-Block / Row-per-Warp 模板**（适用：`RMSNorm / LayerNorm / Softmax / Gate+Quant / Chunked Argmax / 跨层残差归一化量化`）：
   - 1 个 Block（`128` 或 `256` 线程）包揽 1 行 `D`，全员 **128-bit `uint4`** 单遍加载进线程私有寄存器，整行只读 **1 次 HBM**；
   - 两级归约：线程内累加 → Warp 内 5 步 `__shfl_xor_sync` → 仅 4–8 个 Warp 写极小 `float smem[8]` 做 1 次 `__syncthreads()`；
   - 归一化结果停留在寄存器里在线直出目标量化格式，**零中间 BF16 落盘**。
2. **Tile-per-Block 模板**（适用：`GEMM Epilogue / FlashAttention / Grouped MoE / Chunkwise WY`）：
   - 1 个 CTA 负责一块 `BM × BN` 输出，累加器全程驻留寄存器 fragment；
   - **死 SMEM 原地复用**：主循环结束、权重/输入 SMEM 生命周期终止后，通过 `union` 或 `reinterpret_cast` 原地复用为 Epilogue 输出整理与 Warp 合并缓冲（加 `+1/+4` 列 Padding 消 Bank Conflict），**0 额外 SMEM 开销**。

---

## 2. 在线块量化、单读双吐与原子降噪

- **在线块量化（Inline Block-Quantization）**：Norm / SwiGLU / Gated Attn / MMA Epilogue 出口按量化块粒度在 Warp 内用 `__shfl_xor_sync` 求块 `amax`，调硬件打包转换指令并当场按目标 GEMM 布局写出 Swizzle Scale，消灭独立量化/重排核。
- **单读双吐（Single-Read Multi-Format Fan-Out）**：同一份归一化输出需喂给两种不同精度下游（如 MoE 的 FP16 Router + 低比特 Experts）时，单遍读入 `x` 在寄存器出口同步写出两份格式，HBM 读流量砍半。
- **Stride 原位直读（Zero-Copy Stride Read）**：Gated Attention 的 `Gate` 横向拼进 QKV GEMM，后续核按 `row * stride + gate_off` 原位直读，**绝不拷出独立 `d_gate_`**。
- **死 SMEM 整理 + 原生 `half2` 原子 / 分片归约**：MoE Pass 2 先把分散的 MMA 累加器写入死权重 SMEM（+1 padding 零 bank conflict）排成连续行，再用前 16 lane 发 **原生打包 `half2` `atomicAdd`** 命中单条 128B L2 缓存行（实测 L2 原子冲突降 4×、写流量减半）；高争抢全局累加进一步用 **Warp SMEM 归约 + 16 路分片缓冲** 可将 L2 原子争抢砍掉 `64×`。
- **去物化广播（L2 小表索引直读替代百 MB 级广播张量）**：当条件向量/嵌入只需按 `cid / slot` 广播到全 batch 时，严禁提前 `index_select / expand` 物化出百 MB 级 HBM 张量——直接在消费核内按索引读取常驻 L2 的小表（如 `1.3 MB` L2 命中替代 `111 MB` HBM 读，零额外显存且大幅降 `J/TF`）。
- **砍内循环比特翻转与冗余 ALU（降低 `J/TF`）**：① 激活在进 K-loop 前保持目标 MMA 原生格式（如提前存 FP16 砍掉 K-loop 内每步数亿次 `BF16→FP16` 转换）；② 用硬件双路打包转换（如 `__nv_cvt_float2_to_fp8x2`、`__nv_cvt_fp8x2_to_halfraw2`、`__nv_cvt_fp4x2_to_halfraw2`，旧架构无硬件指令时用 `__byte_perm` 寄存器 8B 表）替代软件标量循环或 `lut[16]` Local Stack；③ 滑动窗口状态改无取模 Ring Buffer（砍 `67%` 滚动写与比特翻转），窄比特状态打包为 `uchar4 / uint16_t` 合并读写（砍 `4×` `LDG/STG` 指令）。

---

## 3. SMEM / L1 / L2 Cache 精确规划

1. **单 Block SMEM 硬预算**：
   $$\text{SMEM}_{\text{per\_block}} \le \left\lfloor \frac{\text{SMEM}_{\text{max\_per\_SM}}}{N_{\text{blk}}} \right\rfloor$$
   通过 `union` 复用互斥阶段 SMEM 跨过 `1 → 2 CTA/SM` 阈值，实测常带来 `20%–27%` 直接提速。
2. **SMEM 准入红线与 Cycle-0 寄存器直取**：SMEM 只放**跨线程协作或复用 $\ge 2$ 次**的数据；对于每线程只消费 1 次的数据（如逐通道卷积核或门控偏置），直接在 Kernel 入口 **Cycle-0 发起向量/流式加载直进寄存器**，用前置计算掩盖访存延迟，直接省掉 SMEM 写 + 读 + 1 次 `__syncthreads()`！多级流水默认 **2-Stage 双缓冲**。
3. **零 Bank Conflict（按目标硬件片上存储 Bank 数 × 位宽参数化，切忌跨架构硬套）**：先核对 `hw_spec.json` 与目标架构手册（如 NVIDIA `SM70–SM120` 为 `32 Banks × 4B = 128B`，`SM90+` TMA/WGMMA 另需按 16B 原子粒度配硬件 `32B/64B/128B Swizzle`；AMD LDS 视 CDNA/RDNA 架构分为 `32` 或 `64 Banks × 4B`；Intel SLM / 昇腾 UB / Apple Threadgroup 亦各有对齐规则），再选择：① Padding 法（令行跨距与 Bank 数互质，如 NVIDIA 下 `float sm[8][33]`、`uint8_t sm_vt[72][64 + 16]`）；② XOR Swizzle 法（0 额外 SMEM：`col_phys = col_log ^ (row & (banks_per_row - 1))`）。
4. **L2 分层作战（严格参数化到本卡 `l2_effective_mib`）**：
   - ① 写完立刻重读的临时块（如 `LM Head` 词表切片、去物化索引小表）严控在 `hw_spec.json` 实测 `l2_effective_mib` 以内；
   - ② 大 GEMM 计算单组工作集选定 `GROUP_M` 或 `GROUP_N` 驻留 L2，并开启 **2D 蛇形扫描（`Serpentine`）**；
   - ③ 大 L2 架构（`>= 32 MiB`）仅对最高频小热区（`< 10%–15% L2`）开启 Persistence Pinning（小 L2 卡禁用，大 L2 卡贪多钉 `>30%` 也会挤占权重/KV 导致端到端倒退）；
   - ④ **跨架构写缓存红线**：非整条 Cacheline（如 32B 转置散写 < 128B）严禁乱加 `.cs`（Cache-Streaming）流式写提示，否则会迫使 L2 提前逐出未拼满的脏扇区触发 DRAM 写放大；消费完同地址全局缓冲后避免紧邻（`< 8` 条指令内）原地写零，优先拉开指令间距或改用满带宽线性 `Memset`。
5. **混合量化格式的 Scale 缓冲编码隔离**：当同一模型混用两种低比特块缩放格式时，先核对双方特殊值编码（如某格式的 `1.0` 编码 `0x7F` 在另一格式中可能恰好代表 `NaN`），存在编码冲突时**必须物理隔离激活 Scale 缓冲池**，严禁跨格式复用同一块带 Padding 的 Scale 内存。

---

## 4. Register Spill、Stack Spill 与寄存器占用率悬崖

$$\text{Active CTAs/SM} = \min\left(\text{MaxCTAs}, \left\lfloor \frac{\text{Regs}_{\text{per\_SM}}}{\text{align}_{256}(\text{Regs/Thread} \times 32) \times (\text{Threads/CTA} / 32)} \right\rfloor\right)$$

- **`STACK > 0` 排雷**：① 局部小数组/LUT 运行期动态下标（改 `#pragma unroll` 常量化或硬件转换/`__byte_perm`）；② 辅助函数漏 `__forceinline__`。
- **`Spill > 0` 或跨悬崖排雷**：① 砍内循环预载大数组（如 `b0[8], b1[8]` 改流式标量临时读取，省 16–24 regs）；② 缩窄活变量精度（如离线 FP16 权重 + `__hfma2` 省掉 FP32 临时态）；③ 外层大 K-loop 设 `#pragma unroll 1` 防激进 Load Hoist 爆 255 regs；④ Warp-Specialized 核配齐 `setmaxnreg` `[SM90+]`。

---

## 5. 无效显存读写五步刑侦与三条反融合红线

- **五步刑侦**：① 算理论最少字节 $\text{Bytes}_{\text{ideal}}$ 与 $\text{Bytes}_{\text{excess}} = \text{BW} \cdot t - \text{Bytes}_{\text{ideal}}$；② 拉层内张量生命周期表，专杀短命唯一消费张量、同张量重复读与 `D2D memcpy/memmove/split/transpose`；③ 查 SASS 非合并 8× 扇区浪费、Spill、CAS 自旋与 `.cs` 写放大；④ 查调度碎片 Prefill 批数与死 Padding 槽（必置 `kv_pid = -1` + `dummy_page`）；⑤ 互斥缓冲合并进 256B 对齐 `ScratchArena`，**严禁在独立副流上动态分配大张量引发主计算流 `Allocator Retry`**。
- **三条反融合红线**：① 跨过寄存器占用率悬崖或诱发内循环 Spill；② 为迎合融合布局而新增全量非合并重排写回核；③ 手写朴素核强行吞掉大尺寸规整 Dense GEMM。

---

## 6. 手写定制 GEMM 的八条通用工程工艺

1. **三级数值验证**：单原子 MMA 尺寸 → 多 Warp 多 K-Tile → 奇数尺寸 `M=17, 51, 137` + `memcheck/racecheck` 0 错。
2. **静态权重与 Scale 离线预打包**：初始化期按 MMA fragment 顺序预排，热循环 `uint4`/`cp.async` 一次到位，SASS 0 条 `PRMT`。
3. **流式标量读操作数**：权重 fragment 留寄存器复用给全部 `M_CHUNKS`，激活按 `mc` 流式标量加载。
4. **SMEM 双缓冲 + 硬件零填充谓词**：K-loop 内严禁 `if` 越界分支，`SM80+` 用 `cp.async` 的 `src_bytes = in_bounds ? 16 : 0` 硬件清零。
5. **K-Loop 三板斧**：Prologue 发起 `stages-1` 级异步加载 → Main Loop（外层 `#pragma unroll 1`，内层小 `k_sub` `#pragma unroll` 密集发 MMA）→ Epilogue 复用死 SMEM。
6. **块缩放合并加载**：随权重 `cp.async` / `LDS.32` 合并载入，绝不内循环 1 字节 `LDS.U8` 零散读 Scale。
7. **Grouped MoE 动态 `TILE_M`**：低 B 用 `TILE_M=16/32` 保波次饱满；高 B (`>=128`) 切 `TILE_M=64` 减半热专家权重重读。
8. **功耗墙受限时采用 `Dual-B / Dual-N` 单读 `A` 喂双列 `B` + 光栅轴 L2 驻留翻转（`J/TF` 优化）**：先锁频测 `Δ(J/TF)` 再解锁 TDP 测主频回升——不仅双投影可共享 `A`，单矩阵（`N % 256 == 0`）也能单 CTA 读 1 遍 `A` 喂相邻两列 `128`-tile `B`（或翻转 `A/B` 让大矩阵走 2× 复用侧），并选择 `GROUP_M` vs `GROUP_N` 使单组工作集 `< L2 容量`（注：仅对撞满 TDP 降频的重核有效；终局热稳态打不赢调优后的 `cuBLASLt` 就果断换回库，绝不恋战）。

---

## 7. 小 Batch（$M \le M_{\text{cross}}$）极低延迟推理专用工艺与实测踩坑

> **适用场景与判别标准**：单流极低延迟或小并发 Decode。边界 $M_{\text{cross}}$ **不硬编码，以 Phase 0 实际 GPU 探测（`hw_spec.json` 持续带宽、向量 FMA 算力、Tensor Core pad 粒度）与实测微基准交叉点 `t_small_batch_gemv(M) < t_tc_gemm(M)` 为准**（Roofline 预估 $M_{\text{ridge,vec}} = \frac{\text{TFLOPS}_{\text{FP16\_vec}} \cdot \text{BytesPerWeight}}{2 \cdot \text{BW}_{\text{sustained}}}$）。所有小 Batch 核统一命名为 `*_small_batch_*` 并与大 Batch 分轨路由（下列实测案例均基于 **RTX 5090 / SM120**，迁移到其他硬件时按 `hw_spec.json` 实测重标定）。

1. **高占用率无波尾映射（按目标卡实测调足 `warps/SM`，杜绝 `1 CTA/SM` 低 MLP）**：
   - 带宽极限吞吐需满足 Little's Law（在途字节 $\ge \text{BW}_{\text{per\_SM}} \times t_{\text{DRAM}}$）。以 RTX 5090（`170` SM / `1,792 GB/s`）为例，仅开 `170` blocks × `9–12` warps/SM 带宽卡死在 `~1,020 GB/s`（`57%`），提到 `3–4` blocks/SM（`24–36` warps/SM，网格为 `sm_count` 整数倍）后单核 `LM Head` 直接跑出 **`1,714 GB/s`（96% 硬件理论峰值）**；其他显卡按 `hw_spec.json` 的 `sm_count` 与延迟探测确定驻留块数。
2. **动态 `amax` 缩放防 FP16 `HFMA2` 溢出（反例：固定缩放触发 `Inf/NaN` 乱码）**：
   - 跳过激活量化、把 `RMSNorm` / `SiLU(gate)*up` 直接以 `half2` 写入 SMEM 喂给 `__hfma2` 时，SwiGLU 与 Final Norm 的通道 outlier 峰值常超 `1,000+`，用固定除数（`/16` 或 `/64`）会在乘以 FP8(`448`)/NVFP4(`6`) 后直接冲破 FP16 上限（`65504`）导致整行 `Inf`/早吐 EOS。
   - **铁律**：在 SMEM 归约阶段顺带求 `tot_am = max(|x|)`，按 `target_peak / max(tot_am, 1e-6)`（FP8 取 `4.0`，NVFP4 取 `8.0`）把激活归一化进 `[-target_peak, +target_peak]`，写回前再乘回 `tot_am / target_peak`，数学上 100% 免疫 FP16 溢出。
3. **重 SFU 算子严禁跨数百 CTA 重复融合（RTX 5090 实测反例：`1,024` CTA 融 `SiLU` 暴涨至 `463 µs`）**：
   - `RMSNorm(2048)` 仅需 1 次 `rsqrtf` + `8 KB` L2 读，融进 `510–680` 个 GEMV block 几乎零成本；
   - 但 `SiLU(6144)` 含 `6,144` 次 `__expf` + 除法 + `24 KB` 读，若在 `1,024` 个 Down block 中重复计算，单层高达 **630 万次 SFU 指令（每 token 2 亿次）**，直接把 Down 拖慢 `3×`！正确做法：**单 CTA（`<<<1, 384>>>`）算 1 遍 `SiLU → 12 KB L1/L2 常驻 half2`**，紧接 **零 SMEM、36 warps/SM 的 Split-K Down GEMV**（`__ldg` 直读 L1）。
4. **低比特块缩放 `128×4` Swizzle 的 `8×` 扇区放大陷阱与线性 SF 缓存**：
   - Tensor Core `128×4` swizzled Scale Factor 布局中，同一行相邻 `k_tile` 地址间隔 **`+512` 字节**；小 Batch GEMV 若让 32 个 lane 沿 K 维步进直读 swizzled SF，每个 lane 落入不同 32B DRAM 扇区，触发 **`8×` 显存读放大**（实测直接把 NVFP4 `Gate+Up` 和 `Down` 有效带宽腰斩！）。
   - **解法**：加载期用 `< 0.5 ms` 核把 NVFP4 Scale Factor 离线反重排为一份极小的行主序线性副本（1.8B 模型仅 `~70 MB`），让 GEMV 32 个 lane 用单条合并 `uint32_t`（1 条 128B 缓存行）读完一整行 SF，彻底消除 8× 读放大；大 Batch 仍走原 swizzled SF 喂 Tensor Core，互不干扰。
5. **小 Batch Decode Attention 必须 Split-KV（反例：仅开 `num_kv_heads = 4` 个 CTA 闲置 97.6% SM）**：
   - `BS=1` 下常规 `dim3(num_kv_heads, 1)` 仅启动 `num_kv_heads` 个 CTA（如 4 个），在高 SM 数卡上会闲置绝大部分 SM（如 170-SM 卡闲置 166 张，实测占整步耗时 `17%–30%`）；更不能用极少 CTA 跑标量逐 token 循环。
   - **解法**：采用 **两段式 Split-KV（`dim3(num_kv_heads, 16)` = `64` blocks × 4 warps 并行扫页 + `<<<num_q_heads, 128>>>` 合并直出非量化 BF16）**，把 KV 并发度放大 `16×` 并顺带消灭 Attention → `O_proj` 的激活量化损失。
6. **零落盘单网格融合 `Final RMSNorm + LM Head + Argmax`**：
   - `BS=1` 下大词表（如 `120,818`）切 chunk 写 logits 再做 Argmax 既浪费写带宽又多出十余次启动；改为多块/SM（如 `680` blocks × `256` thr）单网格融合 Norm + GEMV + 块内 Argmax，仅写回每块 1 个 `(val, id)` 经 1 个 CTA 终极归约，零 logits HBM 写，在 RTX 5090 上实测稳跑 **`1,716 GB/s`（96% 硬件理论峰值）**。
7. **突破 CUDA Graph 多核栅栏墙：单次启动全网持久化 Megakernel 与 `STACK == 0` 铁律**：
   - **栅栏墙诊断**：当单核 `LM Head` 已打到 `90%+` 显存峰值、但整网有效带宽仍卡在 `~50%` 时，按目标卡实测单核栅栏开销估算 `内核启动数 × t_barrier`（以 RTX 5090 / SM120 为例，即使在 CUDA Graph 内单次硬件栅栏仍约 `2.5–3.0 µs`，`259` 次启动光栅栏就会吃掉 `~725 µs`）。
   - **持久化 Megakernel 四条工程铁律**：
     1. **严防死锁的动态驻留探测**：`init()` 时必调 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 查本卡最大同驻块数，取 `use_per_sm * sm_count` 启动，确保全部 CTA 100% 同时驻留 SM；内层含 `__syncthreads()` 的行循环必须用统一 `base_row` 外循环保证全 CTA 迭代次数一致；
     2. **核内缓存一致性**：`grid_barrier` 用 `__threadfence()` + `atomicAdd` + `ld.global.acquire.gpu.b32`；**本核内写后重读的激活/中间缓冲严禁使用 `__ldg`**（只读纹理通路不受 `acquire` 失效），仅对静态只读权重用 `__ldg`；
     3. **`STACK == 0` 强制红线（RTX 5090 / SM120 实测反例：`888 B` 局部栈溢出把有效带宽打崩到 `674 GB/s`，仅剩峰值 `38%`）**：全网 Megakernel 为保多块驻留而限制寄存器上限（如 `__launch_bounds__(256, 3)` 限 `<= 80` regs）时，任何大局部数组（如 `vx[16], vw[16], val[24], ms[16], rq[4][4]`）都会立刻触发数百字节 `STACK` Spill 拖垮整网！**必须改用 2-pass L1/L2 直读（0 局部数组）+ `union` 复用 SMEM**，并用 `cuobjdump --dump-resource-usage` 硬检 `STACK == 0`；
     4. **实测取舍（RTX 5090 / SM120 真实翻车记录）**：在 170-SM RTX 5090 上实测 `510` 块单地址 `atomicAdd` 栅栏 × 258 次存在严重 L2 原子争抢（每次栅栏约 `4.0 µs`，整步跌至 `520 tok/s`），反而不及零栈溢出（`STACK == 0`）+ SM120 硬件 `PDL`（`griddepcontrol.wait / launch_dependents`）+ 线性 SF 缓存 + 小 Batch W4A16 融合核（实测 `665.7 tok/s` GPU / `633.4 tok/s` HTTP）。若持久化 Megakernel 实测不及硬件 PDL 分核方案，**立即保留实测更快者**并记录原因。

```cpp
// ❌ 反例：单地址 atomicAdd 全网栅栏（高 SM 卡上数百 CTA 争抢同一条 L2 缓存行）
__device__ __forceinline__ void bad_grid_barrier(uint32_t* cnt, uint32_t& sense, uint32_t num_blks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        uint32_t target = sense + num_blks;
        atomicAdd(cnt, 1u); // 510 CTAs 串行轰炸同一地址 -> RTX 5090 实测 ~4.0 us/次！
        while (true) {
            uint32_t cur;
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(cnt) : "memory");
            if (cur >= target) break;
        }
    }
    sense += num_blks;
    __syncthreads();
}

// ✅ 推荐（SM90+/SM120 硬件 PDL）：零原子争抢、零 STACK 溢出，硬件重叠加权预取与前序尾波
template <typename Kernel, typename... Args>
inline void launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{grid, block, 0, stream, &attr, 1};
    cudaLaunchKernelEx(&cfg, k, args...);
}

__global__ void good_pdl_gemv_small_batch(const uint4* __restrict__ W, const half2* x, half* Y) {
    uint4 w_prefetch = __ldg(W + threadIdx.x); // 1. 在 wait 之前先预取只读静态权重，掩盖前核尾波！
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;");      // 2. 硬件等待前序核写完激活 x
#endif
    // ... 使用 w_prefetch 与 x 完成 GEMV 并写回 Y ...
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;"); // 3. 提前放行下一个依赖核启动
#endif
}
```
