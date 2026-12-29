> [← 返回主状态机](../../SKILL.md) | [同目录：SM120 (Blackwell) 实战库](sm120_blackwell.md) | [调用方：Phase 0](../../workflows/phase0_recon_and_baseline.md)

# 硬件架构知识库：跨代际 GPU 指令边界与陌生卡 5 分钟侦察法

> **按需加载说明**：本篇用于 **Phase 0 硬件建档** 与 **Pre-Code Critic 跨架构指令合法性自检**。凡涉及具体架构（如 `SM120`）的深度实测与踩坑，请进一步查阅同目录下的对应架构专篇（如 [`sm120_blackwell.md`](sm120_blackwell.md)）。

---

## 1. 跨代际 GPU 特有指令支持红线表

跨卡迁移或给非本机架构生成 CUDA 代码前，必须逐行核对最低计算能力（严禁把高代际专属 PTX 硬搬到旧卡）：

| 指令 / 硬件特性 | 最低架构 | 适用范围 | 跨架构替代路线 |
| :--- | :---: | :---: | :--- |
| **`mma.sync...kind::mxf4nvf4.m16n8k64`** *(NVFP4)* & **`kind::mxf8f6f4.m16n8k32`** *(MXFP8 `QMMA.SF`)* | **`SM120a` / `SM100a`** | **⚠️ 50 系 / Blackwell 专属** | ① 必须编 `-gencode=arch=compute_120a,code=sm_120a`（或 `sm_100a`）；② 消费级 `SM120` **无** `SM100` 的 `tcgen05.mma`/TMEM 和 `SM90` 的 `wgmma`；40 系退回标量 FP8/BF16，30 系退回 INT8/BF16，20 系退回 INT8/FP16 |
| **`__nv_cvt_float2_to_fp4x2` / `__nv_cvt_fp4x2_to_halfraw2`** | **`SM100/120`** | **⚠️ Blackwell 专属** | 旧卡无硬件 FP4 转换，W4A16 需用寄存器位操作（`LOP3 / __byte_perm`）解包成 FP16/BF16 |
| **`__nv_cvt_float2_to_fp8x2` / `__nv_cvt_fp8x2_to_halfraw2`** & 标量 `FP8 MMA (QMMA.16832)` | **`SM89` (40 系) 起** | 40 / 50 系可用，**30/20 系不可用** | 40 系消费卡（如 4090）FP8 FP32-accum 限半速（FP16-accum 满速但 `K >= 2048` 易爆 `65504`）；50 系切 `QMMA.SF` MXFP8 拿满速 FP32-accum |
| **TMA (`cp.async.bulk.tensor`)** & **`setmaxnreg`** | **`SM90` (Hopper) 起** | 90 / 100 / 120 可用，**40/30/20 不可用** | 40/30 系用 `cp.async` (`LDGSTS`)；20 系无异步拷贝，改寄存器双缓冲预取 |
| **`cp.async` (`LDGSTS`)**、**原生 BF16 `HMMA`**、**`L2 accessPolicyWindow`** | **`SM80/86` (30 系) 起** | 30 / 40 / 50 系可用，**20 系 (`SM75`) 不可用** | 20 系仅支持 FP16/INT8、无原生 BF16、SMEM 仅 64 KB；小 L2 卡（4–6 MiB，如 3090/2080Ti）严禁 L2 Pinning |
| **`ldmatrix`、`__shfl_xor_sync`、`uint4 (LDG.E.128)`、`__hfma2`、`half2` 原子** | **`SM75` (20 系) 及更早** | **✅ 全代际通用基石** | 原子操作编译后必查 `cuobjdump -sass` 确认未退化为 `ATOMG.CAS` 自旋 |

---

## 2. 面对任意未知 GPU（40/30/20 系 / AMD / 新卡）的四步 5 分钟实测法

**严禁靠记忆背白皮书数字**（白皮书纸面算力常与真实硅片限速、TDP 功耗墙降频严重不符）。接手陌生卡直接跑 4 个微基准填完 `opt_state/hw_spec.json`：

1. **读硬件铭牌 + 测持续显存带宽 `BW_sustained`**：
   - `cudaGetDeviceProperties` 获取 `multiProcessorCount`（波次量化基准）、`sharedMemPerMultiprocessor`（SMEM 硬顶）、`regsPerMultiprocessor`（寄存器占用率悬崖基准）、`l2CacheSize`；
   - 跑 256 MiB 数组 `uint4` 流式 Copy（预热 10 次 + 连续 100 次取中位数）得真实可持续带宽。
2. **测各精度冷/热稳态 TFLOPS、Ridge Point 与 TDP/`J/TF` 功耗墙敏感度**：
   - `cublasLt`（或对应平台 BLAS 库）+ 10 行循环 MMA 微基准测所有候选精度在 `M=N=K=4096` 下的**冷测 TFLOPS** 与 **连续满载 ≥ 5–10 秒热稳态 TFLOPS**（同步开 `nvidia-smi dmon -s pucm -d 1` 或对应监控看稳态功耗与真实核心主频）；
   - **2 秒 `J/TF` 比特翻转敏感度探针（任意 GPU 通用）**：对比同一大 GEMM 在“全 `0` 输入”与“真实高斯/激活分布输入”下的热稳态主频与功耗差——若真实数据撞满 TDP 导致主频较全 `0`/Boost 顶频压降 `> 100 MHz`，在 `hw_spec.json` 标记 `tdp_throttled: true`（意味着后续重核降低 `J/TF` 能直接换回主频提速！反之若不撞墙则标记 `false`，避免无意义的降瓦折腾）；
   - 计算各精度真实 **Ridge Point**：
     $$\text{Ridge Point (FLOPs/Byte)} = \frac{\text{TFLOPS}_{\text{sustained}} \times 10^{12}}{\text{BW}_{\text{sustained}} \times 10^{9}}$$
     有效 $M < \text{Ridge}/2$ 必卡显存带宽（优先压权重位宽 + Split-K）；$M > \text{Ridge}$ 必卡算力/功耗墙（优先切更高算力 MMA + 降 `J/TF`）。
3. **探原生原子与真实可用 L2 拐点**：
   - 编译 10 行 `atomicAdd(half2*)` 查反汇编确认是原生硬件向量原子还是 `CAS` 自旋回环；
   - 扫 `[4, 8, 16, 32, 64, 128] MiB` 乒乓读写带宽，带宽陡降拐点即真实可用 `l2_effective_mib`（用来定 `LM Head` 词表切片、去物化小表上限与 2D 光栅化 `GROUP_M / GROUP_N` 工作集阈值）。
4. **参数代入**：将测出的真实参数全部写入 `opt_state/hw_spec.json`，作为后续所有 Playbook 的唯一硬件依据。

---

## 3. 跨 GPU 硅片物理工作点标定守则（终局可选杠杆）

当所有软件与算法优化均已逼近目标卡物理极限时，任意现代 GPU 服务器仍可通过物理工作点排查回收 `5%–8%` 性能，但必须遵守两条跨卡安全红线：
1. **检查散热、功耗墙档位与显存频偏**：确认生产卡未因低温风扇策略过热降频，或在供电允许范围内处于解锁功耗档位；带宽受限场景下合理的显存频偏可直接等比抬升 `BW_sustained`。
2. **严守“单卡独立体质悬崖”原则**：同一台机器内的同型号 GPU 硅片体质（V-F 曲线上限）也存在显著差异。任何核心频率/电压偏移必须**按物理单卡逐档步进**，每档跑真实重核 + 轻量满频核做 **双路 `bit-exact (diff == 0)` 烤机校验** 并预留安全余量，严禁不经单卡校验直接全机统一套用激进频偏。
