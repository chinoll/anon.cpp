> [← 返回主路由](../SKILL.md) | [Playbooks](../workflows/playbooks.md) | [层与融合工艺](layers_and_fusion_craft.md) | [排障参考](profiling_and_debug.md)

# 硬件架构知识库：跨代际红线与 NVIDIA Blackwell `SM120`（RTX 5090）实战参考

---

## 1. 跨代际 GPU 指令红线与陌生卡 5 分钟建档协议

| 指令 / 硬件特性 | 最低架构 | 关键边界与跨卡替代 |
| :--- | :---: | :--- |
| **`mma...kind::mxf4nvf4.m16n8k64`** / **`kind::mxf8f6f4.m16n8k32`** | `SM120a`/`SM100a` | 必编 `-gencode=arch=compute_120a,code=sm_120a`；消费级 `SM120` **无** `SM100` `tcgen05`/TMEM、**无** `SM90` `wgmma` 与 2-CTA Multicast；旧卡退回标量 FP8/INT8/BF16 |
| **`cvt.{e2m1x2,f16x2}`** 硬件 FP4 转换 | `SM100/120` | 旧卡用 `LOP3`/`__byte_perm` 寄存器位解包 |
| 标量 **FP8 `QMMA.16832`** & `fp8x2` 转换 | `SM89` (40系) | 4090 FP8 FP32-accum 限半速（FP16-accum 满速但 `K>=2048` 禁防溢）；50 系切 `QMMA.SF` MXFP8 满速 FP32-accum |
| **TMA (`cp.async.bulk.tensor`)** / `setmaxnreg` / **PDL (`griddepcontrol`)** | `SM90` (Hopper) | CuTe 将 SM90/SM120 2D TMA Store 统一命名为 `SM90_TMA_STORE`（SM120 编为原生 `UTMASTG`）；40/30 系退回 `cp.async` |
| **`cp.async` (`LDGSTS`)** / 原生 BF16 `HMMA` / `L2 accessPolicyWindow` | `SM80/86` (30系) | 20 系（`SM75`）无 BF16/异步拷贝且 SMEM 64 KB；小 L2 卡（4–6 MiB）禁用 L2 Pinning |
| **`ldmatrix` / `__shfl_xor_sync` / `uint4` / `__hfma2` / `half2` 原子** | `SM75` 及更早 | 全代际通用基石；原子核编译后必查 SASS 确认非 `ATOMG.CAS` 自旋 |

**陌生卡 5 分钟建档（严禁背白皮书，全部写入 `hw_spec.json`）**：① `cudaGetDeviceProperties` 读 SM 数/SMEM/Regs/L2 + 256 MiB `uint4` 流式 Copy 测 `BW_sustained`；② `M=N=K=4096` 测全候选精度冷测与 **≥5–10s 热稳态 TFLOPS** + `dmon` 盯功率/主频 + **2 秒全 `0` vs 高斯 `tdp_throttled` 探针**（主频压降 `>100 MHz` 则 `true`）+ 算 `Ridge = TF*1e3 / BW`；③ 10 行 `atomicAdd(half2*)` 查 SASS + 扫 `[4..128] MiB` 乒乓测真实 `l2_effective_mib`；④ 终局硅片工作点调整必按**物理单卡逐档 `bit-exact (diff==0)` 双烤校验**，严禁全机硬套激进频偏。

---

## 2. RTX 5090 (`SM120 / GB202`) 真实硅片规格与满速通道

- **硬参数**：`170 SMs`、`96 MiB L2`（**真实有效工作集 `~64 MiB`**）、`31.36 GiB` 可用 GDDR7（标称 `1,792 GB/s` / 持续 `~1,600 GB/s`）、**最大动态 SMEM `101,376 B` (`99 KiB`)**、`65,536 regs/SM`、Cooperative 384t 核硬限 `168 regs/thr`、`575–600W` TDP、CUDA `13.2`。
- **真实算力分级（全部 FP32 累加）**：
  - **BF16 `HMMA.16816.F32`**：消费卡砍半锁死 **`209.5 TF`** (`512 F/clk/SM`) — 仅作 Golden/极小锚点。
  - **普通 Per-Tensor FP8 (`QMMA` / `qqtst`)**：`419–705 TF` — 跑不满硅片上限。
  - **✅ MXFP8 `QMMA.SF.16832.F32.E4M3.E4M3.E8`**：未限速满血 **`838.2 TF`** (`2,048 F/clk/SM`；600W 满载实测 `622–796 TF`，纯寄存器微基准 `1,016.7 TF`，真实 FP32 累加 `rel_L2=2.62e-7`)。
  - **✅ NVFP4 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3`**：满血 **`1,676.4 TF`** (`4,096 F/clk/SM`；大矩阵 cuBLASLt 实测 **`1,368–1,452 TF`**！注意双操作数必同为 FP4，混 FP8×FP4 退回 838T)。
  - **重要经验边界**：大矩阵（35B / Gemma4）上 MXFP8/NVFP4 全面大胜；窄 `K=2048` 小模型（1.8B）连续批处理中，动态 32-elem `UE8M0` 量化微开销可能略亏于静态 Per-Tensor FP8（`-1.3%`），须端到端实测裁决（也可用 `2.3 MiB` 全 `0x7F` 的共享 `d_sf_ones_ue8m0` 零损复用官方静态 FP8 权重解锁 `QMMA.SF`）。

---

## 3. SM120 核心代码与 PTX 实战原语（100% 实机验证）

```cpp
// 1. cuBLASLt 128x4 Swizzle 块缩放偏移（VEC32_UE8M0 / VEC16_UE4M3 通用）
__host__ __device__ inline int64_t sm120_sf_offset_128x4(int row, int k_blk, int num_k_blks) {
    int num_k_tiles = (num_k_blks + 3) >> 2;
    return int64_t(row >> 7) * num_k_tiles * 512 + int64_t(k_blk >> 2) * 512
         + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (k_blk & 3);
}

// 2. 838T MXFP8 MMA (m16n8k32, FP32 accum, UE8M0) & 1,676T NVFP4 MMA (m16n8k64, 4x UE4M3)
__device__ __forceinline__ void sm120_mma_mxf8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32"
        ".row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\n"
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}
__device__ __forceinline__ void sm120_mma_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"
        ".row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\n"
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}

// 3. 4字节打包 NVFP4 解包 -> 直出原生 F2FP.F16.E2M1.UNPACK_B（消除 30–72 条 LOP3/SHF/PRMT！）
__device__ __forceinline__ void sm120_fp4x8_to_half2x4(
    uint32_t p, uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
    uint16_t b0, b1, b2, b3;
    asm("mov.b32 {%0,%1,%2,%3}, %4;" : "=h"(b0),"=h"(b1),"=h"(b2),"=h"(b3) : "r"(p)); // 仅拆高低16b或4x8b按需选
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(h0) : "h"(b0));
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(h1) : "h"(b1));
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(h2) : "h"(b2));
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(h3) : "h"(b3));
}
// 4. 硬件 PDL 依赖发射（SM90+/SM120 小 Batch 替代 510-blk atomicAdd 栅栏）
// cudaLaunchAttributeProgrammaticStreamSerialization=1 + 核内先预取只读权重/线性SF ->
// asm volatile("griddepcontrol.wait;"); -> 计算写回 -> asm volatile("griddepcontrol.launch_dependents;");
```

---

## 4. PTX-First SASS 瘦身手册 & SM120 控制字硬铁律（实机 `nvdisasm` 验真）

### A. 100% 可在 CUDA / PTX 源码级清零的 SASS 冗余
1. **打包解包消 `LOP3/SHF/PRMT`**：替换单字节 `__nv_cvt_fp4x2_to_halfraw2` 为 4 字节打包 PTX + `cvt.rn.satfinite.e4m3x2.f16x2` → 编出原生 `F2FP.UNPACK_B / UNPACK_B_MERGE_C`（实测 `LOP3 -50`, `SHF -48`, `PRMT 96→2`）。
2. **FP16 直乘全局缩放**：2 次幂常量（如 `0.03125f`）直接 `F2FP.E4M3` + `HMUL2`（2 指令，干掉 FP32 4 指令绕路）。
3. **清零隐蔽 `STACK:32`**：Softmax 等处的动态小下标 `m[gp*2+sub]` 改静态三目 `(sub==0)?m[0]:m[1]`（`STL/LDL 18→0`）。
4. **模板裁剪死分支**：`template <bool HasCascade>` 裁掉 `~600` 条死代码（Prefill 指令 `-30%`）。
5. **近似倒数/双曲正切消 Denorm 守卫**：内联 `rcp.approx.ftz.f32` / `rsqrt.approx.ftz.f32` / `tanh.approx.f32` + `--prec-div=false --prec-sqrt=false`（`MUFU.RCP 6–10 → 2`，`Denrm 19 → 0`）。
6. **大 Epilogue `#pragma unroll 1` 控代码膨胀**：CUTLASS 融合核体积直降 **`-32% ~ -42%`**（`132→76 KiB`），护住 I-Cache。
7. **极简同步**：`D<=2560` 轻量核用单 Warp 0-SMEM 0-sync；Prefill 用 `cp.async.wait<0>()` + 单 `__syncthreads()` 同时完结读者与发布下阶段；CUTLASS 消费者用 `NamedBarrier::sync(256)` 绝不卡死 TMA Producer。

### B. 仅 SASS 级可控的行为与控制字安全红线（`tools/anon_sass_opt.py` v3，**默认关闭 `ANON_SASS_OPT=0`**）
- PTX 无法触及：`QMMA` 间 `@!UPT UIADD3` 假 NOP、128-bit 上 64-bit Stall/Yield/DepBar/`.reuse` 位、物理寄存器 `R%4` Bank 分配与独立 `NOP` 垫片；实证 PTX-first 已收割绝大部分收益（SASS 补丁再赚仅 `~0.26%`），仅作严格 Opt-In 审计与终局微调。
- **4 条 SM120 控制字硬红线（违者必损数据/死锁！）**：
  1. `OMMA.SF.16864` 硬安全下限 **`stall >= 8`**（`<= 6` 在 `M=8192` 立即损坏）；
  2. `OMMA/QMMA` 上 `hi[58]`/`hi[60]` `.reuse` 为非法编码（仅 `hi[59]` 合法）；标量/half2 `.reuse` 仅 `yield==1` 生效；
  3. MMA 密集环强制 `yield=0` 实测反慢 **`-1.9% ~ -2.9%`**（冲刷 `.reuse` 缓存）；
  4. `QMMA` 后降低紧邻 `LDS` 的 `stall` 触发多周期 WAR 损坏；`SYNCS` 自旋环禁降 `NOP/LDS`；寄存器重命名必做全核保守隐式多寄存器宽度集合（`OMMA=8, QMMA/LDSM.4=4, LDSM.2/.64=2`）；解析 CUDA 13.2 `.nv_fatbin` cubin 大小须计入 `e_phoff + e_phnum * e_phentsz`。

---

## 5. SM120 十大真实踩坑速查（每条均付过真机血泪代价）

| # | 踩坑现象 | 根因与硬解法 |
| :-: | :--- | :--- |
| 1 | **混合 MXFP8 + NVFP4 整块 `NaN`** | MXFP8 `1.0` (`0x7F`) 在 NVFP4 `UE4M3` 里恰好是 **`NaN`**！两套激活 Scale 缓冲必须物理隔离：`act_sf_mx`（初值 `0x7F`, 钳位 `[1,253]`）与 `act_sf_fp4`（初值 `0x00`, 钳位 `<=448`） |
| 2 | **大 `K` FP16 累加溢出 OR 下溢爆炸** | ① 激活/权重内积超 `65504` 吐乱码；② 大尺寸归一化矩阵（如 `127M` 元素，RMS `~8.8e-5`）乘积 `~7.8e-9` 比 FP16 最小 subnormal (`5.96e-8`) 小 `8×` 触发下溢及 `cI-duu^T` 抵消发散！**大 `K` 无论推理或优化器一律 FP32 累加！** |
| 3 | **SM120 ITS 分支 `shfl` 死锁** | `valid_M % 8 != 0` 时把 `__shfl_xor_sync` 放进 `if (r_val)` 导致死锁 → 无条件执行 `shfl`（无效行填 `0.0f`） |
| 4 | **`CUtensorMap` 值拷贝非法访存** | TMA 描述符必须驻留 `__grid_constant__`（`.const`），传参写 `Params const&` 严禁值拷贝 |
| 5 | **TDP 600W 墙降频 & 降无效功耗反提频** | 真实随机比特翻转功耗是全 `0` 的 **`3.51×`**（`522W vs 149W`）；砍掉 `d_gu_ / d_norm_` 与 NVFP4 KV 把 `dmon mem%` 从 `65%→20%` 直接换回 **`+20..+158 MHz`** Boost 主频；但未撞 TDP 墙的轻量/Decode 核降瓦收益为 `0 ms` |
| 6 | **32B 非整行 `.cs` 写放大 & L2 Pin 过贪** | 32B 转置散写加 `st.global.cs` 提前逐出未满 128B 行反慢 **`-7.1% ~ -17.7%`**；L2 Pinning 钉到 `36 MiB` 反亏，收缩到 `<10–15%` (`7.7–9.3 MiB`) 才正收益 |
| 7 | **同址近距 `LDG → STG` `7.2×` 停顿** | 读完累加缓冲 `<8` 指令内原地清零触发 LSU 同址冒险（`0.315→2.274 ms`），拉开距离或改线性 `cudaMemsetAsync` (`1,636 GB/s`) |
| 8 | **非整除维度 / 99 KiB SMEM / 9-Warp Spill** | ViT `4304` / 词表 `248144` 须离线零填充至 64 对齐；动态 SMEM `>101,376 B` 报 `kErrorInternal`；`288t` 9-Warp 未配 `setmaxnreg` 暴 Spill `-39%` |
| 9 | **`BS=1` 四大陷阱** | `170` blk 仅 `57%` 带宽（需 3–4 blk/SM）；重 `SiLU` 跨千块复制暴慢 `3×`；`128×4` SF 步进 `8×` 放大（改行主序线性副本）；`510`-blk 单地址 `atomicAdd` 争抢（`~4 µs`/栅栏 → 换零栈溢出 + 硬件 `PDL` 从 `520→665.7 tok/s`） |
| 10 | **20-CTA `atomicAdd(row_ss)` 非结合性** | 并发 FP32 `atomicAdd` 引入 `1 ULP` 舍入差异属正常浮点非结合性，做 100% Bit-Exact 回归校验须在 0-`atomicAdd` 路径上执行 |
| 11 | **2D Min-SSE 削峰量化反放大激活 `2.8×`** | 5 候选 2D Min-SSE 搜索虽降静态权重 MSE `-9.5%`，但裁剪 `16×16` 块峰值权重会放大重尾激活 `2.8×` 诱发发散；**重尾 Transformer 权重量化用精确 Pure-Amax，且严禁只看静态 MSE 放行！** |

---

## 6. Viola-7B SM120 极限工程经验精华（通用 CUDA / 低比特数值与审计法则）

1. **纯驱动零运行时依赖 + 0-Spill 构建硬门禁**：引擎可直连 `libcuda.so.1`（零 `libcudart`/`libcublas`/`libnccl` 依赖），将所有热核 `0 B STACK / 0 B spill` 纳入 ELF64 编译门禁（`-Wall -Wextra -Werror`）。
2. **多合一 Stream-K + TMA Reduce-Add 融合（F8/F9）**：将多路同输入投影合并为单核（如 3-in-1 Serpentine + 无锁 2-Split Stream-K + 硬件 TMA Reduce-Add 直加残差，消 `452 MB/blk` RMW 与 2 次 Launch）；将门控残差与在线量化/FWHT 融进输出核（先保 BF16 舍入再 FMA，消 `226 MB/blk`）。对称矩阵乘 $XX^\top$ 利用上三角对称性 + 直接 FP32 累加 `mma.m16n8k16.f32.f16` 可达 **`308–373` 等效 TF** 且比中间 FP16 累加还省 32 regs/thr（0 Spill）。
3. **低比特冷启动校准 & 敏感度分层（`Champ-E26` 法则）**：① 动/静态 Scale Bank 需按真实梯度/激活量级设安全先验（`16×` 余量）+ 首步前 1-microbatch 干跑校准（`0 ms` 稳态开销，断点续训自动跳过）；② 尾部层敏感度是主体层的 **`8–9×`**，共享 GQA 的 `K/V` 路径与 Attention `Q` 路径宜保 MXFP8，中段主体走 NVFP4。
4. **抗离群点双口径精度审计（Raw + 剔除 Top-32 能量）**：Transformer 前向激活 Top-32 通道（仅占 `0.7%` 维）垄断 `62%–77%` 能量，1D Norm 状态 Top-32 元素垄断 `97%–100%` 能量；数值回归必须同时汇报 **Raw `Rel-L2` 与 Top-32-Excluded `Rel-L2`**，多步稳定性须结合 **Held-Out 纯 BF16 验证集 Loss** 区分良性次线性轨迹漂移（$W \sim t^{0.68}$、验证集差距恒定 `+2e-4`）与真实数值发散。
5. **显存驻留协同调优**：统筹层驻留数、前置编码器卸载（`0` 常驻）与状态驻留，消除 Host 同步阻塞并将 31.36 GiB 显存压榨至 `76%–78%` MFU（`@838T`）。

