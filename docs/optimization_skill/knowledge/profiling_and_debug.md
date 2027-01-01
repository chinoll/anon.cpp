> [← 返回主路由](../SKILL.md) | [Phase 1/4](../workflows/loop_and_gates.md) | [硬件/SM120](hardware_sm120_and_cross_arch.md) | [层与融合工艺](layers_and_fusion_craft.md)

# Profiling、SASS 犯罪现场与边界/数值排障速查

---

## 1. `nsys` & `ncu` 症状 → 根因 → 修复速查

| 指标 / 现象 | 健康线 | 根因 | 直接改法 |
| :--- | :---: | :--- | :--- |
| `nsys` 核间空泡 `>5–20 µs` | `<5%` 墙钟 | Launch 慢 / 隐式同步 / Pageable H2D / Host 堆分配 | Decode 开 Bucketed Static CUDA Graph；1-Shot Pinned DMA；清 Host 堆分配与哈希查表 |
| `nsys` 频繁 `B=1..4` 短 Prefill | 极少 | 缺/错写 Refill Watermark 或漏改剪枝/前缀预算 | 修水位线 + `while(try_admit_and_prefill())` + 修正 `estimate_effective_prefill_tokens()` |
| `nsys` 双流串行 / `Allocator Retry` | 0 Retry | 误用流 0 / 副流动态分配大张量锁进私有池 | 全 `cudaStreamNonBlocking`；跨流大缓冲迁回主流或静态 `ScratchArena` |
| `ncu` Compute & Mem SOL 双低 | 至少一项 `>70–80%` | 延迟/Occupancy/波次不满 | 查下方 Stall Top-1 + `ptxas` regs + `total_CTAs` vs `sm_count` |
| `stall_long_scoreboard` | Compute `<15%` | 死等全局 `LDG` | `uint4` 128b 向量化 / Cycle-0 预取 / 2-Stage `cp.async` / 降 regs 提 Occupancy |
| `stall_short_scoreboard` | `<10%` | 死等 `LDS` / `MUFU` | 消 Bank Conflict；整页 16-tok 一次 Softmax 减 `expf`；`rcp/rsqrt/tanh.approx.ftz` |
| `stall_barrier` | `<10%` | Warp 负载不均（如 Warp 0 单干）或冗余同步 | 8-Warp 均摊归约/求逆；Warp Shuffle 替 `__syncthreads()`；CUTLASS 用 `NamedBarrier` |
| `stall_lg/mio_throttle` | `<5%` | 窄访存（`LDG.32/LDS.8`）或同址 `LDG→STG` | 128b 合并读写；合并 Scale 读；同址清零拉开间距或改 `cudaMemsetAsync` |
| `bank_conflicts` / `lts_hit_rate` | `~0` / `>60–85%` | 32-Bank 冲突 / 临时块写穿 L2 | `+1/+16` Padding 或 XOR Swizzle；缩临时块入 `l2_effective_mib`；`GROUP_N` + `Serpentine` |

---

## 2. SASS 反汇编「十二大犯罪现场」（`cuobjdump -sass` / `nvdisasm`）

1. **`STL` / `LDL`（`STACK > 0`）**：动态下标小数组（改静态三目/`__byte_perm`/硬件 `cvt`）、漏 `__forceinline__`、预载大数组 `b0[8]`、过深 unroll。
2. **`REG` 天花板与 Occupancy 悬崖（跨架构通用）**：
   - 先结合目标卡 `regs_per_sm`、单线程寄存器硬顶（如 NVIDIA `255` regs/thr；AMD 按硬件 VGPR/SGPR 档位）及 `SMEM` 上限算出物理可达最大 `CTA/SM`；
   - **真悬崖 vs 假警报**：若核因 `SMEM` 已物理锁定为 `1–2 CTA/SM` 且 `blockDim × REG × max_cta <= regs_per_sm`（无 Spill），则高寄存器属满占用率安全区，**切勿盲目强压寄存器反致 Spill**；反之贴近 `240–255` 天花板或紧邻掉档线（如 512t `64→69 regs` 直接 `2→1 CTA/SM`）的核一旦微调代码极易悄无声息溢栈或掉档，需瘦身冷分支与中间精度并纳入构建红线监控；
   - **`__launch_bounds__` 全覆盖与避坑**：所有 `__global__` 入口均须显式标注 `__launch_bounds__(maxThreads, minBlocks)`；**注意仅写单参 `__launch_bounds__(T)` 省略 `minBlocks` 时，编译器可能激进压低寄存器配额反而诱发 `STACK > 0` 溢出**，改后必用 `cuobjdump` 复核 `0 B STACK / 0 spill`。
3. **满屏 `LDG.E.32` / `U16`**：漏 `__restrict__` / 未强转 `uint4`。
4. **误入限速 MMA**：SM120 见半速 `HMMA` 或无 `.SF` 标量 `QMMA` 而未走满速 `QMMA.SF / OMMA.SF`。
5. **内循环大量 `PRMT / LOP3 / SHF`**：单字节解包或未离线预排 → 改 4 字节打包 PTX 直出原生 `F2FP.UNPACK_B` + 离线按 fragment 预排。
6. **`ATOMG.CAS` 自旋**：改原生打包 `__half2 atomicAdd` + 死 SMEM Warp 合并 / 16 路分片归约。
7. **`WARPSYNC` / `SHFL` 风暴**：SIMT 逐 token 点积或非 uniform 分支 → 改整页 Tensor Core MMA + uniform 索引。
8. **紧邻同址 `LDG → STG`（`< 8` 指令）**：LSU 同址停顿，拉开间距或改独立线性 `cudaMemsetAsync`。
9. **成片 `IMAD.WIDE` / 整数除法取模**：指针强度削弱；Ring Buffer 用三元运算替 `% 3`。
10. **32B 散写含 `STG.E.CS`**：L2 提前逐出致写放大降速，立刻删 `.cs`。
11. **`MUFU.RCP` 重复 + Denorm 守卫分支**：改内联 `rcp/rsqrt/tanh.approx.ftz` + `--prec-div=false --prec-sqrt=false`。
12. **I-Cache 代码体积膨胀（跨架构通用，单核 `> 80–128 KiB` 告警）**：按 `insns × 16 B`（Volta+/SM70+ 每指令 16B，其他架构按 ISA 指令宽折算）扫描全库 `.cubin/.o/.so`；远超单 SM L0/L1 I-Cache 会引发持续指令取指停顿（`stall_no_instruction`）。常见三大根因：① 多条路径重复内联同一展开主循环（如 Stream-K 与 Full-tile 各自内联一份多倍展开 K-loop）；② 重在线类型转换叠加高倍静态展开；③ 大 Epilogue/多分支未裁剪。解法：冷/尾路径与重转换主循环抽离为单份紧凑动态循环（`#pragma unroll 1`），`template <bool>` 裁死分支，大 Epilogue 禁全展开，并确保缩体积后在热稳态微基准上吞吐持平或净胜。

**全库 `.cubin/.o/.so` 通用一键体检命令（Spill + 寄存器天花板 + I-Cache 体积 + 危险指令）**：
```bash
# 资源表：查 STACK>0 与贴近寄存器天花板（REG>=224）
cuobjdump --dump-resource-usage <BIN_OR_CUBIN> | awk '/Function /{f=$2} /REG:/{print f, $0}' | grep -E "STACK:[1-9]|REG:(2[2-5][0-9])"
# SASS 体积与犯罪指令汇总：按 KiB 降序输出 Top-15（含 LDL/STL、ATOMG.CAS、STG.CS、MUFU.RCP）
cuobjdump --dump-sass <BIN_OR_CUBIN> | awk '
  /Function :/{if(f) printf "%6d insns (%5.1f KiB) spill=%d cas=%d stgcs=%d rcp=%d %s\n",n,n*16/1024,sp,cas,cs,rcp,f; f=$3; n=sp=cas=cs=rcp=0}
  /\/\*[0-9a-f]+\*\//{n++; if($0~/\b(LDL|STL)\b/) sp++; if($0~/ATOMG\..*CAS/) cas++; if($0~/STG\..*\.CS/) cs++; if($0~/MUFU\.RCP/) rcp++}
  END{if(f) printf "%6d insns (%5.1f KiB) spill=%d cas=%d stgcs=%d rcp=%d %s\n",n,n*16/1024,sp,cas,cs,rcp,f}' | sort -nr | head -n 15
```

---

## 3. 四件套、六大边界排雷与 Top-7 数值陷阱

- **Sanitizer 四件套**：`memcheck / racecheck / initcheck / synccheck`（必喂奇数 `M=17,51,137`, `L=1,15,16,17` + CUDA Graph）；Host 开 `-fsanitize=address,undefined`；`Makefile` 必带 `-MMD -MP` 防结构体 ABI 错位；CUDA `.so` 插件 `dlopen` 必带 `RTLD_NODELETE`。
- **六大边界排雷**：
  1. **跨页与空查询**：`last_page_len = ((L-1)%page)+1`；Prefix 匹配永留 `>=1` 未缓存 token；先配新页再写 KV。
  2. **Graph 填充与 FlashInfer 别名坑**：Padding 槽 `[B_act..B_cap)` 置 `kv_pid=-1` + 独占 `dummy_page=num_pages-1`；FlashInfer `disable_split_kv=true` 时 `block_valid_mask_offset==0` 会别名踩踏 `request_indices`，必加 `if (info.split_kv)` 守卫！
  3. **多模态与剪枝**：RGBA/灰度转 RGB3；剪枝后全量重建 `qo_indptr`、M-RoPE 与调度器有效 token 预算。
  4. **并发与流同步**：`register_shared_prefix()` 与 `worker_loop()` 用 `step_mu_` 互斥；`load_weights()`（流 0）末尾必同步再交 `NonBlocking` 推理流；Split-KV Workspace 按最坏 `(maxB, max_seq, heads)` 算足（如 `D=512` 需 `192 MiB`）。
  5. **Tokenizer / 输出钩子**：流式走 `StreamingDetokenizer` 扣留半截 UTF-8；核对全角 Special Token 与 `eos_token_ids`；`anon.cpp` 需 `stream_tokens=true` 才填充 `output_tokens`；Golden Hook 须在 Prefill 后立刻 `remove()`。
  6. **基准与提示词陷阱**：`N >= 2*maxB` 防尾波失真；100% 唯一样本防假 Radix/L2 命中；提示词避吞单边括号（如 `<x0>` 胜 `[[T0]]`）。
- **Top-8 数值与内存序陷阱**：① `K>=2048` FP16 累加（溢出 `65504` OR subnormal `<5.96e-8` 下溢/抵消发散 → 一律 FP32）；② `scale`/`inv_scale` 写反或漏乘 `w_gs*act_gs`；③ MXFP8 `0x7F` 与 NVFP4 `NaN` 共用 Scale 缓冲碰撞 / 非法 `0xFF`；④ SM120 ITS 分支内 `__shfl_xor_sync` 死锁；⑤ GDN Prefill→Decode `conv_state`/Ring 交接错位；⑥ Softmax/RMSNorm/GDN 衰减未用 FP32；⑦ 激活 `act_gs` 未按真实全层 `amax` 校准导致块缩放截断；⑧ 异步拷贝/TMA 消费者在 `mbar_arrive(..._empty)` 前漏写 `fence.proxy.async.shared::cta`（尤其是新增精度/旁路变体拷贝主循环时易漏 WAR 异步代理屏障）。

**慢核六步定位顺序**：`① 算 Roofline 达成率 → ② ptxas + cuobjdump 查 Spill/寄存器天花板与悬崖/I-Cache体积(>128 KiB)/错 MMA/CAS/同址读写 → ③ 核对 total_CTAs vs sm_count 波次尾亏 → ④ dmon 盯 TDP 降频与 ncu Top-1 Stall → ⑤ 查 L2 命中与多余 HBM 预处理/.cs 写放大 → ⑥ 单核 >85% 物理极限立刻停抠，转五层高维跃迁！`
