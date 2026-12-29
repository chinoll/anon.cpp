> [← 返回主状态机](../../SKILL.md) | [同目录：融合与手写 GEMM 工艺](fusion_memory_and_gemm_craft.md) | [调用方：Phase 1](../../workflows/phase1_profile_and_route.md) · [Phase 4 中断排障](../../workflows/phase4_gates_and_interrupts.md)

# 通用工具与排障知识库：`nsys`/`ncu`/SASS 速查、6 大边界与系统级踩坑记录

> **按需加载说明**：本篇汇总 Profiling 指标速查、SASS 十大犯罪现场、`compute-sanitizer` 技巧、6 大边界排雷表、Top-6 数值陷阱及系统/调度层真实翻车复盘。在 **Phase 1 解读指标**、**Phase 3 审 SASS** 或 **Phase 4 中断排障** 时按节查阅。

---

## 1. `nsys` 与 `ncu` 核心指标 → 根因 → 改法对照表

### `nsys` 宏观现象对照
| `nsys` 现象 | 根因 | 直接修复动作 |
| :--- | :--- | :--- |
| **相邻 Kernel 间 > 5–20 µs 空泡（Launch Bubble）** | CPU 发射慢、隐式 `cudaStreamSynchronize`、热循环堆分配或逐 token 哈希查表 | ① Decode 启用 **Bucketed Static CUDA Graph**；② 散装 H2D 合并为 **1-Shot Contiguous Pinned DMA**；③ 清理 Host 热循环（见 `Playbook C`） |
| **`cudaMemcpyAsync` 同步阻塞** | Host 源/目标为 pageable `std::vector` 退化同步拷贝 | 全部热路径元数据改用 `cudaMallocHost` |
| **双流在时间线上串行** | 误用 Default Stream 0、Event 放错、或单流已占满全卡 SM | 全程 `cudaStreamNonBlocking`；仅单流占不满 SM 时开双流重叠 |
| **每过几步插进 `B=1..4` 极短 Prefill** | 调度器缺少或写错 **Refill Watermark** | 修复水位线与 `while (try_admit_and_prefill()) {}` 补满循环（真实记录：修完 Prefill 批数从 `251 → 109`！） |

### `ncu` 单核指标对照
| 关键 `ncu` 指标 | 健康线 | 异常根因 | 直接代码改法 |
| :--- | :---: | :--- | :--- |
| **Compute SOL & Memory SOL** | 至少一项 `> 70%–80%` | **双低 (`< 40%`)**：卡延迟、Occupancy 低、发射停顿或 CTA 波次不满 | 查下方 Stall Top-1 + Occupancy + 总 CTA 数 vs `sm_count` |
| **`stall_long_scoreboard`** | Compute `< 15%` | 死等全局内存 `LDG` 返回 | Cycle-0 预取 / 2-Stage `cp.async` `[SM80+]` / 降 regs 提 Occupancy / `uint4` 128-bit 向量化 |
| **`stall_short_scoreboard`** | `< 10%` | 死等 `LDS` / `MUFU` 超越函数 | 消 SMEM Bank Conflict；`LDS` 与计算交错；减少 `expf` 次数（如整页 16 token 一次 Softmax） |
| **`stall_barrier`** | `< 10%` | Warp 负载不均（如 Warp 0 单干）或多余同步 | 用 Warp Shuffle 替 `__syncthreads()`；各 Warp 均摊求逆/归约 |
| **`stall_lg_throttle` / `mio_throttle`** | `< 5%` | 过多窄访存（`LDG.32/LDS.8`）或近距同址 `LDG→STG` | 合并 128-bit 访存；消除 1B 散读 Scale；拉开同址读写间距 |
| **`l1tex__data_bank_conflicts`** | `~0` | SMEM 32-Bank 冲突 | 加 `+1/+4/+16` Padding 或 XOR Swizzle (`col ^ (row & 7)`) |
| **`lts__t_sector_hit_rate.pct`** | 复用核 `> 60%–85%` | L2 命中低、DRAM 流量超标 | 缩临时块进 L2（如 16K 词表切片）；2D 蛇形光栅化；高 B MoE `TILE_M=64` |

---

## 2. SASS 反汇编「十大犯罪现场」速查表（`cuobjdump -sass`）

1. **`STL` / `LDL`**：真实 Register/Stack Spill，查动态下标 `lut[16]`、漏 `__forceinline__`、预载大数组 `b0[8]`、过深 unroll。
2. **`REG` 踩破 Occupancy 悬崖**：按 `regs_per_sm` 计算 CTA/SM 跌档点（如 65,536 regs 卡上 512t `64→65 regs` 直接腰斩），瘦身冷分支与中间精度。
3. **满屏 `LDG.E.32` / `U16` 无 `LDG.E.128`**：未向量化，加 `__restrict__` 并强转 `uint4`。
4. **误入硬件限速 MMA 通道**：如 Blackwell 上打出无 `.SF` 的标量 `QMMA` 或 `HMMA` 而未走满速 `QMMA.SF / OMMA.SF`。
5. **内循环大量 `PRMT / I2F / LOP3`**：运行期软件解包吃光发射槽，改离线按 MMA fragment 预打包 + 原生指令。
6. **`ATOMG.CAS` 自旋回环**：无原生原子退化 CAS，换原生打包 `half2` `atomicAdd` + 死 SMEM Warp 合并。
7. **高频 `WARPSYNC.COLLECTIVE` / `BSYNC`**：非 uniform 分支引发保守同步，把公共索引改为 uniform 表达式。
8. **紧邻同地址 `LDG → STG`（< 8 指令）**：触发硬件 LSU 同址阻塞（实测暴跌 7.2×），拉开距离或改独立 `cudaMemsetAsync`。
9. **成片 `IMAD.WIDE` + 整数除法/取模**：循环外做指针强度削弱；Ring Buffer 用三元运算替 `% 3`。
10. **`STG.E.CS` 出现在 32B 非整行散写中**：提前逐出未满 128B L2 行引发写放大（实测反慢 `-7%~-18%`），立即删 `.cs`。

---

## 3. `compute-sanitizer` 四件套、6 大边界排雷与 Top-6 数值陷阱

- **必跑四件套**（务必喂**奇数尺寸** `M=17,51,137`, `L=1,15,16,17` 并开启 CUDA Graph！）：`memcheck`、`racecheck`、`initcheck`、`synccheck`；Host 端内存问题开 `-fsanitize=address,undefined` 且 `Makefile` 必加 `-MMD -MP`。
- **六大样本边界排雷**：
  1. **跨页与空查询**：`last_page_len = ((L - 1) % page_size) + 1`（防整除得 0）；Prefix 匹配永远留 ≥ 1 未缓存 token（防 `q_len == 0`）；先分配新页再写 KV。
  2. **奇数 Tile 与 Graph Padding 槽**：K-loop 用 `cp.async` 0-byte 零填充；CUDA Graph 填充槽 `[B_act..B_cap)` 必设 `kv_pid = -1` 且指派独占 `dummy_page = num_pages - 1`（防踩坏 0 号页！）。
  3. **多模态边界**：自定义解码器优先于魔数长度拦截；RGBA/灰度统一转 RGB3；视觉剪枝后全量重建 `qo_indptr` 与 M-RoPE `pos_t/h/w`。
  4. **共享前缀并发**：`register_shared_prefix()` 必须与 `worker_loop()` 用 `step_mu_` 互斥（真实踩过借用 0 号槽并发段错误！）；共享页 `ref_count >= 1` 钉死；HTTP 断连即时置 `cancelled = true`。
  5. **Tokenizer 与 UTF-8**：流式走 `StreamingDetokenizer` 扣留半截多字节 UTF-8；从 `tokenizer.json` 核实全角/半角 Special Token 字节串（如 `<｜hy_User｜>`）与 SentencePiece `▁`+`<0xXX>`。
  6. **构建与插件 ABI**：`Makefile` 强制 `-MMD -MP` 防结构体 `sizeof` 错位 `munmap_chunk()`；CUDA `.so` 插件 `dlopen` 必带 `RTLD_NODELETE`。
- **Top-6 真实数值陷阱**：① `K >= 2048` 用 FP16 累加溢出 `65504` 吐乱码（必用 FP32 累加）；② `scale` vs `inv_scale` 写反或漏乘 `w_gs * act_gs`；③ 块缩放写出 `UE8M0 = 0xFF` 或 `UE4M3 = 0x7F`（以及 MXFP8 `0x7F` 与 NVFP4 `NaN` 共用缓冲碰撞！）；④ 离/在线全局 Scale 映射不对称；⑤ GDN Prefill→Decode `conv_state` / Ring 指针交接错位；⑥ Softmax/RMSNorm/GDN 衰减未用 FP32。

---

## 4. 系统与调度层真实踩坑复盘 & 慢核六步定位图

### 系统级五大真实踩坑（单核写得再好也会白丢 20%–40% 吞吐！）
1. **剪枝/共享前缀忘改调度器 Chunk 预算**：剪掉 50% 视觉 Token 但调度器仍按原长度切块导致 `prefill_chunks = 148` 半空运行，改按剪枝后真实长度预算后降至 `66~92`，立省 `500+ ms`！
2. **副流动态分配锁死显存池**：在 `with stream(h2d)` 副流里分配 `1.70 GiB` staging 缓冲导致主计算流无法复用该池，每步触发 **7 次 allocator retry（暴慢 `+800 ms`）**，移回主流分配 3 行清零！
3. **跨流初始化竞态**：`load_weights()` 在默认流 0 而推理在 `NonBlocking` 流，单跑全绿、4 路并发 3/4 错（`cos=0.847`），初始化末尾加同步后 8/8 比特一致！
4. **静态 Split-KV Workspace 上界不足**：8 MiB 小图全绿、高分大图需 `20.7 MiB` 越界崩盘 → 永远按 `(maxB, max_seq, heads)` 算足最坏上界（32+ MiB）。
5. **基准与提示词陷阱**：① `N=1024, maxB=480` 因 `1024 = 480×2 + 64` 尾波空转 416 槽白丢 29% 吞吐（测速必满足 `N >= 2×maxB` 且 `avg_slots >= 0.98×maxB`）；② MoE 复制单样本 `B` 份制造假高 L2 命中（必开 `--diverse`）；③ 翻译 `[[T0]]` 模型吞单边括号残留 1.85%，改 `<x0>` 后残留直接归 `0.00%`。

### 慢核六步定位决策顺序
`Step 1 算物理下界达成率` → `Step 2 跑 ptxas -v + cuobjdump 抓 Spill/悬崖/非向量化/错 MMA/CAS/同址读写` → `Step 3 核查总 CTA 数 vs sm_count 与波次尾亏` → `Step 4 盯 nvidia-smi dmon 功耗墙降频与 ncu Stall` → `Step 5 查 L2 命中与是否多出 HBM 预处理往返/.cs 写放大` → `Step 6 单核已 >85% 物理极限则立刻停手抠核，切高层级扩并发或减算力`！
