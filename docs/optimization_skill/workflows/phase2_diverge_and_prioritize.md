> [← 返回主状态机](../SKILL.md) | [上一阶段：Phase 1](phase1_profile_and_route.md) | [模板：02_hypothesis_and_ledger.md](../templates/02_hypothesis_and_ledger.md)

# Phase 2：受控正交发散与证伪优先排序（Diverge & Prioritize）

> **入口条件**：`opt_state/bottleneck_ledger.md` 已锁定本轮 Top-1/Top-2 瓶颈和主导路由。  
> **本阶段核心任务**：防止编码 Agent 陷入“想到第一个点子就闷头写 500 行代码”或“死磕低收益局部”，强制用**物理天花板校准发散幅度 → 4 维正交展开假设 → 用最便宜的 10 分钟探针证伪排序 → 过 Critic 自检**。  
> **按需查阅知识库**：按模型包含的层类型按需加载 [`knowledge/layers/attention_and_gated_attn.md`](../knowledge/layers/attention_and_gated_attn.md)、[`knowledge/layers/gdn_linear_attention.md`](../knowledge/layers/gdn_linear_attention.md) 或 [`knowledge/layers/mlp_moe_and_norm_head.md`](../knowledge/layers/mlp_moe_and_norm_head.md)。

---

## Step 2.1：读黑名单 & 定发散幅度

1. **先读 `opt_state/dead_ends.md`**：列出所有已标记为 `EXHAUSTED` 的 `(Target, Axis)` 和历史翻车教训，**本轮禁止重复尝试同类方案**。
2. **根据 Roofline 比值决定发散尺度**：
   - 若主导阶段的 `actual_ms / ideal_ms > 1.8×` → **大尺度发散**（优先从并发容量、精度分层、串行 SM 墙重构、整段大融合、调度空泡消除里找 `15%–200%` 级杠杆）；
   - 若 `1.2× ~ 1.8×` → **中尺度发散**（融合接缝、cuBLASLt/MMA 满速通道、KV 压缩扩 `maxB`、尾波缩桶）；
   - 若 `< 1.2×` → **逼近物理墙**：要么专攻微架构功耗墙/L2 光栅化（`3%–12%`），要么跳出当前算子，向 **算法级减算力**（前景稀疏 / 共享前缀 / MTP `🧪`）发散。

---

## Step 2.2：按模型架构特征强制自问（Architecture Divergence Prompts）

结合 `opt_state/model_dag.md` 的模型家族，逐条核对以下发散问题清单：

- **若含标准 `MHA / GQA`**（详见 [`layers/attention_and_gated_attn.md §一`](../knowledge/layers/attention_and_gated_attn.md)）：
  - Q/K/V 是否已横向合并？`QK-Norm + RoPE + KV Write` 是否仍是 3–4 个碎核？
  - KV Cache 是否卡住了 `max_batch`？压到 FP8 / NVFP4 KV 后，核内是**原生 Tensor Core MMA 消费**还是软件解包白白吃光带宽红利？
  - Decode Attention 在 `GQA >= 4` 下是否用了 **Swap-AB 整页 16-Token 原生 MMA**？
- **若含 `Gated Attention`**（如 Qwen3.5 / MiniCPM-V-4.7，专项细节与回退教训见 [`layers/attention_and_gated_attn.md §二`](../knowledge/layers/attention_and_gated_attn.md)）：
  - 是否核对了 `q_proj` 是按头交错 `[Q_h, Gate_h]` 还是整块拼接？`W_gate` 是否已拼进 QKV GEMM？后处理是否仍在独立拷出 `d_gate_` 而不是按 Stride 原位直读？（注意 `D=256` Prefill Epilogue 强融寄存器膨胀的教训，先验微基准！）
- **若含 `GDN / 线性注意力`**（专项细节与真实调优记录见 [`layers/gdn_linear_attention.md`](../knowledge/layers/gdn_linear_attention.md)）：
  - `conv_w` 是否已在 `init()` 转置为 `[4, C]`？Prefill 是否按 `(seq, head)` 串行导致活跃 CTA 数远小于 `hw_spec.json` 的 `sm_count`（掉进低 SM 墙）？能否切 **时间维并行 Conv1d + 8-Warp 并行求逆 `Chunkwise Parallel WY (C=32)`**？
  - Decode 是否合并为 **5-in-1 单核**（Cycle-0 `__ldcs` 预取 + 无取模 3 槽 Ring Buffer + 离线 FP16 `__hfma2` 守住寄存器悬崖 + `E5M2+NVFP4` 按列状态压缩）？（注意：严禁跨层共享正交 GDN 状态！）
- **若含 `稀疏 MoE` 或 `Dense FFN`**（详见 [`layers/mlp_moe_and_norm_head.md`](../knowledge/layers/mlp_moe_and_norm_head.md)）：
  - 是否在逐专家循环 Launch？是否已改 `plan_tiles` 单次 Grouped Launch？
  - Pass 1 是否把 `SwiGLU + Inline Quant` 吸进 Epilogue？Pass 2 是否复用死 SMEM 做 Warp 合并 + 原生 `half2` 原子？高并发 `B >= 128` 是否切了大 `TILE_M=64`？Shared Expert 能否双流重叠？
- **若含 `ViT + LLM 多模态`**：
  - ViT 是否卡在大量图像 patch 上？中层前景显著性动态剪枝（**必须放在第 1 个 Full-Attn 锚点层之后！**）+ 剪枝后重建 M-RoPE 与调度器有效 token 预算能省多少？
  - 图像解码是否仍在用 Base64 或阻塞 GPU 主线程？
- **若含 `Sparse Attn / MLA / 滑窗` (`🧪 建议探索路径`)**：
  - 能否按 Page/Block 粗粒度对齐做 0-Sync 选块？MLA Decode 能否做权重吸收直接在潜向量 `c_KV` 上算 Attention？

---

## Step 2.3：强制填写 4 维正交假设池（`opt_state/hypothesis_queue.md`）

按 [`templates/02_hypothesis_and_ledger.md`](../templates/02_hypothesis_and_ledger.md) 写出 **3–5 条候选假设**，满足三条硬规矩：
1. **至少横跨 3 个不同维度**（从 `[Alg/Prec]`、`[GEMM/ISA]`、`[Fusion/Mem]`、`[Pipe/Sched]` 中选，排除已 `EXHAUSTED` 维度）；
2. **每条必须手算出理论收益上限**（例：“消灭 4 张 `[1024, 2048] BF16` 中间张量 × 32 层 = 省 `1.0 GB/step` ÷ `1,580 GB/s` = 最多省 `0.63 ms/step`（5.3%）”——**算不出省了多少字节/FLOPs/空泡的拍脑袋假设直接划掉！**）；
3. **每条必须绑定一个 10 分钟内可证伪的最小探针**（例：量化先跑 32 样本 Python 精度探针；新融合核先跑独立 microbench + `ptxas -v`；调度改法先数日志里的 `prefill_batches` 与 `avg_B`）。

---

## Step 2.4：选定唯一 Top-1 实验 + 过 Pre-Code Critic 四问自检

1. 按 **`理论收益上限 / (实现代价 × 风险)`** 排序，结合 Phase 1 的硬路由，**本轮只选 1 条（严格单变量！）** 标记为 `SELECTED TOP-1`；
2. 填写 [`templates/03_gate_and_critic_report.md`](../templates/03_gate_and_critic_report.md) 的 **Part A Pre-Code Critic 四问自检**；
3. 任何 1 问为 `BLOCK`（如用错硬件指令、理论上限 `< 3%`、重复了 `dead_ends.md` 路线），立刻淘汰并顺延下一条假设。

> Critic 4 问全 `PASS` → 按 `SELECTED TOP-1` 的目标维度，加载**唯一对应**的执行 Playbook：
> - 维度 `[Fusion/Mem]` → **[Playbook A：融合与访存](playbook_a_memory_and_fusion.md)**
> - 维度 `[GEMM/ISA]` / `[Alg/Prec]` → **[Playbook B：GEMM、分层精度与 `J/TF` 功耗墙](playbook_b_gemm_and_compute.md)**
> - 维度 `[Pipe/Sched]` → **[Playbook C：管线与调度](playbook_c_pipeline_and_serving.md)**

---

## Step 2.5：单核逼近物理墙后的「五层高维跃迁树」（跨 GPU / 跨模型通用）

当单核有效带宽与算力均已达到目标 GPU 物理极限的 **`> 80%–85%`**、`Spill == 0`、`nsys` 空泡 `< 5%` 时，继续抠单个 Kernel 的边际收益通常 `< 2%`。此时 Harness **必须停止微调单核**，按以下 5 层高维杠杆依次生成跨层假设（不依赖特定 GPU 或特定模型）：

1. **跃迁层 ①：压缩驻留状态 → 倍增并发 `max_batch` 与算术强度（Capacity → Arithmetic Intensity）**
   - Decode 吞吐受限于“每搬一遍权重能同时喂多少条活跃序列”。当单核带宽摸顶时，把 KV Cache 或线性状态（SSM / GDN / 滑窗状态）按**层/列敏感度做非对称低比特量化**，并按真实数据分布 `P99.9` 紧致裁剪 `max_seq_len` + 动态零抢占页池，将 `max_batch` 推高 `2×–8×`；
   - 超大模型显存受限时，仅将高频热窗口留在 HBM，冷层权重/激活走独立流 Pinned PCIe 双缓冲异步预取（掩盖率验证标准：`wait_ms < 1% step_ms`）。
2. **跃迁层 ②：算法与架构级“少算”（Work Reduction — 质量门禁护航）**
   - **中层动态 Token 剪枝（多模态 / 长上下文）**：通过单层消融定位**首个全局注意力锚点层（Anchor Layer）**，仅在锚点层完成全局信息汇聚后剪除背景/低显著性 Token，并**同步重建下游位置编码（如 RoPE/M-RoPE）与调度器有效 Token 预算**；
   - **对抗集驱动的模块级混合精度**：用 20–32 条压力样本做单因子扫描，保护少数敏感锚点层（首尾层、Router、Projector、Attention），将占算力大头的中段 FFN/主干切入本卡最高速低比特 MMA；
   - **消除冗余前缀与冗余尾部计算**：固定系统指令做页表级 **Shared Prefix 常驻**（只算 1 次）；Prefill 仅对每条序列**末位有效 Token** 执行 `Final Norm + LM Head`；
   - **中低并发与超长上下文探索（`🧪 建议探索路径`）**：`B <= 32` 带宽受限时探索 **MTP / 投机解码**（单次读权重验证 `K+1` 步）；超长上下文探索 **Page 对齐粗粒度稀疏 Attention** 或 **MLA 潜向量权重吸收**。
3. **跃迁层 ③：跨流异构重叠与 CPU/IO 阴影隐藏（System Overlap）**
   - 将高功耗 Tensor Core 重核与低功耗独立分支（如 Shared Expert）、跨卡通信或 H2D DMA 放入 `NonBlocking` 双流并发（通过实测扫描并发分块数，防止抢占主核 SM 导致净倒退）；
   - 当 GPU 提速暴露出 CPU 喂料/分词/媒体解码等待时，解绑多进程/NUMA 亲和度、采用跨分片预读环形队列与裸二进制/GPU 硬件媒体解码；
   - **跨流显存铁律**：跨流复用的大块缓冲**必须在主计算流或静态 `ScratchArena` 统一分配**，严禁在异步副流上下文内临时动态分配导致显存被锁进副流私有池触发 `Allocator Retry`。
4. **跃迁层 ④：全生命周期负载整形与尾波消除（Workload Shaping）**
   - 在线/连续批处理启用 **Refill Watermark**（高饱和期攒够一批空槽再集中大 Chunk Prefill，少打断 Decode = 少白读数十遍全模型权重；低负载 `0 ms` 直入保 TTFT）+ **O(1) Swap-and-Pop 紧致化自动缩 Graph 桶**；
   - 离线大批量刷库启用 **长度分桶（Phased-Wave Length Bucketing）**，让同批请求几乎同拍 EOS，消灭单条长序列拖住整批大桶的长尾。
5. **跃迁层 ⑤：硅片物理工作点标定（Hardware Operating Point）**
   - 在软件手段全部收口后，按 [`hardware/cross_arch_recon_and_redlines.md §3`](../knowledge/hardware/cross_arch_recon_and_redlines.md) 检查散热策略、供电档位及按单卡逐档校验的显存/核心工作点。
