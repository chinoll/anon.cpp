> [← 返回主状态机](../SKILL.md) | [模板：01_recon_and_baseline.md](../templates/01_recon_and_baseline.md) | [下一阶段：Phase 1 证据采集与路由](phase1_profile_and_route.md)

# Phase 0：对照 Python/`transformers` 快速搭建 V1 后端基础架构

> **核心原则**：由于 `anon.cpp` 框架本身**零内置推理后端**，Phase 0 的首要目标是 **严格对照 Python / `transformers` 的参考实现，最快速度完成干净、可扩展的 V1 后端基础架构搭建并跑通 100% 数值对齐**。  
> **关于 V1 阶段的优化尺度**：V1 期间的优化遵循 **“按直觉顺带、尽力即可（Best-Effort）”**——架构设计上留好演进空间，顺手就能写好的简单优化（如拼 QKV/GateUp、用 `cuBLASLt` / 现成 Attention 库、基础向量化融合）直接带上，**但绝不因为死磕某项复杂优化而阻塞 V1 产出**！深度 Profiling 与多轮压榨一律放到 V1 落盘后的 Phase 1–4。  
> **按需查阅知识库**：
> - 跨代硬件指令红线与陌生卡侦察 → [`knowledge/hardware/cross_arch_recon_and_redlines.md`](../knowledge/hardware/cross_arch_recon_and_redlines.md)（若目标卡为 `SM120`，加读 [`knowledge/hardware/sm120_blackwell.md`](../knowledge/hardware/sm120_blackwell.md)）
> - 模型层结构参考 → [`knowledge/layers/attention_and_gated_attn.md`](../knowledge/layers/attention_and_gated_attn.md) · [`gdn_linear_attention.md`](../knowledge/layers/gdn_linear_attention.md) · [`mlp_moe_and_norm_head.md`](../knowledge/layers/mlp_moe_and_norm_head.md)

---

## 第一半程（Phase 0A）：工作负载画像、快速侦察与 `transformers` 黄金对照（目标 ≤ 15 分钟）

### Step 0A.0：确认用户工作负载画像（动工前必问！）
在写第一行算子前，先向用户明确目标业务场景并落盘进 `opt_state/hw_spec.json` / `vram_budget.md`：
- **Batch / 并发区间**：`BS=1` 极低延迟、小并发、还是大并发吞吐？（具体小/大 Batch 分界 $M_{\text{cross}}$ 在 Step 0A.1 实测完 `hw_spec.json` 带宽与 `cuBLASLt` 小 M 交叉点后确定；若两端都要，在架构层一开始就拆出 `*_small_batch_*` 与大 Batch 两条独立执行路径并按实测 $M_{\text{cross}}$ 路由！）
- **输入输出分布与核心 SLA**：真实 `in/out` 长度、是否多模态/共享前缀，优先指标是 `TTFT` / 单流 `Decode TPS` / `E2E` 还是整卡 `req/s` & `tok/s`。

### Step 0A.1：硬件实测建档 → `opt_state/hw_spec.json`
严禁靠背白皮书猜参数。按 [`hardware/cross_arch_recon_and_redlines.md`](../knowledge/hardware/cross_arch_recon_and_redlines.md) 的 5 分钟侦察协议快速测出目标卡真实持续带宽、各精度热稳态 TFLOPS / Ridge Point 与 ISA 能力位，写入 `opt_state/hw_spec.json`。

### Step 0A.2：对照 Python / `transformers` 拆解架构 → `opt_state/model_dag.md` + `vram_budget.md`
1. **读齐 4 份原始真源**：
   - `config.json`（层数、维度、GQA 比例、`head_dim`、`rms_norm_eps`、`rope_theta/scaling`、`eos_token_ids`、MoE/GDN/ViT 字段）；
   - `model.safetensors` header（列出全部张量名、shape、dtype、scale 字段）；
   - `tokenizer.json` + `chat_template.jinja`（核对特殊 token 字节串与 ByteLevel/SentencePiece 规则）；
   - **`transformers` 参考源码 `modeling_*.py`**（逐层核对精确前向数学公式：Norm 位置与 `+1` 偏移、RoPE 旋转方式、QK-Norm、Gating、Residual 顺序、MoE Router 归一化、视觉 Merger 逻辑）。
2. **测真实数据集长度**：统计目标数据集 `prompt / output / in+out` 的 `P50 / P95 / P99 / max`，定出零截断紧凑 `max_seq_len`。
3. **建骨架账本**：列出单层算子 DAG 表、Prefill/Decode 物理下界与显存并发预算，落盘 `opt_state/model_dag.md` 与 `opt_state/vram_budget.md`。

### Step 0A.3：从 Python / `transformers` 导出黄金参考 `golden_ref`
- 用 Python `transformers` 对真实 `Sample 0` 跑一遍参考前向，落盘：
  1. 精确 `prompt_ids`（C++ tokenizer 必须 100% bit-exact）；
  2. **Layer 0 / Mid / Last 出口隐状态 + 最终 `logits` + 贪心解码前 32 步 token IDs**（V1 调试时 5 分钟二分定位任何数值偏差！）；
  3. 固定 **`N >= 20` 样本对抗质量集**（含边界长度 `L=1, 15, 16, 17` 与核心业务质量指标）。

---

## 第二半程（Phase 0B）：快速完成 V1 后端基础架构（直觉顺带优化、尽力即可）

### 1. V1 基础架构必须先搭牢的 4 根承重柱（决定后面能否轻松多轮迭代！）
1. **清晰的 `anon::IModelBackend` 插件骨架**：
   - 通过 `ANON_DEFINE_BACKEND_PLUGIN` 接入 `anon`，选定 `KvManagement::FrameworkPaged`（标准 Attention）或 `BackendManaged`（GDN/Mamba/Hybrid 自管状态）；
   - 把**权重加载、显存 Scratch/KV 管理、单层前向（Prefill/Decode 路径）、采样/LM Head** 模块化解耦，**方便后续 Phase 1–4 逐个替换单层算子或切换精度而不用重构整个引擎**！
2. **显存与缓冲布局一次理顺**：
   - 激活临时缓冲走统一 `anon::ScratchArena`（或预分配静态工作区），热循环 0 `cudaMalloc`；
   - Paged KV / 线性状态布局对齐 `page_size` 与 16B，为后续静态图预留隔离 `dummy_page`。
3. **与 `transformers` 100% 数学一致的主干前向**：
   - 严格按 `modeling_*.py` 实现每一层的前向公式（不凭猜测省略 QK-Norm、RoPE scaling 或精度转换）。
4. **可配置的开关钩子**：
   - 通过 `rt_cfg.backend_options` 预留精度/Graph/调试开关（如 `--no-cuda-graph`、`verbose`），方便后续做单变量 A/B 对比和二分排障。

### 2. V1 阶段的“直觉顺带优化”建议清单（顺手带上，尽力即可，不卡进度！）

| 顺手程度 | 直觉顺带可做项（写 V1 时不增加多少代码量） | ❌ 明确留到 Phase 1–4（绝不在 V1 死磕！） |
| :---: | :--- | :--- |
| **顺手必做** | ① 权重加载期横向拼好 `Q+K+V(+Gate)` 和 `Gate+Up`；② Dense GEMM 直接调 `cuBLASLt`（带 `64 MiB` Workspace 与 `O/Down` `beta=1.0`）；③ Attention 直接接现成成熟库（FlashInfer / FlashAttn）+ 模型原生安全精度；④ 紧致 `max_seq_len` 与 `Chunked LM Head`（避免 500MB logits 爆显存） | 严禁 V1 手写汇编/CUTLASS 定制 GEMM；严禁 V1 强上高风险全 4-bit 魔改 |
| **尽力即可** | ⑤ 顺手把简单清晰的 `RMSNorm` / `RoPE+KVWrite` / `SwiGLU` 用 `uint4` 向量化写成基础小融合核；⑥ 若现成支持顺利，直接开 `FP8 KV`、`CuBlasLtPlanCache`、基础 CUDA Graph 或 Shared Prefix（遇到阻力就先关掉，先让 V1 跑通！） | 严禁 V1 提前折腾复杂 5-in-1 融合、Swap-AB 汇编 Attention、双流 Overlap、中层剪枝或投机解码 |

### 3. 三步快速点亮并锁死 `v1_baseline.json`
1. **点亮 1（纯 Eager `B=1` 对齐 `transformers`）**：验证 C++ `prompt_ids` 0 差异；验证 `B=1` Prefill `logits` vs `golden_ref` **`cos > 0.9999`**、贪心解码 32 步对齐（若分叉，立刻用 Layer 0/Mid/Last 隐状态 5 分钟二分定位，见 [`phase4_gates_and_interrupts.md`](phase4_gates_and_interrupts.md)）。
2. **点亮 2（多并发奇数边界 + `memcheck` 清零）**：跑 `B=1, 3, 17` 与 `L=15, 16, 17`，过 `compute-sanitizer --tool memcheck,racecheck` 达到 **0 errors / 0 hazards**。
3. **点亮 3（挂载 `anon_server` 测出 `v1_baseline.json`）**：
   - 在独占 GPU 上跑通真实数据集全量压测（`N >= 2 × max_batch`）与在线 HTTP `C=1/32/64` TTFT；
   - 过 `N >= 20` 样本质量抽检确认输出流畅准确；
   - 写入 **`opt_state/baseline.json` (`version: "v1_baseline"`)**，初始化 `opt_state/opt_ledger.md` 与 `opt_state/dead_ends.md`，执行 **`git commit -m "feat: working V1 anon backend aligned with transformers"`**！

---

## 退出检查（全部打勾 → 正式开启 Phase 1–4 多轮数据驱动调优！）

- [ ] `opt_state/hw_spec.json`、`model_dag.md`、`vram_budget.md`、`golden_ref` 已落盘
- [ ] V1 `.so` 基础架构清晰模块化，能被 `anon_server` 正常挂载运行
- [ ] 与 Python/`transformers` 严格对齐（`B=1 cos > 0.9999`，多并发 `memcheck/racecheck` 0 错，质量抽检正常）
- [ ] `opt_state/baseline.json` 已记录 V1 基准并 `git commit`

> 可用 V1 后端已就位！立即进入 **[Phase 1：证据采集与硬指标路由](phase1_profile_and_route.md)**，用真实 Profile 数据驱动多轮极限优化！
