> [← 返回主状态机](../SKILL.md) | [上一阶段：Phase 2](phase2_diverge_and_prioritize.md) | [下一阶段：Phase 4 硬门禁](phase4_gates_and_interrupts.md)

# Playbook C：Pipeline、`cbatch`、尾波与零开销服务迭代子流程

> **入口触发条件**：Phase 1 命中以下任一信号时**优先抢占执行（暂停写新 CUDA Kernel！）**：
> - `nsys` GPU 空泡 `> 10%`；
> - `avg_active_slots / max_batch < 0.70` 或 `kv_preemptions > 0`；
> - `fw_host_overhead_pct > 3%` 或 `prefill_batches` 异常偏高；
> - 端到端吞吐远低于“单步理论上限 × 并发数”。
> **按需查阅知识库**：边界排雷与真实竞态翻车案例见 [`knowledge/general/profiling_sass_and_debug_ref.md`](../knowledge/general/profiling_sass_and_debug_ref.md) 与 [`knowledge/layers/mlp_moe_and_norm_head.md`](../knowledge/layers/mlp_moe_and_norm_head.md)。

---

## Step C.1：治 GPU Launch 空泡与隐式同步（先盯 `nsys` 时间线）

1. **Decode 零泡执行（Bucketed Static CUDA Graph）**：
   - 确认所有高频 Decode 桶（如 `{32, 64, 128, 192, 256, 384, ..., max_batch}`）均命中预捕获 Static CUDA Graph（单步 150+ Launch → 1 次 ~5 µs `cudaGraphLaunch`）；
   - 高并发桶（如 `B >= 128`）设 Attention `disable_split_kv = true` 实现 **Zero-Replan 静态 Plan**；
   - **安全红线**：所有 Padding 槽位 `[B_act .. B_cap)` 必须置 `kv_pid = -1` 跳过 KV 写并绑定独占 `dummy_page`（防踩坏正常请求第 0 页！）。
2. **1-Shot Contiguous Pinned DMA**：
   - 把 `token_ids / pos_ids / kv_pids / kv_poffs / kv_indptr / kv_last_len / kv_indices` 全部排在**同一块连续 `cudaMallocHost` 内存**里，每步只发 **1 次 `cudaMemcpyAsync`**；
   - 检查 `nsys cuda_api_sum` 确认无 pageable 内存触发同步退化、无副流 `cudaMalloc/torch.empty` 导致主计算流 `Allocator Retry`。

---

## Step C.2：治碎片 Prefill 与尾波空转（盯日志计数器）

1. **Refill Watermark + 批内补满预填**：
   - 高饱和区（`active_slots > max_slots - wm`）必须攒够 `wm = max(64, max_slots / 16)` 个空闲槽才允许打断 Decode 补槽，消灭 `B_new=1..4` 碎片 Prefill（每少 100 次碎片 Prefill = 少白读 100 遍全模型权重！）；低/中负载时 `free_slots >= wm` 立即 0 ms 准入保 TTFT；
   - 启动与突发期循环调用 `while (try_admit_and_prefill()) {}` 一次性喂满槽位，避免前 40 步半空 Decode！
2. **精确 Chunk 预算与零抢占准入**：
   - 开启 Shared Prefix 时按 **`prompt_len - cached_prefix`** 计 chunk 预算；开启视觉剪枝时按**剪枝后真实长度**计预算（防半空 chunk 白读 2× 权重！）；
   - 确认 `kv_preemptions == 0`：在线 SLA 服务开 `zero_preemption = true`；离线大并发刷库若 worst-case 预留腰斩 `max_batch`，切动态按需分配 + 安全页缓冲（`free_pages >= new_pages + active_count * 4`）。
3. **尾波四重锤**：
   - **O(1) 零拷贝槽位紧致化 + 自动缩桶**：用 Swap-and-Pop 维护紧凑 `active_slot_ids[0..active_b-1]`，尾部自动切小 Graph 桶（`2048 → 512 → 128 → 32`），显存里 0 字节搬移 KV/State；
   - **跨分片零停顿续填**：离线刷库用预读线程 + 环形队列跨文件喂料，消灭文件间尾波清零；
   - **长度分桶（Phased-Wave）**：离线攒 `4 × maxB` 池按长度排序分组，同批几乎同时 EOS；
   - **基准测速防失真**：确保 `N >= 2 × max_batch` 且 `avg_active_slots >= 0.98 × max_batch`，MoE 强制多样化输入。

---

## Step C.3：共享前缀页表常驻缓存（针对固定系统模板/翻译/标注任务）

- 将对齐 `page_size` 的公共前缀页在启动期只做 **1 次 Prefill**，以 `ref_count >= 1` 钉死在前缀表；
- **并发红线**：`register_shared_prefix()` 必须与 `worker_loop()` 通过 `step_mu_` 互斥；匹配前缀永远至少保留 `1` 个未缓存 token（防 `q_len == 0` 空 Prefill！）。

---

## Step C.4：压杀 Host 与薄服务层 4 大隐形杀手（目标 `fw_overhead < 2%`）

无论何种模型或显卡，只要 **`fw_host_overhead_pct > 2%–3%`**，或 `nsys` 显示步间 Host 准备与后处理耗时超过单步 GPU 耗时的 `3%`（高并发大 `active_batch` 或短步长模型下极易触发），逐项核查 Host 热点：
1. **O(1) 词表解码表**：加载期预计算 `std::vector<std::string> id_to_raw_bytes_`，消灭热线程每 token 多次 `unordered_map` 哈希查表；
2. **零堆分配循环缓冲**：`PrefillBatch / DecodeBatch / next_tokens / step_slots` 升格为常驻成员，每步仅 `.clear()` 保留 `capacity`；
3. **FIFO 零排序快路径**：待处理队列全同优先级时 O(N) 扫描跳过 `stable_sort`；
4. **HTTP / 媒体层防阻塞**：
   - 检查 `--io-threads` 是否 ≥ 目标在线并发数（防连接排队制造假高 TTFT！）；
   - 纯 POSIX `TCP_NODELAY` + `HttpStreamWriter` 零缓冲直写；
   - 多模态严禁 Base64，改裸二进制 `/generate_bin` + 多线程 `libpng/libwebp` + 懒初始化 `nvJPEG`。

---

## 退出条件

`nsys` 空泡 `< 5%`、`fw_overhead < 2%`、`kv_preemptions == 0`、`avg_active_slots` 达标 → 立刻跳转 **[Phase 4：G1–G4 硬门禁与裁决](phase4_gates_and_interrupts.md)**！
