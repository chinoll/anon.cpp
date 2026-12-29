# `anon.cpp` 扩展指南（5 大可插拔适配点）

`anon.cpp` 的定位是**轻量、零推理后端的服务与调度适配层**：
- **零内置模型后端**：不绑定任何 Transformer/VLM/GDN/MoE 实现；
- **零热路径抽象开销**：所有扩展点均为每请求（per-request）或每批（per-batch）虚调用一次，**绝不侵入 GPU Kernel 或 token 级热点循环**；
- **全可插拔**：既可以单独通过 C++ 库静态/动态嵌入，也可以编译为一个 `.so` 插件交给 `anon_server --backend <plugin.so>` 一键挂载。

---

## 1. 必选扩展点：`IModelBackend`（推理后端）

头文件：[`include/anon/backend.hpp`](../include/anon/backend.hpp)

用户（或优化 Skill，如 [`docs/optimization_skill/SKILL.md`](optimization_skill/SKILL.md)）只需实现 3 个必选虚函数（另含 4 个可选生命周期钩子）：

```cpp
#include "anon/backend.hpp"
#include "anon/plugin_loader.hpp"

class MyModelBackend final : public anon::IModelBackend {
public:
    // 可选：声明该后端针对的优化目标硬件与 CUDA / 驱动最低版本（加载时在 init() 之前自动校验，
    // 若实际运行环境不符会立即输出醒目 WARNING 提示可能导致性能大幅下降或运行崩溃）
    anon::HardwareTarget target_hardware() const override {
        return {"sm_120a", "RTX 5090", 0, -1, 170, 32, "12.8", "570.0"};
    }

    anon::ModelCapabilities init(
        int device_id,
        const anon::ModelConfig& model_cfg,
        const anon::RuntimeConfig& rt_cfg,
        anon::WeightStore& weights) override {
        // 1. 选卡、从 weights (Safetensors mmap 或 .tbin) 搬运/反量化权重到显存
        // 2. 分配 KV Cache / GDN State / ScratchArena / CUDA Graph 桶缓存
        anon::ModelCapabilities caps;
        caps.model_name = rt_cfg.model_name;
        caps.vocab_size = model_cfg.vocab_size;
        caps.max_seq_len = rt_cfg.max_seq_len;
        caps.max_slots = rt_cfg.max_batch_size;

        // 自主选择 KV / 状态管理模式：
        // - KvManagement::FrameworkPaged: 由框架分配 Paged KV 与共享前缀页表
        // - KvManagement::BackendManaged: 后端按 slot_id 自管 KV / GDN / Mamba / Radix 状态
        caps.kv_management = anon::KvManagement::FrameworkPaged;
        caps.page_size = rt_cfg.page_size;
        caps.num_kv_pages = 4096;
        return caps;
    }

    void prefill(
        const anon::PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        // 批量 Prefill -> 为 batch.items 中每条请求输出 1 个 next token ID
    }

    void decode_step(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        // 利用 batch.slot_ids (已 O(1) 紧致化) 与 batch.bucket_batch 发射静态 CUDA Graph
    }
};

// 一行导出 ABI v1 动态插件入口：
ANON_DEFINE_BACKEND_PLUGIN(MyModelBackend)
```

### `KvManagement` 模式选择

| 后端架构 | 推荐模式 | 说明 |
| :--- | :--- | :--- |
| 标准 MHA / GQA / MLA + PagedAttention | `KvManagement::FrameworkPaged` | 复用框架 `PagedKvManager`、共享前缀页表与零抢占准入 |
| 纯线性状态 / GDN / Mamba / Hybrid 自管 Radix KV | `KvManagement::BackendManaged` | 框架完全跳过页表分配，仅分配连续物理 `slot_id` 并回调 `on_slot_allocated` / `on_slot_freed` |

---

## 2. 可选扩展点：`ITokenizer`（自定义分词器）

头文件：[`include/anon/tokenizer.hpp`](../include/anon/tokenizer.hpp)

默认内置零依赖 `BpeTokenizer`（已实测 100% 对齐 Qwen3.5 / Hy-MT / Gemma 4 的 ByteLevel BPE 与 SentencePiece `▁` + `<0xXX>`）。如需对接 tiktoken、SentencePiece C++ 或多模态特殊占位分词器：

- 实现 `anon::ITokenizer`；
- 库嵌入式调用：传入 `PoolExtensions::custom_tokenizer`；
- 动态插件调用：在 `.so` 中额外写一行 `ANON_DEFINE_TOKENIZER_PLUGIN(MyTokenizer)`，`anon_server` 会自动接管。

> 框架的 `StreamingDetokenizer` 直接面向 `const ITokenizer*`，自定义分词器自动享受多字节 UTF-8 安全流式解码。

---

## 3. 可选扩展点：`ISchedulerPolicy`（自定义调度策略）

头文件：[`include/anon/scheduler.hpp`](../include/anon/scheduler.hpp)

默认内置 `DefaultSchedulerPolicy`（Refill 水位线 + `priority` 降序 + `FIFO / SPT / LPT`）。如需实现 SLA 截止时间、多租户公平队列或 Prefill 优先策略，只需约 15 行代码重写两个钩子：

```cpp
class PriorityDeadlinePolicy final : public anon::ISchedulerPolicy {
public:
    bool should_admit_prefill(const anon::SchedulerStateView& s,
                              const anon::RuntimeConfig& cfg) const override {
        return s.free_slots > 0 && s.pending_count > 0;
    }

    void order_pending(std::vector<anon::GenerationRequest>& pending,
                       const anon::RuntimeConfig&) const override {
        std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
            return a.priority > b.priority;
        });
    }
};

// 插件自动导出（或 C++ 通过 PoolExtensions::policy_factory 注入）：
ANON_DEFINE_SCHEDULER_PLUGIN(PriorityDeadlinePolicy)
```

---

## 4. 可选扩展点：`IProtocolAdapter` + `HttpStreamWriter`（自定义外部协议 / OpenAI / SSE）

头文件：[`include/anon/http_server.hpp`](../include/anon/http_server.hpp)

`anon.cpp` 内核**不捆绑** OpenAI 协议包装，而提供零缓冲流式写入器 `HttpStreamWriter` 和协议适配器接口 `IProtocolAdapter`，让用户用约 40 行代码外挂任何外部协议（OpenAI `/v1/chat/completions` SSE、Anthropic SSE、内部 RPC 或自定义二进制协议）：

```cpp
class OpenAiCompatAdapter final : public anon::IProtocolAdapter {
public:
    const char* name() const override { return "openai-sse"; }

    void register_routes(anon::HttpServer& server, anon::EnginePool& pool) override {
        server.add_stream_route("POST", "/v1/chat/completions",
            [&pool](const anon::HttpRequest& req, anon::HttpStreamWriter& writer) {
                auto body = anon::parse_json_str(req.body);
                // 1. 解析 messages -> 调用 format_chat_messages(...) 组装 prompt
                std::string prompt = body.get_string("prompt", "");
                anon::GenParams params;
                params.max_new_tokens = static_cast<int>(body.get_int("max_tokens", 256));

                // 2. 直写 SSE 响应头（TCP_NODELAY，零额外缓冲，断连即时返回 false）
                if (!writer.write_headers(200, "text/event-stream; charset=utf-8")) return;

                auto cancelled = std::make_shared<std::atomic<bool>>(false);
                std::mutex mu;
                std::condition_variable cv;
                bool done = false;

                pool.submit_text_async(prompt, params, [&](const anon::TokenEvent& ev) {
                    if (!ev.text_delta.empty()) {
                        anon::JsonValue chunk = anon::JsonValue::make_object();
                        chunk.set("delta", anon::JsonValue::make_string(ev.text_delta));
                        if (!writer.write_str("data: " + chunk.dump() + "\n\n")) {
                            cancelled->store(true, std::memory_order_relaxed);
                        }
                    }
                    if (ev.is_finished) {
                        writer.write_str("data: [DONE]\n\n");
                        std::lock_guard<std::mutex> lk(mu);
                        done = true;
                        cv.notify_one();
                    }
                }, cancelled);

                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return done; });
            });
    }
};

// 插件自动导出（或 C++ 通过 server.mount_adapter(adapter) 挂载）：
ANON_DEFINE_PROTOCOL_PLUGIN(OpenAiCompatAdapter)
```

---

## 5. 可选扩展点：`MediaLoader::register_decoder`（自定义裸二进制媒体解码）

头文件：[`include/anon/media.hpp`](../include/anon/media.hpp)

内置基于魔数零拷贝分派的 `libpng16.so.16`、`libwebp.so.7` 和懒初始化 `nvJPEG`（仅首张 JPEG 触发初始化）。如需支持 AVIF、HEIF、音频或原始传感器帧：

```cpp
pool.media_loader().register_decoder([](const uint8_t* bytes, size_t len, anon::DecodedImage& out) -> bool {
    // 识别魔数 -> 解码写入 out.width / out.height / out.rgb，返回 true；否则返回 false 交由内置解码器
    return false;
});
```

---

## 6. 可选扩展点：按 Batch Size 区间分发多套 Pipeline / 子后端

头文件：[`include/anon/backend.hpp`](../include/anon/backend.hpp)、[`include/anon/batch_router.hpp`](../include/anon/batch_router.hpp)

小 Batch（带宽受限 / GEMV / PDL）与大 Batch（算力受限 / Tensor Core GEMM）往往需要截然不同的执行流水线。`anon.cpp` 在调度器内原生集成了 `O(1)` 查表分发器 `BatchPipelineRouter`，支持两种注册形态，并自动在 `/health` 和 Prometheus `/metrics` 中上报各区间步数与 token 统计：

- **方式 A（单后端共享显存权重，按区间注册多条 Pipeline）**：在 `IModelBackend` 中重写 `register_batch_pipelines()`，返回若干互不重叠的 `[min_batch, max_batch]`（`max_batch <= 0` 表示无上限）路由；未覆盖的区间自动回退到默认 `prefill()` / `decode_step()`；`warmup_fn` 自动仅接收落入该区间的 `decode_buckets` 子集。

```cpp
std::vector<anon::BatchPipelineRoute> register_batch_pipelines() override {
    return {
        {"small_batch", 1, 1, anon::BatchMatchMode::ActiveBatch,
         [this](const anon::DecodeBatch& b, std::vector<int32_t>& out, anon::StepProfile* p) {
             decode_small_batch(b, out, p);
         },
         nullptr,
         [this](const std::vector<int>& bkts) { warmup_small_batch(bkts); }},
        {"large_batch", 2, 0, anon::BatchMatchMode::ActiveBatch,
         [this](const anon::DecodeBatch& b, std::vector<int32_t>& out, anon::StepProfile* p) {
             decode_large_batch(b, out, p);
         }},
    };
}
```

- **方式 B（多个独立 `IModelBackend` 类按区间组合）**：使用 `anon::CompositeBatchBackend` 直接按 `[min_batch, max_batch]` 挂接多套完全独立的后端实现：

```cpp
auto comp = std::make_unique<anon::CompositeBatchBackend>();
comp->add_range("small_be", 1, 8, std::make_unique<SmallBatchBackend>());
comp->add_range("large_be", 9, 0, std::make_unique<LargeBatchBackend>());
```

---

## 编译与加载 `.so` 插件

```bash
# CUDA 后端插件（使用框架提供的 ScratchArena / OneShotMetadataDMA / BucketedGraphCache 等工具）
nvcc -O3 -std=c++20 -arch=sm_120a -Xcompiler -fPIC -shared \
     -DANON_ENABLE_CUDA -Iinclude \
     my_backend.cu -o libmy_backend.so -lcudart -lcublasLt

# 一键拉起服务（自动检测插件中导出的 backend + 可选 tokenizer / scheduler / protocol 钩子）
./build/anon_server \
    --backend ./libmy_backend.so \
    --model-dir /path/to/hf_model \
    --gpus 0 --port 8000 --max-batch 256
```
