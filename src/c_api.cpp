#include "anon/c_api.h"
#include "anon/json.hpp"
#include "anon/multi_gpu_pool.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

using namespace anon;

namespace {

struct RegisteredBackend {
    AnonBackendCreateFn create_fn = nullptr;
    void* user_data = nullptr;
};

std::mutex g_reg_mu;
std::unordered_map<std::string, RegisteredBackend> g_registry;

RuntimeConfig parse_runtime_config_json(const char* json_str) {
    RuntimeConfig cfg;
    if (!json_str || json_str[0] == '\0') return cfg;
    JsonValue j = parse_json_str(json_str);
    cfg.model_dir = j.get_string("model_dir", cfg.model_dir);
    cfg.packed_weights_path = j.get_string("packed_weights_path", cfg.packed_weights_path);
    cfg.model_name = j.get_string("model_name", cfg.model_name);
    cfg.max_batch_size = static_cast<int>(j.get_int("max_batch_size", cfg.max_batch_size));
    cfg.prefill_chunk_tokens = static_cast<int>(j.get_int("prefill_chunk_tokens", cfg.prefill_chunk_tokens));
    cfg.max_seq_len = static_cast<int>(j.get_int("max_seq_len", cfg.max_seq_len));
    cfg.default_max_new_tokens = static_cast<int>(j.get_int("default_max_new_tokens", cfg.default_max_new_tokens));
    cfg.page_size = static_cast<int>(j.get_int("page_size", cfg.page_size));
    cfg.refill_watermark = static_cast<int>(j.get_int("refill_watermark", cfg.refill_watermark));
    cfg.zero_preemption = j.get_bool("zero_preemption", cfg.zero_preemption);
    cfg.enable_prefix_cache = j.get_bool("enable_prefix_cache", cfg.enable_prefix_cache);
    cfg.enable_cuda_graph = j.get_bool("enable_cuda_graph", cfg.enable_cuda_graph);
    if (const auto* gpus = j.get("gpu_ids"); gpus && gpus->is_array() && !gpus->aval.empty()) {
        cfg.gpu_ids.clear();
        for (const auto& g : gpus->aval) cfg.gpu_ids.push_back(static_cast<int>(g.as_int()));
    }
    if (const auto* bo = j.get("backend_options"); bo && bo->is_object()) {
        cfg.backend_options = *bo;
    }
    return cfg;
}

} // namespace

struct AnonPool {
    std::unique_ptr<EnginePool> pool;
};

extern "C" {

int32_t anon_register_backend(
    const char* backend_name,
    AnonBackendCreateFn create_fn,
    void* user_data) {
    if (!backend_name || !create_fn) return -1;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_registry[backend_name] = {create_fn, user_data};
    return 0;
}

AnonPool* anon_pool_create(
    const char* backend_name,
    const char* runtime_config_json) {
    if (!backend_name) return nullptr;
    RegisteredBackend reg{};
    {
        std::lock_guard<std::mutex> lk(g_reg_mu);
        auto it = g_registry.find(backend_name);
        if (it == g_registry.end()) return nullptr;
        reg = it->second;
    }

    try {
        RuntimeConfig cfg = parse_runtime_config_json(runtime_config_json);
        BackendFactoryFn factory = [reg]() -> std::unique_ptr<IModelBackend> {
            void* raw = reg.create_fn(reg.user_data);
            return std::unique_ptr<IModelBackend>(static_cast<IModelBackend*>(raw));
        };
        auto* handle = new AnonPool();
        handle->pool = std::make_unique<EnginePool>(cfg, std::move(factory));
        handle->pool->start();
        return handle;
    } catch (...) {
        return nullptr;
    }
}

int32_t anon_pool_set_shared_prefix(AnonPool* handle, const char* prefix_text) {
    if (!handle || !handle->pool || !prefix_text) return -1;
    try {
        handle->pool->register_shared_prefix_text(prefix_text);
        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t anon_pool_generate(
    AnonPool* handle,
    const char* prompt,
    int32_t max_new_tokens,
    char** out_text,
    int32_t* out_prompt_tokens,
    int32_t* out_completion_tokens) {
    if (!handle || !handle->pool || !prompt || !out_text) return -1;
    try {
        GenParams p;
        p.max_new_tokens = max_new_tokens;
        auto res = handle->pool->generate_text_sync(prompt, p);

        char* buf = static_cast<char*>(std::malloc(res.text.size() + 1));
        if (!buf) return -2;
        std::memcpy(buf, res.text.data(), res.text.size());
        buf[res.text.size()] = '\0';
        *out_text = buf;
        if (out_prompt_tokens) *out_prompt_tokens = res.prompt_tokens;
        if (out_completion_tokens) *out_completion_tokens = res.completion_tokens;
        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t anon_pool_generate_batch_utf8(
    AnonPool* handle,
    int32_t num_rows,
    const int32_t* in_offsets,
    const uint8_t* in_data,
    int32_t max_new_tokens,
    int32_t** out_offsets,
    uint8_t** out_data,
    int64_t* out_data_bytes) {
    if (!handle || !handle->pool || num_rows < 0 || !in_offsets || !out_offsets || !out_data || !out_data_bytes) {
        return -1;
    }
    try {
        std::vector<std::string> prompts(static_cast<size_t>(num_rows));
        for (int32_t i = 0; i < num_rows; ++i) {
            int32_t b = in_offsets[i], e = in_offsets[i + 1];
            if (e > b && in_data) {
                prompts[i].assign(reinterpret_cast<const char*>(in_data + b), static_cast<size_t>(e - b));
            }
        }
        GenParams p;
        p.max_new_tokens = max_new_tokens;
        auto results = handle->pool->generate_text_batch(prompts, p);

        int64_t total_bytes = 0;
        for (const auto& r : results) total_bytes += static_cast<int64_t>(r.text.size());

        auto* offs = static_cast<int32_t*>(std::malloc(static_cast<size_t>(num_rows + 1) * sizeof(int32_t)));
        auto* data = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(total_bytes > 0 ? total_bytes : 1)));
        if (!offs || !data) {
            std::free(offs);
            std::free(data);
            return -2;
        }
        int32_t cur = 0;
        for (int32_t i = 0; i < num_rows; ++i) {
            offs[i] = cur;
            if (!results[i].text.empty()) {
                std::memcpy(data + cur, results[i].text.data(), results[i].text.size());
                cur += static_cast<int32_t>(results[i].text.size());
            }
        }
        offs[num_rows] = cur;
        *out_offsets = offs;
        *out_data = data;
        *out_data_bytes = total_bytes;
        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t anon_pool_get_metrics(AnonPool* handle, AnonMetricsC* out_metrics) {
    if (!handle || !handle->pool || !out_metrics) return -1;
    auto pm = handle->pool->metrics();
    out_metrics->num_workers = pm.num_workers;
    out_metrics->total_queued = pm.total_queued;
    out_metrics->total_active_slots = pm.total_active_slots;
    out_metrics->total_max_slots = pm.total_max_slots;
    out_metrics->total_completed = pm.total_completed;
    out_metrics->total_prefill_tokens = pm.total_prefill_tokens;
    out_metrics->total_decode_tokens = pm.total_decode_tokens;
    out_metrics->aggregate_prefill_tps = pm.aggregate_prefill_tps;
    out_metrics->aggregate_decode_tps = pm.aggregate_decode_tps;
    return 0;
}

void anon_free_string(char* s) { std::free(s); }
void anon_free_buffer(void* p) { std::free(p); }

void anon_pool_destroy(AnonPool* handle) {
    if (!handle) return;
    if (handle->pool) handle->pool->stop();
    delete handle;
}

} // extern "C"
