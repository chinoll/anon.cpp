#pragma once

#include "anon/json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace anon {

// ============================================================================
// Model-agnostic HuggingFace config.json metadata (plus full raw JSON escape hatch)
// ============================================================================
struct ModelConfig {
    std::string model_dir;
    std::string model_type;
    std::vector<std::string> architectures;

    int hidden_size = 0;
    int intermediate_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool tie_word_embeddings = false;

    // Optional MoE / Hybrid metadata
    int num_local_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int linear_num_key_heads = 0;
    int linear_num_value_heads = 0;
    int linear_key_head_dim = 0;
    int linear_value_head_dim = 0;
    int linear_conv_kernel_dim = 0;

    // Special token IDs parsed from config.json / generation_config.json
    int32_t bos_token_id = -1;
    std::vector<int32_t> eos_token_ids;
    int32_t pad_token_id = -1;

    // Full raw parsed JSONs so model plugins can read arbitrary model-specific fields
    JsonValue raw_config;
    JsonValue raw_generation_config;

    static ModelConfig load_from_dir(const std::string& model_dir);
};

// ============================================================================
// Scheduling & Runtime Configuration (strictly battle-tested controls only)
// ============================================================================
enum class SchedulePolicy : int {
    FIFO = 0, // Natural arrival order
    SPT  = 1, // Shortest prompt first
    LPT  = 2, // Longest prompt first (highest offline batch saturation)
};

struct RuntimeConfig {
    std::string model_dir;
    std::string packed_weights_path; // Optional .tbin fast arena file; falls back to safetensors in model_dir
    std::string model_name = "default-model";

    std::vector<int> gpu_ids = {0};
    int max_batch_size = 256;
    int prefill_chunk_tokens = 4096;
    int max_seq_len = 4096;
    int default_max_new_tokens = 512;
    int page_size = 16;

    // Continuous Batching & Tail-Wave controls (actually used in hy_mt & minicpm)
    int refill_watermark = 0;          // 0 -> auto max(8, max_batch_size / 8)
    bool zero_preemption = true;       // Admit only when KV pages suffice without preemption
    bool enable_prefix_cache = true;   // Share common full pages of prompt prefix across requests
    bool enable_cuda_graph = true;     // Bucketed static CUDA Graph capture for decode
    std::vector<int> graph_buckets;    // Empty -> auto ladder up to max_batch_size

    SchedulePolicy schedule_policy = SchedulePolicy::FIFO;
    int tokenizer_threads = 8;
    int media_threads = 4;
    float kv_mem_fraction = 0.85f;
    bool enable_profile = false;
    bool verbose = true;

    // Arbitrary key-value overrides forwarded to the Skill-authored model backend
    JsonValue backend_options = JsonValue::make_object();

    int effective_refill_watermark() const {
        if (refill_watermark > 0) return refill_watermark;
        int auto_wm = max_batch_size / 8;
        return auto_wm < 1 ? 1 : auto_wm;
    }
};

struct HttpServerConfig {
    std::string host = "0.0.0.0";
    int port = 8000;
    int io_threads = 8;
    int max_connections = 1024;
    size_t max_body_bytes = 64ull * 1024 * 1024; // 64 MiB (raw binary image / batch payloads)
    int read_timeout_ms = 30000;
    std::string api_key; // Optional Bearer token auth; empty disables auth
};

} // namespace anon
