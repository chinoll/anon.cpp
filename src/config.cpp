#include "anon/config.hpp"

#include <algorithm>
#include <filesystem>

namespace fs = std::filesystem;

namespace anon {

namespace {

void append_eos_from_json(const JsonValue* v, std::vector<int32_t>& out) {
    if (!v) return;
    if (v->is_int()) {
        int32_t id = static_cast<int32_t>(v->ival);
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    } else if (v->is_array()) {
        for (const auto& elem : v->aval) {
            if (elem.is_int()) {
                int32_t id = static_cast<int32_t>(elem.ival);
                if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
            }
        }
    }
}

void parse_text_section(const JsonValue& j, ModelConfig& cfg) {
    cfg.hidden_size             = static_cast<int>(j.get_int("hidden_size", cfg.hidden_size));
    cfg.intermediate_size       = static_cast<int>(j.get_int("intermediate_size", cfg.intermediate_size));
    cfg.num_hidden_layers       = static_cast<int>(j.get_int("num_hidden_layers", cfg.num_hidden_layers));
    cfg.num_attention_heads     = static_cast<int>(j.get_int("num_attention_heads", cfg.num_attention_heads));
    cfg.num_key_value_heads     = static_cast<int>(j.get_int("num_key_value_heads",
                                      cfg.num_key_value_heads ? cfg.num_key_value_heads : cfg.num_attention_heads));
    cfg.head_dim                = static_cast<int>(j.get_int("head_dim",
                                      (cfg.num_attention_heads > 0 ? cfg.hidden_size / cfg.num_attention_heads : cfg.head_dim)));
    cfg.vocab_size              = static_cast<int>(j.get_int("vocab_size", cfg.vocab_size));
    cfg.max_position_embeddings = static_cast<int>(j.get_int("max_position_embeddings", cfg.max_position_embeddings));
    cfg.rms_norm_eps            = static_cast<float>(j.get_double("rms_norm_eps", cfg.rms_norm_eps));
    cfg.rope_theta              = static_cast<float>(j.get_double("rope_theta", cfg.rope_theta));
    cfg.tie_word_embeddings     = j.get_bool("tie_word_embeddings", cfg.tie_word_embeddings);

    // Optional MoE / Hybrid Linear-Attention (Qwen3.5 / GDN / Mixtral / DeepSeek)
    cfg.num_local_experts       = static_cast<int>(j.get_int("num_local_experts",
                                      j.get_int("num_experts", cfg.num_local_experts)));
    cfg.num_experts_per_tok     = static_cast<int>(j.get_int("num_experts_per_tok", cfg.num_experts_per_tok));
    cfg.moe_intermediate_size   = static_cast<int>(j.get_int("moe_intermediate_size", cfg.moe_intermediate_size));
    cfg.linear_num_key_heads    = static_cast<int>(j.get_int("linear_num_key_heads", cfg.linear_num_key_heads));
    cfg.linear_num_value_heads  = static_cast<int>(j.get_int("linear_num_value_heads", cfg.linear_num_value_heads));
    cfg.linear_key_head_dim     = static_cast<int>(j.get_int("linear_key_head_dim", cfg.linear_key_head_dim));
    cfg.linear_value_head_dim   = static_cast<int>(j.get_int("linear_value_head_dim", cfg.linear_value_head_dim));
    cfg.linear_conv_kernel_dim  = static_cast<int>(j.get_int("linear_conv_kernel_dim", cfg.linear_conv_kernel_dim));

    cfg.bos_token_id = static_cast<int32_t>(j.get_int("bos_token_id", cfg.bos_token_id));
    cfg.pad_token_id = static_cast<int32_t>(j.get_int("pad_token_id", cfg.pad_token_id));
    append_eos_from_json(j.get("eos_token_id"), cfg.eos_token_ids);
}

} // namespace

ModelConfig ModelConfig::load_from_dir(const std::string& model_dir) {
    ModelConfig cfg;
    cfg.model_dir = model_dir;

    fs::path cfg_path = fs::path(model_dir) / "config.json";
    if (fs::exists(cfg_path)) {
        cfg.raw_config = parse_json_file(cfg_path.string());
        cfg.model_type = cfg.raw_config.get_string("model_type", "");
        if (const auto* archs = cfg.raw_config.get("architectures"); archs && archs->is_array()) {
            for (const auto& a : archs->aval) {
                if (a.is_string()) cfg.architectures.push_back(a.sval);
            }
        }
        parse_text_section(cfg.raw_config, cfg);
        // Handle VLM nested `text_config` / `llm_config` (Qwen-VL, MiniCPM-V, Gemma-VLM, InternVL)
        if (const auto* tc = cfg.raw_config.get("text_config"); tc && tc->is_object()) {
            parse_text_section(*tc, cfg);
        } else if (const auto* lc = cfg.raw_config.get("llm_config"); lc && lc->is_object()) {
            parse_text_section(*lc, cfg);
        }
    }

    fs::path gen_path = fs::path(model_dir) / "generation_config.json";
    if (fs::exists(gen_path)) {
        cfg.raw_generation_config = parse_json_file(gen_path.string());
        append_eos_from_json(cfg.raw_generation_config.get("eos_token_id"), cfg.eos_token_ids);
        if (cfg.bos_token_id < 0) {
            cfg.bos_token_id = static_cast<int32_t>(cfg.raw_generation_config.get_int("bos_token_id", -1));
        }
    }

    return cfg;
}

} // namespace anon
