#pragma once

#include "anon/config.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace gemma4 {

struct Gemma4Config {
    int hidden_size = 2560;
    int intermediate_size = 10240;
    int num_hidden_layers = 42;
    int num_attention_heads = 8;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int global_head_dim = 512;
    int sliding_window = 512;
    int num_kv_shared_layers = 18;
    int ple_dim = 256;
    int vocab_size = 262144;
    int vocab_size_ple = 262144;
    int max_position_embeddings = 131072;

    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    float sliding_rope_theta = 10000.0f;
    float full_rope_theta = 1000000.0f;
    float full_partial_rotary_factor = 0.25f;
    bool attention_k_eq_v = false;
    bool tie_word_embeddings = true;

    // Derived per-layer metadata
    std::vector<bool> is_sliding;       // [L]
    std::vector<bool> is_kv_shared;     // [L]
    std::vector<int>  layer_head_dim;   // [L] (256 or 512)
    std::vector<int>  kv_slot_idx;      // [L] index into d_kv_slide (if sliding) or d_kv_full (if full)
    int num_slide_kv_layers = 0;        // 20 for E4B
    int num_full_kv_layers = 0;         // 4  for E4B
    int first_kv_shared_layer = 24;

    static Gemma4Config from_model_config(const anon::ModelConfig& mc) {
        Gemma4Config c;
        const anon::JsonValue* tc = mc.raw_config.get("text_config");
        const anon::JsonValue& j = (tc && tc->is_object()) ? *tc : mc.raw_config;

        c.hidden_size             = static_cast<int>(j.get_int("hidden_size", c.hidden_size));
        c.intermediate_size       = static_cast<int>(j.get_int("intermediate_size", c.intermediate_size));
        c.num_hidden_layers       = static_cast<int>(j.get_int("num_hidden_layers", c.num_hidden_layers));
        c.num_attention_heads     = static_cast<int>(j.get_int("num_attention_heads", c.num_attention_heads));
        c.num_key_value_heads     = static_cast<int>(j.get_int("num_key_value_heads", c.num_key_value_heads));
        c.head_dim                = static_cast<int>(j.get_int("head_dim", c.head_dim));
        c.global_head_dim         = static_cast<int>(j.get_int("global_head_dim", c.global_head_dim));
        c.sliding_window          = static_cast<int>(j.get_int("sliding_window", c.sliding_window));
        c.num_kv_shared_layers    = static_cast<int>(j.get_int("num_kv_shared_layers", c.num_kv_shared_layers));
        c.ple_dim                 = static_cast<int>(j.get_int("hidden_size_per_layer_input", c.ple_dim));
        c.vocab_size              = static_cast<int>(j.get_int("vocab_size", c.vocab_size));
        c.vocab_size_ple          = static_cast<int>(j.get_int("vocab_size_per_layer_input", c.vocab_size));
        c.max_position_embeddings = static_cast<int>(j.get_int("max_position_embeddings", c.max_position_embeddings));
        c.rms_norm_eps            = static_cast<float>(j.get_double("rms_norm_eps", c.rms_norm_eps));
        c.final_logit_softcapping = static_cast<float>(j.get_double("final_logit_softcapping", c.final_logit_softcapping));
        c.attention_k_eq_v        = j.get_bool("attention_k_eq_v", c.attention_k_eq_v);
        c.tie_word_embeddings     = j.get_bool("tie_word_embeddings", c.tie_word_embeddings);

        if (const auto* rp = j.get("rope_parameters"); rp && rp->is_object()) {
            if (const auto* sp = rp->get("sliding_attention"); sp && sp->is_object()) {
                c.sliding_rope_theta = static_cast<float>(sp->get_double("rope_theta", c.sliding_rope_theta));
            }
            if (const auto* fp = rp->get("full_attention"); fp && fp->is_object()) {
                c.full_rope_theta = static_cast<float>(fp->get_double("rope_theta", c.full_rope_theta));
                c.full_partial_rotary_factor = static_cast<float>(fp->get_double("partial_rotary_factor", c.full_partial_rotary_factor));
            }
        }

        c.is_sliding.assign(c.num_hidden_layers, true);
        if (const auto* lt = j.get("layer_types"); lt && lt->is_array() &&
            static_cast<int>(lt->aval.size()) == c.num_hidden_layers) {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.is_sliding[i] = (lt->aval[i].sval == "sliding_attention");
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.is_sliding[i] = ((i + 1) % 6 != 0);
            }
        }

        c.first_kv_shared_layer = c.num_hidden_layers - c.num_kv_shared_layers;
        c.is_kv_shared.assign(c.num_hidden_layers, false);
        c.layer_head_dim.assign(c.num_hidden_layers, c.head_dim);
        c.kv_slot_idx.assign(c.num_hidden_layers, -1);

        int last_slide_slot = -1;
        int last_full_slot = -1;
        c.num_slide_kv_layers = 0;
        c.num_full_kv_layers = 0;

        for (int i = 0; i < c.num_hidden_layers; ++i) {
            c.layer_head_dim[i] = c.is_sliding[i] ? c.head_dim : c.global_head_dim;
            c.is_kv_shared[i] = (c.num_kv_shared_layers > 0 && i >= c.first_kv_shared_layer);
            if (!c.is_kv_shared[i]) {
                if (c.is_sliding[i]) {
                    c.kv_slot_idx[i] = c.num_slide_kv_layers++;
                    last_slide_slot = c.kv_slot_idx[i];
                } else {
                    c.kv_slot_idx[i] = c.num_full_kv_layers++;
                    last_full_slot = c.kv_slot_idx[i];
                }
            } else {
                c.kv_slot_idx[i] = c.is_sliding[i] ? last_slide_slot : last_full_slot;
                if (c.kv_slot_idx[i] < 0) {
                    throw std::runtime_error("Gemma4Config: shared KV layer has no prior source layer");
                }
            }
        }
        return c;
    }
};

} // namespace gemma4
