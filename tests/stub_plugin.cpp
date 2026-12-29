// Test-only dummy plugin used EXCLUSIVELY by `tests/test_framework.cpp` to verify
// `BackendPluginLoader` (dlopen + ABI check), `InferenceRuntime`, `EnginePool`, and `HttpServer`.
// NOTE: `anon` itself ships ZERO model inference backends.

#include "anon/backend.hpp"
#include "anon/plugin_loader.hpp"

#include <stdexcept>
#include <unordered_map>

namespace {

class TestStubBackend final : public anon::IModelBackend {
public:
    anon::ModelCapabilities init(
        int /*device_id*/,
        const anon::ModelConfig& model_cfg,
        const anon::RuntimeConfig& rt_cfg,
        anon::WeightStore& weights) override {
        anon::ModelCapabilities caps;
        caps.model_name = rt_cfg.model_name;
        caps.vocab_size = model_cfg.vocab_size > 0 ? model_cfg.vocab_size : 1024;
        caps.max_seq_len = rt_cfg.max_seq_len;
        caps.page_size = rt_cfg.page_size;
        caps.max_slots = rt_cfg.max_batch_size;
        caps.supports_vision = true;

        std::string kv_mode = rt_cfg.backend_options.get_string("kv_management", "framework_paged");
        if (kv_mode == "backend_managed") {
            backend_managed_kv_ = true;
            caps.kv_management = anon::KvManagement::BackendManaged;
            caps.num_kv_pages = 0;
            caps.supports_prefix_cache = false;
        } else {
            backend_managed_kv_ = false;
            caps.kv_management = anon::KvManagement::FrameworkPaged;
            caps.num_kv_pages = 512;
            caps.supports_prefix_cache = true;
        }

        if (weights.contains("stub.next_token_id")) {
            fixed_emit_id_ = static_cast<int32_t>(weights.read_scalar_f32("stub.next_token_id"));
        }
        if (rt_cfg.backend_options.contains("emit_tokens") &&
            rt_cfg.backend_options.at("emit_tokens").is_array()) {
            for (const auto& v : rt_cfg.backend_options.at("emit_tokens").aval) {
                scripted_tokens_.push_back(static_cast<int32_t>(v.as_int()));
            }
        }
        return caps;
    }

    void on_slot_allocated(int32_t slot_id) override { slot_step_[slot_id] = 0; }
    void on_slot_freed(int32_t slot_id) override { slot_step_.erase(slot_id); }

    std::shared_ptr<void> prepare_media(
        const std::vector<anon::DecodedImage>& images,
        const std::vector<std::vector<uint8_t>>& raw_media_bytes,
        std::vector<int32_t>& /*prompt_tokens_inout*/) override {
        auto total = std::make_shared<size_t>(0);
        for (const auto& img : images) *total += img.rgb.size();
        for (const auto& raw : raw_media_bytes) *total += raw.size();
        return total;
    }

    void prefill(
        const anon::PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* /*opt_profile*/) override {
        if (batch.is_prefix_warmup) return;
        out_next_tokens.resize(batch.items.size());
        for (size_t i = 0; i < batch.items.size(); ++i) {
            if (backend_managed_kv_ && (batch.items[i].page_ids != nullptr || batch.items[i].num_pages != 0)) {
                throw std::runtime_error("BackendManaged KV should not receive framework page tables");
            }
            int step = slot_step_[batch.items[i].slot_id]++;
            out_next_tokens[i] = emit_for_step(step);
        }
    }

    void decode_step(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* /*opt_profile*/) override {
        if (backend_managed_kv_ && !batch.kv_indices.empty()) {
            throw std::runtime_error("BackendManaged KV should not receive kv_indices");
        }
        out_next_tokens.resize(static_cast<size_t>(batch.active_batch));
        for (int i = 0; i < batch.active_batch; ++i) {
            int step = slot_step_[batch.slot_ids[i]]++;
            out_next_tokens[i] = emit_for_step(step);
        }
    }

private:
    int32_t emit_for_step(int step) const {
        if (!scripted_tokens_.empty()) {
            size_t idx = static_cast<size_t>(step) < scripted_tokens_.size()
                             ? static_cast<size_t>(step)
                             : scripted_tokens_.size() - 1;
            return scripted_tokens_[idx];
        }
        return fixed_emit_id_;
    }

    bool backend_managed_kv_ = false;
    int32_t fixed_emit_id_ = 4;
    std::vector<int32_t> scripted_tokens_;
    std::unordered_map<int32_t, int> slot_step_;
};

} // namespace

ANON_DEFINE_BACKEND_PLUGIN(TestStubBackend)
