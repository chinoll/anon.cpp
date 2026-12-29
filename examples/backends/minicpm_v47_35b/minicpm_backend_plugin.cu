// External `anon::IModelBackend` plugin adapting `MiniCPM-V-4.7-35B-A3B`
// (27-layer NaViT + 40-layer Qwen3.5-35B-A3B Hybrid 30-GDN + 10-Gated-Attn + 256-Expert MoE)
// onto `anon.cpp` (`KvManagement::BackendManaged` + zero-Base64 raw binary `prepare_media`).

#include "anon/backend.hpp"
#include "anon/plugin_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "mc_image.cuh"
#include "mc_image_local.cu"
#include "mc_engine_local.cu"

namespace mc_anon {

struct PreparedMediaPayload {
    mc::PreprocessedImage pre;
    int est_tokens = 0;
    uint64_t cache_key = 0;
};

class MiniCpmAnonBackend final : public anon::IModelBackend {
public:
    ~MiniCpmAnonBackend() override {
        for (auto& b : buckets_) {
            if (b.exec)  { cudaGraphExecDestroy(b.exec); b.exec = nullptr; }
            if (b.graph) { cudaGraphDestroy(b.graph);    b.graph = nullptr; }
            b.ws.destroy();
        }
        buckets_.clear();
        if (h_dec_slots_pin_) { cudaFreeHost(h_dec_slots_pin_); h_dec_slots_pin_ = nullptr; }
        preproc_.destroy();
        eng_.destroy();
    }

    anon::HardwareTarget target_hardware() const override {
        anon::HardwareTarget hw;
        hw.arch = "sm_120a";
        hw.device_name = "RTX 5090";
        hw.min_sm_count = 170;
        hw.min_vram_gb = 32;
        hw.min_cuda_version = "12.8";
        hw.min_driver_version = "570.0";
        return hw;
    }

    anon::ModelCapabilities init(
        int device_id,
        const anon::ModelConfig& /*model_cfg*/,
        const anon::RuntimeConfig& rt_cfg,
        anon::WeightStore& /*weights*/) override {
        user_max_slots_ = rt_cfg.max_batch_size;
        dummy_slot_     = user_max_slots_; // +1 isolated dummy slot for padded CUDA Graph rows!

        mc::EngineConfig cfg;
        cfg.device_id          = device_id;
        cfg.max_batch          = user_max_slots_ + 1;
        cfg.max_seq_len        = rt_cfg.max_seq_len;
        cfg.page_size          = rt_cfg.page_size;
        cfg.max_prefill_tokens = rt_cfg.prefill_chunk_tokens;
        cfg.max_vision_patches = std::max(16384, cfg.max_prefill_tokens * 4);
        cfg.weights_bin        = rt_cfg.packed_weights_path;
        cfg.gdn_mode           = mc::GdnStateMode::HYBRID_FP8_NV4;
        cfg.kv_fp8             = true;
        cfg.moe_w4a4           = true;
        cfg.moe_sh_overlap     = true;
        cfg.moe_accum_fp16     = true;
        cfg.moe_tile64_dec     = (user_max_slots_ >= 128);
        cfg.gdn_conv_fp8       = true;
        cfg.fa_sm120_dec       = true;
        cfg.lm_head_nvfp4      = true;
        cfg.l2_pin_mb          = 12;

        const auto& opt = rt_cfg.backend_options;
        if (opt.is_object()) {
            std::string wb = opt.get_string("weights_bin", "");
            if (!wb.empty()) cfg.weights_bin = wb;
            std::string gm = opt.get_string("gdn_state", "");
            if (!gm.empty()) cfg.gdn_mode = mc::parse_gdn_mode(gm);
            cfg.kv_fp8         = opt.get_bool("kv_fp8", cfg.kv_fp8);
            cfg.moe_w4a4       = opt.get_bool("moe_w4a4", cfg.moe_w4a4);
            cfg.moe_tile64_dec = opt.get_bool("moe_tile64_dec", cfg.moe_tile64_dec);
            cfg.gdn_conv_fp8   = opt.get_bool("gdn_conv_fp8", cfg.gdn_conv_fp8);
            cfg.lm_head_nvfp4  = opt.get_bool("lm_head_nvfp4", cfg.lm_head_nvfp4);
            max_slices_        = static_cast<int>(opt.get_int("max_slices", max_slices_));
            use_vit_merger_    = opt.get_bool("use_vit_merger", use_vit_merger_);
            cfg.vis_prune_layer = static_cast<int>(opt.get_int("vis_prune_layer", cfg.vis_prune_layer));
            std::string pm = opt.get_string("vis_prune_mode", "");
            if (!pm.empty()) cfg.vis_prune_mode = mc::parse_vis_prune_mode(pm);
            cfg.late_max_seq_len = static_cast<int>(opt.get_int("late_max_seq_len", cfg.late_max_seq_len));
            cfg.vit_prune_layer  = static_cast<int>(opt.get_int("vit_prune_layer", cfg.vit_prune_layer));
            cfg.vit_prune_ratio  = static_cast<int>(opt.get_int("vit_prune_ratio", cfg.vit_prune_ratio));
            cfg.fa_share_group   = static_cast<int>(opt.get_int("fa_share_group", cfg.fa_share_group));
            use_cuda_graph_      = opt.get_bool("use_cuda_graph", rt_cfg.enable_cuda_graph);
        } else {
            use_cuda_graph_ = rt_cfg.enable_cuda_graph;
        }
        if (cfg.weights_bin.empty()) {
            throw std::invalid_argument(
                "MiniCpmAnonBackend: packed weights path is required "
                "(--packed-weights <file.bin> or --backend-opt '{\"weights_bin\":\"<file.bin>\"}')");
        }

        eng_.init(cfg);
        preproc_.init(device_id, 4096 * 4096, cfg.max_vision_patches);
        slots_.assign(cfg.max_batch, SlotMeta{});
        MC_CUDA_CHECK(cudaMallocHost(&h_dec_slots_pin_, (size_t)cfg.max_batch * sizeof(int32_t)));
        for (int i = 0; i < cfg.max_batch; ++i) h_dec_slots_pin_[i] = dummy_slot_;
        h_dec_qo_.resize(cfg.max_batch + 1);
        for (int i = 0; i <= cfg.max_batch; ++i) h_dec_qo_[i] = i;

        anon::ModelCapabilities caps;
        caps.model_name            = rt_cfg.model_name.empty() ? "MiniCPM-V-4.7-35B-A3B" : rt_cfg.model_name;
        caps.vocab_size            = mc::ModelSpec::L_VOCAB;
        caps.max_seq_len           = cfg.max_seq_len;
        caps.page_size             = cfg.page_size;
        caps.kv_management         = anon::KvManagement::BackendManaged;
        caps.num_kv_pages          = 0;
        caps.max_slots             = user_max_slots_;
        caps.supports_prefix_cache = false;
        caps.supports_vision       = true;
        return caps;
    }

    void warmup(const std::vector<int>& decode_buckets) override {
        MC_CUDA_CHECK(cudaSetDevice(eng_.cfg_.device_id));
        std::vector<int> bkts = decode_buckets;
        if (bkts.empty()) {
            const int defs[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 496};
            for (int c : defs) if (c < user_max_slots_) bkts.push_back(c);
            bkts.push_back(user_max_slots_);
        }
        std::sort(bkts.begin(), bkts.end());
        bkts.erase(std::unique(bkts.begin(), bkts.end()), bkts.end());

        auto mode_of = [](const mc::QuantLinear& ql) { return (ql.fmt == mc::LF_MXFP8) ? 5 : 7; };
        auto warm_dec_gemms = [&](int Bb) {
            eng_.get_gemm_plan(Bb, 12352, 2048, mode_of(eng_.weights_.layers[0].gdn_in));
            eng_.get_gemm_plan(Bb, 2048,  4096, mode_of(eng_.weights_.layers[0].gdn_o));
            eng_.get_gemm_plan(Bb, 9216,  2048, mode_of(eng_.weights_.layers[3].fa_qkv));
            eng_.get_gemm_plan(Bb, 2048,  4096, mode_of(eng_.weights_.layers[3].fa_o));
            eng_.get_gemm_plan(Bb, 256,   2048, 4);
            eng_.get_gemm_plan(Bb, 1024,  2048, mode_of(eng_.weights_.layers[0].moe_sh_gu));
            eng_.get_gemm_plan(Bb, 2048,  512,  mode_of(eng_.weights_.layers[0].moe_sh_dn));
            for (int v0 = 0; v0 < mc::ModelSpec::L_VOCAB_PAD; v0 += 16384) {
                eng_.get_gemm_plan(Bb, std::min(16384, mc::ModelSpec::L_VOCAB_PAD - v0), 2048, mode_of(eng_.weights_.lm_head));
            }
        };

        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_qo_indptr_, h_dec_qo_.data(), (eng_.cfg_.max_batch + 1) * 4,
                                      cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_seq_slots_, h_dec_slots_pin_, eng_.cfg_.max_batch * 4,
                                      cudaMemcpyHostToDevice, eng_.stream_));

        int max_pps = ((eng_.n_early_fa_ > 0) ? eng_.early_pages_per_seq_ : eng_.late_pages_per_seq_) + 2;
        buckets_.resize(bkts.size());
        for (size_t bi = 0; bi < bkts.size(); ++bi) {
            int Bb = std::min(bkts[bi], user_max_slots_);
            buckets_[bi].B = Bb;
            buckets_[bi].ws.init(0, 1ull * 1024 * 1024);
            std::vector<int32_t> init_kvi(Bb + 1);
            for (int s = 0; s <= Bb; ++s) init_kvi[s] = s * max_pps;
            buckets_[bi].plan = mc::fi_plan_paged_fa(
                buckets_[bi].ws, h_dec_qo_.data(), init_kvi.data(), Bb, Bb, eng_.cfg_.page_size,
                /*causal=*/false, /*enable_cuda_graph=*/true, /*uniform_q_len=*/1,
                eng_.stream_, /*disable_split_kv=*/true, eng_.cfg_.kv_fp8);
            warm_dec_gemms(Bb);
            if (use_cuda_graph_) {
                MC_CUDA_CHECK(cudaStreamSynchronize(eng_.stream_));
                MC_CUDA_CHECK(cudaStreamBeginCapture(eng_.stream_, cudaStreamCaptureModeRelaxed));
                mc::k_embed_and_scatter_vision<<<Bb, 256, 0, eng_.stream_>>>(
                    eng_.d_dec_meta_, eng_.weights_.lm_embed_w, nullptr, nullptr, eng_.d_x_, Bb, 2048, nullptr);
                eng_.run_lm_layers(Bb, Bb, false, buckets_[bi].plan, false,
                                   nullptr, nullptr, nullptr, nullptr, &buckets_[bi].ws);
                eng_.run_lm_head_async(Bb, eng_.d_x_, nullptr, /*advance_conv_ring=*/true);
                MC_CUDA_CHECK(cudaStreamEndCapture(eng_.stream_, &buckets_[bi].graph));
                MC_CUDA_CHECK(cudaGraphInstantiate(&buckets_[bi].exec, buckets_[bi].graph, nullptr, nullptr, 0));
            }
        }
        MC_CUDA_CHECK(cudaStreamSynchronize(eng_.stream_));
    }

    void on_slot_allocated(int32_t slot_id) override {
        if (slot_id >= 0 && slot_id < (int32_t)slots_.size()) {
            slots_[slot_id] = SlotMeta{};
        }
    }

    void on_slot_freed(int32_t slot_id) override {
        if (slot_id >= 0 && slot_id < (int32_t)slots_.size()) {
            slots_[slot_id] = SlotMeta{};
        }
    }

    std::shared_ptr<void> prepare_media(
        const std::vector<anon::DecodedImage>& images,
        const std::vector<std::vector<uint8_t>>& raw_media_bytes,
        std::vector<int32_t>& prompt_tokens_inout) override {
        const bool has_rgb = (!images.empty() && !images[0].empty());
        const bool has_raw = (!raw_media_bytes.empty() && !raw_media_bytes[0].empty());
        if (!has_rgb && !has_raw) return nullptr;

        const bool already_has_img =
            std::find(prompt_tokens_inout.begin(), prompt_tokens_inout.end(),
                      mc::ModelSpec::IMAGE_TOKEN_ID) != prompt_tokens_inout.end();
        std::vector<int32_t> user_ids = (prompt_tokens_inout.empty() || already_has_img)
                                            ? mc::preset_en_caption_prompt_ids()
                                            : prompt_tokens_inout;
        auto payload = std::make_shared<PreparedMediaPayload>();
        {
            std::lock_guard<std::mutex> lk(preproc_mu_);
            if (has_rgb) {
                const int src_w = images[0].width;
                const int src_h = images[0].height;
                const bool slice_mode = (max_slices_ > 1);
                auto* imp = preproc_.impl_;
                MC_CUDA_CHECK(cudaSetDevice(imp->device_id));
                imp->ensure_rgb(images[0].rgb.size());
                MC_CUDA_CHECK(cudaMemcpyAsync(imp->d_rgb, images[0].rgb.data(), images[0].rgb.size(),
                                              cudaMemcpyHostToDevice, imp->stream));
                imp->ensure_pv((size_t)3 * 14 * (slice_mode ? 12288 : 2048) * 14);
                mc::ImageSlicePlan plan = mc::plan_minicpmv47_slices(src_h, src_w, max_slices_, 448, 14, slice_mode);
                imp->ensure_tmp((size_t)src_h * std::max(plan.thumb_w, plan.refine_w) * 3);
                {
                    dim3 blk_h(256, 1), grd_h((plan.thumb_w + 255) / 256, src_h);
                    mc::k_bicubic_h_rgb<<<grd_h, blk_h, 0, imp->stream>>>(imp->d_rgb, imp->d_tmp, src_h, src_w, plan.thumb_w);
                    dim3 blk_v(16, 16), grd_v((plan.thumb_w + 15) / 16, (plan.thumb_h + 15) / 16);
                    mc::k_bicubic_v_norm_navit_bf16<<<grd_v, blk_v, 0, imp->stream>>>(
                        imp->d_tmp, imp->d_pv, src_h, plan.thumb_h, plan.thumb_w, 1, 1, 0, plan.total_patches);
                }
                if (plan.grid_y > 0 && plan.grid_x > 0) {
                    int thumb_patches = (plan.thumb_h / 14) * (plan.thumb_w / 14);
                    dim3 blk_h(256, 1), grd_h((plan.refine_w + 255) / 256, src_h);
                    mc::k_bicubic_h_rgb<<<grd_h, blk_h, 0, imp->stream>>>(imp->d_rgb, imp->d_tmp, src_h, src_w, plan.refine_w);
                    dim3 blk_v(16, 16), grd_v((plan.refine_w + 15) / 16, (plan.refine_h + 15) / 16);
                    mc::k_bicubic_v_norm_navit_bf16<<<grd_v, blk_v, 0, imp->stream>>>(
                        imp->d_tmp, imp->d_pv, src_h, plan.refine_h, plan.refine_w,
                        plan.grid_y, plan.grid_x, thumb_patches, plan.total_patches);
                }
                payload->pre.plan = plan;
                size_t pv_elems = (size_t)3 * 14 * plan.total_patches * 14;
                payload->pre.pixel_values_bf16.resize(pv_elems);
                MC_CUDA_CHECK(cudaMemcpyAsync(payload->pre.pixel_values_bf16.data(), imp->d_pv,
                                              pv_elems * 2, cudaMemcpyDeviceToHost, imp->stream));
                MC_CUDA_CHECK(cudaStreamSynchronize(imp->stream));
                payload->pre.prompt = mc::build_minicpmv47_prompt(plan, user_ids, use_vit_merger_);
            } else {
                payload->pre = preproc_.preprocess_bytes(
                    raw_media_bytes[0].data(), raw_media_bytes[0].size(),
                    user_ids, max_slices_, 448, max_slices_ > 1, use_vit_merger_);
            }
        }
        prompt_tokens_inout = payload->pre.prompt.input_ids;
        int orig_vis = payload->pre.prompt.vis_count;
        int text_tok = static_cast<int>(prompt_tokens_inout.size()) - orig_vis;
        if (!use_vit_merger_ && eng_.cfg_.vit_prune_layer > 0 && eng_.cfg_.vit_prune_ratio > 1) {
            int kept_vis = 0;
            for (const auto& hw : payload->pre.plan.target_sizes) {
                int n_sp = (hw.first / 2) * (hw.second / 2);
                kept_vis += std::max(1, (n_sp + eng_.cfg_.vit_prune_ratio - 1) / eng_.cfg_.vit_prune_ratio);
            }
            payload->est_tokens = text_tok + kept_vis;
            // Report post-ViT-prune length to scheduler so max_seq_len stop-check matches actual KV length
            prompt_tokens_inout.resize(static_cast<size_t>(payload->est_tokens));
        } else {
            payload->est_tokens = static_cast<int>(prompt_tokens_inout.size());
        }
        return payload;
    }

    int estimate_effective_prefill_tokens(
        int raw_prompt_tokens,
        const std::shared_ptr<void>& media_handle) const override {
        if (media_handle) {
            auto p = std::static_pointer_cast<PreparedMediaPayload>(media_handle);
            if (p->est_tokens > 0) return p->est_tokens;
        }
        return raw_prompt_tokens;
    }

    void prefill(
        const anon::PrefillBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        auto tp0 = std::chrono::steady_clock::now();
        MC_CUDA_CHECK(cudaSetDevice(eng_.cfg_.device_id));
        const int nb = static_cast<int>(batch.items.size());
        out_next_tokens.assign(nb, mc::ModelSpec::EOS_IM_END);
        if (nb == 0) return;

        // 1. Batched Vision Encode for items carrying media_handle
        std::vector<mc::PromptInput> eff_prompts(nb);
        std::vector<int> item_vis_off(nb, 0), item_vis_cnt(nb, 0);
        int vis_tok_off = 0;

        std::vector<int> vis_indices;
        for (int j = 0; j < nb; ++j) {
            if (batch.items[j].media_handle) {
                vis_indices.push_back(j);
            } else {
                mc::PromptInput pr;
                pr.input_ids.assign(batch.items[j].token_ids,
                                    batch.items[j].token_ids + batch.items[j].num_tokens);
                pr.pos_t.resize(pr.input_ids.size());
                for (size_t t = 0; t < pr.input_ids.size(); ++t) pr.pos_t[t] = (int32_t)t;
                pr.pos_h = pr.pos_t;
                pr.pos_w = pr.pos_t;
                pr.rope_delta = 0;
                eff_prompts[j] = std::move(pr);
            }
        }

        size_t k_beg = 0;
        while (k_beg < vis_indices.size()) {
            size_t k_end = k_beg;
            int sub_patches = 0;
            while (k_end < vis_indices.size()) {
                auto pay = std::static_pointer_cast<PreparedMediaPayload>(batch.items[vis_indices[k_end]].media_handle);
                int np = pay->pre.plan.total_patches;
                if (k_end > k_beg && sub_patches + np > eng_.cfg_.max_vision_patches) break;
                sub_patches += np;
                ++k_end;
            }
            mc::VisionBatchInput vbc;
            vbc.total_patches = sub_patches;
            vbc.use_vit_merger = use_vit_merger_;
            int chunk_w = sub_patches * 14;
            int col_off = 0;
            int sub_vis_start = vis_tok_off;
            std::vector<int> orig_vc_sub(k_end - k_beg);
            for (size_t k = k_beg; k < k_end; ++k) {
                auto pay = std::static_pointer_cast<PreparedMediaPayload>(batch.items[vis_indices[k]].media_handle);
                int sw = pay->pre.plan.total_patches * 14;
                for (int c = 0; c < 3; ++c) {
                    for (int r = 0; r < 14; ++r) {
                        std::memcpy(
                            eng_.h_vis_pv_pin_ + ((size_t)c * 14 + r) * chunk_w + col_off,
                            pay->pre.pixel_values_bf16.data() + ((size_t)c * 14 + r) * sw,
                            (size_t)sw * 2);
                    }
                }
                col_off += sw;
                vbc.target_sizes.insert(vbc.target_sizes.end(),
                                        pay->pre.plan.target_sizes.begin(),
                                        pay->pre.plan.target_sizes.end());
                int mf = use_vit_merger_ ? 16 : 4;
                orig_vc_sub[k - k_beg] = pay->pre.plan.total_patches / mf;
            }
            vbc.pixel_values_host = eng_.h_vis_pv_pin_;
            int n_vis_sub = 0;
            std::vector<uint8_t> sub_kept_mask;
            eng_.encode_vision(vbc, &n_vis_sub, nullptr,
                               eng_.d_vis_out_ + (size_t)sub_vis_start * 2048, &sub_kept_mask);
            int mask_cursor = 0;
            for (size_t k = k_beg; k < k_end; ++k) {
                int j = vis_indices[k];
                auto pay = std::static_pointer_cast<PreparedMediaPayload>(batch.items[j].media_handle);
                int ovc = orig_vc_sub[k - k_beg];
                if (!sub_kept_mask.empty()) {
                    eff_prompts[j]  = mc::filter_prompt_by_vis_mask(pay->pre.prompt, sub_kept_mask.data() + mask_cursor, ovc);
                    item_vis_off[j] = vis_tok_off;
                    item_vis_cnt[j] = eff_prompts[j].vis_count;
                    vis_tok_off    += eff_prompts[j].vis_count;
                    mask_cursor    += ovc;
                } else {
                    eff_prompts[j]  = pay->pre.prompt;
                    item_vis_off[j] = vis_tok_off;
                    item_vis_cnt[j] = ovc;
                    vis_tok_off    += ovc;
                }
            }
            k_beg = k_end;
        }
        if (!vis_indices.empty()) {
            MC_CUDA_CHECK(cudaStreamSynchronize(eng_.stream_));
        }

        // 2. LM Chunked Prefill into physical slots
        const int pages_per_seq = (eng_.n_early_fa_ > 0) ? eng_.early_pages_per_seq_ : eng_.late_pages_per_seq_;
        std::vector<int32_t> h_ids, h_vslot, h_pt, h_ph, h_pw, h_kv_pg, h_kv_off;
        std::vector<int32_t> h_starts(nb), h_lens(nb), h_slots(nb);
        std::vector<int32_t> h_qo(nb + 1, 0), h_kvi(nb + 1, 0), h_kv_idx, h_kvl(nb);
        std::vector<const mc::PromptInput*> chunk_ptrs(nb);

        for (int j = 0; j < nb; ++j) {
            int sl = batch.items[j].slot_id;
            const auto& pr = eff_prompts[j];
            chunk_ptrs[j] = &pr;
            int len = (int)pr.input_ids.size();
            h_starts[j] = (int)h_ids.size();
            h_lens[j]   = len;
            h_slots[j]  = sl;
            h_qo[j + 1] = h_qo[j] + len;

            int np = (len + eng_.cfg_.page_size - 1) / eng_.cfg_.page_size;
            int pg_base = sl * pages_per_seq;
            for (int p = 0; p < np; ++p) h_kv_idx.push_back(pg_base + p);
            h_kvi[j + 1] = (int)h_kv_idx.size();
            h_kvl[j] = (len % eng_.cfg_.page_size == 0) ? eng_.cfg_.page_size : (len % eng_.cfg_.page_size);

            int vc = 0;
            for (int t = 0; t < len; ++t) {
                h_ids.push_back(pr.input_ids[t]);
                h_pt.push_back(pr.pos_t[t]);
                h_ph.push_back(pr.pos_h[t]);
                h_pw.push_back(pr.pos_w[t]);
                h_kv_pg.push_back(pg_base + t / eng_.cfg_.page_size);
                h_kv_off.push_back(t % eng_.cfg_.page_size);
                if (pr.input_ids[t] == mc::ModelSpec::IMAGE_TOKEN_ID && vc < item_vis_cnt[j]) {
                    h_vslot.push_back(item_vis_off[j] + vc++);
                } else {
                    h_vslot.push_back(-1);
                }
            }
        }

        int T = (int)h_ids.size();
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_input_ids_,    h_ids.data(),    T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_vis_slot_idx_, h_vslot.data(),  T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_pos_t_,        h_pt.data(),     T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_pos_h_,        h_ph.data(),     T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_pos_w_,        h_pw.data(),     T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_kv_page_id_,   h_kv_pg.data(),  T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_kv_page_off_,  h_kv_off.data(), T * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_seq_starts_,   h_starts.data(), nb * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_seq_lens_,     h_lens.data(),   nb * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_seq_slots_,    h_slots.data(),  nb * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_qo_indptr_,    h_qo.data(),     (nb + 1) * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_kv_indptr_,    h_kvi.data(),    (nb + 1) * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_kv_indices_,   h_kv_idx.data(), h_kv_idx.size() * 4, cudaMemcpyHostToDevice, eng_.stream_));
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_kv_last_len_,  h_kvl.data(),    nb * 4, cudaMemcpyHostToDevice, eng_.stream_));

        auto prune_ctx = eng_.prepare_prefill_prune(chunk_ptrs, h_starts, h_lens, h_slots);
        mc::PrefillPlanHandle pplan{};
        if (!prune_ctx.active || eng_.n_early_fa_ > 0) {
            pplan = mc::fi_plan_paged_fa(
                eng_.fi_ws_, h_qo.data(), h_kvi.data(), T, nb, eng_.cfg_.page_size,
                true, false, -1, eng_.stream_, false, eng_.cfg_.kv_fp8);
        }
        mc::k_embed_and_scatter_vision<<<T, 256, 0, eng_.stream_>>>(
            eng_.d_input_ids_, eng_.weights_.lm_embed_w,
            vis_indices.empty() ? nullptr : eng_.d_vis_out_,
            eng_.d_vis_slot_idx_, eng_.d_x_, T, 2048, nullptr);
        eng_.run_lm_layers(T, nb, true, pplan, false, nullptr, nullptr, nullptr, nullptr, nullptr, &prune_ctx);
        mc::k_gather_last_tokens<<<nb, 256, 0, eng_.stream_>>>(
            eng_.d_x_, prune_ctx.active ? eng_.d_seq_starts_p_ : eng_.d_seq_starts_,
            prune_ctx.active ? eng_.d_seq_lens_p_ : eng_.d_seq_lens_, eng_.d_last_h_, nb);
        eng_.run_lm_head(nb, eng_.d_last_h_, out_next_tokens.data(), nullptr, /*advance_conv_ring=*/false);

        for (int j = 0; j < nb; ++j) {
            int sl = batch.items[j].slot_id;
            slots_[sl].cur_len      = h_lens[j];
            slots_[sl].cur_len_late = prune_ctx.active ? prune_ctx.h_lens_pruned[j] : h_lens[j];
            slots_[sl].rope_delta   = eff_prompts[j].rope_delta;
        }
        // Restore invariant decode qo_indptr
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_qo_indptr_, h_dec_qo_.data(), (eng_.cfg_.max_batch + 1) * 4,
                                      cudaMemcpyHostToDevice, eng_.stream_));

        if (opt_profile) {
            opt_profile->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            opt_profile->gpu_ms   = opt_profile->total_ms;
        }
    }

    void decode_step(
        const anon::DecodeBatch& batch,
        std::vector<int32_t>& out_next_tokens,
        anon::StepProfile* opt_profile) override {
        auto td0 = std::chrono::steady_clock::now();
        MC_CUDA_CHECK(cudaSetDevice(eng_.cfg_.device_id));

        const int B_act = batch.active_batch;
        out_next_tokens.resize(B_act);
        if (B_act == 0) return;

        size_t bi = buckets_.size() - 1;
        for (size_t k = 0; k < buckets_.size(); ++k) {
            if (buckets_[k].B >= B_act) { bi = k; break; }
        }
        auto& bkt = buckets_[bi];
        const int B_step = bkt.B;

        int32_t* p_tok   = eng_.h_dec_meta_ + 0 * eng_.dec_meta_stride_;
        int32_t* p_pos   = eng_.h_dec_meta_ + 1 * eng_.dec_meta_stride_;
        int32_t* p_pg    = eng_.h_dec_meta_ + 2 * eng_.dec_meta_stride_;
        int32_t* p_po    = eng_.h_dec_meta_ + 3 * eng_.dec_meta_stride_;
        int32_t* p_kvi   = eng_.h_dec_meta_ + 4 * eng_.dec_meta_stride_;
        int32_t* p_kvl   = eng_.h_dec_meta_ + 5 * eng_.dec_meta_stride_;
        int32_t* p_kvidx = eng_.h_dec_meta_ + 6 * eng_.dec_meta_stride_;
        int32_t* pe_pg   = (eng_.n_early_fa_ > 0) ? (eng_.h_dec_meta_early_ + 0 * eng_.dec_meta_stride_) : nullptr;
        int32_t* pe_po   = (eng_.n_early_fa_ > 0) ? (eng_.h_dec_meta_early_ + 1 * eng_.dec_meta_stride_) : nullptr;
        int32_t* pe_kvi  = (eng_.n_early_fa_ > 0) ? (eng_.h_dec_meta_early_ + 2 * eng_.dec_meta_stride_) : nullptr;
        int32_t* pe_kvl  = (eng_.n_early_fa_ > 0) ? (eng_.h_dec_meta_early_ + 3 * eng_.dec_meta_stride_) : nullptr;
        int32_t* pe_kvidx= (eng_.n_early_fa_ > 0) ? (eng_.h_dec_meta_early_ + 4 * eng_.dec_meta_stride_) : nullptr;

        int kv_cursor = 0, ekv_cursor = 0;
        p_kvi[0] = 0;
        if (eng_.n_early_fa_ > 0) pe_kvi[0] = 0;

        for (int i = 0; i < B_step; ++i) {
            if (i < B_act) {
                int sl = batch.slot_ids[i];
                h_dec_slots_pin_[i] = sl;
                int l_base = sl * eng_.late_pages_per_seq_;
                int e_base = sl * eng_.early_pages_per_seq_;
                int pos_early = slots_[sl].cur_len;
                int new_early = pos_early + 1;
                int pos_late  = slots_[sl].cur_len_late;
                int new_late  = pos_late + 1;

                p_tok[i] = batch.input_token_ids[i];
                p_pos[i] = pos_early + slots_[sl].rope_delta;
                p_pg[i]  = l_base + pos_late / eng_.cfg_.page_size;
                p_po[i]  = pos_late % eng_.cfg_.page_size;
                slots_[sl].cur_len      = new_early;
                slots_[sl].cur_len_late = new_late;

                int np_l = (new_late + eng_.cfg_.page_size - 1) / eng_.cfg_.page_size;
                for (int p = 0; p < np_l; ++p) p_kvidx[kv_cursor++] = l_base + p;
                p_kvi[i + 1] = kv_cursor;
                p_kvl[i] = (new_late % eng_.cfg_.page_size == 0) ? eng_.cfg_.page_size : (new_late % eng_.cfg_.page_size);

                if (eng_.n_early_fa_ > 0) {
                    pe_pg[i] = e_base + pos_early / eng_.cfg_.page_size;
                    pe_po[i] = pos_early % eng_.cfg_.page_size;
                    int np_e = (new_early + eng_.cfg_.page_size - 1) / eng_.cfg_.page_size;
                    for (int p = 0; p < np_e; ++p) pe_kvidx[ekv_cursor++] = e_base + p;
                    pe_kvi[i + 1] = ekv_cursor;
                    pe_kvl[i] = (new_early % eng_.cfg_.page_size == 0) ? eng_.cfg_.page_size : (new_early % eng_.cfg_.page_size);
                }
            } else {
                h_dec_slots_pin_[i] = dummy_slot_;
                int l_base = dummy_slot_ * eng_.late_pages_per_seq_;
                int e_base = dummy_slot_ * eng_.early_pages_per_seq_;
                p_tok[i] = 0; p_pos[i] = 0; p_pg[i] = l_base; p_po[i] = 0;
                p_kvidx[kv_cursor++] = l_base;
                p_kvi[i + 1] = kv_cursor;
                p_kvl[i] = 1;
                if (eng_.n_early_fa_ > 0) {
                    pe_pg[i] = e_base; pe_po[i] = 0;
                    pe_kvidx[ekv_cursor++] = e_base;
                    pe_kvi[i + 1] = ekv_cursor;
                    pe_kvl[i] = 1;
                }
            }
        }

        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_seq_slots_, h_dec_slots_pin_, B_step * 4, cudaMemcpyHostToDevice, eng_.stream_));
        size_t dma_bytes = (6 * eng_.dec_meta_stride_ + (size_t)kv_cursor) * sizeof(int32_t);
        MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_dec_meta_, eng_.h_dec_meta_, dma_bytes, cudaMemcpyHostToDevice, eng_.stream_));
        if (eng_.n_early_fa_ > 0) {
            size_t edma_bytes = (4 * eng_.dec_meta_stride_ + (size_t)ekv_cursor) * sizeof(int32_t);
            MC_CUDA_CHECK(cudaMemcpyAsync(eng_.d_dec_meta_early_, eng_.h_dec_meta_early_, edma_bytes, cudaMemcpyHostToDevice, eng_.stream_));
        }

        if (bkt.exec) {
            MC_CUDA_CHECK(cudaGraphLaunch(bkt.exec, eng_.stream_));
            MC_CUDA_CHECK(cudaMemcpyAsync(p_tok, eng_.d_best_id_, B_act * 4, cudaMemcpyDeviceToHost, eng_.stream_));
            MC_CUDA_CHECK(cudaStreamSynchronize(eng_.stream_));
        } else {
            mc::k_embed_and_scatter_vision<<<B_step, 256, 0, eng_.stream_>>>(
                eng_.d_dec_meta_, eng_.weights_.lm_embed_w, nullptr, nullptr, eng_.d_x_, B_step, 2048, nullptr);
            eng_.run_lm_layers(B_step, B_step, false, bkt.plan, false, nullptr, nullptr, nullptr, nullptr, &bkt.ws);
            eng_.run_lm_head_async(B_step, eng_.d_x_, nullptr, /*advance_conv_ring=*/true);
            MC_CUDA_CHECK(cudaMemcpyAsync(p_tok, eng_.d_best_id_, B_act * 4, cudaMemcpyDeviceToHost, eng_.stream_));
            MC_CUDA_CHECK(cudaStreamSynchronize(eng_.stream_));
        }

        std::memcpy(out_next_tokens.data(), p_tok, B_act * sizeof(int32_t));
        if (opt_profile) {
            opt_profile->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            opt_profile->gpu_ms   = opt_profile->total_ms;
        }
    }

private:
    struct SlotMeta {
        int cur_len = 0;
        int cur_len_late = 0;
        int rope_delta = 0;
    };
    struct DecBucket {
        int B = 0;
        mc::FlashInferWorkspace ws;
        mc::PrefillPlanHandle plan;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };

    mc::MiniCpmV47Engine eng_;
    mc::GpuImagePreprocessor preproc_;
    std::mutex preproc_mu_;
    std::unordered_map<uint64_t, std::shared_ptr<PreparedMediaPayload>> requeue_cache_;
    int user_max_slots_ = 128;
    int dummy_slot_ = 128;
    int max_slices_ = 1;
    bool use_vit_merger_ = true;
    bool use_cuda_graph_ = true;
    std::vector<SlotMeta> slots_;
    int32_t* h_dec_slots_pin_ = nullptr;
    std::vector<int32_t> h_dec_qo_;
    std::vector<DecBucket> buckets_;
};

} // namespace mc_anon

ANON_DEFINE_BACKEND_PLUGIN(mc_anon::MiniCpmAnonBackend)
