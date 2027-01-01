// Real-distribution DataComp V3_2shot_cal benchmark & token dump tool for Gemma4-E4B anon.cpp backend.

#include "anon/multi_gpu_pool.hpp"
#include "anon/plugin_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace anon;

namespace {

std::vector<std::vector<int32_t>> load_prompt_bin(const std::string& path, int limit) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open prompt bin: " + path);
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), 4);
    std::vector<uint32_t> offs(n + 1);
    ifs.read(reinterpret_cast<char*>(offs.data()), static_cast<std::streamsize>((n + 1) * 4));
    std::vector<int32_t> flat(offs[n]);
    ifs.read(reinterpret_cast<char*>(flat.data()), static_cast<std::streamsize>(offs[n] * 4));

    int use_n = std::min<int>(static_cast<int>(n), limit);
    std::vector<std::vector<int32_t>> out(use_n);
    for (int i = 0; i < use_n; ++i) {
        out[i].assign(flat.begin() + offs[i], flat.begin() + offs[i + 1]);
    }
    return out;
}

void save_output_tokens_bin(const std::string& path, const std::vector<GenerationResult>& outs) {
    std::ofstream ofs(path, std::ios::binary);
    uint32_t n = static_cast<uint32_t>(outs.size());
    ofs.write(reinterpret_cast<const char*>(&n), 4);
    std::vector<uint32_t> offs(n + 1, 0);
    for (uint32_t i = 0; i < n; ++i) offs[i + 1] = offs[i] + static_cast<uint32_t>(outs[i].output_tokens.size());
    ofs.write(reinterpret_cast<const char*>(offs.data()), static_cast<std::streamsize>((n + 1) * 4));
    for (uint32_t i = 0; i < n; ++i) {
        if (!outs[i].output_tokens.empty()) {
            ofs.write(reinterpret_cast<const char*>(outs[i].output_tokens.data()),
                      static_cast<std::streamsize>(outs[i].output_tokens.size() * 4));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string plugin_so = "./build/libgemma4_e4b_anon_plugin.so";
        std::string model_dir = "/data/ai-models/google/gemma-4-E4B-it";
        std::string prompt_bin = "/data/anon-gemma4/opt_state/golden_ref/bench_1024_unique_v3_en.bin";
        std::string dump_out_bin;
        std::vector<int> gpu_ids = {1};
        int limit = 1024;
        int repeats = 1;
        int max_batch = 512;
        int chunk_size = 4096;
        int max_new = 96;
        int max_seq_len = 1536;
        int quant_mode = 2;
        bool fp8_kv = true;
        bool nvfp4_kv = false;
        bool fp8_embed = false;
        bool fused_geglu = true;
        int lm_mode = 1; // 0=BF16, 1=MXFP8, 2=NVFP4
        bool lm_set = false;
        bool autotune = true;
        bool cuda_graph = true;
        bool fp8_attn_prefill = true;
        bool fp8_attn_decode = true;
        bool cascade_prefill = false;
        bool cascade_decode = true;
        int cascade_min_b = 64;
        int watermark = 0;
        bool pdl = false;
        bool l2_pin = false;
        int lm_chunk = 32768;
        int mlp_tile = 1024;
        int qkv_tile = 0;
        int kv_fake_fp4 = 0;
        bool shared_prefix = true;
        bool verbose = true;
        bool profile_stages = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--plugin") plugin_so = argv[++i];
            else if (a == "--model-dir") model_dir = argv[++i];
            else if (a == "--prompt-bin") prompt_bin = argv[++i];
            else if (a == "--dump-out-bin") dump_out_bin = argv[++i];
            else if (a == "--gpu") { gpu_ids = {std::stoi(argv[++i])}; }
            else if (a == "--gpus") {
                gpu_ids.clear();
                std::string s = argv[++i];
                size_t p = 0;
                while (p < s.size()) {
                    size_t c = s.find(',', p);
                    gpu_ids.push_back(std::stoi(s.substr(p, c == std::string::npos ? s.size() - p : c - p)));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
            }
            else if (a == "--limit") limit = std::stoi(argv[++i]);
            else if (a == "--repeats") repeats = std::stoi(argv[++i]);
            else if (a == "--max-batch") max_batch = std::stoi(argv[++i]);
            else if (a == "--chunk-size") chunk_size = std::stoi(argv[++i]);
            else if (a == "--max-new") max_new = std::stoi(argv[++i]);
            else if (a == "--max-seq-len") max_seq_len = std::stoi(argv[++i]);
            else if (a == "--quant-mode") quant_mode = std::stoi(argv[++i]);
            else if (a == "--fp8-kv") { fp8_kv = true; nvfp4_kv = false; }
            else if (a == "--bf16-kv") { fp8_kv = false; nvfp4_kv = false; }
            else if (a == "--nvfp4-kv") { fp8_kv = true; nvfp4_kv = true; }
            else if (a == "--fp8-embed") fp8_embed = true;
            else if (a == "--no-fp8-embed") fp8_embed = false;
            else if (a == "--fused-geglu") fused_geglu = true;
            else if (a == "--no-fused-geglu") fused_geglu = false;
            else if (a == "--lm-mxfp8") { lm_mode = 1; lm_set = true; }
            else if (a == "--lm-nvfp4") { lm_mode = 2; lm_set = true; }
            else if (a == "--lm-bf16") { lm_mode = 0; lm_set = true; }
            else if (a == "--no-autotune") autotune = false;
            else if (a == "--cuda-graph") cuda_graph = true;
            else if (a == "--no-cuda-graph") cuda_graph = false;
            else if (a == "--fp8-attn") { fp8_attn_prefill = true; fp8_attn_decode = true; }
            else if (a == "--no-fp8-attn") { fp8_attn_prefill = false; fp8_attn_decode = false; }
            else if (a == "--fp8-attn-dec-only") { fp8_attn_prefill = false; fp8_attn_decode = true; }
            else if (a == "--fp8-attn-pre-only") { fp8_attn_prefill = true; fp8_attn_decode = false; }
            else if (a == "--cascade") { cascade_prefill = true; cascade_decode = true; }
            else if (a == "--no-cascade") { cascade_prefill = false; cascade_decode = false; }
            else if (a == "--cascade-prefill") cascade_prefill = true;
            else if (a == "--no-cascade-prefill") cascade_prefill = false;
            else if (a == "--cascade-decode") cascade_decode = true;
            else if (a == "--no-cascade-decode") cascade_decode = false;
            else if (a == "--cascade-min-b") cascade_min_b = std::stoi(argv[++i]);
            else if (a == "--watermark") watermark = std::stoi(argv[++i]);
            else if (a == "--pdl") pdl = true;
            else if (a == "--l2-pin") l2_pin = true;
            else if (a == "--lm-chunk") lm_chunk = std::stoi(argv[++i]);
            else if (a == "--mlp-tile") mlp_tile = std::stoi(argv[++i]);
            else if (a == "--qkv-tile") qkv_tile = std::stoi(argv[++i]);
            else if (a == "--kv-fake-fp4") kv_fake_fp4 = std::stoi(argv[++i]);
            else if (a == "--no-prefix") shared_prefix = false;
            else if (a == "--profile-stages") profile_stages = true;
            else if (a == "--quiet") verbose = false;
        }
        if (!lm_set) lm_mode = (quant_mode > 0) ? 1 : 0;
        if (quant_mode == 0) lm_mode = 0;

        auto base = load_prompt_bin(prompt_bin, limit);
        std::vector<std::vector<int32_t>> all_p;
        all_p.reserve(base.size() * repeats);
        for (int r = 0; r < repeats; ++r) {
            for (const auto& p : base) all_p.push_back(p);
        }

        BackendPluginLoader loader;
        loader.load(plugin_so);

        RuntimeConfig rt;
        rt.model_dir = model_dir;
        rt.model_name = "Gemma4-E4B-it";
        rt.gpu_ids = gpu_ids;
        rt.max_batch_size = max_batch;
        rt.prefill_chunk_tokens = chunk_size;
        rt.max_seq_len = max_seq_len;
        rt.default_max_new_tokens = max_new;
        rt.page_size = 16;
        rt.refill_watermark = watermark;
        rt.zero_preemption = true;
        rt.enable_prefix_cache = shared_prefix;
        rt.enable_cuda_graph = cuda_graph;
        rt.verbose = verbose;
        rt.backend_options.set("quant_mode", JsonValue::make_int(quant_mode));
        rt.backend_options.set("fp8_kv", JsonValue::make_bool(fp8_kv));
        rt.backend_options.set("nvfp4_kv", JsonValue::make_bool(nvfp4_kv));
        rt.backend_options.set("fp8_embed", JsonValue::make_bool(fp8_embed));
        rt.backend_options.set("fused_geglu", JsonValue::make_bool(fused_geglu));
        rt.backend_options.set("lm_mode", JsonValue::make_int(lm_mode));
        rt.backend_options.set("autotune", JsonValue::make_bool(autotune));
        rt.backend_options.set("cuda_graph", JsonValue::make_bool(cuda_graph));
        rt.backend_options.set("fp8_attn_prefill", JsonValue::make_bool(fp8_attn_prefill));
        rt.backend_options.set("fp8_attn_decode", JsonValue::make_bool(fp8_attn_decode));
        rt.backend_options.set("cascade_prefill", JsonValue::make_bool(cascade_prefill));
        rt.backend_options.set("cascade_decode", JsonValue::make_bool(cascade_decode));
        rt.backend_options.set("cascade_min_b", JsonValue::make_int(cascade_min_b));
        rt.backend_options.set("pdl", JsonValue::make_bool(pdl));
        rt.backend_options.set("l2_pin", JsonValue::make_bool(l2_pin));
        rt.backend_options.set("lm_chunk", JsonValue::make_int(lm_chunk));
        rt.backend_options.set("mlp_tile", JsonValue::make_int(mlp_tile));
        rt.backend_options.set("qkv_tile", JsonValue::make_int(qkv_tile));
        rt.backend_options.set("kv_fake_fp4", JsonValue::make_int(kv_fake_fp4));
        if (profile_stages) rt.backend_options.set("profile_stages", JsonValue::make_bool(true));

        EnginePool pool(rt, loader.backend_factory(), loader.build_pool_extensions());
        pool.start();

        size_t common = 0;
        if (shared_prefix && base.size() >= 2) {
            common = base[0].size();
            for (size_t i = 1; i < std::min<size_t>(base.size(), 16); ++i) {
                size_t k = 0, lim = std::min(common, base[i].size());
                while (k < lim && base[i][k] == base[0][k]) ++k;
                common = k;
            }
            size_t aligned = (common / rt.page_size) * rt.page_size;
            if (aligned >= static_cast<size_t>(rt.page_size)) {
                std::vector<int32_t> pfx(base[0].begin(), base[0].begin() + aligned);
                pool.register_shared_prefix(pfx);
                std::printf("[bench] Registered SharedPrefix: %zu tokens (%zu pages)\n", aligned, aligned / rt.page_size);
            }
        }

        GenParams gp;
        gp.max_new_tokens = max_new;
        gp.stop_token_ids = {1, 106}; // <eos>, <turn|> for Gemma 4!
        gp.stream_tokens = !dump_out_bin.empty();

        auto make_reqs = [&](const std::vector<std::vector<int32_t>>& prompts) {
            std::vector<GenerationRequest> reqs;
            reqs.reserve(prompts.size());
            for (const auto& p : prompts) {
                GenerationRequest r;
                r.prompt_tokens = p;
                r.params = gp;
                reqs.push_back(std::move(r));
            }
            return reqs;
        };

        // Warmup
        {
            std::vector<std::vector<int32_t>> warm(base.begin(), base.begin() + std::min<size_t>(16, base.size()));
            pool.generate_requests_batch(make_reqs(warm));
        }

        // Timed steady-state run (snapshot metrics before t0 so warmup never contaminates TPS!)
        auto m0 = pool.metrics();
        auto t0 = std::chrono::steady_clock::now();
        auto outs = pool.generate_requests_batch(make_reqs(all_p));
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        uint64_t tot_in = 0, tot_out = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            tot_in += all_p[i].size();
            tot_out += static_cast<uint64_t>(outs[i].completion_tokens);
        }
        auto m1 = pool.metrics();
        pool.stop();

        int64_t d_pre_tok = 0, d_dec_tok = 0;
        double agg_pre_tps = 0.0, agg_dec_tps = 0.0;
        for (size_t w = 0; w < m1.per_worker.size(); ++w) {
            int64_t pt = m1.per_worker[w].total_prefill_tokens - m0.per_worker[w].total_prefill_tokens;
            int64_t dt_tok = m1.per_worker[w].total_decode_tokens - m0.per_worker[w].total_decode_tokens;
            double ps = m1.per_worker[w].total_prefill_sec - m0.per_worker[w].total_prefill_sec;
            double ds = m1.per_worker[w].total_decode_sec - m0.per_worker[w].total_decode_sec;
            d_pre_tok += pt; d_dec_tok += dt_tok;
            if (ps > 1e-9) agg_pre_tps += pt / ps;
            if (ds > 1e-9) agg_dec_tps += dt_tok / ds;
        }

        if (!dump_out_bin.empty()) {
            save_output_tokens_bin(dump_out_bin, outs);
            std::printf("[bench] Saved %zu output token sequences to %s\n", outs.size(), dump_out_bin.c_str());
        }

        std::printf("\n=== GEMMA4-E4B STAGE-5D BENCHMARK (N=%zu, gpus=%zu, maxB=%d, chunk=%d, qmode=%d, fp8kv=%d, lm=%d, cp=%d, cd=%d, wm=%d, cg=%d, prefix=%s) ===\n",
                    outs.size(), gpu_ids.size(), max_batch, chunk_size, quant_mode, int(fp8_kv), lm_mode,
                    int(cascade_prefill), int(cascade_decode), watermark, int(cuda_graph),
                    shared_prefix ? "ON" : "OFF");
        std::printf("  Wall time:    %.3f s\n", dt);
        std::printf("  Throughput:   %.2f cap/s | %.1f out tok/s | %.1f total(in+out) tok/s\n",
                    outs.size() / dt, tot_out / dt, (tot_in + tot_out) / dt);
        std::printf("  Avg lengths:  in=%.1f tok (unique=%.1f) | out=%.1f tok\n",
                    static_cast<double>(tot_in) / outs.size(),
                    static_cast<double>(tot_in) / outs.size() - static_cast<double>((common / 16) * 16),
                    static_cast<double>(tot_out) / outs.size());
        std::printf("  Pool metrics: prefill_tok=%lld (%.1f tok/s) | decode_tok=%lld (%.1f tok/s)\n",
                    static_cast<long long>(d_pre_tok), agg_pre_tps,
                    static_cast<long long>(d_dec_tok), agg_dec_tps);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 2;
    }
}
