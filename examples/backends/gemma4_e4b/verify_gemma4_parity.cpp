// Golden-reference parity verifier & multi-batch/prefix consistency test for Gemma4-E4B backend.

#include "anon/json.hpp"
#include "anon/multi_gpu_pool.hpp"
#include "anon/plugin_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace anon;

namespace {

std::vector<float> load_f32(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<float> v(sz / 4);
    ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

double compare_vec(const std::string& label, const std::string& ref_path, const std::string& got_path,
                   bool* out_top1_match = nullptr) {
    auto a = load_f32(ref_path);
    auto b = load_f32(got_path);
    if (a.size() != b.size()) {
        std::printf("  %-22s SIZE MISMATCH ref=%zu got=%zu\n", label.c_str(), a.size(), b.size());
        return 0.0;
    }
    double dot = 0, na = 0, nb = 0, max_abs = 0, mean_abs = 0;
    int argmax_a = 0, argmax_b = 0;
    float max_va = -1e30f, max_vb = -1e30f;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        double d = std::abs(x - y);
        if (d > max_abs) max_abs = d;
        mean_abs += d;
        if (a[i] > max_va) { max_va = a[i]; argmax_a = static_cast<int>(i); }
        if (b[i] > max_vb) { max_vb = b[i]; argmax_b = static_cast<int>(i); }
    }
    double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    mean_abs /= static_cast<double>(a.size());
    std::printf("  %-22s cos=%.6f | max_abs=%.5f | mean_abs=%.5f | argmax ref=%d(%.3f) got=%d(%.3f)\n",
                label.c_str(), cos, max_abs, mean_abs, argmax_a, max_va, argmax_b, max_vb);
    if (out_top1_match) *out_top1_match = (argmax_a == argmax_b);
    return cos;
}

bool verify_one_tag(
    const std::string& plugin_so,
    const std::string& model_dir,
    const std::string& golden_dir,
    const std::string& dump_dir,
    const std::string& tag,
    int gpu_id,
    int quant_mode,
    bool fp8_kv,
    int lm_mode,
    bool fp8_attn) {
    JsonValue meta = parse_json_file(golden_dir + "/" + tag + "_meta.json");
    std::vector<int32_t> prompt_ids;
    for (const auto& e : meta.get("prompt_ids")->aval) prompt_ids.push_back(static_cast<int32_t>(e.ival));
    std::vector<int32_t> ref_greedy;
    for (const auto& e : meta.get("greedy_32_ids")->aval) ref_greedy.push_back(static_cast<int32_t>(e.ival));

    fs::create_directories(dump_dir);
    BackendPluginLoader loader;
    loader.load(plugin_so);

    RuntimeConfig rt;
    rt.model_dir = model_dir;
    rt.gpu_ids = {gpu_id};
    rt.max_batch_size = 32;
    rt.prefill_chunk_tokens = 2048;
    rt.max_seq_len = 2048;
    rt.default_max_new_tokens = 32;
    rt.page_size = 16;
    rt.enable_prefix_cache = false;
    rt.enable_cuda_graph = false;
    rt.verbose = true;
    rt.backend_options.set("debug_dump_dir", JsonValue::make_string(dump_dir));
    rt.backend_options.set("debug_dump_tag", JsonValue::make_string(tag));
    rt.backend_options.set("quant_mode", JsonValue::make_int(quant_mode));
    rt.backend_options.set("fp8_kv", JsonValue::make_bool(fp8_kv));
    rt.backend_options.set("lm_mode", JsonValue::make_int(lm_mode));
    rt.backend_options.set("fp8_attn_prefill", JsonValue::make_bool(fp8_attn));
    rt.backend_options.set("fp8_attn_decode", JsonValue::make_bool(fp8_attn));
    rt.backend_options.set("autotune", JsonValue::make_bool(false));

    EnginePool pool(rt, loader.backend_factory(), loader.build_pool_extensions());
    pool.start();

    GenerationRequest req;
    req.prompt_tokens = prompt_ids;
    req.params.max_new_tokens = 32;
    req.params.stop_token_ids = {};
    req.params.stream_tokens = true;

    auto res = pool.generate_tokens_sync(std::move(req));
    pool.stop();

    std::printf("\n=== GOLDEN PARITY CHECK [%s] (prompt_len=%zu, qmode=%d, fp8_kv=%d, lm_mode=%d) ===\n",
                tag.c_str(), prompt_ids.size(), quant_mode, int(fp8_kv), lm_mode);
    for (const char* k : {"after_embed", "ple_tok", "ple_comb", "layer_0", "layer_5",
                          "layer_22", "layer_23", "layer_24", "layer_29", "layer_41", "after_norm"}) {
        compare_vec(k, golden_dir + "/" + tag + "_" + k + "_last.f32",
                    dump_dir + "/" + tag + "_" + k + "_last.f32");
    }
    bool top1_p = false, top1_s1 = false;
    double cos_p  = compare_vec("prefill_logits", golden_dir + "/" + tag + "_prefill_logits.f32",
                                dump_dir + "/" + tag + "_prefill_logits.f32", &top1_p);
    double cos_s1 = compare_vec("step1_logits", golden_dir + "/" + tag + "_step1_logits.f32",
                                dump_dir + "/" + tag + "_step1_logits.f32", &top1_s1);

    int match = 0;
    int first_diff = -1;
    int n_cmp = std::min<int>(static_cast<int>(ref_greedy.size()), static_cast<int>(res.output_tokens.size()));
    for (int i = 0; i < n_cmp; ++i) {
        if (ref_greedy[i] == res.output_tokens[i]) ++match;
        else if (first_diff < 0) first_diff = i;
    }
    std::printf("  Greedy 32-step exact match: %d / %d (first_diff=%d) | top1_p=%d top1_s1=%d\n",
                match, n_cmp, first_diff, int(top1_p), int(top1_s1));
    if (first_diff >= 0) {
        std::printf("    ref[%d..]: ", first_diff);
        for (int i = first_diff; i < std::min(n_cmp, first_diff + 8); ++i) std::printf("%d ", ref_greedy[i]);
        std::printf("\n    got[%d..]: ", first_diff);
        for (int i = first_diff; i < std::min(n_cmp, first_diff + 8); ++i) std::printf("%d ", res.output_tokens[i]);
        std::printf("\n");
    }
    double min_cos = (quant_mode == 0) ? 0.9995 : 0.990;
    return (cos_p >= min_cos && cos_s1 >= min_cos && top1_p);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string plugin_so = "./build/libgemma4_e4b_anon_plugin.so";
        std::string model_dir = "/data/ai-models/google/gemma-4-E4B-it";
        std::string golden_dir = "/data/anon-gemma4/opt_state/golden_ref";
        std::string dump_dir = "/tmp/gemma4_parity_dump";
        int gpu_id = 1;
        int quant_mode = 2;
        bool fp8_kv = true;
        int lm_mode = 1;
        bool lm_set = false;
        bool cuda_graph = false;
        bool fp8_attn = true;
        bool skip_batch = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--plugin") plugin_so = argv[++i];
            else if (a == "--model-dir") model_dir = argv[++i];
            else if (a == "--golden-dir") golden_dir = argv[++i];
            else if (a == "--dump-dir") dump_dir = argv[++i];
            else if (a == "--gpu") gpu_id = std::stoi(argv[++i]);
            else if (a == "--quant-mode") quant_mode = std::stoi(argv[++i]);
            else if (a == "--fp8-kv") fp8_kv = true;
            else if (a == "--bf16-kv") fp8_kv = false;
            else if (a == "--lm-mxfp8") { lm_mode = 1; lm_set = true; }
            else if (a == "--lm-nvfp4") { lm_mode = 2; lm_set = true; }
            else if (a == "--lm-bf16") { lm_mode = 0; lm_set = true; }
            else if (a == "--cuda-graph") cuda_graph = true;
            else if (a == "--fp8-attn") fp8_attn = true;
            else if (a == "--no-fp8-attn") fp8_attn = false;
            else if (a == "--skip-batch") skip_batch = true;
        }
        if (!lm_set) lm_mode = (quant_mode > 0) ? 1 : 0;
        if (quant_mode == 0) lm_mode = 0;

        bool ok_short = verify_one_tag(plugin_so, model_dir, golden_dir, dump_dir, "short", gpu_id, quant_mode, fp8_kv, lm_mode, fp8_attn);
        bool ok_long  = verify_one_tag(plugin_so, model_dir, golden_dir, dump_dir, "long_v3", gpu_id, quant_mode, fp8_kv, lm_mode, fp8_attn);

        if (!skip_batch) {
            JsonValue meta = parse_json_file(golden_dir + "/long_v3_meta.json");
            std::vector<int32_t> p_long;
            for (const auto& e : meta.get("prompt_ids")->aval) p_long.push_back(static_cast<int32_t>(e.ival));

            BackendPluginLoader loader;
            loader.load(plugin_so);
            RuntimeConfig rt;
            rt.model_dir = model_dir;
            rt.gpu_ids = {gpu_id};
            rt.max_batch_size = 32;
            rt.prefill_chunk_tokens = 2048;
            rt.max_seq_len = 2048;
            rt.default_max_new_tokens = 32;
            rt.page_size = 16;
            rt.enable_prefix_cache = true;
            rt.enable_cuda_graph = cuda_graph;
            rt.verbose = false;
            rt.backend_options.set("quant_mode", JsonValue::make_int(quant_mode));
            rt.backend_options.set("fp8_kv", JsonValue::make_bool(fp8_kv));
            rt.backend_options.set("lm_mode", JsonValue::make_int(lm_mode));
            rt.backend_options.set("fp8_attn_prefill", JsonValue::make_bool(fp8_attn));
            rt.backend_options.set("fp8_attn_decode", JsonValue::make_bool(fp8_attn));
            rt.backend_options.set("cascade_prefill", JsonValue::make_bool(false));
            rt.backend_options.set("cascade_decode", JsonValue::make_bool(true));
            rt.backend_options.set("cascade_min_b", JsonValue::make_int(16)); // Exercise Decode Cascade on B=17!
            rt.backend_options.set("cuda_graph", JsonValue::make_bool(cuda_graph));
            rt.backend_options.set("autotune", JsonValue::make_bool(false));

            std::vector<int32_t> b1_ref;
            {
                RuntimeConfig rt1 = rt;
                rt1.enable_prefix_cache = false;
                EnginePool pool1(rt1, loader.backend_factory(), loader.build_pool_extensions());
                pool1.start();
                GenerationRequest r1;
                r1.prompt_tokens = p_long;
                r1.params.max_new_tokens = 32;
                r1.params.stop_token_ids = {};
                r1.params.stream_tokens = true;
                b1_ref = pool1.generate_tokens_sync(std::move(r1)).output_tokens;
                pool1.stop();
            }

            EnginePool pool(rt, loader.backend_factory(), loader.build_pool_extensions());
            pool.start();
            std::vector<int32_t> pfx(p_long.begin(), p_long.begin() + 592);
            pool.register_shared_prefix(pfx);

            std::vector<GenerationRequest> batch_reqs;
            batch_reqs.reserve(17);
            for (int bi = 0; bi < 17; ++bi) {
                GenerationRequest req;
                req.prompt_tokens = p_long;
                req.params.max_new_tokens = 32;
                req.params.stop_token_ids = {};
                req.params.stream_tokens = true;
                batch_reqs.push_back(std::move(req));
            }

            auto batch_res = pool.generate_requests_batch(std::move(batch_reqs));
            pool.stop();

            int all_ok = 0;
            int min_m = 32;
            for (const auto& r : batch_res) {
                int m = 0;
                for (int i = 0; i < 32 && i < static_cast<int>(r.output_tokens.size()) && i < static_cast<int>(b1_ref.size()); ++i) {
                    if (r.output_tokens[i] == b1_ref[i]) ++m;
                }
                min_m = std::min(min_m, m);
                if (m >= 28) ++all_ok;
            }
            std::printf("\n=== MULTI-BATCH (B=17) + SHARED-PREFIX (592 tok) vs B=1 NO-PREFIX: %d / 17 MATCHED (min=%d/32) ===\n", all_ok, min_m);
            if (all_ok != 17) return 1;
        }

        return (ok_short && ok_long) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 2;
    }
}
