// Zero-duplicate real-image benchmark for `anon.cpp` + `libminicpm_anon_plugin.so`
// (`MiniCPM-V-4.7-35B-A3B` 27-layer ViT + 40-layer Qwen3.5-35B-A3B Hybrid GDN + Gated-Attn + 256-Expert MoE).
// Measures BOTH `BS=1` (N=16 unique images, serial) AND `Large-BS` (N=512 disjoint unique images, maxB=496).

#include "anon/json.hpp"
#include "anon/multi_gpu_pool.hpp"
#include "anon/plugin_loader.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <execinfo.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace anon;

namespace {

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open image: " + path);
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

std::vector<std::string> load_lines(const std::string& path, int limit) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open image list: " + path);
    std::vector<std::string> out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) {
            out.push_back(line);
            if (limit > 0 && (int)out.size() >= limit) break;
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::set_terminate([]() {
        if (auto ep = std::current_exception()) {
            try { std::rethrow_exception(ep); }
            catch (const std::exception& e) { std::fprintf(stderr, "[TERMINATE] %s\n", e.what()); }
            catch (...) { std::fprintf(stderr, "[TERMINATE] unknown\n"); }
        }
        void* frames[48];
        int n = ::backtrace(frames, 48);
        ::backtrace_symbols_fd(frames, n, 2);
        std::_Exit(1);
    });
    try {
        std::string plugin_so   = "./build/libminicpm_anon_plugin.so";
        std::string model_dir;
        std::string weights_bin;
        std::string images_file;
        std::string gdn_state   = "hybrid_fp8_nv4";
        int gpu_id      = 0;
        int n_bs1       = 16;
        int n_bulk      = 1024;
        int max_batch   = 384;
        int chunk_size  = 4096;
        int max_seq_len = 1024;
        int max_new     = 256;
        int max_slices  = 9;
        int pre_threads = 16;
        bool use_vit_merger = true;
        int vit_prune_layer = 0;
        int vit_prune_ratio = 1;
        int vis_prune_layer = 0;
        std::string vis_prune_mode = "";
        int late_max_seq = 0;
        int fa_share = 1;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> std::string { return argv[++i]; };
            if (a == "--plugin")         plugin_so   = nxt();
            else if (a == "--model-dir") model_dir   = nxt();
            else if (a == "--weights")   weights_bin = nxt();
            else if (a == "--images")    images_file = nxt();
            else if (a == "--gdn-state") gdn_state   = nxt();
            else if (a == "--gpu")       gpu_id      = std::stoi(nxt());
            else if (a == "--n-bs1")     n_bs1       = std::stoi(nxt());
            else if (a == "--n-bulk")    n_bulk      = std::stoi(nxt());
            else if (a == "--max-batch") max_batch   = std::stoi(nxt());
            else if (a == "--chunk")     chunk_size  = std::stoi(nxt());
            else if (a == "--max-seq")   max_seq_len = std::stoi(nxt());
            else if (a == "--max-new")   max_new     = std::stoi(nxt());
            else if (a == "--slices")    max_slices  = std::stoi(nxt());
            else if (a == "--vit-merger")      use_vit_merger  = (std::stoi(nxt()) != 0);
            else if (a == "--vit-prune-layer") vit_prune_layer = std::stoi(nxt());
            else if (a == "--vit-prune-ratio") vit_prune_ratio = std::stoi(nxt());
            else if (a == "--vis-prune-layer") vis_prune_layer = std::stoi(nxt());
            else if (a == "--vis-prune-mode")  vis_prune_mode  = nxt();
            else if (a == "--late-max-seq")    late_max_seq    = std::stoi(nxt());
            else if (a == "--fa-share")        fa_share        = std::stoi(nxt());
            else if (a == "--help" || a == "-h") {
                std::cout << "Usage: " << argv[0]
                          << " --model-dir <hf_dir> --weights <packed_weights.bin> --images <image_paths.txt> [options]\n";
                return 0;
            }
        }
        if (model_dir.empty() || weights_bin.empty() || images_file.empty()) {
            std::cerr << "Error: --model-dir, --weights, and --images are required.\n"
                      << "Usage: " << argv[0]
                      << " --model-dir <hf_dir> --weights <packed_weights.bin> --images <image_paths.txt> [--gpu 0]\n";
            return 2;
        }

        const int n_warm = 8;
        const int need = n_warm + n_bs1 + n_bulk;
        auto paths = load_lines(images_file, need);
        if ((int)paths.size() < need) {
            throw std::runtime_error("Need " + std::to_string(need) + " unique images, got " + std::to_string(paths.size()));
        }
        std::vector<std::vector<uint8_t>> raw_imgs(need);
        for (int i = 0; i < need; ++i) raw_imgs[i] = read_file_bytes(paths[i]);

        BackendPluginLoader plugin;
        plugin.load(plugin_so);

        RuntimeConfig rt;
        rt.model_dir               = model_dir;
        rt.model_name              = "MiniCPM-V-4.7-35B-A3B";
        rt.gpu_ids                 = {gpu_id};
        rt.max_batch_size          = max_batch;
        rt.prefill_chunk_tokens    = chunk_size;
        rt.max_seq_len             = max_seq_len;
        rt.default_max_new_tokens  = max_new;
        rt.page_size               = 16;
        rt.refill_watermark        = std::max(8, max_batch / 8);
        rt.enable_prefix_cache     = false;
        rt.enable_cuda_graph       = true;
        rt.graph_buckets           = {1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 960, 1024, 1088, max_batch};
        rt.backend_options.set("weights_bin", JsonValue::make_string(weights_bin));
        rt.backend_options.set("gdn_state",   JsonValue::make_string(gdn_state));
        rt.backend_options.set("max_slices",  JsonValue::make_int(max_slices));
        rt.backend_options.set("use_vit_merger",  JsonValue::make_bool(use_vit_merger));
        rt.backend_options.set("vit_prune_layer", JsonValue::make_int(vit_prune_layer));
        rt.backend_options.set("vit_prune_ratio", JsonValue::make_int(vit_prune_ratio));
        rt.backend_options.set("vis_prune_layer", JsonValue::make_int(vis_prune_layer));
        if (!vis_prune_mode.empty()) rt.backend_options.set("vis_prune_mode", JsonValue::make_string(vis_prune_mode));
        if (late_max_seq > 0)        rt.backend_options.set("late_max_seq_len", JsonValue::make_int(late_max_seq));
        if (fa_share > 1)            rt.backend_options.set("fa_share_group", JsonValue::make_int(fa_share));
        rt.backend_options.set("decode_media_rgb", JsonValue::make_bool(false));

        EnginePool pool(rt, plugin.backend_factory(), plugin.build_pool_extensions());
        pool.start();

        const std::string prompt_txt =
            "Describe this image in detail, including objects, text, composition, and any visible details.";

        auto run_one_sync = [&](const std::vector<uint8_t>& img_bytes, int mx_tok, double* out_ttft_ms) {
            GenParams gp;
            gp.max_new_tokens = mx_tok;
            gp.stop_token_ids = {248046, 248044};
            gp.skip_special_tokens = true;
            GenerationResult res;
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            bool got_first = false;
            auto t_req0 = std::chrono::steady_clock::now();
            std::vector<std::vector<uint8_t>> media = {img_bytes};
            pool.submit_text_async(
                prompt_txt, gp,
                [&](const TokenEvent& ev) {
                    if (ev.token_id >= 0) {
                        if (!got_first) {
                            got_first = true;
                            if (out_ttft_ms) {
                                *out_ttft_ms = std::chrono::duration<double, std::milli>(
                                                   std::chrono::steady_clock::now() - t_req0).count();
                            }
                        }
                        res.output_tokens.push_back(ev.token_id);
                    }
                    if (!ev.text_delta.empty()) res.text += ev.text_delta;
                    if (ev.is_finished) {
                        res.prompt_tokens = ev.prompt_tokens;
                        res.completion_tokens = ev.completion_tokens;
                        std::lock_guard<std::mutex> lk(mu);
                        done = true;
                        cv.notify_one();
                    }
                },
                nullptr, std::move(media));
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return done; });
            return res;
        };

        // 0. Disjoint Warmup [0 .. n_warm)
        for (int i = 0; i < n_warm; ++i) {
            (void)run_one_sync(raw_imgs[i], 32, nullptr);
        }

        // 1. BS=1 Serial Latency & Strictly Separated Prefill / Decode TPS [n_warm .. n_warm + n_bs1)
        std::vector<double> bs1_ttfts, bs1_e2es;
        double bs1_sum_ttft_s = 0.0, bs1_sum_dec_s = 0.0;
        int64_t bs1_in = 0, bs1_out = 0;
        std::string sample0;
        auto t_bs1_0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_bs1; ++i) {
            double ttft = 0.0;
            auto ts0 = std::chrono::steady_clock::now();
            auto r = run_one_sync(raw_imgs[n_warm + i], max_new, &ttft);
            double e2e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            bs1_ttfts.push_back(ttft);
            bs1_e2es.push_back(e2e);
            bs1_sum_ttft_s += ttft / 1000.0;
            bs1_sum_dec_s  += std::max(1e-6, (e2e - ttft) / 1000.0);
            bs1_in  += r.prompt_tokens;
            bs1_out += (int64_t)r.output_tokens.size();
            if (i == 0) sample0 = r.text;
        }
        double bs1_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_bs1_0).count();
        std::sort(bs1_ttfts.begin(), bs1_ttfts.end());
        std::sort(bs1_e2es.begin(), bs1_e2es.end());
        double ttft_p50 = bs1_ttfts[bs1_ttfts.size() / 2];
        double e2e_p50  = bs1_e2es[bs1_e2es.size() / 2];
        double bs1_pre_tps = bs1_in / std::max(1e-9, bs1_sum_ttft_s);
        double bs1_dec_tps = std::max<int64_t>(0, bs1_out - n_bs1) / std::max(1e-9, bs1_sum_dec_s);

        // 2. Large-BS Peak Continuous Batching [n_warm + n_bs1 .. need) — Atomic Batch Submit!
        const int bulk_off = n_warm + n_bs1;
        auto m0 = pool.metrics();
        auto t0 = std::chrono::steady_clock::now();
        std::vector<GenerationRequest> bulk_reqs(n_bulk);
        {
            std::vector<int32_t> base_toks = pool.tokenizer().encode(prompt_txt, true);
            std::vector<std::thread> prep_threads;
            int nth = std::min<int>(pre_threads, n_bulk);
            for (int tid = 0; tid < nth; ++tid) {
                prep_threads.emplace_back([&, tid]() {
                    for (int i = tid; i < n_bulk; i += nth) {
                        auto& req = bulk_reqs[i];
                        req.prompt_tokens = base_toks;
                        req.params.max_new_tokens = max_new;
                        req.params.stop_token_ids = {248046, 248044};
                        req.params.skip_special_tokens = true;
                        req.params.stream_tokens = false;
                        const auto& raw = raw_imgs[bulk_off + i];
                        const bool is_jpeg = (raw.size() >= 2 && raw[0] == 0xFF && raw[1] == 0xD8);
                        if (!is_jpeg) {
                            try {
                                DecodedImage dec = pool.media_loader().decode_bytes(raw.data(), raw.size());
                                if (!dec.empty()) req.images.push_back(std::move(dec));
                            } catch (...) {}
                        }
                        if (req.images.empty()) req.raw_media.push_back(raw);
                    }
                });
            }
            for (auto& th : prep_threads) th.join();
        }
        auto results = pool.generate_requests_batch(std::move(bulk_reqs));
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto m1 = pool.metrics();
        const auto& w  = m1.per_worker[0];
        const auto& wb = m0.per_worker[0];

        int64_t tot_in = 0, tot_out = 0;
        for (const auto& r : results) {
            tot_in  += r.prompt_tokens;
            tot_out += (int64_t)r.completion_tokens;
        }
        double pre_s = w.total_prefill_sec - wb.total_prefill_sec;
        double dec_s = w.total_decode_sec  - wb.total_decode_sec;
        int64_t dec_steps = w.decode_steps - wb.decode_steps;
        double avg_act = dec_steps > 0
            ? (w.sum_active_slots_over_steps - wb.sum_active_slots_over_steps) / (double)dec_steps : 0.0;
        double pre_tps = pre_s > 1e-9 ? (double)tot_in / pre_s : 0.0;
        double dec_tps = dec_s > 1e-9 ? (double)tot_out / dec_s : 0.0;

        std::printf("[anon.cpp 35B-A3B] weights=%s | slices=%d\n", weights_bin.c_str(), max_slices);
        std::printf("  BS=1  (N=%d)  : TTFT_p50=%.2fms | E2E_p50=%.1fms | %.2f img/s | prefill_tps=%.1f | decode_tps=%.1f (in=%.1f, out=%.1f)\n",
                    n_bs1, ttft_p50, e2e_p50, n_bs1 / bs1_wall, bs1_pre_tps, bs1_dec_tps,
                    (double)bs1_in / n_bs1, (double)bs1_out / n_bs1);
        std::printf("  Large (B=%d, N=%d): wall=%.2fs | %.2f img/s | prefill_tps=%.1f | decode_tps=%.1f (vis+pre=%.2fs, dec=%.2fs, host=%.2fs, avg_slots=%.1f/%d, steps=%lld, in=%.1f, out=%.1f)\n",
                    max_batch, n_bulk, wall_s, n_bulk / wall_s, pre_tps, dec_tps,
                    pre_s, dec_s, std::max(0.0, wall_s - pre_s - dec_s), avg_act, max_batch, (long long)dec_steps,
                    (double)tot_in / n_bulk, (double)tot_out / n_bulk);
        std::printf("  Sample[0]: %.100s\n", sample0.c_str());
        pool.stop();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
