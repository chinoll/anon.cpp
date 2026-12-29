// Apples-to-apples benchmark: `anon` (zero-backend framework) + dynamically loaded
// `libhymt_anon_plugin.so` on the EXACT same 2048x2 real DataComp prompts as `hy_mt_bench`,
// plus live `HttpServer` (`/batch` and `/generate`) throughput & streaming check.

#include "anon/http_server.hpp"
#include "anon/json.hpp"
#include "anon/multi_gpu_pool.hpp"
#include "anon/plugin_loader.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace anon;

namespace {

std::vector<std::vector<int32_t>> load_hf_prompt_bin(const std::string& path, int limit) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open HF prompt bin: " + path);
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), 4);
    std::vector<uint32_t> offs(n + 1);
    ifs.read(reinterpret_cast<char*>(offs.data()), (n + 1) * 4);
    std::vector<int32_t> all_ids(offs[n]);
    ifs.read(reinterpret_cast<char*>(all_ids.data()), offs[n] * 4);

    int use_n = std::min<int>(static_cast<int>(n), limit);
    std::vector<std::vector<int32_t>> out(use_n);
    for (int i = 0; i < use_n; ++i) {
        out[i].assign(all_ids.begin() + offs[i], all_ids.begin() + offs[i + 1]);
    }
    return out;
}

std::string http_post_json(int port, const std::string& path, const std::string& body) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("connect failed");
    }

    std::ostringstream oss;
    oss << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string req = oss.str();
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[8192];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    size_t p = resp.find("\r\n\r\n");
    return (p == std::string::npos) ? resp : resp.substr(p + 4);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string plugin_so = "./build/libhymt_anon_plugin.so";
        std::string model_dir;
        std::string prompt_bin;
        int gpu_id = 0;
        int limit = 2048;
        int repeats = 2;
        int max_batch = 2048;
        int chunk_size = 8192;
        int max_new_tokens = 640;
        int max_seq_len = 1280;
        int gemm_mode = 4; // 0=fp8, 1=mxfp8, 2=hybrid, 3=nvfp4, 4=hybrid_safe, 5=hybrid_safe_mx8
        bool nvfp4_kv = true;
        bool fp8_attn = true;
        bool zero_preemption = false; // Match native hy_mt_bench dynamic page reservation!
        bool shared_prefix = true;
        bool test_http = true;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next_s = [&]() -> std::string { return argv[++i]; };
            if (a == "--plugin")          plugin_so = next_s();
            else if (a == "--model-dir")  model_dir = next_s();
            else if (a == "--prompt-bin") prompt_bin = next_s();
            else if (a == "--gpu")        gpu_id = std::stoi(next_s());
            else if (a == "--limit")      limit = std::stoi(next_s());
            else if (a == "--repeats")    repeats = std::stoi(next_s());
            else if (a == "--max-batch")  max_batch = std::stoi(next_s());
            else if (a == "--chunk-size") chunk_size = std::stoi(next_s());
            else if (a == "--max-new")    max_new_tokens = std::stoi(next_s());
            else if (a == "--max-seq-len") max_seq_len = std::stoi(next_s());
            else if (a == "--gemm-mode")  gemm_mode = std::stoi(next_s());
            else if (a == "--nvfp4-kv")   nvfp4_kv = (std::stoi(next_s()) != 0);
            else if (a == "--fp8-attn")   fp8_attn = (std::stoi(next_s()) != 0);
            else if (a == "--zero-preempt") zero_preemption = true;
            else if (a == "--no-prefix")  shared_prefix = false;
            else if (a == "--no-http")    test_http = false;
            else if (a == "--help" || a == "-h") {
                std::cout << "Usage: " << argv[0]
                          << " --model-dir <hf_dir> --prompt-bin <prompt_ids.bin> [options]\n";
                return 0;
            }
        }
        if (model_dir.empty() || prompt_bin.empty()) {
            std::cerr << "Error: --model-dir and --prompt-bin are required.\n"
                      << "Usage: " << argv[0]
                      << " --model-dir <hf_dir> --prompt-bin <prompt_ids.bin> [--gpu 0] [--limit 2048] [--repeats 2]\n";
            return 2;
        }

        // 1. Load exact tokenized 2048 prompts
        auto base_prompts = load_hf_prompt_bin(prompt_bin, limit);
        const size_t N_base = base_prompts.size();
        const size_t N_tot = N_base * static_cast<size_t>(repeats);
        std::vector<std::vector<int32_t>> all_prompts;
        all_prompts.reserve(N_tot);
        for (int r = 0; r < repeats; ++r) {
            for (const auto& p : base_prompts) all_prompts.push_back(p);
        }

        // 2. Load Hy-MT backend dynamically via `anon::BackendPluginLoader` (ABI v1)
        BackendPluginLoader plugin;
        plugin.load(plugin_so);

        RuntimeConfig rt;
        rt.model_dir = model_dir;
        rt.model_name = "Hy-MT3-1.8B-FP8";
        rt.gpu_ids = {gpu_id};
        rt.max_batch_size = max_batch;
        rt.prefill_chunk_tokens = chunk_size;
        rt.max_seq_len = max_seq_len;
        rt.default_max_new_tokens = max_new_tokens;
        rt.page_size = 16;
        rt.refill_watermark = std::max(64, max_batch / 16);
        rt.zero_preemption = zero_preemption;
        rt.enable_prefix_cache = shared_prefix;
        rt.enable_cuda_graph = true;
        rt.graph_buckets = {32, 64, 128, 192, 256, 384, 512, 640, 768, 896,
                            1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048};
        rt.backend_options.set("gemm_mode", JsonValue::make_int(gemm_mode));
        rt.backend_options.set("nvfp4_kv", JsonValue::make_bool(nvfp4_kv));
        rt.backend_options.set("fp8_attn", JsonValue::make_bool(fp8_attn));
        rt.backend_options.set("verbose", JsonValue::make_bool(false));

        EnginePool pool(rt, plugin.backend_factory(), plugin.build_pool_extensions());
        pool.start();

        // Detect and register common prefix (same logic as native hy_mt_bench)
        if (shared_prefix && N_base >= 2) {
            size_t common = base_prompts[0].size();
            for (size_t i = 1; i < std::min<size_t>(N_base, 16); ++i) {
                size_t k = 0;
                size_t lim = std::min(common, base_prompts[i].size());
                while (k < lim && base_prompts[i][k] == base_prompts[0][k]) ++k;
                common = k;
            }
            if (common >= 16) {
                std::vector<int32_t> pfx(base_prompts[0].begin(), base_prompts[0].begin() + common);
                pool.register_shared_prefix(pfx);
                std::printf("[anon] Registered shared prefix: %zu tokens (%zu full pages)\n",
                            pfx.size(), pfx.size() / 16);
            }
        }

        // 3. Submit all N_tot tokenized prompts directly via `anon` continuous batching!
        std::vector<GenerationRequest> reqs(N_tot);
        for (size_t i = 0; i < N_tot; ++i) {
            reqs[i].prompt_tokens = all_prompts[i];
            reqs[i].params.max_new_tokens = max_new_tokens;
            reqs[i].params.stop_token_ids = {120020};
            reqs[i].params.skip_special_tokens = true;
        }

        auto m_before = pool.metrics();
        auto t0 = std::chrono::steady_clock::now();

        // Use InferenceRuntime's batch path via EnginePool's async submission to single GPU worker
        std::vector<GenerationResult> results(N_tot);
        {
            std::mutex done_mu;
            std::condition_variable done_cv;
            size_t remaining = N_tot;
            for (size_t i = 0; i < N_tot; ++i) {
                reqs[i].on_token = [&, i](const TokenEvent& ev) {
                    auto& r = results[i];
                    if (ev.token_id >= 0) r.output_tokens.push_back(ev.token_id);
                    if (!ev.text_delta.empty()) r.text += ev.text_delta;
                    if (ev.is_finished) {
                        r.prompt_tokens = ev.prompt_tokens;
                        r.completion_tokens = ev.completion_tokens;
                        r.finish_reason = ev.finish_reason;
                        std::lock_guard<std::mutex> lk(done_mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                };
                pool.submit_tokens_async(std::move(reqs[i]));
            }
            std::unique_lock<std::mutex> lk(done_mu);
            done_cv.wait(lk, [&]() { return remaining == 0; });
        }

        double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto m_after = pool.metrics();
        const auto& w0 = m_after.per_worker[0];
        const auto& wb = m_before.per_worker[0];

        int64_t tot_in = 0, tot_out = 0, tot_out_no_eos = 0;
        for (const auto& r : results) {
            tot_in += r.prompt_tokens;
            tot_out += static_cast<int64_t>(r.output_tokens.size());
            for (int32_t id : r.output_tokens) {
                if (id != 120020) ++tot_out_no_eos;
            }
        }
        double pref_sec = w0.total_prefill_sec - wb.total_prefill_sec;
        double dec_sec  = w0.total_decode_sec - wb.total_decode_sec;
        int64_t pref_batches = w0.prefill_batches - wb.prefill_batches;
        int64_t dec_steps    = w0.decode_steps - wb.decode_steps;
        double fw_overhead_sec = wall_sec - pref_sec - dec_sec;

        double cps = static_cast<double>(N_tot) / wall_sec;
        double in_tps = static_cast<double>(tot_in) / wall_sec;
        double out_tps = static_cast<double>(tot_out_no_eos) / wall_sec;

        std::printf("======================================================================\n");
        std::printf("[anon + HyMtPlugin] GPU=%d | N=%zu | zero_preempt=%d | wall=%.2fs\n",
                    gpu_id, N_tot, zero_preemption ? 1 : 0, wall_sec);
        std::printf("  Backend Time: prefill=%.2fs (%lld batches) | decode=%.2fs (%lld steps, avg_B=%.1f) | fw_overhead=%.2fs (%.1f%%)\n",
                    pref_sec, (long long)pref_batches, dec_sec, (long long)dec_steps, w0.avg_active_slots(),
                    fw_overhead_sec, 100.0 * fw_overhead_sec / wall_sec);
        std::printf("  Throughput: %.2f cap/s/GPU | in=%.0f tok/s | out=%.0f tok/s | total=%.0f tok/s/GPU\n",
                    cps, in_tps, out_tps, in_tps + out_tps);
        std::printf("  Sample[0] out_tokens=%zu text: %.120s\n",
                    results[0].output_tokens.size(), results[0].text.c_str());
        std::printf("  Sample[1] out_tokens=%zu text: %.120s\n",
                    results[1].output_tokens.size(), results[1].text.c_str());
        std::printf("======================================================================\n");

        // 4. Optional live HTTP server end-to-end check (/generate + /batch)
        if (test_http) {
            HttpServerConfig hcfg;
            hcfg.host = "127.0.0.1";
            hcfg.port = 0;
            hcfg.io_threads = 4;
            HttpServer server(pool, hcfg);
            int port = server.start();

            std::string chat_prompt = format_chat_messages(
                {{"user",
                  "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n"
                  "A high-performance open-source Transformer inference server running on RTX 5090.",
                  {}}},
                ChatTemplateConfig{ChatTemplateKind::HunYuan, "", true});
            JsonValue jreq = JsonValue::make_object();
            jreq.set("prompt", JsonValue::make_string(chat_prompt));
            jreq.set("max_tokens", JsonValue::make_int(128));
            std::string hresp = http_post_json(port, "/generate", jreq.dump());
            std::printf("[HTTP /generate] %s\n", hresp.c_str());

            JsonValue jprompts = JsonValue::make_array();
            for (int k = 0; k < 64; ++k) jprompts.push(JsonValue::make_string(chat_prompt));
            JsonValue jbreq = JsonValue::make_object();
            jbreq.set("prompts", std::move(jprompts));
            jbreq.set("max_tokens", JsonValue::make_int(128));
            auto th0 = std::chrono::steady_clock::now();
            std::string bresp = http_post_json(port, "/batch", jbreq.dump());
            double h_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
            JsonValue bj = parse_json_str(bresp);
            std::printf("[HTTP /batch 64 reqs] %.1f ms (%.1f req/s) | sample[0]=%s\n",
                        h_ms, 64.0 / (h_ms * 1e-3),
                        bj.at("results").aval[0].dump().c_str());

            server.stop();
        }

        pool.stop();
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
