#include "anon/http_server.hpp"
#include "anon/plugin_loader.hpp"

#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace anon;

namespace {

HttpServer* g_server = nullptr;

void signal_handler(int) {
    if (g_server) g_server->stop();
}

std::vector<int> parse_gpu_list(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) ids.push_back(std::stoi(item));
    }
    return ids;
}

void print_usage(const char* argv0) {
    std::cout
        << "anon_server — High-Performance Model-Agnostic Serving Host (Zero Built-In Backend)\n\n"
        << "Usage:\n"
        << "  " << argv0 << " --backend <libmodel_backend.so> --model-dir <hf_dir> [options]\n\n"
        << "Options:\n"
        << "  --backend <path>          Required. Skill-generated IModelBackend plugin (.so)\n"
        << "  --model-dir <dir>         HuggingFace model directory (config.json, tokenizer.json, safetensors)\n"
        << "  --packed-weights <file>   Optional fast .tbin packed weight arena file\n"
        << "  --model-name <name>       Served model name (default: basename of model-dir)\n"
        << "  --gpus <0,1,...>          Comma-separated GPU IDs (default: 0)\n"
        << "  --host <addr>             Bind host (default: 0.0.0.0)\n"
        << "  --port <port>             Bind port (default: 8000)\n"
        << "  --io-threads <n>          HTTP worker threads (default: 8)\n"
        << "  --max-batch <n>           Max concurrent slots per GPU (default: 256)\n"
        << "  --prefill-chunk <n>       Max prefill tokens per chunk (default: 4096)\n"
        << "  --max-seq-len <n>         Max sequence length (default: 4096)\n"
        << "  --max-new-tokens <n>      Default max generated tokens (default: 512)\n"
        << "  --page-size <n>           Paged KV block size (default: 16)\n"
        << "  --refill-watermark <n>    Min free slots before admitting prefill (default: auto)\n"
        << "  --shared-prefix <text>    Optional shared system prefix cached across requests\n"
        << "  --shared-prefix-file <f>  Read shared system prefix verbatim from UTF-8 file\n"
        << "  --schedule-policy <p>     Pending queue policy: fifo (default) | spt | lpt\n"
        << "  --read-timeout-ms <n>     HTTP socket read timeout in ms (default: 30000)\n"
        << "  --api-key <key>           Optional Bearer API key\n"
        << "  --backend-opt <json>      Arbitrary JSON object forwarded to backend_options\n"
        << "  --no-cuda-graph           Disable bucketed static CUDA Graph capture\n"
        << "  --no-prefix-cache         Disable shared prefix page caching\n"
        << "  --no-zero-preemption      Disable upfront worst-case KV page reservation (optimistic dynamic paging)\n"
        << "  --help                    Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string backend_so;
    std::string shared_prefix;
    RuntimeConfig rt;
    HttpServerConfig http;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--backend")          backend_so = need_val("--backend");
        else if (a == "--model-dir")        rt.model_dir = need_val("--model-dir");
        else if (a == "--packed-weights")   rt.packed_weights_path = need_val("--packed-weights");
        else if (a == "--model-name")       rt.model_name = need_val("--model-name");
        else if (a == "--gpus")             rt.gpu_ids = parse_gpu_list(need_val("--gpus"));
        else if (a == "--host")             http.host = need_val("--host");
        else if (a == "--port")             http.port = std::stoi(need_val("--port"));
        else if (a == "--io-threads")       http.io_threads = std::stoi(need_val("--io-threads"));
        else if (a == "--max-batch")        rt.max_batch_size = std::stoi(need_val("--max-batch"));
        else if (a == "--prefill-chunk")    rt.prefill_chunk_tokens = std::stoi(need_val("--prefill-chunk"));
        else if (a == "--max-seq-len")      rt.max_seq_len = std::stoi(need_val("--max-seq-len"));
        else if (a == "--max-new-tokens")   rt.default_max_new_tokens = std::stoi(need_val("--max-new-tokens"));
        else if (a == "--page-size")        rt.page_size = std::stoi(need_val("--page-size"));
        else if (a == "--refill-watermark") rt.refill_watermark = std::stoi(need_val("--refill-watermark"));
        else if (a == "--shared-prefix")    shared_prefix = need_val("--shared-prefix");
        else if (a == "--shared-prefix-file") {
            std::string pf = need_val("--shared-prefix-file");
            std::ifstream ifs(pf, std::ios::binary);
            if (!ifs) throw std::runtime_error("Cannot open --shared-prefix-file: " + pf);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            shared_prefix = ss.str();
        }
        else if (a == "--schedule-policy") {
            std::string pol = need_val("--schedule-policy");
            if (pol == "fifo") rt.schedule_policy = SchedulePolicy::FIFO;
            else if (pol == "spt") rt.schedule_policy = SchedulePolicy::SPT;
            else if (pol == "lpt") rt.schedule_policy = SchedulePolicy::LPT;
            else throw std::runtime_error("Invalid --schedule-policy: " + pol);
        }
        else if (a == "--read-timeout-ms")  http.read_timeout_ms = std::stoi(need_val("--read-timeout-ms"));
        else if (a == "--api-key")          http.api_key = need_val("--api-key");
        else if (a == "--backend-opt")      rt.backend_options = parse_json_str(need_val("--backend-opt"));
        else if (a == "--no-cuda-graph")    rt.enable_cuda_graph = false;
        else if (a == "--no-prefix-cache")  rt.enable_prefix_cache = false;
        else if (a == "--no-zero-preemption") rt.zero_preemption = false;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (backend_so.empty()) {
        std::cerr << "Error: --backend <libmodel_backend.so> is required.\n"
                  << "anon ships zero model inference backends; load a Skill-generated IModelBackend .so plugin.\n\n";
        print_usage(argv[0]);
        return 1;
    }

    try {
        BackendPluginLoader plugin;
        plugin.load(backend_so);

        if (rt.model_name == "default-model" && !rt.model_dir.empty()) {
            size_t pos = rt.model_dir.find_last_of("/\\");
            rt.model_name = (pos == std::string::npos) ? rt.model_dir : rt.model_dir.substr(pos + 1);
        }

        auto ext = plugin.build_pool_extensions();
        EnginePool pool(rt, plugin.backend_factory(), std::move(ext));
        pool.start();

        if (!shared_prefix.empty()) {
            pool.register_shared_prefix_text(shared_prefix);
        }

        HttpServer server(pool, http);
        std::unique_ptr<IProtocolAdapter> custom_adapter;
        if (plugin.has_custom_protocol_adapter()) {
            custom_adapter = plugin.make_protocol_adapter();
            if (custom_adapter) {
                server.mount_adapter(*custom_adapter);
            }
        }

        g_server = &server;
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);

        int port = server.start();
        std::cout << "[anon_server] Serving model='" << rt.model_name
                  << "' via plugin='" << backend_so
                  << "' on http://" << http.host << ":" << port
                  << " (workers=" << rt.gpu_ids.size() << ")\n"
                  << "  Plugin hooks: backend=custom"
                  << " | tokenizer=" << (plugin.has_custom_tokenizer() ? "plugin" : "default-bpe")
                  << " | scheduler=" << (plugin.has_custom_scheduler_policy() ? "plugin" : "default")
                  << " | protocol=" << (custom_adapter ? custom_adapter->name() : "native") << "\n"
                  << "  Native routes: GET /health | GET /metrics | POST /generate | "
                  << "POST /generate_bin (raw PNG/WebP/JPEG) | POST /batch | POST /batch_tokens\n"
                  << std::flush;

        server.wait();
        g_server = nullptr;
        pool.stop();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[anon_server] Fatal: " << ex.what() << "\n";
        return 1;
    }
}
