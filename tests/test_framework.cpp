#include "anon/batch_router.hpp"
#include "anon/c_api.h"
#include "anon/config.hpp"
#include "anon/cuda_runtime.hpp"
#include "anon/http_server.hpp"
#include "anon/json.hpp"
#include "anon/kv_cache.hpp"
#include "anon/media.hpp"
#include "anon/multi_gpu_pool.hpp"
#include "anon/plugin_loader.hpp"
#include "anon/tokenizer.hpp"
#include "anon/weights.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace anon;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " -> " #cond << "\n"; \
        std::exit(1); \
    } \
} while (0)

namespace {

// Minimal valid 1x1 red PNG (69 bytes, pure binary — tests real libpng16 dlopen!)
const uint8_t kTinyRedPng[] = {
    0x89,0x50,0x4E,0x47,0x0D,0x0A,0x1A,0x0A,0x00,0x00,0x00,0x0D,0x49,0x48,0x44,0x52,
    0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x01,0x08,0x02,0x00,0x00,0x00,0x90,0x77,0x53,
    0xDE,0x00,0x00,0x00,0x0C,0x49,0x44,0x41,0x54,0x08,0xD7,0x63,0xF8,0xCF,0xC0,0x00,
    0x00,0x03,0x01,0x01,0x00,0x18,0xDD,0x8D,0xB0,0x00,0x00,0x00,0x00,0x49,0x45,0x4E,
    0x44,0xAE,0x42,0x60,0x82
};

void write_safetensors(const std::string& path,
                       const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& tensors) {
    JsonValue hdr = JsonValue::make_object();
    size_t cur = 0;
    for (const auto& t : tensors) {
        const auto& [name, dtype, shape, data] = t;
        JsonValue entry = JsonValue::make_object();
        entry.set("dtype", JsonValue::make_string(dtype));
        JsonValue jshape = JsonValue::make_array();
        for (int64_t d : shape) jshape.push(JsonValue::make_int(d));
        entry.set("shape", std::move(jshape));
        JsonValue offs = JsonValue::make_array();
        offs.push(JsonValue::make_int(static_cast<int64_t>(cur)));
        offs.push(JsonValue::make_int(static_cast<int64_t>(cur + data.size())));
        entry.set("data_offsets", std::move(offs));
        hdr.set(name, std::move(entry));
        cur += data.size();
    }
    std::string hstr = hdr.dump();
    uint64_t hlen = hstr.size();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& t : tensors) {
        const auto& data = std::get<3>(t);
        if (!data.empty()) ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
}

std::string http_request_raw(int port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

std::string build_http(const std::string& method, const std::string& path,
                       const std::string& body = "",
                       const std::string& content_type = "application/json",
                       const std::vector<std::pair<std::string, std::string>>& extra_hdrs = {}) {
    std::ostringstream oss;
    oss << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Connection: close\r\n";
    for (const auto& kv : extra_hdrs) oss << kv.first << ": " << kv.second << "\r\n";
    if (!body.empty()) {
        oss << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    oss << "\r\n";
    std::string out = oss.str();
    out.append(body.data(), body.size());
    return out;
}

std::string http_body(const std::string& resp) {
    size_t p = resp.find("\r\n\r\n");
    CHECK(p != std::string::npos);
    return resp.substr(p + 4);
}

void write_test_tokenizer_json(const std::string& path) {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    bool in_bs[256] = {};
    for (int b : bs) in_bs[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!in_bs[b]) { bs.push_back(b); cs.push_back(256 + n++); }
    }
    auto cp_to_utf8 = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp <= 0x7F) s.push_back((char)cp);
        else { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
        return s;
    };

    JsonValue vocab = JsonValue::make_object();
    std::string b2u[256];
    for (size_t i = 0; i < bs.size(); ++i) {
        b2u[bs[i]] = cp_to_utf8((uint32_t)cs[i]);
        vocab.set(b2u[bs[i]], JsonValue::make_int(static_cast<int64_t>(bs[i])));
    }
    vocab.set("he", JsonValue::make_int(256));
    vocab.set("ll", JsonValue::make_int(257));
    vocab.set("hello", JsonValue::make_int(258));
    vocab.set(b2u[0xE4] + b2u[0xB8], JsonValue::make_int(259)); // First 2 bytes of "中"

    JsonValue merges = JsonValue::make_array();
    merges.push(JsonValue::make_string("h e"));
    merges.push(JsonValue::make_string("l l"));
    merges.push(JsonValue::make_string(b2u[0xE4] + " " + b2u[0xB8]));

    JsonValue model = JsonValue::make_object();
    model.set("type", JsonValue::make_string("BPE"));
    model.set("vocab", std::move(vocab));
    model.set("merges", std::move(merges));

    JsonValue added = JsonValue::make_array();
    auto add_sp = [&](int id, const std::string& content) {
        JsonValue t = JsonValue::make_object();
        t.set("id", JsonValue::make_int(id));
        t.set("content", JsonValue::make_string(content));
        t.set("special", JsonValue::make_bool(true));
        added.push(std::move(t));
    };
    add_sp(300, "<|im_start|>");
    add_sp(301, "<|im_end|>");
    add_sp(302, "<|endoftext|>");

    JsonValue root = JsonValue::make_object();
    root.set("model", std::move(model));
    root.set("added_tokens", std::move(added));

    std::ofstream ofs(path);
    ofs << root.dump();
}

void test_json() {
    std::string src = R"({"msg":"hello\n\"world\" \u4e2d\u6587 \ud83d\ude00","arr":[1,2.5,true,null]})";
    JsonValue v = parse_json_str(src);
    CHECK(v.at("msg").sval == "hello\n\"world\" 中文 😀");
    CHECK(v.at("arr").aval.size() == 4);
    JsonValue v2 = parse_json_str(v.dump());
    CHECK(v2.at("msg").sval == v.at("msg").sval);
    std::cout << "[PASS] test_json\n";
}

void test_weights_and_config(const fs::path& tmp_dir) {
    fs::create_directories(tmp_dir);
    {
        std::ofstream ofs(tmp_dir / "config.json");
        ofs << R"({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "hidden_size": 2048, "num_hidden_layers": 40,
                "num_attention_heads": 16, "num_key_value_heads": 2,
                "head_dim": 256, "vocab_size": 303, "eos_token_id": [301, 302]
            }
        })";
    }
    ModelConfig mc = ModelConfig::load_from_dir(tmp_dir.string());
    CHECK(mc.hidden_size == 2048 && mc.num_hidden_layers == 40 && mc.eos_token_ids.size() == 2);

    float f_val = 42.5f;
    std::vector<uint8_t> b_f32(4); std::memcpy(b_f32.data(), &f_val, 4);
    std::vector<uint8_t> b_u8 = {1, 2, 3, 4, 5, 6, 7, 8};

    write_safetensors((tmp_dir / "model-00001-of-00002.safetensors").string(), {{"layer0.scale", "F32", {1}, b_f32}});
    write_safetensors((tmp_dir / "model-00002-of-00002.safetensors").string(), {{"layer1.weight", "U8", {2, 4}, b_u8}});
    {
        std::ofstream ofs(tmp_dir / "model.safetensors.index.json");
        ofs << R"({"weight_map":{"layer0.scale":"model-00001-of-00002.safetensors","layer1.weight":"model-00002-of-00002.safetensors"}})";
    }

    WeightStore ws;
    ws.open_safetensors(tmp_dir.string());
    CHECK(ws.safetensors().num_shards() == 2);
    CHECK(std::fabs(ws.read_scalar_f32("layer0.scale") - 42.5f) < 1e-6f);
    CHECK(ws.read_bytes("layer1.weight") == b_u8);

    PackedWeightWriter writer;
    writer.add_tensor({"layer0.scale", TensorDType::FP32, {1}, b_f32.data(), b_f32.size()});
    writer.add_tensor({"layer1.weight", TensorDType::UINT8, {2, 4}, b_u8.data(), b_u8.size()});
    std::string bin_path = (tmp_dir / "packed.tbin").string();
    writer.write_file(bin_path);

    WeightStore ws_bin;
    ws_bin.open_packed(bin_path);
    std::vector<uint8_t> arena(ws_bin.packed().total_arena_bytes(), 0);
    std::unordered_map<std::string, float> scalars;
    ws_bin.packed().stream_all([&](size_t off, const void* src, size_t n) {
        std::memcpy(arena.data() + off, src, n);
    }, 4096, &scalars);
    CHECK(std::fabs(scalars.at("layer0.scale") - 42.5f) < 1e-6f);
    CHECK(ws_bin.read_bytes("layer1.weight") == b_u8);

    std::cout << "[PASS] test_weights_and_config (multi-shard safetensors + .tbin arena)\n";
}

void test_tokenizer_and_raw_media(const fs::path& tmp_dir) {
    std::string tok_path = (tmp_dir / "tokenizer.json").string();
    write_test_tokenizer_json(tok_path);

    BpeTokenizer tok;
    tok.load_from_file(tok_path);
    std::string sample = "<|im_start|>user\nhello 中文<|im_end|>";
    auto ids = tok.encode(sample, true);
    CHECK(!ids.empty() && ids.front() == 300 && ids.back() == 301);
    CHECK(tok.decode(ids, true) == "user\nhello 中文");
    CHECK(tok.encode_batch({sample, "hello", "中文"}, 3, true)[0] == ids);

    StreamingDetokenizer sdet(&tok, true);
    CHECK(sdet.push(259).empty());
    CHECK(sdet.push(0xAD) == "中");

    // Test real PNG binary decoding via libpng16 dlopen (zero Base64!)
    std::string png_path = (tmp_dir / "red_1x1.png").string();
    {
        std::ofstream ofs(png_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(kTinyRedPng), sizeof(kTinyRedPng));
    }
    MediaLoader ml;
    DecodedImage img = ml.load_file(png_path);
    CHECK(img.width == 1 && img.height == 1 && img.rgb.size() == 3);
    CHECK(img.rgb[0] == 255 && img.rgb[1] == 0 && img.rgb[2] == 0);

    std::cout << "[PASS] test_tokenizer_and_raw_media (BPE + split-UTF8 + real libpng16 raw bytes)\n";
}

void test_kv_cache_and_slots() {
    PagedKvManager kv;
    kv.init(32, 4);
    auto pfx_pages = kv.alloc_pages(2);
    kv.register_prefix_pages({10, 11, 12, 13, 14, 15, 16, 17}, pfx_pages);
    CHECK(kv.free_pages() == 30);

    std::vector<int32_t> matched;
    CHECK(kv.match_prefix({10, 11, 12, 13, 14, 15, 16, 17, 99, 100}, matched) == 8);
    CHECK(matched == pfx_pages);
    kv.release_sequence_pages(matched);
    CHECK(kv.free_pages() == 30);

    SlotManager sm;
    sm.init(4);
    int s0 = sm.acquire(), s1 = sm.acquire(), s2 = sm.acquire();
    sm.release(s1);
    CHECK(sm.active_count() == 2);
    const auto& act = sm.active_slots();
    CHECK((act[0] == s0 && act[1] == s2) || (act[0] == s2 && act[1] == s0));
    std::cout << "[PASS] test_kv_cache_and_slots\n";
}

void test_plugin_pool_native_http_and_c_api(const std::string& plugin_so, const fs::path& tmp_dir) {
    BackendPluginLoader loader;
    loader.load(plugin_so);

    RuntimeConfig rt;
    rt.model_dir = tmp_dir.string();
    rt.model_name = "native-model";
    rt.gpu_ids = {0, 1};
    rt.max_batch_size = 16;
    rt.page_size = 4;
    rt.default_max_new_tokens = 8;
    JsonValue emit = JsonValue::make_array();
    emit.push(JsonValue::make_int(258));
    emit.push(JsonValue::make_int(259));
    emit.push(JsonValue::make_int(0xAD));
    emit.push(JsonValue::make_int(301));
    rt.backend_options.set("emit_tokens", std::move(emit));

    EnginePool pool(rt, loader.factory());
    pool.start();
    pool.register_shared_prefix({300, 10, 11, 12, 13, 14, 15, 16});

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    hcfg.io_threads = 4;
    hcfg.api_key = "secret-key";

    HttpServer server(pool, hcfg);
    // Test user custom protocol adapter hook (`add_route`)
    server.add_route("GET", "/custom/ping", [](const HttpRequest&) {
        HttpResponse r;
        r.body = R"({"pong":true})";
        return r;
    });
    int port = server.start();
    CHECK(port > 0);

    // 1. /health (no auth) & auth guard on /metrics
    {
        std::string r = http_request_raw(port, build_http("GET", "/health"));
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(parse_json_str(http_body(r)).at("workers").as_int() == 2);

        std::string r401 = http_request_raw(port, build_http("GET", "/metrics"));
        CHECK(r401.find("401 Unauthorized") != std::string::npos);
    }

    // 2. Custom adapter route
    {
        std::string r = http_request_raw(port, build_http("GET", "/custom/ping", "", "application/json",
                                                          {{"Authorization", "Bearer secret-key"}}));
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(parse_json_str(http_body(r)).at("pong").as_bool() == true);
    }

    // 3. POST /generate (sync JSON + local image_paths)
    {
        std::string png_path = (tmp_dir / "red_1x1.png").string();
        std::string body = std::string(R"({"prompt":"hello","max_tokens":16,"image_paths":[")") + png_path + R"("]})";
        std::string r = http_request_raw(port, build_http("POST", "/generate", body, "application/json",
                                                          {{"Authorization", "Bearer secret-key"}}));
        CHECK(r.find("200 OK") != std::string::npos);
        JsonValue j = parse_json_str(http_body(r));
        CHECK(j.at("text").sval == "hello中");
        CHECK(j.at("finish_reason").sval == "stop");
    }

    // 4. POST /generate (NDJSON streaming)
    {
        std::string body = R"({"prompt":"stream","stream":true,"max_tokens":16})";
        std::string r = http_request_raw(port, build_http("POST", "/generate", body, "application/json",
                                                          {{"Authorization", "Bearer secret-key"}}));
        CHECK(r.find("application/x-ndjson") != std::string::npos);
        std::istringstream iss(http_body(r));
        std::string line, assembled;
        bool saw_done = false;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            JsonValue ev = parse_json_str(line);
            assembled += ev.get_string("delta", "");
            if (ev.get_bool("done", false)) saw_done = true;
        }
        CHECK(saw_done && assembled == "hello中");
    }

    // 5. POST /generate_bin (ZERO-Base64 raw PNG bytes directly in HTTP body!)
    {
        std::string raw_png(reinterpret_cast<const char*>(kTinyRedPng), sizeof(kTinyRedPng));
        std::string r = http_request_raw(port, build_http(
            "POST", "/generate_bin", raw_png, "application/octet-stream",
            {{"Authorization", "Bearer secret-key"}, {"X-Prompt", "describe"}, {"X-Decode-RGB", "1"}}));
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(parse_json_str(http_body(r)).at("text").sval == "hello中");
    }

    // 6. POST /batch + GET /metrics
    {
        std::string r = http_request_raw(port, build_http("POST", "/batch", R"({"prompts":["a","b","c"],"max_tokens":8})",
                                                          "application/json", {{"Authorization", "Bearer secret-key"}}));
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(parse_json_str(http_body(r)).at("results").aval.size() == 3);

        std::string rm = http_request_raw(port, build_http("GET", "/metrics", "", "application/json",
                                                           {{"Authorization", "Bearer secret-key"}}));
        CHECK(rm.find("anon_decode_tps") != std::string::npos);
    }

    server.stop();
    pool.stop();

    // 7. C ABI test
    struct Ctx { BackendPluginLoader* loader; } ctx{&loader};
    auto c_create = [](void* ud) -> void* { return static_cast<Ctx*>(ud)->loader->factory()().release(); };
    CHECK(anon_register_backend("test_stub_c", c_create, &ctx) == 0);
    std::string cfg_json = std::string(R"({"model_dir":")") + tmp_dir.string() +
                           R"(","gpu_ids":[0],"backend_options":{"emit_tokens":[258,301]}})";
    AnonPool* cpool = anon_pool_create("test_stub_c", cfg_json.c_str());
    CHECK(cpool != nullptr);

    char* out_s = nullptr;
    int32_t pt = 0, ct = 0;
    CHECK(anon_pool_generate(cpool, "hello", 8, &out_s, &pt, &ct) == 0);
    CHECK(std::string(out_s) == "hello");
    anon_free_string(out_s);

    const char* flat = "abhello";
    int32_t in_offs[3] = {0, 2, 7};
    int32_t* out_offs = nullptr;
    uint8_t* out_data = nullptr;
    int64_t out_bytes = 0;
    CHECK(anon_pool_generate_batch_utf8(cpool, 2, in_offs, reinterpret_cast<const uint8_t*>(flat),
                                            8, &out_offs, &out_data, &out_bytes) == 0);
    CHECK(out_offs[0] == 0 && out_offs[1] == 5 && out_offs[2] == 10 && out_bytes == 10);
    anon_free_buffer(out_offs);
    anon_free_buffer(out_data);
    anon_pool_destroy(cpool);

    std::cout << "[PASS] test_plugin_pool_native_http_and_c_api (dlopen + /generate + NDJSON + raw /generate_bin + /batch + C-ABI)\n";
}

// ============================================================================
// Extension Point Verification Suite:
//   1. Custom ITokenizer injected via PoolExtensions
//   2. Custom ISchedulerPolicy (strict priority admission order)
//   3. KvManagement::BackendManaged (zero framework KV paging)
//   4. Custom IProtocolAdapter + HttpStreamWriter (live SSE streaming over TCP)
//   5. Custom MediaLoader decoder registration
// ============================================================================
class MockWordTokenizer final : public ITokenizer {
public:
    bool is_loaded() const override { return true; }
    int32_t vocab_size() const override { return 100; }

    std::vector<int32_t> encode(const std::string& text, bool /*parse_special*/) const override {
        if (text == "alpha") return {10};
        if (text == "beta") return {20};
        if (text == "gamma") return {30};
        return {1};
    }

    std::vector<std::vector<int32_t>> encode_batch(
        const std::vector<std::string>& texts, int /*num_threads*/, bool parse_special) const override {
        std::vector<std::vector<int32_t>> out;
        out.reserve(texts.size());
        for (const auto& t : texts) out.push_back(encode(t, parse_special));
        return out;
    }

    std::string decode_token_raw(int32_t id, bool skip_special) const override {
        if (id == 99) return skip_special ? "" : "<eos>";
        if (id == 10) return "[ALPHA]";
        if (id == 20) return "[BETA]";
        if (id == 30) return "[GAMMA]";
        return "[UNK]";
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special) const override {
        std::string s;
        for (int32_t id : ids) s += decode_token_raw(id, skip_special);
        return s;
    }

    int32_t token_to_id(const std::string& token) const override {
        if (token == "<eos>") return 99;
        return -1;
    }
    bool is_special_id(int32_t id) const override { return id == 99; }
    const std::vector<int32_t>& detected_eos_ids() const override { return eos_; }

private:
    std::vector<int32_t> eos_{99};
};

class GateRecordingBackend final : public IModelBackend {
public:
    struct SharedState {
        std::mutex mu;
        std::condition_variable cv;
        bool gate_started = false;
        bool release_gate = false;
        std::vector<int32_t> prefill_first_tokens;
    };

    explicit GateRecordingBackend(std::shared_ptr<SharedState> st) : st_(std::move(st)) {}

    ModelCapabilities init(
        int /*device_id*/, const ModelConfig& /*model_cfg*/,
        const RuntimeConfig& rt_cfg, WeightStore& /*weights*/) override {
        ModelCapabilities caps;
        caps.model_name = "gate-backend";
        caps.vocab_size = 100;
        caps.max_seq_len = rt_cfg.max_seq_len;
        caps.kv_management = KvManagement::BackendManaged;
        caps.num_kv_pages = 0;
        caps.max_slots = 1; // Single slot so queued requests strictly test ISchedulerPolicy ordering!
        caps.supports_prefix_cache = false;
        return caps;
    }

    void prefill(const PrefillBatch& batch, std::vector<int32_t>& out_next_tokens,
                 StepProfile* /*opt_profile*/) override {
        out_next_tokens.resize(batch.items.size());
        for (size_t i = 0; i < batch.items.size(); ++i) {
            int32_t first_tok = batch.items[i].num_tokens > 0 ? batch.items[i].token_ids[0] : 0;
            {
                std::lock_guard<std::mutex> lk(st_->mu);
                st_->prefill_first_tokens.push_back(first_tok);
                if (first_tok == 1) {
                    st_->gate_started = true;
                    st_->cv.notify_all();
                }
            }
            if (first_tok == 1) {
                std::unique_lock<std::mutex> lk(st_->mu);
                st_->cv.wait(lk, [&]() { return st_->release_gate; });
            }
            out_next_tokens[i] = first_tok; // Echo prompt token, then EOS in decode_step
        }
    }

    void decode_step(const DecodeBatch& batch, std::vector<int32_t>& out_next_tokens,
                     StepProfile* /*opt_profile*/) override {
        out_next_tokens.assign(static_cast<size_t>(batch.active_batch), 99); // EOS
    }

private:
    std::shared_ptr<SharedState> st_;
};

class StrictPriorityPolicy final : public ISchedulerPolicy {
public:
    explicit StrictPriorityPolicy(std::shared_ptr<std::atomic<int>> admit_calls)
        : admit_calls_(std::move(admit_calls)) {}

    bool should_admit_prefill(const SchedulerStateView& state, const RuntimeConfig& /*cfg*/) const override {
        admit_calls_->fetch_add(1, std::memory_order_relaxed);
        return state.free_slots > 0 && state.pending_count > 0;
    }

    void order_pending(std::vector<GenerationRequest>& pending, const RuntimeConfig& /*cfg*/) const override {
        std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
            return a.priority > b.priority;
        });
    }

private:
    std::shared_ptr<std::atomic<int>> admit_calls_;
};

class CustomSseAdapter final : public IProtocolAdapter {
public:
    const char* name() const override { return "custom-sse-v1"; }

    void register_routes(HttpServer& server, EnginePool& pool) override {
        server.add_route("GET", "/ext/info", [this, &pool](const HttpRequest&) {
            JsonValue j = JsonValue::make_object();
            j.set("adapter", JsonValue::make_string(name()));
            j.set("model", JsonValue::make_string(pool.model_name()));
            HttpResponse r;
            r.body = j.dump();
            return r;
        });

        server.add_stream_route("POST", "/ext/sse", [&pool](const HttpRequest& req, HttpStreamWriter& writer) {
            JsonValue body = parse_json_str(req.body);
            std::string prompt = body.get_string("prompt", "");
            int32_t priority = static_cast<int32_t>(body.get_int("priority", 0));

            GenParams p;
            p.max_new_tokens = static_cast<int>(body.get_int("max_tokens", 8));

            if (!writer.write_headers(200, "text/event-stream; charset=utf-8",
                                      {{"X-Protocol-Adapter", "custom-sse-v1"}})) {
                return;
            }
            auto cancelled = std::make_shared<std::atomic<bool>>(false);
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;

            pool.submit_text_async(
                prompt, p,
                [&](const TokenEvent& ev) {
                    if (!ev.text_delta.empty()) {
                        if (!writer.write_str("data: " + ev.text_delta + "\n\n")) {
                            cancelled->store(true, std::memory_order_relaxed);
                        }
                    }
                    if (ev.is_finished) {
                        writer.write_str("data: [DONE]\n\n");
                        std::lock_guard<std::mutex> lk(mu);
                        done = true;
                        cv.notify_one();
                    }
                },
                cancelled, {}, {}, priority);

            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return done; });
        });
    }
};

void test_extensibility_hooks(const std::string& plugin_so, const fs::path& tmp_dir) {
    // 1. BackendManaged KV mode via dynamically loaded .so plugin (ABI v1 macro)
    {
        BackendPluginLoader loader;
        loader.load(plugin_so);

        RuntimeConfig rt;
        rt.model_dir = tmp_dir.string();
        rt.model_name = "backend-managed-model";
        rt.gpu_ids = {0};
        rt.max_batch_size = 8;
        rt.backend_options.set("kv_management", JsonValue::make_string("backend_managed"));
        JsonValue emit = JsonValue::make_array();
        emit.push(JsonValue::make_int(258));
        emit.push(JsonValue::make_int(301));
        rt.backend_options.set("emit_tokens", std::move(emit));

        EnginePool pool(rt, loader.backend_factory());
        pool.start();
        auto res = pool.generate_text_sync("hello");
        CHECK(res.text == "hello");
        CHECK(res.finish_reason == FinishReason::Stop);
        auto pm = pool.metrics();
        CHECK(pm.per_worker[0].total_kv_pages == 0 && pm.per_worker[0].free_kv_pages == 0);
        pool.stop();
    }

    // 2. Custom ITokenizer + Custom ISchedulerPolicy + Custom IProtocolAdapter (SSE via HttpStreamWriter)
    {
        auto shared = std::make_shared<GateRecordingBackend::SharedState>();
        auto admit_calls = std::make_shared<std::atomic<int>>(0);

        RuntimeConfig rt;
        rt.model_name = "ext-model";
        rt.gpu_ids = {0};
        rt.max_batch_size = 1;
        rt.default_max_new_tokens = 4;

        PoolExtensions ext;
        ext.custom_tokenizer = std::make_unique<MockWordTokenizer>();
        ext.policy_factory = [admit_calls]() {
            return std::make_unique<StrictPriorityPolicy>(admit_calls);
        };

        EnginePool pool(rt, [shared]() { return std::make_unique<GateRecordingBackend>(shared); }, std::move(ext));
        pool.start();

        // Hold slot 0 with a gate request so next 3 requests queue up and get reordered by priority
        std::thread gate_th([&]() {
            auto r = pool.generate_text_sync("gate_holder");
            CHECK(r.text == "[UNK]");
        });
        {
            std::unique_lock<std::mutex> lk(shared->mu);
            shared->cv.wait(lk, [&]() { return shared->gate_started; });
        }

        std::mutex done_mu;
        std::condition_variable done_cv;
        int remaining = 3;
        std::string out_a, out_b, out_c;
        auto submit_p = [&](const std::string& word, int32_t prio, std::string& target) {
            pool.submit_text_async(
                word, GenParams{4, {}, true, true, {}},
                [&done_mu, &done_cv, &remaining, &target](const TokenEvent& ev) {
                    target += ev.text_delta;
                    if (ev.is_finished) {
                        std::lock_guard<std::mutex> lk(done_mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                },
                nullptr, {}, {}, prio);
        };

        submit_p("alpha", 10, out_a);  // lowest priority -> 3rd
        submit_p("beta",  90, out_b);  // highest priority -> 1st
        submit_p("gamma", 50, out_c);  // middle priority -> 2nd

        // Release gate once all 3 are queued
        {
            std::lock_guard<std::mutex> lk(shared->mu);
            shared->release_gate = true;
        }
        shared->cv.notify_all();

        {
            std::unique_lock<std::mutex> lk(done_mu);
            done_cv.wait(lk, [&]() { return remaining == 0; });
        }
        gate_th.join();

        CHECK(out_a == "[ALPHA]" && out_b == "[BETA]" && out_c == "[GAMMA]");
        CHECK(admit_calls->load() >= 4);
        {
            std::lock_guard<std::mutex> lk(shared->mu);
            // Order MUST be: gate(1), beta(20, prio 90), gamma(30, prio 50), alpha(10, prio 10)
            CHECK(shared->prefill_first_tokens.size() == 4);
            CHECK(shared->prefill_first_tokens[0] == 1);
            CHECK(shared->prefill_first_tokens[1] == 20);
            CHECK(shared->prefill_first_tokens[2] == 30);
            CHECK(shared->prefill_first_tokens[3] == 10);
        }

        // Mount CustomSseAdapter onto HttpServer and verify live SSE streaming over loopback TCP!
        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.io_threads = 2;
        HttpServer server(pool, hcfg);
        CustomSseAdapter sse_adapter;
        server.mount_adapter(sse_adapter);
        int port = server.start();
        CHECK(port > 0);

        {
            std::string r = http_request_raw(port, build_http("GET", "/ext/info"));
            CHECK(r.find("200 OK") != std::string::npos);
            JsonValue j = parse_json_str(http_body(r));
            CHECK(j.at("adapter").sval == "custom-sse-v1" && j.at("model").sval == "ext-model");
        }
        {
            std::string r = http_request_raw(port, build_http("POST", "/ext/sse", R"({"prompt":"beta","priority":7})"));
            CHECK(r.find("text/event-stream") != std::string::npos);
            CHECK(r.find("X-Protocol-Adapter: custom-sse-v1") != std::string::npos);
            std::string body = http_body(r);
            CHECK(body.find("data: [BETA]\n\n") != std::string::npos);
            CHECK(body.find("data: [DONE]\n\n") != std::string::npos);
        }

        server.stop();
        pool.stop();
    }

    // 3. Custom MediaLoader decoder hook
    {
        MediaLoader ml;
        ml.register_decoder([](const uint8_t* bytes, size_t len, DecodedImage& out) -> bool {
            if (len >= 7 && std::memcmp(bytes, "TEST", 4) == 0) {
                out.width = 1;
                out.height = 1;
                out.channels = 3;
                out.rgb = {bytes[4], bytes[5], bytes[6]};
                return true;
            }
            return false;
        });
        const uint8_t payload[7] = {'T', 'E', 'S', 'T', 12, 34, 56};
        DecodedImage img = ml.decode_bytes(payload, sizeof(payload));
        CHECK(img.width == 1 && img.height == 1 && img.rgb == std::vector<uint8_t>({12, 34, 56}));
    }

    std::cout << "[PASS] test_extensibility_hooks (ITokenizer + ISchedulerPolicy + BackendManaged KV + IProtocolAdapter SSE + MediaLoader hook)\n";
}

void test_hardware_detector() {
    // 1. SM arch string parser
    int maj = 0, min = 0;
    CHECK(parse_sm_arch("sm_120a", maj, min) && maj == 12 && min == 0);
    CHECK(parse_sm_arch("SM90", maj, min) && maj == 9 && min == 0);
    CHECK(parse_sm_arch("compute_100a", maj, min) && maj == 10 && min == 0);
    CHECK(parse_sm_arch("8.9", maj, min) && maj == 8 && min == 9);
    CHECK(!parse_sm_arch("cpu", maj, min));

    // 2. Exact match on simulated RTX 5090 (SM120, 170 SMs, 31.36 GiB, CUDA 13.2, driver 580.65)
    GpuDeviceInfo rtx5090;
    rtx5090.device_id = 0;
    rtx5090.name = "NVIDIA GeForce RTX 5090";
    rtx5090.sm_major = 12;
    rtx5090.sm_minor = 0;
    rtx5090.sm_count = 170;
    rtx5090.total_vram_bytes = static_cast<size_t>(31.36 * 1024.0 * 1024.0 * 1024.0);
    rtx5090.cuda_runtime_version = 13020;
    rtx5090.cuda_driver_version = 13020;
    rtx5090.driver_version = "580.65.06";

    HardwareTarget target_5090;
    target_5090.arch = "sm_120a";
    target_5090.device_name = "RTX 5090";
    target_5090.min_sm_count = 170;
    target_5090.min_vram_gb = 32;
    target_5090.min_cuda_version = "13.0";
    target_5090.min_driver_version = "570.0";

    auto ok = check_hardware_compatibility(target_5090, rtx5090, "demo-sm120");
    CHECK(ok.compatible && ok.mismatches.empty() && ok.warning_message.empty());

    // 3. Architecture + SKU + SM + VRAM + CUDA + Driver mismatch (RTX 4090 on old CUDA 12.4 / driver 550.54)
    GpuDeviceInfo rtx4090;
    rtx4090.device_id = 1;
    rtx4090.name = "NVIDIA GeForce RTX 4090";
    rtx4090.sm_major = 8;
    rtx4090.sm_minor = 9;
    rtx4090.sm_count = 128;
    rtx4090.total_vram_bytes = static_cast<size_t>(23.6 * 1024.0 * 1024.0 * 1024.0);
    rtx4090.cuda_runtime_version = 12040;
    rtx4090.cuda_driver_version = 12040;
    rtx4090.driver_version = "550.54.15";

    auto bad_arch = check_hardware_compatibility(target_5090, rtx4090, "demo-sm120");
    CHECK(!bad_arch.compatible && bad_arch.mismatches.size() >= 6);
    CHECK(bad_arch.warning_message.find("WARNING") != std::string::npos);
    CHECK(bad_arch.warning_message.find("SEVERE PERFORMANCE DEGRADATION or RUNTIME CRASHES") != std::string::npos);
    CHECK(bad_arch.warning_message.find("CUDA runtime 12.4 < required 13.0") != std::string::npos);
    CHECK(bad_arch.warning_message.find("GPU driver 550.54.15 < required 570.0") != std::string::npos);

    // 4. Same architecture, different SKU / fewer SMs (RTX 5080 vs RTX 5090)
    GpuDeviceInfo rtx5080 = rtx5090;
    rtx5080.name = "NVIDIA GeForce RTX 5080";
    rtx5080.sm_count = 84;
    rtx5080.total_vram_bytes = static_cast<size_t>(15.7 * 1024.0 * 1024.0 * 1024.0);
    auto bad_sku = check_hardware_compatibility(target_5090, rtx5080, "demo-sm120");
    CHECK(!bad_sku.compatible && bad_sku.mismatches.size() == 3);

    // 5. Runtime integration: backend declaring mismatched target_hardware triggers warning before init()
    class MismatchedHwBackend final : public IModelBackend {
    public:
        HardwareTarget target_hardware() const override {
            HardwareTarget t;
            t.arch = "sm_999a";
            t.device_name = "Quantum-GPU-9999";
            t.min_cuda_version = "99.0";
            t.min_driver_version = "999.0";
            return t;
        }
        ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig&, WeightStore&) override {
            ModelCapabilities c;
            c.model_name = "hw-mismatch-test";
            c.vocab_size = 64;
            c.max_slots = 4;
            c.kv_management = KvManagement::BackendManaged;
            return c;
        }
        void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.assign(b.items.size(), 1);
        }
        void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.assign(b.active_batch, 1);
        }
    };

    RuntimeConfig rt;
    rt.model_name = "hw-mismatch-test";
    rt.gpu_ids = {0};
    rt.max_batch_size = 4;
    rt.max_seq_len = 32;
    EnginePool pool(rt, []() { return std::make_unique<MismatchedHwBackend>(); });
    auto pm = pool.metrics();
    CHECK(pm.hardware_warnings.size() == 1);
    CHECK(pm.hardware_warnings[0].find("sm_999a") != std::string::npos);
    CHECK(pm.hardware_warnings[0].find("99.0") != std::string::npos);
    CHECK(pm.hardware_warnings[0].find("999.0") != std::string::npos);
    pool.stop();

    std::cout << "[PASS] test_hardware_detector (arch/SKU/SM/VRAM/CUDA/driver mismatch warning)\n";
}

void test_zero_preemption_kv_reservation() {
    struct CapacityMockBackend final : public IModelBackend {
        int num_pages = 512;
        int page_size = 4;
        int eos_after_steps = -1; // -1 = never emit EOS (always run to max_new_tokens)
        std::atomic<int> max_concurrent_decode{0};
        std::vector<int> step_counts;

        ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
            step_counts.assign(static_cast<size_t>(rt.max_batch_size), 0);
            ModelCapabilities c;
            c.model_name = "kv-capacity-mock";
            c.vocab_size = 128;
            c.max_seq_len = rt.max_seq_len;
            c.page_size = page_size;
            c.kv_management = KvManagement::FrameworkPaged;
            c.num_kv_pages = num_pages;
            c.max_slots = rt.max_batch_size;
            c.supports_prefix_cache = true;
            return c;
        }
        void on_slot_allocated(int32_t slot_id) override {
            if (slot_id >= 0 && slot_id < static_cast<int>(step_counts.size())) step_counts[slot_id] = 0;
        }
        void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.resize(b.items.size());
            for (size_t i = 0; i < b.items.size(); ++i) {
                int s = b.items[i].slot_id;
                step_counts[s] = 1;
                out[i] = (eos_after_steps == 1) ? 2 : 7;
            }
        }
        void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            int cur_max = max_concurrent_decode.load();
            while (b.active_batch > cur_max && !max_concurrent_decode.compare_exchange_weak(cur_max, b.active_batch)) {}
            out.resize(static_cast<size_t>(b.active_batch));
            for (int i = 0; i < b.active_batch; ++i) {
                // Verify kv_indptr page count matches ceil(seq_len / page_size)
                int pages_given = b.kv_indptr[i + 1] - b.kv_indptr[i];
                int pages_exp = (b.seq_lens[i] + page_size - 1) / page_size;
                CHECK(pages_given == pages_exp);
                int s = b.slot_ids[i];
                ++step_counts[s];
                out[i] = (eos_after_steps > 0 && step_counts[s] >= eos_after_steps) ? 2 : 7;
            }
        }
    };

    // 1. Exact bug reproducer: 512 total pages, 2 concurrent requests each needing 257 pages (20x repetitions)
    {
        ModelConfig mcfg;
        mcfg.eos_token_ids = {2};
        RuntimeConfig rt;
        rt.max_batch_size = 4;
        rt.max_seq_len = 2048;
        rt.page_size = 4;
        rt.zero_preemption = true;
        rt.enable_prefix_cache = false;
        rt.refill_watermark = 1;

        auto be = std::make_unique<CapacityMockBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
        runtime.start();

        for (int round = 0; round < 20; ++round) {
            be_ptr->max_concurrent_decode.store(0);
            std::vector<GenerationRequest> reqs(2);
            for (auto& r : reqs) {
                r.prompt_tokens = {10, 11, 12, 13}; // 1 page prompt
                r.params.max_new_tokens = 1025;     // max_kv_len = 4 + 1025 - 1 = 1028 -> 257 pages!
            }
            auto res = runtime.generate_batch(std::move(reqs));
            CHECK(res.size() == 2);
            for (const auto& r : res) {
                CHECK(r.finish_reason == FinishReason::Length);
                CHECK(r.completion_tokens == 1025);
            }
            CHECK(be_ptr->max_concurrent_decode.load() == 1);
            auto m = runtime.metrics();
            CHECK(m.kv_preemptions == 0);
            CHECK(m.free_kv_pages == 512);
        }
        runtime.stop();
    }

    // 2. Exact-fit co-admission: 2 concurrent requests each needing 256 pages (256 + 256 == 512)
    {
        ModelConfig mcfg;
        mcfg.eos_token_ids = {2};
        RuntimeConfig rt;
        rt.max_batch_size = 4;
        rt.max_seq_len = 2048;
        rt.page_size = 4;
        rt.zero_preemption = true;
        rt.enable_prefix_cache = false;

        auto be = std::make_unique<CapacityMockBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
        runtime.start();

        std::vector<GenerationRequest> reqs(2);
        for (auto& r : reqs) {
            r.prompt_tokens = {10, 11, 12, 13};
            r.params.max_new_tokens = 1021; // max_kv_len = 1024 -> 256 pages
        }
        auto res = runtime.generate_batch(std::move(reqs));
        CHECK(res[0].finish_reason == FinishReason::Length && res[0].completion_tokens == 1021);
        CHECK(res[1].finish_reason == FinishReason::Length && res[1].completion_tokens == 1021);
        CHECK(be_ptr->max_concurrent_decode.load() == 2);
        auto m = runtime.metrics();
        CHECK(m.kv_preemptions == 0 && m.free_kv_pages == 512);
        runtime.stop();
    }

    // 3. Early EOS unreserve + Shared-prefix reservation (2 shared + 255 + 255 == 512) + Oversized fail-fast
    {
        ModelConfig mcfg;
        mcfg.eos_token_ids = {2};
        RuntimeConfig rt;
        rt.max_batch_size = 4;
        rt.max_seq_len = 4096;
        rt.page_size = 4;
        rt.zero_preemption = true;
        rt.enable_prefix_cache = true;

        auto be = std::make_unique<CapacityMockBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
        runtime.start();

        // 3a. Shared 2-page prefix allows two 257-page requests to co-admit (2 + 255 + 255 == 512)
        CHECK(runtime.register_shared_prefix({100, 101, 102, 103, 104, 105, 106, 107}));
        CHECK(runtime.metrics().free_kv_pages == 510);
        {
            std::vector<GenerationRequest> reqs(2);
            for (auto& r : reqs) {
                r.prompt_tokens = {100, 101, 102, 103, 104, 105, 106, 107, 99}; // 9 tokens (2 shared + 1 private)
                r.params.max_new_tokens = 1020; // max_kv_len = 9 + 1020 - 1 = 1028 -> 257 pages (255 extra)
            }
            auto res = runtime.generate_batch(std::move(reqs));
            CHECK(res[0].finish_reason == FinishReason::Length && res[1].finish_reason == FinishReason::Length);
            CHECK(be_ptr->max_concurrent_decode.load() == 2);
            CHECK(runtime.metrics().kv_preemptions == 0 && runtime.metrics().free_kv_pages == 510);
        }

        // 3b. Early EOS releases unused reserved credits cleanly
        be_ptr->eos_after_steps = 5;
        {
            std::vector<GenerationRequest> reqs(2);
            for (auto& r : reqs) {
                r.prompt_tokens = {1, 2, 3, 4};
                r.params.max_new_tokens = 1025; // 257 pages worst-case, stops after 5 tokens
            }
            auto res = runtime.generate_batch(std::move(reqs));
            CHECK(res[0].finish_reason == FinishReason::Stop && res[0].completion_tokens == 5);
            CHECK(res[1].finish_reason == FinishReason::Stop && res[1].completion_tokens == 5);
            CHECK(runtime.metrics().kv_preemptions == 0 && runtime.metrics().free_kv_pages == 510);
        }

        // 3c. Single request exceeding entire pool fails fast instead of deadlocking
        be_ptr->eos_after_steps = -1;
        {
            GenerationRequest big;
            big.prompt_tokens = {1, 2, 3, 4};
            big.params.max_new_tokens = 2500; // needs > 600 pages > 510 available
            auto res = runtime.generate_sync(std::move(big));
            CHECK(res.finish_reason == FinishReason::Error);
            CHECK(runtime.metrics().free_kv_pages == 510);
        }
        runtime.stop();
    }

    std::cout << "[PASS] test_zero_preemption_kv_reservation (20x 2x257/512 + 2x256/512 + shared-prefix + early-EOS + fail-fast)\n";
}

void test_batch_pipeline_routing() {
    // 1. Validation unit tests on BatchPipelineRouter
    {
        auto dummy_dec = [](const DecodeBatch&, std::vector<int32_t>&, StepProfile*) {};

        // 1a. Overlapping intervals must be rejected
        bool threw = false;
        try {
            BatchPipelineRouter r;
            r.configure({
                {"a", 1, 4, BatchMatchMode::ActiveBatch, dummy_dec, nullptr, nullptr, nullptr},
                {"b", 4, 8, BatchMatchMode::ActiveBatch, dummy_dec, nullptr, nullptr, nullptr},
            }, 16);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        // 1b. Invalid bounds (min < 1 or max < min)
        threw = false;
        try {
            BatchPipelineRouter r;
            r.configure({{"bad", 5, 3, BatchMatchMode::ActiveBatch, dummy_dec, nullptr, nullptr, nullptr}}, 16);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        // 1c. Mixed BatchMatchMode across decode routes
        threw = false;
        try {
            BatchPipelineRouter r;
            r.configure({
                {"a", 1, 2, BatchMatchMode::ActiveBatch, dummy_dec, nullptr, nullptr, nullptr},
                {"b", 3, 0, BatchMatchMode::BucketBatch, dummy_dec, nullptr, nullptr, nullptr},
            }, 16);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        // 1d. BucketBatch match mode + gap fallback
        BatchPipelineRouter r;
        r.configure({
            {"b1", 1, 1, BatchMatchMode::BucketBatch, dummy_dec, nullptr, nullptr, nullptr},
            {"b4_8", 4, 8, BatchMatchMode::BucketBatch, dummy_dec, nullptr, nullptr, nullptr},
        }, 16);
        DecodeBatch db;
        db.active_batch = 3;
        db.bucket_batch = 4;
        CHECK(r.resolve_decode(db) == 1);
        db.active_batch = 2;
        db.bucket_batch = 2;
        CHECK(r.resolve_decode(db) == -1); // Gap falls back to default decode_step

        // 1e. Binary-search path (>16 routes) + prefill CompactRange lookup
        std::vector<BatchPipelineRoute> many;
        for (int k = 0; k < 24; ++k) {
            int lo = k * 4 + 1;
            int hi = k * 4 + 3; // leaves gap at multiples of 4
            many.push_back({"p" + std::to_string(k), lo, hi, BatchMatchMode::ActiveBatch,
                            dummy_dec,
                            [](const PrefillBatch&, std::vector<int32_t>&, StepProfile*) {},
                            nullptr, nullptr});
        }
        BatchPipelineRouter r_many;
        r_many.configure(std::move(many), 64);
        PrefillBatch pb_probe;
        pb_probe.items.resize(1); // key=1 -> p0
        CHECK(r_many.resolve_prefill(pb_probe) == 0);
        pb_probe.items.resize(4); // key=4 -> gap -> -1
        CHECK(r_many.resolve_prefill(pb_probe) == -1);
        pb_probe.items.resize(95); // key=95 -> p23 ([93, 95])
        CHECK(r_many.resolve_prefill(pb_probe) == 23);
        db.active_batch = 94; // > max_slots(64) overflow -> binary search hits p23
        CHECK(r_many.resolve_decode(db) == 23);
        db.active_batch = 96; // gap -> -1
        CHECK(r_many.resolve_decode(db) == -1);
    }

    // 2. Single shared-weight backend registering 3 batch-range pipelines (small [1,1], mid [2,4], large [5,inf])
    {
        struct MultiRangeBackend final : public IModelBackend {
            std::vector<int> small_warm, mid_warm, large_warm;
            std::atomic<int> small_dec{0}, mid_dec{0}, large_dec{0}, fallback_dec{0};
            std::atomic<int> small_pre{0}, large_pre{0};

            ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
                ModelCapabilities c;
                c.model_name = "multi-range-mock";
                c.vocab_size = 64;
                c.max_seq_len = rt.max_seq_len;
                c.max_slots = rt.max_batch_size;
                c.kv_management = KvManagement::BackendManaged;
                return c;
            }
            std::vector<BatchPipelineRoute> register_batch_pipelines() override {
                return {
                    {"small", 1, 1, BatchMatchMode::ActiveBatch,
                     [this](const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) {
                         CHECK(b.active_batch == 1);
                         ++small_dec;
                         out.assign(1, 11);
                     },
                     [this](const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) {
                         CHECK(b.items.size() == 1);
                         ++small_pre;
                         out.assign(1, 11);
                     },
                     [this](const std::vector<int>& bkts) { small_warm = bkts; }},
                    {"mid", 2, 4, BatchMatchMode::ActiveBatch,
                     [this](const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) {
                         CHECK(b.active_batch >= 2 && b.active_batch <= 4);
                         ++mid_dec;
                         out.assign(static_cast<size_t>(b.active_batch), 22);
                     },
                     nullptr,
                     [this](const std::vector<int>& bkts) { mid_warm = bkts; }},
                    {"large", 5, 0, BatchMatchMode::ActiveBatch,
                     [this](const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) {
                         CHECK(b.active_batch >= 5);
                         ++large_dec;
                         out.assign(static_cast<size_t>(b.active_batch), 33);
                     },
                     [this](const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) {
                         CHECK(b.items.size() >= 5);
                         ++large_pre;
                         out.assign(b.items.size(), 33);
                     },
                     [this](const std::vector<int>& bkts) { large_warm = bkts; }},
                };
            }
            void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.assign(b.items.size(), 22);
            }
            void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                ++fallback_dec;
                out.assign(static_cast<size_t>(b.active_batch), 99);
            }
        };

        ModelConfig mcfg;
        RuntimeConfig rt;
        rt.max_batch_size = 8;
        rt.max_seq_len = 64;
        rt.graph_buckets = {1, 2, 4, 8};

        auto be = std::make_unique<MultiRangeBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());

        // Verify exact bucket partitioning on warmup
        CHECK((be_ptr->small_warm == std::vector<int>{1}));
        CHECK((be_ptr->mid_warm == std::vector<int>{2, 4}));
        CHECK((be_ptr->large_warm == std::vector<int>{8}));

        runtime.start();

        // 2a. B=1 hits "small" only (token 11)
        {
            GenerationRequest r;
            r.prompt_tokens = {1, 2, 3};
            r.params.max_new_tokens = 4;
            auto res = runtime.generate_sync(std::move(r));
            CHECK(res.output_tokens == std::vector<int32_t>({11, 11, 11, 11}));
            CHECK(be_ptr->small_pre.load() == 1 && be_ptr->small_dec.load() == 3);
            CHECK(be_ptr->mid_dec.load() == 0 && be_ptr->large_dec.load() == 0);
        }

        // 2b. B=6 with staggered lengths (2, 2, 4, 4, 6, 6) transitions large (6) -> mid (4) -> mid (2)!
        {
            std::vector<GenerationRequest> reqs(6);
            int lens[6] = {2, 2, 4, 4, 6, 6};
            for (int i = 0; i < 6; ++i) {
                reqs[i].prompt_tokens = {1, 2, 3};
                reqs[i].params.max_new_tokens = lens[i];
            }
            auto res = runtime.generate_batch(std::move(reqs));
            CHECK(res.size() == 6);
            for (int i = 0; i < 6; ++i) {
                CHECK(res[i].completion_tokens == lens[i]);
            }
            // Longest sequences started on large (33) and transitioned to mid (22) as batch shrank!
            CHECK(res[4].output_tokens.front() == 33 && res[4].output_tokens.back() == 22);
            CHECK(be_ptr->large_pre.load() == 1 && be_ptr->large_dec.load() >= 1);
            CHECK(be_ptr->mid_dec.load() >= 2 && be_ptr->fallback_dec.load() == 0);
        }

        auto m = runtime.metrics();
        CHECK(m.pipeline_routes.size() == 3);
        CHECK(m.pipeline_routes[0].name == "small" && m.pipeline_routes[0].decode_steps == 3);
        CHECK(m.pipeline_routes[1].name == "mid" && m.pipeline_routes[1].decode_steps >= 2);
        CHECK(m.pipeline_routes[2].name == "large" && m.pipeline_routes[2].decode_steps >= 1);
        runtime.stop();
    }

    // 3. CompositeBatchBackend composing two separate IModelBackend classes + HttpServer /health & /metrics
    {
        struct TaggedBackend final : public IModelBackend {
            int32_t emit_id = 1;
            std::atomic<int> dec_calls{0};
            explicit TaggedBackend(int32_t tok) : emit_id(tok) {}
            ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
                ModelCapabilities c;
                c.model_name = "composite-model";
                c.vocab_size = 64;
                c.max_seq_len = rt.max_seq_len;
                c.max_slots = rt.max_batch_size;
                c.kv_management = KvManagement::BackendManaged;
                return c;
            }
            void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.assign(b.items.size(), emit_id);
            }
            void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                ++dec_calls;
                out.assign(static_cast<size_t>(b.active_batch), emit_id);
            }
        };

        RuntimeConfig rt;
        rt.model_name = "composite-model";
        rt.gpu_ids = {0};
        rt.max_batch_size = 8;
        rt.max_seq_len = 64;

        EnginePool pool(rt, []() -> std::unique_ptr<IModelBackend> {
            auto comp = std::make_unique<CompositeBatchBackend>();
            comp->add_range("small_be", 1, 2, std::make_unique<TaggedBackend>(10));
            comp->add_range("large_be", 3, 0, std::make_unique<TaggedBackend>(20));
            return comp;
        });
        pool.start();

        // Single request -> small_be (token 10)
        {
            GenerationRequest r;
            r.prompt_tokens = {1, 2};
            r.params.max_new_tokens = 3;
            auto res = pool.generate_tokens_sync(std::move(r));
            CHECK(res.output_tokens == std::vector<int32_t>({10, 10, 10}));
        }
        // Batch of 4 -> large_be (token 20)
        {
            std::vector<GenerationRequest> reqs(4);
            for (auto& r : reqs) {
                r.prompt_tokens = {1, 2};
                r.params.max_new_tokens = 3;
            }
            auto res = pool.generate_requests_batch(std::move(reqs));
            for (const auto& r : res) CHECK(r.output_tokens == std::vector<int32_t>({20, 20, 20}));
        }

        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        HttpServer srv(pool, hcfg);
        int port = srv.start();
        CHECK(port > 0);
        {
            std::string rh = http_request_raw(port, build_http("GET", "/health"));
            CHECK(rh.find("200 OK") != std::string::npos);
            JsonValue hj = parse_json_str(http_body(rh));
            CHECK(hj.at("pipeline_routes").aval.size() == 2);
            CHECK(hj.at("pipeline_routes").aval[0].at("name").sval == "small_be");
            CHECK(hj.at("pipeline_routes").aval[1].at("name").sval == "large_be");

            std::string rm = http_request_raw(port, build_http("GET", "/metrics"));
            CHECK(rm.find("anon_pipeline_decode_steps{pipeline=\"small_be\"} 2") != std::string::npos);
            CHECK(rm.find("anon_pipeline_decode_steps{pipeline=\"large_be\"} 2") != std::string::npos);
        }
        srv.stop();
        pool.stop();
    }

    std::cout << "[PASS] test_batch_pipeline_routing (validation + 3-tier range dispatch + dynamic shrink + CompositeBatchBackend + /health & /metrics)\n";
}

void test_scheduler_deque_and_buckets() {
    // 1. Verify refined default decode buckets (including 640, 896, 960)
    {
        struct BucketCaptureBackend final : public IModelBackend {
            std::vector<int> warmed_buckets;
            ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
                ModelCapabilities c;
                c.model_name = "bucket-capture";
                c.vocab_size = 64;
                c.max_seq_len = rt.max_seq_len;
                c.max_slots = rt.max_batch_size;
                c.kv_management = KvManagement::BackendManaged;
                return c;
            }
            void warmup(const std::vector<int>& decode_buckets) override {
                warmed_buckets = decode_buckets;
            }
            void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.assign(b.items.size(), 1);
            }
            void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.assign(static_cast<size_t>(b.active_batch), 1);
            }
        };

        ModelConfig mcfg;
        RuntimeConfig rt;
        rt.max_batch_size = 2048;
        rt.max_seq_len = 64;
        auto be = std::make_unique<BucketCaptureBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
        const std::vector<int> expected = {
            1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 960, 1024, 1536, 2048
        };
        CHECK(be_ptr->warmed_buckets == expected);
    }

    // 2. N=10,000 FIFO batch stress test: O(N) dequeue + exact request order preserved
    double fifo_10k_ms = 0.0;
    {
        struct OrderEchoBackend final : public IModelBackend {
            std::vector<int32_t> admitted_order;
            ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
                ModelCapabilities c;
                c.model_name = "fifo-10k-mock";
                c.vocab_size = 20000;
                c.max_seq_len = rt.max_seq_len;
                c.max_slots = rt.max_batch_size;
                c.kv_management = KvManagement::BackendManaged;
                return c;
            }
            void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.resize(b.items.size());
                for (size_t i = 0; i < b.items.size(); ++i) {
                    int32_t tag = b.items[i].token_ids[0];
                    admitted_order.push_back(tag);
                    out[i] = tag;
                }
            }
            void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.assign(static_cast<size_t>(b.active_batch), 1);
            }
        };

        constexpr int kN = 10000;
        ModelConfig mcfg;
        RuntimeConfig rt;
        rt.max_batch_size = 16;
        rt.max_seq_len = 32;
        rt.prefill_chunk_tokens = 1024;
        rt.schedule_policy = SchedulePolicy::FIFO;

        auto be = std::make_unique<OrderEchoBackend>();
        auto* be_ptr = be.get();
        be_ptr->admitted_order.reserve(kN);
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
        runtime.start();

        std::vector<GenerationRequest> reqs(kN);
        for (int i = 0; i < kN; ++i) {
            reqs[i].prompt_tokens = {1000 + i};
            reqs[i].params.max_new_tokens = 2; // 1 prefill token + 1 decode token
        }

        auto t0 = std::chrono::steady_clock::now();
        auto res = runtime.generate_batch(std::move(reqs));
        fifo_10k_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        CHECK(static_cast<int>(res.size()) == kN);
        CHECK(static_cast<int>(be_ptr->admitted_order.size()) == kN);
        for (int i = 0; i < kN; ++i) {
            CHECK(be_ptr->admitted_order[i] == 1000 + i);
            CHECK(res[i].finish_reason == FinishReason::Length);
            CHECK(res[i].completion_tokens == 2);
            CHECK(res[i].output_tokens.size() == 2 && res[i].output_tokens[0] == 1000 + i);
        }
        CHECK(fifo_10k_ms < 5000.0);
        runtime.stop();
    }

    // 3. DefaultSchedulerPolicy (FIFO mixed-prio, SPT, LPT) with std::deque + KV-pressure requeue
    {
        struct TightKvOrderBackend final : public IModelBackend {
            int num_pages = 6;
            int page_size = 4;
            std::mutex mu;
            std::condition_variable cv;
            bool gate_on_decode = false;
            bool decode_entered = false;
            bool release_decode = false;
            std::vector<int32_t> admitted_order;

            ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
                ModelCapabilities c;
                c.model_name = "tight-kv-order";
                c.vocab_size = 1000;
                c.max_seq_len = rt.max_seq_len;
                c.page_size = page_size;
                c.kv_management = KvManagement::FrameworkPaged;
                c.num_kv_pages = num_pages;
                c.max_slots = rt.max_batch_size;
                c.supports_prefix_cache = false;
                return c;
            }
            void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                out.resize(b.items.size());
                std::lock_guard<std::mutex> lk(mu);
                for (size_t i = 0; i < b.items.size(); ++i) {
                    admitted_order.push_back(b.items[i].token_ids[0]);
                    out[i] = b.items[i].token_ids[0];
                }
            }
            void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
                {
                    std::unique_lock<std::mutex> lk(mu);
                    if (gate_on_decode && !decode_entered) {
                        decode_entered = true;
                        cv.notify_all();
                        cv.wait(lk, [&]() { return release_decode; });
                    }
                }
                out.assign(static_cast<size_t>(b.active_batch), 7);
            }
        };

        auto run_order_case = [&](SchedulePolicy pol, std::vector<GenerationRequest> reqs,
                                  const std::vector<int32_t>& expected_order) {
            ModelConfig mcfg;
            RuntimeConfig rt;
            rt.max_batch_size = 4; // Pops up to 4 into batch_candidates, admits 1 (4/6 pages), requeues 3!
            rt.max_seq_len = 64;
            rt.page_size = 4;
            rt.zero_preemption = true;
            rt.enable_prefix_cache = false;
            rt.refill_watermark = 1;
            rt.schedule_policy = pol;

            auto be = std::make_unique<TightKvOrderBackend>();
            auto* be_ptr = be.get();
            InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
            runtime.start();

            auto res = runtime.generate_batch(std::move(reqs));
            CHECK(res.size() == expected_order.size());
            for (const auto& r : res) {
                CHECK(r.finish_reason == FinishReason::Length);
            }
            CHECK(be_ptr->admitted_order == expected_order);
            CHECK(runtime.metrics().kv_preemptions == 0);
            CHECK(runtime.metrics().free_kv_pages == 6);
            runtime.stop();
        };

        auto make_req = [](int32_t tag, int len, int32_t prio) {
            GenerationRequest r;
            r.priority = prio;
            r.prompt_tokens.assign(static_cast<size_t>(len), 1);
            r.prompt_tokens[0] = tag;
            // max_kv_len = len + max_new_tokens - 1 = 16 -> 4 pages (so only 1 fits in 6 pages!)
            r.params.max_new_tokens = 17 - len;
            return r;
        };

        // 3a. FIFO with mixed priorities + ties (stability within same priority across requeues)
        {
            std::vector<GenerationRequest> reqs;
            reqs.push_back(make_req(10, 4, 10));
            reqs.push_back(make_req(20, 4, 50));
            reqs.push_back(make_req(30, 4, 50));
            reqs.push_back(make_req(40, 4, 90));
            reqs.push_back(make_req(50, 4, 10));
            reqs.push_back(make_req(60, 4, 90));
            run_order_case(SchedulePolicy::FIFO, std::move(reqs), {40, 60, 20, 30, 10, 50});
        }

        // 3b. SPT with mixed priorities + varying prompt lengths + requeue
        {
            std::vector<GenerationRequest> reqs;
            reqs.push_back(make_req(104, 4, 0));
            reqs.push_back(make_req(101, 1, 0));
            reqs.push_back(make_req(103, 3, 0));
            reqs.push_back(make_req(102, 2, 0));
            reqs.push_back(make_req(204, 4, 10));
            reqs.push_back(make_req(202, 2, 10));
            run_order_case(SchedulePolicy::SPT, std::move(reqs), {202, 204, 101, 102, 103, 104});
        }

        // 3c. LPT with mixed priorities + varying prompt lengths + requeue
        {
            std::vector<GenerationRequest> reqs;
            reqs.push_back(make_req(104, 4, 0));
            reqs.push_back(make_req(101, 1, 0));
            reqs.push_back(make_req(103, 3, 0));
            reqs.push_back(make_req(102, 2, 0));
            reqs.push_back(make_req(204, 4, 10));
            reqs.push_back(make_req(202, 2, 10));
            run_order_case(SchedulePolicy::LPT, std::move(reqs), {204, 202, 104, 103, 102, 101});
        }

        // 3d. Requeue into empty pending_ followed by concurrent higher-priority arrival
        {
            ModelConfig mcfg;
            RuntimeConfig rt;
            rt.max_batch_size = 4;
            rt.max_seq_len = 64;
            rt.page_size = 4;
            rt.zero_preemption = true;
            rt.enable_prefix_cache = false;
            rt.refill_watermark = 1;
            rt.schedule_policy = SchedulePolicy::FIFO;

            auto be = std::make_unique<TightKvOrderBackend>();
            auto* be_ptr = be.get();
            be_ptr->gate_on_decode = true;
            InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
            runtime.start();

            std::mutex done_mu;
            std::condition_variable done_cv;
            int remaining = 3;
            auto attach_cb = [&](GenerationRequest& r) {
                r.on_token = [&](const TokenEvent& ev) {
                    if (ev.is_finished) {
                        std::lock_guard<std::mutex> lk(done_mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                };
            };

            // Submit reqA(prio=10) + reqB(prio=10): both popped -> pending_ becomes empty ->
            // reqA admitted (4/6 pages), reqB requeued to front of empty pending_.
            std::vector<GenerationRequest> initial;
            initial.push_back(make_req(301, 4, 10));
            initial.push_back(make_req(302, 4, 10));
            attach_cb(initial[0]);
            attach_cb(initial[1]);
            runtime.submit_batch_async(std::move(initial));

            {
                std::unique_lock<std::mutex> lk(be_ptr->mu);
                be_ptr->cv.wait(lk, [&]() { return be_ptr->decode_entered; });
            }

            // Now reqB(prio=10) is already requeued in pending_. Submit higher-prio reqC(prio=90)!
            GenerationRequest req_hi = make_req(399, 4, 90);
            attach_cb(req_hi);
            runtime.submit_async(std::move(req_hi));

            {
                std::lock_guard<std::mutex> lk(be_ptr->mu);
                be_ptr->release_decode = true;
            }
            be_ptr->cv.notify_all();

            {
                std::unique_lock<std::mutex> lk(done_mu);
                done_cv.wait(lk, [&]() { return remaining == 0; });
            }

            // Order MUST be: reqA(301), then reqC(399, prio 90), then requeued reqB(302, prio 10)!
            CHECK((be_ptr->admitted_order == std::vector<int32_t>{301, 399, 302}));
            CHECK(runtime.metrics().free_kv_pages == 6);
            runtime.stop();
        }

        // 3e. int64_t overflow safety in max_kv_len with huge max_new_tokens (INT32_MAX)
        {
            ModelConfig mcfg;
            RuntimeConfig rt;
            rt.max_batch_size = 2;
            rt.max_seq_len = 16; // needs 4 pages (max_kv_len = 15 -> ceil(15/4) = 4)
            rt.page_size = 4;
            rt.zero_preemption = true;
            rt.enable_prefix_cache = false;

            // With 6 pages (>= 4): succeeds cleanly up to max_seq_len without overflow or preemption
            {
                auto be = std::make_unique<TightKvOrderBackend>();
                be->num_pages = 6;
                InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
                runtime.start();

                GenerationRequest huge;
                huge.prompt_tokens = {1, 2, 3, 4};
                huge.params.max_new_tokens = std::numeric_limits<int32_t>::max();
                auto res = runtime.generate_sync(std::move(huge));
                CHECK(res.finish_reason == FinishReason::Length);
                CHECK(res.completion_tokens == 12); // 4 prompt + 12 output = max_seq_len(16)
                CHECK(runtime.metrics().kv_preemptions == 0);
                CHECK(runtime.metrics().free_kv_pages == 6);
                runtime.stop();
            }

            // With 3 pages (< 4): properly detects 4-page requirement and fails fast (no int wraparound!)
            {
                auto be = std::make_unique<TightKvOrderBackend>();
                be->num_pages = 3;
                InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
                runtime.start();

                GenerationRequest huge;
                huge.prompt_tokens = {1, 2, 3, 4};
                huge.params.max_new_tokens = std::numeric_limits<int32_t>::max();
                auto res = runtime.generate_sync(std::move(huge));
                CHECK(res.finish_reason == FinishReason::Error);
                CHECK(runtime.metrics().free_kv_pages == 3);
                runtime.stop();
            }
        }
    }

    std::cout << "[PASS] test_scheduler_deque_and_buckets (buckets + N=10000 FIFO in "
              << fifo_10k_ms << " ms + SPT/LPT/prio requeue + int64 max_kv_len)\n";
}

void test_http_fifo_connection_queue() {
    struct NoopBackend final : public IModelBackend {
        ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
            ModelCapabilities c;
            c.model_name = "fifo-mock";
            c.vocab_size = 64;
            c.max_seq_len = rt.max_seq_len;
            c.max_slots = rt.max_batch_size;
            c.kv_management = KvManagement::BackendManaged;
            return c;
        }
        void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.assign(b.items.size(), 2);
        }
        void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.assign(static_cast<size_t>(b.active_batch), 2);
        }
    };

    RuntimeConfig rt;
    rt.max_batch_size = 4;
    rt.max_seq_len = 64;
    EnginePool pool(rt, []() { return std::make_unique<NoopBackend>(); });
    pool.start();

    HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    hcfg.io_threads = 1;
    HttpServer server(pool, hcfg);

    std::mutex mu;
    std::condition_variable cv;
    bool hold_entered = false;
    bool release_hold = false;
    std::vector<int> served_order;

    server.add_route("GET", "/hold", [&](const HttpRequest&) {
        std::unique_lock<std::mutex> lk(mu);
        hold_entered = true;
        cv.notify_all();
        cv.wait(lk, [&]() { return release_hold; });
        HttpResponse r;
        r.body = "ok";
        return r;
    });
    for (int id = 1; id <= 3; ++id) {
        server.add_route("GET", "/seq" + std::to_string(id), [&, id](const HttpRequest&) {
            {
                std::lock_guard<std::mutex> lk(mu);
                served_order.push_back(id);
            }
            HttpResponse r;
            r.body = std::to_string(id);
            return r;
        });
    }

    int port = server.start();

    std::thread holder([&]() {
        std::string resp = http_request_raw(port, build_http("GET", "/hold"));
        CHECK(resp.find("200 OK") != std::string::npos);
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&]() { return hold_entered; }));
    }

    auto open_and_send = [&](int id) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(fd >= 0);
        timeval tv{};
        tv.tv_sec = 5;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        std::string req = build_http("GET", "/seq" + std::to_string(id));
        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
            CHECK(n > 0);
            sent += static_cast<size_t>(n);
        }
        return fd;
    };

    std::vector<int> fds;
    for (int id = 1; id <= 3; ++id) {
        fds.push_back(open_and_send(id));
        // Allow accept_loop() to accept and push each socket into conn_queue_ while the sole worker is blocked.
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    {
        std::lock_guard<std::mutex> lk(mu);
        release_hold = true;
    }
    cv.notify_all();
    holder.join();

    for (int fd : fds) {
        std::string resp;
        char buf[256];
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        CHECK(resp.find("200 OK") != std::string::npos);
    }

    server.stop();
    pool.stop();

    CHECK((served_order == std::vector<int>{1, 2, 3}));
    std::cout << "[PASS] test_http_fifo_connection_queue (FIFO accept queue ordering under single worker)\n";
}


void test_http_shutdown_concurrency() {
    struct NoopBackend final : public IModelBackend {
        ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
            ModelCapabilities c;
            c.model_name = "shutdown-mock";
            c.vocab_size = 64;
            c.max_seq_len = rt.max_seq_len;
            c.max_slots = rt.max_batch_size;
            c.kv_management = KvManagement::BackendManaged;
            return c;
        }
        void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.assign(b.items.size(), 2);
        }
        void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.assign(static_cast<size_t>(b.active_batch), 2);
        }
    };

    RuntimeConfig rt;
    rt.max_batch_size = 4;
    rt.max_seq_len = 64;
    EnginePool pool(rt, []() { return std::make_unique<NoopBackend>(); });
    pool.start();

    // Never-started wait()/stop() must return immediately.
    {
        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        HttpServer idle(pool, hcfg);
        idle.wait();
        idle.stop();
    }

    // Repeated rapid start + concurrent wait()/stop()/stop() stress (exercises conn_cv_ & accept join races).
    for (int iter = 0; iter < 25; ++iter) {
        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.io_threads = 4;
        HttpServer server(pool, hcfg);
        int port = server.start();
        CHECK(port > 0);
        CHECK(server.is_running());

        std::atomic<bool> go{false};
        std::thread waiter([&]() {
            while (!go.load(std::memory_order_acquire)) {}
            server.wait();
        });
        std::thread stopper1([&]() {
            while (!go.load(std::memory_order_acquire)) {}
            server.stop();
        });
        std::thread stopper2([&]() {
            while (!go.load(std::memory_order_acquire)) {}
            server.stop();
        });
        go.store(true, std::memory_order_release);

        waiter.join();
        stopper1.join();
        stopper2.join();

        CHECK(!server.is_running());
        server.stop(); // idempotent sequential stop
    }

    pool.stop();
    std::cout << "[PASS] test_http_shutdown_concurrency (25x rapid start + concurrent wait/stop/stop)\n";
}


void test_scheduler_pre_admit_error_isolation_and_shutdown() {
    struct FaultyMediaMockBackend final : public IModelBackend {
        struct Tag {
            bool fail_estimate = false;
        };

        std::mutex mu;
        std::condition_variable cv;
        bool in_slow_prepare = false;
        bool allow_slow_finish = false;
        mutable std::atomic<int> estimate_throws{0};
        std::vector<int> step_counts;

        ModelCapabilities init(int, const ModelConfig&, const RuntimeConfig& rt, WeightStore&) override {
            step_counts.assign(static_cast<size_t>(rt.max_batch_size), 0);
            ModelCapabilities c;
            c.model_name = "faulty-media-mock";
            c.vocab_size = 128;
            c.max_seq_len = rt.max_seq_len;
            c.page_size = 4;
            c.kv_management = KvManagement::FrameworkPaged;
            c.num_kv_pages = 32;
            c.max_slots = rt.max_batch_size;
            c.supports_vision = true;
            c.supports_prefix_cache = true;
            return c;
        }
        std::shared_ptr<void> prepare_media(
            const std::vector<DecodedImage>&,
            const std::vector<std::vector<uint8_t>>& raw_media,
            std::vector<int32_t>&) override {
            if (!raw_media.empty() && !raw_media[0].empty()) {
                uint8_t tag = raw_media[0][0];
                if (tag == 'B') {
                    throw std::runtime_error("corrupt image payload");
                }
                if (tag == 'E') {
                    auto t = std::make_shared<Tag>();
                    t->fail_estimate = true;
                    return t;
                }
                if (tag == 'S') {
                    std::unique_lock<std::mutex> lk(mu);
                    in_slow_prepare = true;
                    cv.notify_all();
                    cv.wait(lk, [&]() { return allow_slow_finish; });
                }
            }
            return std::make_shared<Tag>();
        }
        int estimate_effective_prefill_tokens(
            int uncached_prompt_tokens,
            const std::shared_ptr<void>& media) const override {
            if (media) {
                auto t = std::static_pointer_cast<Tag>(media);
                if (t->fail_estimate) {
                    estimate_throws.fetch_add(1, std::memory_order_relaxed);
                    throw std::runtime_error("invalid vision token estimate");
                }
            }
            return uncached_prompt_tokens;
        }
        void on_slot_allocated(int32_t slot_id) override {
            if (slot_id >= 0 && slot_id < static_cast<int>(step_counts.size())) step_counts[slot_id] = 0;
        }
        void prefill(const PrefillBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.resize(b.items.size());
            for (size_t i = 0; i < b.items.size(); ++i) {
                step_counts[b.items[i].slot_id] = 1;
                out[i] = 7;
            }
        }
        void decode_step(const DecodeBatch& b, std::vector<int32_t>& out, StepProfile*) override {
            out.resize(static_cast<size_t>(b.active_batch));
            for (int i = 0; i < b.active_batch; ++i) {
                int s = b.slot_ids[i];
                ++step_counts[s];
                out[i] = (step_counts[s] >= 2) ? 2 : 7;
            }
        }
    };

    // 1. Mixed valid + bad-media batch, chunk_ready + admission estimate error, and healthy follow-up
    {
        ModelConfig mcfg;
        mcfg.eos_token_ids = {2};
        RuntimeConfig rt;
        rt.max_batch_size = 4;
        rt.max_seq_len = 128;
        rt.page_size = 4;
        rt.enable_prefix_cache = true;
        rt.refill_watermark = 1;

        auto be = std::make_unique<FaultyMediaMockBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>());
        runtime.start();
        CHECK(runtime.register_shared_prefix({10, 11, 12, 13}));
        const int64_t free_after_prefix = runtime.metrics().free_kv_pages;
        CHECK(free_after_prefix == 31);

        // Mixed batch: req0 throws in media_prep_loop, req1 succeeds
        std::vector<GenerationRequest> batch(2);
        batch[0].prompt_tokens = {10, 11, 12, 13, 20};
        batch[0].raw_media = {{'B', 'A', 'D'}};
        batch[0].params.max_new_tokens = 8;

        batch[1].prompt_tokens = {10, 11, 12, 13, 21};
        batch[1].params.max_new_tokens = 8;

        auto res = runtime.generate_batch(std::move(batch));
        CHECK(res.size() == 2);
        CHECK(res[0].finish_reason == FinishReason::Error);
        CHECK(res[0].completion_tokens == 0);
        CHECK(res[1].finish_reason == FinishReason::Stop);
        CHECK(res[1].completion_tokens == 2);

        // Exercise BOTH chunk_ready predicate (requires another media inflight) and admission estimate throw
        {
            GenerationResult slow_ok;
            std::thread slow_th([&]() {
                GenerationRequest sreq;
                sreq.prompt_tokens = {10, 11, 12, 13, 24};
                sreq.raw_media = {{'S', 'L', 'O', 'W'}};
                sreq.params.max_new_tokens = 8;
                slow_ok = runtime.generate_sync(std::move(sreq));
            });
            {
                std::unique_lock<std::mutex> lk(be_ptr->mu);
                CHECK(be_ptr->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return be_ptr->in_slow_prepare; }));
            }

            // Directly pass a pre-tagged prepared_media handle so it enters pending_ while slow_th keeps media_inflight > 0.
            auto bad_tag = std::make_shared<FaultyMediaMockBackend::Tag>();
            bad_tag->fail_estimate = true;
            GenerationRequest bad_est;
            bad_est.prompt_tokens = {10, 11, 12, 13, 22};
            bad_est.prepared_media = bad_tag;
            bad_est.params.max_new_tokens = 8;
            auto er = runtime.generate_sync(std::move(bad_est));
            CHECK(er.finish_reason == FinishReason::Error);
            CHECK(er.completion_tokens == 0);
            // Both chunk_ready predicate and admission should have caught the throw (count >= 2).
            CHECK(be_ptr->estimate_throws.load() >= 2);

            {
                std::lock_guard<std::mutex> lk(be_ptr->mu);
                be_ptr->allow_slow_finish = true;
            }
            be_ptr->cv.notify_all();
            slow_th.join();
            CHECK(slow_ok.finish_reason == FinishReason::Stop);
            CHECK(slow_ok.completion_tokens == 2);
        }

        // Follow-up valid request confirms runtime and KV pool remain completely healthy
        {
            GenerationRequest ok_req;
            ok_req.prompt_tokens = {10, 11, 12, 13, 23};
            ok_req.params.max_new_tokens = 8;
            auto ok = runtime.generate_sync(std::move(ok_req));
            CHECK(ok.finish_reason == FinishReason::Stop);
            CHECK(ok.completion_tokens == 2);
        }

        for (int spin = 0; spin < 100; ++spin) {
            auto m = runtime.metrics();
            if (m.active_slots == 0 && m.queued_requests == 0 && m.free_kv_pages == free_after_prefix) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto m = runtime.metrics();
        CHECK(m.active_slots == 0);
        CHECK(m.queued_requests == 0);
        CHECK(m.free_kv_pages == free_after_prefix);
        CHECK(m.kv_preemptions == 0);
        CHECK(m.completed_requests == 5);

        runtime.stop();
    }

    // 2. Deterministic shutdown race (zero-sleep ordering):
    //    Park a pending text request via custom policy so its Cancelled callback proves worker_ drained pending_,
    //    while slow media S1 is blocked in prepare_media and S2 sits in raw_media_pending_.
    {
        struct ParkAllPolicy final : public ISchedulerPolicy {
            bool should_admit_prefill(const SchedulerStateView&, const RuntimeConfig&) const override {
                return false;
            }
            void order_pending(std::vector<GenerationRequest>&, const RuntimeConfig&) const override {}
        };

        ModelConfig mcfg;
        mcfg.eos_token_ids = {2};
        RuntimeConfig rt;
        rt.max_batch_size = 4;
        rt.max_seq_len = 128;
        rt.page_size = 4;

        auto be = std::make_unique<FaultyMediaMockBackend>();
        auto* be_ptr = be.get();
        InferenceRuntime runtime(0, mcfg, rt, std::move(be), std::make_shared<WeightStore>(),
                                 nullptr, std::make_unique<ParkAllPolicy>());
        runtime.start();

        std::mutex ev_mu;
        std::condition_variable ev_cv;
        FinishReason s1_reason = FinishReason::None;
        FinishReason s2_reason = FinishReason::None;
        FinishReason parked_reason = FinishReason::None;

        // S1: blocks inside media_prep_loop()
        {
            GenerationRequest r1;
            r1.prompt_tokens = {1, 2, 3};
            r1.raw_media = {{'S', '1'}};
            r1.params.max_new_tokens = 8;
            r1.on_token = [&](const TokenEvent& ev) {
                if (ev.is_finished) {
                    std::lock_guard<std::mutex> lk(ev_mu);
                    s1_reason = ev.finish_reason;
                    ev_cv.notify_all();
                }
            };
            runtime.submit_async(std::move(r1));
        }
        {
            std::unique_lock<std::mutex> lk(be_ptr->mu);
            CHECK(be_ptr->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return be_ptr->in_slow_prepare; }));
        }

        // S2: queued behind S1 in raw_media_pending_ (media_inflight == 2)
        {
            GenerationRequest r2;
            r2.prompt_tokens = {1, 2, 3};
            r2.raw_media = {{'O', 'K'}};
            r2.params.max_new_tokens = 8;
            r2.on_token = [&](const TokenEvent& ev) {
                if (ev.is_finished) {
                    std::lock_guard<std::mutex> lk(ev_mu);
                    s2_reason = ev.finish_reason;
                    ev_cv.notify_all();
                }
            };
            runtime.submit_async(std::move(r2));
        }

        // Parked text request in pending_ (can only be cancelled by worker_loop's exit drain!)
        {
            GenerationRequest rp;
            rp.prompt_tokens = {1, 2, 3};
            rp.params.max_new_tokens = 8;
            rp.on_token = [&](const TokenEvent& ev) {
                if (ev.is_finished) {
                    std::lock_guard<std::mutex> lk(ev_mu);
                    parked_reason = ev.finish_reason;
                    ev_cv.notify_all();
                }
            };
            runtime.submit_async(std::move(rp));
        }

        std::thread stopper([&]() { runtime.stop(); });

        // Deterministically wait until worker_loop() has drained pending_ and cancelled rp.
        {
            std::unique_lock<std::mutex> lk(ev_mu);
            CHECK(ev_cv.wait_for(lk, std::chrono::seconds(5), [&]() {
                return parked_reason != FinishReason::None;
            }));
        }
        CHECK(parked_reason == FinishReason::Cancelled);

        // Now release S1 AFTER worker_loop() has already drained pending_!
        {
            std::lock_guard<std::mutex> lk(be_ptr->mu);
            be_ptr->allow_slow_finish = true;
        }
        be_ptr->cv.notify_all();

        {
            std::unique_lock<std::mutex> lk(ev_mu);
            CHECK(ev_cv.wait_for(lk, std::chrono::seconds(5), [&]() {
                return s1_reason != FinishReason::None && s2_reason != FinishReason::None;
            }));
        }
        stopper.join();

        CHECK(s1_reason == FinishReason::Cancelled);
        CHECK(s2_reason == FinishReason::Cancelled);
        CHECK(runtime.metrics().queued_requests == 0);
    }

    std::cout << "[PASS] test_scheduler_pre_admit_error_isolation_and_shutdown (media/chunk_ready/estimate errors + deterministic shutdown drain)\n";
}

#ifdef ANON_ENABLE_CUDA
void test_cuda_runtime_module() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "[SKIP] test_cuda_runtime_module (no visible CUDA device)\n";
        return;
    }
    auto info = query_gpu_info(0);
    CHECK(info.sm_count > 0 && info.total_vram_bytes > 0);
    set_cuda_device(0);

    cudaStream_t stream = nullptr;
    ANON_CUDA_CHECK(cudaStreamCreate(&stream));

    ScratchArena arena;
    arena.reserve(4ull * 1024 * 1024);
    auto m = arena.mark();
    float* p1 = arena.alloc<float>(1024);
    CHECK(reinterpret_cast<uintptr_t>(p1) % 256 == 0);
    arena.rewind(m);
    CHECK(arena.alloc<float>(1024) == p1);

    OneShotMetadataDMA dma;
    dma.allocate(4096);
    int32_t vals[4] = {7, 8, 9, 10};
    dma.reset_pack();
    int32_t* d_vals = dma.pack(vals, 4);
    dma.flush_async(stream);
    int32_t host_back[4] = {};
    ANON_CUDA_CHECK(cudaMemcpyAsync(host_back, d_vals, sizeof(host_back), cudaMemcpyDeviceToHost, stream));
    ANON_CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(host_back[0] == 7 && host_back[3] == 10);

    BucketedGraphCache gcache;
    gcache.configure_buckets(128);
    gcache.capture(8, stream, [&]() {
        ANON_CUDA_CHECK(cudaMemsetAsync(p1, 0, 1024 * sizeof(float), stream));
    });
    gcache.launch(8, stream);

    CudaEventProfiler prof;
    prof.begin_stage("memset_graph", stream);
    gcache.launch(8, stream);
    prof.end_stage(stream);
    auto spans = prof.collect_and_reset();
    CHECK(spans.size() == 1 && spans[0].ms >= 0.0f);

    CuBlasLtPlanCache lt;
    lt.init(4ull * 1024 * 1024);
    CHECK(lt.handle() != nullptr);
    lt.destroy();

    gcache.clear();
    arena.destroy();
    cudaStreamDestroy(stream);

    std::cout << "[PASS] test_cuda_runtime_module (GPU='" << info.name << "', SM"
              << info.sm_major << info.sm_minor << ", SMs=" << info.sm_count << ")\n";
}
#endif

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path/to/libtest_stub_plugin.so>\n";
        return 1;
    }
    fs::path tmp_dir = fs::temp_directory_path() / ("anon_test_" + std::to_string(::getpid()));
    try {
        test_json();
        test_weights_and_config(tmp_dir);
        test_tokenizer_and_raw_media(tmp_dir);
        test_kv_cache_and_slots();
        test_plugin_pool_native_http_and_c_api(argv[1], tmp_dir);
        test_extensibility_hooks(argv[1], tmp_dir);
        test_hardware_detector();
        test_zero_preemption_kv_reservation();
        test_batch_pipeline_routing();
        test_scheduler_deque_and_buckets();
        test_http_fifo_connection_queue();
        test_http_shutdown_concurrency();
        test_scheduler_pre_admit_error_isolation_and_shutdown();
#ifdef ANON_ENABLE_CUDA
        test_cuda_runtime_module();
#endif
        fs::remove_all(tmp_dir);
        std::cout << "\nALL anon FRAMEWORK TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        fs::remove_all(tmp_dir);
        std::cerr << "[EXCEPTION] " << ex.what() << "\n";
        return 1;
    }
}
