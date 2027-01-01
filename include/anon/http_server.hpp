#pragma once

#include "anon/config.hpp"
#include "anon/multi_gpu_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace anon {

class HttpServer;

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers; // Lowercase keys
    std::string body; // Binary-safe raw bytes
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extra_headers;
};

// ============================================================================
// Streaming Response Writer — lets custom protocol adapters (e.g. user's own
// OpenAI SSE, Anthropic SSE, NDJSON, or binary framing) stream directly over
// the socket with zero extra buffering and instant disconnect detection!
// ============================================================================
class HttpStreamWriter {
public:
    explicit HttpStreamWriter(int fd) : fd_(fd) {}

    bool write_headers(
        int status = 200,
        const std::string& content_type = "application/x-ndjson; charset=utf-8",
        const std::vector<std::pair<std::string, std::string>>& extra_headers = {});

    bool write_bytes(const char* data, size_t len);
    bool write_str(const std::string& s) { return write_bytes(s.data(), s.size()); }
    bool ok() const { return ok_; }

private:
    int fd_ = -1;
    bool headers_sent_ = false;
    bool ok_ = true;
};

using RouteHandler = std::function<HttpResponse(const HttpRequest&)>;
using StreamRouteHandler = std::function<void(const HttpRequest&, HttpStreamWriter&)>;

// ============================================================================
// Pluggable Protocol Adapter (`IProtocolAdapter`)
// Users implement this to attach ANY external API protocol (OpenAI, gRPC-Web,
// internal RPC, custom binary) onto `HttpServer` cleanly without modifying core!
// ============================================================================
class IProtocolAdapter {
public:
    virtual ~IProtocolAdapter() = default;
    virtual const char* name() const = 0;
    virtual void register_routes(HttpServer& server, EnginePool& pool) = 0;
};

// ============================================================================
// Thin, High-Performance Native HTTP/1.1 Server
// Built-in routes:
//   - GET  /health        -> JSON health & GPU saturation
//   - GET  /metrics       -> Prometheus Prefill/Decode TPS & slot stats
//   - POST /generate      -> Native JSON {prompt, max_tokens, stream, image_paths}
//   - POST /generate_bin  -> Zero-Base64 raw binary image upload + Header params
//   - POST /batch         -> High-throughput batch JSON
// Extensible via `add_route`, `add_stream_route`, and `mount_adapter(IProtocolAdapter&)`.
// ============================================================================
class HttpServer {
public:
    HttpServer(EnginePool& pool, const HttpServerConfig& cfg = {});
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Register synchronous or streaming custom routes
    void add_route(const std::string& method, const std::string& path, RouteHandler handler);
    void add_stream_route(const std::string& method, const std::string& path, StreamRouteHandler handler);

    // Mount a full custom protocol adapter (e.g. user-supplied OpenAI adapter)
    void mount_adapter(IProtocolAdapter& adapter);

    int start();
    void wait();
    void stop();

    int bound_port() const { return bound_port_; }
    bool is_running() const { return running_.load(); }

private:
    void accept_loop();
    void handle_client(int client_fd);
    bool read_http_request(int fd, HttpRequest& req, std::string& leftover_buf);
    bool send_all(int fd, const char* data, size_t len);
    void send_response(int fd, const HttpResponse& resp, bool keep_alive);

    bool dispatch_generate(
        int fd,
        const std::string& prompt,
        const GenParams& params,
        bool stream,
        bool keep_alive,
        std::vector<std::vector<uint8_t>> raw_media,
        std::vector<DecodedImage> decoded_images,
        int32_t priority = 0);

    bool handle_generate(int fd, const HttpRequest& req, bool keep_alive);
    bool handle_generate_bin(int fd, const HttpRequest& req, bool keep_alive);
    void handle_batch(int fd, const HttpRequest& req, bool keep_alive);
    void handle_batch_tokens(int fd, const HttpRequest& req, bool keep_alive);
    HttpResponse handle_health() const;
    HttpResponse handle_metrics() const;

    EnginePool& pool_;
    HttpServerConfig cfg_;
    int listen_fd_ = -1;
    int bound_port_ = 0;

    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    std::deque<int> conn_queue_;
    std::vector<std::thread> io_workers_;

    std::unordered_map<std::string, RouteHandler> custom_routes_;
    std::unordered_map<std::string, StreamRouteHandler> custom_stream_routes_;
};

} // namespace anon
