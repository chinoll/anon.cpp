#include "anon/http_server.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace anon {

namespace {

const char* http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "Unknown";
    }
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::string make_error_json(const std::string& msg) {
    JsonValue j = JsonValue::make_object();
    j.set("error", JsonValue::make_string(msg));
    return j.dump();
}

} // namespace

// ============================================================================
// HttpStreamWriter — direct zero-buffer streaming over the client TCP socket
// ============================================================================
bool HttpStreamWriter::write_headers(
    int status,
    const std::string& content_type,
    const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    if (headers_sent_ || !ok_) return ok_;
    headers_sent_ = true;
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << http_status_text(status) << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Connection: close\r\n";
    for (const auto& kv : extra_headers) {
        oss << kv.first << ": " << kv.second << "\r\n";
    }
    oss << "\r\n";
    std::string hdr = oss.str();
    return write_bytes(hdr.data(), hdr.size());
}

bool HttpStreamWriter::write_bytes(const char* data, size_t len) {
    if (!ok_) return false;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd_, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            ok_ = false;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

HttpServer::HttpServer(EnginePool& pool, const HttpServerConfig& cfg)
    : pool_(pool), cfg_(cfg) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::add_route(const std::string& method, const std::string& path,
                           RouteHandler handler) {
    custom_routes_[method + " " + path] = std::move(handler);
}

void HttpServer::add_stream_route(const std::string& method, const std::string& path,
                                  StreamRouteHandler handler) {
    custom_stream_routes_[method + " " + path] = std::move(handler);
}

void HttpServer::mount_adapter(IProtocolAdapter& adapter) {
    adapter.register_routes(*this, pool_);
}

int HttpServer::start() {
    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        if (running_.load(std::memory_order_acquire) || listen_fd_ >= 0) {
            return bound_port_;
        }
    }

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        throw std::runtime_error("HTTP server: socket() failed");
    }

    int opt = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
        ::close(lfd);
        throw std::runtime_error("HTTP server: invalid bind host " + cfg_.host);
    }

    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        int err = errno;
        ::close(lfd);
        throw std::runtime_error("HTTP server: bind() failed errno=" + std::to_string(err));
    }

    socklen_t alen = sizeof(addr);
    int bport = (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0)
                    ? ntohs(addr.sin_port)
                    : cfg_.port;

    if (::listen(lfd, cfg_.max_connections) < 0) {
        ::close(lfd);
        throw std::runtime_error("HTTP server: listen() failed");
    }

    int flags = ::fcntl(lfd, F_GETFL, 0);
    if (flags < 0 || ::fcntl(lfd, F_SETFL, flags | O_NONBLOCK) < 0) {
        int err = errno;
        ::close(lfd);
        throw std::runtime_error("HTTP server: fcntl(O_NONBLOCK) failed errno=" + std::to_string(err));
    }

    std::lock_guard<std::mutex> lk(conn_mu_);
    if (running_.load(std::memory_order_acquire) || listen_fd_ >= 0) {
        ::close(lfd);
        return bound_port_;
    }
    listen_fd_ = lfd;
    bound_port_ = bport;
    running_.store(true, std::memory_order_release);

    int nt = std::max(1, cfg_.io_threads);
    io_workers_.reserve(static_cast<size_t>(nt));
    for (int i = 0; i < nt; ++i) {
        io_workers_.emplace_back([this]() {
            while (true) {
                int cfd = -1;
                {
                    std::unique_lock<std::mutex> wlk(conn_mu_);
                    conn_cv_.wait(wlk, [this]() {
                        return !running_.load(std::memory_order_acquire) || !conn_queue_.empty();
                    });
                    if (!running_.load(std::memory_order_acquire) && conn_queue_.empty()) return;
                    cfd = conn_queue_.front();
                    conn_queue_.pop_front();
                }
                handle_client(cfd);
            }
        });
    }

    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return bound_port_;
}

void HttpServer::wait() {
    std::unique_lock<std::mutex> lk(conn_mu_);
    conn_cv_.wait(lk, [this]() {
        return !running_.load(std::memory_order_acquire) && listen_fd_ < 0;
    });
}

// Must be called from an external thread (not from inside a route handler on an io_worker).
void HttpServer::stop() {
    int lfd = -1;
    {
        std::unique_lock<std::mutex> lk(conn_mu_);
        if (!running_.load(std::memory_order_acquire)) {
            conn_cv_.wait(lk, [this]() { return listen_fd_ < 0; });
            return;
        }
        running_.store(false, std::memory_order_release);
        lfd = listen_fd_;
    }
    conn_cv_.notify_all();

    if (lfd >= 0) {
        ::shutdown(lfd, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    if (lfd >= 0) {
        ::close(lfd);
    }
    for (auto& th : io_workers_) {
        if (th.joinable()) th.join();
    }
    io_workers_.clear();

    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        for (int fd : conn_queue_) ::close(fd);
        conn_queue_.clear();
        listen_fd_ = -1;
    }
    conn_cv_.notify_all();
}

void HttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 100);
        if (pr <= 0) continue;
        if (!running_.load(std::memory_order_acquire)) break;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }
        if (!(pfd.revents & POLLIN)) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;

        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        timeval tv{};
        tv.tv_sec = cfg_.read_timeout_ms / 1000;
        tv.tv_usec = (cfg_.read_timeout_ms % 1000) * 1000;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            if (!running_.load(std::memory_order_acquire)) {
                ::close(cfd);
                break;
            }
            conn_queue_.push_back(cfd);
        }
        conn_cv_.notify_one();
    }
}

bool HttpServer::send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void HttpServer::send_response(int fd, const HttpResponse& resp, bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << resp.status << " " << http_status_text(resp.status) << "\r\n"
        << "Content-Type: " << resp.content_type << "\r\n"
        << "Content-Length: " << resp.body.size() << "\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n";
    for (const auto& kv : resp.extra_headers) {
        oss << kv.first << ": " << kv.second << "\r\n";
    }
    oss << "\r\n";
    std::string hdr = oss.str();
    send_all(fd, hdr.data(), hdr.size());
    if (!resp.body.empty()) send_all(fd, resp.body.data(), resp.body.size());
}

bool HttpServer::read_http_request(int fd, HttpRequest& req, std::string& buf) {
    req = HttpRequest{};
    size_t hdr_end = std::string::npos;
    char tmp[8192];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > 65536) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }

    std::string hdr_block = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;

    req.method = req_line.substr(0, sp1);
    std::string full_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = full_target.find('?');
    if (qpos != std::string::npos) {
        req.path = full_target.substr(0, qpos);
        req.query = full_target.substr(qpos + 1);
    } else {
        req.path = full_target;
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t nl = hdr_block.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdr_block.size() : nl + 2;
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            req.headers[to_lower_ascii(trim_ascii(line.substr(0, colon)))] =
                trim_ascii(line.substr(colon + 1));
        }
    }

    size_t content_len = 0;
    if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
        content_len = static_cast<size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
    }
    if (content_len > cfg_.max_body_bytes) {
        HttpResponse r;
        r.status = 413;
        r.body = make_error_json("Request body exceeds max_body_bytes");
        send_response(fd, r, false);
        return false;
    }

    req.body.reserve(content_len);
    while (buf.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - buf.size()), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }
    if (content_len > 0) {
        req.body.assign(buf.data(), content_len);
        buf.erase(0, content_len);
    }
    return true;
}

void HttpServer::handle_client(int fd) {
    std::string leftover;
    while (running_.load()) {
        HttpRequest req;
        if (!read_http_request(fd, req, leftover)) break;

        bool keep_alive = true;
        if (auto it = req.headers.find("connection"); it != req.headers.end()) {
            if (to_lower_ascii(it->second) == "close") keep_alive = false;
        }

        if (!cfg_.api_key.empty() && req.path != "/health") {
            auto it = req.headers.find("authorization");
            if (it == req.headers.end() || it->second != ("Bearer " + cfg_.api_key)) {
                HttpResponse r;
                r.status = 401;
                r.body = make_error_json("Unauthorized");
                send_response(fd, r, false);
                break;
            }
        }

        try {
            const std::string route_key = req.method + " " + req.path;
            if (auto sit = custom_stream_routes_.find(route_key); sit != custom_stream_routes_.end()) {
                HttpStreamWriter writer(fd);
                sit->second(req, writer);
                break;
            } else if (auto cit = custom_routes_.find(route_key); cit != custom_routes_.end()) {
                send_response(fd, cit->second(req), keep_alive);
            } else if (req.method == "GET" && req.path == "/health") {
                send_response(fd, handle_health(), keep_alive);
            } else if (req.method == "GET" && req.path == "/metrics") {
                send_response(fd, handle_metrics(), keep_alive);
            } else if (req.method == "POST" && req.path == "/generate") {
                if (!handle_generate(fd, req, keep_alive)) break;
            } else if (req.method == "POST" && req.path == "/generate_bin") {
                if (!handle_generate_bin(fd, req, keep_alive)) break;
            } else if (req.method == "POST" && req.path == "/batch") {
                handle_batch(fd, req, keep_alive);
            } else if (req.method == "POST" && req.path == "/batch_tokens") {
                handle_batch_tokens(fd, req, keep_alive);
            } else {
                HttpResponse r;
                r.status = 404;
                r.body = make_error_json("Unknown route: " + route_key);
                send_response(fd, r, keep_alive);
            }
        } catch (const std::exception& ex) {
            HttpResponse r;
            r.status = 400;
            r.body = make_error_json(ex.what());
            send_response(fd, r, false);
            break;
        }

        if (!keep_alive) break;
    }
    ::close(fd);
}

HttpResponse HttpServer::handle_health() const {
    auto pm = pool_.metrics();
    JsonValue j = JsonValue::make_object();
    j.set("status", JsonValue::make_string("ok"));
    j.set("model", JsonValue::make_string(pool_.model_name()));
    j.set("workers", JsonValue::make_int(pm.num_workers));
    j.set("active_slots", JsonValue::make_int(pm.total_active_slots));
    j.set("max_slots", JsonValue::make_int(pm.total_max_slots));
    j.set("queued_requests", JsonValue::make_int(pm.total_queued));
    j.set("completed_requests", JsonValue::make_int(pm.total_completed));
    j.set("prefill_tps", JsonValue::make_double(pm.aggregate_prefill_tps));
    j.set("decode_tps", JsonValue::make_double(pm.aggregate_decode_tps));
    if (!pm.hardware_warnings.empty()) {
        JsonValue hw_arr = JsonValue::make_array();
        for (const auto& w : pm.hardware_warnings) {
            hw_arr.push(JsonValue::make_string(w));
        }
        j.set("hardware_warnings", std::move(hw_arr));
    }
    if (!pm.pipeline_routes.empty()) {
        JsonValue pr_arr = JsonValue::make_array();
        for (const auto& pr : pm.pipeline_routes) {
            JsonValue o = JsonValue::make_object();
            o.set("name", JsonValue::make_string(pr.name));
            o.set("min_batch", JsonValue::make_int(pr.min_batch));
            o.set("max_batch", JsonValue::make_int(pr.max_batch));
            o.set("prefill_batches", JsonValue::make_int(pr.prefill_batches));
            o.set("prefill_tokens", JsonValue::make_int(pr.prefill_tokens));
            o.set("decode_steps", JsonValue::make_int(pr.decode_steps));
            o.set("decode_tokens", JsonValue::make_int(pr.decode_tokens));
            pr_arr.push(std::move(o));
        }
        j.set("pipeline_routes", std::move(pr_arr));
    }
    HttpResponse r;
    r.body = j.dump();
    return r;
}

HttpResponse HttpServer::handle_metrics() const {
    auto pm = pool_.metrics();
    std::ostringstream oss;
    oss << "# TYPE anon_active_slots gauge\n"
        << "anon_active_slots " << pm.total_active_slots << "\n"
        << "# TYPE anon_queued_requests gauge\n"
        << "anon_queued_requests " << pm.total_queued << "\n"
        << "# TYPE anon_completed_requests counter\n"
        << "anon_completed_requests " << pm.total_completed << "\n"
        << "# TYPE anon_prefill_tokens_total counter\n"
        << "anon_prefill_tokens_total " << pm.total_prefill_tokens << "\n"
        << "# TYPE anon_decode_tokens_total counter\n"
        << "anon_decode_tokens_total " << pm.total_decode_tokens << "\n"
        << "# TYPE anon_prefill_tps gauge\n"
        << "anon_prefill_tps " << pm.aggregate_prefill_tps << "\n"
        << "# TYPE anon_decode_tps gauge\n"
        << "anon_decode_tps " << pm.aggregate_decode_tps << "\n";
    if (!pm.pipeline_routes.empty()) {
        oss << "# TYPE anon_pipeline_decode_steps counter\n";
        for (const auto& pr : pm.pipeline_routes) {
            oss << "anon_pipeline_decode_steps{pipeline=\"" << pr.name << "\"} " << pr.decode_steps << "\n";
        }
        oss << "# TYPE anon_pipeline_decode_tokens_total counter\n";
        for (const auto& pr : pm.pipeline_routes) {
            oss << "anon_pipeline_decode_tokens_total{pipeline=\"" << pr.name << "\"} " << pr.decode_tokens << "\n";
        }
        oss << "# TYPE anon_pipeline_prefill_batches counter\n";
        for (const auto& pr : pm.pipeline_routes) {
            oss << "anon_pipeline_prefill_batches{pipeline=\"" << pr.name << "\"} " << pr.prefill_batches << "\n";
        }
    }
    HttpResponse r;
    r.content_type = "text/plain; version=0.0.4; charset=utf-8";
    r.body = oss.str();
    return r;
}

bool HttpServer::dispatch_generate(
    int fd,
    const std::string& prompt,
    const GenParams& params,
    bool stream,
    bool keep_alive,
    std::vector<std::vector<uint8_t>> raw_media,
    std::vector<DecodedImage> decoded_images,
    int32_t priority) {
    if (!stream) {
        auto res = pool_.generate_text_sync(
            prompt, params, std::move(raw_media), std::move(decoded_images), priority);
        JsonValue out = JsonValue::make_object();
        out.set("id", JsonValue::make_int(static_cast<int64_t>(res.request_id)));
        out.set("text", JsonValue::make_string(res.text));
        out.set("prompt_tokens", JsonValue::make_int(res.prompt_tokens));
        out.set("completion_tokens", JsonValue::make_int(res.completion_tokens));
        out.set("finish_reason", JsonValue::make_string(finish_reason_str(res.finish_reason)));
        out.set("ttft_ms", JsonValue::make_double(res.ttft_ms));
        out.set("total_ms", JsonValue::make_double(res.total_ms));
        HttpResponse r;
        r.body = out.dump();
        send_response(fd, r, keep_alive);
        return keep_alive;
    }

    HttpStreamWriter writer(fd);
    if (!writer.write_headers(200, "application/x-ndjson; charset=utf-8")) return false;
    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool finished = false;

    pool_.submit_text_async(
        prompt, params,
        [&](const TokenEvent& ev) {
            if (!ev.text_delta.empty() || ev.is_finished) {
                JsonValue line = JsonValue::make_object();
                line.set("delta", JsonValue::make_string(ev.text_delta));
                line.set("done", JsonValue::make_bool(ev.is_finished));
                if (ev.is_finished) {
                    line.set("finish_reason", JsonValue::make_string(finish_reason_str(ev.finish_reason)));
                    line.set("prompt_tokens", JsonValue::make_int(ev.prompt_tokens));
                    line.set("completion_tokens", JsonValue::make_int(ev.completion_tokens));
                }
                if (!writer.write_str(line.dump() + "\n")) {
                    cancelled->store(true, std::memory_order_relaxed);
                }
            }
            if (ev.is_finished) {
                std::lock_guard<std::mutex> lk(done_mu);
                finished = true;
                done_cv.notify_one();
            }
        },
        cancelled, std::move(raw_media), std::move(decoded_images), priority);

    std::unique_lock<std::mutex> lk(done_mu);
    done_cv.wait(lk, [&]() { return finished; });
    return false;
}

bool HttpServer::handle_generate(int fd, const HttpRequest& req, bool keep_alive) {
    JsonValue body = parse_json_str(req.body);
    std::string prompt = body.get_string("prompt", "");
    bool stream = body.get_bool("stream", false);
    int32_t priority = static_cast<int32_t>(body.get_int("priority", 0));

    GenParams params;
    params.max_new_tokens = static_cast<int>(body.get_int("max_tokens", pool_.runtime_config().default_max_new_tokens));
    params.skip_special_tokens = body.get_bool("skip_special_tokens", true);
    if (const auto* extra = body.get("extra"); extra && extra->is_object()) params.extra = *extra;

    // Optional local file paths (raw bytes read directly off disk, ZERO Base64!)
    std::vector<std::vector<uint8_t>> raw_media;
    std::vector<DecodedImage> decoded_images;
    if (const auto* paths = body.get("image_paths"); paths && paths->is_array()) {
        bool decode_cpu = body.get_bool("decode_images", false);
        for (const auto& p : paths->aval) {
            if (!p.is_string() || p.sval.empty()) continue;
            if (decode_cpu) decoded_images.push_back(pool_.media_loader().load_file(p.sval));
            else            raw_media.push_back(load_file_bytes(p.sval));
        }
    }

    return dispatch_generate(
        fd, prompt, params, stream, keep_alive,
        std::move(raw_media), std::move(decoded_images), priority);
}

bool HttpServer::handle_generate_bin(int fd, const HttpRequest& req, bool keep_alive) {
    // Zero-Base64 raw binary image upload:
    // HTTP body = raw PNG/WebP/JPEG bytes; prompt & params passed via headers!
    std::string prompt;
    if (auto it = req.headers.find("x-prompt"); it != req.headers.end()) prompt = it->second;

    GenParams params;
    params.max_new_tokens = pool_.runtime_config().default_max_new_tokens;
    if (auto it = req.headers.find("x-max-tokens"); it != req.headers.end()) {
        params.max_new_tokens = std::stoi(it->second);
    }
    int32_t priority = 0;
    if (auto it = req.headers.find("x-priority"); it != req.headers.end()) {
        priority = std::stoi(it->second);
    }
    bool stream = false;
    if (auto it = req.headers.find("x-stream"); it != req.headers.end()) {
        stream = (it->second == "1" || it->second == "true");
    }
    bool decode_cpu = false;
    if (auto it = req.headers.find("x-decode-rgb"); it != req.headers.end()) {
        decode_cpu = (it->second == "1" || it->second == "true");
    }

    std::vector<std::vector<uint8_t>> raw_media;
    std::vector<DecodedImage> decoded_images;
    if (!req.body.empty()) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(req.body.data());
        if (decode_cpu) {
            decoded_images.push_back(pool_.media_loader().decode_bytes(ptr, req.body.size()));
        } else {
            raw_media.emplace_back(ptr, ptr + req.body.size());
        }
    }

    return dispatch_generate(
        fd, prompt, params, stream, keep_alive,
        std::move(raw_media), std::move(decoded_images), priority);
}

void HttpServer::handle_batch(int fd, const HttpRequest& req, bool keep_alive) {
    JsonValue body = parse_json_str(req.body);
    const auto& jprompts = body.at("prompts");
    if (!jprompts.is_array()) throw std::runtime_error("'prompts' must be an array of strings");

    std::vector<std::string> prompts;
    prompts.reserve(jprompts.aval.size());
    for (const auto& p : jprompts.aval) prompts.push_back(p.as_string());

    GenParams params;
    params.max_new_tokens = static_cast<int>(body.get_int("max_tokens", pool_.runtime_config().default_max_new_tokens));
    params.skip_special_tokens = body.get_bool("skip_special_tokens", true);

    auto results = pool_.generate_text_batch(prompts, params);

    JsonValue outputs = JsonValue::make_array();
    for (const auto& r : results) {
        JsonValue item = JsonValue::make_object();
        item.set("text", JsonValue::make_string(r.text));
        item.set("prompt_tokens", JsonValue::make_int(r.prompt_tokens));
        item.set("completion_tokens", JsonValue::make_int(r.completion_tokens));
        item.set("finish_reason", JsonValue::make_string(finish_reason_str(r.finish_reason)));
        outputs.push(std::move(item));
    }

    JsonValue out = JsonValue::make_object();
    out.set("model", JsonValue::make_string(pool_.model_name()));
    out.set("results", std::move(outputs));

    HttpResponse resp;
    resp.body = out.dump();
    send_response(fd, resp, keep_alive);
}

void HttpServer::handle_batch_tokens(int fd, const HttpRequest& req, bool keep_alive) {
    // High-throughput zero-JSON binary batch endpoint:
    // Request headers:
    //   X-Max-Tokens: <int> (optional, defaults to runtime default_max_new_tokens)
    //   X-Skip-Special: 0|1 (optional, default 1)
    // Request body (little-endian):
    //   uint32 N, uint32 pfx_len, uint32 sfx_len
    //   int32  pfx[pfx_len]
    //   int32  sfx[sfx_len]
    //   uint32 offsets[N + 1]
    //   int32  flat_items[offsets[N]]
    // Response body (application/octet-stream, little-endian):
    //   uint32 N
    //   uint32 out_offsets[N + 1]
    //   int32  comp_tokens[N]
    //   uint8  finish_reasons[N]  (0=None, 1=Stop, 2=Length, 3=Cancelled, 4=Error)
    //   uint8  flat_utf8[out_offsets[N]]
    const char* raw = req.body.data();
    const size_t sz = req.body.size();
    if (sz < 12) throw std::runtime_error("batch_tokens: body too short");

    uint32_t N = 0, pfx_len = 0, sfx_len = 0;
    std::memcpy(&N, raw + 0, 4);
    std::memcpy(&pfx_len, raw + 4, 4);
    std::memcpy(&sfx_len, raw + 8, 4);

    const size_t hdr_bytes = 12ull
        + static_cast<size_t>(pfx_len) * 4ull
        + static_cast<size_t>(sfx_len) * 4ull
        + (static_cast<size_t>(N) + 1ull) * 4ull;
    if (hdr_bytes > sz) throw std::runtime_error("batch_tokens: truncated header/offsets");

    const int32_t* pfx = reinterpret_cast<const int32_t*>(raw + 12);
    const int32_t* sfx = pfx + pfx_len;
    const uint32_t* offsets = reinterpret_cast<const uint32_t*>(sfx + sfx_len);
    const uint32_t total_items = offsets[N];
    const size_t expect_bytes = hdr_bytes + static_cast<size_t>(total_items) * 4ull;
    if (expect_bytes != sz) throw std::runtime_error("batch_tokens: body size mismatch");
    const int32_t* flat_items = reinterpret_cast<const int32_t*>(raw + hdr_bytes);

    GenParams params;
    params.max_new_tokens = pool_.runtime_config().default_max_new_tokens;
    if (auto it = req.headers.find("x-max-tokens"); it != req.headers.end()) {
        params.max_new_tokens = std::stoi(it->second);
    }
    if (auto it = req.headers.find("x-skip-special"); it != req.headers.end()) {
        params.skip_special_tokens = (it->second != "0" && it->second != "false");
    }
    params.stream_tokens = false;

    std::vector<GenerationRequest> reqs(N);
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t b = offsets[i], e = offsets[i + 1];
        if (b > e || e > total_items) throw std::runtime_error("batch_tokens: invalid item offset");
        uint32_t item_len = e - b;
        auto& pt = reqs[i].prompt_tokens;
        pt.resize(static_cast<size_t>(pfx_len) + item_len + sfx_len);
        if (pfx_len > 0) std::memcpy(pt.data(), pfx, static_cast<size_t>(pfx_len) * 4ull);
        if (item_len > 0) std::memcpy(pt.data() + pfx_len, flat_items + b, static_cast<size_t>(item_len) * 4ull);
        if (sfx_len > 0) std::memcpy(pt.data() + pfx_len + item_len, sfx, static_cast<size_t>(sfx_len) * 4ull);
        reqs[i].params = params;
    }

    auto results = pool_.generate_requests_batch(std::move(reqs));

    std::vector<uint32_t> out_offs(static_cast<size_t>(N) + 1ull, 0);
    std::vector<int32_t> comp_toks(N, 0);
    std::vector<uint8_t> fin_codes(N, 0);
    size_t total_utf8 = 0;
    for (uint32_t i = 0; i < N; ++i) {
        total_utf8 += results[i].text.size();
        out_offs[i + 1] = static_cast<uint32_t>(total_utf8);
        comp_toks[i] = results[i].completion_tokens;
        fin_codes[i] = static_cast<uint8_t>(results[i].finish_reason);
    }

    const size_t resp_bytes = 4ull
        + (static_cast<size_t>(N) + 1ull) * 4ull
        + static_cast<size_t>(N) * 4ull
        + static_cast<size_t>(N)
        + total_utf8;
    HttpResponse resp;
    resp.content_type = "application/octet-stream";
    resp.body.resize(resp_bytes);
    char* dst = resp.body.data();
    size_t pos = 0;
    std::memcpy(dst + pos, &N, 4); pos += 4;
    std::memcpy(dst + pos, out_offs.data(), (static_cast<size_t>(N) + 1ull) * 4ull);
    pos += (static_cast<size_t>(N) + 1ull) * 4ull;
    if (N > 0) {
        std::memcpy(dst + pos, comp_toks.data(), static_cast<size_t>(N) * 4ull);
        pos += static_cast<size_t>(N) * 4ull;
        std::memcpy(dst + pos, fin_codes.data(), static_cast<size_t>(N));
        pos += static_cast<size_t>(N);
        for (uint32_t i = 0; i < N; ++i) {
            if (!results[i].text.empty()) {
                std::memcpy(dst + pos, results[i].text.data(), results[i].text.size());
                pos += results[i].text.size();
            }
        }
    }
    send_response(fd, resp, keep_alive);
}

} // namespace anon
