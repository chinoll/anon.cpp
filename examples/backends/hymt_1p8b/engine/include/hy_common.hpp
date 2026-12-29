#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hymt {

#define HY_CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        char _buf[512]; \
        std::snprintf(_buf, sizeof(_buf), "CUDA error %s (%d) at %s:%d", \
                      cudaGetErrorString(_err), (int)_err, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

#define HY_CUBLAS_CHECK(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        char _buf[256]; \
        std::snprintf(_buf, sizeof(_buf), "cuBLASLt error %d at %s:%d", \
                      (int)_st, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

inline size_t align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// Minimal zero-dependency JSON parser (handles safetensors header, JSONL, tokenizer.json)
// ============================================================================
struct JsonValue {
    enum Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> aval;
    std::unordered_map<std::string, JsonValue> oval;

    const JsonValue& at(const std::string& k) const {
        auto it = oval.find(k);
        if (it == oval.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
    bool contains(const std::string& k) const {
        return type == Object && oval.find(k) != oval.end();
    }
    int64_t as_int() const { return (type == Int) ? ival : static_cast<int64_t>(dval); }
    double as_double() const { return (type == Double) ? dval : static_cast<double>(ival); }
};

class JsonParser {
    const char* s_;
    size_t n_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < n_ && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (i_ + 4 > n_) throw std::runtime_error("JSON truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("JSON bad hex digit");
        }
        return v;
    }

    std::string parse_string() {
        if (i_ >= n_ || s_[i_] != '"') throw std::runtime_error("JSON expected '\"'");
        ++i_;
        std::string out;
        while (i_ < n_) {
            char c = s_[i_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (i_ >= n_) throw std::runtime_error("JSON truncated escape");
                char e = s_[i_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && i_ + 6 <= n_ && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            i_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonValue parse_number() {
        size_t start = i_;
        if (s_[i_] == '-') ++i_;
        bool is_float = false;
        while (i_ < n_ && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        if (i_ < n_ && s_[i_] == '.') {
            is_float = true;
            ++i_;
            while (i_ < n_ && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        if (i_ < n_ && (s_[i_] == 'e' || s_[i_] == 'E')) {
            is_float = true;
            ++i_;
            if (i_ < n_ && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            while (i_ < n_ && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        std::string tmp(s_ + start, i_ - start);
        JsonValue v;
        if (is_float) {
            v.type = JsonValue::Double;
            v.dval = std::strtod(tmp.c_str(), nullptr);
        } else {
            v.type = JsonValue::Int;
            v.ival = std::strtoll(tmp.c_str(), nullptr, 10);
        }
        return v;
    }

public:
    JsonParser(const char* s, size_t n) : s_(s), n_(n) {}

    JsonValue parse() {
        skip_ws();
        if (i_ >= n_) throw std::runtime_error("JSON unexpected EOF");
        char c = s_[i_];
        if (c == '"') {
            JsonValue v; v.type = JsonValue::String; v.sval = parse_string(); return v;
        }
        if (c == '{') {
            ++i_;
            JsonValue v; v.type = JsonValue::Object;
            skip_ws();
            if (i_ < n_ && s_[i_] == '}') { ++i_; return v; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (i_ >= n_ || s_[i_] != ':') throw std::runtime_error("JSON expected ':'");
                ++i_;
                v.oval.emplace(std::move(k), parse());
                skip_ws();
                if (i_ >= n_) throw std::runtime_error("JSON unterminated object");
                if (s_[i_] == '}') { ++i_; return v; }
                if (s_[i_] != ',') throw std::runtime_error("JSON expected ',' or '}'");
                ++i_;
            }
        }
        if (c == '[') {
            ++i_;
            JsonValue v; v.type = JsonValue::Array;
            skip_ws();
            if (i_ < n_ && s_[i_] == ']') { ++i_; return v; }
            while (true) {
                v.aval.push_back(parse());
                skip_ws();
                if (i_ >= n_) throw std::runtime_error("JSON unterminated array");
                if (s_[i_] == ']') { ++i_; return v; }
                if (s_[i_] != ',') throw std::runtime_error("JSON expected ',' or ']'");
                ++i_;
            }
        }
        if (c == 't' && i_ + 4 <= n_ && std::memcmp(s_ + i_, "true", 4) == 0) {
            i_ += 4; JsonValue v; v.type = JsonValue::Bool; v.bval = true; return v;
        }
        if (c == 'f' && i_ + 5 <= n_ && std::memcmp(s_ + i_, "false", 5) == 0) {
            i_ += 5; JsonValue v; v.type = JsonValue::Bool; v.bval = false; return v;
        }
        if (c == 'n' && i_ + 4 <= n_ && std::memcmp(s_ + i_, "null", 4) == 0) {
            i_ += 4; JsonValue v; v.type = JsonValue::Null; return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON unexpected char: ") + c);
    }
};

inline JsonValue parse_json(const char* data, size_t len) {
    JsonParser p(data, len);
    return p.parse();
}

inline JsonValue parse_json_str(const std::string& s) {
    return parse_json(s.data(), s.size());
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// ============================================================================
// Zero-copy mmap Safetensors Reader (< 0.3s load for 2 GB Hy-MT3-1.8B-FP8!)
// ============================================================================
struct SafetensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

class SafetensorsMmap {
    int fd_ = -1;
    void* map_ = nullptr;
    size_t file_size_ = 0;
    std::unordered_map<std::string, SafetensorEntry> entries_;

public:
    SafetensorsMmap() = default;
    ~SafetensorsMmap() { close_file(); }
    SafetensorsMmap(const SafetensorsMmap&) = delete;
    SafetensorsMmap& operator=(const SafetensorsMmap&) = delete;

    void open_file(const std::string& path) {
        close_file();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open safetensors: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) { close_file(); throw std::runtime_error("fstat failed: " + path); }
        file_size_ = static_cast<size_t>(st.st_size);
        map_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ == MAP_FAILED) { map_ = nullptr; close_file(); throw std::runtime_error("mmap failed: " + path); }
        ::madvise(map_, file_size_, MADV_SEQUENTIAL);

        if (file_size_ < 8) throw std::runtime_error("Truncated safetensors: " + path);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, map_, 8);
        if (8 + hdr_len > file_size_) throw std::runtime_error("Bad safetensors header length");
        const uint8_t* base = static_cast<const uint8_t*>(map_) + 8 + hdr_len;
        JsonValue hdr = parse_json(static_cast<const char*>(map_) + 8, static_cast<size_t>(hdr_len));
        for (const auto& kv : hdr.oval) {
            if (kv.first == "__metadata__") continue;
            SafetensorEntry e;
            e.dtype = kv.second.at("dtype").sval;
            for (const auto& d : kv.second.at("shape").aval) e.shape.push_back(d.as_int());
            const auto& offs = kv.second.at("data_offsets").aval;
            size_t b0 = static_cast<size_t>(offs[0].as_int());
            size_t b1 = static_cast<size_t>(offs[1].as_int());
            e.data = base + b0;
            e.nbytes = b1 - b0;
            entries_.emplace(kv.first, std::move(e));
        }
    }

    const SafetensorEntry& require(const std::string& name) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) throw std::runtime_error("Missing tensor in safetensors: " + name);
        return it->second;
    }

    float get_scalar_f32(const std::string& name) const {
        const auto& e = require(name);
        if (e.dtype == "F32") {
            float v = 0.f; std::memcpy(&v, e.data, 4); return v;
        } else if (e.dtype == "BF16") {
            uint16_t b = 0; std::memcpy(&b, e.data, 2); return bf16_bits_to_f32(b);
        }
        throw std::runtime_error("Unsupported scalar dtype " + e.dtype + " for " + name);
    }

    void close_file() {
        entries_.clear();
        if (map_) { ::munmap(map_, file_size_); map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_size_ = 0;
    }
};

} // namespace hymt
