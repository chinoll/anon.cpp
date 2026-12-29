#include "anon/json.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

namespace anon {

namespace {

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
            else throw std::runtime_error("JSON invalid hex digit");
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
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            i_ + 6 <= n_ && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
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
        if (is_float) return JsonValue::make_double(std::strtod(tmp.c_str(), nullptr));
        return JsonValue::make_int(std::strtoll(tmp.c_str(), nullptr, 10));
    }

public:
    JsonParser(const char* s, size_t n) : s_(s), n_(n) {}

    JsonValue parse() {
        skip_ws();
        if (i_ >= n_) throw std::runtime_error("JSON unexpected EOF");
        char c = s_[i_];
        if (c == '"') return JsonValue::make_string(parse_string());
        if (c == '{') {
            ++i_;
            JsonValue v = JsonValue::make_object();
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
            JsonValue v = JsonValue::make_array();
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
            i_ += 4; return JsonValue::make_bool(true);
        }
        if (c == 'f' && i_ + 5 <= n_ && std::memcmp(s_ + i_, "false", 5) == 0) {
            i_ += 5; return JsonValue::make_bool(false);
        }
        if (c == 'n' && i_ + 4 <= n_ && std::memcmp(s_ + i_, "null", 4) == 0) {
            i_ += 4; return JsonValue::make_null();
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON unexpected char: ") + c);
    }
};

void dump_impl(const JsonValue& v, std::string& out) {
    switch (v.type) {
        case JsonValue::Null:
            out += "null";
            break;
        case JsonValue::Bool:
            out += v.bval ? "true" : "false";
            break;
        case JsonValue::Int: {
            char buf[32];
            int len = std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.ival));
            out.append(buf, static_cast<size_t>(len));
            break;
        }
        case JsonValue::Double: {
            if (!std::isfinite(v.dval)) {
                out += "null";
            } else {
                char buf[64];
                int len = std::snprintf(buf, sizeof(buf), "%.17g", v.dval);
                out.append(buf, static_cast<size_t>(len));
            }
            break;
        }
        case JsonValue::String:
            append_json_escaped(out, v.sval);
            break;
        case JsonValue::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.aval.size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_impl(v.aval[i], out);
            }
            out.push_back(']');
            break;
        case JsonValue::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& kv : v.oval) {
                if (!first) out.push_back(',');
                first = false;
                append_json_escaped(out, kv.first);
                out.push_back(':');
                dump_impl(kv.second, out);
            }
            out.push_back('}');
            break;
        }
    }
}

} // namespace

std::string JsonValue::dump() const {
    std::string out;
    out.reserve(128);
    dump_impl(*this, out);
    return out;
}

JsonValue parse_json(const char* data, size_t len) {
    JsonParser p(data, len);
    return p.parse();
}

JsonValue parse_json_str(const std::string& s) {
    return parse_json(s.data(), s.size());
}

JsonValue parse_json_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open JSON file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    return parse_json(content.data(), content.size());
}

void append_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    append_json_escaped(out, s);
    return out;
}

void sanitize_utf8_inplace(std::string& s) {
    std::string clean;
    clean.reserve(s.size());
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = p[i];
        if (c < 0x80u) {
            clean.push_back(static_cast<char>(c));
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n && (p[i + 1] & 0xC0u) == 0x80u && c >= 0xC2u) {
            clean.append(s.data() + i, 2);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n &&
                   (p[i + 1] & 0xC0u) == 0x80u && (p[i + 2] & 0xC0u) == 0x80u) {
            clean.append(s.data() + i, 3);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n &&
                   (p[i + 1] & 0xC0u) == 0x80u && (p[i + 2] & 0xC0u) == 0x80u &&
                   (p[i + 3] & 0xC0u) == 0x80u && c <= 0xF4u) {
            clean.append(s.data() + i, 4);
            i += 4;
        } else {
            // Replace malformed byte with UTF-8 U+FFFD
            clean += "\xEF\xBF\xBD";
            ++i;
        }
    }
    s.swap(clean);
}

} // namespace anon
