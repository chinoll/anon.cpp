#include "anon/tokenizer.hpp"
#include "anon/json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace anon {

namespace {

constexpr uint32_t kPcre2Utf         = 0x00080000u;
constexpr uint32_t kPcre2Ucp         = 0x00020000u;
constexpr uint32_t kPcre2JitComplete = 0x00000001u;

using fn_compile_t   = void* (*)(const uint8_t*, size_t, uint32_t, int*, size_t*, void*);
using fn_jit_t       = int   (*)(void*, uint32_t);
using fn_mdata_new_t = void* (*)(const void*, void*);
using fn_mdata_del_t = void  (*)(void*);
using fn_code_del_t  = void  (*)(void*);
using fn_match_t     = int   (*)(const void*, const uint8_t*, size_t, size_t, uint32_t, void*, void*);
using fn_ovector_t   = size_t* (*)(void*);

inline uint32_t next_utf8_cp(const char* s, size_t len, size_t& i) {
    unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80u) { ++i; return c0; }
    if ((c0 & 0xE0u) == 0xC0u && i + 1 < len) {
        uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
        i += 2; return cp;
    }
    if ((c0 & 0xF0u) == 0xE0u && i + 2 < len) {
        uint32_t cp = ((c0 & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
        i += 3; return cp;
    }
    if ((c0 & 0xF8u) == 0xF0u && i + 3 < len) {
        uint32_t cp = ((c0 & 0x07u) << 18) |
                      ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
        i += 4; return cp;
    }
    ++i;
    return c0;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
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

void collect_regex_patterns(const JsonValue& pt, std::vector<std::string>& out_pats) {
    if (!pt.is_object()) return;
    std::string type = pt.get_string("type", "");
    if (type == "Sequence") {
        if (const auto* arr = pt.get("pretokenizers"); arr && arr->is_array()) {
            for (const auto& sub : arr->aval) collect_regex_patterns(sub, out_pats);
        }
    } else if (type == "Split") {
        if (const auto* pat = pt.get("pattern"); pat && pat->is_object()) {
            std::string rx = pat->get_string("Regex", "");
            if (!rx.empty()) out_pats.push_back(rx);
        }
    }
}

// Pure-C++ GPT/Tiktoken-like fallback splitter when libpcre2-8 is unavailable
void fallback_split_pieces(const char* data, size_t len,
                           std::vector<std::pair<const char*, size_t>>& out) {
    out.clear();
    size_t i = 0;
    while (i < len) {
        size_t start = i;
        unsigned char c = static_cast<unsigned char>(data[i]);
        if (c == '\r' || c == '\n') {
            while (i < len && (data[i] == '\r' || data[i] == '\n')) ++i;
            out.emplace_back(data + start, i - start);
        } else if (c == ' ' || c == '\t') {
            // Attach leading single space to following word/digits (GPT-2/Qwen style)
            if (i + 1 < len && data[i + 1] != ' ' && data[i + 1] != '\t' &&
                data[i + 1] != '\r' && data[i + 1] != '\n') {
                ++i;
                unsigned char nc = static_cast<unsigned char>(data[i]);
                if (std::isalpha(nc) || nc >= 0x80u) {
                    while (i < len && (std::isalpha(static_cast<unsigned char>(data[i])) ||
                                       static_cast<unsigned char>(data[i]) >= 0x80u)) ++i;
                } else if (std::isdigit(nc)) {
                    while (i < len && std::isdigit(static_cast<unsigned char>(data[i]))) ++i;
                } else {
                    ++i;
                }
            } else {
                while (i < len && (data[i] == ' ' || data[i] == '\t')) ++i;
            }
            out.emplace_back(data + start, i - start);
        } else if (std::isalpha(c) || c >= 0x80u) {
            while (i < len && (std::isalpha(static_cast<unsigned char>(data[i])) ||
                               static_cast<unsigned char>(data[i]) >= 0x80u)) ++i;
            out.emplace_back(data + start, i - start);
        } else if (std::isdigit(c)) {
            while (i < len && std::isdigit(static_cast<unsigned char>(data[i]))) ++i;
            out.emplace_back(data + start, i - start);
        } else {
            ++i;
            out.emplace_back(data + start, i - start);
        }
    }
}

} // namespace

// ============================================================================
// Chat Template Formatting
// ============================================================================
std::string format_chat_messages(const std::vector<ChatMessage>& messages,
                                 const ChatTemplateConfig& cfg) {
    std::string out;
    out.reserve(512);

    bool has_system = !messages.empty() && messages[0].role == "system";
    std::vector<ChatMessage> all;
    if (!has_system && !cfg.default_system_prompt.empty()) {
        all.push_back({"system", cfg.default_system_prompt, {}});
    }
    all.insert(all.end(), messages.begin(), messages.end());

    switch (cfg.kind) {
        case ChatTemplateKind::ChatML:
            for (const auto& m : all) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
            if (cfg.add_generation_prompt) out += "<|im_start|>assistant\n";
            break;

        case ChatTemplateKind::Llama3:
            out += "<|begin_of_text|>";
            for (const auto& m : all) {
                out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" +
                       m.content + "<|eot_id|>";
            }
            if (cfg.add_generation_prompt) {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            break;

        case ChatTemplateKind::Gemma:
            out += "<bos>";
            for (const auto& m : all) {
                std::string role = (m.role == "assistant") ? "model" : m.role;
                out += "<start_of_turn>" + role + "\n" + m.content + "<end_of_turn>\n";
            }
            if (cfg.add_generation_prompt) out += "<start_of_turn>model\n";
            break;

        case ChatTemplateKind::HunYuan:
            out += "<\xEF\xBD\x9Chy_begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
            for (const auto& m : all) {
                if (m.role == "system") {
                    out += m.content + "<\xEF\xBD\x9Chy_place\xE2\x96\x81holder\xE2\x96\x81no\xE2\x96\x81" "3\xEF\xBD\x9C>";
                } else if (m.role == "user") {
                    out += "<\xEF\xBD\x9Chy_User\xEF\xBD\x9C>" + m.content;
                } else if (m.role == "assistant") {
                    out += "<\xEF\xBD\x9Chy_Assistant\xEF\xBD\x9C>" + m.content +
                           "<\xEF\xBD\x9Chy_place\xE2\x96\x81holder\xE2\x96\x81no\xE2\x96\x81" "2\xEF\xBD\x9C>";
                }
            }
            if (cfg.add_generation_prompt) out += "<\xEF\xBD\x9Chy_Assistant\xEF\xBD\x9C>";
            break;

        case ChatTemplateKind::Plain:
            for (const auto& m : all) {
                out += m.content;
            }
            break;
    }
    return out;
}

ChatTemplateKind infer_chat_template_kind(const std::string& model_type,
                                          const std::vector<std::string>& special_tokens) {
    auto has_tok = [&](const std::string& t) {
        return std::find(special_tokens.begin(), special_tokens.end(), t) != special_tokens.end();
    };
    if (has_tok("<\xEF\xBD\x9Chy_User\xEF\xBD\x9C>") || has_tok("<|hy_User|>") ||
        model_type.find("hunyuan") != std::string::npos) {
        return ChatTemplateKind::HunYuan;
    }
    if (has_tok("<start_of_turn>") || model_type.find("gemma") != std::string::npos) {
        return ChatTemplateKind::Gemma;
    }
    if (has_tok("<|start_header_id|>")) {
        return ChatTemplateKind::Llama3;
    }
    if (has_tok("<|im_start|>")) {
        return ChatTemplateKind::ChatML;
    }
    return ChatTemplateKind::ChatML;
}

// ============================================================================
// PCRE2 Dynamic JIT Wrapper
// ============================================================================
struct BpeTokenizer::PcreImpl {
    void* dl = nullptr;
    fn_compile_t   compile   = nullptr;
    fn_jit_t       jit       = nullptr;
    fn_mdata_new_t mdata_new = nullptr;
    fn_mdata_del_t mdata_del = nullptr;
    fn_code_del_t  code_del  = nullptr;
    fn_match_t     match     = nullptr;
    fn_ovector_t   ovector   = nullptr;

    std::vector<void*> codes;

    bool init(const std::vector<std::string>& patterns) {
        if (patterns.empty()) return false;
        dl = ::dlopen("libpcre2-8.so.0", RTLD_LAZY);
        if (!dl) dl = ::dlopen("libpcre2-8.so", RTLD_LAZY);
        if (!dl) return false;

        compile   = reinterpret_cast<fn_compile_t>(::dlsym(dl, "pcre2_compile_8"));
        jit       = reinterpret_cast<fn_jit_t>(::dlsym(dl, "pcre2_jit_compile_8"));
        mdata_new = reinterpret_cast<fn_mdata_new_t>(::dlsym(dl, "pcre2_match_data_create_from_pattern_8"));
        mdata_del = reinterpret_cast<fn_mdata_del_t>(::dlsym(dl, "pcre2_match_data_free_8"));
        code_del  = reinterpret_cast<fn_code_del_t>(::dlsym(dl, "pcre2_code_free_8"));
        match     = reinterpret_cast<fn_match_t>(::dlsym(dl, "pcre2_match_8"));
        ovector   = reinterpret_cast<fn_ovector_t>(::dlsym(dl, "pcre2_get_ovector_pointer_8"));
        if (!compile || !mdata_new || !mdata_del || !code_del || !match || !ovector) return false;

        for (const auto& pat : patterns) {
            int errcode = 0;
            size_t erroff = 0;
            void* code = compile(reinterpret_cast<const uint8_t*>(pat.data()), pat.size(),
                                 kPcre2Utf | kPcre2Ucp, &errcode, &erroff, nullptr);
            if (!code) {
                destroy();
                return false;
            }
            if (jit) jit(code, kPcre2JitComplete);
            codes.push_back(code);
        }
        return !codes.empty();
    }

    void destroy() {
        if (code_del) {
            for (void* c : codes) {
                if (c) code_del(c);
            }
        }
        codes.clear();
        if (dl) { ::dlclose(dl); dl = nullptr; }
    }

    ~PcreImpl() { destroy(); }
};

BpeTokenizer::ThreadScratch::~ThreadScratch() {
    if (owner && owner->pcre_ && owner->pcre_->mdata_del) {
        for (void* md : pcre_match_data) {
            if (md) owner->pcre_->mdata_del(md);
        }
    }
    pcre_match_data.clear();
}

BpeTokenizer::BpeTokenizer() {
    init_byte_level_tables();
}

BpeTokenizer::~BpeTokenizer() {
    delete pcre_;
    pcre_ = nullptr;
}

void BpeTokenizer::init_byte_level_tables() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);

    std::vector<int> cs = bs;
    bool in_bs[256] = {};
    for (int b : bs) in_bs[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!in_bs[b]) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    cp_to_byte_.clear();
    for (size_t i = 0; i < bs.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(bs[i]);
        uint32_t cp = static_cast<uint32_t>(cs[i]);
        std::string u;
        append_utf8_cp(u, cp);
        byte_to_utf8_[b] = u;
        cp_to_byte_[cp] = b;
        byte_to_id_[b] = -1;
    }
}

void BpeTokenizer::init_thread_scratch(ThreadScratch& ts) const {
    if (ts.owner && ts.owner->pcre_ && ts.owner->pcre_->mdata_del) {
        for (void* md : ts.pcre_match_data) {
            if (md) ts.owner->pcre_->mdata_del(md);
        }
    }
    ts.pcre_match_data.clear();
    ts.owner = this;
    if (pcre_ && !pcre_->codes.empty()) {
        ts.pcre_match_data.resize(pcre_->codes.size(), nullptr);
        for (size_t i = 0; i < pcre_->codes.size(); ++i) {
            ts.pcre_match_data[i] = pcre_->mdata_new(pcre_->codes[i], nullptr);
        }
    }
}

void BpeTokenizer::load_from_file(const std::string& tokenizer_json_path) {
    JsonValue root = parse_json_file(tokenizer_json_path);

    vocab_.clear();
    id_to_token_.clear();
    is_special_.clear();
    special_tokens_sorted_.clear();
    merge_ranks_.clear();
    eos_ids_.clear();
    delete pcre_;
    pcre_ = nullptr;

    // 1. Load base vocab
    const auto& model = root.at("model");
    const auto& vobj = model.at("vocab");
    int32_t max_id = -1;
    for (const auto& kv : vobj.oval) {
        int32_t id = static_cast<int32_t>(kv.second.as_int());
        if (id > max_id) max_id = id;
    }

    // Include added_tokens in max_id scan
    std::vector<std::string> spec_names;
    if (const auto* added = root.get("added_tokens"); added && added->is_array()) {
        for (const auto& at : added->aval) {
            int32_t id = static_cast<int32_t>(at.get_int("id", -1));
            if (id > max_id) max_id = id;
        }
    }

    id_to_token_.assign(static_cast<size_t>(max_id + 1), "");
    is_special_.assign(static_cast<size_t>(max_id + 1), 0);
    vocab_.reserve(vobj.oval.size() * 2);

    for (const auto& kv : vobj.oval) {
        int32_t id = static_cast<int32_t>(kv.second.as_int());
        if (id >= 0 && id <= max_id) {
            id_to_token_[id] = kv.first;
            vocab_[kv.first] = id;
        }
    }

    // 2. Register added / special tokens
    if (const auto* added = root.get("added_tokens"); added && added->is_array()) {
        for (const auto& at : added->aval) {
            int32_t id = static_cast<int32_t>(at.get_int("id", -1));
            std::string content = at.get_string("content", "");
            bool special = at.get_bool("special", false);
            if (id >= 0 && id <= max_id && !content.empty()) {
                id_to_token_[id] = content;
                vocab_[content] = id;
                if (special) {
                    is_special_[id] = 1;
                    spec_names.push_back(content);
                }
                special_tokens_sorted_.emplace_back(content, id);
            }
        }
    }
    std::sort(special_tokens_sorted_.begin(), special_tokens_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // Detect common EOS special tokens
    for (const char* cand : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>",
                             "<|hy_place▁holder▁no▁2|>", "</s>"}) {
        int32_t id = token_to_id(cand);
        if (id >= 0) eos_ids_.push_back(id);
    }
    chat_template_ = infer_chat_template_kind("", spec_names);

    // 3. Detect ByteLevel vs Metaspace + ByteFallback (<0xXX>) from tokenizer.json metadata
    byte_level_ = true;
    metaspace_ = false;
    byte_fallback_ = model.get_bool("byte_fallback", false);
    if (const auto* norm = root.get("normalizer"); norm && norm->is_object()) {
        if (norm->get_string("type", "") == "Replace" &&
            norm->get_string("content", "") == "\xE2\x96\x81") {
            metaspace_ = true;
            byte_level_ = false;
        }
    }
    if (const auto* dec = root.get("decoder"); dec && dec->is_object()) {
        std::string dtype = dec->get_string("type", "");
        if (dtype == "ByteLevel") {
            byte_level_ = true;
            metaspace_ = false;
        } else if (dtype == "Metaspace") {
            byte_level_ = false;
            metaspace_ = true;
        } else if (dtype == "Sequence") {
            if (const auto* arr = dec->get("decoders"); arr && arr->is_array()) {
                for (const auto& d : arr->aval) {
                    std::string t = d.get_string("type", "");
                    if (t == "ByteFallback") { byte_fallback_ = true; byte_level_ = false; }
                    if (t == "Metaspace") { metaspace_ = true; byte_level_ = false; }
                    if (t == "Replace" && d.get_string("content", "") == " ") {
                        metaspace_ = true; byte_level_ = false;
                    }
                }
            }
        }
    }

    // Map ByteLevel bytes and SentencePiece <0xXX> fallback tokens -> token IDs
    for (int b = 0; b < 256; ++b) {
        auto it = vocab_.find(byte_to_utf8_[b]);
        byte_to_id_[b] = (it != vocab_.end()) ? it->second : -1;
        char hexbuf[8];
        std::snprintf(hexbuf, sizeof(hexbuf), "<0x%02X>", b);
        auto itf = vocab_.find(hexbuf);
        byte_fallback_id_[b] = (itf != vocab_.end()) ? itf->second : -1;
    }

    // 4. Load BPE merges (supports both `"a b"` string format and `["a", "b"]` pair array format!)
    if (const auto* merges = model.get("merges"); merges && merges->is_array()) {
        merge_ranks_.reserve(merges->aval.size() * 2);
        for (size_t rank = 0; rank < merges->aval.size(); ++rank) {
            std::string a, b;
            const auto& entry = merges->aval[rank];
            if (entry.is_string()) {
                size_t sp = entry.sval.find(' ');
                if (sp == std::string::npos) continue;
                a = entry.sval.substr(0, sp);
                b = entry.sval.substr(sp + 1);
            } else if (entry.is_array() && entry.aval.size() == 2) {
                a = entry.aval[0].sval;
                b = entry.aval[1].sval;
            } else {
                continue;
            }
            auto ia = vocab_.find(a);
            auto ib = vocab_.find(b);
            auto im = vocab_.find(a + b);
            if (ia != vocab_.end() && ib != vocab_.end() && im != vocab_.end()) {
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) |
                               static_cast<uint32_t>(ib->second);
                merge_ranks_.emplace(key, std::make_pair(static_cast<int32_t>(rank), im->second));
            }
        }
    }

    // 4.5 Precompute O(1) raw-byte decode table (eliminates per-token hash lookups in hot decode loops!)
    id_to_raw_bytes_.assign(id_to_token_.size(), "");
    for (size_t id = 0; id < id_to_token_.size(); ++id) {
        const std::string& tok = id_to_token_[id];
        if (tok.empty()) continue;
        if (is_special_[id]) {
            id_to_raw_bytes_[id] = tok;
            continue;
        }
        if (!byte_level_) {
            if (byte_fallback_ && tok.size() == 6 && tok[0] == '<' && tok[1] == '0' &&
                tok[2] == 'x' && tok[5] == '>') {
                auto hexv = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    return -1;
                };
                int hi = hexv(tok[3]), lo = hexv(tok[4]);
                if (hi >= 0 && lo >= 0) {
                    id_to_raw_bytes_[id].assign(1, static_cast<char>((hi << 4) | lo));
                    continue;
                }
            }
            if (metaspace_) {
                std::string out;
                out.reserve(tok.size());
                for (size_t i = 0; i < tok.size(); ) {
                    if (i + 2 < tok.size() &&
                        static_cast<unsigned char>(tok[i]) == 0xE2 &&
                        static_cast<unsigned char>(tok[i + 1]) == 0x96 &&
                        static_cast<unsigned char>(tok[i + 2]) == 0x81) {
                        out.push_back(' ');
                        i += 3;
                    } else {
                        out.push_back(tok[i++]);
                    }
                }
                id_to_raw_bytes_[id] = std::move(out);
            } else {
                id_to_raw_bytes_[id] = tok;
            }
        } else {
            std::string raw;
            raw.reserve(tok.size());
            size_t i = 0;
            while (i < tok.size()) {
                uint32_t cp = next_utf8_cp(tok.data(), tok.size(), i);
                auto it = cp_to_byte_.find(cp);
                if (it != cp_to_byte_.end()) {
                    raw.push_back(static_cast<char>(it->second));
                } else {
                    append_utf8_cp(raw, cp);
                }
            }
            id_to_raw_bytes_[id] = std::move(raw);
        }
    }

    // 5. Compile pre-tokenizer regexes via libpcre2-8 JIT (gracefully falls back if unavailable)
    std::vector<std::string> patterns;
    if (const auto* pt = root.get("pre_tokenizer")) {
        collect_regex_patterns(*pt, patterns);
    }
    if (!patterns.empty()) {
        auto* impl = new PcreImpl();
        if (impl->init(patterns)) {
            pcre_ = impl;
        } else {
            delete impl;
        }
    }
}

void BpeTokenizer::load_from_dir(const std::string& model_dir) {
    fs::path p = fs::path(model_dir) / "tokenizer.json";
    if (!fs::exists(p)) {
        throw std::runtime_error("tokenizer.json not found in " + model_dir);
    }
    load_from_file(p.string());
}

void BpeTokenizer::encode_piece_bpe(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;

    // Fast path: whole mapped piece is already in vocab
    std::string mapped;
    mapped.reserve(len * 2);
    if (byte_level_) {
        for (size_t i = 0; i < len; ++i) {
            mapped += byte_to_utf8_[static_cast<unsigned char>(data[i])];
        }
    } else if (metaspace_) {
        for (size_t i = 0; i < len; ++i) {
            if (data[i] == ' ') mapped += "\xE2\x96\x81";
            else mapped.push_back(data[i]);
        }
    } else {
        mapped.assign(data, len);
    }
    if (auto it = vocab_.find(mapped); it != vocab_.end()) {
        out.push_back(it->second);
        return;
    }

    // Initialize initial symbol sequence (ByteLevel bytes or UTF-8 chars with <0xXX> byte fallback)
    std::vector<int32_t> syms;
    syms.reserve(len);
    if (byte_level_) {
        for (size_t i = 0; i < len; ++i) {
            int32_t id = byte_to_id_[static_cast<unsigned char>(data[i])];
            if (id >= 0) syms.push_back(id);
        }
    } else {
        size_t i = 0;
        while (i < mapped.size()) {
            size_t prev = i;
            next_utf8_cp(mapped.data(), mapped.size(), i);
            std::string ch(mapped.data() + prev, i - prev);
            auto it = vocab_.find(ch);
            if (it != vocab_.end()) {
                syms.push_back(it->second);
            } else if (byte_fallback_) {
                for (size_t k = prev; k < i; ++k) {
                    int32_t fid = byte_fallback_id_[static_cast<unsigned char>(mapped[k])];
                    if (fid >= 0) syms.push_back(fid);
                }
            }
        }
    }
    if (syms.size() <= 1) {
        out.insert(out.end(), syms.begin(), syms.end());
        return;
    }

    // Standard greedy lowest-rank BPE merge loop
    while (syms.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        int32_t best_merged = -1;
        size_t best_pos = 0;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                           static_cast<uint32_t>(syms[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best_merged = it->second.second;
                best_pos = i;
            }
        }
        if (best_merged < 0) break;

        // Merge all non-overlapping occurrences of the winning pair
        int32_t a = syms[best_pos], b = syms[best_pos + 1];
        size_t w = 0;
        for (size_t r = 0; r < syms.size(); ) {
            if (r + 1 < syms.size() && syms[r] == a && syms[r + 1] == b) {
                syms[w++] = best_merged;
                r += 2;
            } else {
                syms[w++] = syms[r++];
            }
        }
        syms.resize(w);
    }

    out.insert(out.end(), syms.begin(), syms.end());
}

void BpeTokenizer::encode_plain_segment(const char* data, size_t len,
                                        std::vector<int32_t>& out, ThreadScratch* ts) const {
    if (len == 0) return;

    std::vector<std::pair<const char*, size_t>> local_a, local_b;
    auto& cur = ts ? ts->tmp_a : local_a;
    auto& nxt = ts ? ts->tmp_b : local_b;
    cur.clear();
    cur.emplace_back(data, len);

    if (pcre_ && !pcre_->codes.empty()) {
        for (size_t pi = 0; pi < pcre_->codes.size(); ++pi) {
            void* md = (ts && pi < ts->pcre_match_data.size())
                           ? ts->pcre_match_data[pi]
                           : pcre_->mdata_new(pcre_->codes[pi], nullptr);
            nxt.clear();
            for (const auto& seg : cur) {
                size_t pos = 0;
                while (pos < seg.second) {
                    int rc = pcre_->match(pcre_->codes[pi],
                                          reinterpret_cast<const uint8_t*>(seg.first),
                                          seg.second, pos, 0, md, nullptr);
                    if (rc < 0) {
                        nxt.emplace_back(seg.first + pos, seg.second - pos);
                        break;
                    }
                    size_t* ov = pcre_->ovector(md);
                    size_t m0 = ov[0], m1 = ov[1];
                    if (m0 > pos) nxt.emplace_back(seg.first + pos, m0 - pos);
                    if (m1 > m0) {
                        nxt.emplace_back(seg.first + m0, m1 - m0);
                        pos = m1;
                    } else {
                        nxt.emplace_back(seg.first + pos, 1);
                        ++pos;
                    }
                }
            }
            if (!(ts && pi < ts->pcre_match_data.size())) pcre_->mdata_del(md);
            cur.swap(nxt);
        }
    } else if (byte_level_) {
        fallback_split_pieces(data, len, cur);
    } // Metaspace/SentencePiece models run BPE directly over the whole segment (or pre-normalized pieces)

    for (const auto& piece : cur) {
        encode_piece_bpe(piece.first, piece.second, out);
    }
}

std::vector<int32_t> BpeTokenizer::encode_fast(const std::string& text, ThreadScratch& ts,
                                               bool parse_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    if (text.empty()) return out;

    if (!parse_special || special_tokens_sorted_.empty()) {
        encode_plain_segment(text.data(), text.size(), out, &ts);
        return out;
    }

    const char* s = text.data();
    const size_t n = text.size();
    size_t seg_start = 0;
    size_t i = 0;
    while (i < n) {
        bool matched = false;
        for (const auto& sp : special_tokens_sorted_) {
            const size_t slen = sp.first.size();
            if (i + slen <= n && std::memcmp(s + i, sp.first.data(), slen) == 0) {
                if (i > seg_start) {
                    encode_plain_segment(s + seg_start, i - seg_start, out, &ts);
                }
                out.push_back(sp.second);
                i += slen;
                seg_start = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    if (seg_start < n) {
        encode_plain_segment(s + seg_start, n - seg_start, out, &ts);
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool parse_special) const {
    ThreadScratch ts;
    init_thread_scratch(ts);
    return encode_fast(text, ts, parse_special);
}

std::vector<std::vector<int32_t>> BpeTokenizer::encode_batch(
    const std::vector<std::string>& texts, int num_threads, bool parse_special) const {
    const size_t N = texts.size();
    std::vector<std::vector<int32_t>> results(N);
    if (N == 0) return results;

    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(N)));
    if (nt == 1) {
        ThreadScratch ts;
        init_thread_scratch(ts);
        for (size_t i = 0; i < N; ++i) results[i] = encode_fast(texts[i], ts, parse_special);
        return results;
    }

    std::atomic<size_t> cursor{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            ThreadScratch ts;
            init_thread_scratch(ts);
            while (true) {
                size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= N) break;
                results[idx] = encode_fast(texts[idx], ts, parse_special);
            }
        });
    }
    for (auto& th : pool) th.join();
    return results;
}

std::string BpeTokenizer::decode_token_raw(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) return "";
    if (skip_special && is_special_[id]) return "";
    return id_to_raw_bytes_[id];
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string raw;
    raw.reserve(ids.size() * 4);
    for (int32_t id : ids) raw += decode_token_raw(id, skip_special);
    sanitize_utf8_inplace(raw);
    return raw;
}

int32_t BpeTokenizer::token_to_id(const std::string& token) const {
    auto it = vocab_.find(token);
    return (it == vocab_.end()) ? -1 : it->second;
}

const std::string& BpeTokenizer::id_to_token(int32_t id) const {
    static const std::string kEmpty;
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return kEmpty;
    return id_to_token_[id];
}

bool BpeTokenizer::is_special_id(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
    return is_special_[id] != 0;
}

// ============================================================================
// Streaming UTF-8 Safe Incremental Detokenizer
// ============================================================================
std::string StreamingDetokenizer::push(int32_t token_id) {
    if (!tok_) return "";
    std::string piece = tok_->decode_token_raw(token_id, skip_special_);
    if (piece.empty()) return "";

    if (pending_bytes_.empty()) {
        bool all_ascii = true;
        for (unsigned char c : piece) {
            if (c >= 0x80u) { all_ascii = false; break; }
        }
        if (all_ascii) return piece;
    }

    pending_bytes_ += piece;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(pending_bytes_.data());
    const size_t n = pending_bytes_.size();
    size_t i = 0;
    size_t valid_end = 0;
    bool all_valid_utf8 = true;
    while (i < n) {
        unsigned char c = p[i];
        size_t need = 1;
        if (c < 0x80u) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else {
            all_valid_utf8 = false;
            ++i;
            valid_end = i;
            continue;
        }
        if (i + need > n) break;
        for (size_t k = 1; k < need; ++k) {
            if ((p[i + k] & 0xC0u) != 0x80u) all_valid_utf8 = false;
        }
        i += need;
        valid_end = i;
    }

    if (valid_end == 0) return "";
    std::string delta;
    if (valid_end == n) {
        delta = std::move(pending_bytes_);
        pending_bytes_.clear();
    } else {
        delta.assign(pending_bytes_.data(), valid_end);
        pending_bytes_.erase(0, valid_end);
    }
    if (!all_valid_utf8) sanitize_utf8_inplace(delta);
    return delta;
}

std::string StreamingDetokenizer::flush() {
    if (pending_bytes_.empty()) return "";
    std::string out = std::move(pending_bytes_);
    pending_bytes_.clear();
    sanitize_utf8_inplace(out);
    return out;
}

} // namespace anon
