#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace anon {

// ============================================================================
// Pure Abstract Tokenizer Interface (`ITokenizer`)
// Users or backend plugins can supply ANY tokenizer (SentencePiece, tiktoken,
// custom multimodal prompt builder, etc.) while `BpeTokenizer` serves as the
// zero-dependency default HuggingFace `tokenizer.json` implementation.
// ============================================================================
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    virtual bool is_loaded() const = 0;
    virtual int32_t vocab_size() const = 0;

    virtual std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const = 0;
    virtual std::vector<std::vector<int32_t>> encode_batch(
        const std::vector<std::string>& texts, int num_threads = 8,
        bool parse_special = true) const = 0;

    virtual std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const = 0;
    virtual std::string decode_token_raw(int32_t id, bool skip_special = true) const = 0;

    virtual int32_t token_to_id(const std::string& token) const = 0;
    virtual bool is_special_id(int32_t id) const = 0;
    virtual const std::vector<int32_t>& detected_eos_ids() const = 0;
};

// ============================================================================
// Optional Chat Message & Template Formatting Helpers (protocol-neutral)
// ============================================================================
struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<std::string> image_refs;
};

enum class ChatTemplateKind {
    ChatML,
    Llama3,
    Gemma,
    HunYuan,
    Plain,
};

struct ChatTemplateConfig {
    ChatTemplateKind kind = ChatTemplateKind::ChatML;
    std::string default_system_prompt;
    bool add_generation_prompt = true;
};

std::string format_chat_messages(
    const std::vector<ChatMessage>& messages,
    const ChatTemplateConfig& cfg = {});

ChatTemplateKind infer_chat_template_kind(const std::string& model_type,
                                          const std::vector<std::string>& special_tokens);

// ============================================================================
// Default HuggingFace `tokenizer.json` BPE Implementation (`BpeTokenizer`)
// - Supports BOTH ByteLevel BPE (Qwen / HunYuan / Llama3) AND SentencePiece
//   Metaspace (`▁`) + `<0xXX>` ByteFallback (Gemma 4 / Mistral)
// - Optional libpcre2-8 JIT via dlopen with pure-C++ fallback
// - Zero-malloc per-thread scratch for parallel batch encoding
// ============================================================================
class BpeTokenizer final : public ITokenizer {
public:
    BpeTokenizer();
    ~BpeTokenizer() override;
    BpeTokenizer(const BpeTokenizer&) = delete;
    BpeTokenizer& operator=(const BpeTokenizer&) = delete;

    struct ThreadScratch {
        std::vector<void*> pcre_match_data;
        std::vector<std::pair<const char*, size_t>> tmp_a;
        std::vector<std::pair<const char*, size_t>> tmp_b;
        const BpeTokenizer* owner = nullptr;
        ~ThreadScratch();
    };

    void load_from_file(const std::string& tokenizer_json_path);
    void load_from_dir(const std::string& model_dir);
    void init_thread_scratch(ThreadScratch& ts) const;

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const override;
    std::vector<int32_t> encode_fast(const std::string& text, ThreadScratch& ts,
                                     bool parse_special = true) const;
    std::vector<std::vector<int32_t>> encode_batch(
        const std::vector<std::string>& texts, int num_threads = 8,
        bool parse_special = true) const override;

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const override;
    std::string decode_token_raw(int32_t id, bool skip_special = true) const override;

    int32_t token_to_id(const std::string& token) const override;
    const std::string& id_to_token(int32_t id) const;
    bool is_special_id(int32_t id) const override;
    int32_t vocab_size() const override { return static_cast<int32_t>(id_to_token_.size()); }
    bool is_loaded() const override { return !id_to_token_.empty(); }

    const std::vector<int32_t>& detected_eos_ids() const override { return eos_ids_; }
    ChatTemplateKind detected_chat_template() const { return chat_template_; }

private:
    struct PcreImpl;
    PcreImpl* pcre_ = nullptr;

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_raw_bytes_; // Precomputed O(1) raw-byte decode table
    std::vector<uint8_t> is_special_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_sorted_;
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merge_ranks_;

    bool byte_level_ = true;
    bool metaspace_ = false;
    bool byte_fallback_ = false;
    std::string byte_to_utf8_[256];
    int32_t byte_to_id_[256];
    int32_t byte_fallback_id_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    std::vector<int32_t> eos_ids_;
    ChatTemplateKind chat_template_ = ChatTemplateKind::ChatML;

    void init_byte_level_tables();
    void encode_plain_segment(const char* data, size_t len,
                              std::vector<int32_t>& out, ThreadScratch* ts) const;
    void encode_piece_bpe(const char* data, size_t len, std::vector<int32_t>& out) const;
};

// ============================================================================
// Incremental UTF-8 Safe Streaming Detokenizer (works with ANY `ITokenizer`!)
// ============================================================================
class StreamingDetokenizer {
public:
    explicit StreamingDetokenizer(const ITokenizer* tok, bool skip_special = true)
        : tok_(tok), skip_special_(skip_special) {}

    std::string push(int32_t token_id);
    std::string flush();
    void reset() { pending_bytes_.clear(); }

private:
    const ITokenizer* tok_ = nullptr;
    bool skip_special_ = true;
    std::string pending_bytes_;
};

} // namespace anon
