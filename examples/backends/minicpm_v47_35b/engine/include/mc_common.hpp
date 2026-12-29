#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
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

namespace mc {

#define MC_CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        char _buf[512]; \
        std::snprintf(_buf, sizeof(_buf), "CUDA error %s (%d) at %s:%d", \
                      cudaGetErrorString(_err), (int)_err, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

#define MC_CUBLAS_CHECK(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        char _buf[256]; \
        std::snprintf(_buf, sizeof(_buf), "cuBLASLt error %d at %s:%d", \
                      (int)_st, __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

inline constexpr size_t align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

// ============================================================================
// Packed binary weight container format (weights_nvfp4.bin)
// ============================================================================
static constexpr char kWeightMagic[8] = {'M','C','P','M','V','4','7','\0'};
static constexpr uint32_t kWeightVersion = 4;

enum WeightDType : uint32_t {
    WD_BF16       = 0,
    WD_FP32       = 1,
    WD_FP8_E4M3   = 2,
    WD_NVFP4_E2M1 = 3,
    WD_UINT8      = 4,
    WD_MXFP8_E4M3 = 5,
    WD_NVFP4_LT   = 6,
};

enum LinearFormat : uint8_t {
    LF_MXFP8 = 0, // SM120 VEC32_UE8M0 (838 TFLOPS QMMA, block-32 E8M0 swizzled 128x4)
    LF_NVFP4 = 1, // SM120 VEC16_UE4M3 (1676 TFLOPS QMMA, block-16 UE4M3 swizzled 128x4 + FP32 gs)
};

// Fixed safe NVFP4 activation global scale: covers blk_amax in [0.0015, 336.0] with zero clipping & zero amax pass!
static constexpr float kNvfp4ActGs = 0.125f;

// Exact SM120 cuBLASLt / CUTLASS 128x4 swizzled scale factor offset (for both VEC32_UE8M0 & VEC16_UE4M3)
inline __host__ __device__ int64_t sf_offset_128x4(int row, int k_blk, int num_k_blks) {
    int num_k_tiles = (num_k_blks + 3) >> 2;
    int m_tile  = row >> 7;
    int k_tile  = k_blk >> 2;
    int outer_m = row & 31;
    int inner_m = (row & 127) >> 5;
    int inner_k = k_blk & 3;
    return (int64_t)m_tile * num_k_tiles * 512
         + (int64_t)k_tile * 512
         + outer_m * 16 + inner_m * 4 + inner_k;
}

inline constexpr size_t sf_swizzled_bytes(int rows, int K, int blk_sz) {
    return align_up((size_t)rows, 128) * align_up((size_t)(K / blk_sz), 4);
}

struct WeightFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint64_t data_offset;
    uint64_t reserved[5];
};
static_assert(sizeof(WeightFileHeader) == 64, "WeightFileHeader must be 64 bytes");

struct TensorRecord {
    char     name[96];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
};
static_assert(sizeof(TensorRecord) == 136, "TensorRecord must be 136 bytes");

// ============================================================================
// Model constants for MiniCPM-V-4.7-35B-A3B
// ============================================================================
struct ModelSpec {
    // Vision tower
    static constexpr int V_HIDDEN = 1152;
    static constexpr int V_HEADS  = 16;
    static constexpr int V_HDIM   = 72;
    static constexpr int V_MLP    = 4304;
    static constexpr int V_MLP_PAD = 4352; // padded to multiple of 128 for SM120 MXFP8 & NVFP4 QMMA!
    static constexpr int V_LAYERS = 27;
    static constexpr int V_INSERT_LAYER = 6;
    static constexpr int V_PATCH  = 14;
    static constexpr int V_POS_SIDE = 70; // 980 / 14
    static constexpr int V_POS_TOTAL = 4900;
    static constexpr int V_WIN_IN = 4608; // 4 * 1152
    static constexpr int V_WIN_MLP = 17216;
    static constexpr float V_LN_EPS = 1e-6f;

    // Language model (Qwen3.5-MoE text)
    static constexpr int L_HIDDEN = 2048;
    static constexpr int L_LAYERS = 40;
    static constexpr int L_GDN_LAYERS = 30;
    static constexpr int L_FULL_LAYERS = 10;
    static constexpr int L_VOCAB     = 248144;
    static constexpr int L_VOCAB_PAD = 248192; // align_up(248144, 128) for clean chunked 128x4 swizzled scales!
    static constexpr float L_RMS_EPS = 1e-6f;

    // Full attention (layers 3, 7, ..., 39)
    static constexpr int FA_Q_HEADS  = 16;
    static constexpr int FA_KV_HEADS = 2;
    static constexpr int FA_HDIM     = 256;
    static constexpr int FA_ROT_DIM  = 64;   // 256 * 0.25
    static constexpr int FA_HALF_ROT = 32;
    static constexpr float FA_ROPE_THETA = 10000000.0f;

    // Gated DeltaNet (linear attention, 30 layers)
    static constexpr int GDN_K_HEADS = 16;
    static constexpr int GDN_V_HEADS = 32;
    static constexpr int GDN_K_DIM   = 128;
    static constexpr int GDN_V_DIM   = 128;
    static constexpr int GDN_KEY_TOTAL = 2048;   // 16 * 128
    static constexpr int GDN_VAL_TOTAL = 4096;   // 32 * 128
    static constexpr int GDN_QKV_TOTAL = 8192;   // 2048 + 2048 + 4096
    static constexpr int GDN_IN_ALL    = 12352;  // 8192 + 4096 + 32 + 32
    static constexpr int GDN_CONV_K    = 4;

    // Sparse MoE
    static constexpr int MOE_EXPERTS = 256;
    static constexpr int MOE_TOPK    = 8;
    static constexpr int MOE_INTER   = 512;
    static constexpr int MOE_GU_DIM  = 1024;
    static constexpr int SHARED_INTER = 512;

    // Special tokens
    static constexpr int IMAGE_TOKEN_ID = 248056;
    static constexpr int VIDEO_TOKEN_ID = 248057;
    static constexpr int IMAGE_START_ID = 248078;
    static constexpr int IMAGE_END_ID   = 248079;
    static constexpr int SLICE_START_ID = 248088;
    static constexpr int SLICE_END_ID   = 248089;
    static constexpr int NEWLINE_ID     = 198;
    static constexpr int EOS_IM_END     = 248046;
    static constexpr int EOS_ENDOFTEXT  = 248044;

    static constexpr bool is_full_attn(int layer) { return (layer % 4) == 3; }
    static constexpr int full_attn_idx(int layer) { return layer / 4; }
    static constexpr int gdn_idx(int layer) { return layer - (layer / 4); }
};

enum class GdnStateMode : int {
    FP32           = 0,  // 60.00 MiB / seq (30 * 32 * 128 * 128 * 4 B)
    BF16           = 1,  // 30.00 MiB / seq
    FP16           = 2,  // 30.00 MiB / seq (10-bit mantissa!)
    FP8_COL        = 3,  // 15.23 MiB / seq (per-column d_k=128 FP16 scale + k16 uint4 FP8 E4M3)
    INT8_COL       = 4,  // 15.23 MiB / seq (per-column d_k=128 FP16 scale + k16 uint4 INT8)
    INT8_G16       = 5,  // 16.88 MiB / seq (per-16 group along d_k FP16 scale + k16 uint4 INT8)
    FP8_G16        = 6,  // 16.88 MiB / seq (per-16 group along d_k FP16 scale + k16 uint4 FP8 E4M3)
    INT4_G16       = 7,  //  9.38 MiB / seq (per-16 group along d_k FP16 scale + INT4)
    NVFP4_G16      = 8,  //  8.44 MiB / seq (SM120 E2M1 uint4 1xLDG.128 + FP8 E5M2 uint16 1xLDG.16, ZERO barrier!)
    HYBRID_FP8_NV4 = 9,  //  9.80 MiB / seq (GDN L0..2 & L27..29 FP8_COL + middle 24L NVFP4_G16!)
    NVFP4_G32      = 10, //  7.97 MiB / seq (SM120 E2M1 uint4 1xLDG.128 + FP8 E5M2 uint8 1xLDG.8, -50% scale traffic!)
    NVFP4_COL      = 11, //  7.62 MiB / seq (SM120 E2M1 uint4 + per-col-128 E5M2 uint8 = 4 KiB/layer, -75% scale!)
};

inline GdnStateMode gdn_layer_mode(GdnStateMode mode, int gdn_layer_idx) {
    if (mode == GdnStateMode::HYBRID_FP8_NV4) {
        return (gdn_layer_idx < 3 || gdn_layer_idx >= 27) ? GdnStateMode::FP8_COL : GdnStateMode::NVFP4_G16;
    }
    return mode;
}

inline const char* gdn_mode_name(GdnStateMode m) {
    switch (m) {
        case GdnStateMode::FP32:           return "fp32";
        case GdnStateMode::BF16:           return "bf16";
        case GdnStateMode::FP16:           return "fp16";
        case GdnStateMode::FP8_COL:        return "fp8_col";
        case GdnStateMode::INT8_COL:       return "int8_col";
        case GdnStateMode::INT8_G16:       return "int8_g16";
        case GdnStateMode::FP8_G16:        return "fp8_g16";
        case GdnStateMode::INT4_G16:       return "int4_g16";
        case GdnStateMode::NVFP4_G16:      return "nvfp4_g16";
        case GdnStateMode::HYBRID_FP8_NV4: return "hybrid_fp8_nv4";
        case GdnStateMode::NVFP4_G32:      return "nvfp4_g32";
        case GdnStateMode::NVFP4_COL:      return "nvfp4_col";
    }
    return "unknown";
}

inline GdnStateMode parse_gdn_mode(const std::string& s) {
    if (s == "fp32") return GdnStateMode::FP32;
    if (s == "bf16") return GdnStateMode::BF16;
    if (s == "fp16") return GdnStateMode::FP16;
    if (s == "fp8" || s == "fp8_col") return GdnStateMode::FP8_COL;
    if (s == "int8" || s == "int8_col") return GdnStateMode::INT8_COL;
    if (s == "int8_g16" || s == "int8_grp16") return GdnStateMode::INT8_G16;
    if (s == "fp8_g16" || s == "fp8_grp16") return GdnStateMode::FP8_G16;
    if (s == "int4" || s == "int4_g16" || s == "int4_grp16") return GdnStateMode::INT4_G16;
    if (s == "nvfp4" || s == "nvfp4_g16" || s == "fp4_g16") return GdnStateMode::NVFP4_G16;
    if (s == "nvfp4_g32" || s == "fp4_g32") return GdnStateMode::NVFP4_G32;
    if (s == "nvfp4_col" || s == "fp4_col") return GdnStateMode::NVFP4_COL;
    if (s == "hybrid" || s == "hybrid_fp8_nv4") return GdnStateMode::HYBRID_FP8_NV4;
    throw std::runtime_error("Unknown GDN state mode: " + s);
}

// Bytes per (seq, layer) for GDN recurrent state (32 heads x 128 x 128)
inline size_t gdn_state_bytes_per_seq_layer(GdnStateMode m) {
    constexpr size_t kElems = 32ull * 128ull * 128ull; // 524,288
    switch (m) {
        case GdnStateMode::FP32:      return kElems * 4;
        case GdnStateMode::BF16:      return kElems * 2;
        case GdnStateMode::FP16:      return kElems * 2;
        case GdnStateMode::FP8_COL:   return kElems * 1;
        case GdnStateMode::INT8_COL:  return kElems * 1;
        case GdnStateMode::INT8_G16:  return kElems * 1;
        case GdnStateMode::FP8_G16:   return kElems * 1;
        case GdnStateMode::INT4_G16:  return kElems / 2;
        case GdnStateMode::NVFP4_G16: return kElems / 2;
        case GdnStateMode::NVFP4_G32: return kElems / 2;
        case GdnStateMode::NVFP4_COL: return kElems / 2;
        case GdnStateMode::HYBRID_FP8_NV4: return kElems * 1; // call with gdn_layer_mode(m, gi) per layer!
    }
    return 0;
}

inline size_t gdn_scale_bytes_per_seq_layer(GdnStateMode m) {
    switch (m) {
        case GdnStateMode::FP32:
        case GdnStateMode::BF16:
        case GdnStateMode::FP16:      return 0;
        case GdnStateMode::FP8_COL:
        case GdnStateMode::INT8_COL:  return 32ull * 128ull * sizeof(__half);       // 8 KiB (-50% scale traffic!)
        case GdnStateMode::INT8_G16:
        case GdnStateMode::FP8_G16:
        case GdnStateMode::INT4_G16:  return 32ull * 8ull * 128ull * sizeof(__half); // 64 KiB
        case GdnStateMode::NVFP4_G16: return 32ull * 8ull * 128ull * sizeof(uint8_t); // 32 KiB (FP8 E5M2 -50%!)
        case GdnStateMode::NVFP4_G32: return 32ull * 4ull * 128ull * sizeof(uint8_t); // 16 KiB (block-32 E5M2 -75%!)
        case GdnStateMode::NVFP4_COL: return 32ull * 128ull * sizeof(uint8_t);        //  4 KiB (col-128 E5M2 -94%!)
        case GdnStateMode::HYBRID_FP8_NV4: return 32ull * 8ull * 128ull * sizeof(uint8_t);
    }
    return 0;
}

// ============================================================================
// Mid-Layer 4x Vision Token Pruning / Spatial Merging (V13)
// ============================================================================
enum class VisPruneMode : int {
    NONE   = 0,
    DROP2  = 1, // 2D checkerboard drop 50% (keep (r+c)%2 == 0)
    DROP4  = 2, // 2D 2x2 stride drop 75% (keep r%2==0 && c%2==0 -> aligns 16x)
    POOL2  = 3, // 2D 1x2 horizontal mean-pool 50% (8x)
    POOL4  = 4, // 2D 2x2 spatial mean-pool 75% (-> exact 16x alignment)
    FASTV2 = 5, // Dynamic FA-attn / hidden-norm Top-50% vision tokens (order-preserving)
    FASTV4 = 6, // Dynamic FA-attn / hidden-norm Top-25% vision tokens (order-preserving)
};

inline bool is_fastv_prune_mode(VisPruneMode m) {
    return m == VisPruneMode::FASTV2 || m == VisPruneMode::FASTV4;
}

inline const char* vis_prune_mode_name(VisPruneMode m) {
    switch (m) {
        case VisPruneMode::NONE:   return "none";
        case VisPruneMode::DROP2:  return "drop2";
        case VisPruneMode::DROP4:  return "drop4";
        case VisPruneMode::POOL2:  return "pool2";
        case VisPruneMode::POOL4:  return "pool4";
        case VisPruneMode::FASTV2: return "fastv2";
        case VisPruneMode::FASTV4: return "fastv4";
    }
    return "unknown";
}

inline VisPruneMode parse_vis_prune_mode(const std::string& s) {
    if (s == "none" || s == "off") return VisPruneMode::NONE;
    if (s == "drop2" || s == "half" || s == "drop_half") return VisPruneMode::DROP2;
    if (s == "drop4" || s == "16x" || s == "drop_16x") return VisPruneMode::DROP4;
    if (s == "pool2" || s == "merge2" || s == "8x") return VisPruneMode::POOL2;
    if (s == "pool4" || s == "merge4" || s == "pool16x") return VisPruneMode::POOL4;
    if (s == "fastv2" || s == "topk2") return VisPruneMode::FASTV2;
    if (s == "fastv4" || s == "topk4") return VisPruneMode::FASTV4;
    throw std::runtime_error("Unknown vis_prune_mode: " + s);
}

struct VisPruneOp {
    int32_t src[4]; // source token indices in [0, T_full)
    int32_t cnt;    // 1 (keep/drop/fastv), 2 (pool2), or 4 (pool4)
};

// ============================================================================
// Minimal zero-dependency JSON parser (same proven implementation as hy_mt_engine)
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
            while (i_ < n_) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (i_ >= n_ || s_[i_] != ':') throw std::runtime_error("JSON expected ':'");
                ++i_;
                v.oval.emplace(std::move(key), parse());
                skip_ws();
                if (i_ < n_ && s_[i_] == ',') { ++i_; continue; }
                if (i_ < n_ && s_[i_] == '}') { ++i_; return v; }
                throw std::runtime_error("JSON expected ',' or '}'");
            }
            throw std::runtime_error("JSON unterminated object");
        }
        if (c == '[') {
            ++i_;
            JsonValue v; v.type = JsonValue::Array;
            skip_ws();
            if (i_ < n_ && s_[i_] == ']') { ++i_; return v; }
            while (i_ < n_) {
                v.aval.push_back(parse());
                skip_ws();
                if (i_ < n_ && s_[i_] == ',') { ++i_; continue; }
                if (i_ < n_ && s_[i_] == ']') { ++i_; return v; }
                throw std::runtime_error("JSON expected ',' or ']'");
            }
            throw std::runtime_error("JSON unterminated array");
        }
        if (c == 't' && i_ + 4 <= n_ && std::memcmp(s_ + i_, "true", 4) == 0) {
            i_ += 4; JsonValue v; v.type = JsonValue::Bool; v.bval = true; return v;
        }
        if (c == 'f' && i_ + 5 <= n_ && std::memcmp(s_ + i_, "false", 5) == 0) {
            i_ += 5; JsonValue v; v.type = JsonValue::Bool; v.bval = false; return v;
        }
        if (c == 'n' && i_ + 4 <= n_ && std::memcmp(s_ + i_, "null", 4) == 0) {
            i_ += 4; return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON unexpected char: ") + c);
    }
};

inline JsonValue parse_json_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open JSON file: " + path);
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string buf(sz, '\0');
    ifs.read(buf.data(), sz);
    JsonParser p(buf.data(), buf.size());
    return p.parse();
}

} // namespace mc
