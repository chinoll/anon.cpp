#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace anon {

inline constexpr size_t align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// ============================================================================
// Unified Tensor Dtype Enum (covers Safetensors & Packed Quantized Containers)
// ============================================================================
enum class TensorDType : uint32_t {
    BF16        = 0,
    FP32        = 1,
    FP16        = 2,
    FP8_E4M3    = 3,
    FP8_E5M2    = 4,
    INT8        = 5,
    UINT8       = 6,
    INT32       = 7,
    INT64       = 8,
    NVFP4_E2M1  = 9,
    MXFP8_E4M3  = 10,
    NVFP4_LT    = 11,
    UNKNOWN     = 255,
};

TensorDType parse_safetensors_dtype(const std::string& s);
const char* dtype_name(TensorDType dt);

struct TensorMeta {
    std::string name;
    TensorDType dtype = TensorDType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t nbytes = 0;
};

// ============================================================================
// 1. Zero-Copy mmap Multi-Shard Safetensors Reader
//    - Opens either a single `.safetensors` file OR a HuggingFace directory
//      containing `model.safetensors` / `model.safetensors.index.json` / `*.safetensors`.
// ============================================================================
struct SafetensorView {
    TensorMeta meta;
    const uint8_t* data = nullptr; // Points directly into mmap'd file (valid while reader is open)
    int shard_idx = 0;
};

class SafetensorsReader {
public:
    SafetensorsReader() = default;
    ~SafetensorsReader();
    SafetensorsReader(const SafetensorsReader&) = delete;
    SafetensorsReader& operator=(const SafetensorsReader&) = delete;

    // Open single .safetensors file or model directory (auto-detects index.json / shards)
    void open(const std::string& path_or_dir);
    void close();

    bool contains(const std::string& name) const;
    const SafetensorView& require(const std::string& name) const;
    const SafetensorView* find(const std::string& name) const;

    float read_scalar_f32(const std::string& name) const;
    std::vector<std::string> tensor_names() const;
    size_t num_tensors() const { return entries_.size(); }
    size_t num_shards() const { return shards_.size(); }
    size_t total_tensor_bytes() const { return total_bytes_; }

private:
    struct MappedShard {
        int fd = -1;
        void* map = nullptr;
        size_t file_size = 0;
        std::string path;
    };

    void map_single_file(const std::string& file_path);

    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, SafetensorView> entries_;
    size_t total_bytes_ = 0;
};

// ============================================================================
// 2. Fast Packed Binary Weight Container (`.tbin` — 256B-aligned Arena Format)
//    Enables single-allocation GPU Arena loading with 64 MiB pinned streaming DMA.
// ============================================================================
static constexpr char kPackedMagic[8] = {'I','N','F','W','B','I','N','\0'};
static constexpr uint32_t kPackedVersion = 1;

struct PackedFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint64_t data_offset;
    uint64_t reserved[5];
};
static_assert(sizeof(PackedFileHeader) == 64, "PackedFileHeader must be 64 bytes");

struct PackedTensorRecord {
    char     name[128];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
};
static_assert(sizeof(PackedTensorRecord) == 184, "PackedTensorRecord must be 184 bytes");

// Writer utility to pack pre-quantized / pre-tiled model weights into `.tbin`
class PackedWeightWriter {
public:
    struct InputTensor {
        std::string name;
        TensorDType dtype = TensorDType::BF16;
        std::vector<int64_t> shape;
        const void* data = nullptr;
        size_t nbytes = 0;
    };

    void add_tensor(InputTensor t);
    void write_file(const std::string& path) const;

private:
    std::vector<InputTensor> tensors_;
};

// Reader utility: streams `.tbin` into either a contiguous Host buffer or GPU Arena via callback
class PackedWeightReader {
public:
    struct Entry {
        TensorMeta meta;
        uint64_t file_offset = 0;
        size_t arena_offset = 0;
    };

    PackedWeightReader() = default;
    ~PackedWeightReader();
    PackedWeightReader(const PackedWeightReader&) = delete;
    PackedWeightReader& operator=(const PackedWeightReader&) = delete;

    void open(const std::string& bin_path);
    void close();

    size_t total_arena_bytes() const { return total_arena_bytes_; }
    const std::vector<Entry>& entries() const { return entries_; }
    bool contains(const std::string& name) const;
    const Entry& require(const std::string& name) const;

    // Stream all tensors into a pre-allocated destination (Host or GPU) via chunk callback:
    // copy_fn(arena_dst_offset, host_chunk_ptr, chunk_nbytes).
    // Automatically captures tiny 4-byte FP32 scalars into `host_scalars_out` if provided!
    void stream_all(
        const std::function<void(size_t dst_off, const void* src_host, size_t nbytes)>& copy_fn,
        size_t chunk_bytes = 64ull * 1024 * 1024,
        std::unordered_map<std::string, float>* host_scalars_out = nullptr) const;

    // Direct single-tensor read into caller buffer
    void read_tensor(const std::string& name, void* dst) const;

private:
    int fd_ = -1;
    std::vector<Entry> entries_;
    std::unordered_map<std::string, size_t> name_to_idx_;
    size_t total_arena_bytes_ = 0;
};

// ============================================================================
// 3. Unified WeightStore Facade (passed into `IModelBackend::load_weights`)
//    Abstracts Safetensors directory/shards vs `.tbin` packed container cleanly.
// ============================================================================
class WeightStore {
public:
    enum class Kind { Empty, Safetensors, PackedBin };

    void open_safetensors(const std::string& path_or_dir);
    void open_packed(const std::string& bin_path);
    void open_auto(const std::string& model_dir, const std::string& optional_packed_path = "");
    void close();

    Kind kind() const { return kind_; }
    bool contains(const std::string& name) const;
    TensorMeta meta(const std::string& name) const;
    std::vector<std::string> tensor_names() const;

    // Direct access when backend wants zero-copy mmap or streaming GPU Arena load
    const SafetensorsReader& safetensors() const;
    const PackedWeightReader& packed() const;

    // Generic host-side read (works identically for BOTH Safetensors & PackedBin!)
    void read_into_host(const std::string& name, void* dst, size_t expected_bytes = 0) const;
    std::vector<uint8_t> read_bytes(const std::string& name) const;
    float read_scalar_f32(const std::string& name) const;

private:
    Kind kind_ = Kind::Empty;
    SafetensorsReader st_;
    PackedWeightReader bin_;
};

} // namespace anon
