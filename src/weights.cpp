#include "anon/weights.hpp"
#include "anon/json.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace anon {

namespace {

void pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (r <= 0) throw std::runtime_error("pread failed while reading packed weight file");
        done += static_cast<size_t>(r);
    }
}

void write_all(std::ofstream& ofs, const void* buf, size_t nbytes) {
    ofs.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(nbytes));
    if (!ofs) throw std::runtime_error("write failed while creating packed weight file");
}

} // namespace

TensorDType parse_safetensors_dtype(const std::string& s) {
    if (s == "BF16")     return TensorDType::BF16;
    if (s == "F32")      return TensorDType::FP32;
    if (s == "F16")      return TensorDType::FP16;
    if (s == "F8_E4M3")  return TensorDType::FP8_E4M3;
    if (s == "F8_E5M2")  return TensorDType::FP8_E5M2;
    if (s == "I8")       return TensorDType::INT8;
    if (s == "U8")       return TensorDType::UINT8;
    if (s == "I32")      return TensorDType::INT32;
    if (s == "I64")      return TensorDType::INT64;
    return TensorDType::UNKNOWN;
}

const char* dtype_name(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16:       return "BF16";
        case TensorDType::FP32:       return "FP32";
        case TensorDType::FP16:       return "FP16";
        case TensorDType::FP8_E4M3:   return "FP8_E4M3";
        case TensorDType::FP8_E5M2:   return "FP8_E5M2";
        case TensorDType::INT8:       return "INT8";
        case TensorDType::UINT8:      return "UINT8";
        case TensorDType::INT32:      return "INT32";
        case TensorDType::INT64:      return "INT64";
        case TensorDType::NVFP4_E2M1: return "NVFP4_E2M1";
        case TensorDType::MXFP8_E4M3: return "MXFP8_E4M3";
        case TensorDType::NVFP4_LT:   return "NVFP4_LT";
        default:                      return "UNKNOWN";
    }
}

// ============================================================================
// 1. Multi-Shard Zero-Copy mmap SafetensorsReader
// ============================================================================
SafetensorsReader::~SafetensorsReader() { close(); }

void SafetensorsReader::map_single_file(const std::string& file_path) {
    MappedShard sh;
    sh.path = file_path;
    sh.fd = ::open(file_path.c_str(), O_RDONLY);
    if (sh.fd < 0) throw std::runtime_error("Cannot open safetensors file: " + file_path);

    struct stat st{};
    if (::fstat(sh.fd, &st) != 0) {
        ::close(sh.fd);
        throw std::runtime_error("fstat failed: " + file_path);
    }
    sh.file_size = static_cast<size_t>(st.st_size);
    if (sh.file_size < 8) {
        ::close(sh.fd);
        throw std::runtime_error("Truncated safetensors file: " + file_path);
    }

    sh.map = ::mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (sh.map == MAP_FAILED) {
        ::close(sh.fd);
        throw std::runtime_error("mmap failed: " + file_path);
    }
    ::madvise(sh.map, sh.file_size, MADV_SEQUENTIAL);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, sh.map, 8);
    if (8 + hdr_len > sh.file_size) {
        ::munmap(sh.map, sh.file_size);
        ::close(sh.fd);
        throw std::runtime_error("Invalid safetensors header length in " + file_path);
    }

    int shard_idx = static_cast<int>(shards_.size());
    shards_.push_back(sh);

    const uint8_t* data_base = static_cast<const uint8_t*>(sh.map) + 8 + hdr_len;
    JsonValue hdr = parse_json(static_cast<const char*>(sh.map) + 8, static_cast<size_t>(hdr_len));
    for (const auto& kv : hdr.oval) {
        if (kv.first == "__metadata__") continue;
        SafetensorView view;
        view.meta.name = kv.first;
        view.meta.dtype = parse_safetensors_dtype(kv.second.at("dtype").sval);
        for (const auto& d : kv.second.at("shape").aval) {
            view.meta.shape.push_back(d.as_int());
        }
        const auto& offs = kv.second.at("data_offsets").aval;
        size_t b0 = static_cast<size_t>(offs[0].as_int());
        size_t b1 = static_cast<size_t>(offs[1].as_int());
        if (b1 < b0 || 8 + hdr_len + b1 > sh.file_size) {
            throw std::runtime_error("Out-of-bounds safetensors offset for tensor: " + kv.first);
        }
        view.meta.nbytes = b1 - b0;
        view.data = data_base + b0;
        view.shard_idx = shard_idx;
        total_bytes_ += view.meta.nbytes;
        entries_.emplace(kv.first, std::move(view));
    }
}

void SafetensorsReader::open(const std::string& path_or_dir) {
    close();
    fs::path p(path_or_dir);
    if (!fs::exists(p)) {
        throw std::runtime_error("Safetensors path does not exist: " + path_or_dir);
    }

    if (fs::is_regular_file(p)) {
        map_single_file(p.string());
        return;
    }

    // Directory mode:
    // 1) Check `model.safetensors.index.json` (standard sharded HuggingFace checkpoint)
    fs::path idx_path = p / "model.safetensors.index.json";
    if (fs::exists(idx_path)) {
        JsonValue idx = parse_json_file(idx_path.string());
        const auto& wmap = idx.at("weight_map");
        std::set<std::string> unique_shards;
        for (const auto& kv : wmap.oval) {
            unique_shards.insert(kv.second.sval);
        }
        for (const auto& fname : unique_shards) {
            map_single_file((p / fname).string());
        }
        return;
    }

    // 2) Single `model.safetensors`
    fs::path single = p / "model.safetensors";
    if (fs::exists(single)) {
        map_single_file(single.string());
        return;
    }

    // 3) Fallback: all `*.safetensors` sorted lexicographically
    std::vector<fs::path> found;
    for (const auto& de : fs::directory_iterator(p)) {
        if (de.is_regular_file() && de.path().extension() == ".safetensors") {
            found.push_back(de.path());
        }
    }
    std::sort(found.begin(), found.end());
    if (found.empty()) {
        throw std::runtime_error("No .safetensors files found in directory: " + path_or_dir);
    }
    for (const auto& f : found) map_single_file(f.string());
}

void SafetensorsReader::close() {
    entries_.clear();
    for (auto& sh : shards_) {
        if (sh.map) ::munmap(sh.map, sh.file_size);
        if (sh.fd >= 0) ::close(sh.fd);
    }
    shards_.clear();
    total_bytes_ = 0;
}

bool SafetensorsReader::contains(const std::string& name) const {
    return entries_.find(name) != entries_.end();
}

const SafetensorView& SafetensorsReader::require(const std::string& name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("Missing safetensor: " + name);
    return it->second;
}

const SafetensorView* SafetensorsReader::find(const std::string& name) const {
    auto it = entries_.find(name);
    return (it == entries_.end()) ? nullptr : &it->second;
}

float SafetensorsReader::read_scalar_f32(const std::string& name) const {
    const auto& v = require(name);
    if (v.meta.dtype == TensorDType::FP32 && v.meta.nbytes >= 4) {
        float x = 0.0f; std::memcpy(&x, v.data, 4); return x;
    }
    if (v.meta.dtype == TensorDType::BF16 && v.meta.nbytes >= 2) {
        uint16_t b = 0; std::memcpy(&b, v.data, 2); return bf16_bits_to_f32(b);
    }
    if (v.meta.dtype == TensorDType::FP16 && v.meta.nbytes >= 2) {
        uint16_t h = 0; std::memcpy(&h, v.data, 2); return fp16_bits_to_f32(h);
    }
    throw std::runtime_error("Unsupported scalar dtype for tensor: " + name);
}

std::vector<std::string> SafetensorsReader::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (const auto& kv : entries_) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    return names;
}

// ============================================================================
// 2. Fast Packed Binary Weight Container (`.tbin`) Writer & Reader
// ============================================================================
void PackedWeightWriter::add_tensor(InputTensor t) {
    if (t.name.size() >= sizeof(PackedTensorRecord::name)) {
        throw std::runtime_error("Packed tensor name too long (>=128 chars): " + t.name);
    }
    if (t.shape.size() > 4) {
        throw std::runtime_error("Packed tensor rank > 4 not supported: " + t.name);
    }
    tensors_.push_back(std::move(t));
}

void PackedWeightWriter::write_file(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot create packed weight file: " + path);

    const uint64_t hdr_and_table = sizeof(PackedFileHeader) + tensors_.size() * sizeof(PackedTensorRecord);
    const uint64_t data_offset = align_up(static_cast<size_t>(hdr_and_table), 256);

    PackedFileHeader hdr{};
    std::memcpy(hdr.magic, kPackedMagic, 8);
    hdr.version = kPackedVersion;
    hdr.num_tensors = static_cast<uint32_t>(tensors_.size());
    hdr.data_offset = data_offset;

    std::vector<PackedTensorRecord> recs(tensors_.size());
    uint64_t cur_off = data_offset;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        cur_off = align_up(static_cast<size_t>(cur_off), 256);
        PackedTensorRecord r{};
        std::strncpy(r.name, tensors_[i].name.c_str(), sizeof(r.name) - 1);
        r.dtype = static_cast<uint32_t>(tensors_[i].dtype);
        r.ndim  = static_cast<uint32_t>(tensors_[i].shape.size());
        for (size_t d = 0; d < tensors_[i].shape.size(); ++d) {
            r.shape[d] = static_cast<uint64_t>(tensors_[i].shape[d]);
        }
        r.offset = cur_off;
        r.nbytes = tensors_[i].nbytes;
        recs[i] = r;
        cur_off += r.nbytes;
    }

    write_all(ofs, &hdr, sizeof(hdr));
    if (!recs.empty()) write_all(ofs, recs.data(), recs.size() * sizeof(PackedTensorRecord));

    std::vector<uint8_t> pad(256, 0);
    uint64_t pos = hdr_and_table;
    if (data_offset > pos) {
        write_all(ofs, pad.data(), static_cast<size_t>(data_offset - pos));
        pos = data_offset;
    }

    for (size_t i = 0; i < tensors_.size(); ++i) {
        if (recs[i].offset > pos) {
            write_all(ofs, pad.data(), static_cast<size_t>(recs[i].offset - pos));
            pos = recs[i].offset;
        }
        if (tensors_[i].nbytes > 0) {
            write_all(ofs, tensors_[i].data, tensors_[i].nbytes);
            pos += tensors_[i].nbytes;
        }
    }
    ofs.flush();
}

PackedWeightReader::~PackedWeightReader() { close(); }

void PackedWeightReader::open(const std::string& bin_path) {
    close();
    fd_ = ::open(bin_path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Cannot open packed weights: " + bin_path);

    PackedFileHeader hdr{};
    pread_all(fd_, &hdr, sizeof(hdr), 0);
    if (std::memcmp(hdr.magic, kPackedMagic, 8) != 0 || hdr.version != kPackedVersion) {
        close();
        throw std::runtime_error("Invalid packed weight header: " + bin_path);
    }

    std::vector<PackedTensorRecord> recs(hdr.num_tensors);
    if (!recs.empty()) {
        pread_all(fd_, recs.data(), recs.size() * sizeof(PackedTensorRecord), sizeof(hdr));
    }

    entries_.reserve(recs.size());
    name_to_idx_.reserve(recs.size() * 2);
    size_t arena = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        arena = align_up(arena, 256);
        Entry e;
        e.meta.name = std::string(recs[i].name);
        e.meta.dtype = static_cast<TensorDType>(recs[i].dtype);
        for (uint32_t d = 0; d < recs[i].ndim && d < 4; ++d) {
            e.meta.shape.push_back(static_cast<int64_t>(recs[i].shape[d]));
        }
        e.meta.nbytes = static_cast<size_t>(recs[i].nbytes);
        e.file_offset = recs[i].offset;
        e.arena_offset = arena;
        arena += e.meta.nbytes;
        name_to_idx_.emplace(e.meta.name, i);
        entries_.push_back(std::move(e));
    }
    total_arena_bytes_ = arena;
}

void PackedWeightReader::close() {
    entries_.clear();
    name_to_idx_.clear();
    total_arena_bytes_ = 0;
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

bool PackedWeightReader::contains(const std::string& name) const {
    return name_to_idx_.find(name) != name_to_idx_.end();
}

const PackedWeightReader::Entry& PackedWeightReader::require(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) throw std::runtime_error("Missing packed weight: " + name);
    return entries_[it->second];
}

void PackedWeightReader::stream_all(
    const std::function<void(size_t dst_off, const void* src_host, size_t nbytes)>& copy_fn,
    size_t chunk_bytes,
    std::unordered_map<std::string, float>* host_scalars_out) const {
    if (fd_ < 0) throw std::runtime_error("PackedWeightReader is not open");
    if (chunk_bytes == 0) chunk_bytes = 64ull * 1024 * 1024;
    std::vector<uint8_t> stage(chunk_bytes);

    for (const auto& e : entries_) {
        size_t rem = e.meta.nbytes;
        uint64_t foff = e.file_offset;
        size_t goff = e.arena_offset;
        while (rem > 0) {
            size_t n = std::min(rem, chunk_bytes);
            pread_all(fd_, stage.data(), n, foff);
            if (host_scalars_out && e.meta.dtype == TensorDType::FP32 &&
                e.meta.nbytes == 4 && foff == e.file_offset) {
                float val = 1.0f;
                std::memcpy(&val, stage.data(), 4);
                (*host_scalars_out)[e.meta.name] = val;
            }
            copy_fn(goff, stage.data(), n);
            rem -= n;
            foff += n;
            goff += n;
        }
    }
}

void PackedWeightReader::read_tensor(const std::string& name, void* dst) const {
    const auto& e = require(name);
    if (e.meta.nbytes > 0) pread_all(fd_, dst, e.meta.nbytes, e.file_offset);
}

// ============================================================================
// 3. Unified WeightStore Facade
// ============================================================================
void WeightStore::open_safetensors(const std::string& path_or_dir) {
    close();
    st_.open(path_or_dir);
    kind_ = Kind::Safetensors;
}

void WeightStore::open_packed(const std::string& bin_path) {
    close();
    bin_.open(bin_path);
    kind_ = Kind::PackedBin;
}

void WeightStore::open_auto(const std::string& model_dir, const std::string& optional_packed_path) {
    if (!optional_packed_path.empty()) {
        open_packed(optional_packed_path);
        return;
    }
    if (!model_dir.empty() && fs::exists(model_dir)) {
        open_safetensors(model_dir);
    }
}

void WeightStore::close() {
    st_.close();
    bin_.close();
    kind_ = Kind::Empty;
}

bool WeightStore::contains(const std::string& name) const {
    if (kind_ == Kind::Safetensors) return st_.contains(name);
    if (kind_ == Kind::PackedBin) return bin_.contains(name);
    return false;
}

TensorMeta WeightStore::meta(const std::string& name) const {
    if (kind_ == Kind::Safetensors) return st_.require(name).meta;
    if (kind_ == Kind::PackedBin) return bin_.require(name).meta;
    throw std::runtime_error("WeightStore is empty");
}

std::vector<std::string> WeightStore::tensor_names() const {
    if (kind_ == Kind::Safetensors) return st_.tensor_names();
    if (kind_ == Kind::PackedBin) {
        std::vector<std::string> names;
        names.reserve(bin_.entries().size());
        for (const auto& e : bin_.entries()) names.push_back(e.meta.name);
        return names;
    }
    return {};
}

const SafetensorsReader& WeightStore::safetensors() const {
    if (kind_ != Kind::Safetensors) throw std::runtime_error("WeightStore is not backed by Safetensors");
    return st_;
}

const PackedWeightReader& WeightStore::packed() const {
    if (kind_ != Kind::PackedBin) throw std::runtime_error("WeightStore is not backed by PackedBin");
    return bin_;
}

void WeightStore::read_into_host(const std::string& name, void* dst, size_t expected_bytes) const {
    if (kind_ == Kind::Safetensors) {
        const auto& v = st_.require(name);
        if (expected_bytes && v.meta.nbytes != expected_bytes) {
            throw std::runtime_error("Byte size mismatch for tensor: " + name);
        }
        std::memcpy(dst, v.data, v.meta.nbytes);
        return;
    }
    if (kind_ == Kind::PackedBin) {
        const auto& e = bin_.require(name);
        if (expected_bytes && e.meta.nbytes != expected_bytes) {
            throw std::runtime_error("Byte size mismatch for tensor: " + name);
        }
        bin_.read_tensor(name, dst);
        return;
    }
    throw std::runtime_error("WeightStore is empty");
}

std::vector<uint8_t> WeightStore::read_bytes(const std::string& name) const {
    TensorMeta m = meta(name);
    std::vector<uint8_t> out(m.nbytes);
    if (m.nbytes > 0) read_into_host(name, out.data(), m.nbytes);
    return out;
}

float WeightStore::read_scalar_f32(const std::string& name) const {
    if (kind_ == Kind::Safetensors) return st_.read_scalar_f32(name);
    if (kind_ == Kind::PackedBin) {
        const auto& e = bin_.require(name);
        if (e.meta.dtype == TensorDType::FP32 && e.meta.nbytes >= 4) {
            float v = 0.0f; bin_.read_tensor(name, &v); return v;
        }
        if (e.meta.dtype == TensorDType::BF16 && e.meta.nbytes >= 2) {
            uint16_t b = 0; bin_.read_tensor(name, &b); return bf16_bits_to_f32(b);
        }
        if (e.meta.dtype == TensorDType::FP16 && e.meta.nbytes >= 2) {
            uint16_t h = 0; bin_.read_tensor(name, &h); return fp16_bits_to_f32(h);
        }
        throw std::runtime_error("Unsupported scalar dtype in PackedBin: " + name);
    }
    throw std::runtime_error("WeightStore is empty");
}

} // namespace anon
