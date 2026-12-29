// Offline GPU-accelerated SM120 MXFP8 / NVFP4 weight quantizer & binary packer for MiniCPM-V-4.7-35B-A3B
// Modes (--mode):
//   mxfp8  : All 274 non-expert Vision/LM projections + lm_head in SM120 MXFP8 (VEC32_UE8M0, 838 TF QMMA)
//   hybrid : Vision + vit_merger + merger + FA + Shared MoE in SM120 NVFP4 (VEC16_UE4M3, 1676 TF QMMA),
//            GDN (gdn.in, gdn.o) + lm_head in SM120 MXFP8!
//   nvfp4  : All 274 non-expert Vision/LM projections in SM120 NVFP4, lm_head in MXFP8 (or --head-nvfp4)
// Optional --reuse-moe <weights_v2_or_v4.bin> copies the 40x256 K-tiled MoE expert tensors in ~3s!

#include "mc_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace mc;

namespace {

static void pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (r <= 0) throw std::runtime_error("pread failed");
        done += static_cast<size_t>(r);
    }
}

struct MappedSafetensor {
    int fd = -1;
    void* base = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;
    struct Entry {
        std::string dtype;
        std::vector<uint32_t> shape;
        size_t start = 0;
        size_t end = 0;
    };
    std::unordered_map<std::string, Entry> tensors;

    void open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open failed: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = static_cast<size_t>(st.st_size);
        base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        madvise(base, file_size, MADV_SEQUENTIAL);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        data_base = 8 + static_cast<size_t>(hlen);
        JsonParser jp(reinterpret_cast<const char*>(base) + 8, static_cast<size_t>(hlen));
        JsonValue root = jp.parse();
        for (const auto& kv : root.oval) {
            if (kv.first == "__metadata__") continue;
            Entry e;
            e.dtype = kv.second.at("dtype").sval;
            for (const auto& s : kv.second.at("shape").aval) e.shape.push_back((uint32_t)s.as_int());
            e.start = static_cast<size_t>(kv.second.at("data_offsets").aval[0].as_int());
            e.end   = static_cast<size_t>(kv.second.at("data_offsets").aval[1].as_int());
            tensors.emplace(kv.first, std::move(e));
        }
    }

    const uint8_t* ptr(const std::string& name, Entry* out_e = nullptr) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        if (out_e) *out_e = it->second;
        return reinterpret_cast<const uint8_t*>(base) + data_base + it->second.start;
    }

    ~MappedSafetensor() {
        if (base && base != MAP_FAILED) munmap(base, file_size);
        if (fd >= 0) ::close(fd);
    }
};

// ============================================================================
// CUDA kernels for SM120 MXFP8 (block-32 UE8M0, 128x4 swizzled) &
// SM120 NVFP4 (block-16 UE4M3, 128x4 swizzled + per-tensor FP32 global scale)
// ============================================================================
__global__ void k_tensor_amax(const __nv_bfloat16* __restrict__ w, size_t n, uint32_t* __restrict__ out_amax_u32) {
    float am = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        am = fmaxf(am, fabsf(__bfloat162float(w[i])));
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        am = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
        if (lane == 0) atomicMax(out_amax_u32, __float_as_uint(am));
    }
}

// Quantize BF16 [N, K] -> MXFP8 E4M3 [N, K] + 128x4 swizzled UE8M0 scales
__global__ void k_quant_mxfp8_swz(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf_swz,
    double* __restrict__ err_accum,
    int N, int K
) {
    int num_k_blks = K >> 5; // K / 32
    size_t total_blks = (size_t)N * num_k_blks;
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    int row = (int)(blk / num_k_blks);
    int kb  = (int)(blk - (size_t)row * num_k_blks);
    const __nv_bfloat16* s = src + (size_t)row * K + kb * 32;
    float vals[32];
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        vals[j] = __bfloat162float(s[j]);
        am = fmaxf(am, fabsf(vals[j]));
    }
    uint32_t exp_bits = 127;
    float sc = 1.0f, inv_sc = 1.0f;
    if (am > 1e-30f) {
        float req = am * (1.0f / 448.0f);
        uint32_t u = __float_as_uint(req);
        exp_bits = ((u + 0x7FFFFFu) >> 23) & 0xFFu;
        if (exp_bits < 1) exp_bits = 1;
        if (exp_bits > 253) exp_bits = 253;
        sc     = __uint_as_float(exp_bits << 23);
        inv_sc = __uint_as_float((254u - exp_bits) << 23);
    }
    dst_sf_swz[sf_offset_128x4(row, kb, num_k_blks)] = (uint8_t)exp_bits;

    __nv_fp8_e4m3* d = reinterpret_cast<__nv_fp8_e4m3*>(dst_fp8 + (size_t)row * K + kb * 32);
    double sq_err = 0.0, sq_ref = 0.0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        __nv_fp8_e4m3 q(vals[j] * inv_sc);
        d[j] = q;
        double e = vals[j] - (double)(float)q * (double)sc;
        sq_err += e * e;
        sq_ref += (double)vals[j] * (double)vals[j];
    }
    if (err_accum) {
        atomicAdd(&err_accum[0], sq_err);
        atomicAdd(&err_accum[1], sq_ref);
    }
}

// Quantize BF16 [N, K] -> NVFP4 E2M1 [N, K/2] + 128x4 swizzled UE4M3 scales (given global scale gs)
__global__ void k_quant_nvfp4_swz(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf_swz,
    double* __restrict__ err_accum,
    float gs,
    int N, int K
) {
    int num_k_blks = K >> 4; // K / 16
    size_t total_blks = (size_t)N * num_k_blks;
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    int row = (int)(blk / num_k_blks);
    int kb  = (int)(blk - (size_t)row * num_k_blks);
    const __nv_bfloat16* s = src + (size_t)row * K + kb * 16;
    float vals[16];
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        vals[j] = __bfloat162float(s[j]);
        am = fmaxf(am, fabsf(vals[j]));
    }
    uint8_t sf_raw = 0;
    float eff_sc = 0.0f, inv_eff = 0.0f;
    if (am > 1e-30f && gs > 1e-30f) {
        float s_ideal = am / (6.0f * gs);
        if (s_ideal > 448.0f) s_ideal = 448.0f;
        __nv_fp8_e4m3 sf8(s_ideal);
        sf_raw = sf8.__x;
        if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        eff_sc = (float)sf8 * gs;
        inv_eff = 1.0f / eff_sc;
    }
    dst_sf_swz[sf_offset_128x4(row, kb, num_k_blks)] = sf_raw;

    uint8_t* d = dst_fp4 + (size_t)row * (K >> 1) + kb * 8;
    double sq_err = 0.0, sq_ref = 0.0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_fp4x2_storage_t pk = __nv_cvt_float2_to_fp4x2(
            make_float2(vals[2*j] * inv_eff, vals[2*j+1] * inv_eff), __NV_E2M1, cudaRoundNearest);
        d[j] = pk;
        __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(pk, __NV_E2M1);
        half2 h2 = *reinterpret_cast<half2*>(&h2r);
        double d0 = (double)__half2float(__low2half(h2)) * eff_sc;
        double d1 = (double)__half2float(__high2half(h2)) * eff_sc;
        double e0 = vals[2*j] - d0, e1 = vals[2*j+1] - d1;
        sq_err += e0 * e0 + e1 * e1;
        sq_ref += (double)vals[2*j] * vals[2*j] + (double)vals[2*j+1] * vals[2*j+1];
    }
    if (err_accum) {
        atomicAdd(&err_accum[0], sq_err);
        atomicAdd(&err_accum[1], sq_ref);
    }
}

// Routed MoE expert quantizer + K-tiled permuter (unchanged from V3!)
__global__ void k_expert_amax(const __nv_bfloat16* __restrict__ w, int E, int row_stride, float* __restrict__ gscales) {
    int e = blockIdx.x;
    const __nv_bfloat16* base = w + (size_t)e * row_stride;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < row_stride; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(base[i])));
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (lane == 0) smem[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (lane == 0) gscales[e] = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
    }
}

__global__ void k_quant_nvfp4_e2m1(
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ gscales,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    int E, int N, int K
) {
    size_t num_blocks = (size_t)E * N * (K / 16);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;
    int e = (int)(idx / (N * (K / 16)));
    float gs = gscales[e];
    const __nv_bfloat16* src = w + idx * 16;
    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { vals[i] = __bfloat162float(src[i]); bmax = fmaxf(bmax, fabsf(vals[i])); }
    uint8_t sf_raw = 0;
    float inv_eff = 0.0f;
    if (bmax > 0.0f) {
        float s_ideal = fminf(bmax / (6.0f * gs), 448.0f);
        __nv_fp8_e4m3 sf8(s_ideal);
        sf_raw = sf8.__x; if (sf_raw == 0) sf_raw = 1;
        sf8.__x = sf_raw;
        inv_eff = 1.0f / ((float)sf8 * gs);
    }
    out_sf[idx] = sf_raw;
    uint8_t* dst = out_fp4 + idx * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = __nv_cvt_float2_to_fp4x2(
            make_float2(vals[2*i] * inv_eff, vals[2*i+1] * inv_eff), __NV_E2M1, cudaRoundNearest);
    }
}

__global__ void k_tile_gu_nvfp4(
    const uint8_t* __restrict__ src_fp4, const uint8_t* __restrict__ src_sf,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf, int E
) {
    size_t total = (size_t)E * 8 * 32 * 2 * 64;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r  = (int)(idx & 63); idx >>= 6;
    int gu = (int)(idx & 1);  idx >>= 1;
    int ki = (int)(idx & 31); idx >>= 5;
    int nb = (int)(idx & 7);  idx >>= 3;
    int e  = (int)idx;
    size_t src_row = (size_t)e * 1024 + (size_t)gu * 512 + nb * 64 + r;
    size_t dst_row = ((((size_t)e * 8 + nb) * 32 + ki) * 2 + gu) * 64 + r;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_fp4 + src_row * 1024 + ki * 32);
    uint4* d4       = reinterpret_cast<uint4*>(dst_fp4 + dst_row * 32);
    d4[0] = s4[0]; d4[1] = s4[1];
    *reinterpret_cast<uint32_t*>(dst_sf + dst_row * 4) =
        *reinterpret_cast<const uint32_t*>(src_sf + src_row * 128 + ki * 4);
}

__global__ void k_tile_dn_nvfp4(
    const uint8_t* __restrict__ src_fp4, const uint8_t* __restrict__ src_sf,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf, int E
) {
    size_t total = (size_t)E * 16 * 8 * 128;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r  = (int)(idx & 127); idx >>= 7;
    int ki = (int)(idx & 7);   idx >>= 3;
    int nb = (int)(idx & 15);  idx >>= 4;
    int e  = (int)idx;
    size_t src_row = (size_t)e * 2048 + nb * 128 + r;
    size_t dst_row = (((size_t)e * 16 + nb) * 8 + ki) * 128 + r;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_fp4 + src_row * 256 + ki * 32);
    uint4* d4       = reinterpret_cast<uint4*>(dst_fp4 + dst_row * 32);
    d4[0] = s4[0]; d4[1] = s4[1];
    *reinterpret_cast<uint32_t*>(dst_sf + dst_row * 4) =
        *reinterpret_cast<const uint32_t*>(src_sf + src_row * 32 + ki * 4);
}

class WeightWriter {
    std::string out_path_;
    int fd_ = -1;
    std::vector<TensorRecord> records_;
    uint64_t cur_offset_ = 0;
    static constexpr uint64_t kMaxRecords = 2560;
    static constexpr uint64_t kDataStart = align_up(sizeof(WeightFileHeader) + kMaxRecords * sizeof(TensorRecord), 4096);

    void pwrite_all(const void* buf, size_t nbytes, uint64_t off) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t w = ::pwrite(fd_, p + done, nbytes - done, static_cast<off_t>(off + done));
            if (w <= 0) throw std::runtime_error("pwrite failed");
            done += static_cast<size_t>(w);
        }
    }

public:
    explicit WeightWriter(const std::string& path) : out_path_(path) {
        fd_ = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd_ < 0) throw std::runtime_error("Cannot create output: " + path);
        cur_offset_ = kDataStart;
    }

    void write_tensor(const std::string& name, WeightDType dtype, const std::vector<uint32_t>& shape,
                      const void* data, size_t nbytes) {
        if (records_.size() >= kMaxRecords) throw std::runtime_error("Too many tensors");
        if (name.size() >= sizeof(TensorRecord::name)) throw std::runtime_error("Tensor name too long: " + name);
        cur_offset_ = align_up(cur_offset_, 256);
        TensorRecord rec{};
        std::strncpy(rec.name, name.c_str(), sizeof(rec.name) - 1);
        rec.dtype = static_cast<uint32_t>(dtype);
        rec.ndim = static_cast<uint32_t>(shape.size());
        for (size_t i = 0; i < shape.size() && i < 4; ++i) rec.shape[i] = shape[i];
        rec.offset = cur_offset_;
        rec.nbytes = nbytes;
        pwrite_all(data, nbytes, cur_offset_);
        cur_offset_ += nbytes;
        records_.push_back(rec);
    }

    void finalize() {
        WeightFileHeader hdr{};
        std::memcpy(hdr.magic, kWeightMagic, 8);
        hdr.version = kWeightVersion;
        hdr.num_tensors = static_cast<uint32_t>(records_.size());
        hdr.data_offset = kDataStart;
        pwrite_all(&hdr, sizeof(hdr), 0);
        pwrite_all(records_.data(), records_.size() * sizeof(TensorRecord), sizeof(hdr));
        fsync(fd_);
        ::close(fd_);
        fd_ = -1;
        std::cout << "Finalized " << out_path_ << " (v" << kWeightVersion << ") with " << records_.size()
                  << " tensors, total size = " << std::fixed << std::setprecision(3)
                  << (double)cur_offset_ / (1024.0 * 1024.0 * 1024.0) << " GiB\n";
    }

    ~WeightWriter() { if (fd_ >= 0) ::close(fd_); }
};

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string out_path;
    std::string mode      = "mxfp8"; // mxfp8 | hybrid | inv_hybrid | vis_gdn_mx | vis_mlp4 | nvfp4
    std::string reuse_moe = "";      // optional existing packed weights .bin to reuse MoE experts
    bool head_nvfp4       = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--model-dir") && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--reuse-moe" && i + 1 < argc) reuse_moe = argv[++i];
        else if (a == "--head-nvfp4") head_nvfp4 = true;
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " --model <hf_model_dir> --out <weights.bin> [--mode mxfp8|hybrid|inv_hybrid|vis_gdn_mx|vis_mlp4|nvfp4] [--head-nvfp4] [--reuse-moe <prev.bin>]\n";
            return 0;
        }
    }
    if (model_dir.empty() || out_path.empty()) {
        std::cerr << "Error: --model and --out are required.\n"
                  << "Usage: " << argv[0]
                  << " --model <hf_model_dir> --out <weights.bin> [--mode inv_hybrid] [--head-nvfp4]\n";
        return 2;
    }

    // Decide format per module group
    //   mxfp8      : all MXFP8
    //   hybrid     : vis/fa/sh NVFP4, gdn/head MXFP8
    //   inv_hybrid : vis/head MXFP8, fa/sh/gdn NVFP4 (high-precision Vision/OCR + fast NVFP4 LM!)
    //   vis_gdn_mx : vis/gdn/head MXFP8, fa/sh NVFP4
    //   vis_mlp4   : vis.qkv/o/merger MXFP8, vis.fc1/fc2 NVFP4 (65.4% ViT FLOPs!), fa/sh/gdn NVFP4!
    //   nvfp4      : all non-expert NVFP4, head MXFP8 (or --head-nvfp4)
    LinearFormat fmt_vis     = (mode == "mxfp8" || mode == "inv_hybrid" || mode == "vis_gdn_mx" || mode == "vis_mlp4") ? LF_MXFP8 : LF_NVFP4;
    LinearFormat fmt_vis_mlp = (mode == "vis_mlp4") ? LF_NVFP4 : fmt_vis;
    LinearFormat fmt_fa      = (mode == "mxfp8") ? LF_MXFP8 : LF_NVFP4;
    LinearFormat fmt_sh      = (mode == "mxfp8") ? LF_MXFP8 : LF_NVFP4;
    LinearFormat fmt_gdn     = (mode == "nvfp4" || mode == "inv_hybrid" || mode == "vis_mlp4") ? LF_NVFP4 : LF_MXFP8;
    LinearFormat fmt_head    = head_nvfp4 ? LF_NVFP4 : LF_MXFP8;

    std::cout << "[Pack v4] mode=" << mode
              << " | vis_attn=" << (fmt_vis == LF_NVFP4 ? "NVFP4" : "MXFP8")
              << " | vis_mlp=" << (fmt_vis_mlp == LF_NVFP4 ? "NVFP4" : "MXFP8")
              << " | fa=" << (fmt_fa == LF_NVFP4 ? "NVFP4" : "MXFP8")
              << " | sh=" << (fmt_sh == LF_NVFP4 ? "NVFP4" : "MXFP8")
              << " | gdn=" << (fmt_gdn == LF_NVFP4 ? "NVFP4" : "MXFP8")
              << " | head=" << (fmt_head == LF_NVFP4 ? "NVFP4" : "MXFP8") << "\n";

    auto t0 = std::chrono::steady_clock::now();
    JsonValue idx = parse_json_file(model_dir + "/model.safetensors.index.json");
    const auto& wmap = idx.at("weight_map").oval;

    std::unordered_map<std::string, std::unique_ptr<MappedSafetensor>> shards;
    auto get_tensor = [&](const std::string& name, MappedSafetensor::Entry* out_e = nullptr) -> const uint8_t* {
        auto it = wmap.find(name);
        if (it == wmap.end()) throw std::runtime_error("weight_map missing: " + name);
        const std::string& sf = it->second.sval;
        auto sit = shards.find(sf);
        if (sit == shards.end()) {
            auto m = std::make_unique<MappedSafetensor>();
            m->open(model_dir + "/" + sf);
            sit = shards.emplace(sf, std::move(m)).first;
        }
        return sit->second->ptr(name, out_e);
    };

    WeightWriter writer(out_path);

    auto copy_bf16 = [&](const std::string& src_name, const std::string& dst_name, int pad_len = 0) {
        MappedSafetensor::Entry e;
        const uint8_t* p = get_tensor(src_name, &e);
        if (e.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + src_name);
        if (pad_len > 0 && e.shape.size() == 1 && (int)e.shape[0] < pad_len) {
            std::vector<uint8_t> buf((size_t)pad_len * 2, 0);
            std::memcpy(buf.data(), p, e.end - e.start);
            writer.write_tensor(dst_name, WD_BF16, {(uint32_t)pad_len}, buf.data(), buf.size());
        } else {
            writer.write_tensor(dst_name, WD_BF16, e.shape, p, e.end - e.start);
        }
    };

    auto copy_bf16_as_fp32 = [&](const std::string& src_name, const std::string& dst_name) {
        MappedSafetensor::Entry e;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(get_tensor(src_name, &e));
        size_t n = (e.end - e.start) / 2;
        std::vector<float> f32(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(p[i]) << 16;
            std::memcpy(&f32[i], &u, 4);
        }
        writer.write_tensor(dst_name, WD_FP32, e.shape, f32.data(), n * sizeof(float));
    };

    auto concat_rows_bf16 = [&](const std::vector<std::string>& src_names, const std::string& dst_name) {
        size_t total_bytes = 0; uint32_t total_rows = 0;
        std::vector<uint32_t> tail_shape;
        std::vector<std::pair<const uint8_t*, size_t>> parts;
        for (const auto& s : src_names) {
            MappedSafetensor::Entry e;
            const uint8_t* p = get_tensor(s, &e);
            total_rows += e.shape[0];
            if (tail_shape.empty()) for (size_t d = 1; d < e.shape.size(); ++d) tail_shape.push_back(e.shape[d]);
            parts.push_back({p, e.end - e.start});
            total_bytes += e.end - e.start;
        }
        std::vector<uint8_t> buf(total_bytes);
        size_t off = 0;
        for (auto& pr : parts) { std::memcpy(buf.data() + off, pr.first, pr.second); off += pr.second; }
        std::vector<uint32_t> out_shape = {total_rows};
        out_shape.insert(out_shape.end(), tail_shape.begin(), tail_shape.end());
        writer.write_tensor(dst_name, WD_BF16, out_shape, buf.data(), total_bytes);
    };

    // Reusable GPU scratch sized for lm_head [248192, 2048] = 508M elements (~1.0 GiB BF16)
    constexpr size_t kMaxLinElems = (size_t)ModelSpec::L_VOCAB_PAD * 2048ull;
    __nv_bfloat16* d_src = nullptr;
    uint8_t* d_q  = nullptr;
    uint8_t* d_sf = nullptr;
    uint32_t* d_amax = nullptr;
    double* d_err = nullptr;
    size_t max_sf_bytes = sf_swizzled_bytes(ModelSpec::L_VOCAB_PAD, 2048, 16);
    MC_CUDA_CHECK(cudaMalloc(&d_src,  kMaxLinElems * 2));
    MC_CUDA_CHECK(cudaMalloc(&d_q,    kMaxLinElems));
    MC_CUDA_CHECK(cudaMalloc(&d_sf,   max_sf_bytes));
    MC_CUDA_CHECK(cudaMalloc(&d_amax, sizeof(uint32_t)));
    MC_CUDA_CHECK(cudaMalloc(&d_err,  2 * sizeof(double)));
    std::vector<uint8_t> h_q(kMaxLinElems);
    std::vector<uint8_t> h_sf(max_sf_bytes);

    double mx_sq_err = 0.0, mx_sq_ref = 0.0, fp4_sq_err = 0.0, fp4_sq_ref = 0.0;

    auto write_quant_linear_buf = [&](const std::string& dst_pfx, LinearFormat fmt,
                                      int N_orig, int K_orig, int N_pad, int K_pad,
                                      const void* bf16_data) {
        size_t nelems = (size_t)N_pad * K_pad;
        if (nelems > kMaxLinElems) throw std::runtime_error("Scratch too small for " + dst_pfx);
        if (N_pad == N_orig && K_pad == K_orig) {
            MC_CUDA_CHECK(cudaMemcpy(d_src, bf16_data, nelems * 2, cudaMemcpyHostToDevice));
        } else {
            // Pad rows/cols with 0.0 cleanly on host
            std::vector<uint16_t> padded(nelems, 0);
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(bf16_data);
            for (int r = 0; r < N_orig; ++r) {
                std::memcpy(padded.data() + (size_t)r * K_pad, sp + (size_t)r * K_orig, (size_t)K_orig * 2);
            }
            MC_CUDA_CHECK(cudaMemcpy(d_src, padded.data(), nelems * 2, cudaMemcpyHostToDevice));
        }
        MC_CUDA_CHECK(cudaMemset(d_err, 0, 2 * sizeof(double)));

        if (fmt == LF_MXFP8) {
            size_t sf_bytes = sf_swizzled_bytes(N_pad, K_pad, 32);
            MC_CUDA_CHECK(cudaMemset(d_sf, 127, sf_bytes)); // padding rows = 1.0 (never NaN!)
            size_t nblks = (size_t)N_pad * (K_pad / 32);
            k_quant_mxfp8_swz<<<(int)((nblks + 255) / 256), 256>>>(d_src, d_q, d_sf, d_err, N_pad, K_pad);
            MC_CUDA_CHECK(cudaDeviceSynchronize());
            MC_CUDA_CHECK(cudaMemcpy(h_q.data(),  d_q,  nelems,   cudaMemcpyDeviceToHost));
            MC_CUDA_CHECK(cudaMemcpy(h_sf.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost));
            writer.write_tensor(dst_pfx + "_q",  WD_MXFP8_E4M3, {(uint32_t)N_pad, (uint32_t)K_pad}, h_q.data(), nelems);
            writer.write_tensor(dst_pfx + "_sf", WD_UINT8,      {(uint32_t)sf_bytes}, h_sf.data(), sf_bytes);
            double herr[2]; MC_CUDA_CHECK(cudaMemcpy(herr, d_err, 16, cudaMemcpyDeviceToHost));
            mx_sq_err += herr[0]; mx_sq_ref += herr[1];
        } else {
            MC_CUDA_CHECK(cudaMemset(d_amax, 0, sizeof(uint32_t)));
            k_tensor_amax<<<(int)std::min<size_t>((nelems + 255) / 256, 4096), 256>>>(d_src, nelems, d_amax);
            uint32_t am_u = 0; MC_CUDA_CHECK(cudaMemcpy(&am_u, d_amax, 4, cudaMemcpyDeviceToHost));
            float amax = 0.0f; std::memcpy(&amax, &am_u, 4);
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;

            size_t sf_bytes = sf_swizzled_bytes(N_pad, K_pad, 16);
            MC_CUDA_CHECK(cudaMemset(d_sf, 0, sf_bytes)); // padding rows = 0.0 (never NaN!)
            size_t nblks = (size_t)N_pad * (K_pad / 16);
            k_quant_nvfp4_swz<<<(int)((nblks + 255) / 256), 256>>>(d_src, d_q, d_sf, d_err, gs, N_pad, K_pad);
            MC_CUDA_CHECK(cudaDeviceSynchronize());
            size_t q_bytes = nelems / 2;
            MC_CUDA_CHECK(cudaMemcpy(h_q.data(),  d_q,  q_bytes,  cudaMemcpyDeviceToHost));
            MC_CUDA_CHECK(cudaMemcpy(h_sf.data(), d_sf, sf_bytes, cudaMemcpyDeviceToHost));
            writer.write_tensor(dst_pfx + "_q",  WD_NVFP4_LT, {(uint32_t)N_pad, (uint32_t)(K_pad / 2)}, h_q.data(), q_bytes);
            writer.write_tensor(dst_pfx + "_sf", WD_UINT8,    {(uint32_t)sf_bytes}, h_sf.data(), sf_bytes);
            writer.write_tensor(dst_pfx + "_gs", WD_FP32,     {1u}, &gs, sizeof(float));
            double herr[2]; MC_CUDA_CHECK(cudaMemcpy(herr, d_err, 16, cudaMemcpyDeviceToHost));
            fp4_sq_err += herr[0]; fp4_sq_ref += herr[1];
        }
    };

    auto quant_linear = [&](const std::string& src_name, const std::string& dst_pfx, LinearFormat fmt,
                            int N_pad = 0, int K_pad = 0) {
        MappedSafetensor::Entry e;
        const uint8_t* p = get_tensor(src_name, &e);
        if (e.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + src_name);
        int N = (int)e.shape[0], K = (int)e.shape[1];
        write_quant_linear_buf(dst_pfx, fmt, N, K, N_pad ? N_pad : N, K_pad ? K_pad : K, p);
    };

    auto concat_quant_linear = [&](const std::vector<std::string>& src_names, const std::string& dst_pfx, LinearFormat fmt) {
        size_t total_bytes = 0; int total_rows = 0, K = 0;
        std::vector<std::pair<const uint8_t*, size_t>> parts;
        for (const auto& s : src_names) {
            MappedSafetensor::Entry e;
            const uint8_t* p = get_tensor(s, &e);
            total_rows += (int)e.shape[0];
            K = (int)e.shape[1];
            parts.push_back({p, e.end - e.start});
            total_bytes += e.end - e.start;
        }
        std::vector<uint8_t> buf(total_bytes);
        size_t off = 0;
        for (auto& pr : parts) { std::memcpy(buf.data() + off, pr.first, pr.second); off += pr.second; }
        write_quant_linear_buf(dst_pfx, fmt, total_rows, K, total_rows, K, buf.data());
    };

    // 1. Vision Tower + vit_merger + merger
    std::cout << "[1/4] Packing vision_tower + vit_merger + merger...\n";
    copy_bf16("model.vision_tower.embeddings.patch_embedding.weight", "vis.patch_w");
    copy_bf16("model.vision_tower.embeddings.patch_embedding.bias",   "vis.patch_b");
    copy_bf16("model.vision_tower.embeddings.position_embedding.weight", "vis.pos_w");
    for (int i = 0; i < ModelSpec::V_LAYERS; ++i) {
        std::string sp = "model.vision_tower.encoder.layers." + std::to_string(i) + ".";
        std::string dp = "vis.l" + std::to_string(i) + ".";
        copy_bf16(sp + "layer_norm1.weight", dp + "ln1_w");
        copy_bf16(sp + "layer_norm1.bias",   dp + "ln1_b");
        copy_bf16(sp + "layer_norm2.weight", dp + "ln2_w");
        copy_bf16(sp + "layer_norm2.bias",   dp + "ln2_b");
        concat_quant_linear({sp + "self_attn.q_proj.weight", sp + "self_attn.k_proj.weight", sp + "self_attn.v_proj.weight"}, dp + "qkv", fmt_vis);
        concat_rows_bf16({sp + "self_attn.q_proj.bias", sp + "self_attn.k_proj.bias", sp + "self_attn.v_proj.bias"}, dp + "qkv_b");
        quant_linear(sp + "self_attn.out_proj.weight", dp + "o", fmt_vis);
        copy_bf16(sp + "self_attn.out_proj.bias", dp + "o_b");
        // Pad Vision MLP 4304 -> 4352 (multiple of 128 for BOTH MXFP8 & NVFP4 QMMA!)
        quant_linear(sp + "mlp.fc1.weight", dp + "fc1", fmt_vis_mlp, ModelSpec::V_MLP_PAD, 1152);
        copy_bf16(sp + "mlp.fc1.bias",      dp + "fc1_b", ModelSpec::V_MLP_PAD);
        quant_linear(sp + "mlp.fc2.weight", dp + "fc2", fmt_vis_mlp, 1152, ModelSpec::V_MLP_PAD);
        copy_bf16(sp + "mlp.fc2.bias",      dp + "fc2_b");
    }
    {
        std::string sp = "model.vision_tower.vit_merger.";
        std::string dp = "vis.vm.";
        copy_bf16(sp + "layer_norm1.weight", dp + "ln1_w");
        copy_bf16(sp + "layer_norm1.bias",   dp + "ln1_b");
        concat_quant_linear({sp + "self_attn.q_proj.weight", sp + "self_attn.k_proj.weight", sp + "self_attn.v_proj.weight"}, dp + "qkv", fmt_vis);
        concat_rows_bf16({sp + "self_attn.q_proj.bias", sp + "self_attn.k_proj.bias", sp + "self_attn.v_proj.bias"}, dp + "qkv_b");
        quant_linear(sp + "self_attn.out_proj.weight", dp + "o", fmt_vis);
        copy_bf16(sp + "self_attn.out_proj.bias", dp + "o_b");
        copy_bf16(sp + "pre_norm.weight", dp + "pre_ln_w");
        copy_bf16(sp + "pre_norm.bias",   dp + "pre_ln_b");
        quant_linear(sp + "linear_1.weight", dp + "l1", fmt_vis);
        copy_bf16(sp + "linear_1.bias", dp + "l1_b");
        quant_linear(sp + "linear_2.weight", dp + "l2", fmt_vis);
        copy_bf16(sp + "linear_2.bias", dp + "l2_b");
    }
    copy_bf16("model.vision_tower.post_layernorm.weight", "vis.post_ln_w");
    copy_bf16("model.vision_tower.post_layernorm.bias",   "vis.post_ln_b");
    copy_bf16("model.merger.mlp.0.pre_norm.weight", "merger.pre_ln_w");
    copy_bf16("model.merger.mlp.0.pre_norm.bias",   "merger.pre_ln_b");
    quant_linear("model.merger.mlp.0.linear_1.weight", "merger.l1", fmt_vis);
    copy_bf16("model.merger.mlp.0.linear_1.bias",      "merger.l1_b");
    quant_linear("model.merger.mlp.0.linear_2.weight", "merger.l2", fmt_vis);
    copy_bf16("model.merger.mlp.0.linear_2.bias",      "merger.l2_b");

    // 2. Embeddings, final norm, and MXFP8/NVFP4 lm_head (padded 248144 -> 248192!)
    std::cout << "[2/4] Packing embed_tokens (BF16) + lm_head...\n";
    copy_bf16("model.language_model.embed_tokens.weight", "lm.embed_w");
    copy_bf16("model.language_model.norm.weight", "lm.norm_w");
    quant_linear("lm_head.weight", "lm.head", fmt_head, ModelSpec::L_VOCAB_PAD, 2048);

    // 3. Language model non-expert weights
    std::cout << "[3/4] Packing 40 LM layers non-expert weights...\n";
    for (int i = 0; i < ModelSpec::L_LAYERS; ++i) {
        std::string sp = "model.language_model.layers." + std::to_string(i) + ".";
        std::string dp = "l" + std::to_string(i) + ".";
        copy_bf16(sp + "input_layernorm.weight", dp + "ln1_w");
        copy_bf16(sp + "post_attention_layernorm.weight", dp + "ln2_w");
        if (ModelSpec::is_full_attn(i)) {
            concat_quant_linear({
                sp + "self_attn.q_proj.weight",
                sp + "self_attn.k_proj.weight",
                sp + "self_attn.v_proj.weight"
            }, dp + "fa.qkv", fmt_fa);
            copy_bf16(sp + "self_attn.q_norm.weight", dp + "fa.qn_w");
            copy_bf16(sp + "self_attn.k_norm.weight", dp + "fa.kn_w");
            quant_linear(sp + "self_attn.o_proj.weight", dp + "fa.o", fmt_fa);
        } else {
            concat_quant_linear({
                sp + "linear_attn.in_proj_qkv.weight",
                sp + "linear_attn.in_proj_z.weight",
                sp + "linear_attn.in_proj_b.weight",
                sp + "linear_attn.in_proj_a.weight"
            }, dp + "gdn.in", fmt_gdn);
            copy_bf16(sp + "linear_attn.conv1d.weight", dp + "gdn.conv_w");
            copy_bf16_as_fp32(sp + "linear_attn.A_log",   dp + "gdn.a_log");
            copy_bf16_as_fp32(sp + "linear_attn.dt_bias", dp + "gdn.dt_bias");
            copy_bf16(sp + "linear_attn.norm.weight", dp + "gdn.norm_w");
            quant_linear(sp + "linear_attn.out_proj.weight", dp + "gdn.o", fmt_gdn);
        }
        copy_bf16(sp + "mlp.gate.weight", dp + "moe.router_w");
        concat_quant_linear({
            sp + "mlp.shared_expert.gate_proj.weight",
            sp + "mlp.shared_expert.up_proj.weight"
        }, dp + "moe.sh_gu", fmt_sh);
        quant_linear(sp + "mlp.shared_expert.down_proj.weight", dp + "moe.sh_dn", fmt_sh);
        copy_bf16(sp + "mlp.shared_expert_gate.weight", dp + "moe.sh_gate_w");
    }

    if (mx_sq_ref > 0.0) {
        std::cout << "  Non-expert MXFP8 rel_L2_err = " << std::fixed << std::setprecision(3)
                  << std::sqrt(mx_sq_err / mx_sq_ref) * 100.0 << "%\n";
    }
    if (fp4_sq_ref > 0.0) {
        std::cout << "  Non-expert NVFP4 rel_L2_err = " << std::fixed << std::setprecision(3)
                  << std::sqrt(fp4_sq_err / fp4_sq_ref) * 100.0 << "%\n";
    }

    cudaFree(d_src); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_amax); cudaFree(d_err);
    h_q.clear(); h_q.shrink_to_fit(); h_sf.clear(); h_sf.shrink_to_fit();

    // 4. Routed MoE experts (either fast-copied from --reuse-moe or quantized fresh on GPU!)
    if (!reuse_moe.empty()) {
        std::cout << "[4/4] Fast-copying 40x256 K-tiled NVFP4 MoE experts from " << reuse_moe << "...\n";
        int rfd = ::open(reuse_moe.c_str(), O_RDONLY);
        if (rfd < 0) throw std::runtime_error("Cannot open reuse-moe file: " + reuse_moe);
        WeightFileHeader rhdr{};
        pread_all(rfd, &rhdr, sizeof(rhdr), 0);
        std::vector<TensorRecord> rrecs(rhdr.num_tensors);
        pread_all(rfd, rrecs.data(), rrecs.size() * sizeof(TensorRecord), sizeof(rhdr));
        std::unordered_map<std::string, TensorRecord> rmap;
        for (const auto& r : rrecs) rmap.emplace(r.name, r);
        std::vector<uint8_t> cbuf;
        auto copy_moe_t = [&](const std::string& name) {
            auto it = rmap.find(name);
            if (it == rmap.end()) throw std::runtime_error("reuse-moe missing: " + name);
            const auto& r = it->second;
            cbuf.resize(r.nbytes);
            pread_all(rfd, cbuf.data(), r.nbytes, r.offset);
            std::vector<uint32_t> sh(r.shape, r.shape + r.ndim);
            writer.write_tensor(name, (WeightDType)r.dtype, sh, cbuf.data(), r.nbytes);
        };
        for (int i = 0; i < ModelSpec::L_LAYERS; ++i) {
            std::string dp = "l" + std::to_string(i) + ".moe.";
            copy_moe_t(dp + "gu_fp4"); copy_moe_t(dp + "gu_sf"); copy_moe_t(dp + "gu_gs");
            copy_moe_t(dp + "dn_fp4"); copy_moe_t(dp + "dn_sf"); copy_moe_t(dp + "dn_gs");
        }
        ::close(rfd);
    } else {
        std::cout << "[4/4] Quantizing 40 layers x 256 MoE experts (32.21B params) -> Tiled NVFP4 on GPU...\n";
        constexpr size_t kMaxElems = 256ull * 1024ull * 2048ull;
        __nv_bfloat16* d_w = nullptr;
        uint8_t *d_fp4 = nullptr, *d_sfm = nullptr, *d_fp4_t = nullptr, *d_sf_t = nullptr;
        float* d_gs = nullptr;
        MC_CUDA_CHECK(cudaMalloc(&d_w, kMaxElems * 2));
        MC_CUDA_CHECK(cudaMalloc(&d_fp4, kMaxElems / 2));
        MC_CUDA_CHECK(cudaMalloc(&d_sfm, kMaxElems / 16));
        MC_CUDA_CHECK(cudaMalloc(&d_fp4_t, kMaxElems / 2));
        MC_CUDA_CHECK(cudaMalloc(&d_sf_t, kMaxElems / 16));
        MC_CUDA_CHECK(cudaMalloc(&d_gs, 256 * sizeof(float)));
        std::vector<uint8_t> h_fp4(kMaxElems / 2), h_sfm(kMaxElems / 16);
        std::vector<float> h_gs(256);

        auto quant_exp = [&](const std::string& src_name, const std::string& dst_pfx, bool is_gu) {
            MappedSafetensor::Entry e;
            const uint8_t* p = get_tensor(src_name, &e);
            int E = e.shape[0], N = e.shape[1], K = e.shape[2];
            size_t nelems = (size_t)E * N * K;
            MC_CUDA_CHECK(cudaMemcpy(d_w, p, nelems * 2, cudaMemcpyHostToDevice));
            k_expert_amax<<<E, 256>>>(d_w, E, N * K, d_gs);
            k_quant_nvfp4_e2m1<<<(int)(((nelems / 16) + 255) / 256), 256>>>(d_w, d_gs, d_fp4, d_sfm, E, N, K);
            if (is_gu) {
                size_t tr = (size_t)E * 8 * 32 * 2 * 64;
                k_tile_gu_nvfp4<<<(int)((tr + 255) / 256), 256>>>(d_fp4, d_sfm, d_fp4_t, d_sf_t, E);
            } else {
                size_t tr = (size_t)E * 16 * 8 * 128;
                k_tile_dn_nvfp4<<<(int)((tr + 255) / 256), 256>>>(d_fp4, d_sfm, d_fp4_t, d_sf_t, E);
            }
            MC_CUDA_CHECK(cudaDeviceSynchronize());
            MC_CUDA_CHECK(cudaMemcpy(h_fp4.data(), d_fp4_t, nelems / 2, cudaMemcpyDeviceToHost));
            MC_CUDA_CHECK(cudaMemcpy(h_sfm.data(), d_sf_t,  nelems / 16, cudaMemcpyDeviceToHost));
            MC_CUDA_CHECK(cudaMemcpy(h_gs.data(),  d_gs,    E * sizeof(float), cudaMemcpyDeviceToHost));
            writer.write_tensor(dst_pfx + "_fp4", WD_NVFP4_E2M1, {(uint32_t)E, (uint32_t)N, (uint32_t)(K / 2)}, h_fp4.data(), nelems / 2);
            writer.write_tensor(dst_pfx + "_sf",  WD_UINT8,      {(uint32_t)E, (uint32_t)N, (uint32_t)(K / 16)}, h_sfm.data(), nelems / 16);
            writer.write_tensor(dst_pfx + "_gs",  WD_FP32,       {(uint32_t)E}, h_gs.data(), E * sizeof(float));
        };
        for (int i = 0; i < ModelSpec::L_LAYERS; ++i) {
            std::string sp = "model.language_model.layers." + std::to_string(i) + ".mlp.experts.";
            std::string dp = "l" + std::to_string(i) + ".moe.";
            quant_exp(sp + "gate_up_proj", dp + "gu", true);
            quant_exp(sp + "down_proj",    dp + "dn", false);
        }
        cudaFree(d_w); cudaFree(d_fp4); cudaFree(d_sfm); cudaFree(d_fp4_t); cudaFree(d_sf_t); cudaFree(d_gs);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Elapsed: " << std::fixed << std::setprecision(1) << elapsed << "s\n";
    writer.finalize();
    return 0;
}
