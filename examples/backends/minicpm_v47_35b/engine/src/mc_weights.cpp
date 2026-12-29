#include "mc_weights.hpp"

#include <chrono>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>

namespace mc {

static void pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (r <= 0) throw std::runtime_error("pread failed");
        done += static_cast<size_t>(r);
    }
}

void ModelWeights::load(const std::string& bin_path) {
    destroy();
    auto t0 = std::chrono::steady_clock::now();

    int fd = ::open(bin_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open packed weights: " + bin_path);

    WeightFileHeader hdr{};
    pread_all(fd, &hdr, sizeof(hdr), 0);
    if (std::memcmp(hdr.magic, kWeightMagic, 8) != 0 || hdr.version != kWeightVersion) {
        ::close(fd);
        throw std::runtime_error("Invalid packed weight header (expected v4): " + bin_path);
    }

    std::vector<TensorRecord> recs(hdr.num_tensors);
    pread_all(fd, recs.data(), recs.size() * sizeof(TensorRecord), sizeof(hdr));

    // Compute single 256-byte aligned GPU arena size
    size_t arena_bytes = 0;
    std::vector<size_t> gpu_offsets(recs.size());
    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(recs.size() * 2);
    for (size_t i = 0; i < recs.size(); ++i) {
        arena_bytes = align_up(arena_bytes, 256);
        gpu_offsets[i] = arena_bytes;
        arena_bytes += recs[i].nbytes;
        name_to_idx.emplace(recs[i].name, i);
    }

    MC_CUDA_CHECK(cudaMalloc(&d_arena_, arena_bytes));
    total_gpu_bytes = arena_bytes;

    // Stream file -> pinned host staging buffer (64 MiB) -> GPU arena
    // Also cache tiny scalar FP32 global scales (nbytes == 4) on host for zero-overhead alpha!
    constexpr size_t kChunk = 64ull * 1024 * 1024;
    void* h_stage = nullptr;
    MC_CUDA_CHECK(cudaMallocHost(&h_stage, kChunk));
    std::unordered_map<std::string, float> scalar_f32_host;

    for (size_t i = 0; i < recs.size(); ++i) {
        size_t rem = recs[i].nbytes;
        uint64_t foff = recs[i].offset;
        size_t goff = gpu_offsets[i];
        while (rem > 0) {
            size_t n = (rem < kChunk) ? rem : kChunk;
            pread_all(fd, h_stage, n, foff);
            if (recs[i].dtype == WD_FP32 && recs[i].nbytes == 4 && foff == recs[i].offset) {
                float val = 1.0f;
                std::memcpy(&val, h_stage, 4);
                scalar_f32_host.emplace(recs[i].name, val);
            }
            MC_CUDA_CHECK(cudaMemcpy(
                reinterpret_cast<uint8_t*>(d_arena_) + goff, h_stage, n, cudaMemcpyHostToDevice));
            rem -= n;
            foff += n;
            goff += n;
        }
    }

    cudaFreeHost(h_stage);
    ::close(fd);

    auto get_ptr = [&](const std::string& name) -> void* {
        auto it = name_to_idx.find(name);
        if (it == name_to_idx.end()) throw std::runtime_error("Missing weight tensor: " + name);
        return reinterpret_cast<uint8_t*>(d_arena_) + gpu_offsets[it->second];
    };
    auto get_bf16 = [&](const std::string& name) { return reinterpret_cast<__nv_bfloat16*>(get_ptr(name)); };
    auto get_f32  = [&](const std::string& name) { return reinterpret_cast<float*>(get_ptr(name)); };
    auto get_u8   = [&](const std::string& name) { return reinterpret_cast<uint8_t*>(get_ptr(name)); };

    num_mxfp8_linears = 0;
    num_nvfp4_linears = 0;
    auto bind_linear = [&](const std::string& pfx, const std::string& bias_name = "") -> QuantLinear {
        QuantLinear ql{};
        auto it = name_to_idx.find(pfx + "_q");
        if (it == name_to_idx.end()) throw std::runtime_error("Missing linear weight: " + pfx + "_q");
        const auto& rec = recs[it->second];
        ql.data = reinterpret_cast<uint8_t*>(d_arena_) + gpu_offsets[it->second];
        ql.sf   = get_u8(pfx + "_sf");
        ql.N    = (int)rec.shape[0];
        if (rec.dtype == WD_MXFP8_E4M3) {
            ql.fmt     = LF_MXFP8;
            ql.K       = (int)rec.shape[1];
            ql.gs_dev  = nullptr;
            ql.gs_host = 1.0f;
            ++num_mxfp8_linears;
        } else if (rec.dtype == WD_NVFP4_LT) {
            ql.fmt     = LF_NVFP4;
            ql.K       = (int)rec.shape[1] * 2;
            ql.gs_dev  = get_f32(pfx + "_gs");
            auto git = scalar_f32_host.find(pfx + "_gs");
            if (git == scalar_f32_host.end()) throw std::runtime_error("Missing host gs for " + pfx);
            ql.gs_host = git->second;
            ++num_nvfp4_linears;
        } else {
            throw std::runtime_error("Unsupported linear dtype for " + pfx);
        }
        if (!bias_name.empty()) ql.bias = get_bf16(bias_name);
        return ql;
    };

    // Bind vision weights
    vis_patch_w   = get_bf16("vis.patch_w");
    vis_patch_b   = get_bf16("vis.patch_b");
    vis_pos_w     = get_bf16("vis.pos_w");
    vis_post_ln_w = get_bf16("vis.post_ln_w");
    vis_post_ln_b = get_bf16("vis.post_ln_b");
    for (int i = 0; i < ModelSpec::V_LAYERS; ++i) {
        std::string p = "vis.l" + std::to_string(i) + ".";
        auto& vl = vis_layers[i];
        vl.ln1_w = get_bf16(p + "ln1_w"); vl.ln1_b = get_bf16(p + "ln1_b");
        vl.ln2_w = get_bf16(p + "ln2_w"); vl.ln2_b = get_bf16(p + "ln2_b");
        vl.qkv   = bind_linear(p + "qkv", p + "qkv_b");
        vl.o     = bind_linear(p + "o",   p + "o_b");
        vl.fc1   = bind_linear(p + "fc1", p + "fc1_b");
        vl.fc2   = bind_linear(p + "fc2", p + "fc2_b");
    }
    {
        std::string p = "vis.vm.";
        vit_merger.ln1_w    = get_bf16(p + "ln1_w");    vit_merger.ln1_b    = get_bf16(p + "ln1_b");
        vit_merger.qkv      = bind_linear(p + "qkv", p + "qkv_b");
        vit_merger.o        = bind_linear(p + "o",   p + "o_b");
        vit_merger.pre_ln_w = get_bf16(p + "pre_ln_w"); vit_merger.pre_ln_b = get_bf16(p + "pre_ln_b");
        vit_merger.l1       = bind_linear(p + "l1",  p + "l1_b");
        vit_merger.l2       = bind_linear(p + "l2",  p + "l2_b");
    }
    merger.pre_ln_w = get_bf16("merger.pre_ln_w"); merger.pre_ln_b = get_bf16("merger.pre_ln_b");
    merger.l1       = bind_linear("merger.l1", "merger.l1_b");
    merger.l2       = bind_linear("merger.l2", "merger.l2_b");

    // Bind LM head/embed/norm
    lm_embed_w = get_bf16("lm.embed_w");
    lm_norm_w  = get_bf16("lm.norm_w");
    lm_head    = bind_linear("lm.head");

    // Bind 40 LM layers
    for (int i = 0; i < ModelSpec::L_LAYERS; ++i) {
        std::string p = "l" + std::to_string(i) + ".";
        auto& l = layers[i];
        l.is_full_attn = ModelSpec::is_full_attn(i);
        l.ln1_w = get_bf16(p + "ln1_w");
        l.ln2_w = get_bf16(p + "ln2_w");
        if (l.is_full_attn) {
            l.fa_qkv = bind_linear(p + "fa.qkv");
            l.fa_qn_w = get_bf16(p + "fa.qn_w");
            l.fa_kn_w = get_bf16(p + "fa.kn_w");
            l.fa_o   = bind_linear(p + "fa.o");
        } else {
            l.gdn_in      = bind_linear(p + "gdn.in");
            l.gdn_conv_w  = get_bf16(p + "gdn.conv_w");
            l.gdn_a_log   = get_f32(p + "gdn.a_log");
            l.gdn_dt_bias = get_f32(p + "gdn.dt_bias");
            l.gdn_norm_w  = get_bf16(p + "gdn.norm_w");
            l.gdn_o       = bind_linear(p + "gdn.o");
        }
        l.moe_router_w  = get_bf16(p + "moe.router_w");
        l.moe_sh_gu     = bind_linear(p + "moe.sh_gu");
        l.moe_sh_dn     = bind_linear(p + "moe.sh_dn");
        l.moe_sh_gate_w = get_bf16(p + "moe.sh_gate_w");
        l.moe_gu_fp4    = get_u8(p + "moe.gu_fp4");
        l.moe_gu_sf     = get_u8(p + "moe.gu_sf");
        l.moe_gu_gs     = get_f32(p + "moe.gu_gs");
        l.moe_dn_fp4    = get_u8(p + "moe.dn_fp4");
        l.moe_dn_sf     = get_u8(p + "moe.dn_sf");
        l.moe_dn_gs     = get_f32(p + "moe.dn_gs");
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[Weights] Loaded " << recs.size() << " tensors ("
              << std::fixed << std::setprecision(2)
              << (double)arena_bytes / (1024.0 * 1024.0 * 1024.0)
              << " GiB VRAM | MXFP8=" << num_mxfp8_linears
              << " NVFP4=" << num_nvfp4_linears << ") in " << dt << "s\n";
}

void ModelWeights::destroy() {
    if (d_arena_) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
    total_gpu_bytes = 0;
    num_mxfp8_linears = 0;
    num_nvfp4_linears = 0;
}

} // namespace mc
