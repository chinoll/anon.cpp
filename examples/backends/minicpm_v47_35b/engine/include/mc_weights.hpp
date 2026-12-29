#pragma once

#include "mc_common.hpp"
#include <array>
#include <memory>

namespace mc {

// Unified SM120 block-scaled linear weight (MXFP8 VEC32_UE8M0 or NVFP4 VEC16_UE4M3)
struct QuantLinear {
    uint8_t*       data    = nullptr; // MXFP8: [N, K] E4M3 | NVFP4: [N, K/2] packed E2M1
    uint8_t*       sf      = nullptr; // 128x4 swizzled UE8M0 (MXFP8) or UE4M3 (NVFP4)
    float*         gs_dev  = nullptr; // nullptr (MXFP8) or device [1] FP32 global scale (NVFP4)
    float          gs_host = 1.0f;    // host copy of global scale for zero-overhead cuBLASLt alpha
    __nv_bfloat16* bias    = nullptr; // optional [N] BF16 bias
    int            N       = 0;
    int            K       = 0;
    LinearFormat   fmt     = LF_MXFP8;
};

struct VisionLayerWeights {
    __nv_bfloat16* ln1_w = nullptr; // [1152]
    __nv_bfloat16* ln1_b = nullptr; // [1152]
    __nv_bfloat16* ln2_w = nullptr; // [1152]
    __nv_bfloat16* ln2_b = nullptr; // [1152]
    QuantLinear qkv{};              // [3456, 1152] + bias
    QuantLinear o{};                // [1152, 1152] + bias
    QuantLinear fc1{};              // [4352, 1152] (padded 4304->4352) + bias
    QuantLinear fc2{};              // [1152, 4352] (padded 4304->4352) + bias
};

struct VitMergerWeights {
    __nv_bfloat16* ln1_w    = nullptr; // [1152]
    __nv_bfloat16* ln1_b    = nullptr; // [1152]
    QuantLinear qkv{};                 // [3456, 1152] + bias
    QuantLinear o{};                   // [1152, 1152] + bias
    __nv_bfloat16* pre_ln_w = nullptr; // [4608]
    __nv_bfloat16* pre_ln_b = nullptr; // [4608]
    QuantLinear l1{};                  // [17216, 4608] + bias
    QuantLinear l2{};                  // [1152, 17216] + bias
};

struct MergerWeights {
    __nv_bfloat16* pre_ln_w = nullptr; // [4608]
    __nv_bfloat16* pre_ln_b = nullptr; // [4608]
    QuantLinear l1{};                  // [4608, 4608] + bias
    QuantLinear l2{};                  // [2048, 4608] + bias
};

struct LMLayerWeights {
    bool is_full_attn = false;
    __nv_bfloat16* ln1_w = nullptr; // [2048] zero-centered (1+w)
    __nv_bfloat16* ln2_w = nullptr; // [2048] zero-centered (1+w)

    // Gated DeltaNet (when !is_full_attn)
    QuantLinear gdn_in{};           // [12352, 2048]
    __nv_bfloat16* gdn_conv_w  = nullptr; // [8192, 4]
    float*         gdn_a_log   = nullptr; // [32]
    float*         gdn_dt_bias = nullptr; // [32]
    __nv_bfloat16* gdn_norm_w  = nullptr; // [128] 1-centered!
    QuantLinear gdn_o{};            // [2048, 4096]

    // Full Attention (when is_full_attn)
    QuantLinear fa_qkv{};           // [9216, 2048]
    __nv_bfloat16* fa_qn_w = nullptr; // [256] zero-centered (1+w)
    __nv_bfloat16* fa_kn_w = nullptr; // [256] zero-centered (1+w)
    QuantLinear fa_o{};             // [2048, 4096]

    // Sparse MoE (all 40 layers)
    __nv_bfloat16* moe_router_w  = nullptr; // [256, 2048] (converted to FP16 in-place at init)
    QuantLinear moe_sh_gu{};        // [1024, 2048]
    QuantLinear moe_sh_dn{};        // [2048, 512]
    __nv_bfloat16* moe_sh_gate_w = nullptr; // [1, 2048] (converted to FP16 in-place at init)

    // NVFP4 Routed Experts (contiguous K-tiled SM120 layout!)
    uint8_t* moe_gu_fp4 = nullptr; // [256, 1024, 1024] packed E2M1
    uint8_t* moe_gu_sf  = nullptr; // [256, 1024, 128]  UE4M3 block-16 scales
    float*   moe_gu_gs  = nullptr; // [256]             FP32 per-expert global scale
    uint8_t* moe_dn_fp4 = nullptr; // [256, 2048, 256]  packed E2M1
    uint8_t* moe_dn_sf  = nullptr; // [256, 2048, 32]   UE4M3 block-16 scales
    float*   moe_dn_gs  = nullptr; // [256]             FP32 per-expert global scale
};

class ModelWeights {
public:
    __nv_bfloat16* vis_patch_w   = nullptr; // [1152, 3, 14, 14]
    __nv_bfloat16* vis_patch_b   = nullptr; // [1152]
    __nv_bfloat16* vis_pos_w     = nullptr; // [4900, 1152]
    __nv_bfloat16* vis_post_ln_w = nullptr; // [1152]
    __nv_bfloat16* vis_post_ln_b = nullptr; // [1152]
    std::array<VisionLayerWeights, ModelSpec::V_LAYERS> vis_layers{};
    VitMergerWeights vit_merger{};
    MergerWeights merger{};

    __nv_bfloat16* lm_embed_w = nullptr; // [248144, 2048]
    __nv_bfloat16* lm_norm_w  = nullptr; // [2048] zero-centered (1+w)
    QuantLinear    lm_head{};            // [248192, 2048] (padded 248144->248192)
    std::array<LMLayerWeights, ModelSpec::L_LAYERS> layers{};

    size_t total_gpu_bytes = 0;
    int num_mxfp8_linears = 0;
    int num_nvfp4_linears = 0;

    void load(const std::string& bin_path);
    void destroy();
    ~ModelWeights() { destroy(); }

private:
    void* d_arena_ = nullptr;
};

} // namespace mc
