#pragma once

#include "mc_common.hpp"
#include "mc_engine.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mc {

// ============================================================================
// Pure-C++ Zero-PIL / Zero-Python Image Decoder & GPU NaViT Preprocessor
//   - JPEG : Hardware GPU decode via nvJPEG (direct to GPU RGB, 0 CPU decode!)
//   - PNG  : Dynamic libpng16.so.16 simplified API (no system png.h needed)
//   - WebP : Dynamic libwebp.so.7 WebPDecodeRGB (no system webp/decode.h needed)
//   - Resize + Slice + Normalize + NaViT Pack: 2-pass separable antialiased
//     Catmull-Rom bicubic CUDA kernel (exact match to PIL.Image.Resampling.BICUBIC)
// ============================================================================

struct ImageSlicePlan {
    int src_w = 0, src_h = 0;
    int thumb_h = 0, thumb_w = 0;   // pixels (multiple of 56 = 14*4)
    int grid_y = 0, grid_x = 0;     // 0,0 if no slicing; else slice grid
    int refine_h = 0, refine_w = 0; // total refined pixels if sliced
    int total_patches = 0;
    std::vector<std::pair<int, int>> target_sizes; // (h_patches, w_patches) per crop
};

struct PreprocessedImage {
    ImageSlicePlan plan;
    std::vector<__nv_bfloat16> pixel_values_bf16; // [3, 14, total_patches * 14]
    PromptInput prompt;
};

// Exact MiniCPM-V-4.7 slice grid planner (matches MiniCPMV4_6ImageProcessorPil 100%)
ImageSlicePlan plan_minicpmv47_slices(
    int src_h, int src_w,
    int max_slice_nums = 9,
    int scale_resolution = 448,
    int patch_size = 14,
    bool slice_mode = true);

// Build exact MiniCPM-V-4.7 PromptInput (input_ids + Canvas M-RoPE + rope_delta)
// given slice plan and user prompt text token IDs (e.g. default EN or ZH caption prompt)
PromptInput build_minicpmv47_prompt(
    const ImageSlicePlan& plan,
    const std::vector<int32_t>& user_text_ids,
    bool use_vit_merger = true);

// Preset tokenized caption prompts (exact MiniCPM-V-4.7 tokenizer IDs)
std::vector<int32_t> preset_en_caption_prompt_ids();
std::vector<int32_t> preset_zh_caption_prompt_ids();

class GpuImagePreprocessor {
public:
    GpuImagePreprocessor() = default;
    ~GpuImagePreprocessor();

    GpuImagePreprocessor(const GpuImagePreprocessor&) = delete;
    GpuImagePreprocessor& operator=(const GpuImagePreprocessor&) = delete;

    void init(int device_id = 0, int max_rgb_pixels = 4096 * 4096, int max_patches = 16384);
    void destroy();

    // Decode raw file bytes (JPEG via GPU nvJPEG, PNG via libpng16, WebP via libwebp),
    // run exact GPU antialiased bicubic resize+slice+normalize+NaViT pack,
    // and return PreprocessedImage (or direct device pointer via preprocess_to_device)!
    PreprocessedImage preprocess_bytes(
        const uint8_t* file_bytes, size_t file_size,
        const std::vector<int32_t>& user_text_ids,
        int max_slice_nums = 9,
        int scale_resolution = 448,
        bool slice_mode = true,
        bool use_vit_merger = true);

    PreprocessedImage preprocess_file(
        const std::string& path,
        const std::vector<int32_t>& user_text_ids,
        int max_slice_nums = 9,
        int scale_resolution = 448,
        bool slice_mode = true,
        bool use_vit_merger = true);

    // Direct-to-GPU preprocessing (zero D2H copy of BF16 pixel_values!)
    // Writes NaViT BF16 [3, 14, plan.total_patches * 14] into d_out_pv on stream!
    ImageSlicePlan preprocess_bytes_to_gpu(
        const uint8_t* file_bytes, size_t file_size,
        __nv_bfloat16* d_out_pv,
        int max_slice_nums = 9,
        int scale_resolution = 448,
        bool slice_mode = true);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ============================================================================
// V10 Async Multi-Threaded nvJPEG / PNG / WebP + GPU-NaViT Prefetch Queue
//   Overlaps disk I/O + JPEG/PNG/WebP decode + GPU bicubic NaViT packing
//   across N worker threads (each with its own nvjpegHandle_t & non-blocking
//   CUDA stream) concurrently with LM Prefill/Decode on the main GPU stream!
// ============================================================================
struct AsyncPrefetchItem {
    int orig_idx = 0;
    PreprocessedImage img;
};

class AsyncImagePrefetcher {
public:
    AsyncImagePrefetcher() = default;
    ~AsyncImagePrefetcher();

    AsyncImagePrefetcher(const AsyncImagePrefetcher&) = delete;
    AsyncImagePrefetcher& operator=(const AsyncImagePrefetcher&) = delete;

    void start(
        const std::vector<std::string>& file_paths,
        const std::vector<int32_t>& user_text_ids,
        int device_id = 0,
        int num_workers = 4,
        int queue_capacity = 2048,
        int max_slice_nums = 9,
        int scale_resolution = 448,
        bool slice_mode = true,
        bool use_vit_merger = true);

    // Pull up to max_items decoded images into out (blocks only if queue empty & workers still active).
    // Returns false once all items have been drained and EOF is reached.
    bool pull(int max_items, std::vector<AsyncPrefetchItem>& out);

    void stop();
    int64_t total_decoded() const;
    double  decode_wall_ms() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace mc
