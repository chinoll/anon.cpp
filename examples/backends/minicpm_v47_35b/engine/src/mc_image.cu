#include "mc_image.cuh"

#include <nvjpeg.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace mc {

namespace {

// Exact Python round-half-to-even (matches math/round in MiniCPMV4_6ImageProcessorPil)
int ensure_divide(double length, int patch_size) {
    int r = static_cast<int>(std::nearbyint(length / static_cast<double>(patch_size))) * patch_size;
    return std::max(r, patch_size);
}

std::pair<int, int> find_best_resize(
    double height, double width,
    int scale_resolution, int patch_size, bool allow_upscale
) {
    if ((height * width > static_cast<double>(scale_resolution) * scale_resolution) || allow_upscale) {
        double aspect_ratio = width / height;
        height = std::floor(scale_resolution / std::sqrt(aspect_ratio));
        width  = std::floor(height * aspect_ratio);
    }
    int best_w = ensure_divide(width,  patch_size * 4);
    int best_h = ensure_divide(height, patch_size * 4);
    return {best_h, best_w};
}

// ============================================================================
// GPU 2-Pass Separable Antialiased Catmull-Rom Bicubic (matches PIL BICUBIC!)
// ============================================================================
__device__ __forceinline__ float bicubic_filter(float x) {
    x = fabsf(x);
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

// Pass 1: Horizontal resample RGB uint8 [src_h, src_w, 3] -> float [src_h, dst_w, 3]
__global__ void k_bicubic_h_rgb(
    const uint8_t* __restrict__ src_rgb, // [src_h, src_w, 3]
    float* __restrict__ tmp_rgb,         // [src_h, dst_w, 3]
    int src_h, int src_w, int dst_w
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int sy = blockIdx.y;
    if (dx >= dst_w || sy >= src_h) return;

    float scale = (float)src_w / (float)dst_w;
    float fscale = fmaxf(scale, 1.0f);
    float inv_fscale = 1.0f / fscale;
    float support = 2.0f * fscale;
    float center = ((float)dx + 0.5f) * scale;
    int xmin = max(0, (int)floorf(center - support));
    int xmax = min(src_w, (int)ceilf(center + support));

    const uint8_t* row = src_rgb + (size_t)sy * src_w * 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, wsum = 0.0f;
    for (int sx = xmin; sx < xmax; ++sx) {
        float w = bicubic_filter(((float)sx + 0.5f - center) * inv_fscale);
        if (w != 0.0f) {
            acc0 += (float)row[sx * 3 + 0] * w;
            acc1 += (float)row[sx * 3 + 1] * w;
            acc2 += (float)row[sx * 3 + 2] * w;
            wsum += w;
        }
    }
    float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
    float* dst = tmp_rgb + ((size_t)sy * dst_w + dx) * 3;
    dst[0] = acc0 * inv_w;
    dst[1] = acc1 * inv_w;
    dst[2] = acc2 * inv_w;
}

// Pass 2: Vertical resample float [src_h, dst_w, 3] -> direct NaViT BF16 [3, 14, total_patches * 14]
// Supports both single overview (grid_y=1, grid_x=1) and sliced grid (grid_y x grid_x crops)!
__global__ void k_bicubic_v_norm_navit_bf16(
    const float* __restrict__ tmp_rgb,   // [src_h, dst_w, 3]
    __nv_bfloat16* __restrict__ out_pv,  // [3, 14, total_patches * 14]
    int src_h, int dst_h, int dst_w,
    int grid_y, int grid_x,
    int patch_offset,                    // starting patch index in total_patches
    int total_patches
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || dy >= dst_h) return;

    float scale = (float)src_h / (float)dst_h;
    float fscale = fmaxf(scale, 1.0f);
    float inv_fscale = 1.0f / fscale;
    float support = 2.0f * fscale;
    float center = ((float)dy + 0.5f) * scale;
    int ymin = max(0, (int)floorf(center - support));
    int ymax = min(src_h, (int)ceilf(center + support));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, wsum = 0.0f;
    for (int sy = ymin; sy < ymax; ++sy) {
        float w = bicubic_filter(((float)sy + 0.5f - center) * inv_fscale);
        if (w != 0.0f) {
            const float* p = tmp_rgb + ((size_t)sy * dst_w + dx) * 3;
            acc0 += p[0] * w;
            acc1 += p[1] * w;
            acc2 += p[2] * w;
            wsum += w;
        }
    }
    float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
    // Clamp to [0, 255] like PIL uint8 output, then normalize (v/255 - 0.5) / 0.5 = v / 127.5 - 1.0
    float r = fminf(fmaxf(rintf(acc0 * inv_w), 0.0f), 255.0f) * (1.0f / 127.5f) - 1.0f;
    float g = fminf(fmaxf(rintf(acc1 * inv_w), 0.0f), 255.0f) * (1.0f / 127.5f) - 1.0f;
    float b = fminf(fmaxf(rintf(acc2 * inv_w), 0.0f), 255.0f) * (1.0f / 127.5f) - 1.0f;

    // Map (dy, dx) inside [dst_h, dst_w] to its (slice_idx, local_py, local_px, in_y, in_x)
    int slice_h = dst_h / grid_y;
    int slice_w = dst_w / grid_x;
    int gy = dy / slice_h;
    int gx = dx / slice_w;
    int ly = dy - gy * slice_h;
    int lx = dx - gx * slice_w;

    int ph = slice_h / 14;
    int pw = slice_w / 14;
    int py = ly / 14;
    int in_y = ly - py * 14;
    int px = lx / 14;
    int in_x = lx - px * 14;

    int slice_id = gy * grid_x + gx;
    int p_idx = patch_offset + slice_id * (ph * pw) + py * pw + px;
    int W_navit = total_patches * 14;
    int out_col = p_idx * 14 + in_x;

    out_pv[((size_t)0 * 14 + in_y) * W_navit + out_col] = __float2bfloat16(r);
    out_pv[((size_t)1 * 14 + in_y) * W_navit + out_col] = __float2bfloat16(g);
    out_pv[((size_t)2 * 14 + in_y) * W_navit + out_col] = __float2bfloat16(b);
}

// ============================================================================
// libpng16 Simplified C API ABI (dlopen, ZERO system png.h needed!)
// ============================================================================
struct PngImageLite {
    void*    opaque;
    uint32_t version;          // PNG_IMAGE_VERSION = 1
    uint32_t width;
    uint32_t height;
    uint32_t format;           // PNG_FORMAT_RGB = 2
    uint32_t flags;
    uint32_t colormap_entries;
    uint32_t warning_or_error;
    char     message[64];
};
using fn_png_begin_mem = int (*)(PngImageLite*, const void*, size_t);
using fn_png_finish    = int (*)(PngImageLite*, const void*, void*, int32_t, void*);
using fn_png_free      = void (*)(PngImageLite*);

// libwebp C API (dlopen, ZERO system webp/decode.h needed!)
using fn_webp_decode_rgb = uint8_t* (*)(const uint8_t*, size_t, int*, int*);
using fn_webp_free       = void (*)(void*);

} // namespace

ImageSlicePlan plan_minicpmv47_slices(
    int src_h, int src_w,
    int max_slice_nums, int scale_resolution, int patch_size, bool slice_mode
) {
    ImageSlicePlan plan{};
    plan.src_h = src_h;
    plan.src_w = src_w;

    bool has_grid = false;
    int best_gy = 0, best_gx = 0;
    if (slice_mode && max_slice_nums > 1) {
        double log_ratio = std::log((double)src_w / (double)src_h);
        double ratio = (double)src_w * (double)src_h / ((double)scale_resolution * scale_resolution);
        int multiple = std::min((int)std::ceil(ratio), max_slice_nums);
        if (multiple > 1) {
            has_grid = true;
            best_gy = 1; best_gx = 1;
            double min_err = 1e30;
            for (int ns : {multiple - 1, multiple, multiple + 1}) {
                if (ns <= 1 || ns > max_slice_nums) continue;
                for (int nr = 1; nr <= ns; ++nr) {
                    if (ns % nr != 0) continue;
                    int nc = ns / nr;
                    double err = std::abs(log_ratio - std::log((double)nc / (double)nr));
                    if (err < min_err || (err == min_err && nr > best_gy)) {
                        min_err = err;
                        best_gy = nr;
                        best_gx = nc;
                    }
                }
            }
        }
    }

    auto [th, tw] = find_best_resize(src_h, src_w, scale_resolution, patch_size, !has_grid);
    plan.thumb_h = th;
    plan.thumb_w = tw;
    plan.target_sizes.push_back({th / patch_size, tw / patch_size});
    plan.total_patches = (th / patch_size) * (tw / patch_size);

    if (has_grid) {
        plan.grid_y = best_gy;
        plan.grid_x = best_gx;
        int rw = ensure_divide(src_w, best_gx);
        int rh = ensure_divide(src_h, best_gy);
        auto [sh, sw] = find_best_resize((double)rh / best_gy, (double)rw / best_gx,
                                         scale_resolution, patch_size, /*allow_upscale=*/true);
        plan.refine_h = sh * best_gy;
        plan.refine_w = sw * best_gx;
        int sph = sh / patch_size, spw = sw / patch_size;
        for (int i = 0; i < best_gy * best_gx; ++i) {
            plan.target_sizes.push_back({sph, spw});
            plan.total_patches += sph * spw;
        }
    }
    return plan;
}

std::vector<int32_t> preset_en_caption_prompt_ids() {
    // "Describe this image in detail, including objects, text, composition, and any visible details."
    return {72240, 411, 2099, 303, 7472, 11, 2583, 5978, 11, 7736, 11, 17498, 11, 321, 866, 9155, 1414, 13};
}

std::vector<int32_t> preset_zh_caption_prompt_ids() {
    // "请详细描述这张图片的内容、场景、文字以及所有可见细节。"
    return {139054, 99986, 145290, 112148, 97904, 96875, 100653, 5205, 108544, 5205, 103716, 5205, 120236, 98404, 103926, 121758, 132532, 96621, 1710};
}

PromptInput build_minicpmv47_prompt(
    const ImageSlicePlan& plan,
    const std::vector<int32_t>& user_text_ids,
    bool use_vit_merger
) {
    int mf = use_vit_merger ? 4 : 2;
    std::vector<int32_t> ids = {248045, 846, 198, 248090, 15, 248091};
    // Overview thumbnail
    ids.push_back(ModelSpec::IMAGE_START_ID);
    int n_thumb = (plan.target_sizes[0].first / mf) * (plan.target_sizes[0].second / mf);
    ids.insert(ids.end(), n_thumb, ModelSpec::IMAGE_TOKEN_ID);
    ids.push_back(ModelSpec::IMAGE_END_ID);

    // Optional slices
    if (plan.grid_y > 0 && plan.grid_x > 0) {
        int s_idx = 1;
        for (int r = 0; r < plan.grid_y; ++r) {
            for (int c = 0; c < plan.grid_x; ++c) {
                auto [sh, sw] = plan.target_sizes[s_idx++];
                int n_sl = (sh / mf) * (sw / mf);
                ids.push_back(ModelSpec::SLICE_START_ID);
                ids.insert(ids.end(), n_sl, ModelSpec::IMAGE_TOKEN_ID);
                ids.push_back(ModelSpec::SLICE_END_ID);
            }
            if (r + 1 < plan.grid_y) ids.push_back(ModelSpec::NEWLINE_ID);
        }
    }
    ids.push_back(ModelSpec::NEWLINE_ID);
    ids.insert(ids.end(), user_text_ids.begin(), user_text_ids.end());
    // <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    const int32_t suffix[] = {248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271};
    ids.insert(ids.end(), std::begin(suffix), std::end(suffix));

    std::vector<int32_t> mm(ids.size(), 0);
    int vis_cnt = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == ModelSpec::IMAGE_TOKEN_ID) { mm[i] = 1; ++vis_cnt; }
    }

    PromptInput pr;
    pr.input_ids = std::move(ids);
    pr.vis_offset = 0;
    pr.vis_count = vis_cnt;
    MiniCpmV47Engine::compute_canvas_mrope(
        pr.input_ids, mm, plan.target_sizes, use_vit_merger,
        pr.pos_t, pr.pos_h, pr.pos_w, pr.rope_delta);
    return pr;
}

struct GpuImagePreprocessor::Impl {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    nvjpegHandle_t nvjpeg = nullptr;
    nvjpegJpegState_t jpeg_state = nullptr;

    void* libpng = nullptr;
    fn_png_begin_mem png_begin = nullptr;
    fn_png_finish    png_finish = nullptr;
    fn_png_free      png_free = nullptr;

    void* libwebp = nullptr;
    fn_webp_decode_rgb webp_decode = nullptr;
    fn_webp_free       webp_free = nullptr;

    uint8_t* d_rgb = nullptr;
    size_t   d_rgb_cap = 0;
    float*   d_tmp = nullptr;
    size_t   d_tmp_cap = 0;
    __nv_bfloat16* d_pv = nullptr;
    size_t   d_pv_cap = 0;

    void ensure_nvjpeg() {
        if (nvjpeg) return;
        if (nvjpegCreateSimple(&nvjpeg) != NVJPEG_STATUS_SUCCESS ||
            nvjpegJpegStateCreate(nvjpeg, &jpeg_state) != NVJPEG_STATUS_SUCCESS) {
            throw std::runtime_error("nvJPEG init failed");
        }
    }
    void ensure_rgb(size_t bytes) {
        if (bytes <= d_rgb_cap) return;
        if (d_rgb) cudaFree(d_rgb);
        MC_CUDA_CHECK(cudaMalloc(&d_rgb, bytes));
        d_rgb_cap = bytes;
    }
    void ensure_tmp(size_t floats) {
        if (floats <= d_tmp_cap) return;
        if (d_tmp) cudaFree(d_tmp);
        MC_CUDA_CHECK(cudaMalloc(&d_tmp, floats * sizeof(float)));
        d_tmp_cap = floats;
    }
    void ensure_pv(size_t elems) {
        if (elems <= d_pv_cap) return;
        if (d_pv) cudaFree(d_pv);
        MC_CUDA_CHECK(cudaMalloc(&d_pv, elems * sizeof(__nv_bfloat16)));
        d_pv_cap = elems;
    }
};

GpuImagePreprocessor::~GpuImagePreprocessor() { destroy(); }

void GpuImagePreprocessor::init(int device_id, int max_rgb_pixels, int max_patches) {
    destroy();
    impl_ = new Impl();
    impl_->device_id = device_id;
    MC_CUDA_CHECK(cudaSetDevice(device_id));
    MC_CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));

    // V11: Lazy-init nvJPEG only on JPEG inputs (saves ~120+ MiB VRAM on PNG/WebP multi-thread workers!)
    impl_->libpng = dlopen("libpng16.so.16", RTLD_LAZY);
    if (impl_->libpng) {
        impl_->png_begin  = reinterpret_cast<fn_png_begin_mem>(dlsym(impl_->libpng, "png_image_begin_read_from_memory"));
        impl_->png_finish = reinterpret_cast<fn_png_finish>(dlsym(impl_->libpng, "png_image_finish_read"));
        impl_->png_free   = reinterpret_cast<fn_png_free>(dlsym(impl_->libpng, "png_image_free"));
    }
    impl_->libwebp = dlopen("libwebp.so.7", RTLD_LAZY);
    if (impl_->libwebp) {
        impl_->webp_decode = reinterpret_cast<fn_webp_decode_rgb>(dlsym(impl_->libwebp, "WebPDecodeRGB"));
        impl_->webp_free   = reinterpret_cast<fn_webp_free>(dlsym(impl_->libwebp, "WebPFree"));
    }

    if (max_rgb_pixels > 0) {
        impl_->ensure_rgb((size_t)max_rgb_pixels * 3);
        impl_->ensure_tmp((size_t)max_rgb_pixels * 3);
    }
    if (max_patches > 0) {
        impl_->ensure_pv((size_t)3 * 14 * max_patches * 14);
    }
}

void GpuImagePreprocessor::destroy() {
    if (!impl_) return;
    if (impl_->d_pv) cudaFree(impl_->d_pv);
    if (impl_->d_tmp) cudaFree(impl_->d_tmp);
    if (impl_->d_rgb) cudaFree(impl_->d_rgb);
    if (impl_->jpeg_state) nvjpegJpegStateDestroy(impl_->jpeg_state);
    if (impl_->nvjpeg) nvjpegDestroy(impl_->nvjpeg);
    if (impl_->stream) cudaStreamDestroy(impl_->stream);
    if (impl_->libpng) dlclose(impl_->libpng);
    if (impl_->libwebp) dlclose(impl_->libwebp);
    delete impl_;
    impl_ = nullptr;
}

ImageSlicePlan GpuImagePreprocessor::preprocess_bytes_to_gpu(
    const uint8_t* data, size_t size,
    __nv_bfloat16* d_out_pv,
    int max_slice_nums, int scale_resolution, bool slice_mode
) {
    if (!impl_) throw std::runtime_error("GpuImagePreprocessor not initialized");
    if (size < 12) throw std::runtime_error("Image buffer too small");

    int src_w = 0, src_h = 0;

    if (data[0] == 0xFF && data[1] == 0xD8) {
        // Hardware GPU JPEG decode via lazy-initialized nvJPEG directly into d_rgb (RGB interleaved!)
        impl_->ensure_nvjpeg();
        int ncomp = 0;
        nvjpegChromaSubsampling_t subsamp;
        int widths[NVJPEG_MAX_COMPONENT], heights[NVJPEG_MAX_COMPONENT];
        if (nvjpegGetImageInfo(impl_->nvjpeg, data, size, &ncomp, &subsamp, widths, heights) != NVJPEG_STATUS_SUCCESS) {
            throw std::runtime_error("nvjpegGetImageInfo failed");
        }
        src_w = widths[0];
        src_h = heights[0];
        impl_->ensure_rgb((size_t)src_w * src_h * 3);
        nvjpegImage_t out_img{};
        out_img.channel[0] = impl_->d_rgb;
        out_img.pitch[0]   = (size_t)src_w * 3;
        if (nvjpegDecode(impl_->nvjpeg, impl_->jpeg_state, data, size, NVJPEG_OUTPUT_RGBI, &out_img, impl_->stream) != NVJPEG_STATUS_SUCCESS) {
            throw std::runtime_error("nvjpegDecode failed");
        }
    } else if (data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        if (!impl_->png_begin || !impl_->png_finish) throw std::runtime_error("libpng16 unavailable");
        PngImageLite img{};
        img.version = 1; // PNG_IMAGE_VERSION
        if (!impl_->png_begin(&img, data, size)) {
            throw std::runtime_error(std::string("libpng begin failed: ") + img.message);
        }
        img.format = 2; // PNG_FORMAT_RGB
        src_w = (int)img.width;
        src_h = (int)img.height;
        std::vector<uint8_t> h_rgb((size_t)src_w * src_h * 3);
        if (!impl_->png_finish(&img, nullptr, h_rgb.data(), 0, nullptr)) {
            impl_->png_free(&img);
            throw std::runtime_error(std::string("libpng finish failed: ") + img.message);
        }
        impl_->png_free(&img);
        impl_->ensure_rgb(h_rgb.size());
        MC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_rgb, h_rgb.data(), h_rgb.size(), cudaMemcpyHostToDevice, impl_->stream));
    } else if (data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
               data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P') {
        if (!impl_->webp_decode || !impl_->webp_free) throw std::runtime_error("libwebp unavailable");
        uint8_t* rgb = impl_->webp_decode(data, size, &src_w, &src_h);
        if (!rgb) throw std::runtime_error("WebPDecodeRGB failed");
        size_t nb = (size_t)src_w * src_h * 3;
        impl_->ensure_rgb(nb);
        MC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_rgb, rgb, nb, cudaMemcpyHostToDevice, impl_->stream));
        MC_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        impl_->webp_free(rgb);
    } else {
        throw std::runtime_error("Unsupported image format (expected JPEG/PNG/WebP)");
    }

    ImageSlicePlan plan = plan_minicpmv47_slices(src_h, src_w, max_slice_nums, scale_resolution, 14, slice_mode);

    // 1. Overview thumbnail: src -> (thumb_h, thumb_w) -> NaViT [0 .. thumb_patches)
    impl_->ensure_tmp((size_t)src_h * std::max(plan.thumb_w, plan.refine_w) * 3);
    {
        dim3 blk_h(256, 1), grd_h((plan.thumb_w + 255) / 256, src_h);
        k_bicubic_h_rgb<<<grd_h, blk_h, 0, impl_->stream>>>(impl_->d_rgb, impl_->d_tmp, src_h, src_w, plan.thumb_w);
        dim3 blk_v(16, 16), grd_v((plan.thumb_w + 15) / 16, (plan.thumb_h + 15) / 16);
        k_bicubic_v_norm_navit_bf16<<<grd_v, blk_v, 0, impl_->stream>>>(
            impl_->d_tmp, d_out_pv, src_h, plan.thumb_h, plan.thumb_w,
            1, 1, 0, plan.total_patches);
    }

    // 2. Optional slices: src -> (refine_h, refine_w) -> split grid_y x grid_x directly into NaViT!
    if (plan.grid_y > 0 && plan.grid_x > 0) {
        int thumb_patches = (plan.thumb_h / 14) * (plan.thumb_w / 14);
        dim3 blk_h(256, 1), grd_h((plan.refine_w + 255) / 256, src_h);
        k_bicubic_h_rgb<<<grd_h, blk_h, 0, impl_->stream>>>(impl_->d_rgb, impl_->d_tmp, src_h, src_w, plan.refine_w);
        dim3 blk_v(16, 16), grd_v((plan.refine_w + 15) / 16, (plan.refine_h + 15) / 16);
        k_bicubic_v_norm_navit_bf16<<<grd_v, blk_v, 0, impl_->stream>>>(
            impl_->d_tmp, d_out_pv, src_h, plan.refine_h, plan.refine_w,
            plan.grid_y, plan.grid_x, thumb_patches, plan.total_patches);
    }
    MC_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    return plan;
}

PreprocessedImage GpuImagePreprocessor::preprocess_bytes(
    const uint8_t* data, size_t size,
    const std::vector<int32_t>& user_text_ids,
    int max_slice_nums, int scale_resolution, bool slice_mode, bool use_vit_merger
) {
    // Compact per-worker GPU NaViT buffer (2048 patches = 2.4 MiB for 1-crop vs 19.2 MiB!)
    impl_->ensure_pv((size_t)3 * 14 * (slice_mode ? 12288 : 2048) * 14);
    ImageSlicePlan plan = preprocess_bytes_to_gpu(data, size, impl_->d_pv, max_slice_nums, scale_resolution, slice_mode);
    PreprocessedImage out;
    out.plan = plan;
    size_t pv_elems = (size_t)3 * 14 * plan.total_patches * 14;
    out.pixel_values_bf16.resize(pv_elems);
    MC_CUDA_CHECK(cudaMemcpy(out.pixel_values_bf16.data(), impl_->d_pv, pv_elems * 2, cudaMemcpyDeviceToHost));
    out.prompt = build_minicpmv47_prompt(plan, user_text_ids, use_vit_merger);
    return out;
}

PreprocessedImage GpuImagePreprocessor::preprocess_file(
    const std::string& path,
    const std::vector<int32_t>& user_text_ids,
    int max_slice_nums, int scale_resolution, bool slice_mode, bool use_vit_merger
) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open image file: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return preprocess_bytes(buf.data(), buf.size(), user_text_ids, max_slice_nums, scale_resolution, slice_mode, use_vit_merger);
}

// ============================================================================
// V10 Async Multi-Threaded nvJPEG / PNG / WebP + GPU-NaViT Prefetch Queue
// ============================================================================
struct AsyncImagePrefetcher::Impl {
    std::vector<std::string> paths;
    std::vector<int32_t> text_ids;
    int device_id = 0;
    int max_slice_nums = 9;
    int scale_resolution = 448;
    bool slice_mode = true;
    bool use_vit_merger = true;
    int queue_cap = 2048;

    std::atomic<size_t> next_idx{0};
    std::atomic<int64_t> decoded_cnt{0};
    std::atomic<int> active_workers{0};
    std::atomic<bool> stop_flag{false};
    std::chrono::steady_clock::time_point t0;
    std::atomic<int64_t> elapsed_us{0};

    std::mutex mtx;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::deque<AsyncPrefetchItem> queue;
    std::vector<std::thread> workers;
};

AsyncImagePrefetcher::~AsyncImagePrefetcher() { stop(); }

void AsyncImagePrefetcher::start(
    const std::vector<std::string>& file_paths,
    const std::vector<int32_t>& user_text_ids,
    int device_id, int num_workers, int queue_capacity,
    int max_slice_nums, int scale_resolution, bool slice_mode, bool use_vit_merger
) {
    stop();
    impl_ = new Impl();
    impl_->paths = file_paths;
    impl_->text_ids = user_text_ids;
    impl_->device_id = device_id;
    impl_->max_slice_nums = max_slice_nums;
    impl_->scale_resolution = scale_resolution;
    impl_->slice_mode = slice_mode;
    impl_->use_vit_merger = use_vit_merger;
    impl_->queue_cap = std::max(64, queue_capacity);
    impl_->t0 = std::chrono::steady_clock::now();

    int nw = std::max(1, std::min<int>(num_workers, std::max<int>(1, (int)file_paths.size())));
    impl_->active_workers.store(nw, std::memory_order_release);

    for (int w = 0; w < nw; ++w) {
        impl_->workers.emplace_back([this]() {
            try {
                // Keep per-worker GPU staging ultra-compact (~10 MiB for 1-crop, lazy nvJPEG) -> never OOMs at B=1024+!
                GpuImagePreprocessor proc;
                proc.init(impl_->device_id, 1024 * 1024, impl_->slice_mode ? 10240 : 2048);
                while (!impl_->stop_flag.load(std::memory_order_acquire)) {
                    size_t idx = impl_->next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= impl_->paths.size()) break;

                    AsyncPrefetchItem item;
                    item.orig_idx = static_cast<int>(idx);
                    item.img = proc.preprocess_file(
                        impl_->paths[idx], impl_->text_ids,
                        impl_->max_slice_nums, impl_->scale_resolution, impl_->slice_mode, impl_->use_vit_merger);

                    {
                        std::unique_lock<std::mutex> lk(impl_->mtx);
                        impl_->cv_not_full.wait(lk, [&]() {
                            return impl_->stop_flag.load(std::memory_order_acquire) ||
                                   static_cast<int>(impl_->queue.size()) < impl_->queue_cap;
                        });
                        if (impl_->stop_flag.load(std::memory_order_acquire)) break;
                        impl_->queue.push_back(std::move(item));
                        impl_->decoded_cnt.fetch_add(1, std::memory_order_relaxed);
                    }
                    impl_->cv_not_empty.notify_one();
                }
            } catch (const std::exception& e) {
                std::cerr << "[AsyncImagePrefetcher] Worker error: " << e.what() << "\n";
            }
            if (impl_->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - impl_->t0).count();
                impl_->elapsed_us.store(dt, std::memory_order_release);
                impl_->cv_not_empty.notify_all();
            }
        });
    }
}

bool AsyncImagePrefetcher::pull(int max_items, std::vector<AsyncPrefetchItem>& out) {
    if (!impl_) return false;
    out.clear();
    std::unique_lock<std::mutex> lk(impl_->mtx);
    impl_->cv_not_empty.wait(lk, [&]() {
        return !impl_->queue.empty() ||
               impl_->active_workers.load(std::memory_order_acquire) == 0 ||
               impl_->stop_flag.load(std::memory_order_acquire);
    });
    int take = std::min<int>(max_items, static_cast<int>(impl_->queue.size()));
    out.reserve(take);
    for (int i = 0; i < take; ++i) {
        out.push_back(std::move(impl_->queue.front()));
        impl_->queue.pop_front();
    }
    bool more = !impl_->queue.empty() || (impl_->active_workers.load(std::memory_order_acquire) > 0);
    lk.unlock();
    if (take > 0) impl_->cv_not_full.notify_all();
    return (take > 0) || more;
}

void AsyncImagePrefetcher::stop() {
    if (!impl_) return;
    impl_->stop_flag.store(true, std::memory_order_release);
    impl_->cv_not_full.notify_all();
    impl_->cv_not_empty.notify_all();
    for (auto& th : impl_->workers) if (th.joinable()) th.join();
    delete impl_;
    impl_ = nullptr;
}

int64_t AsyncImagePrefetcher::total_decoded() const {
    return impl_ ? impl_->decoded_cnt.load(std::memory_order_acquire) : 0;
}

double AsyncImagePrefetcher::decode_wall_ms() const {
    if (!impl_) return 0.0;
    int64_t us = impl_->elapsed_us.load(std::memory_order_acquire);
    if (us == 0) {
        us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - impl_->t0).count();
    }
    return us / 1000.0;
}

} // namespace mc
