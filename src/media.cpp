#include "anon/media.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef ANON_ENABLE_CUDA
#include <cuda_runtime.h>
#include <nvjpeg.h>
#endif

namespace anon {

namespace {

// Exact libpng16 Simplified C API ABI (dlopen, ZERO system png.h needed — extracted from mc_image.cu)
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

// Exact libwebp C API (dlopen, ZERO system webp/decode.h needed — extracted from mc_image.cu)
using fn_webp_decode_rgb = uint8_t* (*)(const uint8_t*, size_t, int*, int*);
using fn_webp_free       = void (*)(void*);

} // namespace

std::vector<uint8_t> load_file_bytes(const std::string& file_path) {
    std::string path = file_path;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open media file: " + path);
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed reading media file: " + path);
    }
    return buf;
}

struct MediaLoader::CodecImpl {
    void* libpng = nullptr;
    fn_png_begin_mem png_begin = nullptr;
    fn_png_finish    png_finish = nullptr;
    fn_png_free      png_free = nullptr;

    void* libwebp = nullptr;
    fn_webp_decode_rgb webp_decode = nullptr;
    fn_webp_free       webp_free = nullptr;

#ifdef ANON_ENABLE_CUDA
    mutable std::mutex nvjpeg_mu;
    mutable nvjpegHandle_t nvjpeg = nullptr;
    mutable nvjpegJpegState_t jpeg_state = nullptr;
    mutable uint8_t* d_rgb = nullptr;
    mutable size_t d_rgb_cap = 0;

    bool decode_jpeg_nvjpeg(const uint8_t* data, size_t size, DecodedImage& out) const {
        std::lock_guard<std::mutex> lk(nvjpeg_mu);
        // Lazy-init nvJPEG ONLY on actual JPEG input (saves ~120+ MiB VRAM when serving PNG/WebP/text!)
        if (!nvjpeg) {
            if (nvjpegCreateSimple(&nvjpeg) != NVJPEG_STATUS_SUCCESS ||
                nvjpegJpegStateCreate(nvjpeg, &jpeg_state) != NVJPEG_STATUS_SUCCESS) {
                return false;
            }
        }
        int ncomp = 0;
        nvjpegChromaSubsampling_t subsamp;
        int widths[NVJPEG_MAX_COMPONENT] = {}, heights[NVJPEG_MAX_COMPONENT] = {};
        if (nvjpegGetImageInfo(nvjpeg, data, size, &ncomp, &subsamp, widths, heights) != NVJPEG_STATUS_SUCCESS) {
            return false;
        }
        int w = widths[0], h = heights[0];
        if (w <= 0 || h <= 0) return false;
        size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
        if (need > d_rgb_cap) {
            if (d_rgb) cudaFree(d_rgb);
            if (cudaMalloc(&d_rgb, need) != cudaSuccess) { d_rgb = nullptr; d_rgb_cap = 0; return false; }
            d_rgb_cap = need;
        }
        nvjpegImage_t dst{};
        dst.channel[0] = d_rgb;
        dst.pitch[0] = static_cast<size_t>(w) * 3;
        if (nvjpegDecode(nvjpeg, jpeg_state, data, size, NVJPEG_OUTPUT_RGBI, &dst, nullptr) != NVJPEG_STATUS_SUCCESS) {
            return false;
        }
        out.width = w;
        out.height = h;
        out.channels = 3;
        out.rgb.resize(need);
        if (cudaMemcpy(out.rgb.data(), d_rgb, need, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        return true;
    }
#endif

    CodecImpl() {
        libpng = ::dlopen("libpng16.so.16", RTLD_LAZY);
        if (!libpng) libpng = ::dlopen("libpng.so", RTLD_LAZY);
        if (libpng) {
            png_begin  = reinterpret_cast<fn_png_begin_mem>(::dlsym(libpng, "png_image_begin_read_from_memory"));
            png_finish = reinterpret_cast<fn_png_finish>(::dlsym(libpng, "png_image_finish_read"));
            png_free   = reinterpret_cast<fn_png_free>(::dlsym(libpng, "png_image_free"));
        }
        libwebp = ::dlopen("libwebp.so.7", RTLD_LAZY);
        if (!libwebp) libwebp = ::dlopen("libwebp.so", RTLD_LAZY);
        if (libwebp) {
            webp_decode = reinterpret_cast<fn_webp_decode_rgb>(::dlsym(libwebp, "WebPDecodeRGB"));
            webp_free   = reinterpret_cast<fn_webp_free>(::dlsym(libwebp, "WebPFree"));
        }
    }

    ~CodecImpl() {
#ifdef ANON_ENABLE_CUDA
        if (d_rgb) cudaFree(d_rgb);
        if (jpeg_state) nvjpegJpegStateDestroy(jpeg_state);
        if (nvjpeg) nvjpegDestroy(nvjpeg);
#endif
        if (libpng) ::dlclose(libpng);
        if (libwebp) ::dlclose(libwebp);
    }

    bool decode_png(const uint8_t* data, size_t size, DecodedImage& out) const {
        if (!png_begin || !png_finish || !png_free) return false;
        PngImageLite img{};
        img.version = 1; // PNG_IMAGE_VERSION
        if (!png_begin(&img, data, size)) return false;
        img.format = 2; // PNG_FORMAT_RGB
        out.width = static_cast<int>(img.width);
        out.height = static_cast<int>(img.height);
        out.channels = 3;
        out.rgb.resize(static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3);
        int ok = png_finish(&img, nullptr, out.rgb.data(), 0, nullptr);
        png_free(&img);
        return ok != 0;
    }

    bool decode_webp(const uint8_t* data, size_t size, DecodedImage& out) const {
        if (!webp_decode || !webp_free) return false;
        int w = 0, h = 0;
        uint8_t* rgb = webp_decode(data, size, &w, &h);
        if (!rgb || w <= 0 || h <= 0) {
            if (rgb) webp_free(rgb);
            return false;
        }
        out.width = w;
        out.height = h;
        out.channels = 3;
        size_t nb = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
        out.rgb.assign(rgb, rgb + nb);
        webp_free(rgb);
        return true;
    }
};

MediaLoader::MediaLoader() : impl_(new CodecImpl()) {}
MediaLoader::~MediaLoader() { delete impl_; }

void MediaLoader::register_decoder(CustomImageDecoderFn fn) {
    custom_decoders_.push_back(std::move(fn));
}

DecodedImage MediaLoader::decode_bytes(const uint8_t* data, size_t len) const {
    if (!data || len == 0) throw std::runtime_error("MediaLoader: empty image buffer");
    DecodedImage img;
    for (const auto& fn : custom_decoders_) {
        if (fn && fn(data, len, img) && !img.empty()) return img;
    }
    if (len < 12) throw std::runtime_error("MediaLoader: image buffer too small");
    if (data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        if (impl_->decode_png(data, len, img)) return img;
        throw std::runtime_error("MediaLoader: PNG decode failed (check libpng16.so.16)");
    }
    if (data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
        data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P') {
        if (impl_->decode_webp(data, len, img)) return img;
        throw std::runtime_error("MediaLoader: WebP decode failed (check libwebp.so.7)");
    }
    if (data[0] == 0xFF && data[1] == 0xD8) {
#ifdef ANON_ENABLE_CUDA
        if (impl_->decode_jpeg_nvjpeg(data, len, img)) return img;
#endif
        throw std::runtime_error("MediaLoader: JPEG decode requires CUDA=1 (nvJPEG) or a registered custom decoder");
    }
    throw std::runtime_error("MediaLoader: unsupported image magic (expected PNG / WebP / JPEG)");
}

DecodedImage MediaLoader::load_file(const std::string& file_path) const {
    auto bytes = load_file_bytes(file_path);
    return decode_bytes(bytes.data(), bytes.size());
}

std::vector<DecodedImage> MediaLoader::load_files_batch(
    const std::vector<std::string>& paths, int num_threads) const {
    const size_t N = paths.size();
    std::vector<DecodedImage> out(N);
    if (N == 0) return out;
    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(N)));
    if (nt == 1) {
        for (size_t i = 0; i < N; ++i) out[i] = load_file(paths[i]);
        return out;
    }
    std::atomic<size_t> cursor{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= N) break;
                out[idx] = load_file(paths[idx]);
            }
        });
    }
    for (auto& th : pool) th.join();
    return out;
}

} // namespace anon
