#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace anon {

// ============================================================================
// High-Performance Raw Binary Media Loader (ZERO Base64 overhead!)
// Directly extracted from our production `mc_image.cu` codec stack:
//   - Raw compressed bytes from disk (`load_file_bytes`) or in-memory buffer
//   - Magic-byte dispatch to `dlopen("libpng16.so.16")`, `dlopen("libwebp.so.7")`,
//     and lazy-initialized `nvJPEG` (when built with ANON_ENABLE_CUDA)
//   - Custom decoder hook for any additional format
// ============================================================================
struct DecodedImage {
    int width = 0;
    int height = 0;
    int channels = 3; // RGB interleaved uint8
    std::vector<uint8_t> rgb;

    bool empty() const { return rgb.empty() || width <= 0 || height <= 0; }
};

using CustomImageDecoderFn = std::function<bool(const uint8_t* bytes, size_t len, DecodedImage& out)>;

// Read raw file bytes directly from disk (supports optional `file://` prefix)
std::vector<uint8_t> load_file_bytes(const std::string& file_path);

class MediaLoader {
public:
    MediaLoader();
    ~MediaLoader();
    MediaLoader(const MediaLoader&) = delete;
    MediaLoader& operator=(const MediaLoader&) = delete;

    // Register optional custom decoder tried before built-in PNG/WebP/nvJPEG codecs
    void register_decoder(CustomImageDecoderFn fn);

    // Decode raw compressed image bytes (PNG via libpng16, WebP via libwebp, JPEG via lazy nvJPEG)
    DecodedImage decode_bytes(const uint8_t* bytes, size_t len) const;

    // Convenience: read local file and decode directly to RGB
    DecodedImage load_file(const std::string& file_path) const;

    // Multi-threaded parallel batch load from local paths or raw byte buffers
    std::vector<DecodedImage> load_files_batch(const std::vector<std::string>& paths, int num_threads = 4) const;

private:
    struct CodecImpl;
    CodecImpl* impl_ = nullptr;
    std::vector<CustomImageDecoderFn> custom_decoders_;
};

} // namespace anon
