#pragma once

#include "cytexyr/core/Status.h"
#include "cytexyr/imageio/Image.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cytexyr {

enum class ImageFileFormat : std::uint8_t {
    automatic = 0, ///< From the file extension (save) or the magic bytes (load).
    png,
    jpg,
    tga,
    bmp,
    hdr, ///< Radiance RGBE.
    exr, ///< OpenEXR (half / float).
    dds,
    ktx2,
    cytex,
};

[[nodiscard]] const char* imageFileFormatName(ImageFileFormat f) noexcept;
/// From the extension (".png", ".KTX2"...). `automatic` when unknown.
[[nodiscard]] ImageFileFormat imageFileFormatFromPath(const std::filesystem::path& path) noexcept;
/// From magic bytes. `automatic` when unknown.
[[nodiscard]] ImageFileFormat detectImageFileFormat(std::span<const std::uint8_t> bytes) noexcept;

enum class ExrPixelType : std::uint8_t {
    half = 0,
    float32 = 1,
};

struct ImageLoadOptions {
    ImageFileFormat format = ImageFileFormat::automatic;
    /// Replaces the color space deduced from the file (8/16-bit -> srgb, HDR/EXR -> linear,
    /// DDS/KTX2 -> container metadata). A DDS without DX10 header (DXT1, DXT5, RGBA8...) does not
    /// state it: srgb is assumed when `usage` is albedo or ui, linear otherwise.
    bool overrideColorSpace = false;
    ColorSpace colorSpace = ColorSpace::srgb;
    TextureUsage usage = TextureUsage::albedo;
    /// PNG/JPG/TGA/BMP/HDR: always expand to 4 channels (gray -> RGB replicated).
    bool forceRgba = false;
};

struct ImageSaveOptions {
    ImageFileFormat format = ImageFileFormat::automatic;
    int jpegQuality = 95;
    ExrPixelType exrPixelType = ExrPixelType::half;
    bool exrCompress = true; ///< ZIP compression (lossless).
};

/// Loads PNG, JPG, TGA, BMP, HDR, EXR, DDS, KTX2 and `.cytex` (all mips/layers for containers).
/// 8-bit sources load as r8/rgba8, 16-bit PNG as r16/rgba16, HDR as rgba32f, EXR as
/// rgba16f/rgba32f (or r16f/r32f for single-channel files) keeping the stored precision.
[[nodiscard]] Status loadImage(const std::filesystem::path& path, Image& out,
                               const ImageLoadOptions& options = {});
[[nodiscard]] Status loadImageFromMemory(std::span<const std::uint8_t> bytes, Image& out,
                                         const ImageLoadOptions& options = {});

/// Saves an image. PNG/JPG/TGA/BMP/HDR/EXR store mip 0 of layer 0 of a 2D image (8-bit for
/// LDR formats, values are quantized as stored — apply `encodeTransfer` first if needed).
/// DDS and KTX2 store every layer, face and mip in any format (including BCn; ASTC: KTX2 only).
/// The format is written as is, and is all a DDS tells about the color space: an sRGB `rgba8Unorm`
/// image reads back as linear, an `rgba8Srgb` one as sRGB. KTX2 keeps the color space in both cases.
[[nodiscard]] Status saveImage(const std::filesystem::path& path, const Image& image,
                               const ImageSaveOptions& options = {});
[[nodiscard]] Status saveImageToMemory(const Image& image, ImageFileFormat format,
                                       std::vector<std::uint8_t>& out,
                                       const ImageSaveOptions& options = {});

/// Reads a whole file into memory.
[[nodiscard]] Status readFileBytes(const std::filesystem::path& path, std::vector<std::uint8_t>& out);
/// Writes bytes to a file (truncating).
[[nodiscard]] Status writeFileBytes(const std::filesystem::path& path,
                                    std::span<const std::uint8_t> bytes);

} // namespace cytexyr
