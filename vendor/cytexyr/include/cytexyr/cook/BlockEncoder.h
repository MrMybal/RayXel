#pragma once

#include "cytexyr/core/JobSystem.h"
#include "cytexyr/core/PixelFormat.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/imageio/Image.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cytexyr {

enum class EncodeQuality : std::uint8_t {
    fast = 0,
    normal = 1,
    high = 2,
};

struct BlockEncodeSettings {
    EncodeQuality quality = EncodeQuality::normal;
    /// Perceptual (luma-weighted) error metric for color data. When unset, chosen automatically:
    /// on for sRGB formats, off for UNORM / data.
    bool perceptual = false;
    bool perceptualAuto = true;
    /// Job system used to encode block rows in parallel. Output is bit-identical for any
    /// number of threads (blocks are independent and written to fixed offsets).
    IJobSystem* jobs = nullptr;
};

/// Encoder backends compiled in this build.
[[nodiscard]] bool isAstcEncoderAvailable() noexcept;
/// True when `format` can be produced by `encodeSurface` in this build.
[[nodiscard]] bool canEncodeFormat(PixelFormat format) noexcept;

/// Encodes one RGBA float surface (w x h, row-major, 4 floats per texel). Values are encoded
/// as stored (the caller applies the transfer function first: sRGB formats expect sRGB-encoded
/// values in [0, 1], BC6H expects linear HDR values, BC4 reads R, BC5 reads R and G).
/// Partial edge blocks replicate the last row / column.
[[nodiscard]] Status encodeSurface(const float* rgba, std::uint32_t width, std::uint32_t height,
                                   PixelFormat format, const BlockEncodeSettings& settings,
                                   std::vector<std::uint8_t>& out);

/// Decodes one block-compressed surface to RGBA float (BC1-BC7 via bcdec, ASTC via
/// astc-encoder when enabled). BC4 -> (r, 0, 0, 1), BC5 -> (r, g, 0, 1), BC6H -> (r, g, b, 1).
[[nodiscard]] Status decodeSurface(const std::uint8_t* blocks, std::size_t blockBytes,
                                   std::uint32_t width, std::uint32_t height, PixelFormat format,
                                   std::vector<float>& rgbaOut);

/// Encodes every subresource of an rgba32Float image to `format`.
[[nodiscard]] Status encodeImage(const Image& source, PixelFormat format,
                                 const BlockEncodeSettings& settings, Image& out);

/// Decodes every subresource of a block-compressed image to rgba32Float (uncompressed inputs are
/// converted).
[[nodiscard]] Status decodeImage(const Image& source, Image& out);

/// Single 4x4 BC6H block (unsigned or signed half float). `rgb` = 16 texels x 3 floats.
void encodeBc6hBlock(const float rgb[48], bool isSigned, EncodeQuality quality,
                     std::uint8_t outBlock[16]) noexcept;

struct ErrorMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double psnr = 0.0;   ///< dB, relative to `peak` (99 when identical).
    double maxAbs = 0.0;
    std::uint64_t samples = 0;
};

/// Compares mip 0 / layer 0 of two rgba32Float images on the channels set in `channelMask`
/// (bit 0 = R ... bit 3 = A).
[[nodiscard]] ErrorMetrics computeErrorMetrics(const Image& reference, const Image& test,
                                               std::uint32_t channelMask = 0x7u, double peak = 1.0);

} // namespace cytexyr
