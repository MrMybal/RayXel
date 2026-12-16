#pragma once

#include <cstddef>
#include <cstdint>

namespace cytexyr {

/// GPU-agnostic pixel formats. Values are serialized in `.cytex` headers (never renumber).
enum class PixelFormat : std::uint32_t {
    unknown = 0,

    // Uncompressed, 8-bit.
    r8Unorm = 1,
    rg8Unorm = 2,
    rgba8Unorm = 3,
    rgba8Srgb = 4,
    bgra8Unorm = 5,
    bgra8Srgb = 6,

    // Uncompressed, 16-bit integer.
    r16Unorm = 10,
    rg16Unorm = 11,
    rgba16Unorm = 12,

    // Uncompressed, half float.
    r16Float = 20,
    rg16Float = 21,
    rgba16Float = 22,

    // Uncompressed, float.
    r32Float = 30,
    rg32Float = 31,
    rgba32Float = 32,

    // Block compressed (BCn, 4x4 blocks).
    bc1RgbaUnorm = 100,
    bc1RgbaSrgb = 101,
    bc3Unorm = 102,
    bc3Srgb = 103,
    bc4Unorm = 104,
    bc4Snorm = 105,
    bc5Unorm = 106,
    bc5Snorm = 107,
    bc6hUfloat = 108,
    bc6hSfloat = 109,
    bc7Unorm = 110,
    bc7Srgb = 111,

    // ASTC (16-byte blocks).
    astc4x4Unorm = 200,
    astc4x4Srgb = 201,
    astc4x4Float = 202,
    astc5x5Unorm = 203,
    astc5x5Srgb = 204,
    astc5x5Float = 205,
    astc6x6Unorm = 206,
    astc6x6Srgb = 207,
    astc6x6Float = 208,
    astc8x8Unorm = 209,
    astc8x8Srgb = 210,
    astc8x8Float = 211,
};

/// Storage type of one channel of an uncompressed texel.
enum class ChannelType : std::uint8_t {
    unorm8 = 0,
    unorm16 = 1,
    float16 = 2,
    float32 = 3,
    block = 4, ///< Block-compressed: channels are not individually addressable.
};

enum class BlockFamily : std::uint8_t {
    none = 0,
    bc1,
    bc3,
    bc4,
    bc5,
    bc6h,
    bc7,
    astc,
};

struct PixelFormatInfo {
    PixelFormat format = PixelFormat::unknown;
    const char* name = "unknown";
    std::uint8_t blockWidth = 1;
    std::uint8_t blockHeight = 1;
    std::uint8_t blockDepth = 1;
    std::uint8_t bytesPerBlock = 0; ///< Bytes per texel for uncompressed formats.
    std::uint8_t channelCount = 0;
    ChannelType channelType = ChannelType::unorm8;
    BlockFamily family = BlockFamily::none;
    bool compressed = false;
    bool srgb = false;
    bool floatingPoint = false;
    bool signedValues = false;
    bool bgrOrder = false;
    std::uint32_t vkFormat = 0;   ///< VkFormat numeric value (KTX2), 0 if none.
    std::uint32_t dxgiFormat = 0; ///< DXGI_FORMAT numeric value (DDS DX10), 0 if none.
};

namespace detail {

// clang-format off
inline constexpr PixelFormatInfo kPixelFormatTable[] = {
    //  format                       name              bw bh bd bytes ch  channelType           family               cmp    srgb   float  signed bgr    vk   dxgi
    {PixelFormat::unknown,       "unknown",         1, 1, 1,  0, 0, ChannelType::unorm8,  BlockFamily::none, false, false, false, false, false,   0,  0},
    {PixelFormat::r8Unorm,       "r8_unorm",        1, 1, 1,  1, 1, ChannelType::unorm8,  BlockFamily::none, false, false, false, false, false,   9, 61},
    {PixelFormat::rg8Unorm,      "rg8_unorm",       1, 1, 1,  2, 2, ChannelType::unorm8,  BlockFamily::none, false, false, false, false, false,  16, 49},
    {PixelFormat::rgba8Unorm,    "rgba8_unorm",     1, 1, 1,  4, 4, ChannelType::unorm8,  BlockFamily::none, false, false, false, false, false,  37, 28},
    {PixelFormat::rgba8Srgb,     "rgba8_srgb",      1, 1, 1,  4, 4, ChannelType::unorm8,  BlockFamily::none, false, true,  false, false, false,  43, 29},
    {PixelFormat::bgra8Unorm,    "bgra8_unorm",     1, 1, 1,  4, 4, ChannelType::unorm8,  BlockFamily::none, false, false, false, false, true,   44, 87},
    {PixelFormat::bgra8Srgb,     "bgra8_srgb",      1, 1, 1,  4, 4, ChannelType::unorm8,  BlockFamily::none, false, true,  false, false, true,   50, 91},
    {PixelFormat::r16Unorm,      "r16_unorm",       1, 1, 1,  2, 1, ChannelType::unorm16, BlockFamily::none, false, false, false, false, false,  70, 56},
    {PixelFormat::rg16Unorm,     "rg16_unorm",      1, 1, 1,  4, 2, ChannelType::unorm16, BlockFamily::none, false, false, false, false, false,  77, 35},
    {PixelFormat::rgba16Unorm,   "rgba16_unorm",    1, 1, 1,  8, 4, ChannelType::unorm16, BlockFamily::none, false, false, false, false, false,  91, 11},
    {PixelFormat::r16Float,      "r16_float",       1, 1, 1,  2, 1, ChannelType::float16, BlockFamily::none, false, false, true,  true,  false,  76, 54},
    {PixelFormat::rg16Float,     "rg16_float",      1, 1, 1,  4, 2, ChannelType::float16, BlockFamily::none, false, false, true,  true,  false,  83, 34},
    {PixelFormat::rgba16Float,   "rgba16_float",    1, 1, 1,  8, 4, ChannelType::float16, BlockFamily::none, false, false, true,  true,  false,  97, 10},
    {PixelFormat::r32Float,      "r32_float",       1, 1, 1,  4, 1, ChannelType::float32, BlockFamily::none, false, false, true,  true,  false, 100, 41},
    {PixelFormat::rg32Float,     "rg32_float",      1, 1, 1,  8, 2, ChannelType::float32, BlockFamily::none, false, false, true,  true,  false, 103, 16},
    {PixelFormat::rgba32Float,   "rgba32_float",    1, 1, 1, 16, 4, ChannelType::float32, BlockFamily::none, false, false, true,  true,  false, 109,  2},
    {PixelFormat::bc1RgbaUnorm,  "bc1_rgba_unorm",  4, 4, 1,  8, 4, ChannelType::block,   BlockFamily::bc1,  true,  false, false, false, false, 133, 71},
    {PixelFormat::bc1RgbaSrgb,   "bc1_rgba_srgb",   4, 4, 1,  8, 4, ChannelType::block,   BlockFamily::bc1,  true,  true,  false, false, false, 134, 72},
    {PixelFormat::bc3Unorm,      "bc3_unorm",       4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::bc3,  true,  false, false, false, false, 137, 77},
    {PixelFormat::bc3Srgb,       "bc3_srgb",        4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::bc3,  true,  true,  false, false, false, 138, 78},
    {PixelFormat::bc4Unorm,      "bc4_unorm",       4, 4, 1,  8, 1, ChannelType::block,   BlockFamily::bc4,  true,  false, false, false, false, 139, 80},
    {PixelFormat::bc4Snorm,      "bc4_snorm",       4, 4, 1,  8, 1, ChannelType::block,   BlockFamily::bc4,  true,  false, false, true,  false, 140, 81},
    {PixelFormat::bc5Unorm,      "bc5_unorm",       4, 4, 1, 16, 2, ChannelType::block,   BlockFamily::bc5,  true,  false, false, false, false, 141, 83},
    {PixelFormat::bc5Snorm,      "bc5_snorm",       4, 4, 1, 16, 2, ChannelType::block,   BlockFamily::bc5,  true,  false, false, true,  false, 142, 84},
    {PixelFormat::bc6hUfloat,    "bc6h_ufloat",     4, 4, 1, 16, 3, ChannelType::block,   BlockFamily::bc6h, true,  false, true,  false, false, 143, 95},
    {PixelFormat::bc6hSfloat,    "bc6h_sfloat",     4, 4, 1, 16, 3, ChannelType::block,   BlockFamily::bc6h, true,  false, true,  true,  false, 144, 96},
    {PixelFormat::bc7Unorm,      "bc7_unorm",       4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::bc7,  true,  false, false, false, false, 145, 98},
    {PixelFormat::bc7Srgb,       "bc7_srgb",        4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::bc7,  true,  true,  false, false, false, 146, 99},
    {PixelFormat::astc4x4Unorm,  "astc_4x4_unorm",  4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, false, false, false, 157,  0},
    {PixelFormat::astc4x4Srgb,   "astc_4x4_srgb",   4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  true,  false, false, false, 158,  0},
    {PixelFormat::astc4x4Float,  "astc_4x4_float",  4, 4, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, true,  true,  false, 1000066000u, 0},
    {PixelFormat::astc5x5Unorm,  "astc_5x5_unorm",  5, 5, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, false, false, false, 161,  0},
    {PixelFormat::astc5x5Srgb,   "astc_5x5_srgb",   5, 5, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  true,  false, false, false, 162,  0},
    {PixelFormat::astc5x5Float,  "astc_5x5_float",  5, 5, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, true,  true,  false, 1000066002u, 0},
    {PixelFormat::astc6x6Unorm,  "astc_6x6_unorm",  6, 6, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, false, false, false, 165,  0},
    {PixelFormat::astc6x6Srgb,   "astc_6x6_srgb",   6, 6, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  true,  false, false, false, 166,  0},
    {PixelFormat::astc6x6Float,  "astc_6x6_float",  6, 6, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, true,  true,  false, 1000066004u, 0},
    {PixelFormat::astc8x8Unorm,  "astc_8x8_unorm",  8, 8, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, false, false, false, 171,  0},
    {PixelFormat::astc8x8Srgb,   "astc_8x8_srgb",   8, 8, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  true,  false, false, false, 172,  0},
    {PixelFormat::astc8x8Float,  "astc_8x8_float",  8, 8, 1, 16, 4, ChannelType::block,   BlockFamily::astc, true,  false, true,  true,  false, 1000066007u, 0},
};
// clang-format on

} // namespace detail

/// Every format known to the library (including `unknown` at index 0).
[[nodiscard]] constexpr std::size_t pixelFormatCount() noexcept {
    return sizeof(detail::kPixelFormatTable) / sizeof(detail::kPixelFormatTable[0]);
}

[[nodiscard]] constexpr const PixelFormatInfo& pixelFormatInfoAt(std::size_t index) noexcept {
    return detail::kPixelFormatTable[index < pixelFormatCount() ? index : 0];
}

[[nodiscard]] constexpr const PixelFormatInfo& pixelFormatInfo(PixelFormat format) noexcept {
    for (const PixelFormatInfo& info : detail::kPixelFormatTable) {
        if (info.format == format) {
            return info;
        }
    }
    return detail::kPixelFormatTable[0];
}

[[nodiscard]] constexpr bool isKnownPixelFormat(PixelFormat format) noexcept {
    return format != PixelFormat::unknown && pixelFormatInfo(format).format == format;
}

[[nodiscard]] constexpr bool isCompressedFormat(PixelFormat format) noexcept {
    return pixelFormatInfo(format).compressed;
}

[[nodiscard]] constexpr bool isSrgbFormat(PixelFormat format) noexcept {
    return pixelFormatInfo(format).srgb;
}

/// Number of blocks covering `texels` along one axis.
[[nodiscard]] constexpr std::uint32_t blockCount(std::uint32_t texels,
                                                 std::uint32_t blockSize) noexcept {
    return blockSize == 0u ? 0u : (texels + blockSize - 1u) / blockSize;
}

/// Bytes of one row of blocks (or texels) of a surface.
[[nodiscard]] constexpr std::uint64_t surfaceRowPitch(PixelFormat format,
                                                      std::uint32_t width) noexcept {
    const PixelFormatInfo& info = pixelFormatInfo(format);
    return static_cast<std::uint64_t>(blockCount(width, info.blockWidth)) * info.bytesPerBlock;
}

/// Exact byte size of one subresource (one mip of one layer, all depth slices).
[[nodiscard]] constexpr std::uint64_t surfaceByteSize(PixelFormat format, std::uint32_t width,
                                                      std::uint32_t height,
                                                      std::uint32_t depth = 1) noexcept {
    const PixelFormatInfo& info = pixelFormatInfo(format);
    return static_cast<std::uint64_t>(blockCount(width, info.blockWidth)) *
           blockCount(height, info.blockHeight) * blockCount(depth, info.blockDepth) *
           info.bytesPerBlock;
}

[[nodiscard]] constexpr PixelFormat pixelFormatFromVkFormat(std::uint32_t vkFormat) noexcept {
    if (vkFormat == 0u) {
        return PixelFormat::unknown;
    }
    for (const PixelFormatInfo& info : detail::kPixelFormatTable) {
        if (info.vkFormat == vkFormat) {
            return info.format;
        }
    }
    // VK_FORMAT_BC1_RGB_UNORM_BLOCK / SRGB alias onto the RGBA variants (same bits).
    if (vkFormat == 131u) {
        return PixelFormat::bc1RgbaUnorm;
    }
    if (vkFormat == 132u) {
        return PixelFormat::bc1RgbaSrgb;
    }
    return PixelFormat::unknown;
}

[[nodiscard]] constexpr PixelFormat pixelFormatFromDxgiFormat(std::uint32_t dxgiFormat) noexcept {
    if (dxgiFormat == 0u) {
        return PixelFormat::unknown;
    }
    for (const PixelFormatInfo& info : detail::kPixelFormatTable) {
        if (info.dxgiFormat == dxgiFormat) {
            return info.format;
        }
    }
    return PixelFormat::unknown;
}

/// sRGB-encoded sibling of a format (identity when none exists).
[[nodiscard]] constexpr PixelFormat toSrgbFormat(PixelFormat format) noexcept {
    switch (format) {
    case PixelFormat::rgba8Unorm:
        return PixelFormat::rgba8Srgb;
    case PixelFormat::bgra8Unorm:
        return PixelFormat::bgra8Srgb;
    case PixelFormat::bc1RgbaUnorm:
        return PixelFormat::bc1RgbaSrgb;
    case PixelFormat::bc3Unorm:
        return PixelFormat::bc3Srgb;
    case PixelFormat::bc7Unorm:
        return PixelFormat::bc7Srgb;
    case PixelFormat::astc4x4Unorm:
        return PixelFormat::astc4x4Srgb;
    case PixelFormat::astc5x5Unorm:
        return PixelFormat::astc5x5Srgb;
    case PixelFormat::astc6x6Unorm:
        return PixelFormat::astc6x6Srgb;
    case PixelFormat::astc8x8Unorm:
        return PixelFormat::astc8x8Srgb;
    default:
        return format;
    }
}

/// Linear (UNORM) sibling of an sRGB format (identity otherwise).
[[nodiscard]] constexpr PixelFormat toLinearFormat(PixelFormat format) noexcept {
    switch (format) {
    case PixelFormat::rgba8Srgb:
        return PixelFormat::rgba8Unorm;
    case PixelFormat::bgra8Srgb:
        return PixelFormat::bgra8Unorm;
    case PixelFormat::bc1RgbaSrgb:
        return PixelFormat::bc1RgbaUnorm;
    case PixelFormat::bc3Srgb:
        return PixelFormat::bc3Unorm;
    case PixelFormat::bc7Srgb:
        return PixelFormat::bc7Unorm;
    case PixelFormat::astc4x4Srgb:
        return PixelFormat::astc4x4Unorm;
    case PixelFormat::astc5x5Srgb:
        return PixelFormat::astc5x5Unorm;
    case PixelFormat::astc6x6Srgb:
        return PixelFormat::astc6x6Unorm;
    case PixelFormat::astc8x8Srgb:
        return PixelFormat::astc8x8Unorm;
    default:
        return format;
    }
}

/// Uncompressed format with `channels` channels of `type` (unknown when unsupported).
[[nodiscard]] constexpr PixelFormat uncompressedFormat(ChannelType type,
                                                       std::uint32_t channels) noexcept {
    switch (type) {
    case ChannelType::unorm8:
        return channels == 1 ? PixelFormat::r8Unorm
               : channels == 2 ? PixelFormat::rg8Unorm
               : channels == 4 ? PixelFormat::rgba8Unorm
                               : PixelFormat::unknown;
    case ChannelType::unorm16:
        return channels == 1 ? PixelFormat::r16Unorm
               : channels == 2 ? PixelFormat::rg16Unorm
               : channels == 4 ? PixelFormat::rgba16Unorm
                               : PixelFormat::unknown;
    case ChannelType::float16:
        return channels == 1 ? PixelFormat::r16Float
               : channels == 2 ? PixelFormat::rg16Float
               : channels == 4 ? PixelFormat::rgba16Float
                               : PixelFormat::unknown;
    case ChannelType::float32:
        return channels == 1 ? PixelFormat::r32Float
               : channels == 2 ? PixelFormat::rg32Float
               : channels == 4 ? PixelFormat::rgba32Float
                               : PixelFormat::unknown;
    default:
        return PixelFormat::unknown;
    }
}

[[nodiscard]] const char* pixelFormatName(PixelFormat format) noexcept;

/// Parses names produced by `pixelFormatName` ("bc7_srgb"...). Returns unknown on failure.
[[nodiscard]] PixelFormat pixelFormatFromName(const char* name) noexcept;

} // namespace cytexyr
