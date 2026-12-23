#pragma once

#include "cytexyr/core/PixelFormat.h"
#include "cytexyr/core/Types.h"

#include <cstddef>
#include <cstdint>

// Constants shared by the DDS / KTX2 readers (Runtime) and writers (ImageIo).

namespace cytexyr::detail {

// --- KTX2 ---
inline constexpr std::uint8_t kKtx2Identifier[12] = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32,
                                                     0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};
inline constexpr std::uint32_t kKtx2HeaderSize = 80;
inline constexpr std::uint32_t kKtx2LevelEntrySize = 24;

// Khronos Data Format: color models / primaries / transfer functions.
inline constexpr std::uint8_t kDfModelRgbsda = 1;
inline constexpr std::uint8_t kDfModelBc1a = 128;
inline constexpr std::uint8_t kDfModelBc3 = 130;
inline constexpr std::uint8_t kDfModelBc4 = 131;
inline constexpr std::uint8_t kDfModelBc5 = 132;
inline constexpr std::uint8_t kDfModelBc6h = 133;
inline constexpr std::uint8_t kDfModelBc7 = 134;
inline constexpr std::uint8_t kDfModelAstc = 162;

inline constexpr std::uint8_t kDfPrimariesUnspecified = 0;
inline constexpr std::uint8_t kDfPrimariesBt709 = 1;
inline constexpr std::uint8_t kDfPrimariesBt2020 = 4;
inline constexpr std::uint8_t kDfPrimariesAces = 6;   // AP0
inline constexpr std::uint8_t kDfPrimariesAcesCc = 7; // AP1 (ACEScg / ACEScc primaries)
inline constexpr std::uint8_t kDfPrimariesDisplayP3 = 10;

inline constexpr std::uint8_t kDfTransferLinear = 1;
inline constexpr std::uint8_t kDfTransferSrgb = 2;

inline constexpr std::uint8_t kDfSampleLinear = 0x10;
inline constexpr std::uint8_t kDfSampleExponent = 0x20;
inline constexpr std::uint8_t kDfSampleSigned = 0x40;
inline constexpr std::uint8_t kDfSampleFloat = 0x80;

inline constexpr const char* kKtx2KeyColorSpace = "CyTexyr.colorSpace";
inline constexpr const char* kKtx2KeyUsage = "CyTexyr.usage";

// --- DDS ---
inline constexpr std::uint32_t kDdsMagic = 0x20534444u; // "DDS "
inline constexpr std::uint32_t kDdsHeaderSize = 124;
inline constexpr std::uint32_t kDdsDx10Size = 20;

inline constexpr std::uint32_t kDdsdCaps = 0x1;
inline constexpr std::uint32_t kDdsdHeight = 0x2;
inline constexpr std::uint32_t kDdsdWidth = 0x4;
inline constexpr std::uint32_t kDdsdPitch = 0x8;
inline constexpr std::uint32_t kDdsdPixelFormat = 0x1000;
inline constexpr std::uint32_t kDdsdMipmapCount = 0x20000;
inline constexpr std::uint32_t kDdsdLinearSize = 0x80000;
inline constexpr std::uint32_t kDdsdDepth = 0x800000;

inline constexpr std::uint32_t kDdpfAlphaPixels = 0x1;
inline constexpr std::uint32_t kDdpfAlpha = 0x2;
inline constexpr std::uint32_t kDdpfFourCC = 0x4;
inline constexpr std::uint32_t kDdpfRgb = 0x40;
inline constexpr std::uint32_t kDdpfLuminance = 0x20000;

inline constexpr std::uint32_t kDdsCapsComplex = 0x8;
inline constexpr std::uint32_t kDdsCapsTexture = 0x1000;
inline constexpr std::uint32_t kDdsCapsMipmap = 0x400000;
inline constexpr std::uint32_t kDdsCaps2Cubemap = 0x200;
inline constexpr std::uint32_t kDdsCaps2AllFaces = 0xFC00;
inline constexpr std::uint32_t kDdsCaps2Volume = 0x200000;

inline constexpr std::uint32_t kDdsDimTexture1D = 2;
inline constexpr std::uint32_t kDdsDimTexture2D = 3;
inline constexpr std::uint32_t kDdsDimTexture3D = 4;
inline constexpr std::uint32_t kDdsMiscTextureCube = 0x4;

/// Fills the unused byte of 32-bit texels stored without alpha.
inline void setOpaqueAlpha8(std::uint8_t* texels, std::size_t bytes) noexcept {
    for (std::size_t i = 3; i < bytes; i += 4) {
        texels[i] = 255;
    }
}

[[nodiscard]] constexpr std::uint32_t fourCC(char a, char b, char c, char d) noexcept {
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(a)) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b)) << 8u) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c)) << 16u) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(d)) << 24u);
}

// Sanity limits applied by every reader (defends against hostile headers).
inline constexpr std::uint32_t kMaxDimension = 65536;
inline constexpr std::uint32_t kMaxLayers = 65536;
inline constexpr std::uint32_t kMaxMips = 17;

/// Whether the layers, the depth and the shape of a texture agree with its dimension (the rules of
/// `Image`). The runtime is told a cube has six square faces: it must be true.
[[nodiscard]] constexpr bool dimensionAgrees(TextureDimension dimension, const Extent3D& extent, std::uint32_t layers) noexcept {
    switch (dimension) {
    case TextureDimension::texture2D:
        return layers == 1 && extent.depth == 1;
    case TextureDimension::texture2DArray:
        return extent.depth == 1;
    case TextureDimension::textureCube:
        return layers == 6 && extent.depth == 1 && extent.width == extent.height;
    case TextureDimension::textureCubeArray:
        return layers % 6 == 0 && extent.depth == 1 && extent.width == extent.height;
    case TextureDimension::texture3D:
        return layers == 1;
    default:
        return false;
    }
}

} // namespace cytexyr::detail
