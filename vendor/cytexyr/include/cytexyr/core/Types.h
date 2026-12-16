#pragma once

#include <cstdint>

namespace cytexyr {

/// RGB primaries of a color encoding.
enum class ColorPrimaries : std::uint8_t {
    rec709 = 0,    ///< sRGB / Rec.709 / BT.709 primaries, D65 white.
    acesAp1 = 1,   ///< ACEScg (AP1) primaries, ACES white (~D60).
    rec2020 = 2,   ///< BT.2020 primaries, D65 white.
    displayP3 = 3, ///< DCI-P3 primaries with D65 white (Display P3).
};

/// Transfer function (OETF/EOTF) of a color encoding.
enum class TransferFunction : std::uint8_t {
    linear = 0,
    srgb = 1, ///< IEC 61966-2-1 piecewise curve (also used by Display P3).
};

/// Explicit color encoding carried by every `Image` and `TextureAsset`.
/// Values are stable: they are serialized in `.cytex` headers.
enum class ColorSpace : std::uint8_t {
    linear = 0,          ///< Scene-linear Rec.709 primaries (a.k.a. "Linear sRGB", Rec.709 linear).
    srgb = 1,            ///< Rec.709 primaries, sRGB transfer.
    acesCg = 2,          ///< ACEScg: linear AP1.
    rec2020 = 3,         ///< Linear Rec.2020.
    displayP3 = 4,       ///< Display P3: P3-D65 primaries, sRGB transfer.
    displayP3Linear = 5, ///< Linear P3-D65.
    data = 6,            ///< Non-color data (normals, masks, roughness...): never converted.
};

[[nodiscard]] constexpr ColorPrimaries colorPrimariesOf(ColorSpace cs) noexcept {
    switch (cs) {
    case ColorSpace::acesCg:
        return ColorPrimaries::acesAp1;
    case ColorSpace::rec2020:
        return ColorPrimaries::rec2020;
    case ColorSpace::displayP3:
    case ColorSpace::displayP3Linear:
        return ColorPrimaries::displayP3;
    default:
        return ColorPrimaries::rec709;
    }
}

[[nodiscard]] constexpr TransferFunction transferFunctionOf(ColorSpace cs) noexcept {
    return (cs == ColorSpace::srgb || cs == ColorSpace::displayP3) ? TransferFunction::srgb
                                                                     : TransferFunction::linear;
}

/// Linear counterpart of a color space (same primaries, linear transfer).
[[nodiscard]] constexpr ColorSpace linearColorSpaceOf(ColorSpace cs) noexcept {
    switch (cs) {
    case ColorSpace::srgb:
        return ColorSpace::linear;
    case ColorSpace::displayP3:
        return ColorSpace::displayP3Linear;
    default:
        return cs;
    }
}

[[nodiscard]] const char* colorSpaceName(ColorSpace cs) noexcept;
/// Parses names produced by `colorSpaceName`. Returns false on failure.
[[nodiscard]] bool parseColorSpaceName(const char* name, ColorSpace& out) noexcept;

/// Texture shape. Values are serialized in `.cytex` headers.
enum class TextureDimension : std::uint8_t {
    texture2D = 0,
    textureCube = 1,      ///< 6 faces (+X, -X, +Y, -Y, +Z, -Z), stored as 6 array layers.
    texture2DArray = 2,
    textureCubeArray = 3, ///< 6 * N layers.
    texture3D = 4,        ///< Volume: `depth` slices per mip, single layer.
};

[[nodiscard]] const char* textureDimensionName(TextureDimension d) noexcept;

/// Number of faces per array element (6 for cube / cube array, 1 otherwise).
[[nodiscard]] constexpr std::uint32_t facesPerElement(TextureDimension d) noexcept {
    return (d == TextureDimension::textureCube || d == TextureDimension::textureCubeArray) ? 6u
                                                                                          : 1u;
}

/// Semantic usage, drives automatic block-format selection and mip processing.
enum class TextureUsage : std::uint8_t {
    albedo = 0,
    normalMap = 1,
    ormMetallicRoughness = 2, ///< R = ambient occlusion, G = roughness, B = metallic.
    hdrEnvironment = 3,
    mask = 4,                 ///< Single channel (height, AO, opacity...).
    ui = 5,
    lut3D = 6,
    roughness = 7,
    generic = 8,
};

[[nodiscard]] const char* textureUsageName(TextureUsage u) noexcept;
/// Parses names produced by `textureUsageName`. Returns false on failure.
[[nodiscard]] bool parseTextureUsageName(const char* name, TextureUsage& out) noexcept;

enum class TargetPlatform : std::uint8_t {
    pc = 0,      ///< Desktop GPUs: BCn.
    android = 1, ///< Mobile GPUs: ASTC.
    apple = 2,   ///< macOS / iOS (Apple silicon): ASTC.
};

/// Cubemap face order (D3D / Vulkan convention).
enum class CubeFace : std::uint8_t {
    positiveX = 0,
    negativeX = 1,
    positiveY = 2,
    negativeY = 3,
    positiveZ = 4,
    negativeZ = 5,
};

struct Extent3D {
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t depth = 1;

    friend constexpr bool operator==(const Extent3D&, const Extent3D&) = default;
};

/// Size of a mip level along one axis: max(1, base >> level).
[[nodiscard]] constexpr std::uint32_t mipExtent(std::uint32_t base, std::uint32_t level) noexcept {
    const std::uint32_t v = level >= 32u ? 0u : (base >> level);
    return v == 0u ? 1u : v;
}

[[nodiscard]] constexpr Extent3D mipExtent3D(Extent3D base, std::uint32_t level) noexcept {
    return Extent3D{mipExtent(base.width, level), mipExtent(base.height, level),
                    mipExtent(base.depth, level)};
}

/// Full mip chain length down to 1x1x1.
[[nodiscard]] constexpr std::uint32_t fullMipCount(std::uint32_t w, std::uint32_t h,
                                                   std::uint32_t d = 1) noexcept {
    std::uint32_t m = w > h ? w : h;
    m = m > d ? m : d;
    std::uint32_t count = 1;
    while (m > 1u) {
        m >>= 1u;
        ++count;
    }
    return count;
}

} // namespace cytexyr
