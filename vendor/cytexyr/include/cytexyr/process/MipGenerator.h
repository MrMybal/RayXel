#pragma once

#include "cytexyr/core/Cpu.h"
#include "cytexyr/core/JobSystem.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/imageio/Image.h"

#include <cstddef>
#include <cstdint>

namespace cytexyr {

enum class MipFilter : std::uint8_t {
    box = 0,      ///< 2x2 average (radius 0.5).
    triangle = 1, ///< Tent (radius 1).
    kaiser = 2,   ///< Kaiser-windowed sinc (radius 3, alpha 4): sharp, low aliasing. Default.
    lanczos3 = 3, ///< Lanczos (radius 3).
};

enum class MipWrap : std::uint8_t {
    clamp = 0, ///< Edge texels are replicated.
    wrap = 1,  ///< Tiling textures.
};

enum class ValueClamp : std::uint8_t {
    automatic = 0,   ///< Clamp every channel to the [min, max] range of mip 0 (kills ringing).
    none = 1,
    zeroToOne = 2,
    nonNegative = 3,
};

enum class AlphaWeighting : std::uint8_t {
    automatic = 0, ///< On for the usages albedo and ui, off for the others.
    off = 1,       ///< Colors are averaged as they are. For premultiplied colors, or an alpha that is not an opacity.
    on = 2,
};

struct MipSettings {
    MipFilter filter = MipFilter::kaiser;
    MipWrap wrap = MipWrap::clamp;
    ValueClamp clamp = ValueClamp::automatic;
    std::uint32_t maxLevels = 0; ///< 0 = full chain down to 1x1.

    /// Treat RGB as a tangent-space normal (renormalized on every mip). Automatically enabled
    /// for `TextureUsage::normalMap`.
    bool normalMap = false;
    /// Normals stored as n * 0.5 + 0.5 (true, typical for 8-bit sources) or signed (false).
    bool normalsUnorm = true;

    /// Toksvig specular anti-aliasing: when set, the roughness channel of every generated mip is
    /// increased by the dispersion of this normal map (same size as the image, mip 0 only).
    const Image* toksvigNormalMap = nullptr;
    bool toksvigNormalsUnorm = true;
    std::uint8_t roughnessChannel = 1; ///< G of an ORM texture.
    float toksvigStrength = 1.0f;

    /// Alpha-test coverage preservation (foliage, fences): alpha of each mip is rescaled so the
    /// fraction of texels with alpha >= alphaCutoff matches mip 0.
    bool preserveAlphaCoverage = false;
    float alphaCutoff = 0.5f;

    /// Weights colors by alpha: what a transparent texel hides does not tint the visible ones (dark
    /// fringes of foliage at a distance). Alpha itself is filtered as usual. No effect on normal maps
    /// nor on layers of constant alpha.
    AlphaWeighting alphaWeighting = AlphaWeighting::automatic;

    /// Averages shared cube edges / corners after each level (cubemaps only).
    bool cubemapEdgeFix = true;

    CpuBackend backend = CpuBackend::automatic;
    IJobSystem* jobs = nullptr; ///< nullptr -> serial. Output is identical for any job system.
};

/// Generates the mip chain of an rgba32Float image in place (every layer / face / slice).
/// Mip 0 is kept as is. Filtering is always performed in linear light: images whose color space
/// uses the sRGB transfer are decoded, filtered and re-encoded. Non-color (`data`) images are
/// filtered as stored. NaN texels count as 0 and infinite ones as +-65504 (largest half float).
[[nodiscard]] Status generateMipmaps(Image& image, const MipSettings& settings = {});

/// Separable resize of mip 0 / layer 0 of an rgba32Float 2D image (same filter definitions,
/// filtering done on the stored values). Every channel stays in the range of the source, as with
/// `ValueClamp::automatic`.
[[nodiscard]] Status resizeImage(const Image& src, std::uint32_t width, std::uint32_t height,
                                 MipFilter filter, MipWrap wrap, Image& out,
                                 CpuBackend backend = CpuBackend::automatic);

/// Resizes mip 0 of every layer of an rgba32Float image (2D, array or cube) as generateMipmaps()
/// builds a mip: linear light, `clamp`, `alphaWeighting`, unit normals, Toksvig (the map has the size
/// of `src`), alpha coverage and cube edges. Halving the size gives mip 1. `maxLevels` is not used.
[[nodiscard]] Status resizeImage(const Image& src, std::uint32_t width, std::uint32_t height,
                                 const MipSettings& settings, Image& out);

/// Fraction of RGBA pixels whose alpha >= cutoff.
[[nodiscard]] float measureAlphaCoverage(const float* rgba, std::size_t pixels, float cutoff) noexcept;

/// Value of the 1D filter kernel at `x` (in destination texels).
[[nodiscard]] float mipFilterKernel(MipFilter filter, float x) noexcept;
/// Kernel radius in destination texels.
[[nodiscard]] float mipFilterRadius(MipFilter filter) noexcept;

} // namespace cytexyr
