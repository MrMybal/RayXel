#pragma once

#include "cytexyr/core/JobSystem.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/core/Types.h"
#include "cytexyr/imageio/Image.h"

#include <cstdint>

namespace cytexyr {

// Cube face convention: D3D / Vulkan (+X, -X, +Y, -Y, +Z, -Z), (s, t) in [0, 1] with t down.
// Equirectangular convention: u = 0.5 + atan2(x, -z) / 2pi, v = acos(y) / pi (v = 0 is +Y).

struct Direction {
    float x = 0.0f;
    float y = 0.0f;
    float z = 1.0f;
};

/// Unnormalized direction through (s, t) of `face`.
[[nodiscard]] Direction cubeFaceToDirection(CubeFace face, float s, float t) noexcept;
/// Face and (s, t) hit by `dir` (need not be normalized; must be non-zero).
void directionToCubeFace(Direction dir, CubeFace& face, float& s, float& t) noexcept;
/// Equirectangular (u, v) of `dir` and its inverse.
void directionToEquirect(Direction dir, float& u, float& v) noexcept;
[[nodiscard]] Direction equirectToDirection(float u, float v) noexcept;

struct CubemapConversionOptions {
    /// Sub-samples per axis and output texel (n * n jittered-grid samples, bilinear each).
    std::uint32_t samplesPerAxis = 2;
    IJobSystem* jobs = nullptr; ///< nullptr -> serial. Results are identical either way.
};

/// Equirectangular HDRI (any uncompressed 2D image, converted to rgba32f) -> rgba32Float cubemap
/// (`faceSize` x `faceSize`, 6 layers, 1 mip), in the color space of the source. Filtering happens in
/// linear light: values with the sRGB curve are decoded, filtered and encoded again.
[[nodiscard]] Status equirectToCubemap(const Image& equirect, std::uint32_t faceSize, Image& cube,
                                       const CubemapConversionOptions& options = {});

/// Cubemap (mip 0 of the first cube) -> rgba32Float equirectangular image, filtered likewise.
[[nodiscard]] Status cubemapToEquirect(const Image& cube, std::uint32_t width, std::uint32_t height,
                                       Image& equirect, const CubemapConversionOptions& options = {});

/// Seam fix: texels on each face edge are replaced by the average of the texels that meet at the
/// same cube edge (2 faces) or corner (3 faces), in linear light, so bilinear / anisotropic sampling across faces is
/// seamless. Applies to every mip of every cube of an rgba32Float cube / cube-array image.
[[nodiscard]] Status fixCubemapEdges(Image& cube);
/// Same for a single mip level.
[[nodiscard]] Status fixCubemapEdges(Image& cube, std::uint32_t mip);

} // namespace cytexyr
