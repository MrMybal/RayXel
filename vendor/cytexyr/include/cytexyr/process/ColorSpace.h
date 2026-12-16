#pragma once

#include "cytexyr/core/Cpu.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/core/Types.h"
#include "cytexyr/imageio/Image.h"

#include <cstddef>

namespace cytexyr {

/// Exact IEC 61966-2-1 curves (std::pow), sign-mirrored for negative values.
[[nodiscard]] float srgbToLinearReference(float encoded) noexcept;
[[nodiscard]] float linearToSrgbReference(float linear) noexcept;

/// Row-major 3x3 matrix: rgb' = M * rgb.
struct Matrix3 {
    float m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
};

/// Linear RGB -> CIE XYZ matrix of a set of primaries (own white point).
[[nodiscard]] Matrix3 rgbToXyzMatrix(ColorPrimaries primaries) noexcept;

/// Linear RGB(from) -> linear RGB(to), with Bradford chromatic adaptation when the white
/// points differ (ACES ~D60 <-> D65). Computed in double precision from the chromaticities.
[[nodiscard]] Matrix3 colorConversionMatrix(ColorPrimaries from, ColorPrimaries to) noexcept;

/// In-place transfer decode (encoded -> linear) on RGB of interleaved RGBA float pixels.
/// Uses the SIMD kernel of `backend`; every backend is bit-identical to scalar and within
/// 2e-6 relative of the exact curve.
void decodeTransfer(float* rgba, std::size_t pixels, TransferFunction tf,
                    CpuBackend backend = CpuBackend::automatic) noexcept;
/// In-place transfer encode (linear -> encoded).
void encodeTransfer(float* rgba, std::size_t pixels, TransferFunction tf,
                    CpuBackend backend = CpuBackend::automatic) noexcept;
/// In-place rgb' = M * rgb.
void applyColorMatrix(float* rgba, std::size_t pixels, const Matrix3& m,
                      CpuBackend backend = CpuBackend::automatic) noexcept;

/// Converts RGBA float pixels from one color space to another (decode -> gamut -> encode).
/// `ColorSpace::data` on either side is a pass-through.
void convertColorSpacePixels(float* rgba, std::size_t pixels, ColorSpace from, ColorSpace to,
                             CpuBackend backend = CpuBackend::automatic) noexcept;

/// In-place conversion of an rgba32Float image (all layers / mips) to `target`.
[[nodiscard]] Status convertColorSpace(Image& image, ColorSpace target,
                                       CpuBackend backend = CpuBackend::automatic);

/// Converts any uncompressed image to rgba32Float in `target` color space.
[[nodiscard]] Status convertToColorSpace(const Image& src, ColorSpace target, Image& out,
                                         CpuBackend backend = CpuBackend::automatic);

} // namespace cytexyr
