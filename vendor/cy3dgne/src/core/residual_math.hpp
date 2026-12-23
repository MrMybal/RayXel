// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

// Internal helpers shared by residual.cpp and loss.cpp (one definition: unity builds group them).

#pragma once

#include "cy3dgne/core/types.hpp"

#include <algorithm>
#include <cmath>

namespace cy3dgne::detail {

[[nodiscard]] inline float safeSigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// Logit that makes sigmoid(0) land on cAo = 1 inside [cAoMin, cAoMax].
[[nodiscard]] inline float computeAoBias(const ResidualBounds& b) noexcept {
    const float span = std::max(b.cAoMax - b.cAoMin, 1e-5f);
    const float p = std::clamp((1.0f - b.cAoMin) / span, 1e-4f, 1.0f - 1e-4f);
    return std::log(p / (1.0f - p));
}

// ---------------------------------------------------------------------------
// Invalid inputs (twins of the cy3dgneSanitize* functions of cy3dgne.slang): a value that is not finite,
// or beyond the limit, is replaced when it is read. Everything computed from the G-buffer is then
// finite, and an invalid pixel cannot enter the history. Other values are returned unchanged.
// ---------------------------------------------------------------------------
inline constexpr float kMaxRadiance = 1.0e30f;     // finite after the largest gain of the composition
inline constexpr float kMaxDepthMeters = 1.0e6f;   // far sky
inline constexpr float kMaxSurfaceValue = 1.0e6f;  // normals, albedo, roughness, metallic

[[nodiscard]] inline float validOr(float v, float limit, float fallback) noexcept {
    return (std::fabs(v) <= limit) ? v : fallback; // false for NaN
}

[[nodiscard]] inline Float4 sanitizeColor(const Float4& c) noexcept {
    return {validOr(c.x, kMaxRadiance, 0.0f), validOr(c.y, kMaxRadiance, 0.0f), validOr(c.z, kMaxRadiance, 0.0f),
            validOr(c.w, kMaxRadiance, 0.0f)};
}

[[nodiscard]] inline Float4 sanitizeAlbedoRoughness(const Float4& a) noexcept {
    return {validOr(a.x, kMaxSurfaceValue, 0.0f), validOr(a.y, kMaxSurfaceValue, 0.0f),
            validOr(a.z, kMaxSurfaceValue, 0.0f), validOr(a.w, kMaxSurfaceValue, 1.0f)};
}

// An invalid normal faces the camera.
[[nodiscard]] inline Float4 sanitizeNormalMetallic(const Float4& n) noexcept {
    const float m = validOr(n.w, kMaxSurfaceValue, 0.0f);
    const bool ok = std::fabs(n.x) <= kMaxSurfaceValue && std::fabs(n.y) <= kMaxSurfaceValue &&
                    std::fabs(n.z) <= kMaxSurfaceValue;
    return ok ? Float4{n.x, n.y, n.z, m} : Float4{0.0f, 0.0f, 1.0f, m};
}

// Depth in meters. An infinite sky is a far sky.
[[nodiscard]] inline float depthMeters(float depth, float depthToMeters) noexcept {
    return validOr(depth * depthToMeters, kMaxDepthMeters, kMaxDepthMeters);
}

// Clamp whose result is always in [lo, hi]: std::clamp(NaN) is NaN.
[[nodiscard]] inline float clampOr(float v, float lo, float hi, float fallback) noexcept {
    return std::isnan(v) ? fallback : std::clamp(v, lo, hi);
}

// Colour at the brightness the models work at (GbufferView::exposureScale). Always finite.
[[nodiscard]] inline Float4 exposed(const Float4& c, float exposureScale) noexcept {
    return sanitizeColor({c.x * exposureScale, c.y * exposureScale, c.z * exposureScale, c.w});
}

// Composition without the clamp at 0 of composeEnhancedPixel. The training loss uses it: a clamped
// prediction would have no gradient left to become positive again.
[[nodiscard]] inline Float4 composeUnclamped(
    const Float4& base,
    const Float4& albedoRoughness,
    const ResidualPacket& res,
    float s,
    float tau,
    float invExposure) noexcept {
    const float aoMul = 1.0f + (res.r0.x - 1.0f) * s;
    const float gtR = 1.0f + (res.r1.w - 1.0f) * tau;
    const float gtG = 1.0f + (res.r2.w - 1.0f) * tau;
    const float gtB = 1.0f + (res.r3.x - 1.0f) * tau;
    const float addR = s * res.r0.y + tau * (albedoRoughness.x * res.r1.x + res.r2.x);
    const float addG = s * res.r0.z + tau * (albedoRoughness.y * res.r1.y + res.r2.y);
    const float addB = s * res.r0.w + tau * (albedoRoughness.z * res.r1.z + res.r2.z);
    return {base.x * aoMul * gtR + addR * invExposure,
            base.y * aoMul * gtG + addG * invExposure,
            base.z * aoMul * gtB + addB * invExposure,
            base.w};
}

} // namespace cy3dgne::detail
