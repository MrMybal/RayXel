// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/types.hpp"

#include <array>
#include <span>

namespace cybssrdf {

// Decoding constants shared identically between C++20 and Slang.
struct DecodeConstants {
    float piMin = 0.05f;
    float sigmaMin = 0.05f;
    float deltaMax = 2.0f;
    float energyCap = 0.995f;
};

struct SpatialLobe {
    float weight = 0.5f;   // pi_k in [piMin, 1 - piMin], sum = 1
    float sigmaX = 0.5f;   // dimensionless std dev along t_o (multiply by d_ref for world units)
    float sigmaY = 0.5f;   // dimensionless std dev along b_o
    float deltaX = 0.0f;   // dimensionless tangent-plane shift along t_o
};

// Decoded physical parameters from the 16-float raw MLP output.
// Strictly energy-conserving by construction: frontReflectance[c] + backlitTransmittance[c] < 1.0.
struct DecodedBssrdfParams {
    std::array<SpatialLobe, kNumLobes> lobes{};
    Vec3 frontReflectance{0.5f, 0.5f, 0.5f};      // R_rgb in (0, 1)^3
    Vec3 backlitTransmittance{0.0f, 0.0f, 0.0f};  // T_back,rgb in (0, 1 - R_rgb)
    Vec3 farLobeFraction{0.5f, 0.5f, 0.5f};       // w_far,rgb in (0, 1)^3 (chromatic radius split)
};

// Mode 1 (PathTraceSurrogate) output for one candidate entry sample on the tangent plane.
struct PathTraceSample {
    Vec2 tangentOffsetWorld{};      // (dx, dy) in world units along (t_o, b_o)
    float pdfWorld = 0.0f;          // Exact 2D tangent-plane mixture PDF p(dx, dy) in world units^-2
    Vec3 frontTransmittance{};      // Chromatic importance weight W_front = S_front(u) / p(u)
    Vec3 backlitTransmittance{};    // Chromatic backlit transmittance T_back,rgb (<= 1 - R_rgb)
    float backlitSelectProb = 0.0f; // Recommended probability for probing the back face vs front face
    bool sampleBacklit = false;     // Whether this sample chose the backlit branch
};

// Mode 2 (RealTimeEval) output for 1-pass Raster & low-budget Path Tracing.
struct RealTimeEvalResult {
    Vec3 frontReflectance{};     // Total local front scattering albedo (curvature/thickness-adapted)
    Vec3 backlitTransmittance{}; // Direct backlit translucency through local thickness d_thick
    Vec3 lobe0WeightRgb{};       // Narrow lobe chromatic weight: R * (1 - w_far)
    Vec3 lobe1WeightRgb{};       // Broad lobe chromatic weight:  R * w_far
    Vec2 lobe0RadiusWorld{};     // (sigma0_x, sigma0_y) * d_ref in world units
    Vec2 lobe1RadiusWorld{};     // (sigma1_x, sigma1_y) * d_ref in world units
    float lobe0ShiftWorld = 0.0f;
    float lobe1ShiftWorld = 0.0f;
};

[[nodiscard]] DecodedBssrdfParams decodeBssrdfOutputs(std::span<const float, kOutputDim> raw,
                                                      const DecodeConstants& dc = {}) noexcept;

// Evaluates the 2D Gaussian PDF of one lobe in dimensionless tangent coordinates u = (ux, uy).
[[nodiscard]] float evalLobePdfDimless(const SpatialLobe& lobe, Vec2 u) noexcept;

// Evaluates the exact 2D mixture PDF in dimensionless tangent coordinates (integrates to 1.0).
[[nodiscard]] float evalMixturePdfDimless(const DecodedBssrdfParams& params, Vec2 u) noexcept;

// Evaluates the exact 2D mixture PDF in world tangent coordinates (integrates to 1.0 over R^2).
[[nodiscard]] float evalMixturePdfWorld(const DecodedBssrdfParams& params,
                                        Vec2 tangentOffsetWorld,
                                        float referenceMfp) noexcept;

// Evaluates the chromatic front-surface spatial profile S_front,rgb(u) in dimensionless space.
// Integral over R^2 equals params.frontReflectance exactly.
[[nodiscard]] Vec3 evalFrontProfileDimless(const DecodedBssrdfParams& params, Vec2 u) noexcept;

// Evaluates the chromatic transmittance factor T_rgb(x_o, x_i) for Mode 1 given whether x_i is backlit.
// For front entry points returns S_front(u) / p(u) (expected value = frontReflectance);
// for backlit entry points returns backlitTransmittance.
[[nodiscard]] Vec3 evalChromaticTransmittance(const DecodedBssrdfParams& params,
                                              Vec2 tangentOffsetWorld,
                                              float referenceMfp,
                                              bool isBacklit) noexcept;

// Mode 1: Samples one candidate tangent-plane offset from the exact 2-lobe mixture given u0,u1,u2,u3 in [0,1).
[[nodiscard]] PathTraceSample samplePathTraceSurrogate(const DecodedBssrdfParams& params,
                                                       float referenceMfp,
                                                       float u0,
                                                       float u1,
                                                       float u2,
                                                       float u3) noexcept;

// Mode 2: Extracts real-time backlit translucency & multi-radius chromatic filter weights.
[[nodiscard]] RealTimeEvalResult evalRealTimeMode(const DecodedBssrdfParams& params,
                                                  float referenceMfp) noexcept;

} // namespace cybssrdf
