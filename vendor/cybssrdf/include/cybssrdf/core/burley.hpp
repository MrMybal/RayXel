// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/features.hpp"
#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/types.hpp"

namespace cybssrdf {

// Christensen-Burley Normalized Diffusion (2015) analytical BSSRDF fallback & baseline.
// Assumes a planar semi-infinite half-space; serves as ARM64-Low fallback (Backend::AnalyticalBurley)
// and direct comparison baseline against shape-adaptive CyBSSRDF.
struct BurleyParams {
    Vec3 albedo{}; // diffuse albedo rho_rgb
    Vec3 d{};      // Burley shape parameter d_rgb = mfp_rgb / s(rho_rgb)
};

// Burley diffuse-irradiance scaling factor s(rho) = 1.9 - rho + 3.5 * (rho - 0.8)^2
[[nodiscard]] float burleyScalingFactor(float rho) noexcept;

[[nodiscard]] BurleyParams makeBurleyParams(const OpticalParams& optical) noexcept;

// Evaluates exact normalized Burley radial reflectance profile R_d(r) for one channel:
//   R_d(r) = rho * (exp(-r/d) + exp(-r/(3d))) / (8 * pi * d * r)
// Integrates over 2*pi*r*dr from 0 to inf to exactly rho.
[[nodiscard]] float evalBurleyProfileChannel(float r, float rho, float d) noexcept;
[[nodiscard]] Vec3 evalBurleyProfile(float r, const BurleyParams& bp) noexcept;

// Exact radial PDF p(r) = (exp(-r/d) + exp(-r/(3d))) / (8 * pi * d * r) (2D area density)
[[nodiscard]] float evalBurleyPdfChannel(float r, float d) noexcept;

// Exact inverse CDF sampling of r from 2D Burley radial distribution via 6-step Newton-Raphson.
[[nodiscard]] float sampleBurleyRadius(float d, float u) noexcept;

// Analytical fallback returning DecodedBssrdfParams compatible with both Mode 1 & Mode 2.
[[nodiscard]] DecodedBssrdfParams evalBurleyFallback(const LocalSurfaceQuery& query) noexcept;

} // namespace cybssrdf
