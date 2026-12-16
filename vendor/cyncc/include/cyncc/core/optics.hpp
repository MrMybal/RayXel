// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Physically based specular & dispersive optics:
//   - Exact Snell-Descartes refraction + Total Internal Reflection (TIR)
//   - Exact unpolarized dielectric Fresnel reflectance (and conductor Schlick/exact)
//   - Mirror reflection
//   - 3-wavelength RGB Cauchy chromatic dispersion: n(lambda) = A + B / lambda^2

#pragma once

#include "cyncc/core/types.hpp"

#include <array>
#include <cstdint>

namespace cyncc {

// Canonical visible RGB wavelengths in micrometers (um): R = 650 nm, G = 550 nm, B = 450 nm.
inline constexpr std::array<float, 3> kWavelengthsUm = {0.650f, 0.550f, 0.450f};

struct CauchyParams {
    float a = 1.50f;  // Base refractive index A
    float b = 0.025f; // Dispersion coefficient B (um^2); 0 = non-dispersive

    [[nodiscard]] static constexpr CauchyParams crownGlass() noexcept { return {1.5046f, 0.0042f}; }
    [[nodiscard]] static constexpr CauchyParams flintGlass() noexcept { return {1.58f, 0.028f}; }
    [[nodiscard]] static constexpr CauchyParams vividPrismGlass() noexcept { return {1.54f, 0.042f}; }
    [[nodiscard]] static constexpr CauchyParams water() noexcept { return {1.324f, 0.0031f}; }
};

// Cauchy dispersion equation: n(lambda) = A + B / lambda^2, lambda in micrometers.
[[nodiscard]] float cauchyIor(const CauchyParams& params, float wavelengthUm) noexcept;

// Returns the RGB IOR triplet (n_R, n_G, n_B) for the 3 canonical wavelengths.
[[nodiscard]] std::array<float, 3> cauchyIorRgb(const CauchyParams& params) noexcept;

// Exact mirror reflection: incident `wi` points INCOMING toward the surface (ray direction),
// `n` is the unit surface normal (arbitrary side). Returns unit reflected direction.
[[nodiscard]] Vec3 reflectRay(const Vec3& wi, const Vec3& n) noexcept;

// Exact dielectric Fresnel reflectance (unpolarized) for cosThetaI = |dot(wi, n)| >= 0,
// transitioning from medium with refractive index `etaI` into `etaT`.
// Returns 1.0 under Total Internal Reflection (TIR).
[[nodiscard]] float fresnelDielectric(float cosThetaI, float etaI, float etaT) noexcept;

// Conductor Schlick Fresnel reflectance for polished metals (e.g., gold F0 = (1.0, 0.78, 0.34)).
[[nodiscard]] Vec3 fresnelConductorSchlick(float cosThetaI, const Vec3& f0) noexcept;

// Exact Snell-Descartes refraction:
//   `wi` : unit incoming ray direction (pointing TOWARDS the surface)
//   `n`  : unit surface normal facing the incident medium (dot(wi, n) <= 0)
//   `eta`: ratio etaI / etaT
// Returns false on Total Internal Reflection (TIR), leaving `wt` untouched.
// Otherwise writes unit refracted direction `wt` and returns true.
[[nodiscard]] bool refractSnell(const Vec3& wi, const Vec3& n, float eta, Vec3& wt) noexcept;

// Stochastic dielectric interaction helper (Snell + exact Fresnel):
// Handles both entering (frontFace = true: etaI = 1, etaT = ior) and exiting (etaI = ior, etaT = 1).
// Returns outgoing unit ray direction and whether it refracted (true) or reflected (false).
struct DielectricScatter {
    Vec3 outDir{0.0f, 0.0f, 0.0f};
    float fresnelR = 0.0f;
    bool refracted = false;
};

[[nodiscard]] DielectricScatter scatterDielectric(const Vec3& rayDir,
                                                  const Vec3& outwardNormal,
                                                  float ior,
                                                  float uRand) noexcept;

} // namespace cyncc
