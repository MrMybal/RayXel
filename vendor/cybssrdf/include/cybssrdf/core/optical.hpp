// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/types.hpp"

#include <cstdint>
#include <string_view>

namespace cybssrdf {

enum class MaterialPreset : uint32_t {
    HumanSkin = 0,
    CandleWax = 1,
    WhiteMarble = 2,
    Jade = 3,
    PlantLeaf = 4,
    Universal = 255
};

[[nodiscard]] constexpr const char* materialPresetName(MaterialPreset m) noexcept {
    switch (m) {
    case MaterialPreset::HumanSkin:   return "skin";
    case MaterialPreset::CandleWax:   return "wax";
    case MaterialPreset::WhiteMarble: return "marble";
    case MaterialPreset::Jade:        return "jade";
    case MaterialPreset::PlantLeaf:   return "leaf";
    case MaterialPreset::Universal:   return "universal";
    }
    return "unknown";
}

[[nodiscard]] bool parseMaterialPreset(std::string_view name, MaterialPreset& out) noexcept;

// Physical subsurface scattering material parameters (32-byte POD, matches Slang CyBssrdfOpticalParams)
struct OpticalParams {
    Vec3 diffuseAlbedo{0.83f, 0.56f, 0.44f};     // rho_rgb in (0, 1)^3
    float anisotropy = 0.80f;                    // Henyey-Greenstein g in (-0.95, 0.95)
    Vec3 meanFreePath{0.0048f, 0.0017f, 0.0008f}; // l_mfp,rgb in scene units (meters)
    float ior = 1.40f;                           // index of refraction eta in [1.0, 2.0]

    [[nodiscard]] float referenceMfp() const noexcept {
        return std::max({meanFreePath.x, meanFreePath.y, meanFreePath.z, 1e-5f});
    }
};
static_assert(sizeof(OpticalParams) == 32, "OpticalParams must be 32 bytes");

[[nodiscard]] OpticalParams getMaterialPreset(MaterialPreset preset) noexcept;
[[nodiscard]] Status validateOpticalParams(const OpticalParams& p);

// Chiang et al. 2016 ("Practical and Controllable Subsurface Scattering for Production Path Tracing")
// exact single-scattering albedo mapping so a semi-infinite Random-Walk matches target diffuse albedo rho.
[[nodiscard]] float diffuseAlbedoToSingleScatter(float rho, float g = 0.0f) noexcept;
[[nodiscard]] Vec3 diffuseAlbedoToSingleScatter(const Vec3& rho, float g = 0.0f) noexcept;

// Exact dielectric unpolarized Fresnel reflectance (eta = n_t / n_i, cosThetaI >= 0).
// Returns 1.0 under Total Internal Reflection.
[[nodiscard]] float fresnelDielectric(float cosThetaI, float eta) noexcept;

// Exact Snell refraction: wi points AWAY from surface on the incident side (dot(wi, n) > 0),
// returns true and writes unit refracted vector wt (into the opposite side), false on TIR.
[[nodiscard]] bool refractDirection(const Vec3& wi, const Vec3& n, float eta, Vec3& wt) noexcept;

// Exact Henyey-Greenstein phase function sampling around unit direction `dir` given u1, u2 in [0, 1).
[[nodiscard]] Vec3 sampleHenyeyGreenstein(const Vec3& dir, float g, float u1, float u2) noexcept;

} // namespace cybssrdf
