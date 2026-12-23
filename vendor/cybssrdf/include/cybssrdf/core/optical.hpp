// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/types.hpp"

#include <cstdint>
#include <string_view>

namespace cybssrdf {

// Lengths. All the lengths of a query (mean free paths, thicknesses, radii) share one unit and curvatures use
// its inverse. Results do not depend on the choice, but mixing two units scales the scattering radius by their
// ratio: a preset must be asked for in the unit of the scene. A unit is given as its number in one metre.
inline constexpr float kMeterUnits = 1.0f;
inline constexpr float kCentimeterUnits = 100.0f;
inline constexpr float kMillimeterUnits = 1000.0f;
inline constexpr float kDefaultUnitsPerMeter = kCentimeterUnits;

// Guards divisions by a zero length, in any unit. No other constant of the library is a length, so that results
// do not depend on the scale of the scene.
inline constexpr float kMinLength = 1e-18f;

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
    Vec3 meanFreePath{0.48f, 0.17f, 0.08f};      // l_mfp,rgb in scene units (skin in centimetres by default)
    float ior = 1.40f;                           // index of refraction eta in [1.0, 2.0]

    [[nodiscard]] float referenceMfp() const noexcept {
        return std::max({meanFreePath.x, meanFreePath.y, meanFreePath.z, kMinLength});
    }
};
static_assert(sizeof(OpticalParams) == 32, "OpticalParams must be 32 bytes");

// Mean free paths in scene units: centimetres by default, otherwise pass the number of units in one metre.
[[nodiscard]] OpticalParams getMaterialPreset(MaterialPreset preset,
                                              float unitsPerMeter = kDefaultUnitsPerMeter) noexcept;
[[nodiscard]] Status validateOpticalParams(const OpticalParams& p);

// Chiang et al. 2016 ("Practical and Controllable Subsurface Scattering for Production Path Tracing")
// exact single-scattering albedo mapping so a semi-infinite Random-Walk matches target diffuse albedo rho.
// Materials stay below 1; rho >= 1 means no absorption (returns exactly 1), for energy checks on closed shapes.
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
