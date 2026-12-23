// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/optical.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace cybssrdf {

bool parseMaterialPreset(std::string_view name, MaterialPreset& out) noexcept {
    std::string lower;
    lower.reserve(name.size());
    for (char c : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "skin" || lower == "humanskin") {
        out = MaterialPreset::HumanSkin;
        return true;
    }
    if (lower == "wax" || lower == "candlewax") {
        out = MaterialPreset::CandleWax;
        return true;
    }
    if (lower == "marble" || lower == "whitemarble") {
        out = MaterialPreset::WhiteMarble;
        return true;
    }
    if (lower == "jade") {
        out = MaterialPreset::Jade;
        return true;
    }
    if (lower == "leaf" || lower == "plantleaf") {
        out = MaterialPreset::PlantLeaf;
        return true;
    }
    if (lower == "universal" || lower == "all") {
        out = MaterialPreset::Universal;
        return true;
    }
    return false;
}

OpticalParams getMaterialPreset(MaterialPreset preset, float unitsPerMeter) noexcept {
    // The table is in centimetres
    const float scale = unitsPerMeter / kCentimeterUnits;
    switch (preset) {
    case MaterialPreset::CandleWax:
        return OpticalParams{{0.94f, 0.87f, 0.72f}, 0.65f, Vec3{1.40f, 0.95f, 0.52f} * scale, 1.44f};
    case MaterialPreset::WhiteMarble:
        return OpticalParams{{0.88f, 0.87f, 0.85f}, 0.50f, Vec3{0.85f, 0.72f, 0.58f} * scale, 1.49f};
    case MaterialPreset::Jade:
        return OpticalParams{{0.48f, 0.78f, 0.55f}, 0.60f, Vec3{0.45f, 1.10f, 0.55f} * scale, 1.61f};
    case MaterialPreset::PlantLeaf:
        return OpticalParams{{0.38f, 0.76f, 0.24f}, 0.72f, Vec3{0.18f, 0.42f, 0.10f} * scale, 1.42f};
    case MaterialPreset::HumanSkin:
    case MaterialPreset::Universal:
    default:
        // Deep red, medium green, short blue mean free path
        return OpticalParams{{0.83f, 0.56f, 0.44f}, 0.80f, Vec3{0.48f, 0.17f, 0.08f} * scale, 1.40f};
    }
}

Status validateOpticalParams(const OpticalParams& p) {
    for (uint32_t c = 0u; c < 3u; ++c) {
        if (!std::isfinite(p.diffuseAlbedo[c]) || p.diffuseAlbedo[c] <= 0.0f || p.diffuseAlbedo[c] >= 1.0f) {
            return Status::error(StatusCode::InvalidArgument, "OpticalParams: diffuseAlbedo must be in (0, 1)");
        }
        if (!std::isfinite(p.meanFreePath[c]) || p.meanFreePath[c] <= 0.0f) {
            return Status::error(StatusCode::InvalidArgument, "OpticalParams: meanFreePath must be > 0");
        }
    }
    if (!std::isfinite(p.anisotropy) || p.anisotropy <= -1.0f || p.anisotropy >= 1.0f) {
        return Status::error(StatusCode::InvalidArgument, "OpticalParams: anisotropy g must be in (-1, 1)");
    }
    if (!std::isfinite(p.ior) || p.ior < 1.0f || p.ior > 3.0f) {
        return Status::error(StatusCode::InvalidArgument, "OpticalParams: ior must be in [1.0, 3.0]");
    }
    return Status::success();
}

float diffuseAlbedoToSingleScatter(float rho, float g) noexcept {
    if (rho >= 1.0f) {
        return 1.0f; // no absorption at all; the fit below ends at 0.9989
    }
    const float r = std::clamp(rho, 0.001f, 0.999f);
    // Chiang et al. 2016 isotropic mapping
    const float alphaIso = std::clamp(
        1.0f - std::exp(-5.09406f * r + 2.61188f * r * r - 4.31805f * r * r * r),
        0.001f, 0.9995f);
    const float gc = std::clamp(g, -0.95f, 0.95f);
    // Similarity relation: alpha' = alpha * (1 - g) / (1 - alpha * g) => alpha = alpha' / (1 - g * (1 - alpha'))
    const float denom = std::max(1e-4f, 1.0f - gc * (1.0f - alphaIso));
    return std::clamp(alphaIso / denom, 0.001f, 0.9995f);
}

Vec3 diffuseAlbedoToSingleScatter(const Vec3& rho, float g) noexcept {
    return {
        diffuseAlbedoToSingleScatter(rho.x, g),
        diffuseAlbedoToSingleScatter(rho.y, g),
        diffuseAlbedoToSingleScatter(rho.z, g)
    };
}

float fresnelDielectric(float cosThetaI, float eta) noexcept {
    const float cosI = std::clamp(cosThetaI, 0.0f, 1.0f);
    const float sin2I = std::max(0.0f, 1.0f - cosI * cosI);
    const float invEta = 1.0f / std::max(eta, 1e-4f);
    const float sin2T = sin2I * invEta * invEta;
    if (sin2T >= 1.0f) {
        return 1.0f; // Total internal reflection
    }
    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
    const float rParl = (eta * cosI - cosT) / std::max(1e-6f, eta * cosI + cosT);
    const float rPerp = (cosI - eta * cosT) / std::max(1e-6f, cosI + eta * cosT);
    return std::clamp(0.5f * (rParl * rParl + rPerp * rPerp), 0.0f, 1.0f);
}

bool refractDirection(const Vec3& wi, const Vec3& n, float eta, Vec3& wt) noexcept {
    const float cosI = dot(wi, n);
    if (cosI <= 0.0f) {
        return false;
    }
    const float invEta = 1.0f / std::max(eta, 1e-4f);
    const float sin2I = std::max(0.0f, 1.0f - cosI * cosI);
    const float sin2T = invEta * invEta * sin2I;
    if (sin2T >= 1.0f) {
        return false; // TIR
    }
    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
    wt = normalize((-wi) * invEta + n * (invEta * cosI - cosT));
    return true;
}

Vec3 sampleHenyeyGreenstein(const Vec3& dir, float g, float u1, float u2) noexcept {
    const float gc = std::clamp(g, -0.95f, 0.95f);
    float cosTheta = 0.0f;
    if (std::abs(gc) < 1e-3f) {
        cosTheta = 1.0f - 2.0f * u1;
    } else {
        const float sqrTerm = (1.0f - gc * gc) / std::max(1e-5f, 1.0f + gc - 2.0f * gc * u1);
        cosTheta = std::clamp((1.0f + gc * gc - sqrTerm * sqrTerm) / (2.0f * gc), -1.0f, 1.0f);
    }
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = kTwoPi * u2;
    Vec3 t{}, b{};
    buildOrthonormalBasis(dir, t, b);
    return normalize(t * (sinTheta * std::cos(phi)) + b * (sinTheta * std::sin(phi)) + dir * cosTheta);
}

} // namespace cybssrdf
