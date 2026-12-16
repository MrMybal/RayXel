// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/core/optics.hpp"

#include <algorithm>
#include <cmath>

namespace cyncc {

float cauchyIor(const CauchyParams& params, float wavelengthUm) noexcept {
    const float lam = std::max(wavelengthUm, 0.1f);
    return params.a + params.b / (lam * lam);
}

std::array<float, 3> cauchyIorRgb(const CauchyParams& params) noexcept {
    return {
        cauchyIor(params, kWavelengthsUm[0]),
        cauchyIor(params, kWavelengthsUm[1]),
        cauchyIor(params, kWavelengthsUm[2])
    };
}

Vec3 reflectRay(const Vec3& wi, const Vec3& n) noexcept {
    return safeNormalize(wi - 2.0f * dot(wi, n) * n, n);
}

float fresnelDielectric(float cosThetaI, float etaI, float etaT) noexcept {
    cosThetaI = std::clamp(cosThetaI, 0.0f, 1.0f);
    const float sinThetaISq = std::max(0.0f, 1.0f - cosThetaI * cosThetaI);
    const float eta = etaI / std::max(etaT, 1e-6f);
    const float sinThetaTSq = eta * eta * sinThetaISq;
    if (sinThetaTSq >= 1.0f) {
        return 1.0f; // Total Internal Reflection
    }
    const float cosThetaT = std::sqrt(std::max(0.0f, 1.0f - sinThetaTSq));
    const float rParl = ((etaT * cosThetaI) - (etaI * cosThetaT)) /
                        std::max((etaT * cosThetaI) + (etaI * cosThetaT), 1e-8f);
    const float rPerp = ((etaI * cosThetaI) - (etaT * cosThetaT)) /
                        std::max((etaI * cosThetaI) + (etaT * cosThetaT), 1e-8f);
    return std::clamp(0.5f * (rParl * rParl + rPerp * rPerp), 0.0f, 1.0f);
}

Vec3 fresnelConductorSchlick(float cosThetaI, const Vec3& f0) noexcept {
    const float c = std::clamp(1.0f - std::clamp(cosThetaI, 0.0f, 1.0f), 0.0f, 1.0f);
    const float c2 = c * c;
    const float c5 = c2 * c2 * c;
    const Vec3 one{1.0f, 1.0f, 1.0f};
    return f0 + (one - f0) * c5;
}

bool refractSnell(const Vec3& wi, const Vec3& n, float eta, Vec3& wt) noexcept {
    const float cosI = std::clamp(-dot(wi, n), 0.0f, 1.0f);
    const float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) {
        return false; // Total Internal Reflection
    }
    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
    wt = safeNormalize(eta * wi + (eta * cosI - cosT) * n, -n);
    return true;
}

DielectricScatter scatterDielectric(const Vec3& rayDir,
                                    const Vec3& outwardNormal,
                                    float ior,
                                    float uRand) noexcept {
    DielectricScatter out{};
    const float ndotd = dot(rayDir, outwardNormal);
    const bool entering = (ndotd < 0.0f);
    const Vec3 n = entering ? outwardNormal : -outwardNormal;
    const float etaI = entering ? 1.0f : ior;
    const float etaT = entering ? ior : 1.0f;
    const float cosThetaI = std::clamp(-dot(rayDir, n), 0.0f, 1.0f);

    out.fresnelR = fresnelDielectric(cosThetaI, etaI, etaT);
    Vec3 wt{};
    if (uRand < out.fresnelR || !refractSnell(rayDir, n, etaI / etaT, wt)) {
        out.outDir = reflectRay(rayDir, n);
        out.refracted = false;
    } else {
        out.outDir = wt;
        out.refracted = true;
    }
    return out;
}

} // namespace cyncc
