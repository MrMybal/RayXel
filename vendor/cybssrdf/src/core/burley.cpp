// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/burley.hpp"

#include <algorithm>
#include <cmath>

namespace cybssrdf {

float burleyScalingFactor(float rho) noexcept {
    const float r = std::clamp(rho, 0.001f, 0.999f);
    const float dm = r - 0.8f;
    return std::max(0.05f, 1.9f - r + 3.5f * dm * dm);
}

BurleyParams makeBurleyParams(const OpticalParams& optical) noexcept {
    BurleyParams bp{};
    bp.albedo = clampVec3(optical.diffuseAlbedo, 0.001f, 0.999f);
    for (uint32_t c = 0u; c < 3u; ++c) {
        const float s = burleyScalingFactor(bp.albedo[c]);
        bp.d[c] = std::max(optical.meanFreePath[c], kMinLength) / s;
    }
    return bp;
}

float evalBurleyProfileChannel(float r, float rho, float d) noexcept {
    const float dd = std::max(d, kMinLength);
    const float rr = std::max(r, 1e-4f * dd); // the profile is infinite, though integrable, at r = 0
    return rho * (std::exp(-rr / dd) + std::exp(-rr / (3.0f * dd))) / (8.0f * kPi * dd * rr);
}

Vec3 evalBurleyProfile(float r, const BurleyParams& bp) noexcept {
    return {
        evalBurleyProfileChannel(r, bp.albedo.x, bp.d.x),
        evalBurleyProfileChannel(r, bp.albedo.y, bp.d.y),
        evalBurleyProfileChannel(r, bp.albedo.z, bp.d.z)
    };
}

float evalBurleyPdfChannel(float r, float d) noexcept {
    return evalBurleyProfileChannel(r, 1.0f, d);
}

float sampleBurleyRadius(float d, float u) noexcept {
    const float dd = std::max(d, kMinLength);
    const float uu = std::clamp(u, 1e-7f, 1.0f - 1e-7f);
    // CDF F(x) = 1 - 0.25*exp(-x) - 0.75*exp(-x/3), where x = r / d
    // Solve g(x) = 0.25*exp(-x) + 0.75*exp(-x/3) - (1 - u) = 0
    const float target = 1.0f - uu;
    float x = -3.0f * std::log(std::max(target, 1e-7f));
    for (int iter = 0; iter < 8; ++iter) {
        const float e1 = std::exp(-x);
        const float e3 = std::exp(-x * (1.0f / 3.0f));
        const float f = 0.25f * e1 + 0.75f * e3 - target;
        const float df = -0.25f * e1 - 0.25f * e3;
        if (std::abs(df) < 1e-12f) {
            break;
        }
        x = std::max(0.0f, x - f / df);
    }
    return x * dd;
}

DecodedBssrdfParams evalBurleyFallback(const LocalSurfaceQuery& query) noexcept {
    const BurleyParams bp = makeBurleyParams(query.optical);
    const float dRef = query.optical.referenceMfp();
    const float dMax = std::max({bp.d.x, bp.d.y, bp.d.z, kMinLength});
    const float dMin = std::min({bp.d.x, bp.d.y, bp.d.z});

    // Map Burley's 2-exponential radial profile (scales d and 3d) onto isotropic 2-lobe representation.
    // Flat half-space dipole assumption: zero curvature awareness, zero tangent shift.
    DecodedBssrdfParams p{};
    p.lobes[0].weight = 0.35f;
    p.lobes[0].sigmaX = std::max(0.05f, (0.85f * dMin) / dRef);
    p.lobes[0].sigmaY = p.lobes[0].sigmaX;
    p.lobes[0].deltaX = 0.0f;

    p.lobes[1].weight = 0.65f;
    p.lobes[1].sigmaX = std::max(0.10f, (2.20f * dMax) / dRef);
    p.lobes[1].sigmaY = p.lobes[1].sigmaX;
    p.lobes[1].deltaX = 0.0f;

    const float cosO = std::clamp(query.viewLocal.z, 0.0f, 1.0f);
    const float t12 = 1.0f - fresnelDielectric(cosO, query.optical.ior);

    // Simple planar dipole front reflectance + naive thin-slab exponential transmission fallback.
    // (Pure Burley dipole has no thin-wedge/curvature coupling; strictly energy-conserving <= 1.)
    for (uint32_t c = 0u; c < 3u; ++c) {
        const float rho = bp.albedo[c];
        const float mfp = std::max(query.optical.meanFreePath[c], kMinLength);
        const float thick = std::max(query.geom.thickness, 0.0f);
        const float rawBack = rho * t12 * 0.20f * std::exp(-thick / mfp);
        const float front = std::clamp(rho * t12, 0.0f, 0.99f);
        p.frontReflectance[c] = front;
        p.backlitTransmittance[c] = std::min(rawBack, 0.995f - front);
        const float ratio = std::clamp(bp.d[c] / dMax, 0.0f, 1.0f);
        p.farLobeFraction[c] = std::clamp(0.15f + 0.70f * ratio, 0.05f, 0.95f);
    }
    return p;
}

} // namespace cybssrdf
