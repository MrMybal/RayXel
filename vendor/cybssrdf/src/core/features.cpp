// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/features.hpp"

#include <algorithm>
#include <cmath>

namespace cybssrdf {

namespace {

// 0 for a very thin object, 1 for one with nothing behind it. The upper bound keeps infinity / infinity out.
float thicknessFeature(float thickness, float dRef) noexcept {
    const float t = std::min(std::max(0.0f, thickness), kInfiniteThickness);
    return t / (t + dRef);
}

} // namespace

void packFeatures(const LocalSurfaceQuery& query, std::span<float, kFeatureDim> out) noexcept {
    const float dRef = query.optical.referenceMfp();
    const float invDRef = 1.0f / dRef;

    // 0..2: diffuse albedo rho_rgb in [0, 1]
    out[0] = std::clamp(query.optical.diffuseAlbedo.x, 0.0f, 1.0f);
    out[1] = std::clamp(query.optical.diffuseAlbedo.y, 0.0f, 1.0f);
    out[2] = std::clamp(query.optical.diffuseAlbedo.z, 0.0f, 1.0f);

    // 3..5: normalized mean free path ratios in (0, 1]
    out[3] = std::clamp(query.optical.meanFreePath.x * invDRef, 0.0f, 1.0f);
    out[4] = std::clamp(query.optical.meanFreePath.y * invDRef, 0.0f, 1.0f);
    out[5] = std::clamp(query.optical.meanFreePath.z * invDRef, 0.0f, 1.0f);

    // 6: Henyey-Greenstein phase anisotropy g in [-0.95, 0.95]
    out[6] = std::clamp(query.optical.anisotropy, -0.95f, 0.95f);

    // 7: normalized IOR (eta - 1) in [0, 1]
    out[7] = std::clamp(query.optical.ior - 1.0f, 0.0f, 1.0f);

    // 8..10: dimensionless principal & mean curvatures mapped smoothly via tanh
    const float k1d = std::clamp(query.geom.kappa1 * dRef, -10.0f, 10.0f);
    const float k2d = std::clamp(query.geom.kappa2 * dRef, -10.0f, 10.0f);
    out[8] = std::tanh(k1d);
    out[9] = std::tanh(k2d);
    out[10] = std::tanh(0.5f * (k1d + k2d));

    // 11..12: dimensionless local thickness d_thick / (d_thick + d_ref) in [0, 1]
    out[11] = thicknessFeature(query.geom.thickness, dRef);
    out[12] = thicknessFeature(query.geom.thicknessAvg, dRef);

    // 13..15: local view direction in tangent frame (cosThetaO, omegaOt, omegaOb)
    const Vec3 v = normalize(query.viewLocal);
    out[13] = std::clamp(v.z, 0.0f, 1.0f);
    out[14] = std::clamp(v.x, -1.0f, 1.0f);
    out[15] = std::clamp(v.y, -1.0f, 1.0f);
}

std::array<float, kFeatureDim> packFeatures(const LocalSurfaceQuery& query) noexcept {
    std::array<float, kFeatureDim> f{};
    packFeatures(query, f);
    return f;
}

LocalSurfaceQuery makeSurfaceQuery(const OpticalParams& optical,
                                   const Vec3& normalWorld,
                                   const Vec3& tangentWorld,
                                   const Vec3& bitangentWorld,
                                   const Vec3& viewDirWorld,
                                   float kappa1,
                                   float kappa2,
                                   float thickness,
                                   float thicknessAvg) noexcept {
    const Vec3 n = normalize(normalWorld);
    const Vec3 t = normalize(tangentWorld);
    const Vec3 b = normalize(bitangentWorld);
    const Vec3 v = normalize(viewDirWorld);

    LocalSurfaceQuery q{};
    q.optical = optical;
    q.geom.kappa1 = kappa1;
    q.geom.kappa2 = kappa2;
    q.geom.thickness = thickness;
    q.geom.thicknessAvg = thicknessAvg;
    q.viewLocal = {dot(v, t), dot(v, b), std::max(0.0f, dot(v, n))};
    return q;
}

} // namespace cybssrdf
