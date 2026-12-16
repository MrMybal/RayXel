// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/core/math.hpp"

#include <algorithm>
#include <cmath>

namespace cynrc {

Vec3 normalizeScenePosition(Vec3 worldPos, const NrcSpaceParams& space) noexcept {
    const Vec3 aMin(space.aabbMin);
    const Vec3 aMax(space.aabbMax);
    const Vec3 extent = vecMax(aMax - aMin, Vec3(1e-6f));

    const auto mode = static_cast<SpaceMappingMode>(space.mappingMode);
    if (mode == SpaceMappingMode::AabbLinear) {
        return vecClamp((worldPos - aMin) / extent, 0.0f, 1.0f);
    }

    const Vec3 center = 0.5f * (aMin + aMax);
    const Vec3 halfExtent = 0.5f * extent;
    const float radiusScale = std::max(space.contractionRadius, 1e-6f);
    const Vec3 u = (worldPos - center) / (halfExtent * radiusScale);
    const float r = length(u);

    if (mode == SpaceMappingMode::SphericalContraction) {
        // Smooth Mip-NeRF 360 style contraction:
        // ||u|| <= 1 -> identity; ||u|| > 1 -> (2 - 1/||u||) * (u / ||u||) in ball of radius 2
        Vec3 contracted = u;
        if (r > 1.0f) {
            contracted = u * ((2.0f - 1.0f / r) / r);
        }
        return vecClamp(contracted * 0.25f + Vec3(0.5f), 0.0f, 1.0f);
    }

    // SpaceMappingMode::LogContraction:
    // Radial compression r -> log(1 + r) / (1 + log(1 + r)) in [0, 1)
    Vec3 contracted{0.0f, 0.0f, 0.0f};
    if (r > 1e-8f) {
        const float lr = std::log(1.0f + r);
        const float rMapped = lr / (1.0f + lr);
        contracted = u * (rMapped / r);
    }
    return vecClamp(contracted * 0.5f + Vec3(0.5f), 0.0f, 1.0f);
}

float computePrimarySpread(float hitDistance, float absCosTheta0) noexcept {
    const float d = std::max(hitDistance, 0.0f);
    const float c = std::max(std::fabs(absCosTheta0), 1e-3f);
    return (d * d) / (kFourPi * c);
}

float updatePathSpread(float currentSpreadSqrt,
                       float segmentDistance,
                       float bsdfPdf,
                       float absCosTheta) noexcept {
    const float d = std::max(segmentDistance, 0.0f);
    const float denom = std::max(bsdfPdf * std::fabs(absCosTheta), 1e-8f);
    return currentSpreadSqrt + std::sqrt((d * d) / denom);
}

bool shouldTerminatePath(float currentSpreadSqrt,
                         float primarySpreadA0,
                         float terminationC) noexcept {
    return (currentSpreadSqrt * currentSpreadSqrt) > (terminationC * primarySpreadA0);
}

Vec3 computeReflectanceFactor(Vec3 diffuseAlbedo, Vec3 specularAlbedo) noexcept {
    return vecMax(diffuseAlbedo, Vec3(0.0f)) + vecMax(specularAlbedo, Vec3(0.0f));
}

Vec3 demodulateRadiance(Vec3 scatteredRadiance,
                        Vec3 diffuseAlbedo,
                        Vec3 specularAlbedo,
                        float demodEpsilon,
                        bool enableFactorization) noexcept {
    if (!enableFactorization) {
        return scatteredRadiance;
    }
    const Vec3 r = computeReflectanceFactor(diffuseAlbedo, specularAlbedo);
    const float eps = std::max(demodEpsilon, 1e-6f);
    return {
        scatteredRadiance.x / (r.x + eps),
        scatteredRadiance.y / (r.y + eps),
        scatteredRadiance.z / (r.z + eps)
    };
}

Vec3 remodulateRadiance(Vec3 cachedRadiance,
                        Vec3 diffuseAlbedo,
                        Vec3 specularAlbedo,
                        float demodEpsilon,
                        bool enableFactorization) noexcept {
    const Vec3 pos = vecMax(cachedRadiance, Vec3(0.0f));
    if (!enableFactorization) {
        return pos;
    }
    const Vec3 r = computeReflectanceFactor(diffuseAlbedo, specularAlbedo);
    const float eps = std::max(demodEpsilon, 1e-6f);
    auto scale = [eps](float rc) noexcept { return rc > 0.0f ? rc + eps : 0.0f; };
    return {pos.x * scale(r.x), pos.y * scale(r.y), pos.z * scale(r.z)};
}

Vec3 sanitizeAndClampRadiance(Vec3 radiance, float maxRadiance) noexcept {
    auto fix = [maxRadiance](float v) noexcept -> float {
        if (!std::isfinite(v) || v < 0.0f) {
            return 0.0f;
        }
        return std::min(v, maxRadiance);
    };
    return {fix(radiance.x), fix(radiance.y), fix(radiance.z)};
}

void packNrcInput(const NrcSurfaceSample& sample,
                  const NrcSpaceParams& space,
                  std::span<float, kNrcInputDim> out) noexcept {
    const Vec3 p = normalizeScenePosition(sample.position, space);
    const Vec3 wo = normalize(sample.viewDir);
    const Vec3 n = normalize(sample.normal);
    const float r = std::clamp(sample.roughness, 0.0f, 1.0f);
    const Vec3 kd = vecClamp(sample.diffuseAlbedo, 0.0f, 1.0f);
    const Vec3 ks = vecClamp(sample.specularAlbedo, 0.0f, 1.0f);

    out[0]  = p.x;  out[1]  = p.y;  out[2]  = p.z;
    out[3]  = wo.x; out[4]  = wo.y; out[5]  = wo.z;
    out[6]  = n.x;  out[7]  = n.y;  out[8]  = n.z;
    out[9]  = r;
    out[10] = kd.x; out[11] = kd.y; out[12] = kd.z;
    out[13] = ks.x; out[14] = ks.y; out[15] = ks.z;
}

void packQueryInput(const NrcQuery& query,
                    const NrcSpaceParams& space,
                    std::span<float, kNrcInputDim> out) noexcept {
    NrcSurfaceSample s{};
    s.position = Vec3(query.position);
    s.viewDir = Vec3(query.viewDir);
    s.normal = Vec3(query.normal);
    s.roughness = query.roughness;
    s.diffuseAlbedo = Vec3(query.diffuseAlbedo);
    s.specularAlbedo = Vec3(query.specularAlbedo);
    packNrcInput(s, space, out);
}

void packTrainVertexInput(const NrcTrainVertex& vertex,
                          const NrcSpaceParams& space,
                          std::span<float, kNrcInputDim> out) noexcept {
    NrcSurfaceSample s{};
    s.position = Vec3(vertex.position);
    s.viewDir = Vec3(vertex.viewDir);
    s.normal = Vec3(vertex.normal);
    s.roughness = vertex.roughness;
    s.diffuseAlbedo = Vec3(vertex.diffuseAlbedo);
    s.specularAlbedo = Vec3(vertex.specularAlbedo);
    packNrcInput(s, space, out);
}

} // namespace cynrc
