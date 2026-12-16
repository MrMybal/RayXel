// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Shared std430 / scalar GPU-CPU structures (bit-exact mirror of shaders/public/cyncc.slang).

#pragma once

#include "cyncc/core/types.hpp"

#include <cstdint>

namespace cyncc {

// Bit flags on NccSpaceParams::flags
inline constexpr uint32_t kSpaceFlagDivideByPi = 1u << 0; // Composite uses (albedo / pi) * irradiance

// Bit flags on NccQuery::flags
inline constexpr uint32_t kQueryFlagValid = 1u << 0;
inline constexpr uint32_t kQueryFlagSkipAlbedo = 1u << 1; // Output raw caustic irradiance without albedo multiply

// Bit flags on NccPhotonHit::flags
inline constexpr uint32_t kPhotonFlagValid = 1u << 0;
inline constexpr uint32_t kPhotonFlagRefractive = 1u << 1;
inline constexpr uint32_t kPhotonFlagReflective = 1u << 2;

// 48 bytes, 4-byte scalar aligned, identical in std430 and scalar layout.
struct NccSpaceParams {
    Vec3 aabbMin{-3.0f, -0.05f, -3.0f};
    float maxCausticIrradiance = 64.0f;

    Vec3 aabbMax{3.0f, 2.5f, 3.0f};
    float irradianceFloor = 0.0f; // Optional sub-floor zero clamp (0 = disabled)

    uint32_t flags = kSpaceFlagDivideByPi;
    float causticScale = 1.0f; // User multiplier on predicted irradiance
    uint32_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
};
static_assert(sizeof(NccSpaceParams) == 48);

// 48 bytes, 16-byte aligned: emitted by the light-to-specular-to-diffuse photon tracer.
struct alignas(16) NccPhotonHit {
    Vec3 worldPos{0.0f, 0.0f, 0.0f};
    uint32_t flags = kPhotonFlagValid;

    Vec3 surfaceNormal{0.0f, 1.0f, 0.0f};
    float pad0 = 0.0f;

    Vec3 fluxRGB{0.0f, 0.0f, 0.0f};
    float pad1 = 0.0f;
};
static_assert(sizeof(NccPhotonHit) == 48);

// 64 bytes, 16-byte aligned: Mode 1 Wavefront query submitted by the host renderer.
struct alignas(16) NccQuery {
    Vec3 worldPos{0.0f, 0.0f, 0.0f};
    uint32_t pixelIndex = 0u;

    Vec3 surfaceNormal{0.0f, 1.0f, 0.0f};
    uint32_t flags = kQueryFlagValid;

    Vec3 diffuseAlbedo{1.0f, 1.0f, 1.0f};
    float pad0 = 0.0f;

    Vec3 throughput{1.0f, 1.0f, 1.0f};
    float pad1 = 0.0f;
};
static_assert(sizeof(NccQuery) == 64);

// 32 bytes, 16-byte aligned: candidate diffuse surface sample for explicit negative sampling.
struct alignas(16) NccNegativeSample {
    Vec3 worldPos{0.0f, 0.0f, 0.0f};
    uint32_t flags = 1u; // bit 0: valid

    Vec3 surfaceNormal{0.0f, 1.0f, 0.0f};
    float pad0 = 0.0f;
};
static_assert(sizeof(NccNegativeSample) == 32);

// Helpers matching shaders/public/cyncc.slang bit-for-bit.
[[nodiscard]] inline bool isInsideCausticAabb(const Vec3& worldPos, const NccSpaceParams& space) noexcept {
    return worldPos.x >= space.aabbMin.x && worldPos.x <= space.aabbMax.x &&
           worldPos.y >= space.aabbMin.y && worldPos.y <= space.aabbMax.y &&
           worldPos.z >= space.aabbMin.z && worldPos.z <= space.aabbMax.z;
}

[[nodiscard]] inline Vec3 normalizeCausticPos(const Vec3& worldPos, const NccSpaceParams& space) noexcept {
    const Vec3 extent = maxVec3(space.aabbMax - space.aabbMin, {1e-6f, 1e-6f, 1e-6f});
    return clampVec3((worldPos - space.aabbMin) / extent, 0.0f, 1.0f);
}

inline void packNccInput(const Vec3& worldPos,
                         const Vec3& surfaceNormal,
                         const NccSpaceParams& space,
                         float out[kNccInputDim]) noexcept {
    const Vec3 p = normalizeCausticPos(worldPos, space);
    const Vec3 n = safeNormalize(surfaceNormal);
    out[0] = p.x;
    out[1] = p.y;
    out[2] = p.z;
    out[3] = n.x;
    out[4] = n.y;
    out[5] = n.z;
}

[[nodiscard]] inline Vec3 finishCausticIrradiance(const Vec3& rawPred, const NccSpaceParams& space) noexcept {
    Vec3 e = sanitizeIrradiance(rawPred, space.maxCausticIrradiance);
    if (space.irradianceFloor > 0.0f) {
        if (e.x < space.irradianceFloor) e.x = 0.0f;
        if (e.y < space.irradianceFloor) e.y = 0.0f;
        if (e.z < space.irradianceFloor) e.z = 0.0f;
    }
    return e * space.causticScale;
}

[[nodiscard]] inline Vec3 remodulateCausticRadiance(const Vec3& irradiance,
                                                    const Vec3& diffuseAlbedo,
                                                    const NccSpaceParams& space,
                                                    bool skipAlbedo = false) noexcept {
    if (skipAlbedo) {
        return irradiance;
    }
    const Vec3 kd = clampVec3(diffuseAlbedo, 0.0f, 1.0f);
    const float brdfNorm = ((space.flags & kSpaceFlagDivideByPi) != 0u) ? kInvPi : 1.0f;
    return kd * irradiance * brdfNorm;
}

} // namespace cyncc
