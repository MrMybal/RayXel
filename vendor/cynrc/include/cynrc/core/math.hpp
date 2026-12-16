// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrc/core/records.hpp"
#include "cynrc/core/types.hpp"

#include <span>

namespace cynrc {

// ---------------------------------------------------------------------------
// 1. Scene Space Normalization (AABB Linear + Spherical/Log Contraction)
//    Exact mirror of cynrcNormalizePosition() in shaders/public/cynrc.slang
// ---------------------------------------------------------------------------
[[nodiscard]] Vec3 normalizeScenePosition(Vec3 worldPos, const NrcSpaceParams& space) noexcept;

// ---------------------------------------------------------------------------
// 2. Area / Spread Path Termination Heuristic (Mueller et al. SIGGRAPH 2021)
//    a_0 = ||x_0 - x_1||^2 / (4 * pi * |cos theta_0|)
//    sqrt(a_n) = sum_{k=2..n} sqrt(||x_{k-1} - x_k||^2 / (p(w_k) * |cos theta_k|))
//    terminate iff (sqrt(a_n))^2 > c * a_0
// ---------------------------------------------------------------------------
[[nodiscard]] float computePrimarySpread(float hitDistance, float absCosTheta0) noexcept;
[[nodiscard]] float updatePathSpread(float currentSpreadSqrt,
                                     float segmentDistance,
                                     float bsdfPdf,
                                     float absCosTheta) noexcept;
[[nodiscard]] bool shouldTerminatePath(float currentSpreadSqrt,
                                       float primarySpreadA0,
                                       float terminationC) noexcept;

// ---------------------------------------------------------------------------
// 3. Reflectance Factorization / Albedo Demodulation & Remodulation
// ---------------------------------------------------------------------------
[[nodiscard]] Vec3 computeReflectanceFactor(Vec3 diffuseAlbedo, Vec3 specularAlbedo) noexcept;

[[nodiscard]] Vec3 demodulateRadiance(Vec3 scatteredRadiance,
                                      Vec3 diffuseAlbedo,
                                      Vec3 specularAlbedo,
                                      float demodEpsilon,
                                      bool enableFactorization) noexcept;

// Exact inverse of demodulateRadiance: multiplies by (r + demodEpsilon) per channel, and by 0 where
// the reflectance factor r is 0 (a surface that scatters nothing in that channel).
[[nodiscard]] Vec3 remodulateRadiance(Vec3 cachedRadiance,
                                      Vec3 diffuseAlbedo,
                                      Vec3 specularAlbedo,
                                      float demodEpsilon,
                                      bool enableFactorization) noexcept;

[[nodiscard]] Vec3 sanitizeAndClampRadiance(Vec3 radiance, float maxRadiance) noexcept;

// ---------------------------------------------------------------------------
// 4. Canonical 16-float NRC Input Packing
//    [0..2]  posNorm in [0,1]^3
//    [3..5]  unit viewDir
//    [6..8]  unit normal
//    [9]     mapped roughness in [0,1]
//    [10..12] diffuseAlbedo in [0,1]^3
//    [13..15] specularAlbedo in [0,1]^3
// ---------------------------------------------------------------------------
void packNrcInput(const NrcSurfaceSample& sample,
                  const NrcSpaceParams& space,
                  std::span<float, kNrcInputDim> out) noexcept;

void packQueryInput(const NrcQuery& query,
                    const NrcSpaceParams& space,
                    std::span<float, kNrcInputDim> out) noexcept;

void packTrainVertexInput(const NrcTrainVertex& vertex,
                          const NrcSpaceParams& space,
                          std::span<float, kNrcInputDim> out) noexcept;

} // namespace cynrc
