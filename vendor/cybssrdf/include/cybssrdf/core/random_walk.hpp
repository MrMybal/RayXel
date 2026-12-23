// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/features.hpp"
#include "cybssrdf/core/geometry.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/types.hpp"

#include <cstdint>
#include <span>

namespace cybssrdf {

struct RandomWalkConfig {
    // Safety limit only: Russian roulette ends the paths. Low values lose the light of the longest
    // ones (64 bounces lose a third of the red light of skin).
    uint32_t maxBounces = 4096u;
    uint32_t russianRouletteStart = 4u;
    float russianRouletteMin = 0.05f;
    float boundaryEpsilon = 1e-4f;
    float farRadiusSplit = 0.75f; // dimensionless ||u|| threshold separating near vs far front scatter
};

struct RandomWalkPathResult {
    bool exited = false;
    bool isBacklit = false;       // dot(exitNormal, n_o) < 0
    uint32_t bounces = 0u;
    Vec3 exitPosition{};          // in local tangent frame
    Vec3 exitNormal{0.0f, 0.0f, 1.0f};
    Vec3 throughput{};            // unbiased surviving RGB weight (its three channels sum to 3 at most)
};

// 64-byte POD target block produced by CPU or GPU Random-Walk simulator for one training query.
// Matches Slang struct CyBssrdfTrainTarget identically. The estimates are unbiased averages: with few
// walks, a noisy one can exceed 1.
struct BssrdfTrainTarget {
    float targetFrontRgb[3] = {};  // MC estimate of front-hemisphere reflectance R*_rgb
    float entryU = 0.0f;           // surviving front entry dimensionless tangent u_x
    float targetBackRgb[3] = {};   // MC estimate of back-hemisphere transmittance T*_back,rgb
    float entryV = 0.0f;           // surviving front entry dimensionless tangent u_y
    float targetFarRgb[3] = {};    // MC estimate of front reflectance with ||u|| > farRadiusSplit
    float entryWeight = 0.0f;      // non-negative NLL weight (0 if no front walk survived)
    float meanRadius = 0.0f;       // diagnostic mean exit radius (dimensionless)
    float survivalRate = 0.0f;     // fraction of walks exiting the boundary
    float pad0 = 0.0f;
    float pad1 = 0.0f;
};
static_assert(sizeof(BssrdfTrainTarget) == 64, "BssrdfTrainTarget must be 64 bytes");

// Traces a single exact volumetric Random-Walk path inside `geom` starting at x_o = (0,0,0), n_o = (0,0,1).
[[nodiscard]] RandomWalkPathResult traceRandomWalkSingle(const OpticalParams& optical,
                                                         const GeometryParams& geom,
                                                         const Vec3& viewLocal,
                                                         uint64_t& rngState,
                                                         const RandomWalkConfig& cfg = {}) noexcept;

// Generates one averaged training target using `walksPerSample` independent Random-Walk paths.
[[nodiscard]] BssrdfTrainTarget estimateRandomWalkTarget(const OpticalParams& optical,
                                                         const GeometryParams& geom,
                                                         const Vec3& viewLocal,
                                                         uint32_t walksPerSample,
                                                         uint64_t seed,
                                                         const RandomWalkConfig& cfg = {}) noexcept;

// Draws a random calibrated training query (optical + geometry + view) for `material` (or Universal).
// Its lengths are in centimetres (kDefaultUnitsPerMeter), which the features and targets do not depend on.
void sampleTrainingQuery(MaterialPreset material,
                         uint64_t& rngState,
                         OpticalParams& outOptical,
                         GeometryParams& outGeom,
                         Vec3& outViewLocal) noexcept;

// Parallel CPU batch generation via cynnl::parallelFor (respects IParallelExecutor!).
// Writes `sampleCount * kFeatureDim` floats into `outFeatures` and `sampleCount` targets into `outTargets`.
void generateRandomWalkBatchCpu(MaterialPreset material,
                                uint32_t sampleCount,
                                uint32_t walksPerSample,
                                uint64_t batchSeed,
                                std::span<float> outFeatures,
                                std::span<BssrdfTrainTarget> outTargets,
                                const RandomWalkConfig& cfg = {});

} // namespace cybssrdf
