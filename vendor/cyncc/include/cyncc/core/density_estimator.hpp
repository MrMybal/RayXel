// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Multi-scale spatial hash-grid photon density estimator + explicit negative sampler
// (CPU reference mirroring shaders/kernels/hash_accumulate.slang & resolve_targets.slang).

#pragma once

#include "cyncc/core/config.hpp"
#include "cyncc/core/records.hpp"
#include "cyncc/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyncc {

struct DensityResolveStats {
    uint32_t validPhotons = 0u;
    uint32_t occupiedFineCells = 0u;
    uint32_t occupiedCoarseCells = 0u;
    uint32_t positiveSamples = 0u;
    uint32_t negativeSamples = 0u;
    uint32_t totalSamples = 0u;
    float maxEstimatedIrradiance = 0.0f;
};

struct DensityResolveOutput {
    std::vector<float> trainInputs;  // [totalSamples * kNccInputDim]
    std::vector<float> trainTargets; // [totalSamples * kNccOutputDim]
    DensityResolveStats stats{};
};

// Quantizes a unit normal into one of 6 dominant-axis buckets (+X, -X, +Y, -Y, +Z, -Z)
// so photons on perpendicular surfaces (floor vs wall) never bleed across cells.
[[nodiscard]] uint32_t encodeNormalBucket(const Vec3& n) noexcept;

// Exact orientation-compensated surface area intersected by a cubic voxel of side `cellSize`:
//   A_cell(n) = cellSize^2 / (|nx| + |ny| + |nz|) = pi * r_eff^2.
// Equals cellSize^2 on axis-aligned planes and preserves total surface area on tilted planes.
[[nodiscard]] float voxelSurfaceArea(float cellSize, const Vec3& unitNormal) noexcept;

// Deterministic 32-bit cell hash + non-zero tag shared between CPU and Slang GPU kernels.
[[nodiscard]] uint32_t hashSpatialCell(int32_t cx, int32_t cy, int32_t cz, uint32_t normalBucket) noexcept;
[[nodiscard]] uint32_t makeSpatialCellTag(int32_t cx, int32_t cy, int32_t cz, uint32_t normalBucket) noexcept;

class CpuDensityEstimator {
public:
    CpuDensityEstimator() = default;

    // Accumulates `photons` into fine (s) and coarse (2s) spatial hash grids, resolves
    // irradiance targets E_hat = sum(Phi) / (pi * r_eff^2) with adaptive fine/coarse blending
    // and anti-firefly clamping, and injects explicit zero-target negative samples from:
    //   1. `negativeCandidates` (e.g. G-Buffer / diffuse receiver points) whose cells are empty,
    //   2. tangent-plane boundary-ring empty neighbors around occupied caustic cells, and
    //   3. fallback AABB-stratified empty samples if needed to hit targetNegativeSamples.
    void resolve(std::span<const NccPhotonHit> photons,
                 std::span<const NccNegativeSample> negativeCandidates,
                 const NccSpaceParams& space,
                 const NccDensityConfig& cfg,
                 uint64_t frameSeed,
                 DensityResolveOutput& out) const;

private:
    struct HashCell {
        uint32_t tag = 0u;
        uint32_t count = 0u;
        Vec3 fluxSum{0.0f, 0.0f, 0.0f};
        Vec3 posSum{0.0f, 0.0f, 0.0f};
        Vec3 normalSum{0.0f, 0.0f, 0.0f};
        int32_t cx = 0;
        int32_t cy = 0;
        int32_t cz = 0;
        uint32_t normalBucket = 0u;
    };

    static void insertPhoton(std::vector<HashCell>& table,
                             uint32_t tableMask,
                             int32_t cx,
                             int32_t cy,
                             int32_t cz,
                             uint32_t nb,
                             const Vec3& pos,
                             const Vec3& normal,
                             const Vec3& flux) noexcept;

    [[nodiscard]] static const HashCell* lookupCell(const std::vector<HashCell>& table,
                                                    uint32_t tableMask,
                                                    int32_t cx,
                                                    int32_t cy,
                                                    int32_t cz,
                                                    uint32_t nb) noexcept;
};

} // namespace cyncc
