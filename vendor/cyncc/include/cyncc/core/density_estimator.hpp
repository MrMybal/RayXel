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
    // Photons that found no free slot near their own in a hash table: their light is lost. Raise
    // NccDensityConfig::fineTableSize / coarseTableSize (see recommendedTableSize()) when these are not 0.
    uint32_t droppedFinePhotons = 0u;
    uint32_t droppedCoarsePhotons = 0u;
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

// Seed of the random draws of one frame, shared by the CPU and Vulkan sessions.
[[nodiscard]] constexpr uint64_t densityFrameSeed(uint64_t seed, uint64_t frameIndex) noexcept {
    return seed ^ (frameIndex * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull);
}

// Origin of both hash grids for one frame: aabbMin moved back by a random part of a coarse cell, drawn
// from `frameSeed`. A grid that starts at aabbMin itself puts round coordinates (a floor at y = 0) on the
// faces of its cells, where rounding deals the photons of one surface out to two cells: each then has half
// of the flux for a whole area. A coarse cell (x, y, z) holds the fine cells 2x .. 2x + 1, and so on.
[[nodiscard]] Vec3 densityGridOrigin(const NccSpaceParams& space, float fineCellSize, uint64_t frameSeed) noexcept;

struct SpatialCell {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
};

// Fine cell of a point inside the box (the coarse cell is each coordinate halved, rounded down).
[[nodiscard]] SpatialCell fineCellAt(const Vec3& worldPos, const Vec3& gridOrigin, float fineCellSize) noexcept;

// A cell that the caustic leaves is a black sample in the frame it is left and in the next
// kVacatedCellFrames, unless light comes back: otherwise the cache keeps a trail. Both sessions remember up
// to kMaxVacatedCells of them, three quarters of which may be new ones.
inline constexpr uint32_t kVacatedCellFrames = 24u;
inline constexpr uint32_t kMaxVacatedCells = 2048u;

class CpuDensityEstimator {
public:
    CpuDensityEstimator() = default;

    // Accumulates `photons` into fine (s) and coarse (2s) spatial hash grids whose origin
    // densityGridOrigin() moves with `frameSeed`, resolves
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
        double fluxSum[3] = {0.0, 0.0, 0.0};
        double offsetSum[3] = {0.0, 0.0, 0.0}; // from the center of the cell, in cells (-0.5 .. 0.5 each)
        Vec3 normalSum{0.0f, 0.0f, 0.0f};
        int32_t cx = 0;
        int32_t cy = 0;
        int32_t cz = 0;
        uint32_t normalBucket = 0u;
    };

    // false: no slot left for this cell, the photon is not counted
    static bool insertPhoton(std::vector<HashCell>& table,
                             uint32_t tableMask,
                             int32_t cx,
                             int32_t cy,
                             int32_t cz,
                             uint32_t nb,
                             const Vec3& offset,
                             const Vec3& normal,
                             const Vec3& flux) noexcept;

    // nullptr with outTableFull: every slot of the search is taken by other cells, so the photons of this
    // cell, if there were any, were dropped
    [[nodiscard]] static const HashCell* lookupCell(const std::vector<HashCell>& table,
                                                    uint32_t tableMask,
                                                    int32_t cx,
                                                    int32_t cy,
                                                    int32_t cz,
                                                    uint32_t nb,
                                                    bool& outTableFull) noexcept;
};

} // namespace cyncc
