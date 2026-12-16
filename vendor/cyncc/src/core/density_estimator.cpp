// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/core/density_estimator.hpp"

#include <algorithm>
#include <cmath>

namespace cyncc {

namespace {

inline constexpr uint32_t kMaxProbeSteps = 16u;

inline int32_t floorToCell(float x) noexcept {
    return static_cast<int32_t>(std::floor(x));
}

inline void appendSample(std::vector<float>& inputs,
                         std::vector<float>& targets,
                         const Vec3& worldPos,
                         const Vec3& normal,
                         const Vec3& irradiance,
                         const NccSpaceParams& space) {
    float packed[kNccInputDim];
    packNccInput(worldPos, normal, space, packed);
    for (uint32_t d = 0u; d < kNccInputDim; ++d) {
        inputs.push_back(packed[d]);
    }
    targets.push_back(irradiance.x);
    targets.push_back(irradiance.y);
    targets.push_back(irradiance.z);
}

} // namespace

uint32_t encodeNormalBucket(const Vec3& n) noexcept {
    const float ax = std::fabs(n.x);
    const float ay = std::fabs(n.y);
    const float az = std::fabs(n.z);
    if (ax >= ay && ax >= az) {
        return (n.x >= 0.0f) ? 0u : 1u;
    }
    if (ay >= ax && ay >= az) {
        return (n.y >= 0.0f) ? 2u : 3u;
    }
    return (n.z >= 0.0f) ? 4u : 5u;
}

float voxelSurfaceArea(float cellSize, const Vec3& unitNormal) noexcept {
    const float l1 = std::fabs(unitNormal.x) + std::fabs(unitNormal.y) + std::fabs(unitNormal.z);
    const float denom = std::max(l1, 1.0f);
    return (cellSize * cellSize) / denom;
}

uint32_t hashSpatialCell(int32_t cx, int32_t cy, int32_t cz, uint32_t normalBucket) noexcept {
    uint32_t h = static_cast<uint32_t>(cx) * 73856093u;
    h ^= static_cast<uint32_t>(cy) * 19349663u;
    h ^= static_cast<uint32_t>(cz) * 83492791u;
    h ^= (normalBucket + 1u) * 2654435761u;
    return wangHash(h);
}

uint32_t makeSpatialCellTag(int32_t cx, int32_t cy, int32_t cz, uint32_t normalBucket) noexcept {
    // Mix with independent primes; guarantee non-zero so 0 uniquely denotes an empty slot.
    uint32_t t = static_cast<uint32_t>(cx) * 0x9E3779B1u;
    t ^= static_cast<uint32_t>(cy) * 0x85EBCA77u;
    t ^= static_cast<uint32_t>(cz) * 0xC2B2AE3Du;
    t ^= (normalBucket + 17u) * 0x27D4EB2Fu;
    t = wangHash(t ^ (t >> 13u));
    return (t == 0u) ? 1u : t;
}

void CpuDensityEstimator::insertPhoton(std::vector<HashCell>& table,
                                       uint32_t tableMask,
                                       int32_t cx,
                                       int32_t cy,
                                       int32_t cz,
                                       uint32_t nb,
                                       const Vec3& pos,
                                       const Vec3& normal,
                                       const Vec3& flux) noexcept {
    const uint32_t base = hashSpatialCell(cx, cy, cz, nb) & tableMask;
    const uint32_t tag = makeSpatialCellTag(cx, cy, cz, nb);
    for (uint32_t p = 0u; p < kMaxProbeSteps; ++p) {
        HashCell& cell = table[(base + p) & tableMask];
        if (cell.tag == 0u) {
            cell.tag = tag;
            cell.cx = cx;
            cell.cy = cy;
            cell.cz = cz;
            cell.normalBucket = nb;
            cell.count = 1u;
            cell.fluxSum = flux;
            cell.posSum = pos;
            cell.normalSum = normal;
            return;
        }
        if (cell.tag == tag && cell.cx == cx && cell.cy == cy && cell.cz == cz && cell.normalBucket == nb) {
            cell.count += 1u;
            cell.fluxSum += flux;
            cell.posSum += pos;
            cell.normalSum += normal;
            return;
        }
    }
}

const CpuDensityEstimator::HashCell* CpuDensityEstimator::lookupCell(const std::vector<HashCell>& table,
                                                                     uint32_t tableMask,
                                                                     int32_t cx,
                                                                     int32_t cy,
                                                                     int32_t cz,
                                                                     uint32_t nb) noexcept {
    const uint32_t base = hashSpatialCell(cx, cy, cz, nb) & tableMask;
    const uint32_t tag = makeSpatialCellTag(cx, cy, cz, nb);
    for (uint32_t p = 0u; p < kMaxProbeSteps; ++p) {
        const HashCell& cell = table[(base + p) & tableMask];
        if (cell.tag == 0u) {
            return nullptr;
        }
        if (cell.tag == tag && cell.cx == cx && cell.cy == cy && cell.cz == cz && cell.normalBucket == nb) {
            return &cell;
        }
    }
    return nullptr;
}

void CpuDensityEstimator::resolve(std::span<const NccPhotonHit> photons,
                                  std::span<const NccNegativeSample> negativeCandidates,
                                  const NccSpaceParams& space,
                                  const NccDensityConfig& cfg,
                                  uint64_t frameSeed,
                                  DensityResolveOutput& out) const {
    out.trainInputs.clear();
    out.trainTargets.clear();
    out.stats = {};

    const uint32_t fineMask = cfg.fineTableSize - 1u;
    const uint32_t coarseMask = cfg.coarseTableSize - 1u;
    const float fineSize = std::max(cfg.fineCellSize, 1e-5f);
    const float coarseSize = fineSize * 2.0f;
    const float invFine = 1.0f / fineSize;
    const float invCoarse = 1.0f / coarseSize;
    const float clampMax = std::min(cfg.maxIrradianceClamp, space.maxCausticIrradiance);

    std::vector<HashCell> fineTable(cfg.fineTableSize);
    std::vector<HashCell> coarseTable(cfg.coarseTableSize);

    // 1. Accumulate valid photons into both fine (s) and coarse (2s) spatial hash grids
    for (const NccPhotonHit& hit : photons) {
        if ((hit.flags & kPhotonFlagValid) == 0u) {
            continue;
        }
        if (!isFiniteVec3(hit.worldPos) || !isFiniteVec3(hit.surfaceNormal) || !isFiniteVec3(hit.fluxRGB)) {
            continue;
        }
        if (!isInsideCausticAabb(hit.worldPos, space)) {
            continue;
        }
        const Vec3 flux = maxVec3(hit.fluxRGB, {0.0f, 0.0f, 0.0f});
        if (flux.x + flux.y + flux.z <= 0.0f) {
            continue;
        }
        const Vec3 n = safeNormalize(hit.surfaceNormal);
        const uint32_t nb = encodeNormalBucket(n);
        const Vec3 rel = hit.worldPos - space.aabbMin;

        const int32_t fx = floorToCell(rel.x * invFine);
        const int32_t fy = floorToCell(rel.y * invFine);
        const int32_t fz = floorToCell(rel.z * invFine);
        insertPhoton(fineTable, fineMask, fx, fy, fz, nb, hit.worldPos, n, flux);

        const int32_t cx = floorToCell(rel.x * invCoarse);
        const int32_t cy = floorToCell(rel.y * invCoarse);
        const int32_t cz = floorToCell(rel.z * invCoarse);
        insertPhoton(coarseTable, coarseMask, cx, cy, cz, nb, hit.worldPos, n, flux);

        out.stats.validPhotons += 1u;
    }

    for (const HashCell& c : coarseTable) {
        if (c.count > 0u) {
            out.stats.occupiedCoarseCells += 1u;
        }
    }

    const uint32_t maxTotal = cfg.maxTrainSamples;
    const uint32_t maxPositives = (maxTotal * 3u) / 4u; // Reserve at least 25% for explicit negatives
    out.trainInputs.reserve(static_cast<size_t>(maxTotal) * kNccInputDim);
    out.trainTargets.reserve(static_cast<size_t>(maxTotal) * kNccOutputDim);

    // 2. Emit positive training samples from occupied fine cells with multi-scale adaptive density
    //    E_hat = alpha * E_fine + (1 - alpha) * E_coarse, where E = sum(Phi) / (pi * r_eff^2)
    uint32_t rng = wangHash(static_cast<uint32_t>(frameSeed ^ (frameSeed >> 32u)) ^ 0xA511E9B3u);
    std::vector<uint32_t> occupiedFineIndices;
    occupiedFineIndices.reserve(4096u);

    for (uint32_t i = 0u; i < cfg.fineTableSize; ++i) {
        const HashCell& fc = fineTable[i];
        if (fc.count == 0u) {
            continue;
        }
        out.stats.occupiedFineCells += 1u;
        occupiedFineIndices.push_back(i);

        if (out.stats.positiveSamples >= maxPositives) {
            continue;
        }

        const float invCount = 1.0f / static_cast<float>(fc.count);
        const Vec3 centroid = fc.posSum * invCount;
        const Vec3 meanNormal = safeNormalize(fc.normalSum);
        const float fineArea = std::max(voxelSurfaceArea(fineSize, meanNormal), 1e-8f);
        const Vec3 eFine = fc.fluxSum / fineArea;

        Vec3 eEst = eFine;
        if (fc.count < cfg.minFinePhotons && cfg.minFinePhotons > 1u) {
            const Vec3 rel = centroid - space.aabbMin;
            const int32_t cx = floorToCell(rel.x * invCoarse);
            const int32_t cy = floorToCell(rel.y * invCoarse);
            const int32_t cz = floorToCell(rel.z * invCoarse);
            if (const HashCell* cc = lookupCell(coarseTable, coarseMask, cx, cy, cz, fc.normalBucket)) {
                const float coarseArea = std::max(voxelSurfaceArea(coarseSize, meanNormal), 1e-8f);
                const Vec3 eCoarse = cc->fluxSum / coarseArea;
                const float alpha = static_cast<float>(fc.count) / static_cast<float>(cfg.minFinePhotons);
                eEst = eFine * alpha + eCoarse * (1.0f - alpha);
            }
        }

        eEst = sanitizeIrradiance(eEst, clampMax);
        out.stats.maxEstimatedIrradiance =
            std::max(out.stats.maxEstimatedIrradiance, std::max({eEst.x, eEst.y, eEst.z}));

        appendSample(out.trainInputs, out.trainTargets, centroid, meanNormal, eEst, space);
        out.stats.positiveSamples += 1u;
    }

    // Helper: tests whether a world point + normal has ZERO photons in its fine cell,
    // ensuring an exact partition of space (every fine cell is either positive or eligible negative).
    auto isStrictlyEmpty = [&](const Vec3& pos, uint32_t nb) noexcept -> bool {
        const Vec3 rel = pos - space.aabbMin;
        const int32_t fx = floorToCell(rel.x * invFine);
        const int32_t fy = floorToCell(rel.y * invFine);
        const int32_t fz = floorToCell(rel.z * invFine);
        return lookupCell(fineTable, fineMask, fx, fy, fz, nb) == nullptr;
    };

    const uint32_t maxNegatives = std::min(cfg.targetNegativeSamples, maxTotal - out.stats.positiveSamples);

    // 2b. Class-balance positive cells BEFORE appending negatives so layout stays strictly contiguous:
    //     [0 .. positiveSamples) = positives, [positiveSamples .. totalSamples) = negatives.
    const uint32_t uniquePos = out.stats.positiveSamples;
    if (uniquePos > 0u && maxNegatives > uniquePos * 2u) {
        const uint32_t desiredPos = std::min(maxNegatives, maxTotal / 2u);
        if (desiredPos > uniquePos) {
            const uint32_t extraPos = desiredPos - uniquePos;
            for (uint32_t k = 0u; k < extraPos; ++k) {
                const uint32_t src = k % uniquePos;
                const size_t inBase = static_cast<size_t>(src) * kNccInputDim;
                const size_t tgtBase = static_cast<size_t>(src) * kNccOutputDim;
                for (uint32_t d = 0u; d < kNccInputDim; ++d) {
                    out.trainInputs.push_back(out.trainInputs[inBase + d]);
                }
                for (uint32_t c = 0u; c < kNccOutputDim; ++c) {
                    out.trainTargets.push_back(out.trainTargets[tgtBase + c]);
                }
            }
            out.stats.positiveSamples += extraPos;
        }
    }
    const uint32_t negBudget = std::min(cfg.targetNegativeSamples, maxTotal - out.stats.positiveSamples);

    const Vec3 negTarget{cfg.negativeTargetFloor, cfg.negativeTargetFloor, cfg.negativeTargetFloor};

    // 3a. Explicit negative samples from engine / G-Buffer receiver candidates & temporal vacated probes
    //     (prioritized up to 65% of negative budget so visible surfaces and vacated moving caustics
    //      always receive immediate zero-target supervision!)
    const uint32_t explicitBudget = (negBudget * 13u) / 20u;
    for (const NccNegativeSample& cand : negativeCandidates) {
        if (out.stats.negativeSamples >= explicitBudget) {
            break;
        }
        if ((cand.flags & 1u) == 0u || !isFiniteVec3(cand.worldPos) || !isFiniteVec3(cand.surfaceNormal)) {
            continue;
        }
        if (!isInsideCausticAabb(cand.worldPos, space)) {
            continue;
        }
        const Vec3 n = safeNormalize(cand.surfaceNormal);
        const uint32_t nb = encodeNormalBucket(n);
        if (isStrictlyEmpty(cand.worldPos, nb)) {
            appendSample(out.trainInputs, out.trainTargets, cand.worldPos, n, negTarget, space);
            out.stats.negativeSamples += 1u;
        }
    }

    // 3b. Tangent-plane boundary-ring negative samples right outside occupied caustic cells
    //     (forces razor-sharp caustic silhouettes with zero glowing halo!)
    if (cfg.boundaryNegativesPerCell > 0u && !occupiedFineIndices.empty()) {
        const uint32_t ringBudget = std::min(negBudget,
                                             out.stats.negativeSamples +
                                                 static_cast<uint32_t>(occupiedFineIndices.size()) * cfg.boundaryNegativesPerCell);
        for (uint32_t idx : occupiedFineIndices) {
            if (out.stats.negativeSamples >= ringBudget) {
                break;
            }
            const HashCell& fc = fineTable[idx];
            const float invCount = 1.0f / static_cast<float>(fc.count);
            const Vec3 centroid = fc.posSum * invCount;
            const Vec3 n = safeNormalize(fc.normalSum);
            Vec3 t{}, b{};
            buildOrthonormalBasis(n, t, b);

            for (uint32_t k = 0u; k < cfg.boundaryNegativesPerCell && out.stats.negativeSamples < ringBudget; ++k) {
                const float angle = rand01(rng) * kTwoPi;
                const float dist = fineSize * (1.8f + rand01(rng) * 4.5f);
                const Vec3 probe = centroid + (t * std::cos(angle) + b * std::sin(angle)) * dist;
                if (!isInsideCausticAabb(probe, space)) {
                    continue;
                }
                if (isStrictlyEmpty(probe, fc.normalBucket)) {
                    appendSample(out.trainInputs, out.trainTargets, probe, n, negTarget, space);
                    out.stats.negativeSamples += 1u;
                }
            }
        }
    }

    // 3c. Fallback AABB-wide volume/surface negative samples if caller supplied too few candidates
    const Vec3 extent = space.aabbMax - space.aabbMin;
    uint32_t attempts = 0u;
    const uint32_t maxAttempts = (negBudget - out.stats.negativeSamples) * 3u + 64u;
    while (out.stats.negativeSamples < negBudget && attempts < maxAttempts) {
        ++attempts;
        Vec3 pos{
            space.aabbMin.x + rand01(rng) * extent.x,
            space.aabbMin.y + rand01(rng) * extent.y,
            space.aabbMin.z + rand01(rng) * extent.z
        };
        Vec3 n{0.0f, 1.0f, 0.0f};
        // If we have occupied cells, project half of fallback negatives onto the dominant receiver plane
        if (!occupiedFineIndices.empty() && (attempts & 1u) == 0u) {
            const HashCell& ref = fineTable[occupiedFineIndices[wangHash(rng) % occupiedFineIndices.size()]];
            const Vec3 refCentroid = ref.posSum * (1.0f / static_cast<float>(ref.count));
            n = safeNormalize(ref.normalSum);
            pos = pos - n * dot(pos - refCentroid, n);
            if (!isInsideCausticAabb(pos, space)) {
                continue;
            }
        }
        const uint32_t nb = encodeNormalBucket(n);
        if (isStrictlyEmpty(pos, nb)) {
            appendSample(out.trainInputs, out.trainTargets, pos, n, negTarget, space);
            out.stats.negativeSamples += 1u;
        }
    }

    out.stats.totalSamples = out.stats.positiveSamples + out.stats.negativeSamples;
}

} // namespace cyncc
