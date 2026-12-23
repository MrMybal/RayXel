// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// ResolveCausticTargets (3 clean GPU stages):
//   1. mainResolvePositives : reads fine + coarse hash grids -> computes adaptive density
//      E_hat = sum(Phi)/(pi*r_eff^2) with anti-firefly clamp -> emits positive training samples
//      + tangent-plane boundary-ring negative samples + records current cells for next frame's
//      temporal vacated-cell probing.
//   2. mainResolveNegatives : emits explicit zero-target samples from recently vacated cells, then from
//      caller/G-Buffer negative candidates, then from fallback AABB volume samples. One dispatch each: they
//      share targetNegativeSamples, and the first ones must not lose it to the next.
//   3. mainBalancePositives : replicates unique positive samples round-robin when a compact caustic
//      occupies far fewer cells than the negative background (prevents zero collapse).

import cyncc;
import density_cells;

struct ResolvePC {
    NccSpaceParams space;
    uint fineTableSize;
    uint coarseTableSize;
    float fineCellSize;
    uint minFinePhotons;

    uint maxTrainSamples;
    uint targetNegativeSamples;
    uint boundaryNegativesPerCell;
    uint maxExplicitNegatives;

    uint frameSeed;
    float negativeTargetFloor;
    uint maxPrevCells;
    float maxTargetIrradiance; // min(maxIrradianceClamp, maxCausticIrradiance)

    float3 gridOrigin;
    float invFineCellSize;

    float fluxFromFixed;
    float offsetFromFixed;
    uint maxVacatedCells;
    uint negativeStage; // mainResolveNegatives only: NEGATIVE_STAGE_*
};

static const uint VACATED_CELL_FRAMES = 24u; // kVacatedCellFrames in density_estimator.hpp

static const uint NEGATIVE_STAGE_TEMPORAL = 0u;
static const uint NEGATIVE_STAGE_EXPLICIT = 1u;
static const uint NEGATIVE_STAGE_FALLBACK = 2u;

[[vk::push_constant]] ConstantBuffer<ResolvePC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<GpuFineCell> gFineTable;
[[vk::binding(1, 0)]] StructuredBuffer<GpuCoarseCell> gCoarseTable;
[[vk::binding(2, 0)]] StructuredBuffer<NccNegativeSample> gExplicitNegs;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gExplicitNegCount;
[[vk::binding(4, 0)]] StructuredBuffer<NccNegativeSample> gPrevCells; // [maxPrevCells] lit cells, then [maxVacatedCells] that no longer are
[[vk::binding(5, 0)]] StructuredBuffer<uint> gPrevCellCount; // [0] lit, [1] vacated, [2] vacated since the frame before
[[vk::binding(6, 0)]] RWStructuredBuffer<NccNegativeSample> gCurCells;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> gCurCellCount;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gTrainInputs;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gTrainTargets;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> gCounters; // NccDensityCounters

static const uint CELL_WITHOUT_PHOTON = 0xFFFFFFFFu;
static const uint CELL_UNKNOWN = 0xFFFFFFFEu; // every slot is taken by other cells: its photons may have been dropped

uint findFineCell(int3 cell, uint nb) {
    uint mask = gPC.fineTableSize - 1u;
    uint base = cynccHashSpatialCell(cell.x, cell.y, cell.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(cell.x, cell.y, cell.z, nb);
    for (uint p = 0u; p < CYNCC_MAX_PROBES; ++p) {
        uint slot = cynccProbeSlot(base, p, mask);
        uint t = gFineTable[slot].tag;
        if (t == 0u) return CELL_WITHOUT_PHOTON;
        if (t == tag) return slot;
    }
    return CELL_UNKNOWN;
}

// Keeps a vacated cell for the frames that follow; pad0 holds how many are left
void keepVacatedCell(NccNegativeSample cell, uint framesLeft) {
    uint slot = 0u;
    InterlockedAdd(gCurCellCount[1], 1u, slot);
    if (slot < gPC.maxVacatedCells) {
        cell.pad0 = asfloat(framesLeft);
        gCurCells[gPC.maxPrevCells + slot] = cell;
    }
}

// Only a point whose cell surely received no photon is a black sample
bool fineCellIsBlack(float3 pos, uint nb) {
    return findFineCell(cynccFineCellAt(pos, gPC.gridOrigin, gPC.invFineCellSize), nb) == CELL_WITHOUT_PHOTON;
}

float3 lookupCoarseFlux(int3 coarseCell, uint nb, out uint outCount) {
    outCount = 0u;
    uint mask = gPC.coarseTableSize - 1u;
    uint base = cynccHashSpatialCell(coarseCell.x, coarseCell.y, coarseCell.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(coarseCell.x, coarseCell.y, coarseCell.z, nb);
    for (uint p = 0u; p < CYNCC_MAX_PROBES; ++p) {
        uint slot = cynccProbeSlot(base, p, mask);
        uint t = gCoarseTable[slot].tag;
        if (t == 0u) return float3(0.0, 0.0, 0.0);
        if (t == tag) {
            GpuCoarseCell cc = gCoarseTable[slot];
            outCount = cc.count;
            return float3(
                cynccFixed64ToFloat(cc.fluxLo[0], cc.fluxHi[0], gPC.fluxFromFixed),
                cynccFixed64ToFloat(cc.fluxLo[1], cc.fluxHi[1], gPC.fluxFromFixed),
                cynccFixed64ToFloat(cc.fluxLo[2], cc.fluxHi[2], gPC.fluxFromFixed)
            );
        }
    }
    return float3(0.0, 0.0, 0.0);
}

struct CellEstimate {
    float3 centroid;
    float3 normal;
    float3 irradiance;
};

// E = sum(Phi) / area, blended with the coarse cell while the fine one has few photons
CellEstimate estimateCell(GpuFineCell fc) {
    CellEstimate est;
    int3 cell = int3(fc.cell[0], fc.cell[1], fc.cell[2]);
    float3 meanOffset = float3(fc.offset[0], fc.offset[1], fc.offset[2]) * (gPC.offsetFromFixed / float(fc.count));
    est.centroid = clamp(gPC.gridOrigin + (float3(cell) + 0.5 + meanOffset) * gPC.fineCellSize,
                         gPC.space.aabbMin, gPC.space.aabbMax);
    est.normal = cynccSafeNormalize(float3(fc.normal[0], fc.normal[1], fc.normal[2]));

    float3 fluxSum = float3(
        cynccFixed64ToFloat(fc.fluxLo[0], fc.fluxHi[0], gPC.fluxFromFixed),
        cynccFixed64ToFloat(fc.fluxLo[1], fc.fluxHi[1], gPC.fluxFromFixed),
        cynccFixed64ToFloat(fc.fluxLo[2], fc.fluxHi[2], gPC.fluxFromFixed)
    );
    float fineArea = max(cynccVoxelSurfaceArea(gPC.fineCellSize, est.normal), 1e-8);
    float3 eFine = fluxSum / fineArea;
    float3 eEst = eFine;

    if (fc.count < gPC.minFinePhotons && gPC.minFinePhotons > 1u) {
        uint cCount = 0u;
        float3 cFlux = lookupCoarseFlux(cell >> 1, fc.normalBucket, cCount);
        if (cCount > 0u) {
            float coarseArea = max(cynccVoxelSurfaceArea(gPC.fineCellSize * 2.0, est.normal), 1e-8);
            float3 eCoarse = cFlux / coarseArea;
            float alpha = float(fc.count) / float(gPC.minFinePhotons);
            eEst = eFine * alpha + eCoarse * (1.0 - alpha);
        }
    }
    est.irradiance = cynccSanitizeIrradiance(eEst, gPC.maxTargetIrradiance);
    return est;
}

void writeTrainSample(uint idx, float3 pos, float3 normal, float3 target) {
    cynccWritePackedInput(pos, normal, gPC.space, gTrainInputs, idx);
    uint base = idx * 3u;
    gTrainTargets[base + 0u] = target.x;
    gTrainTargets[base + 1u] = target.y;
    gTrainTargets[base + 2u] = target.z;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainResolvePositives(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint slot = cynnlLinearThreadIndex(gid, gtid, 128u);
    if (slot >= gPC.fineTableSize) return;

    GpuFineCell fc = gFineTable[slot];
    if (fc.count == 0u) return;
    CellEstimate est = estimateCell(fc);

    uint maxPos = (gPC.maxTrainSamples * 3u) / 4u;
    uint posSlot = 0u;
    InterlockedAdd(gCounters[1], 1u, posSlot);
    if (posSlot < maxPos) {
        uint trainIdx = 0u;
        InterlockedAdd(gCounters[0], 1u, trainIdx);
        if (trainIdx < gPC.maxTrainSamples) {
            writeTrainSample(trainIdx, est.centroid, est.normal, est.irradiance);
        }
    }

    // Record the cell in gCurCells: next frame's temporal vacated-cell probing, and its slot of this frame
    // for mainBalancePositives
    uint curSlot = 0u;
    InterlockedAdd(gCurCellCount[0], 1u, curSlot);
    if (curSlot < gPC.maxPrevCells) {
        NccNegativeSample ns;
        ns.worldPos = est.centroid;
        ns.flags = 1u;
        ns.surfaceNormal = est.normal;
        ns.pad0 = asfloat(slot);
        gCurCells[curSlot] = ns;
    }

    // Tangent-plane boundary-ring negative probes right outside the caustic edge
    if (gPC.boundaryNegativesPerCell > 0u) {
        float3 t, b;
        cynccBuildOrthonormalBasis(est.normal, t, b);
        uint rng = cynccWangHash(slot * 747796405u + gPC.frameSeed * 2891336453u + 13u);
        uint ringBudget = gPC.targetNegativeSamples / 3u;
        float3 negTarget = float3(gPC.negativeTargetFloor, gPC.negativeTargetFloor, gPC.negativeTargetFloor);

        for (uint k = 0u; k < gPC.boundaryNegativesPerCell; ++k) {
            if (gCounters[3] >= ringBudget) break;
            float angle = cynccRand01(rng) * CYNCC_TWO_PI;
            float dist = gPC.fineCellSize * (1.8 + cynccRand01(rng) * 4.5);
            float3 probe = est.centroid + (t * cos(angle) + b * sin(angle)) * dist;
            if (!cynccIsInsideAabb(probe, gPC.space)) continue;
            if (fineCellIsBlack(probe, fc.normalBucket)) {
                uint ringIdx = 0u;
                InterlockedAdd(gCounters[3], 1u, ringIdx);
                if (ringIdx < ringBudget) {
                    InterlockedAdd(gCounters[2], 1u);
                    uint trainIdx = 0u;
                    InterlockedAdd(gCounters[0], 1u, trainIdx);
                    if (trainIdx < gPC.maxTrainSamples) {
                        writeTrainSample(trainIdx, probe, est.normal, negTarget);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainResolveNegatives(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, gtid, 128u);

    float3 pos = float3(0.0, 0.0, 0.0);
    float3 n = float3(0.0, 1.0, 0.0);
    bool valid = false;

    if (gPC.negativeStage == NEGATIVE_STAGE_TEMPORAL) {
        // Cell that was lit in the previous frame, or vacated less than VACATED_CELL_FRAMES before: unless it
        // is lit now, it is a black sample and stays on the list (the same life as in CpuNccSession::trainFrame)
        uint litCount = min(gPrevCellCount[0], gPC.maxPrevCells);
        uint vacatedCount = min(gPrevCellCount[1], gPC.maxVacatedCells);
        if (idx >= litCount + vacatedCount) return;
        bool wasLit = idx < litCount;
        NccNegativeSample cand = gPrevCells[wasLit ? idx : (gPC.maxPrevCells + idx - litCount)];
        if ((cand.flags & 1u) == 0u || !cynccIsInsideAabb(cand.worldPos, gPC.space)) return;
        pos = cand.worldPos;
        n = cynccSafeNormalize(cand.surfaceNormal);
        uint found = findFineCell(cynccFineCellAt(pos, gPC.gridOrigin, gPC.invFineCellSize), cynccEncodeNormalBucket(n));
        if (found < CELL_UNKNOWN) return;
        if (wasLit) {
            // A quarter of the list is left to the cells that already were on it
            uint fresh = 0u;
            InterlockedAdd(gCurCellCount[2], 1u, fresh);
            if (fresh < (gPC.maxVacatedCells * 3u) / 4u) keepVacatedCell(cand, VACATED_CELL_FRAMES);
        } else if (asuint(cand.pad0) > 1u) {
            keepVacatedCell(cand, asuint(cand.pad0) - 1u);
        }
        valid = true;
    } else if (gPC.negativeStage == NEGATIVE_STAGE_EXPLICIT) {
        // Explicit engine / G-Buffer negative candidate
        if (idx >= min(gExplicitNegCount[0], gPC.maxExplicitNegatives)) return;
        NccNegativeSample cand = gExplicitNegs[idx];
        if ((cand.flags & 1u) != 0u && cynccIsInsideAabb(cand.worldPos, gPC.space)) {
            pos = cand.worldPos;
            n = cynccSafeNormalize(cand.surfaceNormal);
            valid = true;
        }
    } else {
        // Fallback AABB-wide volume/floor negative probe
        if (idx >= gPC.targetNegativeSamples || gCounters[2] >= gPC.targetNegativeSamples) return;
        uint rng = cynccWangHash(idx * 1664525u + gPC.frameSeed * 1013904223u + 97u);
        float3 extent = gPC.space.aabbMax - gPC.space.aabbMin;
        pos = gPC.space.aabbMin + float3(cynccRand01(rng), cynccRand01(rng), cynccRand01(rng)) * extent;
        n = float3(0.0, 1.0, 0.0);
        // Project half onto a known receiver plane if curCells exist
        uint curCount = min(gCurCellCount[0], gPC.maxPrevCells);
        if (curCount > 0u && (idx & 1u) == 0u) {
            NccNegativeSample ref = gCurCells[cynccWangHash(rng) % curCount];
            n = cynccSafeNormalize(ref.surfaceNormal);
            pos = pos - n * dot(pos - ref.worldPos, n);
        }
        valid = cynccIsInsideAabb(pos, gPC.space);
    }

    if (!valid) return;
    uint nb = cynccEncodeNormalBucket(n);
    if (!fineCellIsBlack(pos, nb)) return;

    uint negIdx = 0u;
    InterlockedAdd(gCounters[2], 1u, negIdx);
    if (negIdx >= gPC.targetNegativeSamples) return;

    uint trainIdx = 0u;
    InterlockedAdd(gCounters[0], 1u, trainIdx);
    if (trainIdx < gPC.maxTrainSamples) {
        float3 negTarget = float3(gPC.negativeTargetFloor, gPC.negativeTargetFloor, gPC.negativeTargetFloor);
        writeTrainSample(trainIdx, pos, n, negTarget);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainBalancePositives(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint k = cynnlLinearThreadIndex(gid, gtid, 128u);
    uint uniquePos = min(gCounters[1], (gPC.maxTrainSamples * 3u) / 4u);
    uint negCount = min(gCounters[2], gPC.targetNegativeSamples);
    if (uniquePos == 0u || negCount <= uniquePos * 2u) return;

    uint desiredPos = min(negCount, gPC.maxTrainSamples / 2u);
    if (desiredPos <= uniquePos) return;
    uint extraPos = desiredPos - uniquePos;
    if (k >= extraPos) return;

    // gCounters[0] mixes positives and ring negatives, so the sample is computed again from its cell
    uint curCount = min(gCurCellCount[0], gPC.maxPrevCells);
    if (curCount == 0u) return;
    CellEstimate est = estimateCell(gFineTable[asuint(gCurCells[k % curCount].pad0)]);

    uint trainIdx = 0u;
    InterlockedAdd(gCounters[0], 1u, trainIdx);
    if (trainIdx < gPC.maxTrainSamples) {
        writeTrainSample(trainIdx, est.centroid, est.normal, est.irradiance);
    }
}
