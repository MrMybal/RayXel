// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// ResolveCausticTargets (3 clean GPU stages):
//   1. mainResolvePositives : reads fine + coarse hash grids -> computes adaptive density
//      E_hat = sum(Phi)/(pi*r_eff^2) with anti-firefly clamp -> emits positive training samples
//      + tangent-plane boundary-ring negative samples + records current cells for next frame's
//      temporal vacated-cell probing.
//   2. mainResolveNegatives : emits explicit zero-target samples from previous-frame vacated cells,
//      caller/G-Buffer negative candidates, and fallback AABB volume samples.
//   3. mainBalancePositives : replicates unique positive samples round-robin when a compact caustic
//      occupies far fewer cells than the negative background (prevents zero collapse).

import cyncc;

struct GpuHashCell {
    uint tag;
    uint count;
    uint normalBucket;
    uint pad0;

    uint fluxBitsX;
    uint fluxBitsY;
    uint fluxBitsZ;
    uint posBitsX;

    uint posBitsY;
    uint posBitsZ;
    uint normBitsX;
    uint normBitsY;

    uint normBitsZ;
    uint pad1;
    uint pad2;
    uint pad3;
};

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
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<ResolvePC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<GpuHashCell> gFineTable;
[[vk::binding(1, 0)]] StructuredBuffer<GpuHashCell> gCoarseTable;
[[vk::binding(2, 0)]] StructuredBuffer<NccNegativeSample> gExplicitNegs;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gExplicitNegCount;
[[vk::binding(4, 0)]] StructuredBuffer<NccNegativeSample> gPrevCells;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gPrevCellCount;
[[vk::binding(6, 0)]] RWStructuredBuffer<NccNegativeSample> gCurCells;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> gCurCellCount;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gTrainInputs;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gTrainTargets;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> gCounters; // [0]=totalTrain, [1]=uniquePos, [2]=negCount

bool fineCellOccupied(float3 pos, uint nb) {
    float3 rel = pos - gPC.space.aabbMin;
    int3 fc = int3(floor(rel / max(gPC.fineCellSize, 1e-5)));
    uint mask = gPC.fineTableSize - 1u;
    uint base = cynccHashSpatialCell(fc.x, fc.y, fc.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(fc.x, fc.y, fc.z, nb);
    for (uint p = 0u; p < 16u; ++p) {
        uint slot = (base + p) & mask;
        uint t = gFineTable[slot].tag;
        if (t == 0u) return false;
        if (t == tag && gFineTable[slot].count > 0u) return true;
    }
    return false;
}

float3 lookupCoarseFlux(float3 pos, uint nb, out uint outCount) {
    outCount = 0u;
    float3 rel = pos - gPC.space.aabbMin;
    int3 cc = int3(floor(rel / max(gPC.fineCellSize * 2.0, 1e-5)));
    uint mask = gPC.coarseTableSize - 1u;
    uint base = cynccHashSpatialCell(cc.x, cc.y, cc.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(cc.x, cc.y, cc.z, nb);
    for (uint p = 0u; p < 16u; ++p) {
        uint slot = (base + p) & mask;
        uint t = gCoarseTable[slot].tag;
        if (t == 0u) return float3(0.0, 0.0, 0.0);
        if (t == tag) {
            outCount = gCoarseTable[slot].count;
            return float3(
                asfloat(gCoarseTable[slot].fluxBitsX),
                asfloat(gCoarseTable[slot].fluxBitsY),
                asfloat(gCoarseTable[slot].fluxBitsZ)
            );
        }
    }
    return float3(0.0, 0.0, 0.0);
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
void mainResolvePositives(uint3 tid : SV_DispatchThreadID) {
    uint slot = tid.x;
    if (slot >= gPC.fineTableSize) return;

    GpuHashCell fc = gFineTable[slot];
    if (fc.count == 0u) return;

    float invCount = 1.0 / float(fc.count);
    float3 centroid = float3(asfloat(fc.posBitsX), asfloat(fc.posBitsY), asfloat(fc.posBitsZ)) * invCount;
    float3 meanNormal = cynccSafeNormalize(float3(asfloat(fc.normBitsX), asfloat(fc.normBitsY), asfloat(fc.normBitsZ)));
    float3 fluxSum = float3(asfloat(fc.fluxBitsX), asfloat(fc.fluxBitsY), asfloat(fc.fluxBitsZ));

    float fineArea = max(cynccVoxelSurfaceArea(gPC.fineCellSize, meanNormal), 1e-8);
    float3 eFine = fluxSum / fineArea;
    float3 eEst = eFine;

    if (fc.count < gPC.minFinePhotons && gPC.minFinePhotons > 1u) {
        uint cCount = 0u;
        float3 cFlux = lookupCoarseFlux(centroid, fc.normalBucket, cCount);
        if (cCount > 0u) {
            float coarseArea = max(cynccVoxelSurfaceArea(gPC.fineCellSize * 2.0, meanNormal), 1e-8);
            float3 eCoarse = cFlux / coarseArea;
            float alpha = float(fc.count) / float(gPC.minFinePhotons);
            eEst = eFine * alpha + eCoarse * (1.0 - alpha);
        }
    }

    eEst = cynccFinishIrradiance(eEst, gPC.space);

    uint maxPos = (gPC.maxTrainSamples * 3u) / 4u;
    uint posSlot = 0u;
    InterlockedAdd(gCounters[1], 1u, posSlot);
    if (posSlot < maxPos) {
        uint trainIdx = 0u;
        InterlockedAdd(gCounters[0], 1u, trainIdx);
        if (trainIdx < gPC.maxTrainSamples) {
            writeTrainSample(trainIdx, centroid, meanNormal, eEst);
        }
    }

    // Record cell center in gCurCells for next frame's temporal vacated-cell probing
    uint curSlot = 0u;
    InterlockedAdd(gCurCellCount[0], 1u, curSlot);
    if (curSlot < gPC.maxPrevCells) {
        NccNegativeSample ns;
        ns.worldPos = centroid;
        ns.flags = 1u;
        ns.surfaceNormal = meanNormal;
        ns.pad0 = 0.0;
        gCurCells[curSlot] = ns;
    }

    // Tangent-plane boundary-ring negative probes right outside the caustic edge
    if (gPC.boundaryNegativesPerCell > 0u) {
        float3 t, b;
        cynccBuildOrthonormalBasis(meanNormal, t, b);
        uint rng = cynccWangHash(slot * 747796405u + gPC.frameSeed * 2891336453u + 13u);
        uint ringBudget = gPC.targetNegativeSamples / 3u;
        float3 negTarget = float3(gPC.negativeTargetFloor, gPC.negativeTargetFloor, gPC.negativeTargetFloor);

        for (uint k = 0u; k < gPC.boundaryNegativesPerCell; ++k) {
            if (gCounters[3] >= ringBudget) break;
            float angle = cynccRand01(rng) * CYNCC_TWO_PI;
            float dist = gPC.fineCellSize * (1.8 + cynccRand01(rng) * 4.5);
            float3 probe = centroid + (t * cos(angle) + b * sin(angle)) * dist;
            if (!cynccIsInsideAabb(probe, gPC.space)) continue;
            if (!fineCellOccupied(probe, fc.normalBucket)) {
                uint ringIdx = 0u;
                InterlockedAdd(gCounters[3], 1u, ringIdx);
                if (ringIdx < ringBudget) {
                    InterlockedAdd(gCounters[2], 1u);
                    uint trainIdx = 0u;
                    InterlockedAdd(gCounters[0], 1u, trainIdx);
                    if (trainIdx < gPC.maxTrainSamples) {
                        writeTrainSample(trainIdx, probe, meanNormal, negTarget);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainResolveNegatives(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint prevCount = min(gPrevCellCount[0], gPC.maxPrevCells);
    uint expCount = min(gExplicitNegCount[0], gPC.maxExplicitNegatives);
    uint fallbackCount = gPC.targetNegativeSamples;
    uint totalWork = prevCount + expCount + fallbackCount;
    if (idx >= totalWork) return;

    float3 pos = float3(0.0, 0.0, 0.0);
    float3 n = float3(0.0, 1.0, 0.0);
    bool valid = false;

    if (idx < prevCount) {
        // Temporal vacated-cell probe from previous frame
        NccNegativeSample cand = gPrevCells[idx];
        if ((cand.flags & 1u) != 0u && cynccIsInsideAabb(cand.worldPos, gPC.space)) {
            pos = cand.worldPos;
            n = cynccSafeNormalize(cand.surfaceNormal);
            valid = true;
        }
    } else if (idx < prevCount + expCount) {
        // Explicit engine / G-Buffer negative candidate
        NccNegativeSample cand = gExplicitNegs[idx - prevCount];
        if ((cand.flags & 1u) != 0u && cynccIsInsideAabb(cand.worldPos, gPC.space)) {
            pos = cand.worldPos;
            n = cynccSafeNormalize(cand.surfaceNormal);
            valid = true;
        }
    } else {
        // Fallback AABB-wide volume/floor negative probe
        uint fIdx = idx - (prevCount + expCount);
        if (gCounters[2] >= gPC.targetNegativeSamples) return;
        uint rng = cynccWangHash(fIdx * 1664525u + gPC.frameSeed * 1013904223u + 97u);
        float3 extent = gPC.space.aabbMax - gPC.space.aabbMin;
        pos = gPC.space.aabbMin + float3(cynccRand01(rng), cynccRand01(rng), cynccRand01(rng)) * extent;
        n = float3(0.0, 1.0, 0.0);
        // Project half onto a known receiver plane if curCells exist
        uint curCount = min(gCurCellCount[0], gPC.maxPrevCells);
        if (curCount > 0u && (fIdx & 1u) == 0u) {
            NccNegativeSample ref = gCurCells[cynccWangHash(rng) % curCount];
            n = cynccSafeNormalize(ref.surfaceNormal);
            pos = pos - n * dot(pos - ref.worldPos, n);
        }
        valid = cynccIsInsideAabb(pos, gPC.space);
    }

    if (!valid) return;
    uint nb = cynccEncodeNormalBucket(n);
    if (fineCellOccupied(pos, nb)) return;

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
void mainBalancePositives(uint3 tid : SV_DispatchThreadID) {
    uint k = tid.x;
    uint uniquePos = min(gCounters[1], (gPC.maxTrainSamples * 3u) / 4u);
    uint negCount = min(gCounters[2], gPC.targetNegativeSamples);
    if (uniquePos == 0u || negCount <= uniquePos * 2u) return;

    uint desiredPos = min(negCount, gPC.maxTrainSamples / 2u);
    if (desiredPos <= uniquePos) return;
    uint extraPos = desiredPos - uniquePos;
    if (k >= extraPos) return;

    // Copy from the contiguous unique positive cells stored in gCurCells / first entries
    // Note: since gCounters[0] mixes positives & ring negatives, we re-read unique positive cell
    // from gCurCells[src] -> evaluate directly from gFineTable!
    uint curCount = min(gCurCellCount[0], gPC.maxPrevCells);
    if (curCount == 0u) return;
    uint src = k % curCount;
    NccNegativeSample refCell = gCurCells[src];
    float3 n = cynccSafeNormalize(refCell.surfaceNormal);
    uint nb = cynccEncodeNormalBucket(n);

    float3 rel = refCell.worldPos - gPC.space.aabbMin;
    int3 fcCoord = int3(floor(rel / max(gPC.fineCellSize, 1e-5)));
    uint mask = gPC.fineTableSize - 1u;
    uint base = cynccHashSpatialCell(fcCoord.x, fcCoord.y, fcCoord.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(fcCoord.x, fcCoord.y, fcCoord.z, nb);

    for (uint p = 0u; p < 16u; ++p) {
        uint slot = (base + p) & mask;
        GpuHashCell fc = gFineTable[slot];
        if (fc.tag == 0u) return;
        if (fc.tag == tag && fc.count > 0u) {
            float invCount = 1.0 / float(fc.count);
            float3 centroid = float3(asfloat(fc.posBitsX), asfloat(fc.posBitsY), asfloat(fc.posBitsZ)) * invCount;
            float3 meanNormal = cynccSafeNormalize(float3(asfloat(fc.normBitsX), asfloat(fc.normBitsY), asfloat(fc.normBitsZ)));
            float3 fluxSum = float3(asfloat(fc.fluxBitsX), asfloat(fc.fluxBitsY), asfloat(fc.fluxBitsZ));
            float fineArea = max(cynccVoxelSurfaceArea(gPC.fineCellSize, meanNormal), 1e-8);
            float3 eFine = fluxSum / fineArea;
            float3 eEst = eFine;
            if (fc.count < gPC.minFinePhotons && gPC.minFinePhotons > 1u) {
                uint cCount = 0u;
                float3 cFlux = lookupCoarseFlux(centroid, fc.normalBucket, cCount);
                if (cCount > 0u) {
                    float coarseArea = max(cynccVoxelSurfaceArea(gPC.fineCellSize * 2.0, meanNormal), 1e-8);
                    float3 eCoarse = cFlux / coarseArea;
                    float alpha = float(fc.count) / float(gPC.minFinePhotons);
                    eEst = eFine * alpha + eCoarse * (1.0 - alpha);
                }
            }
            eEst = cynccFinishIrradiance(eEst, gPC.space);

            uint trainIdx = 0u;
            InterlockedAdd(gCounters[0], 1u, trainIdx);
            if (trainIdx < gPC.maxTrainSamples) {
                writeTrainSample(trainIdx, centroid, meanNormal, eEst);
            }
            return;
        }
    }
}
