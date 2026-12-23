// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Accumulates NccPhotonHit records into dual-scale (fine s, coarse 2s) spatial hash grids with integer
// atomics directly on RWStructuredBuffer elements (never inout copies!). See density_cells.slang.

import cyncc;
import density_cells;

struct AccumulatePC {
    NccSpaceParams space;
    uint maxPhotons;
    uint fineTableMask;
    uint coarseTableMask;
    float invFineCellSize;
    float3 gridOrigin;
    float fluxToFixed;
    float maxFixedFlux;   // one photon that reaches it is clamped anyway (anti-firefly clamp)
    float offsetToFixed;
    float normalToFixed;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<AccumulatePC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<NccPhotonHit> gPhotons;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gPhotonCount;
[[vk::binding(2, 0)]] RWStructuredBuffer<GpuFineCell> gFineTable;
[[vk::binding(3, 0)]] RWStructuredBuffer<GpuCoarseCell> gCoarseTable;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gCounters; // NccDensityCounters

// Adds a non-negative float below 2^63 to a 64-bit sum held in two uints. The carry follows the low word:
// both words are right once every photon is in.
#define CYNCC_ADD_FIXED64(lo, hi, value)                                       \
    do {                                                                       \
        float _q = (value);                                                    \
        if (_q >= 1.0) {                                                       \
            float _high = floor(_q * (1.0 / 4294967296.0));                    \
            uint _low = uint(_q - _high * 4294967296.0);                       \
            uint _prev = 0u;                                                   \
            InterlockedAdd((lo), _low, _prev);                                 \
            uint _up = uint(_high) + ((_prev + _low < _prev) ? 1u : 0u);       \
            if (_up != 0u) InterlockedAdd((hi), _up);                          \
        }                                                                      \
    } while (false)

void insertIntoFineTable(int3 cell, uint nb, int3 offset, int3 n, float3 fixedFlux) {
    uint mask = gPC.fineTableMask;
    uint base = cynccHashSpatialCell(cell.x, cell.y, cell.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(cell.x, cell.y, cell.z, nb);
    for (uint p = 0u; p < CYNCC_MAX_PROBES; ++p) {
        uint slot = cynccProbeSlot(base, p, mask);
        uint prev = 0u;
        InterlockedCompareExchange(gFineTable[slot].tag, 0u, tag, prev);
        if (prev == 0u || prev == tag) {
            if (prev == 0u) {
                gFineTable[slot].normalBucket = nb;
                gFineTable[slot].cell[0] = cell.x;
                gFineTable[slot].cell[1] = cell.y;
                gFineTable[slot].cell[2] = cell.z;
            }
            InterlockedAdd(gFineTable[slot].count, 1u);
            CYNCC_ADD_FIXED64(gFineTable[slot].fluxLo[0], gFineTable[slot].fluxHi[0], fixedFlux.x);
            CYNCC_ADD_FIXED64(gFineTable[slot].fluxLo[1], gFineTable[slot].fluxHi[1], fixedFlux.y);
            CYNCC_ADD_FIXED64(gFineTable[slot].fluxLo[2], gFineTable[slot].fluxHi[2], fixedFlux.z);
            InterlockedAdd(gFineTable[slot].offset[0], offset.x);
            InterlockedAdd(gFineTable[slot].offset[1], offset.y);
            InterlockedAdd(gFineTable[slot].offset[2], offset.z);
            // An axis-aligned surface has two zeros here
            if (n.x != 0) InterlockedAdd(gFineTable[slot].normal[0], n.x);
            if (n.y != 0) InterlockedAdd(gFineTable[slot].normal[1], n.y);
            if (n.z != 0) InterlockedAdd(gFineTable[slot].normal[2], n.z);
            return;
        }
    }
    InterlockedAdd(gCounters[4], 1u);
}

void insertIntoCoarseTable(int3 cell, uint nb, float3 fixedFlux) {
    uint mask = gPC.coarseTableMask;
    uint base = cynccHashSpatialCell(cell.x, cell.y, cell.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(cell.x, cell.y, cell.z, nb);
    for (uint p = 0u; p < CYNCC_MAX_PROBES; ++p) {
        uint slot = cynccProbeSlot(base, p, mask);
        uint prev = 0u;
        InterlockedCompareExchange(gCoarseTable[slot].tag, 0u, tag, prev);
        if (prev == 0u || prev == tag) {
            InterlockedAdd(gCoarseTable[slot].count, 1u);
            CYNCC_ADD_FIXED64(gCoarseTable[slot].fluxLo[0], gCoarseTable[slot].fluxHi[0], fixedFlux.x);
            CYNCC_ADD_FIXED64(gCoarseTable[slot].fluxLo[1], gCoarseTable[slot].fluxHi[1], fixedFlux.y);
            CYNCC_ADD_FIXED64(gCoarseTable[slot].fluxLo[2], gCoarseTable[slot].fluxHi[2], fixedFlux.z);
            return;
        }
    }
    InterlockedAdd(gCounters[5], 1u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainAccumulatePhotons(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, gtid, 128u);
    uint deposited = gPhotonCount[0];
    uint count = min(deposited, gPC.maxPhotons);
    if (idx >= count) return;
    if (idx == 0u) gCounters[6] = deposited - count;

    NccPhotonHit hit = gPhotons[idx];
    if ((hit.flags & CYNCC_PHOTON_FLAG_VALID) == 0u) return;
    if (!cynccIsFinite3(hit.worldPos) || !cynccIsFinite3(hit.surfaceNormal) || !cynccIsFinite3(hit.fluxRGB)) return;
    if (!cynccIsInsideAabb(hit.worldPos, gPC.space)) return;

    float3 flux = max(hit.fluxRGB, float3(0.0, 0.0, 0.0));
    if (flux.x + flux.y + flux.z <= 0.0) return;

    float3 n = cynccSafeNormalize(hit.surfaceNormal);
    uint nb = cynccEncodeNormalBucket(n);

    int3 fineCell = cynccFineCellAt(hit.worldPos, gPC.gridOrigin, gPC.invFineCellSize);
    int3 coarseCell = fineCell >> 1;

    // Position in the cell, -0.5 .. 0.5: it keeps its precision far from the origin of the world
    float3 offset = (hit.worldPos - gPC.gridOrigin) * gPC.invFineCellSize - (float3(fineCell) + 0.5);
    // The photons that did not fit in the buffer carried their part of the light: the others stand for them
    flux *= float(deposited) / float(count);
    float3 fixedFlux = round(min(flux * gPC.fluxToFixed, float3(gPC.maxFixedFlux)));

    insertIntoFineTable(fineCell, nb, int3(round(offset * gPC.offsetToFixed)), int3(round(n * gPC.normalToFixed)), fixedFlux);
    insertIntoCoarseTable(coarseCell, nb, fixedFlux);
}
