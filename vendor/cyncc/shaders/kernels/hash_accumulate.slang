// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Accumulates NccPhotonHit records into dual-scale (fine s, coarse 2s) spatial hash grids
// using portable CAS FP32 atomics directly on RWStructuredBuffer elements (never inout copies!).

import cyncc;

public struct GpuHashCell {
    public uint tag;
    public uint count;
    public uint normalBucket;
    public uint pad0;

    public uint fluxBitsX;
    public uint fluxBitsY;
    public uint fluxBitsZ;
    public uint posBitsX;

    public uint posBitsY;
    public uint posBitsZ;
    public uint normBitsX;
    public uint normBitsY;

    public uint normBitsZ;
    public uint pad1;
    public uint pad2;
    public uint pad3;
};

struct AccumulatePC {
    NccSpaceParams space;
    uint maxPhotons;
    uint fineTableMask;
    uint coarseTableMask;
    float invFineCellSize;
};

[[vk::push_constant]] ConstantBuffer<AccumulatePC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<NccPhotonHit> gPhotons;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gPhotonCount;
[[vk::binding(2, 0)]] RWStructuredBuffer<GpuHashCell> gFineTable;
[[vk::binding(3, 0)]] RWStructuredBuffer<GpuHashCell> gCoarseTable;

// Direct storage-buffer CAS float atomic add (avoids Slang/HLSL inout copy-in/copy-out semantics!)
#define CYNCC_ATOMIC_ADD_FLOAT(lvalue, deltaVal)                               \
    do {                                                                       \
        float _d = (deltaVal);                                                 \
        if (_d != 0.0) {                                                       \
            uint _exp = (lvalue);                                              \
            [allow_uav_condition]                                              \
            for (uint _it = 0u; _it < 64u; ++_it) {                            \
                uint _des = asuint(asfloat(_exp) + _d);                        \
                uint _prev = 0u;                                               \
                InterlockedCompareExchange((lvalue), _exp, _des, _prev);       \
                if (_prev == _exp) break;                                      \
                _exp = _prev;                                                  \
            }                                                                  \
        }                                                                      \
    } while (false)

void insertIntoFineTable(int3 cell, uint nb, float3 pos, float3 n, float3 flux, uint mask) {
    uint base = cynccHashSpatialCell(cell.x, cell.y, cell.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(cell.x, cell.y, cell.z, nb);
    for (uint p = 0u; p < 16u; ++p) {
        uint slot = (base + p) & mask;
        uint prev = 0u;
        InterlockedCompareExchange(gFineTable[slot].tag, 0u, tag, prev);
        if (prev == 0u || prev == tag) {
            if (prev == 0u) {
                gFineTable[slot].normalBucket = nb;
            }
            InterlockedAdd(gFineTable[slot].count, 1u);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].fluxBitsX, flux.x);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].fluxBitsY, flux.y);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].fluxBitsZ, flux.z);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].posBitsX,  pos.x);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].posBitsY,  pos.y);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].posBitsZ,  pos.z);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].normBitsX, n.x);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].normBitsY, n.y);
            CYNCC_ATOMIC_ADD_FLOAT(gFineTable[slot].normBitsZ, n.z);
            return;
        }
    }
}

void insertIntoCoarseTable(int3 cell, uint nb, float3 flux, uint mask) {
    uint base = cynccHashSpatialCell(cell.x, cell.y, cell.z, nb) & mask;
    uint tag = cynccMakeSpatialCellTag(cell.x, cell.y, cell.z, nb);
    for (uint p = 0u; p < 16u; ++p) {
        uint slot = (base + p) & mask;
        uint prev = 0u;
        InterlockedCompareExchange(gCoarseTable[slot].tag, 0u, tag, prev);
        if (prev == 0u || prev == tag) {
            InterlockedAdd(gCoarseTable[slot].count, 1u);
            CYNCC_ATOMIC_ADD_FLOAT(gCoarseTable[slot].fluxBitsX, flux.x);
            CYNCC_ATOMIC_ADD_FLOAT(gCoarseTable[slot].fluxBitsY, flux.y);
            CYNCC_ATOMIC_ADD_FLOAT(gCoarseTable[slot].fluxBitsZ, flux.z);
            return;
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainAccumulatePhotons(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint count = min(gPhotonCount[0], gPC.maxPhotons);
    if (idx >= count) return;

    NccPhotonHit hit = gPhotons[idx];
    if ((hit.flags & CYNCC_PHOTON_FLAG_VALID) == 0u) return;
    if (!cynccIsFinite3(hit.worldPos) || !cynccIsFinite3(hit.surfaceNormal) || !cynccIsFinite3(hit.fluxRGB)) return;
    if (!cynccIsInsideAabb(hit.worldPos, gPC.space)) return;

    float3 flux = max(hit.fluxRGB, float3(0.0, 0.0, 0.0));
    if (flux.x + flux.y + flux.z <= 0.0) return;

    float3 n = cynccSafeNormalize(hit.surfaceNormal);
    uint nb = cynccEncodeNormalBucket(n);
    float3 rel = hit.worldPos - gPC.space.aabbMin;

    int3 fineCell = int3(floor(rel * gPC.invFineCellSize));
    int3 coarseCell = int3(floor(rel * (gPC.invFineCellSize * 0.5)));

    insertIntoFineTable(fineCell, nb, hit.worldPos, n, flux, gPC.fineTableMask);
    insertIntoCoarseTable(coarseCell, nb, flux, gPC.coarseTableMask);
}
