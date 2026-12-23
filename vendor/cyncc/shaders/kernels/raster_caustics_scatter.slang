// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 3 Raster Caustics (Stage 2): scatters compact CyNNL irradiance outputs into [qWidth * qHeight] grid.

import cyncc;

struct RasterScatterPC {
    NccSpaceParams space;
    uint maxSamples;
    uint gridCount;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<RasterScatterPC> gScatterPC;
[[vk::binding(0, 0)]] StructuredBuffer<uint> gSampleToGridIndex;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gActiveCount;
[[vk::binding(2, 0)]] StructuredBuffer<float> gPredictedIrradiance;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gLowResIrradiance;

[shader("compute")]
[numthreads(128, 1, 1)]
void mainScatterRasterGrid(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, gtid, 128u);
    uint count = min(gActiveCount[0], gScatterPC.maxSamples);
    if (idx >= count) return;

    uint gridIdx = gSampleToGridIndex[idx];
    if (gridIdx >= gScatterPC.gridCount) return;

    uint base = idx * 3u;
    float3 rawPred = float3(
        gPredictedIrradiance[base + 0u],
        gPredictedIrradiance[base + 1u],
        gPredictedIrradiance[base + 2u]
    );
    float3 irr = cynccFinishIrradiance(rawPred, gScatterPC.space);
    gLowResIrradiance[gridIdx] = float4(irr, 1.0);
}
