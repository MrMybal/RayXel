// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 3 Raster Caustics (Stage 1): reads G-Buffer at Full, Half, or Quarter resolution,
// AABB-culls against the caustic volume, and packs active pixels into CyNNL inference batch.

import cyncc;

struct RasterQueryPC {
    NccSpaceParams space;
    uint width;
    uint height;
    uint qWidth;
    uint qHeight;
    uint stride;
    uint maxSamples;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<RasterQueryPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<float4> gGbufPosRough;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gGbufNormalValid;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gPackedInputs;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gSampleToGridIndex;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gActiveCount;

[shader("compute")]
[numthreads(8, 8, 1)]
void mainRasterCausticsQuery(uint3 tid : SV_DispatchThreadID) {
    uint qx = tid.x;
    uint qy = tid.y;
    if (qx >= gPC.qWidth || qy >= gPC.qHeight) return;

    uint px = min(qx * gPC.stride + (gPC.stride >> 1u), gPC.width - 1u);
    uint py = min(qy * gPC.stride + (gPC.stride >> 1u), gPC.height - 1u);
    uint pixIdx = py * gPC.width + px;

    float4 nv = gGbufNormalValid[pixIdx];
    if (nv.w <= 0.5) return;

    float3 pos = gGbufPosRough[pixIdx].xyz;
    if (!cynccIsFinite3(pos) || !cynccIsInsideAabb(pos, gPC.space)) return;

    uint outIdx = 0u;
    InterlockedAdd(gActiveCount[0], 1u, outIdx);
    if (outIdx >= gPC.maxSamples) return;

    gSampleToGridIndex[outIdx] = qy * gPC.qWidth + qx;
    cynccWritePackedInput(pos, nv.xyz, gPC.space, gPackedInputs, outIdx);
}
