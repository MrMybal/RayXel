// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 1 Wavefront: remodulates CyNNL caustic irradiance predictions with albedo/pi * throughput
// and adds them to the RGB of the HDR framebuffer.

import cyncc;

struct CompositeQueriesPC {
    NccSpaceParams space;
    uint maxQueries;
    uint maxPixels;
    uint useAtomicAccum;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<CompositeQueriesPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<NccQuery> gQueries;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gActiveQueryIndices;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gActiveCount;
[[vk::binding(3, 0)]] StructuredBuffer<float> gPredictedIrradiance;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gHdrFramebuffer; // float4 per pixel, as bits: alpha is never written

void addToFramebuffer(uint word, float value) {
    if (gPC.useAtomicAccum == 0u) {
        gHdrFramebuffer[word] = asuint(asfloat(gHdrFramebuffer[word]) + value);
        return;
    }
    if (value == 0.0) return;
    uint expected = gHdrFramebuffer[word];
    [allow_uav_condition]
    for (;;) { // one of the competing queries succeeds each time: none is ever dropped
        uint previous = 0u;
        InterlockedCompareExchange(gHdrFramebuffer[word], expected, asuint(asfloat(expected) + value), previous);
        if (previous == expected) return;
        expected = previous;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainCompositeQueries(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, gtid, 128u);
    uint count = min(gActiveCount[0], gPC.maxQueries);
    if (idx >= count) return;

    uint qi = gActiveQueryIndices[idx];
    NccQuery q = gQueries[qi];
    if (q.pixelIndex >= gPC.maxPixels) return;

    uint base = idx * 3u;
    float3 rawPred = float3(
        gPredictedIrradiance[base + 0u],
        gPredictedIrradiance[base + 1u],
        gPredictedIrradiance[base + 2u]
    );
    float3 irr = cynccFinishIrradiance(rawPred, gPC.space);
    bool skipAlbedo = (q.flags & CYNCC_QUERY_FLAG_SKIP_ALBEDO) != 0u;
    float3 rad = cynccRemodulateRadiance(irr, q.diffuseAlbedo, gPC.space, skipAlbedo) * q.throughput;

    addToFramebuffer(q.pixelIndex * 4u + 0u, rad.x);
    addToFramebuffer(q.pixelIndex * 4u + 1u, rad.y);
    addToFramebuffer(q.pixelIndex * 4u + 2u, rad.z);
}
