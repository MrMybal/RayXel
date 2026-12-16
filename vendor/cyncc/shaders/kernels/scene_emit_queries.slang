// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Emits Mode 1 NccQuery records for all diffuse receiver pixels in the G-Buffer.

import scene_common;

struct EmitQueriesPC {
    NccSpaceParams space;
    uint width;
    uint height;
    uint maxQueries;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<EmitQueriesPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<float4> gInPosRough;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gInNormalValid;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gInAlbedoDepth;
[[vk::binding(3, 0)]] RWStructuredBuffer<NccQuery> gQueriesOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gQueryCountOut;

[shader("compute")]
[numthreads(8, 8, 1)]
void mainEmitMode1Queries(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= gPC.width || py >= gPC.height) return;
    uint idx = py * gPC.width + px;
    float4 nv = gInNormalValid[idx];
    if (nv.w <= 0.5) return;
    float3 pos = gInPosRough[idx].xyz;
    if (!cynccIsInsideAabb(pos, gPC.space)) return;

    NccQuery q;
    q.worldPos = pos;
    q.pixelIndex = idx;
    q.surfaceNormal = nv.xyz;
    q.flags = CYNCC_QUERY_FLAG_VALID;
    q.diffuseAlbedo = gInAlbedoDepth[idx].xyz;
    q.pad0 = 0.0;
    q.throughput = float3(1.0, 1.0, 1.0);
    q.pad1 = 0.0;
    cynccAppendQuery(q, gQueriesOut, gQueryCountOut, gPC.maxQueries);
}
