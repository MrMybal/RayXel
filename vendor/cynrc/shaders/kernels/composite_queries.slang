// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module composite_queries;

import cynrc;

struct CompositeQueriesPC {
    NrcSpaceParams space; // 48 bytes
    uint maxQueries;
    uint maxPixels;
    uint useAtomicAccum;  // 1 = CAS float atomic add (safe for multi-SPP same pixel), 0 = direct RMW
    uint pad0;
}; // 64 bytes

[[vk::push_constant]]
ConstantBuffer<CompositeQueriesPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcQuery> gQueries;
[[vk::binding(1, 0)]] StructuredBuffer<uint>     gQueryCount;
[[vk::binding(2, 0)]] StructuredBuffer<float>    gPredictions;   // count * 3
[[vk::binding(3, 0)]] RWStructuredBuffer<uint>   gHdrFbU32;      // float4[maxPixels] aliased as uint[maxPixels*4]

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainCompositeQueries(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint count = min(gQueryCount[0], pc.maxQueries);
    uint idx = cynnlLinearThreadIndex(gid, gtid, 64u); // the groups may be folded into (x, y)
    if (idx >= count) {
        return;
    }

    NrcQuery q = gQueries[idx];
    if ((q.flags & CYNRC_QUERY_FLAG_VALID) == 0u || q.pixelIndex >= pc.maxPixels) {
        return;
    }

    uint pBase = idx * CYNRC_OUTPUT_DIM;
    float3 rawPred = float3(gPredictions[pBase + 0u], gPredictions[pBase + 1u], gPredictions[pBase + 2u]);
    float3 pred = cynrcSanitizeAndClamp(rawPred, pc.space.maxTrainRadiance);

    bool globalFactorize = (pc.space.radiometryFlags & CYNRC_SPACE_FLAG_FACTORIZE) != 0u;
    bool factorize = globalFactorize && ((q.flags & CYNRC_QUERY_FLAG_SKIP_DEMOD) == 0u);
    float3 scattered = cynrcRemodulateRadiance(pred, q.diffuseAlbedo, q.specularAlbedo, pc.space.demodEpsilon, factorize);
    float3 contrib = q.throughput * scattered;

    if (!cynrcIsFinite3(contrib)) {
        return;
    }

    uint fbBase = q.pixelIndex * 4u;
    if (pc.useAtomicAccum != 0u) {
        cynnlAtomicAddFloat(gHdrFbU32, fbBase + 0u, contrib.x);
        cynnlAtomicAddFloat(gHdrFbU32, fbBase + 1u, contrib.y);
        cynnlAtomicAddFloat(gHdrFbU32, fbBase + 2u, contrib.z);
    } else {
        gHdrFbU32[fbBase + 0u] = asuint(asfloat(gHdrFbU32[fbBase + 0u]) + contrib.x);
        gHdrFbU32[fbBase + 1u] = asuint(asfloat(gHdrFbU32[fbBase + 1u]) + contrib.y);
        gHdrFbU32[fbBase + 2u] = asuint(asfloat(gHdrFbU32[fbBase + 2u]) + contrib.z);
    }
}
