// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 1 Wavefront: AABB-culls NccQuery[] so CyNNL MLP inference only runs on pixels inside
// the caustic volume! Packs active queries into compact 6-float CyNNL inputs.

import cyncc;

struct PrepareQueriesPC {
    NccSpaceParams space;
    uint maxQueries;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<PrepareQueriesPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<NccQuery> gQueries;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gQueryCount;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gPackedInputs;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gActiveQueryIndices;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gActiveCount;

[shader("compute")]
[numthreads(128, 1, 1)]
void mainPrepareQueries(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint qi = cynnlLinearThreadIndex(gid, gtid, 128u);
    uint total = min(gQueryCount[0], gPC.maxQueries);
    if (qi >= total) return;

    NccQuery q = gQueries[qi];
    if ((q.flags & CYNCC_QUERY_FLAG_VALID) == 0u) return;
    if (!cynccIsFinite3(q.worldPos) || !cynccIsInsideAabb(q.worldPos, gPC.space)) return;

    uint outIdx = 0u;
    InterlockedAdd(gActiveCount[0], 1u, outIdx);
    if (outIdx >= gPC.maxQueries) return;

    gActiveQueryIndices[outIdx] = qi;
    cynccWritePackedInput(q.worldPos, q.surfaceNormal, gPC.space, gPackedInputs, outIdx);
}
