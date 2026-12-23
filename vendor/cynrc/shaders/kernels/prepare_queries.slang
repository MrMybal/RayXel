// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module prepare_queries;

import cynrc;

struct PrepareQueriesPC {
    NrcSpaceParams space; // 48 bytes
    uint maxQueries;
    uint pad0;
    uint pad1;
    uint pad2;
}; // 64 bytes

[[vk::push_constant]]
ConstantBuffer<PrepareQueriesPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcQuery> gQueries;
[[vk::binding(1, 0)]] StructuredBuffer<uint>     gQueryCount;
[[vk::binding(2, 0)]] RWStructuredBuffer<float>  gPackedInputs;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPrepareQueries(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint count = min(gQueryCount[0], pc.maxQueries);
    uint idx = cynnlLinearThreadIndex(gid, gtid, 64u); // the groups may be folded into (x, y)
    if (idx >= count) {
        return;
    }

    NrcQuery q = gQueries[idx];
    if ((q.flags & CYNRC_QUERY_FLAG_VALID) != 0u) {
        cynrcWritePackedInput(
            q.position, q.viewDir, q.normal, q.roughness,
            q.diffuseAlbedo, q.specularAlbedo, pc.space,
            gPackedInputs, idx);
    } else {
        uint base = idx * CYNRC_INPUT_DIM;
        [unroll]
        for (uint i = 0u; i < CYNRC_INPUT_DIM; ++i) {
            gPackedInputs[base + i] = 0.0;
        }
    }
}
