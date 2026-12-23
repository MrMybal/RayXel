// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module prepare_bootstrap;

import cynrc;

struct PrepareBootstrapPC {
    NrcSpaceParams space; // 48 bytes
    uint maxRecords;
    uint maxVertices;
    uint allowBootstrap;
    uint minTrainSteps;   // bootstrap only once the cache has applied >= minTrainSteps optimizer steps
}; // 64 bytes

[[vk::push_constant]]
ConstantBuffer<PrepareBootstrapPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcTrainRecord> gRecords;
[[vk::binding(1, 0)]] StructuredBuffer<uint>           gRecordCount;
[[vk::binding(2, 0)]] StructuredBuffer<NrcTrainVertex> gVertices;
[[vk::binding(3, 0)]] StructuredBuffer<uint>           gVertexCount;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>         gRecToBootIdx;
[[vk::binding(5, 0)]] RWStructuredBuffer<float>        gBootInputs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>         gBootCount;
[[vk::binding(7, 0)]] StructuredBuffer<uint>           gTrainState; // VkNetwork::trainStateBuffer(0)

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPrepareBootstrap(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint recCount = min(gRecordCount[0], pc.maxRecords);
    uint r = cynnlLinearThreadIndex(gid, gtid, 64u); // the groups may be folded into (x, y)
    if (r >= recCount) {
        return;
    }

    uint vtxCount = min(gVertexCount[0], pc.maxVertices);
    NrcTrainRecord rec = gRecords[r];
    // The optimizer step count lives on the GPU (CyNNL 0.3): empty or non-finite steps do not count.
    bool cacheTrained = gTrainState[CYNNL_TRAIN_STATE_MLP_STEP] >= pc.minTrainSteps;

    if (pc.allowBootstrap != 0u && cacheTrained &&
        (rec.flags & CYNRC_RECORD_FLAG_HAS_BOOTSTRAP) != 0u &&
        rec.terminalVertex < vtxCount)
    {
        NrcTrainVertex tv = gVertices[rec.terminalVertex];
        if ((tv.flags & CYNRC_VERTEX_FLAG_VALID) != 0u) {
            uint bIdx = 0u;
            InterlockedAdd(gBootCount[0], 1u, bIdx);
            if (bIdx < pc.maxRecords) {
                gRecToBootIdx[r] = bIdx;
                cynrcWritePackedInput(
                    tv.position, tv.viewDir, tv.normal, tv.roughness,
                    tv.diffuseAlbedo, tv.specularAlbedo, pc.space,
                    gBootInputs, bIdx);
                return;
            }
        }
    }

    gRecToBootIdx[r] = CYNRC_INVALID_INDEX;
}
