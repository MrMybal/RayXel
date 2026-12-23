// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module resolve_training;

import cynrc;

struct ResolveTrainingPC {
    NrcSpaceParams space; // 48 bytes
    uint maxRecords;
    uint maxVertices;
    uint maxTrainSamples;
    uint pad0;
}; // 64 bytes

[[vk::push_constant]]
ConstantBuffer<ResolveTrainingPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<NrcTrainRecord> gRecords;
[[vk::binding(1, 0)]] StructuredBuffer<uint>           gRecordCount;
[[vk::binding(2, 0)]] StructuredBuffer<NrcTrainVertex> gVertices;
[[vk::binding(3, 0)]] StructuredBuffer<uint>           gVertexCount;
[[vk::binding(4, 0)]] StructuredBuffer<uint>           gRecToBootIdx;
[[vk::binding(5, 0)]] StructuredBuffer<float>          gBootPreds;
[[vk::binding(6, 0)]] RWStructuredBuffer<float>        gTrainInputs;
[[vk::binding(7, 0)]] RWStructuredBuffer<float>        gTrainTargets;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint>         gTrainSampleCount;

// A vertex yields a training sample when it is valid and, under factorization, its reflectance
// factor can be divided out (the same rule as CpuNrcSession::resolveTrainingTargets).
bool cynrcEmitsTrainSample(NrcTrainVertex v, bool globalFactorize) {
    if ((v.flags & CYNRC_VERTEX_FLAG_VALID) == 0u) {
        return false;
    }
    bool factorize = globalFactorize && ((v.flags & CYNRC_VERTEX_FLAG_SKIP_DEMOD) == 0u);
    if (factorize) {
        float3 rf = cynrcComputeReflectanceFactor(v.diffuseAlbedo, v.specularAlbedo);
        return max(rf.x, max(rf.y, rf.z)) >= 1e-4;
    }
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainResolveTraining(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint recCount = min(gRecordCount[0], pc.maxRecords);
    uint r = cynnlLinearThreadIndex(gid, gtid, 64u); // the groups may be folded into (x, y)
    if (r >= recCount) {
        return;
    }

    uint vtxCount = min(gVertexCount[0], pc.maxVertices);
    NrcTrainRecord rec = gRecords[r];
    if (rec.vertexCount == 0u || rec.vertexOffset >= vtxCount) {
        return;
    }

    uint chainLen = min(rec.vertexCount, vtxCount - rec.vertexOffset);
    bool globalFactorize = (pc.space.radiometryFlags & CYNRC_SPACE_FLAG_FACTORIZE) != 0u;
    bool indirectOnly = (pc.space.radiometryFlags & CYNRC_SPACE_FLAG_INDIRECT_ONLY) != 0u;

    // 1. Initialize L_next from terminal vertex EMA cache bootstrap
    float3 accumRadiance = float3(0.0, 0.0, 0.0);
    uint bIdx = gRecToBootIdx[r];
    if (bIdx != CYNRC_INVALID_INDEX && rec.terminalVertex < vtxCount) {
        NrcTrainVertex tv = gVertices[rec.terminalVertex];
        uint pBase = bIdx * CYNRC_OUTPUT_DIM;
        float3 rawBoot = float3(gBootPreds[pBase + 0u], gBootPreds[pBase + 1u], gBootPreds[pBase + 2u]);
        float3 cleanBoot = cynrcSanitizeAndClamp(rawBoot, pc.space.maxTrainRadiance);
        bool factorizeTerm = globalFactorize && ((tv.flags & CYNRC_VERTEX_FLAG_SKIP_DEMOD) == 0u);
        accumRadiance = cynrcRemodulateRadiance(cleanBoot, tv.diffuseAlbedo, tv.specularAlbedo, pc.space.demodEpsilon,
                                                factorizeTerm);
        if (indirectOnly && cynrcIsFinite3(tv.directRadiance)) {
            accumRadiance = cynrcSanitizeAndClamp(accumRadiance + tv.directRadiance, pc.space.maxTrainRadiance * 4.0);
        }
    }

    // 2. One atomic per record: reserve the samples this chain emits (valid vertices whose reflectance
    //    factor is usable), then write them to consecutive slots.
    uint emitCount = 0u;
    for (uint k = 0u; k < chainLen; ++k) {
        if (cynrcEmitsTrainSample(gVertices[rec.vertexOffset + k], globalFactorize)) {
            ++emitCount;
        }
    }
    if (emitCount == 0u) {
        return;
    }
    uint outBase = 0u;
    InterlockedAdd(gTrainSampleCount[0], emitCount, outBase);
    if (outBase >= pc.maxTrainSamples) {
        return;
    }
    uint emitted = 0u;

    // 3. Walk suffix chain backward: L_total(v_i) = L_direct(v_i) + w_i * L_total(v_{i+1})
    for (int i = int(chainLen) - 1; i >= 0; --i) {
        NrcTrainVertex v = gVertices[rec.vertexOffset + uint(i)];

        float3 direct = cynrcIsFinite3(v.directRadiance) ? v.directRadiance : float3(0.0, 0.0, 0.0);
        float3 w      = cynrcIsFinite3(v.bounceThroughput) ? v.bounceThroughput : float3(0.0, 0.0, 0.0);

        float3 indirect = cynrcSanitizeAndClamp(w * accumRadiance, pc.space.maxTrainRadiance * 4.0);
        float3 totalScattered = cynrcSanitizeAndClamp(direct + indirect, pc.space.maxTrainRadiance * 4.0);
        accumRadiance = totalScattered;

        if (!cynrcEmitsTrainSample(v, globalFactorize)) {
            continue;
        }
        bool factorize = globalFactorize && ((v.flags & CYNRC_VERTEX_FLAG_SKIP_DEMOD) == 0u);

        float3 targetScattered = indirectOnly ? indirect : totalScattered;
        float3 demodTarget = cynrcDemodulateRadiance(
            targetScattered, v.diffuseAlbedo, v.specularAlbedo, pc.space.demodEpsilon, factorize);
        float3 cleanTarget = cynrcSanitizeAndClamp(demodTarget, pc.space.maxTrainRadiance);

        uint outIdx = outBase + emitted;
        ++emitted;
        if (outIdx < pc.maxTrainSamples) {
            cynrcWritePackedInput(
                v.position, v.viewDir, v.normal, v.roughness,
                v.diffuseAlbedo, v.specularAlbedo, pc.space,
                gTrainInputs, outIdx);

            uint tBase = outIdx * CYNRC_OUTPUT_DIM;
            gTrainTargets[tBase + 0u] = cleanTarget.x;
            gTrainTargets[tBase + 1u] = cleanTarget.y;
            gTrainTargets[tBase + 2u] = cleanTarget.z;
        }
    }
}
