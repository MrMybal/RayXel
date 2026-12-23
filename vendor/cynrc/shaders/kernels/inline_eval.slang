// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 (inline Slang) kernel of VkNrcSession::recordInlineEval. One source, two programs:
// cynrc_inline_eval (FP16) and cynrc_inline_eval_coopvec (built with CYNRC_COOPVEC=1 and
// spvCooperativeVectorNV): the host-shader pattern of cynrcEvalInline, whose call does not change.
// Bindings: 0 = queries, 1 = CynnlInlineEvalDesc, 2..9 = CynnlInlineBuffers fields, 10 = output.

import cynrc;
#if defined(CYNRC_COOPVEC)
import cynrc_coopvec;
#endif

struct InlineEvalPC {
    NrcSpaceParams space; // 48 bytes
    uint  sampleCount;
    uint  pad0;
    uint  pad1;
    uint  pad2;
}; // 64 bytes

[[vk::push_constant]]
ConstantBuffer<InlineEvalPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<NrcQuery>               gSamples;
[[vk::binding(1, 0)]]  StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(2, 0)]]  StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(3, 0)]]  StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(4, 0)]]  ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(5, 0)]]  StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(6, 0)]]  ByteAddressBuffer                        gMlpFp16;
[[vk::binding(7, 0)]]  StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(8, 0)]]  ByteAddressBuffer                        gCoopWeights;
[[vk::binding(9, 0)]]  ByteAddressBuffer                        gCoopBiases;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4>               gOutRadiance;

[shader("compute")]
[numthreads(64, 1, 1)]
void mainInlineEval(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, gtid, 64u); // the groups may be folded into (x, y)
    if (idx >= pc.sampleCount) {
        return;
    }

    CynnlInlineBuffers net;
    net.encodingSlices = gSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;

    NrcQuery q = gSamples[idx];
    float3 rad = cynrcEvalInline(q.position, q.viewDir, q.normal, q.roughness, q.diffuseAlbedo,
                                 q.specularAlbedo, pc.space, gDesc[0], net);
    gOutRadiance[idx] = float4(rad, 1.0);
}
