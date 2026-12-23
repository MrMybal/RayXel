// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// Inline BSSRDF evaluation compute shader using CyNNL 0.4.0 cynnlEvalInline.
// Built in 4 variants from this single source:
//   - eval_inline_bda_fp16      (CYBSSRDF_USE_BDA=1, FP16)
//   - eval_inline_bda_coopvec   (CYBSSRDF_USE_BDA=1, CYBSSRDF_COOPVEC=1, spvCooperativeVectorNV)
//   - eval_inline_buf_fp16      (bound CynnlInlineBuffers, FP16)
//   - eval_inline_buf_coopvec   (bound CynnlInlineBuffers, CYBSSRDF_COOPVEC=1, spvCooperativeVectorNV)

import cybssrdf;
#if defined(CYBSSRDF_COOPVEC)
import cybssrdf_coopvec;
#endif

struct EvalInlinePC {
    uint sampleCount;
    uint networkId;
    uint outputDecoded; // 0: raw 16 floats; 1: decoded parameters (16 floats, see VkBssrdfSession::recordEvalInline)
    float piMin; // decode constants of the model
    float sigmaMin;
    float deltaMax;
    CynnlInlineAddresses net; // 88 bytes (used when CYBSSRDF_USE_BDA is defined)
};

[[vk::push_constant]] ConstantBuffer<EvalInlinePC> pc;

#if defined(CYBSSRDF_USE_BDA)
[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<float>               gInFeatures;
[[vk::binding(2, 0)]] RWStructuredBuffer<float>             gOut;
#else
[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer                        gMlpFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer                        gCoopWeights;
[[vk::binding(8, 0)]] ByteAddressBuffer                        gCoopBiases;
[[vk::binding(9, 0)]] StructuredBuffer<float>                  gInFeatures;
[[vk::binding(10, 0)]] RWStructuredBuffer<float>               gOut;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void mainEvalInline(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint s = cynnlLinearThreadIndex(groupId, groupThreadId, 64u); // the dispatch may be folded into rows
    if (s >= pc.sampleCount) {
        return;
    }

    CynnlInlineEvalDesc desc = gDesc[0];
    float inVec[CYNNL_MAX_HIDDEN];
    [unroll]
    for (uint i = 0u; i < CYBSSRDF_FEATURE_DIM; ++i) {
        inVec[i] = gInFeatures[s * CYBSSRDF_FEATURE_DIM + i];
    }

#if defined(CYBSSRDF_USE_BDA)
    CynnlInlineAddresses net = pc.net;
#else
    CynnlInlineBuffers net;
    net.encodingSlices = gSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
#endif

    float outVec[CYNNL_MAX_HIDDEN];
    cybssrdfEvalRawInline(desc, pc.networkId, net, inVec, outVec);

    uint outBase = s * CYBSSRDF_OUTPUT_DIM;
    if (pc.outputDecoded == 0u) {
        [unroll]
        for (uint o = 0u; o < CYBSSRDF_OUTPUT_DIM; ++o) {
            gOut[outBase + o] = outVec[o];
        }
    } else {
        CyBssrdfDecodedParams dec = cybssrdfDecodeOutputs(
            outVec, cybssrdfMakeDecodeConstants(pc.piMin, pc.sigmaMin, pc.deltaMax));
        gOut[outBase + 0u]  = dec.lobe0.weight;
        gOut[outBase + 1u]  = dec.lobe0.sigmaX;
        gOut[outBase + 2u]  = dec.lobe0.sigmaY;
        gOut[outBase + 3u]  = dec.lobe0.deltaX;
        gOut[outBase + 4u]  = dec.farLobeFraction.y; // lobe1.weight is 1 - lobe0.weight
        gOut[outBase + 5u]  = dec.lobe1.sigmaX;
        gOut[outBase + 6u]  = dec.lobe1.sigmaY;
        gOut[outBase + 7u]  = dec.lobe1.deltaX;
        gOut[outBase + 8u]  = dec.frontReflectance.x;
        gOut[outBase + 9u]  = dec.frontReflectance.y;
        gOut[outBase + 10u] = dec.frontReflectance.z;
        gOut[outBase + 11u] = dec.backlitTransmittance.x;
        gOut[outBase + 12u] = dec.backlitTransmittance.y;
        gOut[outBase + 13u] = dec.backlitTransmittance.z;
        gOut[outBase + 14u] = dec.farLobeFraction.x;
        gOut[outBase + 15u] = dec.farLobeFraction.z;
    }
}
