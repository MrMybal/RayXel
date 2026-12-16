// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// CoopVec flavour of CyNCC inline evaluation (VK_NV_cooperative_vector, SPIR-V 1.6):
//   import cyncc;
//   import cyncc_coopvec;
// Built directly on CyNNL 0.4.0 (cynnl_inline_eval_coopvec / cynnl_coopvec), specialized for
// CyNCC's 3-channel RGB irradiance output (OutN = 16) and preset hidden widths (16 / 32 / 64)
// so SPIR-V size and driver JIT stay fast (<1s) without dead 128x64 branches.

module cyncc_coopvec;

__exported import cyncc;
__exported import cynnl_inline_eval_coopvec;

void cynccCoopVecEvalOut3<int HidN, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    float enc[CYNNL_MAX_HIDDEN],
    uint rowMajorHalfOff,
    uint optByteOff,
    uint biasHalfOff,
    bool opt,
    TCoopLayers gCoopLayers,
    TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases,
    CynnlActivationParams ap,
    out float3 outRgb)
{
    CoopVec<half, HidN> h = cynnlMlpEvalCoopVecHidden<HidN>(
        enc, desc.paddedEncodedDim, desc.numLayers,
        rowMajorHalfOff, optByteOff, biasHalfOff, opt,
        gCoopLayers, gCoopWeights, gCoopBiases, ap);
    CynnlCoopLayerMeta lo = gCoopLayers[desc.numLayers - 1u];
    CoopVec<half, 16> y = cynnlCoopVecLayer<HidN, 16>(
        h, lo, rowMajorHalfOff, optByteOff, biasHalfOff, opt,
        gCoopWeights, gCoopBiases, ap);
    outRgb = float3(float(y[0]), float(y[1]), float(y[2]));
}

float3 cynccEvalCoopVecGeneric<
    TSlices : ICynnlArray<CynnlEncodingSliceDesc>,
    TGridLevels : ICynnlArray<CynnlGridLevelDesc>,
    TEncParamsFp16 : ICynnlBytes,
    TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>,
    TCoopBytes : ICynnlCoopVecBytes>(
    float3 worldPos,
    float3 surfaceNormal,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    TSlices gSlices,
    TGridLevels gGridLevels,
    TEncParamsFp16 gEncParamsFp16,
    TCoopLayers gCoopLayers,
    TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynccPackInlineInput(worldPos, surfaceNormal, space, inVec);
    float enc[CYNNL_MAX_HIDDEN];
    cynnlInlineEncodeFp16(desc, 0u, gSlices, gGridLevels, gEncParamsFp16, inVec, enc);

    bool opt = (desc.coopVecOptimalLayout != 0u);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);
    float3 rawRgb = float3(0.0, 0.0, 0.0);

    if (desc.numLayers >= 2u) {
        if (desc.hiddenWidth == 16u) {
            cynccCoopVecEvalOut3<16>(desc, enc, 0u, 0u, 0u, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, rawRgb);
        } else if (desc.hiddenWidth == 32u) {
            cynccCoopVecEvalOut3<32>(desc, enc, 0u, 0u, 0u, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, rawRgb);
        } else {
            cynccCoopVecEvalOut3<64>(desc, enc, 0u, 0u, 0u, opt, gCoopLayers, gCoopWeights, gCoopBiases, ap, rawRgb);
        }
    }
    return cynccFinishIrradiance(rawRgb, space);
}

public float3 cynccEvalIrradianceInline(
    float3 worldPos,
    float3 surfaceNormal,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net)
{
    if (!cynccIsInsideAabb(worldPos, space)) {
        return float3(0.0, 0.0, 0.0);
    }
    if (cynnlInlineCoopVecReady(desc) && desc.hiddenWidth <= 64u) {
        return cynccEvalCoopVecGeneric(
            worldPos, surfaceNormal, space, desc,
            net.encodingSlices, net.gridLevels, net.encodingParamsFp16,
            net.coopLayers, net.coopWeights, net.coopBiases);
    }
    float inVec[CYNNL_MAX_HIDDEN];
    cynccPackInlineInput(worldPos, surfaceNormal, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, 0u, net.encodingSlices, net.gridLevels, net.encodingParamsFp16,
                        net.mlpLayers, net.mlpFp16, inVec, outVec);
    return cynccFinishIrradiance(float3(outVec[0], outVec[1], outVec[2]), space);
}

public float3 cynccEvalIrradianceInline(
    float3 worldPos,
    float3 surfaceNormal,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    CynnlInlineAddresses net)
{
    if (!cynccIsInsideAabb(worldPos, space)) {
        return float3(0.0, 0.0, 0.0);
    }
    if (cynnlInlineCoopVecReady(desc) && desc.hiddenWidth <= 64u) {
        return cynccEvalCoopVecGeneric(
            worldPos, surfaceNormal, space, desc,
            CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),
            CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels),
            CynnlBytesAt(net.encodingParamsFp16),
            CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers),
            CynnlBytesAt(net.coopWeights),
            CynnlBytesAt(net.coopBiases));
    }
    float inVec[CYNNL_MAX_HIDDEN];
    cynccPackInlineInput(worldPos, surfaceNormal, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, 0u,
                        CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),
                        CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels),
                        CynnlBytesAt(net.encodingParamsFp16),
                        CynnlArrayAt<CynnlLayerDesc>(net.mlpLayers),
                        CynnlBytesAt(net.mlpFp16), inVec, outVec);
    return cynccFinishIrradiance(float3(outVec[0], outVec[1], outVec[2]), space);
}

public float3 cynccEvalInline(
    float3 worldPos,
    float3 surfaceNormal,
    float3 diffuseAlbedo,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net)
{
    float3 irr = cynccEvalIrradianceInline(worldPos, surfaceNormal, space, desc, net);
    return cynccRemodulateRadiance(irr, diffuseAlbedo, space, false);
}

public float3 cynccEvalInline(
    float3 worldPos,
    float3 surfaceNormal,
    float3 diffuseAlbedo,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    CynnlInlineAddresses net)
{
    float3 irr = cynccEvalIrradianceInline(worldPos, surfaceNormal, space, desc, net);
    return cynccRemodulateRadiance(irr, diffuseAlbedo, space, false);
}

public float3 cynccEvalInlineDevice(float3 worldPos, float3 surfaceNormal, float3 diffuseAlbedo, NccDeviceData d) {
    return cynccEvalInline(worldPos, surfaceNormal, diffuseAlbedo, d.space, d.desc, d.network);
}
