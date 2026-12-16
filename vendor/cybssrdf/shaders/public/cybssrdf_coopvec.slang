// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// Register-resident CoopVec flavour of CyBSSRDF inline evaluation (requires VK_NV_cooperative_vector,
// compile with -capability spvCooperativeVectorNV).
// Uses CyNNL 0.4.0 public cynnlCoopVecLayer<InN, OutN> primitives directly on CoopVec<half, 16>
// with zero 128-float stack arrays and zero register spilling.

module cybssrdf_coopvec;

__exported import cybssrdf;
__exported import cynnl_coopvec;

// Packs LocalSurfaceQuery directly into a register-resident CoopVec<half, 16> (zero local stack array).
public CoopVec<half, 16> cybssrdfPackFeaturesCoopVec(CyBssrdfSurfaceQuery q) {
    float dRef = cybssrdfReferenceMfp(q.optical);
    float invDRef = 1.0 / dRef;
    float k1d = clamp(q.geom.kappa1 * dRef, -10.0, 10.0);
    float k2d = clamp(q.geom.kappa2 * dRef, -10.0, 10.0);
    float thick = max(0.0, q.geom.thickness);
    float thickAvg = max(0.0, q.geom.thicknessAvg);
    float3 v = normalize(q.viewLocal);

    CoopVec<half, 16> x;
    x[0]  = half(clamp(q.optical.diffuseAlbedo.x, 0.0, 1.0));
    x[1]  = half(clamp(q.optical.diffuseAlbedo.y, 0.0, 1.0));
    x[2]  = half(clamp(q.optical.diffuseAlbedo.z, 0.0, 1.0));
    x[3]  = half(clamp(q.optical.meanFreePath.x * invDRef, 0.0, 1.0));
    x[4]  = half(clamp(q.optical.meanFreePath.y * invDRef, 0.0, 1.0));
    x[5]  = half(clamp(q.optical.meanFreePath.z * invDRef, 0.0, 1.0));
    x[6]  = half(clamp(q.optical.anisotropy, -0.95, 0.95));
    x[7]  = half(clamp(q.optical.ior - 1.0, 0.0, 1.0));
    x[8]  = half(tanh(k1d));
    x[9]  = half(tanh(k2d));
    x[10] = half(tanh(0.5 * (k1d + k2d)));
    x[11] = half(thick / (thick + dRef));
    x[12] = half(thickAvg / (thickAvg + dRef));
    x[13] = half(clamp(v.z, 0.0, 1.0));
    x[14] = half(clamp(v.x, -1.0, 1.0));
    x[15] = half(clamp(v.y, -1.0, 1.0));
    return x;
}

public CyBssrdfDecodedParams cybssrdfDecodeCoopVec(CoopVec<half, 16> raw, CyBssrdfDecodeConstants dc) {
    CyBssrdfDecodedParams p;
    float sPi = cybssrdfSigmoid(float(raw[0]));
    float pi0 = dc.piMin + (1.0 - 2.0 * dc.piMin) * sPi;
    float pi1 = 1.0 - pi0;

    p.lobe0.weight = pi0;
    p.lobe0.sigmaX = dc.sigmaMin + cybssrdfSoftplus(float(raw[1]));
    p.lobe0.sigmaY = dc.sigmaMin + cybssrdfSoftplus(float(raw[2]));
    p.lobe0.deltaX = dc.deltaMax * tanh(float(raw[3]));

    p.lobe1.weight = pi1;
    p.lobe1.sigmaX = dc.sigmaMin + cybssrdfSoftplus(float(raw[4]));
    p.lobe1.sigmaY = dc.sigmaMin + cybssrdfSoftplus(float(raw[5]));
    p.lobe1.deltaX = dc.deltaMax * tanh(float(raw[6]));

    float rR = cybssrdfSigmoid(float(raw[7]));
    float rG = cybssrdfSigmoid(float(raw[8]));
    float rB = cybssrdfSigmoid(float(raw[9]));
    p.frontReflectance = float3(rR, rG, rB);

    float tR = (1.0 - rR) * cybssrdfSigmoid(float(raw[10]));
    float tG = (1.0 - rG) * cybssrdfSigmoid(float(raw[11]));
    float tB = (1.0 - rB) * cybssrdfSigmoid(float(raw[12]));
    p.backlitTransmittance = float3(tR, tG, tB);

    p.farLobeFraction = float3(
        cybssrdfSigmoid(float(raw[13])),
        cybssrdfSigmoid(float(raw[14])),
        cybssrdfSigmoid(float(raw[15]))
    );
    return p;
}

CoopVec<half, 16> cybssrdfEvalCoopVecHid16<int HidN, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TCoopLayers gCoopLayers,
    TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases,
    CoopVec<half, 16> x)
{
    bool opt = (desc.coopVecOptimalLayout != 0u);
    uint wStride = networkId * desc.coopVecWeightByteStride;
    uint rowMajorHalfOff = opt ? 0u : (wStride / 2u);
    uint optByteOff = opt ? wStride : 0u;
    uint biasHalfOff = networkId * desc.coopVecBiasHalfStride;
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);

    CoopVec<half, HidN> h = cynnlCoopVecLayer<16, HidN>(
        x, gCoopLayers[0u], rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopWeights, gCoopBiases, ap);
    for (uint l = 1u; l + 1u < desc.numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(
            h, gCoopLayers[l], rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopWeights, gCoopBiases, ap);
    }
    return cynnlCoopVecLayer<HidN, 16>(
        h, gCoopLayers[desc.numLayers - 1u], rowMajorHalfOff, optByteOff, biasHalfOff, opt, gCoopWeights, gCoopBiases, ap);
}

CoopVec<half, 16> cybssrdfEvalCoopVecDispatch<TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TCoopLayers gCoopLayers,
    TCoopBytes gCoopWeights,
    TCoopBytes gCoopBiases,
    CoopVec<half, 16> x)
{
    if (desc.hiddenWidth == 16u) {
        return cybssrdfEvalCoopVecHid16<16>(desc, networkId, gCoopLayers, gCoopWeights, gCoopBiases, x);
    }
    return cybssrdfEvalCoopVecHid16<32>(desc, networkId, gCoopLayers, gCoopWeights, gCoopBiases, x);
}

public void cybssrdfEvalRawInline(
    CynnlInlineEvalDesc desc,
    uint networkId,
    CynnlInlineAddresses net,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        outVec[i] = 0.0;
    }
    CoopVec<half, 16> x;
    [ForceUnroll] for (int i = 0; i < 16; ++i) { x[i] = half(inVec[i]); }
    CoopVec<half, 16> y = cybssrdfEvalCoopVecDispatch(
        desc, networkId,
        CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers),
        CynnlBytesAt(net.coopWeights),
        CynnlBytesAt(net.coopBiases),
        x);
    [ForceUnroll] for (int o = 0; o < 16; ++o) { outVec[o] = float(y[o]); }
}

public void cybssrdfEvalRawInline(
    CynnlInlineEvalDesc desc,
    uint networkId,
    CynnlInlineBuffers net,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        outVec[i] = 0.0;
    }
    CoopVec<half, 16> x;
    [ForceUnroll] for (int i = 0; i < 16; ++i) { x[i] = half(inVec[i]); }
    CoopVec<half, 16> y = cybssrdfEvalCoopVecDispatch(
        desc, networkId, net.coopLayers, net.coopWeights, net.coopBiases, x);
    [ForceUnroll] for (int o = 0; o < 16; ++o) { outVec[o] = float(y[o]); }
}

public CyBssrdfDecodedParams cybssrdfEvalInline(
    CynnlInlineEvalDesc desc,
    uint networkId,
    CynnlInlineAddresses net,
    CyBssrdfSurfaceQuery query,
    CyBssrdfDecodeConstants dc)
{
    CoopVec<half, 16> x = cybssrdfPackFeaturesCoopVec(query);
    CoopVec<half, 16> y = cybssrdfEvalCoopVecDispatch(
        desc, networkId,
        CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers),
        CynnlBytesAt(net.coopWeights),
        CynnlBytesAt(net.coopBiases),
        x);
    return cybssrdfDecodeCoopVec(y, dc);
}

public CyBssrdfDecodedParams cybssrdfEvalInline(
    CynnlInlineEvalDesc desc,
    uint networkId,
    CynnlInlineBuffers net,
    CyBssrdfSurfaceQuery query,
    CyBssrdfDecodeConstants dc)
{
    CoopVec<half, 16> x = cybssrdfPackFeaturesCoopVec(query);
    CoopVec<half, 16> y = cybssrdfEvalCoopVecDispatch(
        desc, networkId, net.coopLayers, net.coopWeights, net.coopBiases, x);
    return cybssrdfDecodeCoopVec(y, dc);
}
