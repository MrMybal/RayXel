// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Zero-spill FUSED inline VK_NV_cooperative_vector KPN kernel.
// Reprojects the history of the pixel, reads the spatial pyramid -> packs CoopVec<half, 32> directly in registers
// -> evaluates the network with CyNNL's public cynnlMlpEvalCoopVecOut<HidN, 16> (CyNNL >= 0.3, zero-copy
// Optimal-Layout CoopVec weights) -> applies 3x3 Softmax KPN + temporal blend.

module kpn_predict_filter_coopvec;

import cynkp;
import cynkp_common_types;
import cynkp_kpn;
import cynkp_reproject;
import cynnl;
import cynnl_coopvec;

#include "cynkp_constants.h"

struct KpnCoopVecPC {
    uint inWidth;
    uint inHeight;
    uint outWidth;
    uint outHeight;
    uint pyr1Width;
    uint pyr1Height;
    uint pyr2Width;
    uint pyr2Height;
    uint numLayers;
    uint useOptimalLayout;
    uint writeDebugAux;
    float gammaMin;
    float gammaMax;
    float sharpenMax;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    float jitterX;     // With the 4 fields below: inputs of the reprojection
    float jitterY;
    uint hasHistory;
    uint hasCamera;
    uint hasReactive;
};

// Set at pipeline creation, like in kpn_predict_filter.slang: the hidden width of the bound network, so
// that the pipeline holds a single evaluator and registers sized for it, and the channel
// (CYNKP_CHANNEL_*), so that the driver drops the code of the other modes.
[vk::constant_id(0)] const uint kKpnSpecHiddenWidth = 32u;
[vk::constant_id(1)] const uint kKpnSpecChannel = CYNKP_CHANNEL_UPSCALE;

[[vk::push_constant]]
ConstantBuffer<KpnCoopVecPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<float4>             gInputHdr;
[[vk::binding(1, 0)]]  StructuredBuffer<float4>             gPyr0Center;
[[vk::binding(2, 0)]]  StructuredBuffer<float4>             gPyr0Stats;
[[vk::binding(3, 0)]]  StructuredBuffer<float4>             gPyr1Stats;
[[vk::binding(4, 0)]]  StructuredBuffer<float4>             gPyr2Stats;
// Outputs
[[vk::binding(6, 0)]]  RWStructuredBuffer<float4>           gOutHistColor;
[[vk::binding(7, 0)]]  RWStructuredBuffer<float2>           gOutMoments;
[[vk::binding(8, 0)]]  RWStructuredBuffer<float>            gOutVariance;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>            gOutATrousScale;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4>           gOutDebugAux;
// CyNNL zero-copy CoopVec read-only buffers
[[vk::binding(11, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(12, 0)]] ByteAddressBuffer                    gWeightBytes;
[[vk::binding(13, 0)]] ByteAddressBuffer                    gBiasBytes;
// Reprojection
[[vk::binding(5, 0)]]  StructuredBuffer<float>             gDepth;
[[vk::binding(14, 0)]] StructuredBuffer<float4>            gNormalRough;
[[vk::binding(15, 0)]] StructuredBuffer<float2>            gDilatedMv;
[[vk::binding(16, 0)]] StructuredBuffer<float>             gReactive;
[[vk::binding(17, 0)]] StructuredBuffer<float4>            gPrevHistColor;
[[vk::binding(18, 0)]] StructuredBuffer<float2>            gPrevMoments;
[[vk::binding(19, 0)]] StructuredBuffer<float>             gPrevDepth;
[[vk::binding(20, 0)]] StructuredBuffer<float4>            gPrevNormal;
[[vk::binding(21, 0)]] StructuredBuffer<CynkpCameraParams> gCameraBuf;
[[vk::binding(22, 0)]] RWStructuredBuffer<float>           gOutCurDepth;
[[vk::binding(23, 0)]] RWStructuredBuffer<float4>          gOutCurNormalRough;

bool isPtMode() { return kKpnSpecChannel != CYNKP_CHANNEL_UPSCALE; }
bool isSpecular() { return kKpnSpecChannel == CYNKP_CHANNEL_SPECULAR; }

ReprojectParams reprojectParams() {
    ReprojectParams p;
    p.inWidth = pc.inWidth;         p.inHeight = pc.inHeight;
    p.outWidth = pc.outWidth;       p.outHeight = pc.outHeight;
    p.pyr1Width = pc.pyr1Width;     p.pyr1Height = pc.pyr1Height;
    p.jitterX = pc.jitterX;         p.jitterY = pc.jitterY;
    p.hasHistory = pc.hasHistory;   p.isPtMode = isPtMode() ? 1u : 0u;
    p.isSpecular = isSpecular() ? 1u : 0u;
    p.hasCamera = pc.hasCamera;
    p.hasReactive = pc.hasReactive;
    return p;
}

ReprojectBuffers reprojectBuffers() {
    ReprojectBuffers b = { gInputHdr, gDepth, gNormalRough, gDilatedMv, gReactive, gPyr1Stats,
                           gPrevHistColor, gPrevMoments, gPrevDepth, gPrevNormal, gCameraBuf };
    return b;
}

// Step 1 of the reprojection, before the network. Keeps the depth and the normal of the pixel for the
// next frame (written once, by the primary channel).
GpuReprojPixel reprojectHistory(uint2 pixel, uint oIdx) {
    float4 curNormalRough;
    GpuReprojPixel rp = cynkpReprojectHistory(pixel, reprojectParams(), reprojectBuffers(), curNormalRough);
    if (!isSpecular()) {
        gOutCurDepth[oIdx] = rp.momentsMvDepth.w;
        gOutCurNormalRough[oIdx] = curNormalRough;
    }
    return rp;
}

// Step 2, after the network: 3x3 neighbourhood of the source pixel and its statistics.
void reprojectNeighbourhood(inout GpuReprojPixel rp, out float3 nb[9]) {
    cynkpGatherKaris9(gInputHdr, pc.inWidth, pc.inHeight, rp.srcIdx, nb);
    cynkpReprojectNeighbourhood(reprojectParams(), reprojectBuffers(), nb, rp);
}

// Same 32 features as kpn_predict_filter.slang (shared cynkp_kpn module); CyNNL converts them to
// half when packing the CoopVec.
void buildCoopVecFeatures32(GpuReprojPixel rp, inout float x[CYNNL_MAX_HIDDEN]) {
    float feat[32];
    cynkpKpnFeatures32FromPyramid(gPyr0Center, gPyr0Stats, gPyr1Stats, gPyr2Stats,
                                  pc.inWidth, pc.pyr1Width, pc.pyr1Height, pc.pyr2Width, pc.pyr2Height,
                                  rp, feat);
    [ForceUnroll]
    for (int i = 0; i < 32; ++i) x[i] = feat[i];
}

CoopVec<half, 16> evalKpnCoopVec<int HidN>(float x[CYNNL_MAX_HIDDEN], CynnlActivationParams ap) {
    // Single network per VkNetwork: all per-network offsets are 0. paddedIn = 32 (kKpnInputDim).
    return cynnlMlpEvalCoopVecOut<HidN, 16>(x, 32u, pc.numLayers, 0u, 0u, 0u, pc.useOptimalLayout != 0u,
                                            gCoopLayers, gWeightBytes, gBiasBytes, ap);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnFusedCoopVec(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;
    uint oIdx = tid.y * pc.outWidth + tid.x;
    GpuReprojPixel rp = reprojectHistory(tid.xy, oIdx);

    float x[CYNNL_MAX_HIDDEN];
    buildCoopVecFeatures32(rp, x);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    CoopVec<half, 16> outV;
    // CyNNL selects the CoopVec backend only for hidden widths 16, 32, 64 and 128.
    if (kKpnSpecHiddenWidth == 16u)      outV = evalKpnCoopVec<16>(x, ap);
    else if (kKpnSpecHiddenWidth == 32u) outV = evalKpnCoopVec<32>(x, ap);
    else if (kKpnSpecHiddenWidth == 64u) outV = evalKpnCoopVec<64>(x, ap);
    else                            outV = evalKpnCoopVec<128>(x, ap);

    float z[12];
    [ForceUnroll]
    for (int k = 0; k < 12; ++k) z[k] = float(outV[k]);

    float3 nb[9];
    reprojectNeighbourhood(rp, nb);
    KpnForward f = cynkpKpnForward(z, nb, rp, isPtMode(), pc.gammaMin, pc.gammaMax, pc.sharpenMax);
    float3 outRgb = max(f.predRgb, float3(0.0));
    float atrousScale = isPtMode() ? cynkpNeuralATrousScale(f.sigExtra, isSpecular()) : 0.0;

    KpnHistoryUpdate u = cynkpKpnHistoryUpdate(rp, outRgb, f.alphaEff, nb[4]);
    gOutHistColor[oIdx] = u.hist;
    gOutMoments[oIdx] = u.moments;
    if (isPtMode()) { // A-Trous guides: not allocated when upscaling
        gOutVariance[oIdx] = u.variance;
        gOutATrousScale[oIdx] = atrousScale;
    }

    if (pc.writeDebugAux != 0u) {
        gOutDebugAux[oIdx] = float4(f.alphaEff, rp.boxStdDisocc.w, f.extraVal, min(u.hist.w / CYNKP_HISTORY_LEN_NORM, 1.0));
    }
}
