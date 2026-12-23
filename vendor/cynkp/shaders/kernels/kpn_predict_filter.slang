// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Fused inline KPN shaders (Analytical / FP16 / DP4a) + CoopMat/Train feature-extract & logit-apply.
// Uses CyNNL 0.3 zero-copy read-only BufferSlices and its fixed hidden width inline evaluators
// (cynnlMlpEvalFp16Auto / cynnlMlpEvalDp4aAutoUpTo) via `import cynnl;`.

module kpn_predict_filter;

import cynkp;
import cynkp_common_types;
import cynkp_kpn;
import cynkp_reproject;
import cynnl;

#include "cynkp_constants.h"

struct KpnFilterPC {
    uint inWidth;
    uint inHeight;
    uint outWidth;
    uint outHeight;
    uint pyr1Width;
    uint pyr1Height;
    uint pyr2Width;
    uint pyr2Height;
    uint numLayers;
    uint isPtMode;
    uint isSpecular;
    uint writeDebugAux;
    float gammaMin;
    float gammaMax;
    float sharpenMax;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
    uint rowBase;   // Extract/Apply: first output row of this chunk (scratch buffer is chunk-local)
    uint rowCount;  // Extract/Apply: output rows in this chunk
    float jitterX;     // Fused entries only, with the 4 fields below: inputs of the reprojection
    float jitterY;
    uint hasHistory;
    uint hasCamera;
    uint hasReactive;
};

// Hidden width of the bound network, fixed at pipeline creation (specialization constant 0, the
// same contract as CyNNL's own inference kernels): the driver keeps a single evaluator variant.
// 0 = read it from the layer descriptors (pipeline built without specialization).
[vk::constant_id(0)] const uint kKpnSpecHiddenWidth = 0u;

// Channel of the pipeline (CYNKP_CHANNEL_*), so that the driver drops the code of the other modes.
// 0 = read pc.isPtMode and pc.isSpecular.
[vk::constant_id(1)] const uint kKpnSpecChannel = CYNKP_CHANNEL_DYNAMIC;

[[vk::push_constant]]
ConstantBuffer<KpnFilterPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<float4>         gInputHdr;
[[vk::binding(1, 0)]]  StructuredBuffer<float4>         gPyr0Center;
[[vk::binding(2, 0)]]  StructuredBuffer<float4>         gPyr0Stats;
[[vk::binding(3, 0)]]  StructuredBuffer<float4>         gPyr1Stats;
[[vk::binding(4, 0)]]  StructuredBuffer<float4>         gPyr2Stats;
[[vk::binding(5, 0)]]  StructuredBuffer<GpuReprojPixel> gReproj;        // Extract/Apply only
// Outputs
[[vk::binding(6, 0)]]  RWStructuredBuffer<float4>       gOutHistColor;   // .rgb = Karis RGB, .w = newHistLen
[[vk::binding(7, 0)]]  RWStructuredBuffer<float2>       gOutMoments;
[[vk::binding(8, 0)]]  RWStructuredBuffer<float>        gOutVariance;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>        gOutATrousScale;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4>       gOutDebugAux;
// CyNNL zero-copy read-only buffers (or features/logits for CoopMat/Train)
[[vk::binding(11, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(12, 0)]] ByteAddressBuffer                gMlpFp16Params;
[[vk::binding(13, 0)]] ByteAddressBuffer                gMlpInt8Weights;
[[vk::binding(14, 0)]] StructuredBuffer<float>          gMlpInt8Scales;
[[vk::binding(15, 0)]] StructuredBuffer<float>          gMlpFloatParams;
[[vk::binding(16, 0)]] RWStructuredBuffer<float>        gScratchBuf;     // Features (extract) or Logits (apply)
// Reprojection (fused entries only: they reproject their own pixel instead of reading gReproj)
[[vk::binding(17, 0)]] StructuredBuffer<float>             gDepth;
[[vk::binding(18, 0)]] StructuredBuffer<float4>            gNormalRough;
[[vk::binding(19, 0)]] StructuredBuffer<float2>            gDilatedMv;
[[vk::binding(20, 0)]] StructuredBuffer<float>             gReactive;
[[vk::binding(21, 0)]] StructuredBuffer<float4>            gPrevHistColor;
[[vk::binding(22, 0)]] StructuredBuffer<float2>            gPrevMoments;
[[vk::binding(23, 0)]] StructuredBuffer<float>             gPrevDepth;
[[vk::binding(24, 0)]] StructuredBuffer<float4>            gPrevNormal;
[[vk::binding(25, 0)]] StructuredBuffer<CynkpCameraParams> gCameraBuf;
[[vk::binding(26, 0)]] RWStructuredBuffer<float>           gOutCurDepth;
[[vk::binding(27, 0)]] RWStructuredBuffer<float4>          gOutCurNormalRough;

bool isPtMode() {
    return (kKpnSpecChannel != CYNKP_CHANNEL_DYNAMIC) ? (kKpnSpecChannel != CYNKP_CHANNEL_UPSCALE) : (pc.isPtMode != 0u);
}

bool isSpecular() {
    return (kKpnSpecChannel != CYNKP_CHANNEL_DYNAMIC) ? (kKpnSpecChannel == CYNKP_CHANNEL_SPECULAR) : (pc.isSpecular != 0u);
}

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

uint kpnHiddenWidth() {
    return (kKpnSpecHiddenWidth != 0u) ? kKpnSpecHiddenWidth : gMlpLayers[0].outDim;
}

void buildFeatures32(GpuReprojPixel rp, out float feat[32]) {
    cynkpKpnFeatures32FromPyramid(gPyr0Center, gPyr0Stats, gPyr1Stats, gPyr2Stats,
                                  pc.inWidth, pc.pyr1Width, pc.pyr1Height, pc.pyr2Width, pc.pyr2Height,
                                  rp, feat);
}

void writeHistory(uint oIdx, GpuReprojPixel rp, float3 outRgb, float alphaEff, float3 centerKaris,
                  float atrousScale, float extraVal) {
    KpnHistoryUpdate u = cynkpKpnHistoryUpdate(rp, outRgb, alphaEff, centerKaris);
    gOutHistColor[oIdx] = u.hist;
    gOutMoments[oIdx] = u.moments;
    if (isPtMode()) { // A-Trous guides: not allocated when upscaling
        gOutVariance[oIdx] = u.variance;
        gOutATrousScale[oIdx] = atrousScale;
    }
    if (pc.writeDebugAux != 0u) {
        gOutDebugAux[oIdx] = float4(alphaEff, rp.boxStdDisocc.w, extraVal, min(u.hist.w / CYNKP_HISTORY_LEN_NORM, 1.0));
    }
}

void applyKpnAndWrite(uint oIdx, GpuReprojPixel rp, float3 nb[9], float z[12]) {
    KpnForward f = cynkpKpnForward(z, nb, rp, isPtMode(), pc.gammaMin, pc.gammaMax, pc.sharpenMax);
    float3 outRgb = max(f.predRgb, float3(0.0));
    float atrousScale = isPtMode() ? cynkpNeuralATrousScale(f.sigExtra, isSpecular()) : 0.0;
    writeHistory(oIdx, rp, outRgb, f.alphaEff, nb[4], atrousScale, f.extraVal);
}

// ---------------------------------------------------------------------------
// Entry 1: Analytical Fallback (TAAU Catmull-Rom / SVGF) — Zero ML cost
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnAnalytical(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;
    uint oIdx = tid.y * pc.outWidth + tid.x;
    GpuReprojPixel rp = reprojectHistory(tid.xy, oIdx);
    float3 nb[9];
    reprojectNeighbourhood(rp, nb);

    float3 centerKaris = nb[4];
    float3 outRgb;
    float alphaEff;
    float extraVal;

    if (isPtMode()) {
        float3 curSpatial = 0.5 * centerKaris + 0.5 * rp.wideOrDetailAux.xyz;
        float gamma = isSpecular() ? 2.0 : 2.5;
        float3 hYcc = cynkpRgbToYCoCg(rp.histRgbValid.xyz);
        float3 halfExt = rp.boxStdDisocc.xyz * gamma + float3(0.04);
        float3 clampedRgb = cynkpYCoCgToRgb(clamp(hYcc, rp.boxMeanLen.xyz - halfExt, rp.boxMeanLen.xyz + halfExt));

        float maxAlpha = isSpecular() ? 0.85 : 0.90;
        float hLen = rp.boxMeanLen.w;
        float targetAlpha = min(maxAlpha, hLen / (hLen + 1.0));
        float motionAtten = exp(-rp.momentsMvDepth.z * (isSpecular() ? 0.10 : 0.05));
        alphaEff = rp.histRgbValid.w * targetAlpha * motionAtten;
        outRgb = max(lerp(curSpatial, clampedRgb, alphaEff), float3(0.0));
        extraVal = 0.5;
    } else {
        static const float kTent[9] = {
            0.0625, 0.125, 0.0625,
            0.125,  0.25,  0.125,
            0.0625, 0.125, 0.0625
        };
        float3 spatial = float3(0.0);
        [ForceUnroll]
        for (int tap = 0; tap < 9; ++tap) spatial += nb[tap] * kTent[tap];
        float3 hYcc = cynkpRgbToYCoCg(rp.histRgbValid.xyz);
        float3 halfExt = rp.boxStdDisocc.xyz * 1.25;
        float3 clampedRgb = cynkpYCoCgToRgb(clamp(hYcc, rp.boxMeanLen.xyz - halfExt, rp.boxMeanLen.xyz + halfExt));
        float motionAtten = exp(-rp.momentsMvDepth.z * 0.12);
        alphaEff = rp.histRgbValid.w * clamp(0.86 * (1.0 - rp.wideOrDetailAux.w) * motionAtten, 0.0, 0.88);
        outRgb = max(lerp(spatial, clampedRgb, alphaEff) + rp.wideOrDetailAux.xyz * 0.15, float3(0.0));
        extraVal = 0.15;
    }

    writeHistory(oIdx, rp, outRgb, alphaEff, centerKaris, isPtMode() ? 1.0 : 0.0, extraVal);
}

// ---------------------------------------------------------------------------
// Entry 2: Fused Inline FP16 KPN (CyNNL zero-copy inline MLP)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnFusedFp16(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;
    uint oIdx = tid.y * pc.outWidth + tid.x;
    GpuReprojPixel rp = reprojectHistory(tid.xy, oIdx);

    float feat[32];
    buildFeatures32(rp, feat);

    float buf[CYNNL_MAX_HIDDEN];
    [ForceUnroll]
    for (int i = 0; i < 32; ++i) buf[i] = feat[i];

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalFp16Auto(kpnHiddenWidth(), pc.numLayers, 0u, gMlpLayers, gMlpFp16Params, ap, buf);

    float z[12];
    [ForceUnroll]
    for (int k = 0; k < 12; ++k) z[k] = buf[k];

    float3 nb[9];
    reprojectNeighbourhood(rp, nb);
    applyKpnAndWrite(oIdx, rp, nb, z);
}

// ---------------------------------------------------------------------------
// Entry 3: Fused Inline INT8 DP4a KPN (CyNNL zero-copy inline MLP)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnFusedDp4a(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;
    uint oIdx = tid.y * pc.outWidth + tid.x;
    GpuReprojPixel rp = reprojectHistory(tid.xy, oIdx);

    float feat[32];
    buildFeatures32(rp, feat);

    float buf[CYNNL_MAX_HIDDEN];
    [ForceUnroll]
    for (int i = 0; i < 32; ++i) buf[i] = feat[i];

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    cynnlMlpEvalDp4aAutoUpTo(kpnHiddenWidth(),
                             (kKpnSpecHiddenWidth != 0u) ? 128u : CYNNL_MLP_DP4A_AUTO_MAX_WIDTH,
                             pc.numLayers, 0u, 0u, 0u, gMlpLayers,
                             gMlpInt8Weights, gMlpInt8Scales, gMlpFloatParams, ap, buf);

    float z[12];
    [ForceUnroll]
    for (int k = 0; k < 12; ++k) z[k] = buf[k];

    float3 nb[9];
    reprojectNeighbourhood(rp, nb);
    applyKpnAndWrite(oIdx, rp, nb, z);
}

// ---------------------------------------------------------------------------
// Entry 4 & 5: Feature Extraction & Apply From Logits (CoopMat & GPU Trainer)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainExtractFeatures(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.rowCount) return;
    uint oy = pc.rowBase + tid.y;
    if (oy >= pc.outHeight) return;
    uint oIdx = oy * pc.outWidth + tid.x;
    GpuReprojPixel rp = gReproj[oIdx];

    float feat[32];
    buildFeatures32(rp, feat);

    uint base = (tid.y * pc.outWidth + tid.x) * 32u; // chunk-local
    [ForceUnroll]
    for (int i = 0; i < 32; ++i) {
        gScratchBuf[base + uint(i)] = feat[i];
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainApplyKpnLogits(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.rowCount) return;
    uint oy = pc.rowBase + tid.y;
    if (oy >= pc.outHeight) return;
    uint oIdx = oy * pc.outWidth + tid.x;
    GpuReprojPixel rp = gReproj[oIdx];

    uint base = (tid.y * pc.outWidth + tid.x) * 12u; // chunk-local
    float z[12];
    [ForceUnroll]
    for (int k = 0; k < 12; ++k) {
        z[k] = gScratchBuf[base + uint(k)];
    }

    float3 nb[9];
    cynkpGatherKaris9(gInputHdr, pc.inWidth, pc.inHeight, rp.srcIdx, nb);
    applyKpnAndWrite(oIdx, rp, nb, z);
}
