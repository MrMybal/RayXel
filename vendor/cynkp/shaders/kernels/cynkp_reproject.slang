// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// The single GPU implementation of the temporal reprojection of one output pixel (C++ twin:
// reprojectChannel in session_cpu.cpp). Used by:
//   - the fused inference kernels (kpn_predict_filter, kpn_predict_filter_coopvec), which keep the
//     record in registers: 128 bytes per output pixel are neither stored nor read back,
//   - temporal_reproject, which stores it for the passes split around a separate network
//     evaluation (cooperative matrices, training).
//
// The record is built in two steps. The network does not read the statistics of the second one: a
// fused kernel runs it after the network, so that they do not occupy registers meanwhile.

module cynkp_reproject;

import cynkp;
import cynkp_common_types;
import cynkp_kpn;

public struct ReprojectParams {
    public uint inWidth;
    public uint inHeight;
    public uint outWidth;
    public uint outHeight;
    public uint pyr1Width;
    public uint pyr1Height;
    public float jitterX;
    public float jitterY;
    public uint hasHistory;
    public uint isPtMode;
    public uint isSpecular;
    public uint hasCamera;
    public uint hasReactive;
};

public struct ReprojectBuffers {
    public StructuredBuffer<float4> inputHdr;      // primaryIn or specularDemod (.w = hitDist)
    public StructuredBuffer<float>  depth;
    public StructuredBuffer<float4> normalRough;
    public StructuredBuffer<float2> dilatedMv;
    public StructuredBuffer<float>  reactive;
    public StructuredBuffer<float4> pyr1Stats;
    public StructuredBuffer<float4> prevHistColor; // .rgb = Karis RGB, .w = histLen
    public StructuredBuffer<float2> prevMoments;
    public StructuredBuffer<float>  prevDepth;
    public StructuredBuffer<float4> prevNormal;
    public StructuredBuffer<CynkpCameraParams> camera;
};

// G-buffer reads: an invalid value must not reach the history
float loadDepth(StructuredBuffer<float> depth, uint i) { return cynkpSanitizeDepth(depth[i]); }
float4 loadNormalRough(StructuredBuffer<float4> normalRough, uint i) {
    return cynkpSanitizeNormalRough(normalRough[i]);
}

// `expectedZ` is the depth that the surface had in the previous frame if it did not move in the world.
// The stored depth must match it, or match the current depth: the second case is a surface that moves
// with the camera (cockpit, held item), or a caller without camera matrices.
float computeDisocc(float curZ, float expectedZ, float3 curN, float prevZ, float3 prevN,
                    out float outDepthDisocc, out float outNormDisocc) {
    float relDepth = min(abs(curZ - prevZ), abs(expectedZ - prevZ)) / (0.05 * max(curZ, 0.1) + 0.02);
    float ndot = clamp(dot(cynkpNormalizeSafe(curN), cynkpNormalizeSafe(prevN)), 0.0, 1.0);
    outDepthDisocc = clamp(relDepth, 0.0, 4.0);
    outNormDisocc = 1.0 - ndot;

    float dFail = clamp((relDepth - 0.8) * 0.8, 0.0, 1.0);
    float nFail = clamp((outNormDisocc - 0.12) * 3.5, 0.0, 1.0);
    return clamp(max(dFail, nFail), 0.0, 1.0);
}

// Step 1: history, geometry and motion of the output pixel `pixel`, that is everything the 32 network
// features read. The fields of step 2 are 0. `.momentsMvDepth.w` and `outCurNormalRough` are the depth
// and the normal to keep for the next frame.
public GpuReprojPixel cynkpReprojectHistory(uint2 pixel, ReprojectParams p, ReprojectBuffers b,
                                          out float4 outCurNormalRough) {
    uint ox = pixel.x;
    uint oy = pixel.y;
    float2 uv = float2((float(ox) + 0.5) / float(p.outWidth),
                       (float(oy) + 0.5) / float(p.outHeight));

    float srcXf = uv.x * float(p.inWidth) - 0.5 - p.jitterX;
    float srcYf = uv.y * float(p.inHeight) - 0.5 - p.jitterY;
    int iw = int(p.inWidth);
    int ih = int(p.inHeight);
    int ix = clamp(int(floor(srcXf + 0.5)), 0, iw - 1);
    int iy = clamp(int(floor(srcYf + 0.5)), 0, ih - 1);
    uint iIdx = uint(iy) * p.inWidth + uint(ix);

    float2 subpixelPhase = float2(
        clamp(srcXf - float(ix) + 0.5, 0.0, 1.0),
        clamp(srcYf - float(iy) + 0.5, 0.0, 1.0));

    float curZ = loadDepth(b.depth, iIdx);
    float4 curNR = loadNormalRough(b.normalRough, iIdx);
    float3 curN = cynkpNormalizeSafe(curNR.xyz);
    float curR = curNR.w;

    outCurNormalRough = float4(curN, curR);

    int ixm = max(0, ix - 1), ixp = min(iw - 1, ix + 1);
    int iym = max(0, iy - 1), iyp = min(ih - 1, iy + 1);
    float dz = abs(loadDepth(b.depth, uint(iy) * p.inWidth + uint(ixp)) - loadDepth(b.depth, uint(iy) * p.inWidth + uint(ixm))) +
               abs(loadDepth(b.depth, uint(iyp) * p.inWidth + uint(ix)) - loadDepth(b.depth, uint(iym) * p.inWidth + uint(ix)));
    float3 nAvg = cynkpNormalizeSafe(
        loadNormalRough(b.normalRough, uint(iy) * p.inWidth + uint(ixm)).xyz +
        loadNormalRough(b.normalRough, uint(iy) * p.inWidth + uint(ixp)).xyz +
        loadNormalRough(b.normalRough, uint(iym) * p.inWidth + uint(ix)).xyz +
        loadNormalRough(b.normalRough, uint(iyp) * p.inWidth + uint(ix)).xyz);
    float nSpatialGrad = 1.0 - clamp(dot(curN, nAvg), 0.0, 1.0);

    float2 surfMv = b.dilatedMv[iIdx];
    float hitDist = (p.isSpecular != 0u) ? cynkpSanitizeHitDistance(b.inputHdr[iIdx].w) : 0.0;
    float2 mv = surfMv;
    if (p.isSpecular != 0u && p.hasCamera != 0u) {
        mv = cynkpComputeVirtualSpecularMv(uv, surfMv, curZ, curN, curR, hitDist, b.camera[0]);
    }
    float mvPx = length(float2(mv.x * float(p.outWidth), mv.y * float(p.outHeight)));

    float auxVal = 0.0;
    if (p.isSpecular != 0u) {
        auxVal = log(1.0 + max(0.0, hitDist)) * 0.2;
    } else if (p.isPtMode == 0u && p.hasReactive != 0u) {
        auxVal = cynkpSanitizeReactive(b.reactive[iIdx]);
    }

    // Reproject history
    float2 prevUv = uv + mv;
    bool inBounds = (p.hasHistory != 0u) &&
                    prevUv.x >= 0.0 && prevUv.x <= 1.0 &&
                    prevUv.y >= 0.0 && prevUv.y <= 1.0;

    float3 centerKaris = cynkpKarisTonemap(b.inputHdr[iIdx].xyz);
    float3 histRgb = centerKaris;
    float hLen = 0.0;
    float disocc = 1.0;
    float depthDisocc = 4.0;
    float normDisocc = 1.0;
    float cLum = cynkpLuminance(centerKaris);
    float2 prevMom = float2(cLum, cLum * cLum);

    bool histOk = inBounds;
    if (inBounds) {
        float pz = cynkpSampleBilinearScalar(b.prevDepth, p.outWidth, p.outHeight, prevUv);
        float3 pn = cynkpSampleBilinearRgb(b.prevNormal, p.outWidth, p.outHeight, prevUv);
        float expectedZ = (p.hasCamera != 0u) ? cynkpExpectedPrevDepth(uv, curZ, b.camera[0]) : curZ;
        disocc = computeDisocc(curZ, expectedZ, curN, pz, pn, depthDisocc, normDisocc);

        float3 rawHist = cynkpSampleCatmullRom5Tap(b.prevHistColor, p.outWidth, p.outHeight, prevUv);
        uint px = min(p.outWidth - 1u, uint(clamp(prevUv.x * float(p.outWidth), 0.0, float(p.outWidth - 1u))));
        uint py = min(p.outHeight - 1u, uint(clamp(prevUv.y * float(p.outHeight), 0.0, float(p.outHeight - 1u))));
        uint pIdx = py * p.outWidth + px;
        // The inputs are sanitized, a network is not: a history that is not finite is dropped like a
        // disocclusion, instead of being kept and spread.
        float2 mom = b.prevMoments[pIdx];
        histOk = cynkpIsFinite(rawHist) && cynkpIsFinite(mom);
        if (histOk) {
            histRgb = max(rawHist, float3(0.0));
            hLen = b.prevHistColor[pIdx].w * (1.0 - disocc);
            prevMom = mom;
        } else {
            disocc = 1.0;
        }
    }
    float histValid = histOk ? clamp(1.0 - disocc, 0.0, 1.0) : 0.0;

    GpuReprojPixel rp;
    rp.histRgbValid    = float4(histRgb, histValid);
    rp.boxMeanLen      = float4(float3(0.0), hLen);
    rp.boxStdDisocc    = float4(float3(0.0), disocc);
    rp.wideOrDetailAux = float4(float3(0.0), auxVal);
    rp.momentsMvDepth  = float4(prevMom.x, prevMom.y, mvPx, curZ);
    rp.geomGrads       = float4(dz, depthDisocc, nSpatialGrad, normDisocc);
    rp.phaseRough      = float4(subpixelPhase.x, subpixelPhase.y, (p.isPtMode != 0u) ? curR : 0.0, 0.0);
    rp.prevUvSrcBounds = uint4(asuint(prevUv), iIdx, inBounds ? 1u : 0u);
    return rp;
}

// Step 2: YCoCg statistics of the 3x3 neighbourhood `nb` (cynkpGatherKaris9 of the source pixel), and
// the wide blend (denoising) or the clamped high-pass detail (upscaling).
public void cynkpReprojectNeighbourhood(ReprojectParams p, ReprojectBuffers b, float3 nb[9],
                                        inout GpuReprojPixel rp) {
    float3 sumYcc = float3(0.0);
    float3 sumYcc2 = float3(0.0);
    float3 sumRgb = float3(0.0);
    float3 minRgb = float3(1e9);
    float3 maxRgb = float3(-1e9);

    [ForceUnroll]
    for (int i = 0; i < 9; ++i) {
        float3 kRgb = nb[i];
        sumRgb += kRgb;
        minRgb = min(minRgb, kRgb);
        maxRgb = max(maxRgb, kRgb);
        float3 ycc = cynkpRgbToYCoCg(kRgb);
        sumYcc += ycc;
        sumYcc2 += ycc * ycc;
    }
    float inv9 = 1.0 / 9.0;
    float3 meanYcc = sumYcc * inv9;
    float3 stdYcc = max(sqrt(max(float3(0.0), sumYcc2 * inv9 - meanYcc * meanYcc)), float3(1e-3));

    float3 wideOrDetail;
    if (p.isPtMode != 0u) {
        // Edge-aware wide (step=2, 3x3 sparse) estimate
        int iw = int(p.inWidth);
        int ih = int(p.inHeight);
        int ix = int(rp.srcIdx % p.inWidth);
        int iy = int(rp.srcIdx / p.inWidth);
        float curZ = rp.momentsMvDepth.w;
        float4 curNR = loadNormalRough(b.normalRough, rp.srcIdx);
        float3 curN = cynkpNormalizeSafe(curNR.xyz);
        float curR = curNR.w;
        float sigmaZ = 0.08 * max(curZ, 0.1) + 0.02;
        float normalExp = (curR < 0.25) ? 64.0 : 24.0;
        float3 wSumRgb = float3(0.0);
        float wSum = 0.0;
        static const float kG[3] = {0.25, 0.5, 0.25};
        [ForceUnroll]
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = clamp(iy + dy * 2, 0, ih - 1);
            [ForceUnroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = clamp(ix + dx * 2, 0, iw - 1);
                uint nIdx = uint(ny) * p.inWidth + uint(nx);
                float nz = loadDepth(b.depth, nIdx);
                float4 nnr = loadNormalRough(b.normalRough, nIdx);
                float wz = exp(-abs(curZ - nz) / sigmaZ);
                float wn = pow(max(0.0, dot(curN, cynkpNormalizeSafe(nnr.xyz))), normalExp);
                float wr = exp(-abs(curR - nnr.w) * 4.0);
                float wt = kG[dy + 1] * kG[dx + 1] * wz * wn * wr;
                wSumRgb += cynkpKarisTonemap(b.inputHdr[nIdx].xyz) * wt;
                wSum += wt;
            }
        }
        uint x1 = min(p.pyr1Width - 1u, uint(ix) / 2u);
        uint y1 = min(p.pyr1Height - 1u, uint(iy) / 2u);
        float3 fallbackRgb = cynkpYCoCgToRgb(b.pyr1Stats[y1 * p.pyr1Width + x1].xyz);
        wideOrDetail = (wSum > 1e-5) ? (wSumRgb / wSum) : fallbackRgb;
    } else {
        float3 meanRgb = sumRgb * inv9;
        float3 detail = nb[4] - meanRgb;
        float3 range = (maxRgb - minRgb) * 0.25;
        wideOrDetail = clamp(detail, -range, range);
    }

    rp.boxMeanLen.xyz = meanYcc;
    rp.boxStdDisocc.xyz = stdYcc;
    rp.wideOrDetailAux.xyz = wideOrDetail;
}
