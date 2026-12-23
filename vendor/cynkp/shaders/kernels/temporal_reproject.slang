// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

// Reprojection stored in a buffer, for the inference path split around VkNetwork (cooperative
// matrices) and for training. The fused inference kernels reproject their own pixel.

module temporal_reproject;

import cynkp;
import cynkp_common_types;
import cynkp_kpn;
import cynkp_reproject;

struct ReprojectPC {
    uint inWidth;
    uint inHeight;
    uint outWidth;
    uint outHeight;
    uint pyr1Width;
    uint pyr1Height;
    float jitterX;
    float jitterY;
    uint hasHistory;
    uint isPtMode;
    uint isSpecular;
    uint hasCamera;
    uint hasReactive;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<ReprojectPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<float4>            gInputHdr;     // primaryIn or specularDemod (.w = hitDist)
[[vk::binding(1, 0)]]  StructuredBuffer<float>             gDepth;
[[vk::binding(2, 0)]]  StructuredBuffer<float4>            gNormalRough;
[[vk::binding(3, 0)]]  StructuredBuffer<float2>            gDilatedMv;
[[vk::binding(4, 0)]]  StructuredBuffer<float>             gReactive;
[[vk::binding(5, 0)]]  StructuredBuffer<float4>            gPyrLevel1;
[[vk::binding(6, 0)]]  StructuredBuffer<float4>            gPrevHistColor;// .rgb = Karis RGB, .w = histLen
[[vk::binding(7, 0)]]  StructuredBuffer<float2>            gPrevMoments;
[[vk::binding(8, 0)]]  StructuredBuffer<float>             gPrevDepthOut;
[[vk::binding(9, 0)]]  StructuredBuffer<float4>            gPrevNormalOut;
[[vk::binding(10, 0)]] StructuredBuffer<CynkpCameraParams> gCameraBuf;
[[vk::binding(11, 0)]] RWStructuredBuffer<GpuReprojPixel>  gOutReproj;
[[vk::binding(12, 0)]] RWStructuredBuffer<float>           gOutCurDepth;
[[vk::binding(13, 0)]] RWStructuredBuffer<float4>          gOutCurNormalRough;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTemporalReproject(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;
    uint oIdx = tid.y * pc.outWidth + tid.x;

    ReprojectParams p;
    p.inWidth = pc.inWidth;         p.inHeight = pc.inHeight;
    p.outWidth = pc.outWidth;       p.outHeight = pc.outHeight;
    p.pyr1Width = pc.pyr1Width;     p.pyr1Height = pc.pyr1Height;
    p.jitterX = pc.jitterX;         p.jitterY = pc.jitterY;
    p.hasHistory = pc.hasHistory;   p.isPtMode = pc.isPtMode;
    p.isSpecular = pc.isSpecular;   p.hasCamera = pc.hasCamera;
    p.hasReactive = pc.hasReactive;
    ReprojectBuffers b = { gInputHdr, gDepth, gNormalRough, gDilatedMv, gReactive, gPyrLevel1,
                           gPrevHistColor, gPrevMoments, gPrevDepthOut, gPrevNormalOut, gCameraBuf };

    float4 curNormalRough;
    GpuReprojPixel rp = cynkpReprojectHistory(tid.xy, p, b, curNormalRough);
    float3 nb[9];
    cynkpGatherKaris9(gInputHdr, pc.inWidth, pc.inHeight, rp.srcIdx, nb);
    cynkpReprojectNeighbourhood(p, b, nb, rp);
    gOutReproj[oIdx] = rp;
    if (pc.isSpecular == 0u) {
        gOutCurDepth[oIdx] = rp.momentsMvDepth.w;
        gOutCurNormalRough[oIdx] = curNormalRough;
    }
}
