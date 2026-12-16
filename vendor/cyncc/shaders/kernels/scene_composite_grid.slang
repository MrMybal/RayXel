// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Composites a high-resolution splatted photon floor irradiance grid with direct lighting
// (used for 64k Raw Photon Splatting & 10M Ground Truth Light Tracing reference).

import scene_common;

struct CompositeGridPC {
    uint width;
    uint height;
    uint gridRes;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<CompositeGridPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<CausticSceneParams> gScene;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gPosRough;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gNormalValid;
[[vk::binding(3, 0)]] StructuredBuffer<float4> gAlbedoDepth;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gDirectLight;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gFloorGridBits;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gHdrOut;

[shader("compute")]
[numthreads(8, 8, 1)]
void mainCompositeLightGrid(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= gPC.width || py >= gPC.height) return;
    uint idx = py * gPC.width + px;

    float3 rgb = gDirectLight[idx].xyz;
    if (gNormalValid[idx].w > 0.5) {
        CausticSceneParams p = gScene[0];
        float3 pos = gPosRough[idx].xyz;
        float h = p.floorHalfExtent;
        float u = (pos.x + h) / (2.0 * h);
        float v = (pos.z + h) / (2.0 * h);
        if (u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0) {
            uint gx = min(uint(u * float(gPC.gridRes)), gPC.gridRes - 1u);
            uint gz = min(uint(v * float(gPC.gridRes)), gPC.gridRes - 1u);
            uint base = (gz * gPC.gridRes + gx) * 3u;
            float3 irr = float3(
                asfloat(gFloorGridBits[base + 0u]),
                asfloat(gFloorGridBits[base + 1u]),
                asfloat(gFloorGridBits[base + 2u])
            );
            irr = min(max(irr, float3(0.0, 0.0, 0.0)), float3(64.0, 64.0, 64.0));
            rgb += gAlbedoDepth[idx].xyz * irr * CYNCC_INV_PI;
        }
    }
    gHdrOut[idx] = float4(rgb, 1.0);
}
