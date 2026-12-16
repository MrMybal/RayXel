// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 3 Raster Caustics (Stage 3): edge-aware bilateral upsample (depth + normal) + albedo remodulation.

import cyncc;

struct RasterUpsamplePC {
    NccSpaceParams space;
    uint width;
    uint height;
    uint qWidth;
    uint qHeight;
    uint stride;
    float depthSigma;
    float normalPower;
    uint additiveComposite;
};

[[vk::push_constant]] ConstantBuffer<RasterUpsamplePC> gUpPC;
[[vk::binding(0, 0)]] StructuredBuffer<float4> gGbufPosRough;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gGbufNormalValid;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gGbufAlbedoDepth;
[[vk::binding(3, 0)]] StructuredBuffer<float4> gLowResIrradiance;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gOutCaustics;

[shader("compute")]
[numthreads(8, 8, 1)]
void mainRasterCausticsUpsample(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= gUpPC.width || py >= gUpPC.height) return;

    uint pixIdx = py * gUpPC.width + px;
    float4 nv = gGbufNormalValid[pixIdx];
    float4 ad = gGbufAlbedoDepth[pixIdx];

    float3 irr = float3(0.0, 0.0, 0.0);
    if (nv.w > 0.5) {
        float3 pos = gGbufPosRough[pixIdx].xyz;
        if (cynccIsInsideAabb(pos, gUpPC.space)) {
            if (gUpPC.stride == 1u) {
                irr = gLowResIrradiance[pixIdx].xyz;
            } else {
                float3 centerN = cynccSafeNormalize(nv.xyz);
                float centerDepth = max(ad.w, 1e-4);
                float invSigma = 1.0 / max(gUpPC.depthSigma, 1e-4);

                float fx = (float(px) - 0.5 * float(gUpPC.stride)) / float(gUpPC.stride);
                float fy = (float(py) - 0.5 * float(gUpPC.stride)) / float(gUpPC.stride);
                int x0 = int(floor(fx));
                int y0 = int(floor(fy));
                float wx = clamp(fx - float(x0), 0.0, 1.0);
                float wy = clamp(fy - float(y0), 0.0, 1.0);

                float3 sumIrr = float3(0.0, 0.0, 0.0);
                float sumW = 0.0;
                [unroll]
                for (int dy = 0; dy <= 1; ++dy) {
                    [unroll]
                    for (int dx = 0; dx <= 1; ++dx) {
                        int qx = clamp(x0 + dx, 0, int(gUpPC.qWidth) - 1);
                        int qy = clamp(y0 + dy, 0, int(gUpPC.qHeight) - 1);
                        float4 sampleIrr = gLowResIrradiance[uint(qy) * gUpPC.qWidth + uint(qx)];
                        if (sampleIrr.w <= 0.5) continue;

                        uint spx = min(uint(qx) * gUpPC.stride + (gUpPC.stride >> 1u), gUpPC.width - 1u);
                        uint spy = min(uint(qy) * gUpPC.stride + (gUpPC.stride >> 1u), gUpPC.height - 1u);
                        uint sIdx = spy * gUpPC.width + spx;
                        float3 sN = cynccSafeNormalize(gGbufNormalValid[sIdx].xyz);
                        float sDepth = max(gGbufAlbedoDepth[sIdx].w, 1e-4);

                        float bilW = ((dx == 0) ? (1.0 - wx) : wx) * ((dy == 0) ? (1.0 - wy) : wy);
                        float relD = abs(sDepth - centerDepth) / centerDepth;
                        float dW = exp(-relD * invSigma);
                        float nW = pow(max(dot(centerN, sN), 0.0), gUpPC.normalPower);
                        float w = max(bilW * dW * nW, 1e-6);

                        sumIrr += sampleIrr.xyz * w;
                        sumW += w;
                    }
                }
                if (sumW > 0.0) {
                    irr = sumIrr / sumW;
                }
            }
        }
    }

    float3 rad = cynccRemodulateRadiance(irr, ad.xyz, gUpPC.space, false);
    if (gUpPC.additiveComposite != 0u) {
        float4 prev = gOutCaustics[pixIdx];
        gOutCaustics[pixIdx] = float4(prev.xyz + rad, prev.w);
    } else {
        gOutCaustics[pixIdx] = float4(rad, 1.0);
    }
}
