// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// GPU Scene G-Buffer + Direct Lighting + Negative Candidate Subsampling.

import scene_common;

struct GbufPC {
    NccSpaceParams space;
    uint width;
    uint height;
    uint maxNegatives;
    uint frameSeed;
};

[[vk::push_constant]] ConstantBuffer<GbufPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<CausticSceneParams> gScene;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gPosRough;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> gNormalValid;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gAlbedoDepth;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gDirectLight;
[[vk::binding(5, 0)]] RWStructuredBuffer<NccNegativeSample> gNegatives;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gNegativeCount;

[shader("compute")]
[numthreads(8, 8, 1)]
void mainRenderGbuffer(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= gPC.width || py >= gPC.height) return;

    CausticSceneParams p = gScene[0];
    float3 ro, rd;
    sceneCameraRay(p, px, py, gPC.width, gPC.height, 0.5, 0.5, ro, rd);
    RayHit h = sceneIntersect(ro, rd, p);

    uint idx = py * gPC.width + px;
    float3 lightIntensity = p.lightColor * (p.lightPower / CYNCC_FOUR_PI);

    if (h.kind == HIT_FLOOR) {
        float3 kd = sceneFloorAlbedo(p, h.pos.x, h.pos.z);
        gPosRough[idx] = float4(h.pos, 1.0);
        gNormalValid[idx] = float4(h.normal, 1.0);
        gAlbedoDepth[idx] = float4(kd, h.t);

        float3 toL = p.lightPos - h.pos;
        float distL = length(toL);
        float3 lDir = toL / max(distL, 1e-6);
        float ndotl = max(0.0, dot(h.normal, lDir));
        RayHit sh = sceneIntersect(h.pos + h.normal * 1e-4, lDir, p, 1e-4, distL - 1e-3);
        float3 direct = kd * 0.03;
        if (sh.kind == HIT_NONE && ndotl > 0.0) {
            direct += (kd * CYNCC_INV_PI) * lightIntensity * (ndotl / max(distL * distL, 1e-4));
        }
        gDirectLight[idx] = float4(direct, 1.0);

        if (gPC.maxNegatives > 0u) {
            uint rng = cynccWangHash(idx ^ (gPC.frameSeed * 747796405u + 19u));
            uint stride = max(1u, (gPC.width * gPC.height) / gPC.maxNegatives);
            if ((rng % stride) == 0u) {
                NccNegativeSample ns;
                ns.worldPos = h.pos;
                ns.flags = 1u;
                ns.surfaceNormal = h.normal;
                ns.pad0 = 0.0;
                cynccAppendNegative(ns, gNegatives, gNegativeCount, gPC.maxNegatives);
            }
        }
    } else if (h.kind == HIT_GLASS_SPHERE || h.kind == HIT_GOLD_RING || h.kind == HIT_WATER) {
        float cosI = clamp(-dot(rd, h.normal), 0.0, 1.0);
        float3 specColor = float3(0.05, 0.07, 0.10);
        if (h.kind == HIT_GOLD_RING) {
            float3 refl = sceneReflect(rd, h.normal);
            float3 toL = cynccSafeNormalize(p.lightPos - h.pos);
            float spec = pow(max(0.0, dot(refl, toL)), 48.0);
            specColor = sceneFresnelConductor(cosI, p.goldF0) * (0.28 + 1.8 * spec);
        } else if (h.kind == HIT_GLASS_SPHERE) {
            float f = sceneFresnelDielectric(cosI, 1.0, p.glassCauchyA);
            float3 refl = sceneReflect(rd, h.normal);
            float3 toL = cynccSafeNormalize(p.lightPos - h.pos);
            float spec = pow(max(0.0, dot(refl, toL)), 96.0);
            specColor = float3(0.85, 0.92, 1.0) * (0.12 + 0.85 * f + 2.5 * spec);
        } else {
            float f = sceneFresnelDielectric(cosI, 1.0, p.waterIor);
            specColor = float3(0.35, 0.65, 0.85) * (0.15 + 0.9 * f);
        }
        gPosRough[idx] = float4(h.pos, 0.02);
        gNormalValid[idx] = float4(h.normal, 0.0);
        gAlbedoDepth[idx] = float4(0.0, 0.0, 0.0, h.t);
        gDirectLight[idx] = float4(specColor, 1.0);
    } else {
        float t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
        float3 bg = float3(0.02, 0.025, 0.035) * (1.0 - t) + float3(0.05, 0.06, 0.09) * t;
        gPosRough[idx] = float4(0.0, 0.0, 0.0, 1.0);
        gNormalValid[idx] = float4(0.0, 1.0, 0.0, 0.0);
        gAlbedoDepth[idx] = float4(0.0, 0.0, 0.0, 0.0);
        gDirectLight[idx] = float4(bg, 1.0);
    }
}
