// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Analytical Cornell Box G-Buffer generator for Mode 3 (Raster GI) tests & benchmarks.

module cornell_gbuffer;

import cynrc;
import cornell_common;

[[vk::push_constant]]
ConstantBuffer<CornellGpuParams> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> gPosRough;       // xyz = worldPos, w = roughness
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gNormalValid;    // xyz = normal,   w = validMask (>0)
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> gDiffuseDepth;   // xyz = kd,       w = linearDepth
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gSpecular;       // xyz = ks,       w = 0
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gDirectLighting; // xyz = direct/emitter, w = 1

struct GbufRng {
    uint state;
    [mutating]
    uint nextU32() {
        uint old = state;
        state = old * 747796405u + 2891336453u;
        uint word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
        return (word >> 22u) ^ word;
    }
    [mutating]
    float next01() {
        return float(nextU32() >> 8u) * (1.0 / 16777216.0);
    }
};

float3 evalDirect16(CornellHit hit, float3 wo, CornellGpuParams p, uint px, uint py) {
    GbufRng rng;
    rng.state = cynrcWangHash(px * 1973u + py * 9277u + p.frameIndex * 26699u + 777u);
    float3 acc = float3(0.0, 0.0, 0.0);
    float area = 4.0 * p.lightHalfSizeX * p.lightHalfSizeZ;
    float3 lightN = float3(0.0, -1.0, 0.0);

    for (uint s = 0u; s < 16u; ++s) {
        float lx = p.lightCenter.x + (2.0 * rng.next01() - 1.0) * p.lightHalfSizeX;
        float lz = p.lightCenter.z + (2.0 * rng.next01() - 1.0) * p.lightHalfSizeZ;
        float3 lightPos = float3(lx, p.lightCenter.y, lz);
        float3 toL = lightPos - hit.position;
        float distSq = dot(toL, toL);
        if (distSq < 1e-8) continue;
        float dist = sqrt(distSq);
        float3 wi = toL / dist;
        float cosSurf = dot(hit.normal, wi);
        float cosLight = dot(lightN, -wi);
        if (cosSurf <= 1e-5 || cosLight <= 1e-5) continue;

        CornellHit occ = intersectCornellGpu(hit.position + hit.normal * 1e-3, wi, p, 1e-4, dist - 2e-3);
        if (occ.hit && !occ.isEmitter) continue;

        float geom = (cosSurf * cosLight * area) / distSq;
        float3 brdf = hit.diffuseAlbedo * CYNRC_INV_PI;
        if (cornellLuminance(hit.specularAlbedo) > 1e-5) {
            float3 h = cynrcSafeNormalize(wi + wo);
            float ndoth = max(0.0, dot(hit.normal, h));
            float rough = clamp(hit.roughness, 0.04, 1.0);
            float r2 = rough * rough;
            float shininess = max(1.0, 2.0 / (r2 * r2) - 2.0);
            float specNorm = (shininess + 2.0) / (2.0 * CYNRC_PI);
            brdf += hit.specularAlbedo * (specNorm * pow(ndoth, shininess));
        }
        acc += brdf * p.lightEmission * geom;
    }
    return acc * (1.0 / 16.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainCornellGBuffer(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.width || dtid.y >= pc.height) return;
    uint idx = dtid.y * pc.width + dtid.x;

    float3 ro, rd;
    generateCameraRayGpu(dtid.x, dtid.y, pc.width, pc.height, 0.5, 0.5, ro, rd);
    CornellHit hit = intersectCornellGpu(ro, rd, pc, 1e-4, 1e20);

    if (!hit.hit) {
        gPosRough[idx] = float4(0.0, 0.0, 0.0, 1.0);
        gNormalValid[idx] = float4(0.0, 1.0, 0.0, 0.0);
        gDiffuseDepth[idx] = float4(0.0, 0.0, 0.0, 0.0);
        gSpecular[idx] = float4(0.0, 0.0, 0.0, 0.0);
        gDirectLighting[idx] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    if (hit.isEmitter) {
        gPosRough[idx] = float4(hit.position, 1.0);
        gNormalValid[idx] = float4(hit.normal, 0.0); // invalid for GI query (emissive light itself)
        gDiffuseDepth[idx] = float4(0.0, 0.0, 0.0, hit.t);
        gSpecular[idx] = float4(0.0, 0.0, 0.0, 0.0);
        gDirectLighting[idx] = float4(hit.emission, 1.0);
        return;
    }

    gPosRough[idx] = float4(hit.position, hit.roughness);
    gNormalValid[idx] = float4(hit.normal, 1.0);
    gDiffuseDepth[idx] = float4(hit.diffuseAlbedo, hit.t);
    gSpecular[idx] = float4(hit.specularAlbedo, 0.0);
    gDirectLighting[idx] = float4(evalDirect16(hit, -rd, pc, dtid.x, dtid.y), 1.0);
}
