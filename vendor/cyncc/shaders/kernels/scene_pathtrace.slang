// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// GPU Pure Camera Path Tracer (e.g. 4 SPP, no caustic photon cache): demonstrates the classic
// real-time PT blind spot on L S+ D E caustic paths.

import scene_common;

struct PathTracePC {
    uint width;
    uint height;
    uint spp;
    uint frameSeed;
};

[[vk::push_constant]] ConstantBuffer<PathTracePC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<CausticSceneParams> gScene;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gHdrOut;

[shader("compute")]
[numthreads(8, 8, 1)]
void mainPathTrace(uint3 tid : SV_DispatchThreadID) {
    uint px = tid.x;
    uint py = tid.y;
    if (px >= gPC.width || py >= gPC.height) return;

    CausticSceneParams p = gScene[0];
    float3 lightIntensity = p.lightColor * (p.lightPower / CYNCC_FOUR_PI);
    float3 accum = float3(0.0, 0.0, 0.0);

    for (uint s = 0u; s < gPC.spp; ++s) {
        uint rng = cynccWangHash((py * gPC.width + px) * 1973u + s * 9277u + gPC.frameSeed);
        float3 ro, rd;
        sceneCameraRay(p, px, py, gPC.width, gPC.height, cynccRand01(rng), cynccRand01(rng), ro, rd);
        float3 throughput = float3(1.0, 1.0, 1.0);
        float3 rad = float3(0.0, 0.0, 0.0);

        for (uint depth = 0u; depth < 6u; ++depth) {
            RayHit h = sceneIntersect(ro, rd, p);
            if (h.kind == HIT_NONE) {
                float t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
                rad += throughput * (float3(0.02, 0.025, 0.035) * (1.0 - t) + float3(0.05, 0.06, 0.09) * t);
                break;
            }
            if (h.kind == HIT_FLOOR) {
                float3 kd = sceneFloorAlbedo(p, h.pos.x, h.pos.z);
                float3 toL = p.lightPos - h.pos;
                float distL = length(toL);
                float3 lDir = toL / max(distL, 1e-6);
                float ndotl = max(0.0, dot(h.normal, lDir));
                RayHit sh = sceneIntersect(h.pos + h.normal * 1e-4, lDir, p, 1e-4, distL - 1e-3);
                if (sh.kind == HIT_NONE && ndotl > 0.0) {
                    rad += throughput * (kd * CYNCC_INV_PI) * lightIntensity * (ndotl / max(distL * distL, 1e-4));
                }
                if (depth == 0u) {
                    rad += throughput * kd * 0.03;
                }
                throughput *= kd;
                rd = sceneSampleCosineHemisphere(h.normal, cynccRand01(rng), cynccRand01(rng));
                ro = h.pos + h.normal * 1e-4;
                continue;
            }
            if (h.kind == HIT_GLASS_SPHERE) {
                uint ch = (p.enableDispersion != 0u) ? (cynccWangHash(rng + 3u) % 3u) : 1u;
                rd = sceneScatterDielectric(rd, h.normal, sceneGlassIorForChannel(p, ch), cynccRand01(rng));
                ro = h.pos + rd * 1e-4;
                continue;
            }
            if (h.kind == HIT_WATER) {
                rd = sceneScatterDielectric(rd, h.normal, p.waterIor, cynccRand01(rng));
                ro = h.pos + rd * 1e-4;
                continue;
            }
            if (h.kind == HIT_GOLD_RING) {
                float cosI = clamp(-dot(rd, h.normal), 0.0, 1.0);
                throughput *= sceneFresnelConductor(cosI, p.goldF0);
                rd = sceneReflect(rd, h.normal);
                ro = h.pos + h.normal * 1e-4;
                continue;
            }
        }
        accum += rad;
    }

    gHdrOut[py * gPC.width + px] = float4(accum / float(max(gPC.spp, 1u)), 1.0);
}
