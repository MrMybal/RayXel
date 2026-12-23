// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// GPU Caustic Photon Tracer (L -> S+ -> D):
//   - mainTracePhotons : emits photonBudget photons toward active casters -> appends NccPhotonHit
//   - mainSplatPhotonsGrid : traces a batch of photons directly into a high-res 2D floor irradiance
//     grid (for 64k Raw Photon Splatting & 10M Ground Truth Light Tracing reference!).

import scene_common;

struct PhotonTracePC {
    uint photonBudget;
    uint maxPhotons;
    uint frameSeed;
    uint totalPhotonsNorm; // Used by GT light tracing to normalize flux across multi-batch runs
    uint gridRes;
    uint batchOffset;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<PhotonTracePC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<CausticSceneParams> gScene;
[[vk::binding(1, 0)]] RWStructuredBuffer<NccPhotonHit> gPhotons;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gPhotonCount;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gFloorGridBits; // [gridRes * gridRes * 3] CAS float bits

void atomicAddGridFloat(uint idx, float delta) {
    uint expected = gFloorGridBits[idx];
    [allow_uav_condition]
    for (;;) { // one of the competing photons succeeds each time: none is ever dropped
        uint desired = asuint(asfloat(expected) + delta);
        uint prev = 0u;
        InterlockedCompareExchange(gFloorGridBits[idx], expected, desired, prev);
        if (prev == expected) return;
        expected = prev;
    }
}

bool traceOnePhoton(CausticSceneParams p, uint globalIdx, uint totalBudget, uint seed, out NccPhotonHit outHit) {
    outHit.worldPos = float3(0.0, 0.0, 0.0);
    outHit.flags = 0u;
    outHit.surfaceNormal = float3(0.0, 1.0, 0.0);
    outHit.pad0 = 0.0;
    outHit.fluxRGB = float3(0.0, 0.0, 0.0);
    outHit.pad1 = 0.0;

    float3 centers[3] = { float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0) };
    float radii[3] = { 0.5, 0.5, 0.5 };
    uint casterCount = 0u;
    if ((p.activeCasters & CASTER_GLASS_SPHERE) != 0u) {
        centers[casterCount] = p.sphereCenter;
        radii[casterCount] = p.sphereRadius * 1.04;
        ++casterCount;
    }
    if ((p.activeCasters & CASTER_GOLD_RING) != 0u) {
        centers[casterCount] = float3(p.ringCenter.x, p.ringCenter.y + 0.5 * p.ringHeight, p.ringCenter.z);
        radii[casterCount] = sqrt(p.ringOuterRadius * p.ringOuterRadius + 0.25 * p.ringHeight * p.ringHeight) * 1.06;
        ++casterCount;
    }
    if ((p.activeCasters & CASTER_WATER_WAVES) != 0u) {
        centers[casterCount] = float3(p.waterCenter.x, p.waterBaseY, p.waterCenter.z);
        radii[casterCount] = sqrt(p.waterHalfX * p.waterHalfX + p.waterHalfZ * p.waterHalfZ + p.waterWaveAmp * p.waterWaveAmp) * 1.04;
        ++casterCount;
    }
    if (casterCount == 0u) return false;

    uint rng = cynccWangHash(globalIdx ^ (seed * 2654435761u));
    uint cIdx = globalIdx % casterCount;
    uint photonsForCaster = (totalBudget + casterCount - 1u - cIdx) / casterCount;

    float3 toTarget = centers[cIdx] - p.lightPos;
    float dist = length(toTarget);
    float3 axis = toTarget / max(dist, 1e-6);
    float sinMax = clamp(radii[cIdx] / max(dist, radii[cIdx] * 1.001), 0.0, 0.9999);
    float cosMax = sqrt(max(0.0, 1.0 - sinMax * sinMax));

    float solidAngle = 0.0;
    float3 rd = sceneSampleCone(axis, cosMax, cynccRand01(rng), cynccRand01(rng), solidAngle);
    float3 ro = p.lightPos;

    uint ch = 1u;
    float3 throughput = float3(1.0, 1.0, 1.0);
    if (p.enableDispersion != 0u) {
        ch = cynccWangHash(rng + 7u) % 3u;
        throughput = float3((ch == 0u) ? 3.0 : 0.0, (ch == 1u) ? 3.0 : 0.0, (ch == 2u) ? 3.0 : 0.0);
    }
    float glassIor = sceneGlassIorForChannel(p, ch);
    float3 lightIntensity = p.lightColor * (p.lightPower / CYNCC_FOUR_PI);
    float3 flux = lightIntensity * (solidAngle / float(max(photonsForCaster, 1u))) * throughput;

    uint specularBounces = 0u;
    uint hitFlags = CYNCC_PHOTON_FLAG_VALID;

    for (uint bounce = 0u; bounce < 8u; ++bounce) {
        RayHit h = sceneIntersect(ro, rd, p);
        if (h.kind == HIT_NONE) break;
        if (h.kind == HIT_FLOOR) {
            if (specularBounces > 0u) {
                outHit.worldPos = h.pos;
                outHit.flags = hitFlags;
                outHit.surfaceNormal = h.normal;
                outHit.fluxRGB = flux;
                return true;
            }
            break;
        }
        if (h.kind == HIT_GLASS_SPHERE) {
            rd = sceneScatterDielectric(rd, h.normal, glassIor, cynccRand01(rng));
            ro = h.pos + rd * 1e-4;
            ++specularBounces;
            hitFlags |= CYNCC_PHOTON_FLAG_REFRACTIVE;
            continue;
        }
        if (h.kind == HIT_WATER) {
            float wIor = p.waterIor + ((p.enableDispersion != 0u) ? ((float(ch) - 1.0) * 0.012) : 0.0);
            rd = sceneScatterDielectric(rd, h.normal, wIor, cynccRand01(rng));
            ro = h.pos + rd * 1e-4;
            ++specularBounces;
            hitFlags |= CYNCC_PHOTON_FLAG_REFRACTIVE;
            continue;
        }
        if (h.kind == HIT_GOLD_RING) {
            float cosI = clamp(-dot(rd, h.normal), 0.0, 1.0);
            flux *= sceneFresnelConductor(cosI, p.goldF0);
            rd = sceneReflect(rd, h.normal);
            ro = h.pos + h.normal * 1e-4;
            ++specularBounces;
            hitFlags |= CYNCC_PHOTON_FLAG_REFLECTIVE;
            continue;
        }
    }
    return false;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainTracePhotons(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, gtid, 128u);
    if (i >= gPC.photonBudget) return;
    NccPhotonHit hit;
    if (traceOnePhoton(gScene[0], i, gPC.photonBudget, gPC.frameSeed, hit)) {
        cynccAppendPhoton(hit, gPhotons, gPhotonCount, gPC.maxPhotons);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void mainSplatPhotonsGrid(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, gtid, 128u);
    if (i >= gPC.photonBudget) return;
    CausticSceneParams p = gScene[0];
    NccPhotonHit hit;
    if (!traceOnePhoton(p, gPC.batchOffset + i, gPC.totalPhotonsNorm, gPC.frameSeed, hit)) {
        return;
    }
    float h = p.floorHalfExtent;
    float u = (hit.worldPos.x + h) / (2.0 * h);
    float v = (hit.worldPos.z + h) / (2.0 * h);
    if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) return;

    uint gx = min(uint(u * float(gPC.gridRes)), gPC.gridRes - 1u);
    uint gz = min(uint(v * float(gPC.gridRes)), gPC.gridRes - 1u);
    float cellSize = (2.0 * h) / float(gPC.gridRes);
    float invCellArea = 1.0 / (cellSize * cellSize);
    float3 irr = hit.fluxRGB * invCellArea;

    uint base = (gz * gPC.gridRes + gx) * 3u;
    if (irr.x > 0.0) atomicAddGridFloat(base + 0u, irr.x);
    if (irr.y > 0.0) atomicAddGridFloat(base + 1u, irr.y);
    if (irr.z > 0.0) atomicAddGridFloat(base + 2u, irr.z);
}
