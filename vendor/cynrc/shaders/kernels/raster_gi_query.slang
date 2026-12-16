// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module raster_gi_query;

import cynrc;

struct RasterGiQueryPC {
    NrcSpaceParams space; // 48 bytes
    float3 cameraPos;
    uint   fullWidth;

    uint   fullHeight;
    uint   lowWidth;
    uint   lowHeight;
    uint   resDivisor;    // 1 = Full, 2 = Half, 4 = Quarter
}; // 80 bytes

[[vk::push_constant]]
ConstantBuffer<RasterGiQueryPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>  gPosRough;    // xyz = worldPos, w = roughness
[[vk::binding(1, 0)]] StructuredBuffer<float4>  gNormalValid; // xyz = normal,   w = valid (>0)
[[vk::binding(2, 0)]] StructuredBuffer<float4>  gDiffuseDepth;// xyz = kd,       w = linearDepth
[[vk::binding(3, 0)]] StructuredBuffer<float4>  gSpecular;    // xyz = ks,       w = unused
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gPackedInputs; // compacted: one row per valid low-res pixel
[[vk::binding(5, 0)]] RWStructuredBuffer<uint>  gLowSlot;      // low-res pixel -> row (CYNRC_INVALID_INDEX if invalid)
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>  gCompactCount; // [0] = rows written (reset to 0 by the host)

groupshared uint gsValidCount;
groupshared uint gsGroupBase;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainRasterGiQuery(uint3 dtid : SV_DispatchThreadID, uint groupIdx : SV_GroupIndex) {
    bool inside = dtid.x < pc.lowWidth && dtid.y < pc.lowHeight;

    // Center-aligned sample in the divisor x divisor full-res footprint
    uint halfOff = pc.resDivisor >> 1u;
    uint fx = min(dtid.x * pc.resDivisor + halfOff, pc.fullWidth - 1u);
    uint fy = min(dtid.y * pc.resDivisor + halfOff, pc.fullHeight - 1u);
    uint fullIdx = fy * pc.fullWidth + fx;
    uint lowIdx  = dtid.y * pc.lowWidth + dtid.x;

    bool valid = inside && gNormalValid[fullIdx].w > 0.0; // fx / fy are clamped: the read is in range

    // Compaction: only valid pixels reach the network. Slots are counted in shared memory and the
    // workgroup reserves its range with a single global atomic (no subgroup extension needed).
    if (groupIdx == 0u) {
        gsValidCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint localSlot = 0u;
    if (valid) {
        InterlockedAdd(gsValidCount, 1u, localSlot);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIdx == 0u) {
        uint base = 0u;
        if (gsValidCount > 0u) {
            InterlockedAdd(gCompactCount[0], gsValidCount, base);
        }
        gsGroupBase = base;
    }
    GroupMemoryBarrierWithGroupSync();
    uint slot = gsGroupBase + localSlot;

    if (!inside) {
        return;
    }
    gLowSlot[lowIdx] = valid ? slot : CYNRC_INVALID_INDEX;
    if (!valid) {
        return;
    }

    float4 nVal = gNormalValid[fullIdx];

    float4 posR = gPosRough[fullIdx];
    float4 kdD  = gDiffuseDepth[fullIdx];
    float4 ksP  = gSpecular[fullIdx];
    float3 wo   = cynrcSafeNormalize(pc.cameraPos - posR.xyz);

    cynrcWritePackedInput(
        posR.xyz, wo, nVal.xyz, posR.w, kdD.xyz, ksP.xyz,
        pc.space, gPackedInputs, slot);
}
