// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module raster_gi_upsample;

import cynrc;

struct RasterGiUpsamplePC {
    NrcSpaceParams space; // 48 bytes
    uint  fullWidth;
    uint  fullHeight;
    uint  lowWidth;
    uint  lowHeight;

    uint  resDivisor;          // 1 = Full, 2 = Half, 4 = Quarter
    float bilateralDepthSigma; // Relative depth edge-stopping sigma (e.g. 0.05)
    float bilateralNormalPow;  // Normal similarity exponent (e.g. 32.0)
    uint  pad0;
}; // 80 bytes

[[vk::push_constant]]
ConstantBuffer<RasterGiUpsamplePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>   gNormalValid;  // xyz = normal, w = valid (>0)
[[vk::binding(1, 0)]] StructuredBuffer<float4>   gDiffuseDepth; // xyz = kd,     w = linearDepth
[[vk::binding(2, 0)]] StructuredBuffer<float4>   gSpecular;     // xyz = ks,     w = unused
[[vk::binding(3, 0)]] StructuredBuffer<float>    gLowDemodPred; // lowWidth * lowHeight * 3
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gIndirectOut;  // fullWidth * fullHeight
[[vk::binding(5, 0)]] StructuredBuffer<uint>     gLowSlot;      // low-res pixel -> prediction row (or invalid)

// Only keeps the division below defined: depths are compared by their ratio, whatever the unit of length.
static const float kMinDepth = 1e-20;

// Sanitized demodulated prediction of a low-res pixel; 0 for a pixel the query pass skipped.
float3 lowPrediction(uint lowIdx) {
    uint slot = gLowSlot[lowIdx];
    if (slot == CYNRC_INVALID_INDEX) {
        return float3(0.0, 0.0, 0.0);
    }
    uint pBase = slot * CYNRC_OUTPUT_DIM;
    float3 rawPred = float3(gLowDemodPred[pBase + 0u], gLowDemodPred[pBase + 1u], gLowDemodPred[pBase + 2u]);
    return cynrcSanitizeAndClamp(rawPred, pc.space.maxTrainRadiance);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainRasterGiUpsample(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.fullWidth || dtid.y >= pc.fullHeight) {
        return;
    }

    uint fullIdx = dtid.y * pc.fullWidth + dtid.x;
    float4 nVal = gNormalValid[fullIdx];
    if (nVal.w <= 0.0) {
        gIndirectOut[fullIdx] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 centerN = cynrcSafeNormalize(nVal.xyz);
    float4 kdDepth = gDiffuseDepth[fullIdx];
    float3 kd = kdDepth.xyz;
    float  centerDepth = max(kdDepth.w, kMinDepth);
    float3 ks = gSpecular[fullIdx].xyz;
    bool factorize = (pc.space.radiometryFlags & CYNRC_SPACE_FLAG_FACTORIZE) != 0u;

    float3 demodGi = float3(0.0, 0.0, 0.0);

    if (pc.resDivisor <= 1u) {
        demodGi = lowPrediction(fullIdx);
    } else {
        // Edge-aware joint bilateral upsample in DEMODULATED space (preserves 100% sharp full-res albedo textures!)
        float2 lowCoord = (float2(dtid.x, dtid.y) + float2(0.5, 0.5)) / float(pc.resDivisor) - float2(0.5, 0.5);
        float3 accum = float3(0.0, 0.0, 0.0);
        float  wSum  = 0.0;
        float  invSigma = 1.0 / max(pc.bilateralDepthSigma, 1e-4);
        uint   halfOff = pc.resDivisor >> 1u;

        // The valid tap that looks most like this pixel, for when the weights reject them all.
        uint  bestTap  = CYNRC_INVALID_INDEX;
        float bestCost = 0.0;

        // 3x3 low-res neighborhood around nearest tap for smooth, robust edge-stopping
        int nearX = int(round(lowCoord.x));
        int nearY = int(round(lowCoord.y));

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int lx = clamp(nearX + dx, 0, int(pc.lowWidth) - 1);
                int ly = clamp(nearY + dy, 0, int(pc.lowHeight) - 1);

                uint tapFx = min(uint(lx) * pc.resDivisor + halfOff, pc.fullWidth - 1u);
                uint tapFy = min(uint(ly) * pc.resDivisor + halfOff, pc.fullHeight - 1u);
                uint tapFullIdx = tapFy * pc.fullWidth + tapFx;

                float4 tapNVal = gNormalValid[tapFullIdx];
                if (tapNVal.w <= 0.0) {
                    continue;
                }

                float3 tapN = cynrcSafeNormalize(tapNVal.xyz);
                float  tapDepth = max(gDiffuseDepth[tapFullIdx].w, kMinDepth);

                // Spatial Gaussian weight relative to sub-texel lowCoord
                float2 dPos = float2(float(lx), float(ly)) - lowCoord;
                float wSpatial = exp(-0.5 * dot(dPos, dPos));

                // Depth edge-stopping weight (relative depth difference)
                float relDepthDiff = abs(tapDepth - centerDepth) / centerDepth;
                float wDepth = exp(-relDepthDiff * invSigma);

                // Normal edge-stopping weight
                float nDot = max(dot(centerN, tapN), 0.0);
                float wNormal = pow(nDot, pc.bilateralNormalPow);

                float w = wSpatial * wDepth * wNormal;
                uint  lowIdx = uint(ly) * pc.lowWidth + uint(lx);
                float3 tapVal = lowPrediction(lowIdx);

                // -log(w), with 1 - cos for -log(cos): still ordered where w underflows to 0
                float cost = 0.5 * dot(dPos, dPos) + relDepthDiff * invSigma
                           + pc.bilateralNormalPow * (1.0 - dot(centerN, tapN));
                if (bestTap == CYNRC_INVALID_INDEX || cost < bestCost) {
                    bestTap  = lowIdx;
                    bestCost = cost;
                }

                accum += tapVal * w;
                wSum += w;
            }
        }

        if (wSum > 1e-6) {
            demodGi = accum / wSum;
        } else if (bestTap != CYNRC_INVALID_INDEX) {
            demodGi = lowPrediction(bestTap);
        } // else no surface was queried around this pixel: 0
    }

    // Remodulate by full-resolution surface reflectance
    float3 finalGi = cynrcRemodulateRadiance(demodGi, kd, ks, pc.space.demodEpsilon, factorize);
    gIndirectOut[fullIdx] = float4(finalGi, 1.0);
}
