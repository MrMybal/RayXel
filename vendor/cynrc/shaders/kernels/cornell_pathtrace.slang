// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Analytical Dynamic Cornell Box Path Tracer (Vulkan Compute Slang):
//   - mainCornellReference: Multi-bounce Ground Truth (8+ bounces, total or indirect-only) & 1-bounce baseline
//   - mainCornellPathTraceNrc: Wavefront PT + CyNRC (cynrcAppendQuery + training suffixes via cynrc.slang)

module cornell_pathtrace;

import cynrc;
import cornell_common;

[[vk::push_constant]]
ConstantBuffer<CornellGpuParams> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4>         gHdrFb;
[[vk::binding(1, 0)]] RWStructuredBuffer<NrcQuery>       gQueries;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>           gQueryCount;
[[vk::binding(3, 0)]] RWStructuredBuffer<NrcTrainRecord> gTrainRecords;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>           gTrainRecordCount;
[[vk::binding(5, 0)]] RWStructuredBuffer<NrcTrainVertex> gTrainVertices;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>           gTrainVertexCount;

NrcTrainVertex makeTrainVertexGpu(CornellHit hit, float3 wo, float3 directRad, float3 bounceW, uint extraFlags) {
    NrcTrainVertex v;
    v.position = hit.position;
    v.roughness = hit.roughness;
    v.viewDir = wo;
    v.flags = CYNRC_VERTEX_FLAG_VALID | extraFlags;
    v.normal = hit.normal;
    v.pad0 = 0.0;
    v.diffuseAlbedo = hit.diffuseAlbedo;
    v.pad1 = 0.0;
    v.specularAlbedo = hit.specularAlbedo;
    v.pad2 = 0.0;
    v.directRadiance = directRad;
    v.pad3 = 0.0;
    v.bounceThroughput = bounceW;
    v.pad4 = 0.0;
    return v;
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainCornellReference(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.width || dtid.y >= pc.height) return;
    uint px = dtid.x;
    uint py = dtid.y;
    uint idx = py * pc.width + px;

    bool resetAccum = (pc.flags & 2u) != 0u;
    bool indirectOnly = (pc.flags & 4u) != 0u;
    bool centerPrimary = (pc.flags & 32u) != 0u;

    float3 sumRad = float3(0.0, 0.0, 0.0);
    for (uint s = 0u; s < pc.sppCount; ++s) {
        PcgRng rng = makePixelRng(px, py, pc.frameIndex, pc.sppOffset + s);
        float jx = centerPrimary ? 0.5 : rng.next01();
        float jy = centerPrimary ? 0.5 : rng.next01();
        float3 ro, rd;
        generateCameraRayGpu(px, py, pc.width, pc.height, jx, jy, ro, rd);

        float3 tp = float3(1.0, 1.0, 1.0);
        float3 rad = float3(0.0, 0.0, 0.0);

        for (uint bounce = 0u; bounce < pc.maxBounces; ++bounce) {
            CornellHit hit = intersectCornellGpu(ro, rd, pc, 1e-4, 1e20);
            if (!hit.hit) break;
            if (hit.isEmitter) {
                if (bounce == 0u && !indirectOnly) {
                    rad += tp * hit.emission;
                }
                break;
            }

            float3 wo = -rd;
            if (!indirectOnly || bounce >= 1u) {
                rad += tp * evalDirectNeeGpu(hit, wo, pc, rng);
            }

            if (bounce + 1u >= pc.maxBounces) break;

            float3 brdfW; float pdf;
            float3 wi = sampleBrdfGpu(hit, wo, rng, brdfW, pdf);
            if (max(brdfW.x, max(brdfW.y, brdfW.z)) <= 0.0) break;
            tp *= brdfW;

            if (bounce >= 2u) {
                float pSurv = clamp(max(tp.x, max(tp.y, tp.z)), 0.05, 0.95);
                if (rng.next01() > pSurv) break;
                tp /= pSurv;
            }

            ro = hit.position + hit.normal * 1e-3;
            rd = wi;
        }
        sumRad += rad;
    }

    float4 prev = resetAccum ? float4(0.0, 0.0, 0.0, 0.0) : gHdrFb[idx];
    gHdrFb[idx] = float4(prev.xyz + sumRad, prev.w + float(pc.sppCount));
}

// Longest training suffix the GPU Cornell tracer can store per ray (VkCornellRenderer refuses a
// session whose maxSuffixBounces is larger: kCornellGpuMaxSuffixBounces).
static const uint MAX_LOCAL_SUFFIX = 6u;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainCornellPathTraceNrc(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.width || dtid.y >= pc.height) return;
    uint px = dtid.x;
    uint py = dtid.y;
    uint idx = py * pc.width + px;

    bool runTraining = (pc.flags & 8u) != 0u;
    bool forceFirstBounce = (pc.flags & 16u) != 0u;
    bool resetAccum = (pc.flags & 2u) != 0u;

    uint stride = max(pc.trainPixelStride, 1u);
    uint frameOffset = (pc.frameIndex * 7u) % stride;
    bool isTrainPixel = runTraining && (((idx + frameOffset) % stride) == 0u);

    uint spp = max(pc.sppCount, 1u);
    float invSpp = 1.0 / float(spp);
    uint maxSuffix = min(pc.maxSuffixBounces, MAX_LOCAL_SUFFIX);

    float3 pixelDirect = float3(0.0, 0.0, 0.0);

    for (uint s = 0u; s < spp; ++s) {
        PcgRng rng = makePixelRng(px, py, pc.frameIndex, pc.sppOffset + s);
        float3 ro, rd;
        generateCameraRayGpu(px, py, pc.width, pc.height, rng.next01(), rng.next01(), ro, rd);

        float3 tp = float3(invSpp, invSpp, invSpp);
        float primaryA0 = 0.0;
        float spreadSqrt = 0.0;
        bool renderTerminated = false;

        bool inSuffix = false;
        bool trainDone = false; // terminal vertex recorded: the suffix is complete
        float trainSpreadSqrt = 0.0;
        uint suffixCount = 0u;
        bool hasBootstrap = false;
        NrcTrainVertex localVtx[MAX_LOCAL_SUFFIX];
        NrcTrainVertex terminalVtx;

        uint maxTotal = isTrainPixel ? (pc.maxRenderBounces + maxSuffix + 1u) : (pc.maxRenderBounces + 1u);
        CornellHit hit = intersectCornellGpu(ro, rd, pc, 1e-4, 1e20);

        for (uint bounce = 0u; bounce < maxTotal; ++bounce) {
            if (!hit.hit) break;
            if (hit.isEmitter) {
                if (bounce == 0u && !renderTerminated) {
                    pixelDirect += tp * hit.emission;
                }
                break;
            }

            float3 wo = -rd;
            float absCos = abs(dot(hit.normal, wo));
            if (bounce == 0u) {
                primaryA0 = cynrcComputePrimarySpread(hit.t, absCos);
            }

            bool shouldQuery = !renderTerminated && (bounce >= 1u) &&
                (forceFirstBounce ||
                 cynrcShouldTerminatePath(spreadSqrt, primaryA0, pc.spreadTerminationC) ||
                 bounce >= pc.maxRenderBounces);

            if (shouldQuery) {
                NrcQuery q;
                q.position = hit.position;
                q.roughness = hit.roughness;
                q.viewDir = wo;
                q.pixelIndex = idx;
                q.normal = hit.normal;
                q.flags = CYNRC_QUERY_FLAG_VALID;
                q.diffuseAlbedo = hit.diffuseAlbedo;
                q.pad0 = 0.0;
                q.specularAlbedo = hit.specularAlbedo;
                q.pad1 = 0.0;
                q.throughput = tp;
                q.pad2 = 0.0;
                (void)cynrcAppendQuery(q, gQueries, gQueryCount, pc.maxQueries);
                renderTerminated = true;

                if (!isTrainPixel || trainDone) break;
                if (!inSuffix) {
                    inSuffix = true;
                    trainSpreadSqrt = 0.0;
                }
            }

            float3 direct = evalDirectNeeGpu(hit, wo, pc, rng);
            if (!renderTerminated) {
                pixelDirect += tp * direct;
            }

            if (isTrainPixel && !inSuffix && !trainDone && bounce == 0u) {
                inSuffix = true;
                trainSpreadSqrt = 0.0;
            }

            float3 brdfW; float pdf;
            float3 wi = sampleBrdfGpu(hit, wo, rng, brdfW, pdf);

            if (inSuffix) {
                bool suffixFull = (suffixCount >= maxSuffix) ||
                    (suffixCount >= 2u && cynrcShouldTerminatePath(trainSpreadSqrt, primaryA0, pc.trainSpreadTerminationC));
                if (suffixFull) {
                    // Terminal vertex right after the last suffix vertex; the render path goes on if it
                    // has not queried the cache yet.
                    terminalVtx = makeTrainVertexGpu(hit, wo, direct, float3(0.0, 0.0, 0.0), CYNRC_VERTEX_FLAG_TERMINAL);
                    hasBootstrap = true;
                    inSuffix = false;
                    trainDone = true;
                    if (renderTerminated) break;
                } else {
                    localVtx[suffixCount] = makeTrainVertexGpu(hit, wo, direct, brdfW, 0u);
                    ++suffixCount;
                }
            }

            if (!renderTerminated) {
                tp *= brdfW;
            }
            if (max(brdfW.x, max(brdfW.y, brdfW.z)) <= 0.0) break; // no energy (Phong lobe below the surface)

            float3 nextOrig = hit.position + hit.normal * 1e-3;
            CornellHit nextHit = intersectCornellGpu(nextOrig, wi, pc, 1e-4, 1e20);
            if (!nextHit.hit) break;

            float nextCos = abs(dot(nextHit.normal, -wi));
            if (!renderTerminated) {
                spreadSqrt = cynrcUpdatePathSpread(spreadSqrt, nextHit.t, pdf, nextCos);
            }
            if (inSuffix) {
                trainSpreadSqrt = cynrcUpdatePathSpread(trainSpreadSqrt, nextHit.t, pdf, nextCos);
            }

            ro = nextOrig;
            rd = wi;
            hit = nextHit;
        }

        if (suffixCount > 0u) {
            uint totalReserve = suffixCount + (hasBootstrap ? 1u : 0u);
            uint vBase = cynrcReserveTrainVertices(totalReserve, gTrainVertexCount, pc.maxTrainVertices);
            if (vBase != CYNRC_INVALID_INDEX) {
                for (uint k = 0u; k < suffixCount; ++k) {
                    gTrainVertices[vBase + k] = localVtx[k];
                }
                uint termIdx = CYNRC_INVALID_INDEX;
                if (hasBootstrap) {
                    termIdx = vBase + suffixCount;
                    gTrainVertices[termIdx] = terminalVtx;
                }
                NrcTrainRecord rec;
                rec.vertexOffset = vBase;
                rec.vertexCount = suffixCount;
                rec.terminalVertex = termIdx;
                rec.flags = hasBootstrap ? CYNRC_RECORD_FLAG_HAS_BOOTSTRAP : 0u;
                (void)cynrcAppendTrainRecord(rec, gTrainRecords, gTrainRecordCount, pc.maxTrainRecords);
            }
        }
    }

    if (resetAccum) {
        gHdrFb[idx] = float4(pixelDirect, 1.0);
    } else {
        float4 prev = gHdrFb[idx];
        gHdrFb[idx] = float4(prev.xyz + pixelDirect, prev.w + 1.0);
    }
}
