#include "RestirCommon.slang"

// =============================================================================
// Pass 0: Primary Ray G-Buffer (1 ray/pixel, writes GpuPrimarySurface + AOVs)
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirPrimaryGbuffer(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;

    uint pixelIdx = pix.y * p.width + pix.x;
    GpuCamera cam = *p.camera;

    // R2 subpixel jitter per frame
    float2 jitter = r2Jitter(p.frameIndex, pixelIdx);
    if (p.upscale != 0u) jitter = 0.5 + p.jitter;
    float2 uv = (float2(pix) + jitter) / float2(float(p.width), float(p.height));
    float4 albedo, normalDepth;
    float2 motion;
    GpuPrimarySurface ps = tracePrimary(cam, p.height, uv, pix, p.frameIndex, p.tlasIndex, p.meshes, p.instances, p.materials, p.lights,
                                        p.areaLightCount, p.environment, p.hasMotion, albedo, normalDepth, motion);
    p.curSurfaces[pixelIdx] = ps;
    gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix] = albedo;
    gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix] = normalDepth;
    gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix] = ps.emissionAndObjId;
    gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix] = float4(motion, 0.0, 0.0);
}

// =============================================================================
// Pass 1: ReSTIR DI Initial RIS Candidate Sampling (M = 8 candidates)
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiInitial(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;

    uint pixelIdx = pix.y * p.width + pix.x;
    GpuPrimarySurface surf = p.curSurfaces[pixelIdx];

    GpuReservoirDi r;
    r.samplePos = float3(0.0);
    r.lightIndex = 0u;
    r.weightSum = 0.0;
    r.W = 0.0;
    r.M = 0.0;
    r.flags = 0u;

    if (surf.posAndDepth.w <= 1e-4 || p.lightCount == 0u) {
        p.curDi[pixelIdx] = r;
        return;
    }

    RngState rng = RngState(pix, p.frameIndex * 19u + 1u, 0xD101u);
    GpuMaterial mat = primaryMaterial(p, surf, pix);
    uint candCount = min(max(p.lightCount * 2u, 4u), 8u);
    float chosenPHat = 0.0;

    for (uint c = 0u; c < candCount; ++c) {
        uint lIdx = min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
        GpuLight l = p.lights[lIdx];
        uint lType = asuint(l.posAndType.w);
        float3 sPos = l.posAndType.xyz;
        float invSourcePdf = float(p.lightCount);
        if (lType == kLightAreaRect) {
            float2 u = rng.nextFloat2();
            float w = max(l.tangentAndWidth.w, 1e-4);
            float h = max(l.bitangentAndHeight.w, 1e-4);
            sPos = l.posAndType.xyz
                 + l.tangentAndWidth.xyz * ((u.x - 0.5) * w)
                 + l.bitangentAndHeight.xyz * ((u.y - 0.5) * h);
            invSourcePdf *= (w * h);
        } else if (lType == kLightDirectional) {
            sPos = normalize(-l.dirAndRadius.xyz);
        }

        float3 wi, diffOut;
        float maxDist = 0.0, areaPdf;
        float pHat = luma3(evalDiTargetPdf(surf, mat, l, sPos, wi, maxDist, diffOut, areaPdf));
        // Balance heuristic with the BSDF candidate below.
        float wCand = pHat / (float(candCount) / invSourcePdf + areaPdf);
        r.weightSum += wCand;
        if (wCand > 0.0 && (rng.nextFloat() * r.weightSum) < wCand) {
            r.samplePos = sPos;
            r.lightIndex = lIdx;
            r.flags = 1u;
            chosenPHat = pHat;
        }
    }
    // Points picked on the lights almost never fall in a narrow lobe. One direction of the BSDF finds the
    // rectangles seen in glossy reflections.
    if (p.areaLightCount > 0u) {
        float3 N = surf.normalAndMatId.xyz, T, B;
        buildOrthonormalBasis(N, T, B);
        OpenPbrSlab slab = makePrimarySlab(surf, mat);
        BsdfSample bs = slab.sampleWithSide(normalize(-surf.posAndDepth.xyz), N, T, B, rng.nextFloat2(), rng.nextFloat(),
                                            (asuint(surf.geomNormalAndFlags.w) & 1u) != 0u);
        if (bs.pdf > 1e-7 && !bs.isDelta) {
            AreaLightHit hit = intersectAreaLights(p.lights, p.areaLightCount, surf.posAndDepth.xyz, bs.wi, 1e5);
            if (hit.hit) {
                GpuLight l = p.lights[hit.index];
                float3 sPos = surf.posAndDepth.xyz + bs.wi * hit.t;
                float3 wi, diffOut;
                float maxDist, areaPdf;
                float pHat = luma3(evalDiTargetPdf(surf, mat, l, sPos, wi, maxDist, diffOut, areaPdf));
                float area = max(l.tangentAndWidth.w, 1e-4) * max(l.bitangentAndHeight.w, 1e-4);
                float wCand = pHat / (float(candCount) / (float(p.lightCount) * area) + areaPdf);
                r.weightSum += wCand;
                if (wCand > 0.0 && (rng.nextFloat() * r.weightSum) < wCand) {
                    r.samplePos = sPos;
                    r.lightIndex = hit.index;
                    r.flags = 1u;
                    chosenPHat = pHat;
                }
            }
        }
    }

    if ((r.flags & 1u) != 0u && chosenPHat > 1e-8) {
        r.W = r.weightSum / chosenPHat;
        r.M = 1.0;
        // Initial visibility check so occluded reservoirs don't pollute neighbors
        float3 wi, diffOut;
        float maxDist = 0.0;
        GpuLight l = p.lights[r.lightIndex];
        evalDiTargetSplit(surf, mat, l, r.samplePos, wi, maxDist, diffOut);
        if (primaryVisibility(p, surf, l, wi, maxDist) <= 0.0) {
            r.W = 0.0;
            r.weightSum = 0.0;
        }
    } else {
        r.W = 0.0;
        r.M = 1.0;
    }

    p.curDi[pixelIdx] = r;
}

// =============================================================================
// Pass 2: ReSTIR DI Temporal + Spatial Reuse & Direct Shading
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiReuse(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;

    uint pixelIdx = pix.y * p.width + pix.x;
    GpuPrimarySurface surf = p.curSurfaces[pixelIdx];
    GpuReservoirDi cur = p.curDi[pixelIdx];

    if (surf.posAndDepth.w <= 1e-4 || p.lightCount == 0u) {
        p.outDi[pixelIdx] = cur;
        p.directDiffBuf[pixelIdx] = float4(0.0);
        p.directSpecBuf[pixelIdx] = float4(0.0);
        return;
    }

    RngState rng = RngState(pix, p.frameIndex * 23u + 7u, 0xD102u);
    GpuMaterial mat = primaryMaterial(p, surf, pix);

    GpuReservoirDi combined;
    combined.samplePos = cur.samplePos;
    combined.lightIndex = cur.lightIndex;
    combined.weightSum = 0.0;
    combined.W = 0.0;
    combined.M = 0.0;
    combined.flags = 0u;
    float selPHat = 0.0;
    float3 selTotal = float3(0.0), selDiffuse = float3(0.0), selWi = float3(0.0); // light of the kept sample
    float selDist = 0.0;
    ReuseSet set = {};
    set.add(pixelIdx, max(cur.M, 1.0));

    // Include current sample
    if ((cur.flags & 1u) != 0u && cur.W > 0.0) {
        float3 wi, d; float md;
        float3 f = evalDiTargetSplit(surf, mat, p.lights[cur.lightIndex], cur.samplePos, wi, md, d);
        float ph = luma3(f);
        float w = ph * cur.W * cur.M;
        combined.weightSum += w;
        combined.M += cur.M;
        if (w > 0.0) {
            combined.samplePos = cur.samplePos;
            combined.lightIndex = cur.lightIndex;
            combined.flags = 1u;
            selPHat = ph;
            selTotal = f; selDiffuse = d; selWi = wi; selDist = md;
        }
    } else {
        combined.M += max(cur.M, 1.0);
    }

    // Temporal reuse
    if (p.historyValid != 0u) {
        float2 curUv = (float2(pix) + 0.5) / float2(float(p.width), float(p.height));
        float2 mvUv = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy;
        float2 prevUv = curUv + mvUv;
        if (prevUv.x >= 0.0 && prevUv.x < 1.0 && prevUv.y >= 0.0 && prevUv.y < 1.0) {
            uint2 pPix = uint2(prevUv * float2(float(p.width), float(p.height)));
            uint prevIdx = pPix.y * p.width + pPix.x;
            if (surfacesCompatible(surf, p.prevSurfaces[prevIdx])) {
                GpuReservoirDi prev = p.prevDi[prevIdx];
                prev.samplePos += p.hasMotion != 0u ? p.camera.prevCameraDelta.xyz : float3(0.0);
                float prevM = min(prev.M, kDiMCap);
                set.temporal = set.count;
                set.add(prevIdx, prevM);
                if ((prev.flags & 1u) != 0u && prev.W > 0.0 && prev.lightIndex < p.lightCount) {
                    float3 wi, d; float md;
                    float3 f = evalDiTargetSplit(surf, mat, p.lights[prev.lightIndex], prev.samplePos, wi, md, d);
                    float ph = luma3(f);
                    float w = ph * prev.W * prevM;
                    combined.weightSum += w;
                    combined.M += prevM;
                    if (w > 0.0 && (rng.nextFloat() * combined.weightSum) < w) {
                        combined.samplePos = prev.samplePos;
                        combined.lightIndex = prev.lightIndex;
                        combined.flags = 1u;
                        set.chosen = set.temporal;
                        selPHat = ph;
                        selTotal = f; selDiffuse = d; selWi = wi; selDist = md;
                    }
                } else {
                    combined.M += prevM;
                }
            }
        }
    }

    // 4-neighbor spatial reuse (radius 24 px)
    for (uint s = 0u; s < 4u; ++s) {
        float ang = rng.nextFloat() * kTwoPi;
        float rad = sqrt(rng.nextFloat()) * 24.0;
        int2 npix = int2(pix) + int2(int(cos(ang) * rad), int(sin(ang) * rad));
        if (npix.x < 0 || npix.y < 0 || npix.x >= int(p.width) || npix.y >= int(p.height)) continue;
        uint nIdx = uint(npix.y) * p.width + uint(npix.x);
        if (nIdx == pixelIdx || !surfacesCompatible(surf, p.curSurfaces[nIdx])) continue;
        GpuReservoirDi nr = p.curDi[nIdx];
        set.add(nIdx, nr.M);
        if ((nr.flags & 1u) != 0u && nr.W > 0.0 && nr.lightIndex < p.lightCount) {
            float3 wi, d; float md;
            float3 f = evalDiTargetSplit(surf, mat, p.lights[nr.lightIndex], nr.samplePos, wi, md, d);
            float ph = luma3(f);
            float w = ph * nr.W * nr.M;
            combined.weightSum += w;
            combined.M += nr.M;
            if (w > 0.0 && (rng.nextFloat() * combined.weightSum) < w) {
                combined.samplePos = nr.samplePos;
                combined.lightIndex = nr.lightIndex;
                combined.flags = 1u;
                set.chosen = set.count - 1u;
                selPHat = ph;
                selTotal = f; selDiffuse = d; selWi = wi; selDist = md;
            }
        } else {
            combined.M += nr.M;
        }
    }

    float3 directDiff = float3(0.0);
    float3 directSpec = float3(0.0);
    if ((combined.flags & 1u) != 0u && selPHat > 1e-8 && combined.M > 0.0) {
        GpuLight light = p.lights[combined.lightIndex];
        bool directional = asuint(light.posAndType.w) == kLightDirectional;
        float total = 0.0, source = 0.0;
        for (uint i = 0u; i < set.count; ++i) {
            float3 pos, wj, LiG;
            float dist;
            float ph = reuseDensity(p, set, i, surf, directional ? -light.dirAndRadius.xyz : combined.samplePos, directional, pos);
            ph = evalLightFromPoint(light, pos, combined.samplePos, wj, dist, LiG) ? ph * luma3(LiG) : 0.0;
            total += ph * set.M[i];
            if (i == set.chosen) source = ph;
        }
        combined.W = combined.weightSum * source / max(total * selPHat, 1e-20);
        combined.M = min(combined.M, kDiMCap);

        float vis = primaryVisibility(p, surf, light, selWi, selDist);
        if (vis > 0.0) {
            directDiff = selDiffuse * (combined.W * vis);
            directSpec = max(selTotal - selDiffuse, float3(0.0)) * (combined.W * vis);
        } else {
            combined.W = 0.0;
        }
    } else {
        combined.W = 0.0;
        combined.M = min(combined.M, kDiMCap);
    }

    p.outDi[pixelIdx] = combined;
    p.directDiffBuf[pixelIdx] = float4(directDiff, 1.0);
    p.directSpecBuf[pixelIdx] = float4(directSpec, 1.0);
}

// =============================================================================
// Pass 3: ReSTIR GI Initial 1-Bounce Indirect Sample Generation
// =============================================================================
// A sample of reflected light aimed at the bright parts of an HDRI, with its share of the initial weight.
struct AimedSky {
    float3 dir;
    float3 radiance;
    float target, weight;
};

AimedSky aimAtSky(RestirParams* p, GpuPrimarySurface surf, OpenPbrSlab slab, float3 V, float3 N, float3 T, float3 B,
                  bool frontFace, inout RngState rng) {
    AimedSky a = {};
    LightSample ls = sampleSky(*p.environment, surf.posAndDepth.xyz, rng.nextFloat2(), rng.nextFloat2(), 1e5);
    float NdotL = dot(N, ls.wi);
    if (!ls.valid || NdotL <= 1e-5) return a;
    BsdfEval ev = slab.evalWithSide(V, ls.wi, N, T, B, frontFace);
    a.dir = ls.wi;
    a.radiance = ls.radiance * ls.pdf;
    a.target = luma3(ev.f * NdotL * a.radiance);
    if (a.target <= 1e-8) return a;
    bool crossed;
    if (skyVisibility(p, surf.posAndDepth.xyz, surf.geomNormalAndFlags.xyz, ls.wi, crossed) <= 0.0) return a;
    // Balance heuristic with the BSDF sample, which stops at the sheets: only this one sees the sky behind them.
    a.weight = a.target / (ls.pdf + (crossed ? 0.0 : ev.pdf));
    return a;
}

// Keeps one of the two samples of an HDRI, or the BSDF sample as it is for any other scene.
void storeInitialGi(RestirParams* p, uint pixelIdx, GpuPrimarySurface surf, GpuMaterial mat, GpuReservoirGi r,
                    float bsdfPdf, AimedSky aimed, float u) {
    if (kSkySampling) {
        float target = 0.0, weight = 0.0;
        if ((r.flags & 1u) != 0u) {
            float3 wi, diffuse;
            float dist;
            target = luma3(evalGiSampleSplit(surf, mat, r, wi, dist, diffuse));
            bool sky = dot(r.sampleNormal, r.sampleNormal) < 1e-6;
            weight = target / (bsdfPdf + (sky ? skyPdf(*p.environment, wi, surf.posAndDepth.xyz) : 0.0));
        }
        float sum = weight + aimed.weight;
        if (u * sum < aimed.weight) {
            r.samplePos = aimed.dir;
            r.sampleNormal = float3(0.0); // sky marker
            r.sampleRad = aimed.radiance;
            r.flags |= 1u;
            target = aimed.target;
        }
        r.W = sum > 0.0 ? sum / target : 0.0;
    }
    p.curGi[pixelIdx] = r;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirGiInitial(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;

    uint pixelIdx = pix.y * p.width + pix.x;
    GpuPrimarySurface surf = p.curSurfaces[pixelIdx];

    GpuReservoirGi r;
    r.samplePos = float3(0.0);
    r.W = 0.0;
    r.sampleNormal = float3(0.0);
    r.M = 1.0;
    r.sampleRad = float3(0.0);
    r.weightSum = 0.0;
    r.directDelta = float3(0.0);
    r.flags = 0u;

    if (surf.posAndDepth.w <= 1e-4 || p.maxBounces < 2u) {
        p.curGi[pixelIdx] = r;
        return;
    }

    RngState rng = RngState(pix, p.frameIndex * 31u + 13u, 0x6101u);
    GpuMaterial mat = primaryMaterial(p, surf, pix);
    float3 N = surf.normalAndMatId.xyz;
    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    float3 V = normalize(-surf.posAndDepth.xyz);
    bool frontFace = (asuint(surf.geomNormalAndFlags.w) & 1u) != 0u;

    OpenPbrSlab slab = makePrimarySlab(surf, mat);
    BsdfSample bs = slab.sampleWithSide(V, N, T, B, rng.nextFloat2(), rng.nextFloat(), frontFace);
    AimedSky aimed = {};
    float pick = 0.0;
    if (kSkySampling) {
        aimed = aimAtSky(p, surf, slab, V, N, T, B, frontFace, rng);
        pick = rng.nextFloat();
    }
    if (bs.pdf <= 1e-7 || !all(isfinite(bs.weight))) {
        storeInitialGi(p, pixelIdx, surf, mat, r, bs.pdf, aimed, pick);
        return;
    }

    float3 geomN = surf.geomNormalAndFlags.xyz;
    float3 ro = offsetRayOrigin(surf.posAndDepth.xyz, geomN, bs.isTransmission ? -1.0 : 1.0);
    float3 rd = normalize(bs.wi);

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];

    // Handle delta/transmissive paths up to 4 bounces directly into directDelta
    if (bs.isDelta || bs.isTransmission) {
        float3 throughput = bs.weight;
        float3 acc = float3(0.0);
        bool prevDelta = bs.isDelta;
        // Sheets crossed without bending use none of the bounces and do not change what the path may see.
        bool sheet = (mat.surfaceFlags & 8u) != 0u && bs.isTransmission;
        uint straight = sheet ? 1u : 0u;
        for (uint b = 0u; b + 1u < p.maxBounces + min(straight, p.straightSheets); ++b) {
            RayDesc ray;
            ray.Origin = ro; ray.Direction = rd; ray.TMin = 1e-4; ray.TMax = p.camera.forwardAndFar.w;
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, p.camera.originAndNear.xyz));
            while (q.Proceed()) {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                    acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                                    q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) q.CommitNonOpaqueTriangleHit();
            }
            float tHit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() : p.camera.forwardAndFar.w;
            AreaLightHit alh = intersectAreaLights(p.lights, p.areaLightCount, ro, rd, tHit, true, b >= max(straight, 1u), b < straight);
            if (alh.hit) {
                if (prevDelta) acc += throughput * alh.radiance;
                break;
            }
            if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
                acc += throughput * evalEnvironment(*p.environment, rd, b < straight, ro);
                break;
            }
            uint instIdx = q.CommittedInstanceID();
            uint primIdx = q.CommittedPrimitiveIndex();
            float2 b2 = q.CommittedTriangleBarycentrics();
            bool ff = q.CommittedTriangleFrontFace();
            GpuInstance inst = p.instances[instIdx];
            GpuMesh mesh = p.meshes[inst.meshIndex];
            GpuVertex v0 = mesh.vertices[mesh.indices[primIdx * 3u + 0u]];
            GpuVertex v1 = mesh.vertices[mesh.indices[primIdx * 3u + 1u]];
            GpuVertex v2 = mesh.vertices[mesh.indices[primIdx * 3u + 2u]];
            float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
            float3 pos1 = cameraPoint(inst.modelMatrix, v0.position * bary.x + v1.position * bary.y + v2.position * bary.z, p.camera.originAndNear.xyz);
            float3 n1 = transformNormalInvTranspose(inst.invModelMatrix, v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z);
            if (dot(n1, -rd) < 0.0) n1 = -n1;
            float3 g1 = transformNormalInvTranspose(inst.invModelMatrix, cross(v1.position - v0.position, v2.position - v0.position));
            if (dot(g1, -rd) < 0.0) g1 = -g1;
            float3 t1, b1; buildOrthonormalBasis(n1, t1, b1);
            uint m1Idx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
            OpenPbrSlab s1 = secondarySlab(p.materials[m1Idx], inst, v0, v1, v2, bary, -rd, n1, t1, b1);
            throughput *= mediumTransmission(s1, ff, q.CommittedRayT());
            acc += throughput * (s1.emission() + secondaryDirect(p, s1, pos1, g1, n1, t1, b1, -rd, ff, rng));
            BsdfSample bs1 = s1.sampleWithSide(-rd, n1, t1, b1, rng.nextFloat2(), rng.nextFloat(), ff);
            if (bs1.pdf <= 1e-7) break;
            if ((s1.mat.surfaceFlags & 8u) != 0u && bs1.isTransmission) {
                ++straight;
            } else {
                prevDelta = bs1.isDelta;
            }
            throughput *= bs1.weight;
            ro = offsetRayOrigin(pos1, g1, bs1.isTransmission ? -1.0 : 1.0);
            rd = normalize(bs1.wi);
        }
        r.directDelta = acc;
        r.flags = 2u; // delta
        storeInitialGi(p, pixelIdx, surf, mat, r, bs.pdf, aimed, pick);
        return;
    }

    // Standard non-delta bounce-1 indirect sample for ReSTIR GI reuse
    RayDesc ray;
    ray.Origin = ro; ray.Direction = rd; ray.TMin = 1e-4; ray.TMax = p.camera.forwardAndFar.w;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, p.camera.originAndNear.xyz));
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                            q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) q.CommitNonOpaqueTriangleHit();
    }

    float tHit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() : p.camera.forwardAndFar.w;
    AreaLightHit alh = intersectAreaLights(p.lights, p.areaLightCount, ro, rd, tHit, true);
    if (alh.hit) {
        // Already sampled via ReSTIR DI; skip to prevent double counting
        storeInitialGi(p, pixelIdx, surf, mat, r, bs.pdf, aimed, pick);
        return;
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        r.samplePos = rd;
        r.sampleNormal = float3(0.0); // sky marker
        r.sampleRad = evalEnvironment(*p.environment, rd, false, ro);
        r.W = 1.0 / max(bs.pdf, 1e-6);
        r.flags = 1u;
        storeInitialGi(p, pixelIdx, surf, mat, r, bs.pdf, aimed, pick);
        return;
    }

    uint instIdx = q.CommittedInstanceID();
    uint primIdx = q.CommittedPrimitiveIndex();
    float2 b2 = q.CommittedTriangleBarycentrics();
    bool ff = q.CommittedTriangleFrontFace();
    GpuInstance inst = p.instances[instIdx];
    GpuMesh mesh = p.meshes[inst.meshIndex];
    GpuVertex v0 = mesh.vertices[mesh.indices[primIdx * 3u + 0u]];
    GpuVertex v1 = mesh.vertices[mesh.indices[primIdx * 3u + 1u]];
    GpuVertex v2 = mesh.vertices[mesh.indices[primIdx * 3u + 2u]];
    float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
    float3 pos1 = cameraPoint(inst.modelMatrix, v0.position * bary.x + v1.position * bary.y + v2.position * bary.z, p.camera.originAndNear.xyz);
    float3 n1 = transformNormalInvTranspose(inst.invModelMatrix, v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z);
    if (dot(n1, -rd) < 0.0) n1 = -n1;
    float3 g1 = transformNormalInvTranspose(inst.invModelMatrix, cross(v1.position - v0.position, v2.position - v0.position));
    if (dot(g1, -rd) < 0.0) g1 = -g1;
    float3 t1, b1; buildOrthonormalBasis(n1, t1, b1);
    uint m1Idx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
    OpenPbrSlab s1 = secondarySlab(p.materials[m1Idx], inst, v0, v1, v2, bary, -rd, n1, t1, b1);

    float3 Lo = s1.emission() + secondaryDirect(p, s1, pos1, g1, n1, t1, b1, -rd, ff, rng);

    r.samplePos = pos1;
    r.sampleNormal = n1;
    r.sampleRad = Lo;
    r.W = 1.0 / max(bs.pdf, 1e-6);
    r.flags = 1u;
    storeInitialGi(p, pixelIdx, surf, mat, r, bs.pdf, aimed, pick);
}

// =============================================================================
// Pass 4: ReSTIR GI Temporal + Spatial Reuse & Final Combine -> AOV Textures
// =============================================================================
// Solid angle a sample point covers from b, relative to a. Zero when the point is not worth reconnecting.
float reconnectJacobian(GpuReservoirGi g, float3 a, float3 b) {
    if (dot(g.sampleNormal, g.sampleNormal) < 1e-6) return 1.0; // the sky is a direction
    float3 va = g.samplePos - a, vb = g.samplePos - b;
    float a2 = max(dot(va, va), 1e-6), b2 = max(dot(vb, vb), 1e-6);
    float cosA = dot(g.sampleNormal, -va * rsqrt(a2)), cosB = dot(g.sampleNormal, -vb * rsqrt(b2));
    if (cosA <= 1e-4 || cosB <= 1e-4) return 0.0;
    float j = (cosB / cosA) * (a2 / b2);
    return j < 1.0 / kMaxJacobian || j > kMaxJacobian ? 0.0 : j;
}

float3 evalGiSampleSplit(GpuPrimarySurface surf, GpuMaterial mat, GpuReservoirGi g,
                         out float3 wi, out float maxDist, out float3 diffOut) {
    diffOut = float3(0.0);
    wi = surf.normalAndMatId.xyz;
    maxDist = 0.0;
    if ((g.flags & 1u) == 0u) return float3(0.0);

    bool isSky = dot(g.sampleNormal, g.sampleNormal) < 1e-6;
    if (isSky) {
        wi = normalize(g.samplePos);
        maxDist = 1e5;
    } else {
        float3 toS = g.samplePos - surf.posAndDepth.xyz;
        float d2 = dot(toS, toS);
        if (d2 < 1e-6) return float3(0.0);
        float d = sqrt(d2);
        wi = toS / d;
        maxDist = segmentLength(surf.posAndDepth.xyz, d);
        if (dot(g.sampleNormal, -wi) <= 0.0) return float3(0.0);
    }

    float3 N = surf.normalAndMatId.xyz;
    float NdotL = dot(N, wi);
    if (NdotL <= 1e-5) return float3(0.0);
    float3 T, B; buildOrthonormalBasis(N, T, B);
    float3 V = normalize(-surf.posAndDepth.xyz);
    bool ff = (asuint(surf.geomNormalAndFlags.w) & 1u) != 0u;
    OpenPbrSlab slab = makePrimarySlab(surf, mat);
    BsdfEval ev = slab.evalWithSide(V, wi, N, T, B, ff);
    diffOut = ev.fDiffuse * NdotL * g.sampleRad;
    return ev.f * NdotL * g.sampleRad;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirGiReuse(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;

    uint pixelIdx = pix.y * p.width + pix.x;
    GpuPrimarySurface surf = p.curSurfaces[pixelIdx];
    GpuReservoirGi cur = p.curGi[pixelIdx];

    if (surf.posAndDepth.w <= 1e-4) {
        float3 bg = surf.emissionAndObjId.rgb;
        storeProduction(p.production, pix, 1.0, surf, float3(0.0), float3(0.0), float3(0.0), float3(0.0));
        p.outGi[pixelIdx] = cur;
        gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix] = float4(bg, 1.0);
        gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix] = float4(0.0, 0.0, 0.0, 1.0);
        gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix] = float4(0.0, 0.0, 0.0, 0.0);
        gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix] = float4(luma3(bg), 0.0, 1.0, 0.0);
        return;
    }

    RngState rng = RngState(pix, p.frameIndex * 37u + 19u, 0x6102u);
    GpuMaterial mat = primaryMaterial(p, surf, pix);

    float3 directDiff = p.directDiffBuf[pixelIdx].rgb;
    float3 directSpec = p.directSpecBuf[pixelIdx].rgb;
    float3 indDiff = float3(0.0);
    float3 indSpec = float3(0.0);
    float hitDist = 0.0;

    // A path that went through the surface is a sample of the reflected light too: an empty one. It counts
    // in the reuse below, and what it saw behind the surface is added at the end.
    GpuReservoirGi comb;
    comb.samplePos = cur.samplePos;
    comb.sampleNormal = cur.sampleNormal;
    comb.sampleRad = cur.sampleRad;
    comb.W = 0.0;
    comb.M = 0.0;
    comb.weightSum = 0.0;
    comb.directDelta = float3(0.0);
    comb.flags = 0u;
    float selPHat = 0.0;
    float3 selTotal = float3(0.0), selDiffuse = float3(0.0), selWi = float3(0.0); // light of the kept sample
    float selDist = 0.0;
    ReuseSet set = {};
    set.add(pixelIdx, 1.0);

    if ((cur.flags & 1u) != 0u && cur.W > 0.0) {
        float3 wi, d; float md;
        float3 f = evalGiSampleSplit(surf, mat, cur, wi, md, d);
        float ph = luma3(f);
        float w = ph * cur.W * cur.M;
        comb.weightSum += w;
        comb.M += cur.M;
        if (w > 0.0) {
            comb.samplePos = cur.samplePos;
            comb.sampleNormal = cur.sampleNormal;
            comb.sampleRad = cur.sampleRad;
            comb.flags = 1u;
            selPHat = ph;
            selTotal = f; selDiffuse = d; selWi = wi; selDist = md;
        }
    } else {
        comb.M += 1.0;
    }

    // Temporal reuse
    if (p.historyValid != 0u) {
        float2 curUv = (float2(pix) + 0.5) / float2(float(p.width), float(p.height));
        float2 mvUv = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy;
        float2 prevUv = curUv + mvUv;
        if (prevUv.x >= 0.0 && prevUv.x < 1.0 && prevUv.y >= 0.0 && prevUv.y < 1.0) {
            uint2 pPix = uint2(prevUv * float2(float(p.width), float(p.height)));
            uint prevIdx = pPix.y * p.width + pPix.x;
            if (surfacesCompatible(surf, p.prevSurfaces[prevIdx])) {
                GpuReservoirGi prev = p.prevGi[prevIdx];
                if (p.hasMotion != 0u && dot(prev.sampleNormal, prev.sampleNormal) > 1e-6)
                    prev.samplePos += p.camera.prevCameraDelta.xyz;
                float prevM = min(prev.M, kGiMCap);
                set.temporal = set.count;
                set.add(prevIdx, prevM);
                if ((prev.flags & 1u) != 0u && prev.W > 0.0) {
                    float3 wi, d; float md;
                    float3 f = evalGiSampleSplit(surf, mat, prev, wi, md, d);
                    float ph = luma3(f);
                    float w = ph * prev.W * prevM;
                    comb.weightSum += w;
                    comb.M += prevM;
                    if (w > 0.0 && (rng.nextFloat() * comb.weightSum) < w) {
                        comb.samplePos = prev.samplePos;
                        comb.sampleNormal = prev.sampleNormal;
                        comb.sampleRad = prev.sampleRad;
                        comb.flags = 1u;
                        set.chosen = set.temporal;
                        selPHat = ph;
                        selTotal = f; selDiffuse = d; selWi = wi; selDist = md;
                    }
                } else {
                    comb.M += prevM;
                }
            }
        }
    }

    // 4-neighbor spatial reuse with reconnection Jacobian |J|
    for (uint s = 0u; s < 4u; ++s) {
        float ang = rng.nextFloat() * kTwoPi;
        float rad = sqrt(rng.nextFloat()) * 20.0;
        int2 npix = int2(pix) + int2(int(cos(ang) * rad), int(sin(ang) * rad));
        if (npix.x < 0 || npix.y < 0 || npix.x >= int(p.width) || npix.y >= int(p.height)) continue;
        uint nIdx = uint(npix.y) * p.width + uint(npix.x);
        if (nIdx == pixelIdx || !surfacesCompatible(surf, p.curSurfaces[nIdx])) continue;
        GpuReservoirGi nr = p.curGi[nIdx];
        set.add(nIdx, nr.M);
        if ((nr.flags & 1u) != 0u && nr.W > 0.0) {
            float jac = reconnectJacobian(nr, p.curSurfaces[nIdx].posAndDepth.xyz, surf.posAndDepth.xyz);
            float3 wi, d; float md;
            float3 f = evalGiSampleSplit(surf, mat, nr, wi, md, d);
            float ph = luma3(f);
            float w = ph * nr.W * nr.M * jac;
            comb.weightSum += w;
            comb.M += nr.M;
            if (w > 0.0 && (rng.nextFloat() * comb.weightSum) < w) {
                comb.samplePos = nr.samplePos;
                comb.sampleNormal = nr.sampleNormal;
                comb.sampleRad = nr.sampleRad;
                comb.flags = 1u;
                set.chosen = set.count - 1u;
                selPHat = ph;
                selTotal = f; selDiffuse = d; selWi = wi; selDist = md;
            }
        } else {
            comb.M += nr.M;
        }
    }

    if ((comb.flags & 1u) != 0u && selPHat > 1e-8 && comb.M > 0.0) {
        bool sky = dot(comb.sampleNormal, comb.sampleNormal) < 1e-6;
        float total = 0.0, source = 0.0;
        for (uint i = 0u; i < set.count; ++i) {
            float3 pos;
            float ph = reuseDensity(p, set, i, surf, comb.samplePos, sky, pos);
            // The history keeps its sample as is, whatever the surface moved.
            if (i != 0u && i != set.temporal) ph *= reconnectJacobian(comb, surf.posAndDepth.xyz, pos);
            total += ph * set.M[i];
            if (i == set.chosen) source = ph;
        }
        comb.W = comb.weightSum * source / max(total * selPHat, 1e-20);
        comb.M = min(comb.M, kGiMCap);
        bool crossed;
        float vis = kSkySampling && sky ? skyVisibility(p, surf.posAndDepth.xyz, surf.geomNormalAndFlags.xyz, selWi, crossed)
                        : segmentTransmission(p, offsetRayOrigin(surf.posAndDepth.xyz, surf.geomNormalAndFlags.xyz, 1.0), selWi, selDist);
        if (vis > 0.0) {
            indDiff = selDiffuse * (comb.W * vis);
            indSpec = max(selTotal - selDiffuse, float3(0.0)) * (comb.W * vis);
            hitDist = selDist;
        } else {
            comb.W = 0.0;
        }
    } else {
        comb.W = 0.0;
        comb.M = min(comb.M, kGiMCap);
    }
    p.outGi[pixelIdx] = comb;
    indSpec += cur.directDelta;

    resolveLighting(p, pix, surf, directDiff, directSpec, indDiff, indSpec, hitDist);
}
