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
    const float g = 1.32471795724474602596;
    float2 shift = float2(
        float(pcgHash(pixelIdx) >> 8u) * (1.0 / 16777216.0),
        float(pcgHash(pixelIdx ^ 0x68BC21EBu) >> 8u) * (1.0 / 16777216.0));
    float2 jitter = frac(shift + float2(1.0 / g, 1.0 / (g * g)) * float(p.frameIndex + 1u));
    if (p.upscale != 0u) jitter = 0.5 + p.jitter;
    float2 uv = (float2(pix) + jitter) / float2(float(p.width), float(p.height));
    float4 albedo, normalDepth;
    float2 motion;
    GpuPrimarySurface ps = tracePrimary(cam, uv, pix, p.frameIndex, p.tlasIndex, p.meshes, p.instances, p.materials, p.lights,
                                        p.lightCount, p.environment, p.hasMotion, albedo, normalDepth, motion);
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
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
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
        float maxDist = 0.0;
        float3 f = evalDiTargetSplit(surf, mat, l, sPos, wi, maxDist, diffOut);
        float pHat = luma3(f);
        float wCand = pHat * invSourcePdf;
        r.weightSum += wCand;
        r.M += 1.0;
        if (wCand > 0.0 && (rng.nextFloat() * r.weightSum) < wCand) {
            r.samplePos = sPos;
            r.lightIndex = lIdx;
            r.flags = 1u;
            chosenPHat = pHat;
        }
    }

    if ((r.flags & 1u) != 0u && chosenPHat > 1e-8) {
        r.W = r.weightSum / (r.M * chosenPHat);
        r.M = 1.0;
        // Initial visibility check so occluded reservoirs don't pollute neighbors
        float3 wi, diffOut;
        float maxDist = 0.0;
        GpuLight l = p.lights[r.lightIndex];
        evalDiTargetSplit(surf, mat, l, r.samplePos, wi, maxDist, diffOut);
        float3 geomN = surf.geomNormalAndFlags.xyz;
        float side = (dot(wi, geomN) >= 0.0) ? 1.0 : -1.0;
        if (!traceVisibility(p, offsetRayOrigin(surf.posAndDepth.xyz, geomN, side), wi, maxDist)) {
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
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];

    GpuReservoirDi combined;
    combined.samplePos = cur.samplePos;
    combined.lightIndex = cur.lightIndex;
    combined.weightSum = 0.0;
    combined.W = 0.0;
    combined.M = 0.0;
    combined.flags = 0u;
    float selPHat = 0.0;

    // Include current sample
    if ((cur.flags & 1u) != 0u && cur.W > 0.0) {
        float3 wi, d; float md;
        float ph = luma3(evalDiTargetSplit(surf, mat, p.lights[cur.lightIndex], cur.samplePos, wi, md, d));
        float w = ph * cur.W * cur.M;
        combined.weightSum += w;
        combined.M += cur.M;
        if (w > 0.0) {
            combined.samplePos = cur.samplePos;
            combined.lightIndex = cur.lightIndex;
            combined.flags = 1u;
            selPHat = ph;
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
                if ((prev.flags & 1u) != 0u && prev.W > 0.0 && prev.lightIndex < p.lightCount) {
                    float3 wi, d; float md;
                    float ph = luma3(evalDiTargetSplit(surf, mat, p.lights[prev.lightIndex], prev.samplePos, wi, md, d));
                    float w = ph * prev.W * prevM;
                    combined.weightSum += w;
                    combined.M += prevM;
                    if (w > 0.0 && (rng.nextFloat() * combined.weightSum) < w) {
                        combined.samplePos = prev.samplePos;
                        combined.lightIndex = prev.lightIndex;
                        combined.flags = 1u;
                        selPHat = ph;
                    }
                } else {
                    combined.M += prevM;
                }
            }
        }
    }

    // 4-neighbor spatial reuse (radius 24 px)
    bool reusedSpatial = false;
    for (uint s = 0u; s < 4u; ++s) {
        float ang = rng.nextFloat() * kTwoPi;
        float rad = sqrt(rng.nextFloat()) * 24.0;
        int2 npix = int2(pix) + int2(int(cos(ang) * rad), int(sin(ang) * rad));
        if (npix.x < 0 || npix.y < 0 || npix.x >= int(p.width) || npix.y >= int(p.height)) continue;
        uint nIdx = uint(npix.y) * p.width + uint(npix.x);
        if (nIdx == pixelIdx || !surfacesCompatible(surf, p.curSurfaces[nIdx])) continue;
        GpuReservoirDi nr = p.curDi[nIdx];
        if ((nr.flags & 1u) != 0u && nr.W > 0.0 && nr.lightIndex < p.lightCount) {
            float3 wi, d; float md;
            float ph = luma3(evalDiTargetSplit(surf, mat, p.lights[nr.lightIndex], nr.samplePos, wi, md, d));
            float w = ph * nr.W * nr.M;
            combined.weightSum += w;
            combined.M += nr.M;
            if (w > 0.0 && (rng.nextFloat() * combined.weightSum) < w) {
                combined.samplePos = nr.samplePos;
                combined.lightIndex = nr.lightIndex;
                combined.flags = 1u;
                selPHat = ph;
                reusedSpatial = true;
            }
        } else {
            combined.M += nr.M;
        }
    }

    float3 directDiff = float3(0.0);
    float3 directSpec = float3(0.0);
    if ((combined.flags & 1u) != 0u && selPHat > 1e-8 && combined.M > 0.0) {
        combined.W = combined.weightSum / (combined.M * selPHat);
        combined.M = min(combined.M, kDiMCap);

        float3 wi, diffOut;
        float maxDist = 0.0;
        float3 totOut = evalDiTargetSplit(surf, mat, p.lights[combined.lightIndex], combined.samplePos, wi, maxDist, diffOut);
        bool vis = true;
        if (reusedSpatial || p.historyValid != 0u) {
            float3 geomN = surf.geomNormalAndFlags.xyz;
            float side = (dot(wi, geomN) >= 0.0) ? 1.0 : -1.0;
            vis = traceVisibility(p, offsetRayOrigin(surf.posAndDepth.xyz, geomN, side), wi, maxDist);
        }
        if (vis) {
            directDiff = diffOut * combined.W;
            directSpec = max(totOut - diffOut, float3(0.0)) * combined.W;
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
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
    float3 N = surf.normalAndMatId.xyz;
    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    float3 V = normalize(-surf.posAndDepth.xyz);
    bool frontFace = (asuint(surf.geomNormalAndFlags.w) & 1u) != 0u;

    OpenPbrSlab slab = makePrimarySlab(surf, mat);
    BsdfSample bs = slab.sampleWithSide(V, N, T, B, rng.nextFloat2(), rng.nextFloat(), frontFace);
    if (bs.pdf <= 1e-7 || !all(isfinite(bs.weight))) {
        p.curGi[pixelIdx] = r;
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
        for (uint b = 0u; b + 1u < p.maxBounces; ++b) {
            RayDesc ray;
            ray.Origin = ro; ray.Direction = rd; ray.TMin = 1e-4; ray.TMax = p.camera.forwardAndFar.w;
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
            while (q.Proceed()) {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                    acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                                    q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) q.CommitNonOpaqueTriangleHit();
            }
            float tHit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() : p.camera.forwardAndFar.w;
            AreaLightHit alh = intersectAreaLights(p.lights, p.lightCount, ro, rd, tHit);
            if (alh.hit) {
                if (prevDelta) acc += throughput * alh.radiance;
                break;
            }
            if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
                acc += throughput * evalEnvironment(*p.environment, rd);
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
            float3 pos1 = mulMat4Point(inst.modelMatrix, v0.position * bary.x + v1.position * bary.y + v2.position * bary.z);
            float3 n1 = transformNormalInvTranspose(inst.invModelMatrix, v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z);
            if (dot(n1, -rd) < 0.0) n1 = -n1;
            float3 t1, b1; buildOrthonormalBasis(n1, t1, b1);
            uint m1Idx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
            OpenPbrSlab s1; s1.mat = p.materials[m1Idx];
            acc += throughput * s1.emission();
            if (p.lightCount > 0u) {
                uint lIdx = min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
                LightSample ls = sampleLight(p.lights[lIdx], pos1, rng.nextFloat2(), p.lightCount);
                if (ls.valid && dot(n1, ls.wi) > 1e-5) {
                    BsdfEval ev1 = s1.evalWithSide(-rd, ls.wi, n1, t1, b1, ff);
                    if (any(ev1.f > float3(0.0)) && traceVisibility(p, offsetRayOrigin(pos1, n1, 1.0), ls.wi, ls.dist)) {
                        acc += throughput * ev1.f * dot(n1, ls.wi) * ls.radiance;
                    }
                }
            }
            BsdfSample bs1 = s1.sampleWithSide(-rd, n1, t1, b1, rng.nextFloat2(), rng.nextFloat(), ff);
            if (bs1.pdf <= 1e-7) break;
            prevDelta = bs1.isDelta;
            throughput *= bs1.weight;
            ro = offsetRayOrigin(pos1, n1, bs1.isTransmission ? -1.0 : 1.0);
            rd = normalize(bs1.wi);
        }
        r.directDelta = acc;
        r.flags = 2u; // delta
        p.curGi[pixelIdx] = r;
        return;
    }

    // Standard non-delta bounce-1 indirect sample for ReSTIR GI reuse
    RayDesc ray;
    ray.Origin = ro; ray.Direction = rd; ray.TMin = 1e-4; ray.TMax = p.camera.forwardAndFar.w;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                            q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) q.CommitNonOpaqueTriangleHit();
    }

    float tHit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() : p.camera.forwardAndFar.w;
    AreaLightHit alh = intersectAreaLights(p.lights, p.lightCount, ro, rd, tHit);
    if (alh.hit) {
        // Already sampled via ReSTIR DI; skip to prevent double counting
        p.curGi[pixelIdx] = r;
        return;
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        r.samplePos = rd;
        r.sampleNormal = float3(0.0); // sky marker
        r.sampleRad = evalEnvironment(*p.environment, rd);
        r.W = 1.0 / max(bs.pdf, 1e-6);
        r.flags = 1u;
        p.curGi[pixelIdx] = r;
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
    float3 pos1 = mulMat4Point(inst.modelMatrix, v0.position * bary.x + v1.position * bary.y + v2.position * bary.z);
    float3 n1 = transformNormalInvTranspose(inst.invModelMatrix, v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z);
    if (dot(n1, -rd) < 0.0) n1 = -n1;
    float3 t1, b1; buildOrthonormalBasis(n1, t1, b1);
    uint m1Idx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
    OpenPbrSlab s1; s1.mat = p.materials[m1Idx];

    float3 Lo = s1.emission();
    if (p.lightCount > 0u) {
        uint lIdx = min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
        LightSample ls = sampleLight(p.lights[lIdx], pos1, rng.nextFloat2(), p.lightCount);
        if (ls.valid && dot(n1, ls.wi) > 1e-5) {
            BsdfEval ev1 = s1.evalWithSide(-rd, ls.wi, n1, t1, b1, ff);
            if (any(ev1.f > float3(0.0)) && traceVisibility(p, offsetRayOrigin(pos1, n1, 1.0), ls.wi, ls.dist)) {
                Lo += ev1.f * dot(n1, ls.wi) * ls.radiance;
            }
        }
    }

    r.samplePos = pos1;
    r.sampleNormal = n1;
    r.sampleRad = Lo;
    r.W = 1.0 / max(bs.pdf, 1e-6);
    r.flags = 1u;
    p.curGi[pixelIdx] = r;
}

// =============================================================================
// Pass 4: ReSTIR GI Temporal + Spatial Reuse & Final Combine -> AOV Textures
// =============================================================================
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
        maxDist = d * (1.0 - 1e-3);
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
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];

    float3 directDiff = p.directDiffBuf[pixelIdx].rgb;
    float3 directSpec = p.directSpecBuf[pixelIdx].rgb;
    float3 indDiff = float3(0.0);
    float3 indSpec = float3(0.0);
    float hitDist = 0.0;

    if ((cur.flags & 2u) != 0u) {
        // Delta/transmissive primary surface: direct add without spatial reuse
        indSpec = cur.directDelta;
        p.outGi[pixelIdx] = cur;
    } else {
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

        if ((cur.flags & 1u) != 0u && cur.W > 0.0) {
            float3 wi, d; float md;
            float ph = luma3(evalGiSampleSplit(surf, mat, cur, wi, md, d));
            float w = ph * cur.W * cur.M;
            comb.weightSum += w;
            comb.M += cur.M;
            if (w > 0.0) {
                comb.samplePos = cur.samplePos;
                comb.sampleNormal = cur.sampleNormal;
                comb.sampleRad = cur.sampleRad;
                comb.flags = 1u;
                selPHat = ph;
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
                    if ((prev.flags & 1u) != 0u && prev.W > 0.0) {
                        float3 wi, d; float md;
                        float ph = luma3(evalGiSampleSplit(surf, mat, prev, wi, md, d));
                        float w = ph * prev.W * prevM;
                        comb.weightSum += w;
                        comb.M += prevM;
                        if (w > 0.0 && (rng.nextFloat() * comb.weightSum) < w) {
                            comb.samplePos = prev.samplePos;
                            comb.sampleNormal = prev.sampleNormal;
                            comb.sampleRad = prev.sampleRad;
                            comb.flags = 1u;
                            selPHat = ph;
                        }
                    } else {
                        comb.M += prevM;
                    }
                }
            }
        }

        // 4-neighbor spatial reuse with reconnection Jacobian |J|
        bool reusedSpatial = false;
        for (uint s = 0u; s < 4u; ++s) {
            float ang = rng.nextFloat() * kTwoPi;
            float rad = sqrt(rng.nextFloat()) * 20.0;
            int2 npix = int2(pix) + int2(int(cos(ang) * rad), int(sin(ang) * rad));
            if (npix.x < 0 || npix.y < 0 || npix.x >= int(p.width) || npix.y >= int(p.height)) continue;
            uint nIdx = uint(npix.y) * p.width + uint(npix.x);
            if (nIdx == pixelIdx || !surfacesCompatible(surf, p.curSurfaces[nIdx])) continue;
            GpuReservoirGi nr = p.curGi[nIdx];
            if ((nr.flags & 1u) != 0u && nr.W > 0.0) {
                float jac = 1.0;
                if (dot(nr.sampleNormal, nr.sampleNormal) > 1e-6) {
                    float3 vR = nr.samplePos - surf.posAndDepth.xyz;
                    float3 vQ = nr.samplePos - p.curSurfaces[nIdx].posAndDepth.xyz;
                    float dR2 = max(dot(vR, vR), 1e-6);
                    float dQ2 = max(dot(vQ, vQ), 1e-6);
                    float cosR = dot(nr.sampleNormal, -vR * rsqrt(dR2));
                    float cosQ = dot(nr.sampleNormal, -vQ * rsqrt(dQ2));
                    if (cosR <= 1e-4 || cosQ <= 1e-4) continue;
                    jac = (cosR / cosQ) * (dQ2 / dR2);
                    if (jac < (1.0 / kMaxJacobian) || jac > kMaxJacobian) continue;
                }
                float3 wi, d; float md;
                float ph = luma3(evalGiSampleSplit(surf, mat, nr, wi, md, d));
                float w = ph * nr.W * nr.M * jac;
                comb.weightSum += w;
                comb.M += nr.M;
                if (w > 0.0 && (rng.nextFloat() * comb.weightSum) < w) {
                    comb.samplePos = nr.samplePos;
                    comb.sampleNormal = nr.sampleNormal;
                    comb.sampleRad = nr.sampleRad;
                    comb.flags = 1u;
                    selPHat = ph;
                    reusedSpatial = true;
                }
            } else {
                comb.M += nr.M;
            }
        }

        if ((comb.flags & 1u) != 0u && selPHat > 1e-8 && comb.M > 0.0) {
            comb.W = comb.weightSum / (comb.M * selPHat);
            comb.M = min(comb.M, kGiMCap);
            float3 wi, diffOut; float md;
            float3 totOut = evalGiSampleSplit(surf, mat, comb, wi, md, diffOut);
            bool vis = true;
            if (reusedSpatial || p.historyValid != 0u) {
                float3 geomN = surf.geomNormalAndFlags.xyz;
                vis = traceVisibility(p, offsetRayOrigin(surf.posAndDepth.xyz, geomN, 1.0), wi, md);
            }
            if (vis) {
                indDiff = diffOut * comb.W;
                indSpec = max(totOut - diffOut, float3(0.0)) * comb.W;
                hitDist = md;
            } else {
                comb.W = 0.0;
            }
        } else {
            comb.W = 0.0;
            comb.M = min(comb.M, kGiMCap);
        }
        p.outGi[pixelIdx] = comb;
    }

    resolveLighting(p, pix, surf, directDiff, directSpec, indDiff, indSpec, hitDist);
}
