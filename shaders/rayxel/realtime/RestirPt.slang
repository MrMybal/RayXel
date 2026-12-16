#include "RestirCommon.slang"
import rayxel.wavefront.RandomWalk;

// RayXel adaptation of Cyveyl RestirPt. Use the full random-replay shift
// (identity in primary sample space, Jacobian 1) at every vertex. One seed
// covers the complete path including its NEE samples. Unlike a cached GI
// endpoint this recomputes BSDFs, visibility and light selection at the receiver.
uint ptStreamSeed(uint seed, uint vertex, uint purpose) {
    return pcgHash(seed ^ pcgHash(vertex * 0x9E3779B9u + purpose * 0x632BE5ABu + 0x2545F491u));
}

PtReservoir replay(RestirParams* p, GpuPrimarySurface surf, uint seed) {
    PtReservoir r = {};
    r.seed = seed;
    r.M = r.W = 1.0;
    float3 pos = surf.posAndDepth.xyz;
    float3 n = surf.normalAndMatId.xyz;
    float3 ng = surf.geomNormalAndFlags.xyz;
    float3 wo = normalize(-pos);
    float3 t, b;
    buildOrthonormalBasis(n, t, b);
    bool ff = (asuint(surf.geomNormalAndFlags.w) & 1u) != 0u;
    uint instId = asuint(surf.geomNormalAndFlags.w) >> 5u;
    OpenPbrSlab slab = makePrimarySlab(surf, p.materials[asuint(surf.normalAndMatId.w)]);
    float3 beta = float3(1.0);
    float3 diffuseFraction = float3(0.0);
    RaytracingAccelerationStructure tlas = gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];

    [loop]
    for (uint v = 0u; v < p.maxBounces; ++v) {
        if ((p.ptFlags & 2u) != 0u && permitsWalk(slab.mat, ff)) {
            // Independent stream keeps light and BSDF proposals stable on replay.
            RngState walkRng = RngState(ptStreamSeed(seed, v, 3u));
            if (!scatterSubsurface(p.tlasIndex, p.instances, p.meshes, instId, slab, walkRng,
                                   beta, pos, ng, n, wo, t, b)) break;
        }
        RngState lightRng = RngState(ptStreamSeed(seed, v, 1u));
        if (p.lightCount > 0u) {
            uint idx = min(uint(lightRng.nextFloat() * p.lightCount), p.lightCount - 1u);
            GpuLight light = p.lights[idx];
            LightSample ls = sampleLight(light, pos, lightRng.nextFloat2(), p.lightCount, (p.ptFlags & 1u) != 0u);
            if (ls.valid) {
                BsdfEval ev = slab.evalWithSide(wo, ls.wi, n, t, b, ff);
                float3 scale = beta * abs(dot(n, ls.wi)) * ls.radiance;
                // Compete only with directions that a continuation can actually sample.
                if ((p.ptFlags & 1u) != 0u && v + 1u < p.maxBounces && ev.pdf > 1e-7 &&
                    (asuint(light.posAndType.w) == kLightAreaRect || isSphereLight(light))) {
                    scale *= powerHeuristic(ls.pdf / float(p.lightCount), ev.pdf);
                }
                float3 energy = max(ev.f * scale, float3(0.0));
                float side = dot(ng, ls.wi) >= 0.0 ? 1.0 : -1.0;
                if (any(energy > 0.0) &&
                    traceVisibility(p, offsetRayOrigin(pos, ng, side), ls.wi, ls.dist)) {
                    if (v == 0u) {
                        r.directD = clamp(ev.fDiffuse * scale, float3(0.0), energy);
                        r.directS = energy - r.directD;
                    } else {
                        r.indirectD += energy * diffuseFraction;
                        r.indirectS += energy * (1.0 - diffuseFraction);
                    }
                }
            }
        }
        if (v + 1u == p.maxBounces) break;
        RngState rng = RngState(ptStreamSeed(seed, v, 2u));
        BsdfSample bs = slab.sampleWithSide(wo, n, t, b, rng.nextFloat2(), rng.nextFloat(), ff);
        if (bs.pdf <= 1e-7 || !all(isfinite(bs.weight))) break;
        float3 wi = normalize(bs.wi);
        if (v == 0u && !bs.isDelta && !bs.isTransmission) {
            BsdfEval split = slab.evalWithSide(wo, wi, n, t, b, ff);
            diffuseFraction = saturate(split.fDiffuse / max(split.f, float3(1e-8)));
        }
        beta *= max(bs.weight, float3(0.0));
        if (!all(isfinite(beta)) || !any(beta > 0.0)) break;
        RayDesc ray;
        ray.Origin = offsetRayOrigin(pos, ng, bs.isTransmission ? -1.0 : 1.0);
        ray.Direction = wi;
        ray.TMin = 1e-4;
        ray.TMax = p.camera.forwardAndFar.w;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                                q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
                q.CommitNonOpaqueTriangleHit();
        }
        bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        float dist = hit ? q.CommittedRayT() : ray.TMax;
        AreaLightHit area = intersectAreaLights(p.lights, p.lightCount, ray.Origin, wi, dist, (p.ptFlags & 1u) != 0u);
        if (v == 0u) r.hitDist = area.hit ? area.t : dist;
        float3 Le = float3(0.0);
        if (area.hit) {
            if (bs.isDelta) Le = area.radiance;
            else if ((p.ptFlags & 1u) != 0u)
                Le = area.radiance * powerHeuristic(bs.pdf, area.pdfSolidAngle / float(max(1u, p.lightCount)));
        } else if (!hit) {
            Le = evalEnvironment(*p.environment, wi);
        } else {
            instId = q.CommittedInstanceID();
            GpuInstance inst = p.instances[instId];
            GpuMesh mesh = p.meshes[inst.meshIndex];
            uint tri = q.CommittedPrimitiveIndex();
            GpuVertex a = mesh.vertices[mesh.indices[tri * 3u]];
            GpuVertex c = mesh.vertices[mesh.indices[tri * 3u + 1u]];
            GpuVertex d = mesh.vertices[mesh.indices[tri * 3u + 2u]];
            float2 uv = q.CommittedTriangleBarycentrics();
            float w = 1.0 - uv.x - uv.y;
            pos = ray.Origin + dist * wi;
            ng = transformNormalInvTranspose(inst.invModelMatrix, cross(c.position - a.position, d.position - a.position));
            n = transformNormalInvTranspose(inst.invModelMatrix, w * a.normal + uv.x * c.normal + uv.y * d.normal);
            wo = -wi;
            ff = q.CommittedTriangleFrontFace();
            if (dot(ng, wo) < 0.0) ng = -ng;
            if (dot(n, wo) < 0.0) n = -n;
            buildOrthonormalBasis(n, t, b);
            uint mat = mesh.triMaterials != nullptr ? mesh.triMaterials[tri] : inst.materialIndex;
            float2 st = w * float2(a.u,a.v) + uv.x * float2(c.u,c.v) + uv.y * float2(d.u,d.v);
            ResolvedSurfaceMaterial resolved = resolveMaterialTextures(p.materials[mat], st, n, t, b, 0.0);
            slab.mat = resolved.mat;
            n = resolved.normal;
            ensureShadingFrameFacesView(wo, n, t, b);
            Le = slab.emission();
        }
        float3 energy = beta * Le;
        if (v == 0u) {
            r.directD += energy * diffuseFraction;
            r.directS += energy * (1.0 - diffuseFraction);
        } else {
            r.indirectD += energy * diffuseFraction;
            r.indirectS += energy * (1.0 - diffuseFraction);
        }
        if (area.hit || !hit) break;
    }
    // Limit only the indirect component, identically for new and replayed candidates.
    float indirectY = luma3(r.indirectD + r.indirectS);
    if (p.indirectClamp > 0.0 && indirectY > p.indirectClamp) {
        float s = p.indirectClamp / indirectY;
        r.indirectD *= s;
        r.indirectS *= s;
    }
    return r;
}

#include "RestirPtReservoir.slang"

void mergeReplay(RestirParams* p, GpuPrimarySurface surf, inout PtReservoir r,
                 PtReservoir src, float u, float cap) {
    if (src.M <= 0.0 || src.W <= 0.0 || !isfinite(src.W)) return;
    PtReservoir shifted = replay(p, surf, src.seed);
    mergeEvaluatedPt(p, r, shifted, src, u, cap);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirPtInitialTemporal(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;
    uint idx = pix.y * p.width + pix.x;
    GpuPrimarySurface surf = p.curSurfaces[idx];
    PtReservoir r = {};
    if (surf.posAndDepth.w > 1e-4) {
        RngState rng = RngState(pix, p.frameIndex, 0x5054u);
        r = replay(p, surf, rng.nextUint());
        // A fresh unit-weight proposal needs only its seed before replay.
        [loop]
        for (uint c = 1u; c < p.ptCandidates; ++c) {
            PtReservoir fresh = {};
            fresh.seed = rng.nextUint();
            fresh.M = fresh.W = 1.0;
            mergeReplay(p, surf, r, fresh, rng.nextFloat(), 1.0);
        }
        if (p.historyValid != 0u) {
            float2 mv = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy;
            float2 prev = float2(pix) + 0.5 + mv * float2(p.width, p.height);
            if (all(prev >= 0.0) && all(prev < float2(p.width, p.height))) {
                uint i = uint(prev.y) * p.width + uint(prev.x);
                // Multiple fresh proposals reduce the need for correlated history.
                if (surfacesCompatible(surf, p.prevSurfaces[i]))
                    mergeReplay(p, surf, r, p.prevPt[i], rng.nextFloat(), p.ptCandidates > 1u ? 2.0 : 6.0);
            }
        }
    }
    p.curPt[idx] = r;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirPtSpatialResample(uint3 tid : SV_DispatchThreadID) {
    RestirParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;
    uint idx = pix.y * p.width + pix.x;
    GpuPrimarySurface surf = p.curSurfaces[idx];
    PtReservoir r = p.curPt[idx];
    if (r.M > 0.0) {
        RngState rng = RngState(pix, p.frameIndex, 0x5350u);
        for (uint i = 0u; i < 2u; ++i) {
            int2 q = int2(pix) + int2(floor(rng.nextFloat2() * 15.0)) - 7;
            if (any(q < 0) || any(q >= int2(p.width, p.height))) continue;
            uint j = uint(q.y) * p.width + uint(q.x);
            if (j != idx && surfacesCompatible(surf, p.curSurfaces[j]))
                mergeReplay(p, surf, r, p.curPt[j], rng.nextFloat(), 2.0);
        }
    }
    p.outPt[idx] = r;
    float scale = p.ptCandidates > 1u ? 1.0 : r.W;
    resolveLighting(p, pix, surf, r.directD * scale, r.directS * scale,
                    r.indirectD * scale, r.indirectS * scale, r.hitDist);
}
