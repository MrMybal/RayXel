#include "RestirCommon.slang"
import rayxel.wavefront.RandomWalk;

// RayXel adaptation of Cyveyl RestirPt. Use the full random-replay shift
// (identity in primary sample space, Jacobian 1) at every vertex. One seed
// covers the complete path including its NEE samples. Unlike a cached GI
// endpoint this recomputes BSDFs, visibility and light selection at the receiver.
uint ptStreamSeed(uint seed, uint vertex, uint purpose) {
    return pcgHash(seed ^ pcgHash(vertex * 0x9E3779B9u + purpose * 0x632BE5ABu + 0x2545F491u));
}

PtReservoir replay(RestirParams* p, GpuPrimarySurface surf, GpuMaterial primary, uint seed) {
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
    OpenPbrSlab slab = makePrimarySlab(surf, primary);
    float3 beta = float3(1.0);
    float3 diffuseFraction = float3(0.0);
    RaytracingAccelerationStructure tlas = gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];

    // State of the last scattering vertex. The camera ray counts as one, so that a light seen straight
    // through a sheet keeps its full weight.
    uint straight = 0u;
    bool lastDelta = true;
    float lastPdf = 0.0, tMin = 1e-4;
    float3 origin = float3(0.0);

    [loop]
    for (uint v = 0u; v < p.maxBounces + min(straight, p.straightSheets); ++v) {
        uint depth = v - straight;
#ifdef RAYXEL_PT_SUN
        // Known zero on every bounce. Keep transmission, metal, normal maps
        // and alpha tests, including leaves encountered by secondary rays.
        slab.mat.diffuseAndSubsurface.z = 0.0;
        slab.mat.absorptionAndThinFilm.w = 0.0;
        slab.mat.thinFilmParams.z = 0.0;
        slab.mat.fuzzColorWeight.w = 0.0;
#else
        if ((p.ptFlags & 2u) != 0u && permitsWalk(slab.mat, ff)) {
            // Independent stream keeps light and BSDF proposals stable on replay.
            RngState walkRng = RngState(ptStreamSeed(seed, v, 3u));
            if (!scatterSubsurface(p.tlasIndex, p.camera.originAndNear.xyz, p.instances, p.meshes, instId, slab, walkRng,
                                   beta, pos, ng, n, wo, t, b)) break;
        }
#endif
        // One light, then one direction of the table of an HDRI, if it has one.
        for (uint source = p.lightCount > 0u ? 0u : 1u; source < (kSkySampling ? 2u : 1u); ++source) {
            bool lamp = !kSkySampling || source == 0u;
            RngState lightRng = RngState(ptStreamSeed(seed, v, lamp ? 1u : 4u));
            GpuLight light = {};
            LightSample ls;
            float misPdf = 0.0; // of a direction that a continuation can also sample
            if (lamp) {
                uint idx = min(uint(lightRng.nextFloat() * p.lightCount), p.lightCount - 1u);
                light = p.lights[idx];
#ifdef RAYXEL_PT_SUN
                light.posAndType.w = asfloat(kLightDirectional);
#endif
                ls = sampleLight(light, pos, lightRng.nextFloat2(), p.lightCount, (p.ptFlags & 1u) != 0u, depth > 0u);
                if (ls.valid && asuint(light.posAndType.w)==kLightDirectional)
                    ls.radiance*=cloudTransmission(*p.environment,pos,ls.wi);
                if ((p.ptFlags & 1u) != 0u && castsShadow(light) &&
                    (asuint(light.posAndType.w) == kLightAreaRect || isSphereLight(light)))
                    misPdf = ls.pdf / float(p.lightCount);
            } else {
                if (depth + 1u >= p.maxBounces) break;
                ls = sampleSky(*p.environment, pos, lightRng.nextFloat2(), lightRng.nextFloat2(), p.camera.forwardAndFar.w);
                misPdf = ls.pdf;
            }
            if (!ls.valid) continue;
            BsdfEval ev = slab.evalWithSide(wo, ls.wi, n, t, b, ff);
            float3 scale = beta * abs(dot(n, ls.wi)) * ls.radiance;
            // Compete only with directions that a continuation can actually sample.
            if (misPdf > 0.0 && depth + 1u < p.maxBounces && ev.pdf > 1e-7) scale *= powerHeuristic(misPdf, ev.pdf);
            float3 energy = max(ev.f * scale, float3(0.0));
            if (!any(energy > 0.0)) continue;
            float visibility = 1.0;
            if (!lamp) {
                bool crossed;
                visibility = skyVisibility(p, pos, ng, ls.wi, crossed);
            } else if (castsShadow(light)) {
                float side = dot(ng, ls.wi) >= 0.0 ? 1.0 : -1.0;
                visibility = segmentTransmission(p, offsetRayOrigin(pos, ng, side), ls.wi, ls.dist);
            }
            energy *= visibility;
            scale *= visibility;
            if (v == 0u) {
                float3 diffuse = clamp(ev.fDiffuse * scale, float3(0.0), energy);
                r.directD += diffuse;
                r.directS += energy - diffuse;
            } else {
                r.indirectD += energy * diffuseFraction;
                r.indirectS += energy * (1.0 - diffuseFraction);
            }
        }
        bool sheet = (slab.mat.surfaceFlags & 8u) != 0u;
        bool lastBounce = depth + 1u >= p.maxBounces;
        if (lastBounce && !sheet) break;
        RngState rng = RngState(ptStreamSeed(seed, v, 2u));
        // Sampling already evaluates the BSDF, including the split used for the AOVs.
        float3 split;
        BsdfSample bs = slab.sampleWithSplit(wo, n, t, b, rng.nextFloat2(), rng.nextFloat(), ff, split);
        bool through = sheet && bs.isTransmission;
        if (bs.pdf <= 1e-7 || !all(isfinite(bs.weight)) || (lastBounce && !through)) break;
        float3 wi = normalize(bs.wi);
        if (through) {
            ++straight;
            tMin = max(length(pos - origin) * (1.0 + 1e-6), 0.0) + 1e-4;
        } else {
            origin = offsetRayOrigin(pos, ng, bs.isTransmission ? -1.0 : 1.0);
            tMin = 1e-4;
            lastDelta = bs.isDelta;
            lastPdf = bs.pdf;
        }
        if (v == 0u && !bs.isDelta && !bs.isTransmission) diffuseFraction = split;
        beta *= max(bs.weight, float3(0.0));
        if (!all(isfinite(beta)) || !any(beta > 0.0)) break;
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = wi;
        ray.TMin = tMin;
        ray.TMax = p.camera.forwardAndFar.w;
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, p.camera.originAndNear.xyz));
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                                q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
                q.CommitNonOpaqueTriangleHit();
        }
        bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        float dist = hit ? q.CommittedRayT() : ray.TMax;
#ifdef RAYXEL_PT_SUN
        AreaLightHit area = {};
#else
        AreaLightHit area = intersectAreaLights(p.lights, p.areaLightCount, ray.Origin, wi, dist, lastDelta || (p.ptFlags & 1u) != 0u,
                                                v + 1u - straight > 1u, straight == v + 1u);
#endif
        if (v == 0u) r.hitDist = area.hit ? area.t : dist;
        float3 Le = float3(0.0);
        if (area.hit) {
            if (lastDelta) Le = area.radiance;
            else if ((p.ptFlags & 1u) != 0u && area.shadows)
                Le = area.radiance * powerHeuristic(lastPdf, area.pdfSolidAngle / float(max(1u, p.lightCount)));
        } else if (!hit) {
            Le = evalEnvironment(*p.environment, wi, straight == v + 1u, ray.Origin);
            float skyDensity = !kSkySampling || lastDelta ? 0.0 : skyPdf(*p.environment, wi, ray.Origin);
            if (skyDensity > 0.0) Le *= powerHeuristic(lastPdf, skyDensity);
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
            slab = secondarySlab(p.materials[mat], inst, a, c, d, float3(w, uv), wo, n, t, b);
            beta *= mediumTransmission(slab, ff, dist - tMin);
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

void mergeReplay(RestirParams* p, GpuPrimarySurface surf, GpuMaterial primary, inout PtReservoir r,
                 PtReservoir src, float u, float cap) {
    if (src.M <= 0.0 || src.W <= 0.0 || !isfinite(src.W)) return;
    PtReservoir shifted = replay(p, surf, primary, src.seed);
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
        GpuMaterial primary = primaryMaterial(p, surf, pix);
        RngState rng = RngState(pix, p.frameIndex, 0x5054u);
        // One replay call site for all proposals. Keep the seed and reservoir
        // draws in their original order, including the last temporal proposal.
        [loop]
        for (uint c = 0u; c <= p.ptCandidates; ++c) {
            PtReservoir src = {};
            float cap = 1.0;
            if (c == p.ptCandidates) {
                if (p.historyValid == 0u) break;
                float2 mv = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy;
                float2 prev = float2(pix) + 0.5 + mv * float2(p.width, p.height);
                if (!all(prev >= 0.0) || !all(prev < float2(p.width, p.height))) break;
                uint i = uint(prev.y) * p.width + uint(prev.x);
                if (!surfacesCompatible(surf, p.prevSurfaces[i])) break;
                src = p.prevPt[i];
                if (src.M <= 0.0 || src.W <= 0.0 || !isfinite(src.W)) break;
                cap = p.ptCandidates > 1u ? 2.0 : 6.0;
            } else {
                src.seed = rng.nextUint();
                src.M = src.W = 1.0;
            }
            PtReservoir shifted = replay(p, surf, primary, src.seed);
            if (c == 0u) r = shifted;
            else mergeEvaluatedPt(p, r, shifted, src, rng.nextFloat(), cap);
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
        GpuMaterial primary = primaryMaterial(p, surf, pix);
        RngState rng = RngState(pix, p.frameIndex, 0x5350u);
        for (uint i = 0u; i < 2u; ++i) {
            int2 q = int2(pix) + int2(floor(rng.nextFloat2() * 15.0)) - 7;
            if (any(q < 0) || any(q >= int2(p.width, p.height))) continue;
            uint j = uint(q.y) * p.width + uint(q.x);
            if (j != idx && surfacesCompatible(surf, p.curSurfaces[j]))
                mergeReplay(p, surf, primary, r, p.curPt[j], rng.nextFloat(), 2.0);
        }
    }
    p.outPt[idx] = r;
    float scale = p.ptCandidates > 1u ? 1.0 : r.W;
    resolveLighting(p, pix, surf, r.directD * scale, r.directS * scale,
                    r.indirectD * scale, r.indirectS * scale, r.hitDist);
}
