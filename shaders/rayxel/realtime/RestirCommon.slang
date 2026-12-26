import rayxel.common.Bindless;
import rayxel.common.PrimaryRay;
import rayxel.wavefront.ProductionAov;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.common.RayXelScene;
import rayxel.material.SlabInterface;
import rayxel.material.OpenPbrBsdf;
import rayxel.material.MaterialSampling;
import rayxel.wavefront.WavefrontCommon;

// =============================================================================
// RayXel Realtime ReSTIR DI + ReSTIR GI (Spatiotemporal Reservoir Resampling)
// Designed for 1-SPP InteractiveViewport & RealtimePreview + CyNKP Denoising.
// =============================================================================

public struct GpuReservoirDi {
    public float3 samplePos;   // point on light (or direction for directional)
    public uint lightIndex;
    public float weightSum;
    public float W;
    public float M;
    public uint flags;         // bit0 = valid
};

public struct GpuReservoirGi {
    public float3 samplePos;   // hit position (cam-rel) or sky direction
    public float W;
    public float3 sampleNormal;// 0 vector for sky
    public float M;
    public float3 sampleRad;   // outgoing radiance Lo at samplePos toward visible point
    public float weightSum;
    public float3 directDelta; // non-reusable delta / glass bounce radiance
    public uint flags;         // bit0 = valid, bit1 = delta
};

// Full-path replay estimator. 64 bytes, sharing the GI bank (mutually exclusive modes).
struct PtReservoir {
    float3 directD; uint seed;
    float3 directS; float W;
    float3 indirectD; float M;
    float3 indirectS; float hitDist;
};

struct RestirParams {
    GpuCamera* camera;
    GpuMesh* meshes;
    GpuInstance* instances;
    GpuMaterial* materials;
    GpuLight* lights;
    GpuEnvironment* environment;

    GpuPrimarySurface* curSurfaces;
    GpuPrimarySurface* prevSurfaces;
    GpuReservoirDi* prevDi;
    GpuReservoirDi* curDi;
    GpuReservoirDi* outDi;
    GpuReservoirGi* prevGi;
    GpuReservoirGi* curGi;
    GpuReservoirGi* outGi;
    float4* directDiffBuf;
    float4* directSpecBuf;

    uint width;
    uint height;
    uint lightCount;
    uint tlasIndex;
    uint frameIndex;
    uint historyValid;
    float fireflyClamp;
    uint accumHdrIndex;
    uint aovAlbedoIndex;
    uint aovNormalIndex;
    uint aovEmissionIndex;
    uint aovMotionIndex;
    uint varianceIndex;
    uint aovDiffuseIndex;
    uint aovSpecularIndex;
    uint hasMotion;
    uint production[7];
    uint maxBounces;
    float2 jitter;
    uint upscale;
    uint ptCandidates;
    PtReservoir* prevPt;
    PtReservoir* curPt;
    PtReservoir* outPt;
    uint ptFlags; // bit 0: two-way MIS, bit 1: random-walk SSS
    float indirectClamp;
    uint areaLightCount; // lights a ray can hit are all below this index
    uint straightSheets; // extra path vertices for sheets that light crosses without bending
};

#ifndef RAYXEL_PT_BATCH
struct RestirPushConstants {
    RestirParams* params;
};

[[vk::push_constant]]
ConstantBuffer<RestirPushConstants> pc;
#endif

// Scenes whose HDRI has bright parts run kernels compiled to aim at them: the others pay nothing for it.
#ifdef RAYXEL_SKY_SAMPLING
static const bool kSkySampling = true;
#else
static const bool kSkySampling = false;
#endif
static const float kDiMCap = 20.0;
static const float kGiMCap = 20.0;
static const float kMaxJacobian = 10.0;

float luma3(float3 c) {
    return dot(max(c, float3(0.0)), float3(0.2126, 0.7152, 0.0722));
}

// crossed tells whether the light went through a sheet, where a ray that bounces would have stopped.
float segmentTransmission(RestirParams* p, float3 origin, float3 dir, float maxDist, uint mask, out bool crossed) {
    crossed = false;
    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 1e-4;
    ray.TMax = maxDist;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, mask, tlasRay(ray, p.camera.originAndNear.xyz));
    float visibility = 1.0;
    while (q.Proceed()) {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (shadowCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                            q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(),
                            q.CandidateTriangleFrontFace(), visibility))
            q.CommitNonOpaqueTriangleHit();
        else if (kSkySampling && acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                                                 q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
            crossed = true;
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0.0 : visibility;
}

float segmentTransmission(RestirParams* p, float3 origin, float3 dir, float maxDist) {
    bool crossed;
    return segmentTransmission(p, origin, dir, maxDist, 0x7Fu, crossed);
}

bool surfacesCompatible(GpuPrimarySurface a, GpuPrimarySurface b) {
    if (a.posAndDepth.w <= 1e-4 || b.posAndDepth.w <= 1e-4) return false;
    if (asuint(a.emissionAndObjId.w) != asuint(b.emissionAndObjId.w) ||
        asuint(a.normalAndMatId.w) != asuint(b.normalAndMatId.w)) return false;
    float relZ = abs(a.posAndDepth.w - b.posAndDepth.w) / max(a.posAndDepth.w, 0.1);
    if (relZ > 0.1) return false;
    if (dot(a.normalAndMatId.xyz, b.normalAndMatId.xyz) < 0.85) return false;
    return true;
}

// Reuse the primary hit's texture samples, including for paths replayed at a new pixel.
// The albedo AOV already includes baseWeight. The diffuse guide has lost the metallic component.
GpuMaterial primaryMaterial(RestirParams* p, GpuPrimarySurface surf, uint2 pix) {
    GpuMaterial mat = p.materials[asuint(surf.normalAndMatId.w)];
    if (mat.albedoTexIndex != 0xFFFFFFFFu && mat.samplerIndex != 0xFFFFFFFFu) {
        float3 base = gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix].rgb;
        if ((mat.surfaceFlags & 32u) != 0u) {
            mat.diffuseAndSubsurface.y = 1.0 - surf.diffAlbedoAndRough.r;
        } else if ((mat.surfaceFlags & 4u) != 0u) {
            // The texture alpha gives the transmission. The guides hold base (1 - metal)(1 - transmission).
            float opaque = max(base.r, max(base.g, base.b)) * (1.0 - surf.specAlbedoAndMeta.w);
            float3 d = surf.diffAlbedoAndRough.rgb;
            if (opaque > 1e-3) mat.diffuseAndSubsurface.y = saturate(1.0 - max(d.r, max(d.g, d.b)) / opaque);
            if ((mat.surfaceFlags & 8u) == 0u)
                mat.absorptionAndThinFilm.rgb *= saturate(base / max(mat.baseColorWeight.rgb * mat.baseColorWeight.w, float3(1e-4)));
        }
        mat.baseColorWeight = float4(base, 1.0);
    }
    mat.baseParams.xy = float2(surf.specAlbedoAndMeta.w, surf.diffAlbedoAndRough.w);
    return mat;
}

// Secondary surfaces have no G-buffer. Interpolate UVs at the ray hit and orient
// normal maps with the mesh UV frame instead of an arbitrary orthonormal basis.
OpenPbrSlab secondarySlab(GpuMaterial mat, GpuInstance inst, GpuVertex a, GpuVertex b,
                          GpuVertex c, float3 bary, float3 wo,
                          inout float3 n, inout float3 t, inout float3 bitangent) {
    float2 uv0 = float2(a.u, a.v), uv1 = float2(b.u, b.v), uv2 = float2(c.u, c.v);
    float2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    if (mat.normalTexIndex != 0xFFFFFFFFu && mat.samplerIndex != 0xFFFFFFFFu) {
        float3 du, dv;
        bool valid = computeTriangleUvDerivatives(a.position, b.position, c.position, uv0, uv1, uv2, du, dv);
        float3 normal = a.normal * bary.x + b.normal * bary.y + c.normal * bary.z;
        float4 tangent = a.tangent * bary.x + b.tangent * bary.y + c.tangent * bary.z;
        bool hasTangent = abs(tangent.w) > .5 && dot(tangent.xyz, tangent.xyz) > 1e-6;
        buildWorldShadingFrame(inst.modelMatrix, inst.invModelMatrix, normal, tangent.xyz,
                               hasTangent, du, dv, valid, n, t, bitangent);
        ensureShadingFrameFacesView(wo, n, t, bitangent);
    }
    ResolvedSurfaceMaterial resolved = resolveMaterialTextures(mat, uv, n, t, bitangent, 0.0);
    n = resolved.normal;
    t = resolved.tangent;
    bitangent = resolved.bitangent;
    ensureShadingFrameFacesView(wo, n, t, bitangent);
    OpenPbrSlab slab;
    slab.mat = resolved.mat;
    return slab;
}

// Light a dense medium absorbs before the inner side of its surface is reached.
float3 mediumTransmission(OpenPbrSlab s, bool frontFace, float dist) {
    if (frontFace || s.mat.diffuseAndSubsurface.y <= 0.0) return float3(1.0);
    return exp(-computeBeerLambertSigmaA(s.mat) * dist);
}

// One light sampled at a vertex without G-buffer, on both sides of a rough dielectric.
// Share of a bright part of the sky that reaches a surface. The rays that find the sky by chance stop at
// every object and at the lamps, so this one does too.
float skyVisibility(RestirParams* p, float3 pos, float3 ng, float3 wi, out bool crossed) {
    float far = p.camera.forwardAndFar.w;
    crossed = false;
    if (intersectAreaLights(p.lights, p.areaLightCount, pos, wi, far, true).hit) return 0.0;
    return segmentTransmission(p, offsetRayOrigin(pos, ng, dot(wi, ng) >= 0.0 ? 1.0 : -1.0), wi, far, 0xFFu, crossed);
}

float3 secondaryDirect(RestirParams* p, OpenPbrSlab s, float3 pos, float3 ng, float3 n, float3 t, float3 b,
                       float3 wo, bool frontFace, inout RngState rng) {
    if (p.lightCount == 0u) return float3(0.0);
    GpuLight l = p.lights[min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u)];
    LightSample ls = sampleLight(l, pos, rng.nextFloat2(), p.lightCount, false, true);
    if (!ls.valid) return float3(0.0);
    float3 light = s.evalWithSide(wo, ls.wi, n, t, b, frontFace).f * abs(dot(n, ls.wi)) * ls.radiance;
    if (!any(light > float3(0.0))) return float3(0.0);
    if (asuint(l.posAndType.w) == kLightDirectional) light *= cloudTransmission(*p.environment, pos, ls.wi);
    if (castsShadow(l))
        light *= segmentTransmission(p, offsetRayOrigin(pos, ng, dot(ng, ls.wi) >= 0.0 ? 1.0 : -1.0), ls.wi, ls.dist);
    return light;
}

// Share of a light that reaches a primary surface: sheets, alpha cut-outs and clouds.
float primaryVisibility(RestirParams* p, GpuPrimarySurface surf, GpuLight l, float3 wi, float maxDist) {
    float3 ng = surf.geomNormalAndFlags.xyz;
    float v = asuint(l.posAndType.w) == kLightDirectional
        ? cloudTransmission(*p.environment, surf.posAndDepth.xyz, wi) : 1.0;
    if (v > 0.0 && castsShadow(l))
        v *= segmentTransmission(p, offsetRayOrigin(surf.posAndDepth.xyz, ng, dot(wi, ng) >= 0.0 ? 1.0 : -1.0), wi, maxDist);
    return v;
}

OpenPbrSlab makePrimarySlab(GpuPrimarySurface surf, GpuMaterial mat) {
    OpenPbrSlab s;
    s.mat = mat;
    return s;
}

bool evalLightFromPoint(GpuLight l, float3 shadingPos, float3 samplePos,
                        out float3 wi, out float dist, out float3 LiG) {
    wi = float3(0.0, 1.0, 0.0);
    dist = 0.0;
    LiG = float3(0.0);
    uint lType = asuint(l.posAndType.w);
    float3 col = l.colorAndIntensity.rgb * l.colorAndIntensity.w * lightFalloff(l, shadingPos);

    if (lType == kLightDirectional) {
        wi = normalize(-l.dirAndRadius.xyz);
        dist = 1e6;
        LiG = col;
        return true;
    }

    float3 toL = samplePos - shadingPos;
    float d2 = dot(toL, toL);
    if (d2 <= 1e-8) return false;
    dist = sqrt(d2);
    wi = toL / dist;

    if (lType == kLightPoint) {
        LiG = col / d2;
        return true;
    }
    if (lType == kLightSpot) {
        float3 ln = normalize(l.dirAndRadius.xyz);
        float cosSpot = dot(-wi, ln);
        float cosOuter = l.extra.y;
        float cosInner = l.extra.x;
        if (cosSpot <= cosOuter) return false;
        float atten = smoothstep(cosOuter, max(cosInner, cosOuter + 1e-4), cosSpot);
        LiG = col * (atten / d2);
        return true;
    }
    // AreaRect (area measure: samplePos is on the rectangle)
    float3 ln = normalize(l.dirAndRadius.xyz);
    float cosL = dot(ln, -wi);
    if (l.extra.z > 0.5) cosL = abs(cosL);
    if (cosL <= 1e-5) return false;
    float area = max(l.tangentAndWidth.w * l.bitangentAndHeight.w, 1e-5);
    // Geometry term cosL / d^2; area is accounted for by 1/p_area = area in RIS weight
    LiG = col * (cosL / d2);
    return true;
}

// Pixels whose reservoirs take part in one reuse: the pixel itself, its history and four neighbours.
// Counting them all as able to produce the kept sample (1 / M) darkens glossy reflections and
// contacts, where a neighbour sees something else. Weigh the sample by the densities instead.
struct ReuseSet {
    uint pixel[6];
    float M[6];
    uint count;
    uint temporal; // entry of the previous frame, 0 = none
    uint chosen;   // entry the kept sample comes from
    [mutating] void add(uint index, float m) {
        pixel[count] = index;
        M[count++] = m;
    }
};

float lobeDensity(float NdotH, float NdotL, float NdotV, float roughness) {
    float a = max(roughness * roughness, 1e-3), a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (kPi * d * d) * 0.5 / max(lerp(2.0 * NdotL * NdotV, NdotL + NdotV, a), 1e-4);
}

// How likely an entry was to produce light from wi, up to a constant common to all entries: the shape of its
// lobes from the G-buffer alone. The weights stay unbiased with any such function as long as every entry
// uses the same one, so the full BSDF is not worth its cost here.
float reuseDensity(RestirParams* p, ReuseSet set, uint i, GpuPrimarySurface surf, float3 target, bool isDirection,
                   out float3 pos) {
    GpuPrimarySurface s = surf;
    float3 eye = float3(0.0);
    if (i != 0u && i == set.temporal) {
        s = p.prevSurfaces[set.pixel[i]];
        if (p.hasMotion != 0u) eye = p.camera.prevCameraDelta.xyz;
        s.posAndDepth.xyz += eye;
    } else if (i != 0u) {
        s = p.curSurfaces[set.pixel[i]];
    }
    pos = s.posAndDepth.xyz;
    float3 N = s.normalAndMatId.xyz;
    float3 V = normalize(eye - pos), L = normalize(isDirection ? target : target - pos);
    float3 spec = s.specAlbedoAndMeta.rgb;
    float NdotL = dot(N, L), NdotV = max(abs(dot(N, V)), 1e-3);
    if (NdotL <= 0.0) return -NdotL * luma3(spec); // seen through the surface
    float3 H = normalize(V + L);
    float NdotH = saturate(dot(N, H)), k = 1.0 - saturate(dot(V, H)), k2 = k * k, F = k2 * k2 * k;
    float f = luma3(s.diffAlbedoAndRough.rgb) * (1.0 / kPi) +
              lerp(luma3(spec), 1.0, F) * lobeDensity(NdotH, NdotL, NdotV, s.diffAlbedoAndRough.w);
    float2 coat = p.materials[asuint(surf.normalAndMatId.w)].thinFilmParams.zw; // weight, roughness
    if (coat.x > 0.0) f += coat.x * lerp(0.04, 1.0, F) * lobeDensity(NdotH, NdotL, NdotV, coat.y);
    return f * NdotL;
}

float3 evalDiTargetSplit(GpuPrimarySurface surf, GpuMaterial mat, GpuLight l, float3 samplePos,
                         out float3 wi, out float maxDist, out float3 diffOut) {
    float areaPdf;
    return evalDiTargetPdf(surf, mat, l, samplePos, wi, maxDist, diffOut, areaPdf);
}

// Also returns the density with which BSDF sampling finds this point of a rectangle, per unit of its area.
float3 evalDiTargetPdf(GpuPrimarySurface surf, GpuMaterial mat, GpuLight l, float3 samplePos,
                       out float3 wi, out float maxDist, out float3 diffOut, out float areaPdf) {
    areaPdf = 0.0;
    diffOut = float3(0.0);
    float dist = 0.0;
    float3 LiG = float3(0.0);
    maxDist = 0.0;
    if (!evalLightFromPoint(l, surf.posAndDepth.xyz, samplePos, wi, dist, LiG)) {
        return float3(0.0);
    }
    maxDist = (dist >= 1e5) ? 1e5 : segmentLength(surf.posAndDepth.xyz, dist);
    float3 N = surf.normalAndMatId.xyz;
    float NdotL = dot(N, wi);
    float transW = clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0);
    if (NdotL <= 1e-5 && !(NdotL < 0.0 && transW > 1e-4)) return float3(0.0);

    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    float3 V = normalize(-surf.posAndDepth.xyz);
    bool frontFace = (asuint(surf.geomNormalAndFlags.w) & 1u) != 0u;
    OpenPbrSlab slab = makePrimarySlab(surf, mat);
    BsdfEval ev = slab.evalWithSide(V, wi, N, T, B, frontFace);
    diffOut = ev.fDiffuse * LiG * abs(NdotL);
    if (asuint(l.posAndType.w) == kLightAreaRect)
        areaPdf = ev.pdf * abs(dot(normalize(l.dirAndRadius.xyz), wi)) / max(dist * dist, 1e-8);
    return ev.f * LiG * abs(NdotL);
}

// Common output path for both real-time integrators.
void resolveLighting(RestirParams* p, uint2 pix, GpuPrimarySurface surf,
                     float3 directDiff, float3 directSpec, float3 indDiff, float3 indSpec, float hitDist) {
    float3 diffTot = max(directDiff + indDiff, float3(0.0));
    float3 specTot = max(directSpec + indSpec, float3(0.0));
    float3 em = max(surf.emissionAndObjId.rgb, float3(0.0));
    float3 total = diffTot + specTot + em;

    if (p.fireflyClamp > 0.0) {
        float lum = luma3(total);
        if (lum > p.fireflyClamp) {
            float sc = p.fireflyClamp / lum;
            total *= sc; diffTot *= sc; specTot *= sc; em *= sc;
            directDiff *= sc; indDiff *= sc; directSpec *= sc; indSpec *= sc;
        }
    }

    storeProduction(p.production, pix, 1.0, surf, directDiff, indDiff, directSpec, indSpec);
    gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix] = float4(em, surf.emissionAndObjId.w);
    gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix] = float4(total, 1.0);
    gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix] = float4(diffTot, 1.0);
    gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix] = float4(specTot, hitDist);
    gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix] = float4(luma3(total), 0.0, 1.0, 0.0);
}
