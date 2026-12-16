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
};

#ifndef RAYXEL_PT_BATCH
struct RestirPushConstants {
    RestirParams* params;
};

[[vk::push_constant]]
ConstantBuffer<RestirPushConstants> pc;
#endif

static const float kDiMCap = 20.0;
static const float kGiMCap = 20.0;
static const float kMaxJacobian = 10.0;

float luma3(float3 c) {
    return dot(max(c, float3(0.0)), float3(0.2126, 0.7152, 0.0722));
}

bool traceVisibility(RestirParams* p, float3 origin, float3 dir, float maxDist) {
    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 1e-4;
    ray.TMax = maxDist;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                            q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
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
    float3 col = l.colorAndIntensity.rgb * l.colorAndIntensity.w;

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

float3 evalDiTargetSplit(GpuPrimarySurface surf, GpuMaterial mat, GpuLight l, float3 samplePos,
                         out float3 wi, out float maxDist, out float3 diffOut) {
    diffOut = float3(0.0);
    float dist = 0.0;
    float3 LiG = float3(0.0);
    maxDist = 0.0;
    if (!evalLightFromPoint(l, surf.posAndDepth.xyz, samplePos, wi, dist, LiG)) {
        return float3(0.0);
    }
    maxDist = (dist >= 1e5) ? 1e5 : dist * (1.0 - 1e-3);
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
