import rayxel.common.Bindless;
import rayxel.common.PrimaryRay;
import rayxel.common.RayXelScene;
import rayxel.wavefront.WavefrontCommon;
import rayxel.wavefront.ProductionAov;

#include "../../../vendor/cyndl/shaders/shared.h"
#include "../../../vendor/cyndl/shaders/quality.h"

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

// Six cosine lobes and directional distance moments per world-space probe.
// The display guide is demodulated indirect diffuse (irradiance / pi).
struct NdlProbeFace {
    float3 incident;
    float confidence;
    float2 moments;
    float2 reserved;
};
groupshared float4 probeLightDistance[16];
groupshared float4 probeDirValid[16];

[shader("compute")]
[numthreads(16, 1, 1)]
void csNdlProbes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    WavefrontParams* p = pc.params;
    uint probe = group.x;
    uint i = probe * p.ndlRays + lane;
    WavefrontPathState st = p.pathStates[p.ndlCount + i];
    float3 direction = ndlProbeDirection(i, p.ndlRays, p.frameIndex);
    // Directly visible sky, lights and emission are already in the network's
    // direct label. Only light scattered at a probe's first surface belongs here.
    float3 energy = max(st.diffRadiance + st.specRadiance, float3(0));
    bool valid = (st.primaryFlags & kNdlBackface) == 0 && all(isfinite(energy)) && st.aovNormal.w > 0;
    float spacing = 2.f / float(p.ndlDim);
    float depth = clamp(st.aovNormal.w, 0.f, 2.f * spacing);
    // Bound isolated fireflies without changing their hue.
    energy *= min(1.f, 32.f / max(.001f, max(energy.x, max(energy.y, energy.z))));
    probeLightDistance[lane] = valid ? float4(energy, depth) : float4(0);
    probeDirValid[lane] = float4(direction, valid ? 1.f : 0.f);
    GroupMemoryBarrierWithGroupSync();
    if (lane >= 6) return;
    float3 sum = 0;
    float2 moments = 0;
    float weight = 0, distanceWeight = 0, good = 0;
    [unroll] for (uint j = 0; j < 16; ++j) {
        float4 v = probeDirValid[j], ray = probeLightDistance[j];
        good += v.w;
        float cosTheta = saturate(v[lane / 2] * ((lane & 1u) != 0u ? -1.f : 1.f)) * v.w;
        float dw = cosTheta * cosTheta;
        dw *= dw;
        sum += ray.rgb * cosTheta;
        moments += float2(ray.w, ray.w * ray.w) * dw;
        weight += cosTheta;
        distanceWeight += dw;
    }
    NdlProbeFace* probes = (NdlProbeFace*)p.ndlProbes;
    uint slot = probe * 6 + lane;
    NdlProbeFace face = {};
    if (good >= 12 && weight > .01f && distanceWeight > .001f) {
        face.incident = sum / weight;
        face.moments = moments / distanceWeight;
        face.confidence = .08f;
        if ((p.flags & kNdlProbeHistory) != 0) {
            NdlProbeFace last = probes[slot];
            // A stable probe should not follow camera motion. Limit the memory
            // of a new probe, then average the independent path estimates.
            float keep = min(.94f, last.confidence / (last.confidence + .06f));
            face.incident = lerp(face.incident, last.incident, keep);
            face.moments = lerp(face.moments, last.moments, keep);
            face.confidence = min(1.f, last.confidence + .08f);
        }
    }
    probes[slot] = face;
}

IndirectGuide sampleNdlGuide(WavefrontParams* p, QualitySurface a) {
    IndirectGuide result = {};
    if (a.g.depth <= 0 || a.g.metallic >= .99f || a.transmission >= .99f) return result;
    if (p.ndlRays == 0 && (p.flags & kNdlProbeHistory) == 0) return result;
    uint dim = p.ndlDim;
    float spacing = 2.f / float(dim);
    float3 n = a.g.normal;
    // Only the normal is used for the bias. Moving the eye cannot move the lookup.
    float3 pos = a.g.position + n * (.06f * spacing);
    float3 local = pos - float3(-1,0,-1);
    if (any(local < 0.f) || any(local > 2.f)) return result;
    float3 xyz = clamp(local / spacing - .5f, 0.f, float(dim - 1));
    uint3 base = min(uint3(xyz), uint3(dim - 2));
    float3 f = xyz - float3(base);
    NdlProbeFace* probes = (NdlProbeFace*)p.ndlProbes;
    float3 accum = 0;
    float total = 0, possible = 0;
    [loop] for (uint i = 0; i < 8; ++i) {
        uint3 offset = uint3(i & 1, (i >> 1) & 1, i >> 2);
        uint3 cell = base + offset;
        uint probe = (cell.z * dim + cell.y) * dim + cell.x;
        float3 w = lerp(1.f - f, f, float3(offset));
        float3 toPoint = pos - ndlProbeOrigin(probe, dim);
        float distance = length(toPoint);
        float3 dir = distance > 1e-5f ? toPoint / distance : -n;
        float facing = saturate(.5f - .5f * dot(dir,n));
        float trilinear = w.x * w.y * w.z * facing * facing;
        if (trilinear <= 1e-7f) continue;
        possible += trilinear;
        float3 irr = 0;
        float2 m = 0;
        float confidence = 1.f;
        [unroll] for (uint axis = 0; axis < 3; ++axis) {
            uint first = probe * 6 + axis * 2;
            NdlProbeFace l = probes[first + uint(n[axis] < 0)];
            NdlProbeFace v = probes[first + uint(dir[axis] < 0)];
            irr += l.incident * (n[axis] * n[axis]);
            m += v.moments * (dir[axis] * dir[axis]);
            confidence = min(confidence, min(l.confidence, v.confidence));
        }
        float variance = max(m.y - m.x * m.x, .0001f * spacing * spacing);
        float gap = max(0.f, distance - m.x);
        float visibility = variance / (variance + gap * gap);
        float weight = trilinear * confidence * visibility * visibility * visibility;
        total += weight;
        accum += weight * irr;
    }
    if (total > 1e-5f) {
        result.incident = accum / total;
        // Missing/occluded probes reduce trust, rather than blackening the pixel.
        result.confidence = .65f * saturate(total / max(possible, .05f));
    }
    return result;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNdlGuide(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    if (tid.x >= p.width || tid.y >= p.height) return;
    uint i = tid.y * p.width + tid.x;
    ((IndirectGuide*)p.ndlGuide)[i] = sampleNdlGuide(p, ((QualitySurface*)p.ndlGbuffer)[i]);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNdlGbuffer(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;
    uint i = pix.y * p.width + pix.x;
    float4 albedo, normal;
    float2 motion;
    float2 uv = (float2(pix) + 0.5) / float2(p.width, p.height);
    float4 factors;
    float3 kt, f0;
    GpuPrimarySurface s = tracePrimaryWithMaterial(*p.camera, p.height, uv, pix, p.lensFrame, p.tlasIndex, p.meshes, p.instances,
        p.materials, p.lights, p.areaLightCount, p.environment, p.hasMotion, albedo, normal, motion, factors, kt, f0);
    p.primarySurfaces[i] = s;
    GBuffer g = {};
    if (s.posAndDepth.w > 0.0) {
        g.position = p.ndlCameraWorld + s.posAndDepth.xyz;
        g.normal = normalize(s.normalAndMatId.xyz);
        g.depth = max(dot(s.posAndDepth.xyz, p.camera.forwardAndFar.xyz), 1e-5);
        g.view = normalize(-s.posAndDepth.xyz);
        g.roughness = saturate(albedo.w);
        g.metallic = saturate(s.specAlbedoAndMeta.w);
        g.albedo = saturate(albedo.xyz);
    } else {
        g.normal = g.view = float3(0, 1, 0);
        g.roughness = 1;
    }
    g.emissive = max(s.emissionAndObjId.rgb, float3(0));
    if ((p.flags & kNdlQuality) != 0u) {
        QualitySurface surface = {};
        surface.g = g;
        surface.kd = s.diffAlbedoAndRough.xyz;
        surface.kt = kt;
        surface.f0 = f0;
        surface.ior = factors.x;
        surface.transmission = factors.y;
        surface.coat = factors.z;
        surface.subsurface = factors.w;
        surface.material = asuint(s.normalAndMatId.w);
        surface.instance = asuint(s.geomNormalAndFlags.w) >> 5u;
        surface.motionX = motion.x;
        surface.motionY = motion.y;
        ((QualitySurface*)p.ndlGbuffer)[i] = surface;
    } else ((GBuffer*)p.ndlGbuffer)[i] = g;
    gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix] = albedo;
    gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix] = normal;
    gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix] = s.emissionAndObjId;
    gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix] = float4(motion, 0, 0);
}

// A sparse training ray may have sampled diffuse or transmission. A short
// geometry-only query in the mirror direction instead gives stable parallax.
// One query at most per 2x2 glossy block when the primary G-buffer changes.
float ndlCurvature(QualitySurface a, QualitySurface b) {
    float3 dp = b.g.position - a.g.position;
    if (b.g.depth <= 0 || a.instance != b.instance || a.material != b.material ||
        dot(a.g.normal,b.g.normal) < .98f || abs(b.g.depth-a.g.depth) > .02f*a.g.depth) return 0.f;
    return dot(b.g.normal-a.g.normal,dp)/max(dot(dp,dp),1e-10f);
}
float ndlVirtualDepth(float distance, float curvature, float cosine) {
    // Local spherical mirror. Reject folds near the focus of a concave surface.
    float denominator = 1.f + 2.f*distance*curvature/max(.25f,cosine);
    return denominator > .25f ? distance/denominator : 0.f;
}
float2 ndlProject(float3 point, float4 fwdTanX, float4 upTanY) {
    float z = dot(point,fwdTanX.xyz);
    float3 right = normalize(cross(fwdTanX.xyz,upTanY.xyz));
    return float2(.5f,-.5f)*float2(dot(point,right),dot(point,upTanY.xyz)) /
           (z*float2(fwdTanX.w,upTanY.w)) + .5f;
}
ReflectionGuide reflectionGuide(WavefrontParams* p, uint2 pix) {
    ReflectionGuide guide = {};
    uint i = pix.y*p.width+pix.x;
    QualitySurface* surfaces = (QualitySurface*)p.ndlGbuffer;
    QualitySurface a = surfaces[i];
    if (a.g.depth <= 0 || a.transmission > .01f || a.subsurface > .01f ||
        a.g.roughness >= .42f || any(a.g.emissive > 0.f)) return guide;
    float cosine = dot(a.g.normal,a.g.view);
    if (cosine < .1f) return guide;
    float3 position = a.g.position-p.ndlCameraWorld;
    RayDesc ray;
    ray.Origin = position + a.g.normal*1e-4f;
    ray.Direction = reflect(-a.g.view,a.g.normal);
    ray.TMin = 1e-4f;
    ray.TMax = p.camera.forwardAndFar.w;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)],RAY_FLAG_NONE,0xffu,tlasRay(ray, p.camera.originAndNear.xyz));
    while (query.Proceed()) {
        if (query.CandidateType()==CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(p.instances,p.meshes,p.materials,query.CandidateInstanceID(),
                            query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics()))
            query.CommitNonOpaqueTriangleHit();
    }
    if (query.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) return guide;
    guide.hitDistance=query.CommittedRayT();
    guide.confidence=saturate((.42f-a.g.roughness)/.22f);
    if (p.hasMotion==0u) return guide;
    float kx=pix.x+1<p.width ? ndlCurvature(a,surfaces[i+1]) : 0.f;
    float ky=pix.y+1<p.height ? ndlCurvature(a,surfaces[i+p.width]) : 0.f;
    float depth=ndlVirtualDepth(guide.hitDistance,.5f*(kx+ky),cosine);
    if (depth<=0.f) return (ReflectionGuide)0;
    float3 previous=position-p.camera.prevCameraDelta.xyz;
    float3 image=previous-a.g.view*depth;
    float4 fwd=p.camera.prevForwardAndTanX, up=p.camera.prevUpAndTanY;
    if (min(dot(previous,fwd.xyz),dot(image,fwd.xyz))<=1e-4f) return (ReflectionGuide)0;
    guide.delta=ndlProject(image,fwd,up)-ndlProject(previous,fwd,up);
    guide.confidence/=1.f+.25f*abs(kx-ky)*depth;
    return guide;
}
[shader("compute")]
[numthreads(8, 8, 1)]
void csNdlTrack(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint2 pix = tid.xy*2u;
    if (pix.x>=p.width || pix.y>=p.height) return;
    uint block = tid.y*((p.width+1u)/2u)+tid.x;
    ((ReflectionGuide*)p.ndlPrevious)[block] = reflectionGuide(p,pix);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csNdlTargets(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint i = tid.x;
    uint spp = ndlSpp(p);
    if (i >= p.ndlCount / spp) return;
    if ((p.flags & kNdlQuality) != 0u) {
        QualitySample target = {};
        target.pixel = ndlPixel(p, i);
        if (((QualitySurface*)p.ndlGbuffer)[target.pixel].g.depth > 0) {
            float3 d = 0, s = 0, t = 0, direct = 0;
            for (uint j = 0; j < spp; ++j) {
                WavefrontPathState st = p.pathStates[i * spp + j];
                float3 total = max(st.diffRadiance + st.specRadiance, float3(0));
                float3 through = clamp(float3(st.padPath0, st.padPath1, st.padPath2), float3(0), total);
                float3 diffuse = clamp(st.diffRadiance, float3(0), total - through);
                if (!all(isfinite(total + through + diffuse))) continue;
                d += diffuse;
                direct += clamp(st.directDiffuse, float3(0), diffuse);
                s += total - through - diffuse;
                t += through;
            }
            target.light.diffuse = d / float(spp);
            target.light.specular = s / float(spp);
            target.light.transmitted = t / float(spp);
            if (p.ndlDim != 0u) ((float3*)p.ndlDirect)[i] = direct / float(spp);
        } else if (p.ndlDim != 0u) {
            ((float3*)p.ndlDirect)[i] = float3(0);
        }
        ((QualitySample*)p.ndlSamples)[i] = target;
        return;
    }
    Sample sample = {};
    GBuffer g = ((GBuffer*)p.ndlGbuffer)[ndlPixel(p, i)];
    sample.surface = g;
    if (g.depth > 0.0) {
        // Combine independent paths before demodulation, clipping and training.
        // Each surface contributes exactly one target to the optimizer.
        float3 d = 0, s = 0;
        for (uint j = 0; j < spp; ++j) {
            WavefrontPathState st = p.pathStates[i * spp + j];
            d += st.diffRadiance;
            s += st.specRadiance;
        }
        // Undo exactly the factors used by CyNDL's composition. Never
        // ask the model to reproduce primary emission, which is added later.
        float3 kd = g.albedo * (1.0 - g.metallic);
        float3 ks = schlick(g);
        d = max(d / float(spp), float3(0));
        s = max(s / float(spp), float3(0));
        float3 diffuse = d / max(kd, float3(0.02));
        float3 spec = (s + max(d - kd * diffuse, float3(0))) / max(ks, float3(0.02));
        // Finite training targets protect the online network from rare outliers.
        sample.target.diffuseIncident = all(isfinite(diffuse)) ? min(diffuse, float3(32)) : float3(0);
        sample.target.specularRadiance = all(isfinite(spec)) ? min(spec, float3(96)) : float3(0);
    }
    ((Sample*)p.ndlSamples)[i] = sample;
}

// 32 bytes per pixel. The history precedes Cy3DGNE and CyNFI, so neither
// sharpening nor interpolated frames are fed back into the next prediction.
struct NdlHistory {
    float3 position;
    uint normal;
    float3 light;
    uint surface;
};

float3 stabilizeNdl(WavefrontParams* p, uint2 pix, uint i, GBuffer g, float3 light) {
    GpuPrimarySurface ps = p.primarySurfaces[i];
    uint instance = asuint(ps.geomNormalAndFlags.w) >> 5u;
    uint surface = instance * 0x9e3779b9u ^ asuint(ps.normalAndMatId.w);
    uint3 n = uint3(saturate(g.normal * .5 + .5) * 1023.0 + .5);
    uint packed = g.depth > 0 ? (n.x | (n.y << 10) | (n.z << 20)) : 0u;
    if (p.ndlPrevious != 0 && g.depth > 0) {
        float2 size = float2(p.width, p.height);
        float2 motion = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy * size;
        float2 xy = float2(pix) + motion;
        if (all(isfinite(xy)) && all(xy >= -.5) && all(xy < size - .5)) {
            // Validate each bilinear tap against the world-space hit. A newly
            // exposed surface must never inherit the old foreground colour.
            NdlHistory* prev = (NdlHistory*)p.ndlPrevious;
            float radius = max(.001, 2.5 * g.depth / float(p.height));
            float3 sum = 0;
            float coverage = 0;
            float2 base = floor(xy);
            [unroll] for (uint j = 0; j < 4; ++j) {
                float2 uv = base + float2(j & 1u, j >> 1u);
                float2 weight = 1.0 - abs(uv - xy);
                float w = weight.x * weight.y;
                if (w <= 0 || any(uv < 0) || any(uv >= size)) continue;
                NdlHistory tap = prev[uint(uv.y) * p.width + uint(uv.x)];
                if (tap.normal == 0 || tap.surface != surface) continue;
                float3 delta = tap.position - g.position;
                uint3 bits = uint3(tap.normal, tap.normal >> 10, tap.normal >> 20) & 1023u;
                float3 normal = float3(bits) * (2.0 / 1023.0) - 1.0;
                if (dot(delta, delta) > radius * radius || dot(g.normal, normal) < .97) continue;
                sum += w * tap.light;
                coverage += w;
            }
            if (coverage >= .5) {
                float3 old = sum / coverage;
                float change = length(log2(1.0 + max(light, 0.0)) - log2(1.0 + max(old, 0.0)));
                float speed = length(motion) * (1080.0 / float(p.height));
                float falloff = .1 + saturate(1.0 - 2.0 * g.roughness);
                float keep = .92 * coverage * exp2(-3.0 * change - falloff * speed);
                light = lerp(light, old, keep);
            }
        }
    }
    NdlHistory current = {g.position, packed, light, surface};
    ((NdlHistory*)p.ndlCurrent)[i] = current;
    return light;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNdlResolve(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) return;
    uint i = pix.y * p.width + pix.x;
    float3 hdr = ((Pixel*)p.ndlHdr)[i].litHDR;
    GBuffer g;
    float3 d, s;
    if ((p.flags & kNdlQuality) != 0u) {
        g = ((QualitySurface*)p.ndlGbuffer)[i].g;
        Radiance r = ((Radiance*)p.ndlLobes)[i];
        d = r.diffuse;
        s = r.specular + r.transmitted;
    } else {
        g = ((GBuffer*)p.ndlGbuffer)[i];
        Lobes l = ((Lobes*)p.ndlLobes)[i];
        d = g.albedo * (1.0 - g.metallic) * l.diffuseIncident;
        s = schlick(g) * l.specularRadiance;
    }
    if (!all(isfinite(hdr)) || !all(isfinite(d)) || !all(isfinite(s))) {
        d = s = float3(0);
        hdr = g.emissive;
    }
    if (p.ndlCurrent != 0 || p.ndlScreen != 0u) {
        // With a screen effect active, compare the exact same reconstructed
        // frame on both sides. The AOVs and neural targets stay unchanged.
        float3 resolved = hdr;
        if (p.ndlScreen != 0u) {
            if (p.ndlCurrent != 0) {
                float3 base = ((Pixel*)p.ndlCurrent)[i].litHDR;
                if (all(isfinite(base))) hdr = base;
            }
            resolved = ((Pixel*)p.ndlGuide)[i].litHDR;
            if (!all(isfinite(resolved))) resolved = hdr;
        } else if (p.ndlProbes != 0) {
            resolved = ((Pixel*)p.ndlCurrent)[i].litHDR;
            if (!all(isfinite(resolved))) resolved = hdr;
        } else {
            resolved = stabilizeNdl(p, pix, i, g, hdr);
        }
        gStorageTextures[NonUniformResourceIndex(p.ndlResolvedIndex)][pix] = float4(max(resolved, 0.0), 1);
    }
    gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix] = float4(hdr, 1);
    gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix] = float4(d, 1);
    gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix] = float4(s, 0);
    gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix] = float4(0);
    // CyNDL predicts total diffuse and specular, with no direct/indirect labels.
    storeProduction(p.production, pix, 1.0, p.primarySurfaces[i],
                    float3(0), float3(0), float3(0), float3(0));
}
