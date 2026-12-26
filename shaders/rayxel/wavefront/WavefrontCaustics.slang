import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.common.RayXelScene;
import rayxel.common.PrimaryRay;
import rayxel.material.SlabInterface;
import rayxel.material.OpenPbrBsdf;
import rayxel.material.MaterialSampling;
import rayxel.wavefront.WavefrontCommon;
import cyncc;

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

float3 sampleConeUniform(float3 axis, float cosMax, float2 u, out float solidAngle) {
    solidAngle = kTwoPi * max(1.0 - cosMax, 1e-7);
    float cosTheta = lerp(cosMax, 1.0, u.x);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = kTwoPi * u.y;
    float3 t, b;
    buildOrthonormalBasis(axis, t, b);
    return normalize(t * (cos(phi) * sinTheta) + b * (sin(phi) * sinTheta) + axis * cosTheta);
}

// Cosine of the cone around a caster seen from a point, as used to aim the photons.
float casterCone(float3 from, float4 caster, out float3 axis) {
    float radius = max(caster.w * 1.04, 0.01);
    float3 to = caster.xyz - from;
    float dist = length(to);
    axis = to / max(dist, 1e-6);
    float sinMax = clamp(radius / max(dist, radius * 1.001), 0.0, 0.9999);
    return sqrt(max(0.0, 1.0 - sinMax * sinMax));
}

// Emits a specular caustic photon from an analytical light targeted toward specular casters
// and traces L -> S+ -> D paths depositing NccPhotonHit records into CyNCC's BDA photon buffer.
[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontTraceCausticPhotons(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    WavefrontNeuralParams* np = p.neural;
    if (np == nullptr || ((np.flags & kNeuralNccTrain) == 0u) || np.cynccData == 0ull) return;
    if (p.lightCount == 0u || np.nccCasterCount == 0u) return;

    uint photonIdx = tid.x;
    uint totalPhotons = np.nccPhotonCount;
    if (photonIdx >= totalPhotons) return;

    NccDeviceData nccData = cynccLoadDeviceData(np.cynccData);
    if (nccData.photons == 0ull || nccData.photonCount == 0ull) return;

    RngState rng = RngState(uint2(photonIdx & 0xFFFFu, photonIdx >> 16u), np.frameSeed * 37u + p.sampleIndex, 0xCAFEu);

    uint casterCount = min(np.nccCasterCount, 16u);
    uint pairCount = p.lightCount * casterCount;
    uint pairIdx = photonIdx % pairCount;
    uint lightIdx = pairIdx % p.lightCount;
    uint casterIdx = pairIdx / p.lightCount;

    GpuLight l = p.lights[lightIdx];
    float4 caster = np.nccCasters[casterIdx];
    float3 casterCenter = caster.xyz;
    float casterRadius = max(caster.w * 1.04, 0.01);

    uint lType = asuint(l.posAndType.w);
    float3 col = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
    uint photonsForPair = (totalPhotons + pairCount - 1u - pairIdx) / pairCount;
    float invN = 1.0 / float(max(photonsForPair, 1u));

    float3 ro = float3(0.0);
    float3 rd = float3(0.0, -1.0, 0.0);
    float3 flux = float3(0.0);

    if (lType == kLightAreaRect) {
        float w = max(l.tangentAndWidth.w, 1e-4);
        float h = max(l.bitangentAndHeight.w, 1e-4);
        float area = w * h;
        float2 uPos = rng.nextFloat2();
        ro = l.posAndType.xyz
           + l.tangentAndWidth.xyz * ((uPos.x - 0.5) * w)
           + l.bitangentAndHeight.xyz * ((uPos.y - 0.5) * h);
        float3 ln = normalize(l.dirAndRadius.xyz);
        // A two-sided light also emits from its back.
        if (l.extra.z > 0.5 && dot(ln, casterCenter - ro) < 0.0) ln = -ln;
        ro += ln * 2e-3;

        float3 toCaster = casterCenter - ro;
        float dist = length(toCaster);
        float3 axis = toCaster / max(dist, 1e-6);
        float sinMax = clamp(casterRadius / max(dist, casterRadius * 1.001), 0.0, 0.9999);
        float cosMax = sqrt(max(0.0, 1.0 - sinMax * sinMax));
        float solidAngle = 0.0;
        rd = sampleConeUniform(axis, cosMax, rng.nextFloat2(), solidAngle);
        float cosEmit = dot(rd, ln);
        if (cosEmit <= 1e-4) return;
        // Area emitter radiance Le: differential flux = Le * cosEmit * dA * dOmega
        flux = col * (area * cosEmit * solidAngle * invN);
    } else if (lType == kLightPoint) {
        ro = l.posAndType.xyz;
        float3 toCaster = casterCenter - ro;
        float dist = length(toCaster);
        float3 axis = toCaster / max(dist, 1e-6);
        float sinMax = clamp(casterRadius / max(dist, casterRadius * 1.001), 0.0, 0.9999);
        float cosMax = sqrt(max(0.0, 1.0 - sinMax * sinMax));
        float solidAngle = 0.0;
        rd = sampleConeUniform(axis, cosMax, rng.nextFloat2(), solidAngle);
        // Point light radiant intensity I = col [W/sr]: flux = I * dOmega
        flux = col * (solidAngle * invN);
    } else if (lType == kLightSpot) {
        ro = l.posAndType.xyz;
        float3 ln = normalize(l.dirAndRadius.xyz);
        float cosInner = clamp(l.extra.x, 0.0, 1.0);
        float cosOuter = clamp(l.extra.y, 0.0, 0.999);
        float3 toCaster = casterCenter - ro;
        float dist = length(toCaster);
        float3 axis = toCaster / max(dist, 1e-6);
        float sinMax = clamp(casterRadius / max(dist, casterRadius * 1.001), 0.0, 0.9999);
        float cosMax = sqrt(max(0.0, 1.0 - sinMax * sinMax));
        float solidAngle = 0.0;
        rd = sampleConeUniform(axis, cosMax, rng.nextFloat2(), solidAngle);
        float cosSpot = dot(rd, ln);
        if (cosSpot < cosOuter) return;
        float spotAtten = smoothstep(cosOuter, max(cosInner, cosOuter + 1e-4), cosSpot);
        flux = col * (spotAtten * solidAngle * invN);
    } else {
        // Directional: sample disk perpendicular to light dir covering the specular caster
        float3 dir = normalize(l.dirAndRadius.xyz);
        float3 lt, lb;
        buildOrthonormalBasis(dir, lt, lb);
        float2 u = rng.nextFloat2();
        float r = sqrt(u.x) * casterRadius;
        float phi = kTwoPi * u.y;
        // Start far away: what stands between the sun and the caster has to stop the photon.
        ro = casterCenter - dir * (casterRadius + 1000.0) + (lt * cos(phi) + lb * sin(phi)) * r;
        rd = dir;
        flux = col * (kPi * casterRadius * casterRadius * invN * cloudTransmission(*p.environment, casterCenter, -dir));
    }
    // Each caster gets its own photons. Where the beams overlap, share the flux between them.
    uint beams = 0u;
    for (uint i = 0u; i < casterCount; ++i) {
        float4 other = np.nccCasters[i];
        if (lType == kLightDirectional) {
            float3 offset = other.xyz - ro;
            offset -= rd * dot(offset, rd);
            float radius = max(other.w * 1.04, 0.01);
            beams += dot(offset, offset) <= radius * radius ? 1u : 0u;
        } else {
            float3 axis;
            float cosMax = casterCone(ro, other, axis);
            beams += dot(rd, axis) >= cosMax ? 1u : 0u;
        }
    }
    flux /= float(max(beams, 1u));

    if (!all(isfinite(flux)) || max(flux.x, max(flux.y, flux.z)) <= 1e-10) return;

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];

    bool hitSpecular = false;
    uint causticTypeFlag = 0u;

    for (uint bounce = 0u; bounce < 6u; ++bounce) {
        RayDesc ray;
        ray.Origin = ro;
        ray.Direction = rd;
        ray.TMin = 1e-4;
        ray.TMax = p.camera.forwardAndFar.w;

        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, p.camera.originAndNear.xyz));
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(),
                                q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return;
        }

        uint instIdx = q.CommittedInstanceID();
        uint primIdx = q.CommittedPrimitiveIndex();
        float2 b2 = q.CommittedTriangleBarycentrics();
        bool frontFace = q.CommittedTriangleFrontFace();

        GpuInstance inst = p.instances[instIdx];
        GpuMesh mesh = p.meshes[inst.meshIndex];
        uint i0 = mesh.indices[primIdx * 3u + 0u];
        uint i1 = mesh.indices[primIdx * 3u + 1u];
        uint i2 = mesh.indices[primIdx * 3u + 2u];
        GpuVertex v0 = mesh.vertices[i0];
        GpuVertex v1 = mesh.vertices[i1];
        GpuVertex v2 = mesh.vertices[i2];

        float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
        float3 pLocal = v0.position * bary.x + v1.position * bary.y + v2.position * bary.z;
        float3 nLocal = v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z;
        float3 posCamRel = cameraPoint(inst.modelMatrix, pLocal, p.camera.originAndNear.xyz);
        float3 posWorld = posCamRel + np.cameraWorld;

        float3 geomN = transformNormalInvTranspose(inst.invModelMatrix, cross(v1.position - v0.position, v2.position - v0.position));
        if (dot(geomN, -rd) < 0.0) geomN = -geomN;

        float3 N = transformNormalInvTranspose(inst.invModelMatrix, nLocal);
        if (dot(N, geomN) < 0.0) N = -N;
        float3 T, B;
        buildOrthonormalBasis(N, T, B);
        float3 wo = -rd;
        ensureShadingFrameFacesView(wo, N, T, B);

        uint matIdx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
        float2 uv = float2(v0.u, v0.v) * bary.x + float2(v1.u, v1.v) * bary.y + float2(v2.u, v2.v) * bary.z;
        // Same textured parameters as the paths, so both sides agree on what is a caster.
        GpuMaterial mat = resolveMaterialTextures(p.materials[matIdx], uv, N, T, B, 0.0).mat;
        float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
        float roughness = clamp(mat.baseParams.y, 0.0, 1.0);
        float transW = clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0);

        bool isSpecularCaster = (transW > 0.3) || (metallic > 0.8 && roughness < 0.06);
        if (!frontFace && transW > 0.0) flux *= exp(-computeBeerLambertSigmaA(mat) * q.CommittedRayT());

        if ((mat.surfaceFlags & 8u) != 0u && transW > 0.0) {
            // Light crosses this sheet without bending: neither a caster nor the receiver.
            flux *= transW;
            ro = offsetRayOrigin(posCamRel, geomN, -1.0);
            continue;
        }
        if (!hitSpecular) flux *= lightFalloff(l, posCamRel, true);

        if (!isSpecularCaster) {
            // Deposit caustic photon if we passed through >= 1 specular caster (L S+ D)
            if (hitSpecular && cynccIsInsideAabb(posWorld, nccData.space)) {
                uint slot = 0u;
                InterlockedAdd(((uint*)nccData.photonCount)[0], 1u, slot);
                if (slot < nccData.maxPhotons) {
                    NccPhotonHit ph;
                    ph.worldPos = posWorld;
                    ph.flags = CYNCC_PHOTON_FLAG_VALID | causticTypeFlag;
                    ph.surfaceNormal = N;
                    ph.pad0 = 0.0;
                    ph.fluxRGB = flux;
                    ph.pad1 = 0.0;
                    ((NccPhotonHit*)nccData.photons)[slot] = ph;
                }
            }
            return;
        }

        // Specular bounce (refractive glass or smooth metal)
        hitSpecular = true;
        causticTypeFlag |= (transW > 0.3) ? CYNCC_PHOTON_FLAG_REFRACTIVE : CYNCC_PHOTON_FLAG_REFLECTIVE;

        OpenPbrSlab slab;
        slab.mat = mat;
        BsdfSample bs = slab.sampleWithSide(wo, N, T, B, rng.nextFloat2(), rng.nextFloat(), frontFace);
        if (bs.pdf <= 1e-7 || !all(isfinite(bs.weight)) ||
            max(bs.weight.x, max(bs.weight.y, bs.weight.z)) <= 1e-7) {
            return;
        }

        flux *= bs.weight;
        ro = offsetRayOrigin(posCamRel, geomN, bs.isTransmission ? -1.0 : 1.0);
        rd = normalize(bs.wi);
    }
}
