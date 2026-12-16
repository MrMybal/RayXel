import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.common.RayXelScene;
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
        ro = casterCenter - dir * (casterRadius + 0.5) + (lt * cos(phi) + lb * sin(phi)) * r;
        rd = dir;
        flux = col * (kPi * casterRadius * casterRadius * invN);
    }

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
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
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
        float3 posCamRel = mulMat4Point(inst.modelMatrix, pLocal);
        float3 posWorld = posCamRel + np.cameraWorld;

        float3 p0w = mulMat4Point(inst.modelMatrix, v0.position);
        float3 p1w = mulMat4Point(inst.modelMatrix, v1.position);
        float3 p2w = mulMat4Point(inst.modelMatrix, v2.position);
        float3 geomN = normalize(cross(p1w - p0w, p2w - p0w));
        if (dot(geomN, -rd) < 0.0) geomN = -geomN;

        float3 N = transformNormalInvTranspose(inst.invModelMatrix, nLocal);
        if (dot(N, geomN) < 0.0) N = -N;
        float3 T, B;
        buildOrthonormalBasis(N, T, B);
        float3 wo = -rd;
        ensureShadingFrameFacesView(wo, N, T, B);

        uint matIdx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
        GpuMaterial mat = p.materials[matIdx];
        float metallic = clamp(mat.baseParams.x, 0.0, 1.0);
        float roughness = clamp(mat.baseParams.y, 0.0, 1.0);
        float transW = clamp(mat.diffuseAndSubsurface.y, 0.0, 1.0);

        bool isSpecularCaster = (transW > 0.3) || (metallic > 0.8 && roughness < 0.06);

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
