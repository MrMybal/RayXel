module PrimaryRay;

import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.common.RayXelScene;
import rayxel.material.SlabInterface;
import rayxel.material.OpenPbrBsdf;
import rayxel.material.MaterialSampling;
import rayxel.wavefront.WavefrontCommon;

float2 projectToPrevNdcRestir(GpuCamera cam, float3 posInPrevCamSpace) {
    float3 prevFwd = cam.prevForwardAndTanX.xyz;
    float3 prevUp = cam.prevUpAndTanY.xyz;
    float3 prevRight = normalize(cross(prevFwd, prevUp));
    float z = dot(posInPrevCamSpace, prevFwd);
    if (z <= 1e-4) return float2(8.0); // behind the previous camera: no history, not the screen centre
    float x = dot(posInPrevCamSpace, prevRight) / max(z * cam.prevForwardAndTanX.w, 1e-5);
    float y = dot(posInPrevCamSpace, prevUp) / max(z * cam.prevUpAndTanY.w, 1e-5);
    return float2(x, y);
}

public bool acceptCandidate(GpuInstance* instances, GpuMesh* meshes, GpuMaterial* materials,
                             uint instIdx, uint primIdx, float2 b2) {
    GpuInstance inst = instances[instIdx];
    GpuMesh mesh = meshes[inst.meshIndex];
    uint matIdx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
    return alphaCandidate(mesh, materials[matIdx], primIdx, b2);
}

bool alphaCandidate(GpuMesh mesh, GpuMaterial mat, uint primIdx, float2 b2) {
    if ((mat.surfaceFlags & kMaterialFlagAlphaMasked) == 0u) {
        return true;
    }
    uint i0 = mesh.indices[primIdx * 3u + 0u];
    uint i1 = mesh.indices[primIdx * 3u + 1u];
    uint i2 = mesh.indices[primIdx * 3u + 2u];
    float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
    float2 uv0 = float2(mesh.vertices[i0].u, mesh.vertices[i0].v);
    float2 uv1 = float2(mesh.vertices[i1].u, mesh.vertices[i1].v);
    float2 uv2 = float2(mesh.vertices[i2].u, mesh.vertices[i2].v);
    float2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    return materialAlphaTestPasses(mat, uv, 0.0);
}

// Return true only for fully opaque blockers. With straight transmission
// the product of coverage along the segment is independent of traversal order.
public bool shadowCandidate(GpuInstance* instances, GpuMesh* meshes, GpuMaterial* materials,
                             uint id, uint tri, float2 b, bool front, inout float weight) {
    GpuInstance inst = instances[id];
    GpuMesh mesh = meshes[inst.meshIndex];
    GpuMaterial mat = materials[mesh.triMaterials != nullptr ? mesh.triMaterials[tri] : inst.materialIndex];
    if ((mat.surfaceFlags & 8u) == 0u)
        return alphaCandidate(mesh, mat, tri, b);
    if (!front && (mat.surfaceFlags & 16u) != 0u) return false;
    float transmittance = mat.diffuseAndSubsurface.y;
    if ((mat.surfaceFlags & 4u) != 0u && mat.albedoTexIndex != 0xFFFFFFFFu && mat.samplerIndex != 0xFFFFFFFFu) {
        GpuVertex v0 = mesh.vertices[mesh.indices[tri*3u]];
        GpuVertex v1 = mesh.vertices[mesh.indices[tri*3u+1u]];
        GpuVertex v2 = mesh.vertices[mesh.indices[tri*3u+2u]];
        float2 uv = float2(v0.u,v0.v)*(1.0-b.x-b.y) + float2(v1.u,v1.v)*b.x + float2(v2.u,v2.v)*b.y;
        transmittance = 1.0 - gSampledTextures[NonUniformResourceIndex(mat.albedoTexIndex)]
            .SampleLevel(gSamplers[NonUniformResourceIndex(mat.samplerIndex)], uv, 0.0).a;
    }
    weight *= saturate(transmittance);
    return weight <= 0.0;
}

// Used both by ReSTIR and the full-resolution guides of joint reconstruction.
float2 sampleConcentricDisk(float2 u) {
    float2 off = 2.0 * u - 1.0;
    if (off.x == 0.0 && off.y == 0.0) return float2(0.0);
    float r, theta;
    if (abs(off.x) > abs(off.y)) {
        r = off.x;
        theta = (kPi * 0.25) * (off.y / off.x);
    } else {
        r = off.y;
        theta = (kPi * 0.5) - (kPi * 0.25) * (off.x / off.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// A separate sequence keeps the lens identical for all candidates at one pixel,
// including sparse training rays and their corresponding primary surface.
public void focusRay(GpuCamera cam, uint2 pixel, uint frame, inout float3 ro, inout float3 rd) {
    if (cam.dofParams.x <= 0) return;
    RngState rng = RngState(pixel, 0u, 0x4C45u);
    float2 u = frac(rng.nextFloat2() + float(frame & 65535u) * float2(.754877666, .569840291));
    float2 lens = sampleConcentricDisk(u) * cam.dofParams.x;
    float3 offset = cam.rightAndTanHalfX.xyz * lens.x + cam.upAndTanHalfY.xyz * lens.y;
    float t = cam.dofParams.y / max(dot(rd, cam.forwardAndFar.xyz), 1e-5);
    ro += offset;
    rd = normalize(rd * t - offset);
}

// Project a screen pixel onto the world triangle and compare its UV area
// with one texel. Restrict this to the tiled maps with complete mip chains.
public float terrainMip(GpuMaterial m, GpuCamera cam, uint height, float3 pos,
                        float3 e1, float3 e2, GpuVertex a, GpuVertex b, GpuVertex c) {
    if ((m.surfaceFlags & 64u) == 0u || m.albedoTexIndex == 0xFFFFFFFFu) return 0.0;
    uint tw, th;
    gSampledTextures[NonUniformResourceIndex(m.albedoTexIndex)].GetDimensions(tw, th);
    float z = max(0.0, dot(pos, cam.forwardAndFar.xyz));
    float pixel = 2.0 * z * cam.upAndTanHalfY.w / float(max(1u, height));
    float uvArea = abs((b.u-a.u)*(c.v-a.v) - (c.u-a.u)*(b.v-a.v));
    float projected = abs(dot(pos, cross(e1, e2)));
    float area = pixel * pixel * z * uvArea * float(tw * th) / max(projected, 1e-12);
    return 0.5 * log2(max(1.0, area));
}

public GpuPrimarySurface tracePrimaryWithMaterial(GpuCamera cam, uint height, float2 uv, uint2 lensPixel, uint lensFrame, uint tlasIndex,
                                      GpuMesh* meshes, GpuInstance* instances, GpuMaterial* materials,
                                      GpuLight* lights, uint lightCount, GpuEnvironment* environment,
                                      uint hasMotion, out float4 albedo, out float4 normalDepth, out float2 motion,
                                      out float4 factors, out float3 kt, out float3 f0) {
    factors = float4(1,0,0,0);
    kt = f0 = float3(0);
    motion = float2(0.0);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float3 ro = float3(0.0);
    float3 rd = normalize(
        cam.forwardAndFar.xyz +
        cam.rightAndTanHalfX.xyz * (ndc.x * cam.rightAndTanHalfX.w) +
        cam.upAndTanHalfY.xyz * (ndc.y * cam.upAndTanHalfY.w));

    focusRay(cam, lensPixel, lensFrame, ro, rd);
    GpuPrimarySurface ps;
    ps.posAndDepth = float4(0.0);
    ps.normalAndMatId = float4(0.0);
    ps.diffAlbedoAndRough = float4(0.0);
    ps.specAlbedoAndMeta = float4(0.0);
    ps.emissionAndObjId = float4(0.0);
    ps.geomNormalAndFlags = float4(0.0);

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(tlasIndex)];
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = cam.originAndNear.w;
    ray.TMax = cam.forwardAndFar.w;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, cam.originAndNear.xyz));
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (acceptCandidate(instances, meshes, materials, q.CandidateInstanceID(),
                                q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
                q.CommitNonOpaqueTriangleHit();
        }
    }

    float tMaxHit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() : cam.forwardAndFar.w;
    AreaLightHit alh = intersectAreaLights(lights, lightCount, ro, rd, tMaxHit, true, false, true);
    if (alh.hit) {
        ps.emissionAndObjId = float4(alh.radiance, 0.0);
        albedo = float4(1.0);
        normalDepth = float4(-rd, alh.t);
        return ps;
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        float3 envRad = evalEnvironment(*environment, rd, true);
        ps.emissionAndObjId = float4(envRad, 0.0);
        albedo = float4(0.0, 0.0, 0.0, 1.0);
        normalDepth = float4(0.0, 0.0, 0.0, cam.forwardAndFar.w);
        return ps;
    }

    uint instIdx = q.CommittedInstanceID();
    uint primIdx = q.CommittedPrimitiveIndex();
    float2 b2 = q.CommittedTriangleBarycentrics();
    bool frontFace = q.CommittedTriangleFrontFace();
    float tHit = q.CommittedRayT();

    GpuInstance inst = instances[instIdx];
    GpuMesh mesh = meshes[inst.meshIndex];
    uint i0 = mesh.indices[primIdx * 3u + 0u];
    uint i1 = mesh.indices[primIdx * 3u + 1u];
    uint i2 = mesh.indices[primIdx * 3u + 2u];
    GpuVertex v0 = mesh.vertices[i0];
    GpuVertex v1 = mesh.vertices[i1];
    GpuVertex v2 = mesh.vertices[i2];

    float3 bary = float3(1.0 - b2.x - b2.y, b2.x, b2.y);
    float3 pLocal = v0.position * bary.x + v1.position * bary.y + v2.position * bary.z;
    float3 nLocal = v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z;
    float4 tLocal = v0.tangent * bary.x + v1.tangent * bary.y + v2.tangent * bary.z;
    float2 texUv = float2(v0.u, v0.v) * bary.x + float2(v1.u, v1.v) * bary.y + float2(v2.u, v2.v) * bary.z;

    float3 posCamRel = cameraPoint(inst.modelMatrix, pLocal, cam.originAndNear.xyz);
    float3 e1 = v1.position - v0.position, e2 = v2.position - v0.position;
    float3 geomN = transformNormalInvTranspose(inst.invModelMatrix, cross(e1, e2));
    if (dot(geomN, -rd) < 0.0) geomN = -geomN;

    float3 dpdu, dpdv;
    bool uvValid = computeTriangleUvDerivatives(v0.position, v1.position, v2.position,
                                                float2(v0.u, v0.v), float2(v1.u, v1.v),
                                                float2(v2.u, v2.v), dpdu, dpdv);
    float3 N, T, B;
    bool hasTangent = (abs(tLocal.w) > 0.5) && (dot(tLocal.xyz, tLocal.xyz) > 1e-6);
    buildWorldShadingFrame(inst.modelMatrix, inst.invModelMatrix, nLocal, tLocal.xyz,
                           hasTangent, dpdu, dpdv, uvValid, N, T, B);
    if (dot(N, geomN) < 0.0) flipShadingFrame(N, T, B);
    float3 wo = -rd;
    ensureShadingFrameFacesView(wo, N, T, B);

    uint matIdx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[primIdx] : inst.materialIndex;
    float mip = terrainMip(materials[matIdx], cam, height, posCamRel, mulMat4Dir(inst.modelMatrix, e1), mulMat4Dir(inst.modelMatrix, e2), v0,v1,v2);
    ResolvedSurfaceMaterial surf = resolveMaterialTextures(materials[matIdx], texUv, N, T, B, mip);
    N = surf.normal;
    ensureShadingFrameFacesView(wo, N, T, B);

    float3 baseCol = clamp(surf.mat.baseColorWeight.rgb * surf.mat.baseColorWeight.w, float3(0.0), float3(1.0));
    float metallic = clamp(surf.mat.baseParams.x, 0.0, 1.0);
    float roughness = clamp(surf.mat.baseParams.y, 0.0, 1.0);
    float transW = clamp(surf.mat.diffuseAndSubsurface.y, 0.0, 1.0);
    float coatW = clamp(surf.mat.thinFilmParams.z, 0.0, 1.0);
    float sssW = clamp(surf.mat.diffuseAndSubsurface.z, 0.0, 1.0);
    float ior = max(1.01, surf.mat.baseParams.z);
    factors = float4(ior, transW, coatW, sssW);
    kt = (1.0 - metallic) * transW * saturate(surf.mat.absorptionAndThinFilm.rgb);
    float r0 = (ior - 1.0) / (ior + 1.0);
    float3 dielectric = r0 * r0 * saturate(surf.mat.specularColorWeight.rgb * surf.mat.specularColorWeight.w);
    f0 = lerp(dielectric, baseCol, metallic);
    float coatIor = max(1.01, surf.mat.coatColorIor.w);
    float rc = (coatIor - 1.0) / (coatIor + 1.0);
    f0 = lerp(f0, float3(1), coatW * rc * rc);
    float3 diffAlb = baseCol * (1.0 - metallic) * (1.0 - transW);
    // Particles have no base colour. Keep their coverage here for the passes that only read this buffer.
    if ((surf.mat.surfaceFlags & 32u) != 0u) diffAlb = float3(1.0 - transW);
    float3 specAlb = max(lerp(float3(0.04), baseCol, metallic), float3(0.04) * coatW + transW * baseCol);
    OpenPbrSlab slab; slab.mat = surf.mat;
    float3 em = slab.emission();

    float2 curUv = uv;
    if (cam.dofParams.x > 0.0) {
        // A ray through the lens does not meet the surface on the axis of its pixel.
        float z = max(dot(posCamRel, cam.forwardAndFar.xyz), 1e-5);
        curUv = 0.5 + float2(dot(posCamRel, cam.rightAndTanHalfX.xyz) / cam.rightAndTanHalfX.w,
                             -dot(posCamRel, cam.upAndTanHalfY.xyz) / cam.upAndTanHalfY.w) * (0.5 / z);
    }
    float3 prevPos = cameraPoint(inst.prevModelMatrix, pLocal, cam.prevOrigin.xyz);
    float2 prevNdc = projectToPrevNdcRestir(cam, prevPos);
    float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    motion = hasMotion != 0u ? prevUv - curUv : float2(0.0);

    uint matClass = (metallic > 0.5) ? 1u : ((sssW > 0.1) ? 2u : 0u);
    // Retain the TLAS instance separately from the artist-assigned object ID.
    uint psFlags = (frontFace ? 1u : 0u) | ((matClass & 0xFu) << 1u) | (instIdx << 5u);

    ps.posAndDepth = float4(posCamRel, tHit);
    ps.normalAndMatId = float4(N, asfloat(matIdx));
    ps.diffAlbedoAndRough = float4(diffAlb, roughness);
    ps.specAlbedoAndMeta = float4(specAlb, metallic);
    ps.emissionAndObjId = float4(em, asfloat(inst.objectId));
    ps.geomNormalAndFlags = float4(geomN, asfloat(psFlags));
    albedo = float4(baseCol, roughness);
    normalDepth = float4(N, tHit);
    return ps;
}
public GpuPrimarySurface tracePrimary(GpuCamera cam, uint height, float2 uv, uint2 lensPixel, uint lensFrame, uint tlasIndex,
                                      GpuMesh* meshes, GpuInstance* instances, GpuMaterial* materials,
                                      GpuLight* lights, uint lightCount, GpuEnvironment* environment,
                                      uint hasMotion, out float4 albedo, out float4 normalDepth, out float2 motion) {
    float4 factors; float3 kt, f0;
    return tracePrimaryWithMaterial(cam, height, uv, lensPixel, lensFrame, tlasIndex, meshes, instances, materials, lights, lightCount,
                                    environment, hasMotion, albedo, normalDepth, motion, factors, kt, f0);
}
