module RandomWalk;

import rayxel.common.Sampling;
import rayxel.common.Bindless;
import rayxel.common.RayXelScene;
import rayxel.common.SurfaceFrame;
import rayxel.material.OpenPbrBsdf;
import rayxel.wavefront.WavefrontCommon;

// Homogeneous, isotropic random walk inside one watertight mesh. Sample a
// mixture of the three free-flight distributions and apply its RGB likelihood
// ratio at both volume collisions and boundary exits. Distances are in metres.
public bool walkSubsurface(uint tlasIndex, float3 cameraInTlas, GpuInstance* instances, GpuMesh* meshes,
                           uint instanceID, float3 albedo, float3 radius,
                           inout RngState rng, inout float3 pos, inout float3 geomN,
                           inout float3 N, inout float3 weight) {
    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(tlasIndex)];
    float3 sigma = 1.0 / max(radius, float3(1e-4));
    // Invert the two-flux diffuse reflectance approximation.
    float3 loss = (1.0 - albedo) / (1.0 + albedo);
    float3 scatter = 1.0 - loss * loss;
    float3 t, b;
    buildOrthonormalBasis(-geomN, t, b);
    float pdf;
    float3 local = sampleCosineHemisphere(rng.nextFloat2(), pdf);
    float3 dir = local.x * t + local.y * b - local.z * geomN;
    pos = offsetRayOrigin(pos, geomN, -1.0);

    // A hard upper bound also covers malformed or open meshes.
    [loop]
    for (uint step = 0u; step < 96u; ++step) {
        float3 prob = weight / max(weight.x + weight.y + weight.z, 1e-12);
        float u = rng.nextFloat();
        float extinction = u < prob.r ? sigma.r : (u < prob.r + prob.g ? sigma.g : sigma.b);
        float dist = -log(1.0 - rng.nextFloat()) / extinction;
        RayDesc ray;
        ray.Origin = pos;
        ray.Direction = dir;
        ray.TMin = 0.0;
        ray.TMax = max(dist, 1e-8);
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, cameraInTlas));
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                q.CandidateInstanceID() == instanceID) q.CommitNonOpaqueTriangleHit();
        }
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            if (q.CommittedInstanceID() != instanceID) return false;
            float hitT = q.CommittedRayT();
            float3 tr = exp(-sigma * hitT);
            weight *= tr / max(dot(prob, tr), 1e-20);
            pos += dir * hitT;
            GpuInstance inst = instances[instanceID];
            GpuMesh mesh = meshes[inst.meshIndex];
            uint i = 3u * q.CommittedPrimitiveIndex();
            GpuVertex v0 = mesh.vertices[mesh.indices[i]];
            GpuVertex v1 = mesh.vertices[mesh.indices[i + 1u]];
            GpuVertex v2 = mesh.vertices[mesh.indices[i + 2u]];
            float2 uv = q.CommittedTriangleBarycentrics();
            float3 n = v0.normal * (1.0 - uv.x - uv.y) + v1.normal * uv.x + v2.normal * uv.y;
            geomN = transformNormalInvTranspose(inst.invModelMatrix,
                cross(v1.position - v0.position, v2.position - v0.position));
            if (dot(geomN, dir) < 0.0) geomN = -geomN;
            N = dot(n,n) > 1e-8 ? transformNormalInvTranspose(inst.invModelMatrix, n) : geomN;
            if (dot(N, geomN) < 0.0) N = -N;
            return true;
        }

        float3 density = sigma * exp(-sigma * dist);
        weight *= scatter * density / max(dot(prob, density), 1e-20);
        float survive = min(max(weight.r, max(weight.g, weight.b)), 1.0);
        if (survive < 1e-7 || rng.nextFloat() >= survive) return false;
        weight /= survive;
        pos += dir * dist;
        float z = 2.0 * rng.nextFloat() - 1.0;
        float phi = kTwoPi * rng.nextFloat();
        float r = sqrt(max(1.0 - z*z, 0.0));
        dir = float3(r * cos(phi), r * sin(phi), z);
    }
    return false;
}

// Both integrators use the same local/exit mixture. The random walk is confined
// to one closed diffuse object and never replaces specular surface reflection.
public bool permitsWalk(GpuMaterial mat, bool frontFace) {
    return frontFace && mat.diffuseAndSubsurface.z > 0.0 && mat.diffuseAndSubsurface.w > 0.0 &&
           mat.diffuseAndSubsurface.y <= 0.0 && mat.baseParams.x <= 0.0 &&
           mat.thinFilmParams.z <= 0.0 && mat.fuzzColorWeight.w == 0.0;
}

public bool scatterSubsurface(uint tlasIndex, float3 cameraInTlas, GpuInstance* instances, GpuMesh* meshes, uint instanceID,
                               inout OpenPbrSlab slab, inout RngState rng, inout float3 throughput,
                               inout float3 pos, inout float3 geomN, inout float3 n,
                               inout float3 wo, inout float3 t, inout float3 b) {
    float sss = saturate(slab.mat.diffuseAndSubsurface.z);
    float entry = 1.0 - slab.dielectricSpecAlbedo(saturate(dot(n, wo)), max(saturate(slab.mat.baseParams.y), 0.04));
    float prob = clamp(sss * entry, 0.01, 0.9);
    slab.mat.diffuseAndSubsurface.z = 0.0;
    if (rng.nextFloat() < prob) {
        float3 weight = float3(1.0);
        float3 radius = slab.mat.diffuseAndSubsurface.w * max(slab.mat.absorptionAndThinFilm.rgb, 0.01);
        float3 base = saturate(slab.mat.baseColorWeight.rgb * slab.mat.baseColorWeight.w);
        if (!walkSubsurface(tlasIndex, cameraInTlas, instances, meshes, instanceID, base, radius, rng, pos, geomN, n, weight))
            return false;
        throughput *= weight * (entry * sss / prob);
        buildOrthonormalBasis(n, t, b);
        wo = n;
        slab.mat.baseColorWeight = float4(1.0);
        slab.mat.specularColorWeight.w = 0.0;
        slab.mat.diffuseAndSubsurface.x = 0.0;
    } else {
        throughput /= (1.0 - prob);
        slab.mat.baseColorWeight.w *= (1.0 - sss);
    }
    return true;
}
