import rayxel.common.PrimaryRay;
import rayxel.common.Bindless;
import rayxel.common.RayXelScene;
import rayxel.material.OpenPbrBsdf;
import rayxel.material.MaterialSampling;
import rayxel.wavefront.WavefrontCommon;

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontIntersect(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint queueIdx = wavefrontQueueIndex(tid);
    uint activeCount = p.counters.activeRayCount;
    if (queueIdx >= activeCount) {
        return;
    }

    uint pathIdx = p.activeQueue[queueIdx];
    // The shadow rays of the previous bounce are adding their light to these paths: read the ray only.
    WavefrontPathState* st = &p.pathStates[pathIdx];
    if ((st.flags & kPathAlive) == 0u) {
        return;
    }

    RayDesc ray;
    ray.Origin = st.rayOrigin;
    ray.Direction = st.rayDir;
    ray.TMin = st.rayTMin;
    ray.TMax = p.camera.forwardAndFar.w;

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(ray, p.camera.originAndNear.xyz));

    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (acceptCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                                   q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        uint slot;
        InterlockedAdd(p.counters.missCount, 1u, slot);
        p.missQueue[slot] = pathIdx;
        return;
    }

    WavefrontHit hit;
    hit.pathIndex = pathIdx;
    hit.instanceIndex = q.CommittedInstanceID();
    hit.primitiveIndex = q.CommittedPrimitiveIndex();
    hit.frontFace = q.CommittedTriangleFrontFace() ? 1u : 0u;
    hit.bary = q.CommittedTriangleBarycentrics();
    hit.tHit = q.CommittedRayT();
    hit.pad0 = 0u;

    uint slot;
    InterlockedAdd(p.counters.surfaceHitCount, 1u, slot);
    p.hitQueue[slot] = hit;
}
