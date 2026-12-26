import rayxel.common.PrimaryRay;
import rayxel.common.Bindless;
import rayxel.common.RayXelScene;
import rayxel.material.OpenPbrBsdf;
import rayxel.material.MaterialSampling;
import rayxel.wavefront.WavefrontCommon;
import cynvc_common;

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

void traceShadow(WavefrontParams* p, uint idx, WavefrontShadowRay sr) {
    RayDesc ray;
    ray.Origin = sr.origin;
    ray.Direction = sr.dir;
    ray.TMin = 1e-4;
    ray.TMax = sr.tMax;

    RaytracingAccelerationStructure tlas =
        gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    // Objects without shadows only let the lights through. They hide the sky from every other ray, so also from this one.
    uint mask = (sr.meta & (1u << 18u)) != 0u ? 0u : (sr.meta & (1u << 19u)) != 0u ? 0xFFu : 0x7Fu;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, mask, tlasRay(ray, p.camera.originAndNear.xyz));

    float visibility = 1.0;
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (shadowCandidate(p.instances, p.meshes, p.materials, q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                                q.CandidateTriangleBarycentrics(), q.CandidateTriangleFrontFace(), visibility)) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    bool occluded = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    WavefrontNeuralParams* np = p.neural;

    if (!occluded) {
        sr.radiance *= visibility;
        sr.diffuseRadiance *= visibility;
        sr.localDirect *= visibility;
        p.pathStates[sr.pathIndex].radiance += sr.radiance;
        if ((sr.meta & (1u << 17u)) != 0u && (p.flags & kNdlQuality) != 0u) {
            p.pathStates[sr.pathIndex].padPath0 += sr.radiance.x;
            p.pathStates[sr.pathIndex].padPath1 += sr.radiance.y;
            p.pathStates[sr.pathIndex].padPath2 += sr.radiance.z;
        }
        p.pathStates[sr.pathIndex].diffRadiance += sr.diffuseRadiance;
        p.pathStates[sr.pathIndex].specRadiance += max(sr.radiance - sr.diffuseRadiance, float3(0.0));
        // meta carries the originating vertex. The path may already have advanced.
        if ((sr.meta & 0xFFu) == 0u) {
            p.pathStates[sr.pathIndex].directDiffuse += sr.diffuseRadiance;
            p.pathStates[sr.pathIndex].directSpecular += max(sr.radiance - sr.diffuseRadiance, float3(0.0));
        }
        if (sr.trainSlot != kInvalidTrainSlot && np != nullptr && np.trainHistory != nullptr) {
            uint bounceIdx = sr.meta & 0xFFu;
            if (bounceIdx < kMaxTrainPathVerts) {
                np.trainHistory[sr.trainSlot].vertices[bounceIdx].directRadiance += sr.localDirect;
            }
        }
    }

    // Record ground-truth binary visibility sample for CyNVC online BCE training
    if (np != nullptr && ((sr.meta & (1u << 16u)) != 0u) &&
        np.nvcTrainSamples != nullptr && np.nvcTrainCount != nullptr) {
        // Two vertices per pixel on average: keep the samples spread over the image.
        uint stride = max(max(np.trainStride, 1u), 2u * p.width * p.height / max(np.maxNvcTrainSamples, 1u));
        uint h = (sr.pathIndex * 2654435761u) ^ (np.frameSeed * 7919u) ^ idx;
        if ((h % stride) == 0u) {
            uint slot = 0u;
            InterlockedAdd(np.nvcTrainCount[0], 1u, slot);
            if (slot < np.maxNvcTrainSamples) {
                CynvcTrainSample s;
                s.shadingPos = sr.worldPos;
                s.clusterId = (sr.meta >> 8u) & 0xFFu;
                s.lightPos = float3(0.0);
                s.visibility = occluded ? 0.0 : visibility;
                np.nvcTrainSamples[slot] = s;
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontShadow(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint idx = wavefrontQueueIndex(tid);
    if (idx >= p.counters.shadowDispatchCount) {
        return;
    }

    WavefrontShadowRay sr = p.shadowQueue[idx];
    [loop]
    for (;;) {
        traceShadow(p, idx, sr);
        if ((sr.meta & (1u << 20u)) == 0u) break;
        sr = p.skyShadowQueue[idx];
    }
}
