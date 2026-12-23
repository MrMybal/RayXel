import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.common.RayXelScene;
import rayxel.wavefront.WavefrontCommon;
import cynrc;
import cynpg_math;
import cynvc_common;

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

// Populates batched CyNPG & CyNVC queries directly from the Wavefront hitQueue
// before invoking CyNNL's fast CoopVec/CoopMat indirect inference passes.
[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontPrepNeuralQueries(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    WavefrontNeuralParams* np = p.neural;
    if (np == nullptr) return;

    uint idx = wavefrontQueueIndex(tid);
    if (idx >= p.counters.surfaceHitCount) return;

    WavefrontHit hit = p.hitQueue[idx];
    WavefrontPathState st = p.pathStates[hit.pathIndex];
    GpuInstance inst = p.instances[hit.instanceIndex];
    GpuMesh mesh = p.meshes[inst.meshIndex];

    uint i0 = mesh.indices[hit.primitiveIndex * 3u + 0u];
    uint i1 = mesh.indices[hit.primitiveIndex * 3u + 1u];
    uint i2 = mesh.indices[hit.primitiveIndex * 3u + 2u];
    GpuVertex v0 = mesh.vertices[i0];
    GpuVertex v1 = mesh.vertices[i1];
    GpuVertex v2 = mesh.vertices[i2];

    float3 bary = float3(1.0 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    float3 pLocal = v0.position * bary.x + v1.position * bary.y + v2.position * bary.z;
    float3 nLocal = v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z;

    float3 posCamRel = cameraPoint(inst.modelMatrix, pLocal, p.camera.originAndNear.xyz);
    float3 posWorld = posCamRel + np.cameraWorld;
    float3 N = transformNormalInvTranspose(inst.invModelMatrix, nLocal);
    if (dot(N, -st.rayDir) < 0.0) {
        N = -N;
    }

    if ((np.flags & kNeuralNpg) != 0u && np.npgQueries != nullptr) {
        CynpgQuery q;
        q.position = posWorld;
        q.reserved0 = 0.0;
        q.normal = N;
        q.roughness = 0.5;
        np.npgQueries[idx] = q;
    }

    if ((np.flags & kNeuralNvc) != 0u && np.nvcQueries != nullptr) {
        CynvcQuery q;
        q.shadingPos = posWorld;
        q.clusterId = 0u;
        q.lightPos = float3(0.0);
        q.flags = 0u;
        np.nvcQueries[idx] = q;
    }
}

// Back-propagates completed training paths into exact CyNRC training suffixes
// and exact CyNPG directional training samples (zero throughput division, zero NaNs).
[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontFinalizeTraining(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    WavefrontNeuralParams* np = p.neural;
    if (np == nullptr || np.trainHistory == nullptr || np.trainHistoryCount == nullptr) return;

    uint count = min(np.trainHistoryCount[0], np.maxTrainPaths);
    uint idx = tid.x;
    if (idx >= count) return;

    WavefrontTrainHistory* h = &np.trainHistory[idx];
    uint vCount = min(h.vertexCount, kMaxTrainPathVerts);
    if (vCount == 0u) return;

    // 1. Emit CyNRC training suffix record + vertices via BDA NrcDeviceData
    if ((np.flags & kNeuralNrcTrain) != 0u && np.cynrcData != 0ull) {
        NrcDeviceData d = cynrcLoadDeviceData(np.cynrcData);
        if (d.trainVertices != 0ull && d.trainVertexCount != 0ull &&
            d.trainRecords != 0ull && d.trainRecordCount != 0ull) {
            uint vBase = 0u;
            InterlockedAdd(((uint*)d.trainVertexCount)[0], vCount, vBase);
            if (vBase + vCount <= d.maxTrainVertices) {
                NrcTrainVertex* dstVerts = (NrcTrainVertex*)d.trainVertices;
                for (uint k = 0u; k < vCount; ++k) {
                    WavefrontTrainVertex src = h.vertices[k];
                    NrcTrainVertex nv;
                    nv.position = src.posWorld;
                    nv.roughness = src.roughness;
                    nv.viewDir = src.wo;
                    nv.flags = CYNRC_VERTEX_FLAG_VALID;
                    if (k + 1u == vCount && (src.flags & kTrainVertHasNext) != 0u) {
                        nv.flags |= CYNRC_VERTEX_FLAG_TERMINAL;
                    }
                    nv.normal = src.normal;
                    nv.pad0 = 0.0;
                    nv.diffuseAlbedo = src.diffuseAlbedo;
                    nv.pad1 = 0.0;
                    nv.specularAlbedo = src.specularAlbedo;
                    nv.pad2 = 0.0;
                    float3 dirRad = all(isfinite(src.directRadiance)) ? max(src.directRadiance, float3(0.0)) : float3(0.0);
                    float3 bTp = all(isfinite(src.bounceThroughput)) ? max(src.bounceThroughput, float3(0.0)) : float3(0.0);
                    // The integrator adds the emission of a queried surface itself. The cache only
                    // learns the light it scatters, including the emission of the next surface.
                    if (k + 1u < vCount) {
                        WavefrontTrainVertex next = h.vertices[k + 1u];
                        dirRad += bTp * float3(next.emissionR, next.emissionG, next.emissionB);
                    }
                    // Include tail environment radiance on the last vertex when path escaped to sky
                    if (k + 1u == vCount && (src.flags & kTrainVertHasNext) != 0u && any(h.tailEnvRadiance > float3(0.0))) {
                        dirRad += bTp * h.tailEnvRadiance;
                    }
                    nv.directRadiance = dirRad;
                    nv.pad3 = 0.0;
                    nv.bounceThroughput = bTp;
                    nv.pad4 = 0.0;
                    dstVerts[vBase + k] = nv;
                }

                uint rSlot = 0u;
                InterlockedAdd(((uint*)d.trainRecordCount)[0], 1u, rSlot);
                if (rSlot < d.maxTrainRecords) {
                    NrcTrainRecord rec;
                    rec.vertexOffset = vBase;
                    rec.vertexCount = vCount;
                    rec.terminalVertex = vBase + vCount - 1u;
                    // Paths run to their end, so the last vertex needs no bootstrap from the cache.
                    rec.flags = 0u;
                    ((NrcTrainRecord*)d.trainRecords)[rSlot] = rec;
                }
            }
        }
    }

    // 2. Emit CyNPG directional training samples by walking backwards along the path
    if ((np.flags & kNeuralNpgTrain) != 0u && np.npgTrainSamples != nullptr && np.npgTrainCount != nullptr) {
        float3 L_in = all(isfinite(h.tailEnvRadiance)) ? max(h.tailEnvRadiance, float3(0.0)) : float3(0.0);
        for (int k = int(vCount) - 1; k >= 0; --k) {
            WavefrontTrainVertex v = h.vertices[k];
            bool nonDelta = ((v.flags & kTrainVertDelta) == 0u) && ((v.flags & kTrainVertHasNext) != 0u);
            if (nonDelta && v.wiPdf > 1e-6 && all(isfinite(L_in)) &&
                max(L_in.x, max(L_in.y, L_in.z)) > 1e-6) {
                uint sSlot = 0u;
                InterlockedAdd(np.npgTrainCount[0], 1u, sSlot);
                if (sSlot < np.maxNpgTrainSamples) {
                    CynpgTrainingSample ts;
                    ts.query.position = v.posWorld;
                    ts.query.reserved0 = 0.0;
                    ts.query.normal = v.normal;
                    ts.query.roughness = v.roughness;
                    ts.direction = v.wi;
                    ts.generatingPdf = v.wiPdf;
                    ts.incidentRadiance = min(L_in, float3(100.0));
                    ts.reserved = 0.0;
                    np.npgTrainSamples[sSlot] = ts;
                }
            }
            float3 dirRad = all(isfinite(v.directRadiance)) ? max(v.directRadiance, float3(0.0)) : float3(0.0);
            float3 bTp = all(isfinite(v.bounceThroughput)) ? max(v.bounceThroughput, float3(0.0)) : float3(0.0);
            L_in = min(float3(v.emissionR, v.emissionG, v.emissionB) + dirRad + bTp * L_in, float3(100.0));
        }
    }
}
