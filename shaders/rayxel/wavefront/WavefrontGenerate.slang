import rayxel.common.PrimaryRay;
import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.RayXelScene;
import rayxel.wavefront.WavefrontCommon;

#include "../realtime/RestirPtBatch.slang"

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

float2 r2Jitter(uint sampleIdx, uint pixelHash) {
    const float g = 1.32471795724474602596;
    const float a1 = 1.0 / g;
    const float a2 = 1.0 / (g * g);
    float2 shift = float2(
        float(pcgHash(pixelHash) >> 8u) * (1.0 / 16777216.0),
        float(pcgHash(pixelHash ^ 0x68BC21EBu) >> 8u) * (1.0 / 16777216.0));
    return frac(shift + float2(a1, a2) * float(sampleIdx + 1u));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csWavefrontGenerate(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint2 pix = tid.xy;
    uint pathIdx = pix.y * p.width + pix.x;
    if (p.ndlCount != 0u) {
        uint paths = p.ndlCount + p.ndlDim * p.ndlDim * p.ndlDim * p.ndlRays;
        pathIdx = tid.y * (((paths + 63u) / 64u) * 8u) + tid.x;
        if (pathIdx >= paths) return;
        uint target = 0;
        if (pathIdx < p.ndlCount) target = ndlPixel(p, pathIdx / ndlSpp(p));
        pix = uint2(target % p.width, target / p.width);
    } else if (pix.x >= p.width || pix.y >= p.height) return;

    // Adaptive Sampling (Welford relative standard error check)
    if (p.adaptiveThreshold > 0.0 && p.sampleIndex >= max(p.adaptiveMinSamples, 2u)) {
        float4 varInfo = gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix];
        float mean = varInfo.x;
        float n = max(varInfo.z, 1.0);
        float variance = max(varInfo.w, 0.0);
        float relStdErr = sqrt(variance / n) / max(mean, 0.05);
        if (n >= float(max(2u, p.adaptiveMinSamples)) && relStdErr < p.adaptiveThreshold) {
            p.pathStates[pathIdx].flags = kPathConverged;
            return;
        }
    }

    // Keep the R2 rotation fixed per pixel over a progressive sequence. A
    // different batch size must not change the path or the subpixel sample.
    uint frameSalt = (p.neural != nullptr) ? p.neural.frameSeed : (((p.flags & 1u) != 0u) ? p.frameIndex : 0u);
    // A lens batch restarts the reduction but advances the random sequence.
    uint draw = p.lensSamples != nullptr ? p.frameIndex*p.lensSpp+p.lensSlot : p.sampleIndex;
    RngState rng = RngState(pcgHash(pathIdx) ^ pcgHash(draw + frameSalt * 17u + 0x1337u));
    bool replay = p.ptReplay != 0ull;
    float2 jitter = r2Jitter(replay ? p.frameIndex : draw, pcgHash(pathIdx));

    if (p.ndlCount != 0u) jitter = float2(0.5);
    if ((p.flags & 1u) != 0u) jitter = 0.5 + p.jitter;
    GpuCamera cam = *p.camera;
    float2 uv = (float2(pix) + jitter) / float2(float(p.width), float(p.height));
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float3 rayOrigin = float3(0.0);
    float3 rayDir = normalize(
        cam.forwardAndFar.xyz +
        cam.rightAndTanHalfX.xyz * (ndc.x * cam.rightAndTanHalfX.w) +
        cam.upAndTanHalfY.xyz * (ndc.y * cam.upAndTanHalfY.w));

    if (p.ndlRays != 0 && pathIdx >= p.ndlCount) {
        uint i = pathIdx - p.ndlCount;
        rayOrigin = ndlProbeOrigin(i / p.ndlRays, p.ndlDim) - p.ndlCameraWorld;
        rayDir = ndlProbeDirection(i, p.ndlRays, p.frameIndex);
    }
    if (cam.dofParams.x > 0 && (p.ndlRays == 0 || pathIdx < p.ndlCount)) {
        uint lensFrame = p.ndlCount != 0 ? p.lensFrame : (replay || (p.flags & 1u) != 0u ? p.frameIndex : draw);
        focusRay(cam, pix, lensFrame, rayOrigin, rayDir);
        if(p.lensSamples != nullptr){
            float3 offset=rayOrigin;
            RxLensSample s={};
            s.lens=float2(dot(offset,cam.rightAndTanHalfX.xyz),dot(offset,cam.upAndTanHalfY.xyz))/cam.dofParams.x;
            s.subpixel=jitter;
            s.index=lensFrame;
            s.z=dot(rayDir,cam.forwardAndFar.xyz);
            p.lensSamples[pathIdx*p.lensSpp+p.lensSlot]=s;
        }
    }

    if (replay) {
        PtReservoir src = ptProposal((RestirParams*)p.ptReplay, pix, pathIdx, p.sampleIndex);
        if (src.M <= 0.0 || src.W <= 0.0 || !isfinite(src.W)) {
            WavefrontPathState skipped = {};
            skipped.flags = kPathConverged;
            p.pathStates[pathIdx] = skipped;
            return;
        }
        rng = RngState(src.seed);
    }

    // Reserve a training history slot for 1 in trainStride pixels when CyNRC/CyNPG training is active
    uint trainSlot = kInvalidTrainSlot;
    WavefrontNeuralParams* np = p.neural;
    if (np != nullptr && ((np.flags & (kNeuralNrcTrain | kNeuralNpgTrain)) != 0u) &&
        np.trainStride > 0u && np.trainHistory != nullptr && np.trainHistoryCount != nullptr) {
        // The history holds maxTrainPaths. Spread them over the image instead of filling it from the
        // first pixels dispatched.
        uint stride = max(np.trainStride, (p.width * p.height + np.maxTrainPaths - 1u) / max(np.maxTrainPaths, 1u));
        uint key = pcgHash(pathIdx ^ pcgHash(p.sampleIndex * 104729u + np.frameSeed * 7919u + 31u));
        if ((key % stride) == 0u) {
            uint slot = 0u;
            InterlockedAdd(np.trainHistoryCount[0], 1u, slot);
            if (slot < np.maxTrainPaths) {
                trainSlot = slot;
                np.trainHistory[slot].pathIndex = pathIdx;
                np.trainHistory[slot].vertexCount = 0u;
                np.trainHistory[slot].tailEnvRadiance = float3(0.0);
            }
        }
    }

    if (p.ndlCount == 0u && p.primarySurfaces != nullptr && (!replay || p.sampleIndex == 0u)) {
        GpuPrimarySurface emptySurf;
        emptySurf.posAndDepth = float4(0.0);
        emptySurf.normalAndMatId = float4(0.0);
        emptySurf.diffAlbedoAndRough = float4(0.0);
        emptySurf.specAlbedoAndMeta = float4(0.0);
        emptySurf.emissionAndObjId = float4(0.0);
        emptySurf.geomNormalAndFlags = float4(0.0);
        p.primarySurfaces[pathIdx] = emptySurf;
    }

    WavefrontPathState st = {};
    st.radiance = float3(0.0);
    st.rngState = rng.state;
    st.throughput = float3(1.0);
    st.flags = kPathAlive | kPathPrevDelta;
    st.rayOrigin = rayOrigin;
    st.prevBsdfPdf = 0.0;
    st.rayDir = rayDir;
    st.bounce = 0u;
    st.aovAlbedo = float4(0.0);
    st.aovNormal = float4(0.0, 0.0, 0.0, cam.forwardAndFar.w);
    st.aovExtra = float4(0.0);
    st.aovMotion = float2(0.0);
    st.pixelIndex = pathIdx;
    st.trainSlot = trainSlot;
    st.diffRadiance = float3(0.0);
    st.primaryHitDist = 0.0;
    st.specRadiance = float3(0.0);
    st.primaryFlags = 0u;
    st.primaryEmission = float3(0.0);
    st.padPath0 = 0.0;
    st.rayTMin = (p.ndlRays != 0u && pathIdx >= p.ndlCount) ? 1e-4 : cam.originAndNear.w;

    p.pathStates[pathIdx] = st;
    uint activeSlot = 0u;
    InterlockedAdd(p.counters.activeRayCount, 1u, activeSlot);
    p.activeQueue[activeSlot] = pathIdx;
}
