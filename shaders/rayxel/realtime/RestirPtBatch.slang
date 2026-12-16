// Evaluate ReSTIR proposals in wavefront queues so batched networks run
// at the actual vertices of every replay. The camera sample is shared.
// The two spatial reads always use the completed temporal bank, never
// the bank being written by other workgroups.
#define RAYXEL_PT_BATCH
#include "RestirCommon.slang"
#include "RestirPtReservoir.slang"

PtReservoir ptProposal(RestirParams* p, uint2 pix, uint idx, uint batch) {
    PtReservoir src = {};
    if (batch < p.ptCandidates) {
        RngState rng = RngState(pix, p.frameIndex, 0x5054u + batch);
        src.seed = rng.nextUint();
        src.M = src.W = 1.0;
    } else if (batch == p.ptCandidates) {
        if (p.historyValid != 0u) {
            float2 mv = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy;
            float2 prev = float2(pix) + 0.5 + mv * float2(p.width, p.height);
            if (all(prev >= 0.0) && all(prev < float2(p.width, p.height))) {
                uint i = uint(prev.y) * p.width + uint(prev.x);
                if (surfacesCompatible(p.curSurfaces[idx], p.prevSurfaces[i])) src = p.prevPt[i];
            }
        }
    } else {
        RngState rng = RngState(pix, p.frameIndex, 0x5350u + batch);
        int2 q = int2(pix) + int2(floor(rng.nextFloat2() * 15.0)) - 7;
        if (all(q >= 0) && all(q < int2(p.width, p.height))) {
            uint j = uint(q.y) * p.width + uint(q.x);
            if (j != idx && surfacesCompatible(p.curSurfaces[idx], p.curSurfaces[j])) src = p.curPt[j];
        }
    }
    return src;
}

// The wavefront accumulator calls this after radiance/caustics queries
// and indirect clamping, before any exposure, reconstruction or display.
void collectPt(WavefrontParams* wf, uint2 pix, uint idx, WavefrontPathState st,
               float3 directD, float3 directS, float3 indirectD, float3 indirectS) {
    RestirParams* p = (RestirParams*)wf.ptReplay;
    uint batch = wf.sampleIndex;
    PtReservoir src = ptProposal(p, pix, idx, batch);
    PtReservoir evaluated = {};
    evaluated.seed = src.seed;
    evaluated.M = evaluated.W = 1.0;
    evaluated.directD = directD;
    evaluated.directS = directS;
    evaluated.indirectD = indirectD;
    evaluated.indirectS = indirectS;
    evaluated.hitDist = st.primaryHitDist;
    if (batch == 0u) {
        gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix] = st.aovAlbedo;
        gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix] = st.aovNormal;
        gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix] = float4(st.aovMotion, 0.0, 0.0);
        // Background and analytic lights have no primary triangle.
        p.curSurfaces[idx].emissionAndObjId = float4(st.primaryEmission, st.aovExtra.w);
        p.curPt[idx] = evaluated;
        return;
    }
    bool spatial = batch > p.ptCandidates;
    PtReservoir r = batch <= p.ptCandidates + 1u ? p.curPt[idx] : p.outPt[idx];
    if (src.M > 0.0 && src.W > 0.0 && isfinite(src.W)) {
        RngState selectRng = RngState(pix, p.frameIndex, 0x4D00u + batch);
        float cap = spatial || p.ptCandidates > 1u ? 2.0 : 6.0;
        mergeEvaluatedPt(p, r, evaluated, src, selectRng.nextFloat(), cap);
    }
    if (!spatial) {
        p.curPt[idx] = r;
        return;
    }
    p.outPt[idx] = r;
    if (batch == p.ptCandidates + 2u) {
        float scale = p.ptCandidates > 1u ? 1.0 : r.W;
        resolveLighting(p, pix, p.curSurfaces[idx], r.directD * scale, r.directS * scale,
                        r.indirectD * scale, r.indirectS * scale, r.hitDist);
    }
}
