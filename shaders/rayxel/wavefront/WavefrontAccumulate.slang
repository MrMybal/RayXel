import rayxel.common.Bindless;
import rayxel.wavefront.ProductionAov;
import rayxel.wavefront.WavefrontCommon;

#include "../realtime/RestirPtBatch.slang"

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csWavefrontAccumulate(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.width || pix.y >= p.height) {
        return;
    }

    uint pathIdx = pix.y * p.width + pix.x;
    WavefrontPathState st = p.pathStates[pathIdx];
    if ((st.flags & kPathConverged) != 0u) {
        if (p.ptReplay != 0ull) {
            // An invalid proposal still advances the bank and resolves the
            // previous estimate if it was the last spatial slot.
            collectPt(p, pix, pathIdx, st, float3(0), float3(0), float3(0), float3(0));
            return;
        }
        gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix] = float4(0.0);
        return;
    }

    float3 rawRad = st.radiance;
    float3 diffRad = st.diffRadiance;
    float3 specRad = st.specRadiance;
    float3 emRad = st.primaryEmission;

    if (p.neural != nullptr && ((p.neural.flags & kNeuralNrc) != 0u) && p.neural.nrcAccumBuf != nullptr) {
        float3 nrcRad = p.neural.nrcAccumBuf[pathIdx].rgb;
        if (all(isfinite(nrcRad))) {
            float3 n = max(nrcRad, float3(0.0));
            rawRad += n;
            float3 d = n * st.aovExtra.xyz;
            diffRad += d;
            specRad += n - d;
        }
    }
    if (p.neural != nullptr && ((p.neural.flags & kNeuralNcc) != 0u) && p.neural.nccAccumBuf != nullptr) {
        float3 nccRad = p.neural.nccAccumBuf[pathIdx].rgb;
        if (all(isfinite(nccRad))) {
            float3 c = max(nccRad, float3(0.0));
            rawRad += c;
            float3 d = c * (st.bounce == 0u ? float3(1.0) : st.aovExtra.xyz);
            diffRad += d;
            specRad += c - d;
        }
    }

    float3 sampleRad = all(isfinite(rawRad)) ? max(rawRad, float3(0.0)) : float3(0.0);
    diffRad = all(isfinite(diffRad)) ? max(diffRad, float3(0.0)) : float3(0.0);
    specRad = all(isfinite(specRad)) ? max(specRad, float3(0.0)) : float3(0.0);
    emRad = all(isfinite(emRad)) ? max(emRad, float3(0.0)) : float3(0.0);

    float3 directD = clamp(st.directDiffuse, float3(0.0), diffRad);
    float3 directS = clamp(st.directSpecular, float3(0.0), specRad);
    // Optional, biased limit on indirect paths only. Apply one scale to
    // both lobes, keeping the direct layers and visible emitters intact.
    if (p.indirectClamp > 0.0) {
        float3 indirectD = diffRad - directD;
        float3 indirectS = specRad - directS;
        float lum = dot(indirectD + indirectS, float3(0.2126, 0.7152, 0.0722));
        if (lum > p.indirectClamp) {
            float scale = p.indirectClamp / lum;
            diffRad = directD + indirectD * scale;
            specRad = directS + indirectS * scale;
            sampleRad = emRad + diffRad + specRad;
        }
    }
    if (p.ptReplay != 0ull) {
        collectPt(p, pix, pathIdx, st, directD, directS, diffRad - directD, specRad - directS);
        return;
    }
    if (p.fireflyClamp > 0.0) {
        float lum = dot(sampleRad, float3(0.2126, 0.7152, 0.0722));
        if (lum > p.fireflyClamp) {
            float sc = p.fireflyClamp / lum;
            sampleRad *= sc;
            diffRad *= sc;
            specRad *= sc;
            emRad *= sc;
            directD *= sc;
            directS *= sc;
        }
    }

    if(p.lensSamples != nullptr){
        uint i=pathIdx*p.lensSpp+p.lensSlot;
        RxLensSample s=p.lensSamples[i];
        s.rgb=sampleRad;
        // The shifted origin is in the lens plane. Keep the primary direction
        // cosine saved by Generate, even after the last bounce changed st.rayDir.
        s.z=st.aovNormal.w>=p.camera.forwardAndFar.w?asfloat(0x7f800000u):s.z*st.aovNormal.w;
        s.weight=1;
        p.lensSamples[i]=s;
    }
    float luma = dot(sampleRad, float3(0.2126, 0.7152, 0.0722));
    float4 prevVar = float4(0.0);
    if (p.sampleIndex != 0u) prevVar = gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix];
    // Pixels can resume after changing the adaptive threshold.
    float invN = 1.0 / (prevVar.z + 1.0);
    storeProduction(p.production, pix, invN, p.primarySurfaces[pathIdx],
                    directD, diffRad - directD, directS, specRad - directS);

    if (p.sampleIndex == 0u) {
        gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix] = float4(sampleRad, 1.0);
        gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix] = st.aovAlbedo;
        gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix] = st.aovNormal;
        gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix] = float4(emRad, st.aovExtra.w);
        gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix] = float4(st.aovMotion, 0.0, 0.0);
        gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix] = float4(luma, 0.0, 1.0, 0.0);
        gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix] = float4(diffRad, 1.0);
        gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix] = float4(specRad, st.primaryHitDist);
    } else {
        float4 prevHdr = gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix];
        float3 newHdr = lerp(prevHdr.rgb, sampleRad, invN);
        gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix] = float4(newHdr, 1.0);

        float4 prevAlb = gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix];
        gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix] = lerp(prevAlb, st.aovAlbedo, invN);

        float4 prevNrm = gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix];
        float3 blendN = lerp(prevNrm.xyz, st.aovNormal.xyz, invN);
        float nLen = length(blendN);
        float blendDepth = lerp(prevNrm.w, st.aovNormal.w, invN);
        gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix] =
            float4((nLen > 1e-4) ? (blendN / nLen) : prevNrm.xyz, blendDepth);

        float4 prevEm = gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix];
        gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix] =
            float4(lerp(prevEm.rgb, emRad, invN), st.aovExtra.w);

        gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix] = float4(st.aovMotion, 0.0, 0.0);

        float4 prevDiff = gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix];
        gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix] =
            float4(lerp(prevDiff.rgb, diffRad, invN), 1.0);

        float4 prevSpec = gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix];
        gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix] =
            float4(lerp(prevSpec.rgb, specRad, invN), lerp(prevSpec.w, st.primaryHitDist, invN));

        float newN = prevVar.z + 1.0;
        float delta = luma - prevVar.x;
        float mean = prevVar.x + delta / newN;
        float delta2 = luma - mean;
        float m2 = prevVar.y + delta * delta2;
        float variance = (newN > 1.5) ? (m2 / (newN - 1.0)) : 0.0;
        gStorageTextures[NonUniformResourceIndex(p.varianceIndex)][pix] = float4(mean, m2, newN, variance);
    }
}
