import rayxel.common.PrimaryRay;
import rayxel.common.Bindless;
import rayxel.common.ToneMapping;
import rayxel.common.RayXelScene;
import rayxel.wavefront.WavefrontCommon;

// Packs RayXel's accumulated AOV textures + GpuPrimarySurface into flat linear buffers
// for CyNKP (denoiser/TSR), Cy3DGNE (3D-guided HDR enhancement), and CyNFI (frame interpolation),
// and resolves the post-processed HDR buffer back to a storage texture for ToneMapResolve.
struct PostAovParams {
    GpuCamera* camera;
    GpuPrimarySurface* primarySurfaces;
    float4* hdrInOut;
    float4* diffDemodOut;
    float4* specDemodOut;
    float4* diffAlbedoOut;
    float4* specAlbedoOut;
    float4* emissiveOut;
    float* depthOut;
    float* depthNormOut;
    float4* normalRoughOut;
    float4* normalMetallicViewOut;
    float2* motionUvOut;
    float2* motionPxOut;
    uint* materialClassOut;
    float4* albedoRoughOut;

    uint width;
    uint height;
    uint accumHdrIndex;
    uint aovAlbedoIndex;
    uint aovNormalIndex;
    uint aovEmissionIndex;
    uint aovMotionIndex;
    uint aovDiffuseIndex;
    uint aovSpecularIndex;
    uint outReconstructedHdrIndex;
    uint outputWidth, outputHeight;
    float4* interpolatedHdr;
    float* guideDepth;
    float2* guideMotion;
    uint diffAlbedoIndex, specAlbedoIndex;
    uint interpolatedIndex, toneMapOp;
    float exposure;
    uint interpolate;
    WavefrontParams* scene;
};

struct PostAovPushConstants {
    PostAovParams* params;
};

[[vk::push_constant]]
ConstantBuffer<PostAovPushConstants> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csWavefrontPackPostAovs(uint3 tid : SV_DispatchThreadID) {
    PostAovParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.outputWidth || pix.y >= p.outputHeight) return;

    bool upscale = p.width != p.outputWidth || p.height != p.outputHeight;
    uint2 outPix = pix;
    if (upscale) pix /= 2u;
    uint idx = pix.y * p.width + pix.x;
    GpuCamera cam = *p.camera;
    GpuPrimarySurface ps = p.primarySurfaces[idx];

    float3 hdr = gStorageTextures[NonUniformResourceIndex(p.accumHdrIndex)][pix].rgb;
    float4 albRough = gStorageTextures[NonUniformResourceIndex(p.aovAlbedoIndex)][pix];
    float4 nrmDepth = gStorageTextures[NonUniformResourceIndex(p.aovNormalIndex)][pix];
    float4 emObj = gStorageTextures[NonUniformResourceIndex(p.aovEmissionIndex)][pix];
    float2 mvUv = gStorageTextures[NonUniformResourceIndex(p.aovMotionIndex)][pix].xy;
    float3 diffMod = gStorageTextures[NonUniformResourceIndex(p.aovDiffuseIndex)][pix].rgb;
    float4 specModDist = gStorageTextures[NonUniformResourceIndex(p.aovSpecularIndex)][pix];

    bool hasHit = (ps.posAndDepth.w > 1e-4);
    float linearDepth = hasHit ? max(dot(ps.posAndDepth.xyz, cam.forwardAndFar.xyz), 0.01) : cam.forwardAndFar.w;
    float depthNorm = clamp(linearDepth / max(cam.forwardAndFar.w, 1.0), 0.0, 1.0);

    // Use the averaged factors from exactly the samples that contributed
    // energy, including mixed-material edges and converged pixels.
    float3 dAlb = max(gStorageTextures[NonUniformResourceIndex(p.diffAlbedoIndex)][pix].rgb, float3(0.02));
    float3 sAlb = max(gStorageTextures[NonUniformResourceIndex(p.specAlbedoIndex)][pix].rgb, float3(0.02));
    float3 emis = max(emObj.rgb, float3(0.0));
    float3 diffDemod = max(diffMod, float3(0.0)) / dAlb;
    float3 specDemod = max(specModDist.rgb, float3(0.0)) / sAlb;

    float3 nWorld = (length(nrmDepth.xyz) > 1e-4) ? normalize(nrmDepth.xyz) : float3(0.0, 0.0, 1.0);
    float roughness = saturate(albRough.w);
    // Each input pixel has one writer, even for an odd output extent.
    if (!upscale || all((outPix & 1u) == 0u)) {
        p.diffDemodOut[idx] = float4(diffDemod, 1.0);
        p.specDemodOut[idx] = float4(specDemod, max(specModDist.w, 0.0));
        p.depthOut[idx] = linearDepth;
        p.normalRoughOut[idx] = float4(nWorld, roughness);
        p.motionUvOut[idx] = mvUv;
    }
    if (upscale) {
        WavefrontParams* scene = p.scene;
        float2 uv = (float2(outPix) + 0.5) / float2(p.outputWidth, p.outputHeight);
        ps = tracePrimary(cam, p.outputHeight, uv, outPix >> 1u, scene.frameIndex, scene.tlasIndex, scene.meshes, scene.instances, scene.materials,
                          scene.lights, scene.areaLightCount, scene.environment, scene.hasMotion,
                          albRough, nrmDepth, mvUv);
        hasHit = ps.posAndDepth.w > 1e-4;
        linearDepth = hasHit ? max(dot(ps.posAndDepth.xyz, cam.forwardAndFar.xyz), 0.01) : nrmDepth.w;
        depthNorm = saturate(linearDepth / max(cam.forwardAndFar.w, 1.0));
        nWorld = nrmDepth.xyz;
        roughness = saturate(albRough.w);
        dAlb = hasHit ? max(ps.diffAlbedoAndRough.rgb, float3(0.02)) : float3(0.0);
        sAlb = hasHit ? max(ps.specAlbedoAndMeta.rgb, float3(0.02)) : float3(0.0);
        emis = max(ps.emissionAndObjId.rgb, float3(0.0));
    }
    float3 nView = float3(dot(nWorld, cam.rightAndTanHalfX.xyz), dot(nWorld, cam.upAndTanHalfY.xyz),
                          -dot(nWorld, cam.forwardAndFar.xyz));
    nView = length(nView) > 1e-4 ? normalize(nView) : float3(0.0, 0.0, 1.0);
    float metallic = hasHit ? saturate(ps.specAlbedoAndMeta.w) : 0.0;
    uint matClass = hasHit ? ((asuint(ps.geomNormalAndFlags.w) >> 1u) & 0xFu) : 0u;
    uint dst = outPix.y * p.outputWidth + outPix.x;
    p.hdrInOut[dst] = float4(max(hdr, float3(0.0)), 1.0);
    p.diffAlbedoOut[dst] = float4(dAlb, 1.0);
    p.specAlbedoOut[dst] = float4(sAlb, 1.0);
    p.emissiveOut[dst] = float4(emis, 1.0);
    p.guideDepth[dst] = linearDepth;
    p.guideMotion[dst] = mvUv;
    p.depthNormOut[dst] = depthNorm;
    p.normalMetallicViewOut[dst] = float4(nView, metallic);
    p.motionPxOut[dst] = mvUv * float2(p.outputWidth, p.outputHeight);
    p.materialClassOut[dst] = matClass;
    p.albedoRoughOut[dst] = float4(saturate(albRough.rgb), roughness);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csWavefrontResolvePostHdr(uint3 tid : SV_DispatchThreadID) {
    PostAovParams* p = pc.params;
    uint2 pix = tid.xy;
    if (pix.x >= p.outputWidth || pix.y >= p.outputHeight) return;
    uint idx = pix.y * p.outputWidth + pix.x;
    if (p.interpolate != 0u) {
        float3 mid = p.interpolatedHdr[idx].rgb;
        if (!all(isfinite(mid))) mid = float3(0.0);
        float3 mapped = applyToneMapOperator(max(mid * p.exposure, float3(0.0)), p.toneMapOp);
        gStorageTextures[NonUniformResourceIndex(p.interpolatedIndex)][pix] = float4(linearToSrgb(mapped), 1.0);
    }
    float3 hdr = p.hdrInOut[idx].rgb;
    if (!all(isfinite(hdr))) hdr = float3(0.0);
    // Only the display reconstruction is accumulated. Reject the initial
    // response of the temporal network before averaging a stationary view.
    if (p.scene.stableFrames > 3u) {
        float3 prev = gStorageTextures[NonUniformResourceIndex(p.outReconstructedHdrIndex)][pix].rgb;
        hdr = lerp(prev, hdr, 1.0 / float(p.scene.stableFrames - 2u));
    }
    gStorageTextures[NonUniformResourceIndex(p.outReconstructedHdrIndex)][pix] = float4(max(hdr, float3(0.0)), 1.0);
}
