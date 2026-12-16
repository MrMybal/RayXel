import rayxel.common.Bindless;
import rayxel.common.ToneMapping;

struct ToneMapPushConstants {
    uint accumHdrIndex;
    uint aovAlbedoIndex;
    uint aovNormalIndex;
    uint aovEmissionIndex;
    uint aovMotionIndex;
    uint varianceIndex;
    uint aovDiffuseIndex;
    uint aovSpecularIndex;
    uint outDisplayIndex;
    uint width;
    uint height;
    uint toneMapOp;   // 0=AgX, 1=ACES, 2=Linear
    uint aovViewMode; // 0=Combined, 1=Albedo, 2=Normal, 3=Depth, 4=Emission, 5=Motion, 6=Variance, 7=Diffuse, 8=Specular, 9=Cryptomatte
    float exposure;
    uint upscale;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<ToneMapPushConstants> pc;

float3 hashIdColor(uint id) {
    if (id == 0u) return float3(0.0);
    uint h = id * 2654435761u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    return float3(
        float((h) & 255u) / 255.0,
        float((h >> 8u) & 255u) / 255.0,
        float((h >> 16u) & 255u) / 255.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csToneMapResolve(uint3 tid : SV_DispatchThreadID) {
    uint2 pix = tid.xy;
    if (pix.x >= pc.width || pix.y >= pc.height) {
        return;
    }

    uint2 outputPixel = pix;
    if (pc.upscale != 0u && pc.aovViewMode != 0u) pix /= 2u;

    float3 srgbOut = float3(0.0);

    if (pc.aovViewMode == 0u || pc.aovViewMode >= 10u) {
        float3 hdr = gStorageTextures[NonUniformResourceIndex(pc.accumHdrIndex)][pix].rgb;
        float3 mapped = applyToneMapOperator(max(hdr * pc.exposure, float3(0.0)), pc.toneMapOp);
        srgbOut = linearToSrgb(mapped);
    } else if (pc.aovViewMode == 1u) {
        float3 alb = gStorageTextures[NonUniformResourceIndex(pc.aovAlbedoIndex)][pix].rgb;
        srgbOut = linearToSrgb(clamp(alb, float3(0.0), float3(1.0)));
    } else if (pc.aovViewMode == 2u) {
        float3 n = gStorageTextures[NonUniformResourceIndex(pc.aovNormalIndex)][pix].xyz;
        srgbOut = clamp(n * 0.5 + 0.5, float3(0.0), float3(1.0));
    } else if (pc.aovViewMode == 3u) {
        float d = gStorageTextures[NonUniformResourceIndex(pc.aovNormalIndex)][pix].w;
        float vis = 1.0 - exp(-d * 0.25);
        srgbOut = float3(vis, vis, vis);
    } else if (pc.aovViewMode == 4u) {
        float3 em = gStorageTextures[NonUniformResourceIndex(pc.aovEmissionIndex)][pix].rgb;
        srgbOut = linearToSrgb(applyToneMapOperator(max(em * pc.exposure, float3(0.0)), pc.toneMapOp));
    } else if (pc.aovViewMode == 5u) {
        float2 mv = gStorageTextures[NonUniformResourceIndex(pc.aovMotionIndex)][pix].xy;
        srgbOut = float3(clamp(mv.x * 20.0 + 0.5, 0.0, 1.0), clamp(mv.y * 20.0 + 0.5, 0.0, 1.0), 0.5);
    } else if (pc.aovViewMode == 6u) {
        float var = gStorageTextures[NonUniformResourceIndex(pc.varianceIndex)][pix].w;
        float heat = clamp(sqrt(max(var, 0.0)) * 2.0, 0.0, 1.0);
        srgbOut = float3(heat, heat * (1.0 - heat) * 2.0, 1.0 - heat);
    } else if (pc.aovViewMode == 7u) {
        float3 diff = gStorageTextures[NonUniformResourceIndex(pc.aovDiffuseIndex)][pix].rgb;
        srgbOut = linearToSrgb(applyToneMapOperator(max(diff * pc.exposure, float3(0.0)), pc.toneMapOp));
    } else if (pc.aovViewMode == 8u) {
        float3 spec = gStorageTextures[NonUniformResourceIndex(pc.aovSpecularIndex)][pix].rgb;
        srgbOut = linearToSrgb(applyToneMapOperator(max(spec * pc.exposure, float3(0.0)), pc.toneMapOp));
    } else {
        float4 ids = gStorageTextures[NonUniformResourceIndex(pc.accumHdrIndex)][pix];
        srgbOut = hashIdColor(asuint(ids.x)) * ids.y + hashIdColor(asuint(ids.z)) * ids.w;
    }

    gStorageTextures[NonUniformResourceIndex(pc.outDisplayIndex)][outputPixel] = float4(srgbOut, 1.0);
}
