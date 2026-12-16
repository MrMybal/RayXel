module ProductionAov;

import rayxel.common.Bindless;
import rayxel.wavefront.WavefrontCommon;

// All seven indices follow AovType::Cryptomatte .. SpecularAlbedo.
// The GPU stores raw ID bits. Hash names once on readback for the EXR manifest.
public void storeProduction(uint indices[7], uint2 pix, float invN, GpuPrimarySurface surf,
                            float3 directD, float3 indirectD, float3 directS, float3 indirectS) {
    float4 ranks = float4(0.0);
    if (invN < 1.0) {
        ranks = gStorageTextures[NonUniformResourceIndex(indices[0])][pix];
        ranks.yw *= 1.0 - invN;
    }
    uint id = asuint(surf.emissionAndObjId.w);
    if (id != 0u) {
        if (asuint(ranks.x) == id || ranks.y == 0.0) {
            ranks.x = asfloat(id);
            ranks.y += invN;
        } else if (asuint(ranks.z) == id || ranks.w == 0.0) {
            ranks.z = asfloat(id);
            ranks.w += invN;
        }
    }
    if (ranks.w > ranks.y) ranks = ranks.zwxy;
    gStorageTextures[NonUniformResourceIndex(indices[0])][pix] = ranks;

    float3 layers[6] = {directD, indirectD, directS, indirectS,
                        surf.diffAlbedoAndRough.rgb, surf.specAlbedoAndMeta.rgb};
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        uint index = indices[i + 1u];
        float3 value = max(layers[i], float3(0.0));
        if (!all(isfinite(value))) value = float3(0.0);
        if (invN < 1.0) {
            float3 prev = gStorageTextures[NonUniformResourceIndex(index)][pix].rgb;
            value = lerp(prev, value, invN);
        }
        gStorageTextures[NonUniformResourceIndex(index)][pix] = float4(value, 1.0);
    }
}
