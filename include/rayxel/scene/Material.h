#pragma once

#include "rayxel/core/Types.h"
#include "rayxel/scene/Camera.h"

#include <cstddef>

namespace rayxel::scene {

// Matches shaders/rayxel/material/OpenPbrBsdf.slang GpuMaterial (176 bytes).
struct alignas(16) GpuMaterial {
    Vec4f baseColorWeight{0.8f, 0.8f, 0.8f, 1.0f};      // rgb = baseColor, w = baseWeight
    Vec4f specularColorWeight{1.0f, 1.0f, 1.0f, 1.0f};  // rgb = F82/spec tint, w = specWeight
    Vec4f baseParams{0.0f, 0.5f, 1.5f, 0.0f};           // x = metallic, y = roughness, z = ior, w = anisotropy
    Vec4f diffuseAndSubsurface{0.0f, 0.0f, 0.0f, 0.01f}; // x = EON diffuseRoughness, y = transmission, z = sssWeight, w = sssRadius (m)
    Vec4f absorptionAndThinFilm{1.0f, 1.0f, 1.0f, 0.0f}; // rgb = absorption/transColor, w = thinFilmWeight
    Vec4f thinFilmParams{400.0f, 1.4f, 0.0f, 0.05f};     // x = thicknessNm, y = thinFilmIor, z = coatWeight, w = coatRoughness
    Vec4f coatColorIor{1.0f, 1.0f, 1.0f, 1.5f};         // rgb = coatColor, w = coatIor
    Vec4f fuzzColorWeight{1.0f, 1.0f, 1.0f, 0.0f};      // rgb = fuzzColor, w = fuzzWeight
    Vec4f emissionAndFuzzRough{0.0f, 0.0f, 0.0f, 0.5f}; // rgb = emissionRadiance (W/(sr*m^2)), w = fuzzRoughness
    u32 albedoTexIndex = kInvalidBindlessIndex;
    u32 normalTexIndex = kInvalidBindlessIndex;
    u32 ormTexIndex = kInvalidBindlessIndex;
    u32 surfaceFlags = 0u;
    u32 emissiveTexIndex = kInvalidBindlessIndex;
    u32 samplerIndex = kInvalidBindlessIndex;
    f32 alphaCutoff = 0.5f;
    f32 normalScale = 1.0f;
};
static_assert(sizeof(GpuMaterial) == 176, "GpuMaterial must be 176 bytes (OpenPbrBsdf.slang)");

struct MaterialDesc {
    Vec3f baseColor{0.8f, 0.8f, 0.8f};
    f32 baseWeight = 1.0f;
    f32 metallic = 0.0f;
    f32 roughness = 0.5f;
    f32 ior = 1.5f;
    f32 anisotropy = 0.0f;
    f32 diffuseRoughness = 0.0f;
    Vec3f specularTint{1.0f, 1.0f, 1.0f};
    f32 specularWeight = 1.0f;
    f32 transmissionWeight = 0.0f;
    Vec3f transmissionColor{1.0f, 1.0f, 1.0f};
    f32 sssWeight = 0.0f;
    f32 sssRadiusMeters = 0.01f;
    f32 thinFilmWeight = 0.0f;
    f32 thinFilmThicknessNm = 400.0f;
    f32 thinFilmIor = 1.4f;
    f32 coatWeight = 0.0f;
    f32 coatRoughness = 0.05f;
    Vec3f coatColor{1.0f, 1.0f, 1.0f};
    f32 coatIor = 1.5f;
    f32 fuzzWeight = 0.0f;
    f32 fuzzRoughness = 0.5f;
    Vec3f fuzzColor{1.0f, 1.0f, 1.0f};
    Vec3f emissionColor{0.0f, 0.0f, 0.0f};
    f32 emissionStrength = 0.0f;
    u32 albedoTexIndex = kInvalidBindlessIndex;
    u32 normalTexIndex = kInvalidBindlessIndex;
    u32 ormTexIndex = kInvalidBindlessIndex;
    u32 emissiveTexIndex = kInvalidBindlessIndex;
    u32 samplerIndex = kInvalidBindlessIndex;
    f32 alphaCutoff = 0.5f;
    f32 normalScale = 1.0f;
    bool alphaMasked = false;
    bool transmissionFromAlpha = false;
    bool straightTransmission = false;
    bool singleSidedTransmission = false;
    bool particleSprite = false;
    bool filteredTile = false;
    u16 neuralMaterialId = 0u; // Scene::addNeuralMaterial, 0 = OpenPBR only
};

[[nodiscard]] inline GpuMaterial toGpuMaterial(const MaterialDesc& d) noexcept {
    GpuMaterial g{};
    g.baseColorWeight = {d.baseColor.x, d.baseColor.y, d.baseColor.z, d.baseWeight};
    g.specularColorWeight = {d.specularTint.x, d.specularTint.y, d.specularTint.z, d.specularWeight};
    g.baseParams = {d.metallic, d.roughness, d.ior, d.anisotropy};
    g.diffuseAndSubsurface = {d.diffuseRoughness, d.transmissionWeight, d.sssWeight, d.sssRadiusMeters};
    g.absorptionAndThinFilm = {d.transmissionColor.x, d.transmissionColor.y, d.transmissionColor.z, d.thinFilmWeight};
    g.thinFilmParams = {d.thinFilmThicknessNm, d.thinFilmIor, d.coatWeight, d.coatRoughness};
    g.coatColorIor = {d.coatColor.x, d.coatColor.y, d.coatColor.z, d.coatIor};
    g.fuzzColorWeight = {d.fuzzColor.x, d.fuzzColor.y, d.fuzzColor.z, d.fuzzWeight};
    g.emissionAndFuzzRough = {d.emissionColor.x * d.emissionStrength,
                              d.emissionColor.y * d.emissionStrength,
                              d.emissionColor.z * d.emissionStrength,
                              d.fuzzRoughness};
    g.albedoTexIndex = d.albedoTexIndex;
    g.normalTexIndex = d.normalTexIndex;
    g.ormTexIndex = d.ormTexIndex;
    g.emissiveTexIndex = d.emissiveTexIndex;
    g.samplerIndex = d.samplerIndex;
    g.alphaCutoff = d.alphaCutoff;
    g.normalScale = d.normalScale;
    g.surfaceFlags = (d.alphaMasked ? 2u : 0u) | (d.transmissionFromAlpha ? 4u : 0u) |
                     (d.straightTransmission ? 8u : 0u) | (d.singleSidedTransmission ? 16u : 0u) |
                     (d.particleSprite ? 32u : 0u) | (d.filteredTile ? 64u : 0u) |
                     (static_cast<u32>(d.neuralMaterialId) << 16u);
    return g;
}

} // namespace rayxel::scene
