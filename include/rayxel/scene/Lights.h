#pragma once

#include "rayxel/core/Types.h"
#include "rayxel/scene/Camera.h"

namespace rayxel::scene {

enum class LightType : u32 {
    Directional = 0u,
    Point = 1u,
    AreaRect = 2u,
    Spot = 3u,
};

struct LightDesc {
    LightType type = LightType::AreaRect;
    Vec3d position{0.0, 1.98, 0.0};    // world position (metres)
    Vec3f direction{0.0f, -1.0f, 0.0f}; // emitting direction (unit)
    Vec3f tangent{1.0f, 0.0f, 0.0f};   // AreaRect U axis (unit)
    Vec3f color{1.0f, 0.95f, 0.88f};
    f32 intensity = 15.0f;             // Directional: irradiance (W/m^2); Point/Spot: intensity (W/sr); AreaRect: radiance (W/(sr*m^2))
    f32 radius = 0.05f;                // Point/Spot sphere radius (m) or Directional angular radius (rad)
    f32 width = 0.5f;                  // AreaRect width (m)
    f32 height = 0.5f;                 // AreaRect height (m)
    f32 spotInnerCos = 0.9f;
    f32 spotOuterCos = 0.75f;
    u32 lightGroup = 0u;
    bool twoSided = false;
    f32 indirectScale = 1.0f;
    f32 attenuationRadius = 0.0f; // metres, 0 = unlimited
    bool castShadows = true;
    bool visibleToCamera = true;
    [[nodiscard]] bool operator==(const LightDesc&) const noexcept = default;
};

// Matches shaders/rayxel/common/RayXelScene.slang GpuLight.
struct alignas(16) GpuLight {
    Vec4f posAndType{0.0f, 0.0f, 0.0f, 0.0f};       // xyz = camera-relative pos (m), w = asfloat(type)
    Vec4f dirAndRadius{0.0f, -1.0f, 0.0f, 0.05f};   // xyz = unit direction, w = radius / angularRadius
    Vec4f colorAndIntensity{1.0f, 1.0f, 1.0f, 1.0f}; // rgb = linear color, w = intensity
    Vec4f tangentAndWidth{1.0f, 0.0f, 0.0f, 0.5f};  // xyz = AreaRect U axis, w = width (m)
    Vec4f bitangentAndHeight{0.0f, 0.0f, 1.0f, 0.5f}; // xyz = AreaRect V axis, w = height (m)
    Vec4f extra{0.9f, 0.75f, 0.0f, 0.0f};           // x = spotInnerCos, y = spotOuterCos, z = flags, w = lightGroup
    Vec4f transport{1.0f, 0.0f, 1.0f, 1.0f}; // indirect scale, inverse range squared, shadows, camera visibility
};
static_assert(sizeof(GpuLight) == 112, "GpuLight must be 112 bytes");

struct EnvironmentDesc {
    Vec3f zenithColor{0.18f, 0.30f, 0.55f};
    Vec3f horizonColor{0.55f, 0.65f, 0.78f};
    Vec3f groundColor{0.08f, 0.08f, 0.08f};
    f32 intensity = 1.0f;
    u32 hdriTexIndex = kInvalidBindlessIndex;
    u32 hdriSamplerIndex = kInvalidBindlessIndex;
    f32 rotationRad = 0.0f;
    Vec3f hdriLightingScale{1.f,1.f,1.f}; // independent of the visible sky
    Vec3f capturePosition{}; // HDRI observer in metres
    float cloudBase=0, cloudThickness=0, cloudShadowStrength=0;
};

// Matches shaders/rayxel/common/RayXelScene.slang GpuEnvironment (64 bytes).
struct alignas(16) GpuEnvironment {
    Vec4f zenithAndIntensity{0.18f, 0.30f, 0.55f, 1.0f};
    Vec4f horizonAndRot{0.55f, 0.65f, 0.78f, 0.0f};
    Vec4f groundAndPad{0.08f, 0.08f, 0.08f, 0.0f};
    u32 hdriTexIndex = kInvalidBindlessIndex;
    u32 hdriSamplerIndex = kInvalidBindlessIndex;
    u32 flags = 0u;
    u32 pad0 = 0u;
};
static_assert(sizeof(GpuEnvironment) == 64, "GpuEnvironment must be 64 bytes");

} // namespace rayxel::scene
