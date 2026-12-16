// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Autonomous analytic 3D caustic benchmark scene ("Glass Sphere + Gold Ring + Wavy Water"):
//   - Refractive glass sphere with 3-wavelength Cauchy chromatic dispersion
//   - Polished gold metal ring (open cylinder) resting on diffuse floor -> cardioid caustic
//   - Animated sinusoidal wavy water surface -> moving cellular water caustics
//   - Diffuse floor receiver + importance-sampled photon tracer, 4 SPP PT, Raw Splat, 10M GT Light Tracer

#pragma once

#include "cyncc/core/optics.hpp"
#include "cyncc/core/records.hpp"
#include "cyncc/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cyncc {

enum class CausticScenePreset : uint32_t {
    AllCombined = 0, // Glass sphere + Gold ring + Wavy water
    GlassSphere = 1, // Solo dispersive glass sphere
    GoldRing = 2,    // Solo polished gold ring (cardioid)
    WaterWaves = 3   // Solo animated wavy water surface
};

// Bitmask of active caustic casters (matches shaders/kernels/scene_common.slang)
inline constexpr uint32_t kCasterGlassSphere = 1u << 0;
inline constexpr uint32_t kCasterGoldRing    = 1u << 1;
inline constexpr uint32_t kCasterWaterWaves  = 1u << 2;

// 16-byte aligned scene parameter block shared identically between CPU and GPU Slang kernels.
struct alignas(16) CausticSceneParams {
    // Camera
    Vec3 cameraPos{0.0f, 2.35f, 3.25f};
    float cameraFovYDeg = 46.0f;

    Vec3 cameraTarget{0.0f, 0.15f, -0.15f};
    float time = 0.0f; // Animation time (seconds) for wavy water

    // Point light
    Vec3 lightPos{0.35f, 2.65f, 2.35f};
    float lightPower = 180.0f; // Radiant power (Watts per steradian * 4pi; intensity I = power / (4*pi))

    Vec3 lightColor{1.0f, 0.98f, 0.95f};
    uint32_t activeCasters = kCasterGlassSphere | kCasterGoldRing | kCasterWaterWaves;

    // Glass sphere (refractive + Cauchy dispersion)
    Vec3 sphereCenter{-1.05f, 0.52f, 0.05f};
    float sphereRadius = 0.48f;

    float glassCauchyA = 1.54f;
    float glassCauchyB = 0.042f; // Vivid prismatic RGB dispersion; set 0 for achromatic glass
    uint32_t enableDispersion = 1u;
    float floorHalfExtent = 3.0f;

    // Polished gold metal ring (open cylinder resting on y = 0)
    Vec3 ringCenter{1.05f, 0.0f, 0.05f};
    float ringInnerRadius = 0.56f;

    Vec3 goldF0{1.0f, 0.78f, 0.34f};
    float ringHeight = 0.34f;

    float ringOuterRadius = 0.64f;
    float waterBaseY = 0.88f;
    float waterHalfX = 1.05f;
    float waterHalfZ = 0.85f;

    Vec3 waterCenter{0.0f, 0.88f, -1.25f};
    float waterWaveAmp = 0.045f;

    float waterIor = 1.333f;
    float waterWaveFreq = 5.2f;
    float waterWaveSpeed = 2.4f;
    uint32_t floorCheckerboard = 1u;
};
static_assert(sizeof(CausticSceneParams) == 176);

[[nodiscard]] CausticSceneParams makeSceneParams(CausticScenePreset preset, float time = 0.0f) noexcept;
[[nodiscard]] NccSpaceParams makeSceneSpaceParams(const CausticSceneParams& params) noexcept;

struct SceneCameraRay {
    Vec3 origin{0.0f, 0.0f, 0.0f};
    Vec3 dir{0.0f, 0.0f, -1.0f};
};

struct SceneGbufferPixel {
    Vec4 posRough{0.0f, 0.0f, 0.0f, 1.0f};    // xyz = worldPos, w = roughness
    Vec4 normalValid{0.0f, 1.0f, 0.0f, 0.0f}; // xyz = normal, w = valid (>0 for diffuse caustic receiver)
    Vec4 albedoDepth{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = diffuse albedo, w = linear depth
    Vec4 directLight{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = direct lighting (or specular reflection), w = isCasterMask
};

struct ImageMetrics {
    float psnrDb = 0.0f;
    float relMse = 0.0f;
    float mse = 0.0f;
    float maxAbsDiff = 0.0f;
};

class CausticScene {
public:
    explicit CausticScene(const CausticSceneParams& params = makeSceneParams(CausticScenePreset::AllCombined)) noexcept;

    [[nodiscard]] const CausticSceneParams& params() const noexcept { return params_; }
    void setParams(const CausticSceneParams& params) noexcept { params_ = params; }

    // Evaluates wavy water surface height & analytic unit normal at (x, z).
    void evalWaterSurface(float x, float z, float& outY, Vec3& outNormal) const noexcept;

    // Diffuse floor albedo at (x, z).
    [[nodiscard]] Vec3 floorAlbedo(float x, float z) const noexcept;

    // Generates primary camera ray for pixel (px, py) with subpixel jitter (jx, jy) in [0, 1].
    [[nodiscard]] SceneCameraRay generateCameraRay(uint32_t px, uint32_t py,
                                                   uint32_t width, uint32_t height,
                                                   float jx = 0.5f, float jy = 0.5f) const noexcept;

    // Traces `photonBudget` caustic photons from the light toward active casters (L -> S+ -> D).
    // Appends valid diffuse receiver hits to `outHits`.
    void traceCausticPhotons(uint32_t photonBudget,
                             uint64_t seed,
                             std::vector<NccPhotonHit>& outHits) const;

    // Generates diffuse receiver negative-sample candidates across the visible floor / scene.
    void generateFloorNegativeCandidates(uint32_t count,
                                         uint64_t seed,
                                         std::vector<NccNegativeSample>& outNegatives) const;

    // Renders G-Buffer + direct lighting on CPU (for CPU tests & reference).
    void renderGbufferCpu(uint32_t width, uint32_t height, std::vector<SceneGbufferPixel>& outGbuf) const;

    // Renders a Ground Truth caustic irradiance map on the floor (or image pixels) by tracing
    // `totalPhotons` caustic photons and splatting into pixel footprints.
    void renderGroundTruthLightTracingCpu(uint32_t width,
                                          uint32_t height,
                                          uint32_t totalPhotons,
                                          uint64_t seed,
                                          std::vector<Vec3>& outHdrRgb) const;

    // Renders pure camera Path Tracing (no photon cache) at `spp` samples per pixel.
    void renderPathTracingCpu(uint32_t width,
                              uint32_t height,
                              uint32_t spp,
                              uint64_t seed,
                              std::vector<Vec3>& outHdrRgb) const;

private:
    CausticSceneParams params_{};
};

// Image evaluation & PPM output utilities (ACES filmic tonemapping + sRGB gamma)
[[nodiscard]] ImageMetrics computeImageMetrics(std::span<const Vec3> testImg,
                                               std::span<const Vec3> refImg,
                                               float relMseEps = 1e-2f) noexcept;
[[nodiscard]] Status writePpm(const std::filesystem::path& path,
                              uint32_t width,
                              uint32_t height,
                              std::span<const Vec3> hdrRgb,
                              float exposure = 1.0f);
[[nodiscard]] Status writePpmFromRgba(const std::filesystem::path& path,
                                      uint32_t width,
                                      uint32_t height,
                                      std::span<const Vec4> hdrRgba,
                                      float exposure = 1.0f);

} // namespace cyncc
