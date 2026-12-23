// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cybssrdf {

// Canonical backlit validation scene, in metres, shared identically between CPU and GPU (Slang):
//   Object 0: HumanSkin sphere (left, radius 0.045 m)
//   Object 1: Thin HumanSkin ear-like wedge / fin (center, thickness 0.0012 m -> 0.011 m, strongly backlit!)
//   Object 2: CandleWax cylinder (right, radius 0.032 m, height 0.095 m, warm backlit glow!)
//   Object 3: WhiteMarble pedestal / floor slab
// Illuminated by a strong warm key backlight behind the objects + soft front fill + sky ambient,
// specifically highlighting thin backlit regions where analytical dipoles fail and CyBSSRDF excels.
enum class SceneObjectId : uint32_t {
    SkinSphere = 0,
    SkinEarWedge = 1,
    WaxCylinder = 2,
    MarblePedestal = 3,
    None = 255
};

enum class SceneRenderMethod : uint32_t {
    RandomWalkGt = 0,     // volumetric Random-Walk ground truth, up to maxRwBounces
    AnalyticalBurley = 1, // Christensen-Burley dipole baseline
    CyBssrdfMode1 = 2,    // CyBSSRDF 1-probe PathTraceSurrogate (neural)
    CyBssrdfMode2 = 3     // CyBSSRDF 1-pass RealTimeEval (neural backlit + diffuse)
};

struct SceneImageMetrics {
    double psnrDb = 0.0;
    double relMse = 0.0;
    double backlitPsnrDb = 0.0; // Metrics restricted to the thin backlit ear/wax-edge pixels
    double backlitRelMse = 0.0;
    uint32_t backlitPixelCount = 0u;
};

struct SceneRenderParams {
    uint32_t width = 512u;
    uint32_t height = 288u;
    uint32_t spp = 64u;
    uint32_t maxRwBounces = 4096u; // safety limit, as RandomWalkConfig::maxBounces; low values darken the image
    uint32_t seed = 1337u;
    bool closeupEar = false; // If true, zooms camera onto the thin backlit ear wedge
};

// Computes PSNR and Relative MSE between `testRgb` and `refRgb` (3 floats per pixel, linear HDR).
// If `backlitMask` is non-empty (width*height uint8_t), also computes thin-backlit region metrics.
[[nodiscard]] SceneImageMetrics computeImageMetrics(std::span<const float> refRgb,
                                                    std::span<const float> testRgb,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    std::span<const uint8_t> backlitMask = {}) noexcept;

// Writes an ACES-tonemapped sRGB 8-bit binary PPM (P6) image from linear HDR RGB floats.
[[nodiscard]] Status writeHdrPpm(const std::filesystem::path& path,
                                 std::span<const float> linearRgb,
                                 uint32_t width,
                                 uint32_t height,
                                 float exposure = 1.0f);

// Writes a false-color heatmap PPM showing relative error |test - ref| / (ref + 0.05).
[[nodiscard]] Status writeErrorHeatmapPpm(const std::filesystem::path& path,
                                          std::span<const float> refRgb,
                                          std::span<const float> testRgb,
                                          uint32_t width,
                                          uint32_t height,
                                          float scale = 3.0f);

// CPU reference renderer of the backlit validation scene (for small sanity checks / masks).
// Also optionally outputs the thin-backlit pixel mask (1 on ear wedge / thin wax edges).
void renderBacklitSceneCpu(const SceneRenderParams& params,
                           SceneRenderMethod method,
                           const class BssrdfModel* model,
                           std::span<float> outLinearRgb,
                           std::span<uint8_t> outBacklitMask = {});

} // namespace cybssrdf
