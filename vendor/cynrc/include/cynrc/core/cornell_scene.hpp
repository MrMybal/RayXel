// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrc/core/cpu_session.hpp"
#include "cynrc/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynrc {

struct CornellLightState {
    Vec3 center{0.0f, 0.998f, -0.15f};
    float halfSizeX = 0.32f;
    float halfSizeZ = 0.32f;
    Vec3 emission{14.0f, 12.5f, 10.0f};
};

struct CornellSceneParams {
    CornellLightState light{};
    uint32_t checkerboardCells = 10u; // High-frequency checkerboard on back wall (z = -1)
    bool enableCheckerboard = true;
};

struct CornellHit {
    bool hit = false;
    bool isEmitter = false;
    float t = 1e30f;
    Vec3 position{};
    Vec3 normal{};
    Vec3 diffuseAlbedo{};
    Vec3 specularAlbedo{};
    Vec3 emission{};
    float roughness = 1.0f;
    uint32_t materialId = 0u; // 0=neutral, 1=red, 2=green, 3=checkerboard, 4=box, 5=sphereMatte, 6=sphereGlossy, 7=light
};

struct CornellRenderConfig {
    uint32_t width = 64u;
    uint32_t height = 64u;
    uint32_t samplesPerPixel = 1u;
    uint32_t maxBounces = 8u;
    uint32_t trainPixelStride = 16u;  // 1 in N pixels spawns a training suffix (~2% when 50, ~6% at 64x64)
    uint32_t maxRenderBounces = 3u;   // Hard cap before forcing NRC query on render paths
    bool forceQueryAtFirstBounce = false; // If true, evaluates cache directly at bounce 1 (useful for demod stress test)
    bool useEmaForRender = true;
    bool keepTrainingData = false; // renderCornellNrcFrameCpu returns the traced records and vertices
    uint64_t frameSeed = 1ull;
};

struct CornellImageMetrics {
    double mse = 0.0;
    double relativeMse = 0.0;
    double psnrDb = 0.0;
    uint32_t nanOrInfCount = 0u;
};

// Analytical Cornell Box ray intersector (matches GPU Slang version identically)
[[nodiscard]] CornellHit intersectCornellBox(Vec3 rayOrigin,
                                             Vec3 rayDir,
                                             const CornellSceneParams& scene,
                                             float tMin = 1e-4f,
                                             float tMax = 1e20f) noexcept;

// Generates camera primary ray for pixel (px, py) with subpixel jitter (jx, jy) in [0, 1)
void generateCornellCameraRay(uint32_t px, uint32_t py,
                              uint32_t width, uint32_t height,
                              float jx, float jy,
                              Vec3& outOrigin, Vec3& outDir) noexcept;

// Reference CPU path tracer (Ground Truth multi-bounce or 1-bounce direct-only)
std::vector<Vec3> renderCornellReferenceCpu(const CornellSceneParams& scene,
                                            const CornellRenderConfig& cfg);

// Single frame of Path Tracing + CyNRC (records queries + suffixes, resolves queries with EMA, trains cache online)
struct CornellNrcFrameResult {
    std::vector<Vec3> image;
    uint32_t queryCount = 0u;
    uint32_t trainRecordCount = 0u;
    uint32_t trainVertexCount = 0u;
    NrcTrainStats trainStats{};
    // Filled only when CornellRenderConfig::keepTrainingData is set.
    std::vector<NrcTrainRecord> trainRecords;
    std::vector<NrcTrainVertex> trainVertices;
};

CornellNrcFrameResult renderCornellNrcFrameCpu(const CornellSceneParams& scene,
                                               const CornellRenderConfig& cfg,
                                               CpuNrcSession& session,
                                               bool runTraining = true);

// Render primary-hit G-Buffer surfaces (for Mode 3 Raster GI tests & parity)
void generateCornellGBufferCpu(const CornellSceneParams& scene,
                               uint32_t width, uint32_t height,
                               std::vector<NrcSurfaceSample>& outSamples,
                               std::vector<uint8_t>& outValidMask,
                               std::vector<Vec3>& outDirectLighting);

// Image quality metrics (clamped HDR or tonemapped comparison, optional pixel ROI)
[[nodiscard]] CornellImageMetrics computeImageMetrics(std::span<const Vec3> testImg,
                                                      std::span<const Vec3> refImg,
                                                      float relMseEps = 1e-2f,
                                                      float peakValue = 1.0f);

[[nodiscard]] CornellImageMetrics computeRegionMetrics(std::span<const Vec3> testImg,
                                                       std::span<const Vec3> refImg,
                                                       uint32_t width, uint32_t height,
                                                       uint32_t x0, uint32_t y0,
                                                       uint32_t x1, uint32_t y1,
                                                       float relMseEps = 1e-2f,
                                                       float peakValue = 1.0f);

// Write Reinhard-tonemapped + sRGB .ppm (P6) image for visual inspection
[[nodiscard]] Status writePpmImage(const std::filesystem::path& path,
                                   std::span<const Vec3> hdrImage,
                                   uint32_t width, uint32_t height,
                                   float exposure = 1.0f);

} // namespace cynrc
