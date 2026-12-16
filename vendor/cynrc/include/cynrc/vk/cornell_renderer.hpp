// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynrc/core/cornell_scene.hpp"
#include "cynrc/vk/session.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace cynrc::vk {

// Longest training suffix the GPU Cornell path tracer stores per ray (per-thread array in
// cornell_pathtrace.slang). recordPathTraceNrc refuses a session whose maxSuffixBounces is larger.
inline constexpr uint32_t kCornellGpuMaxSuffixBounces = 6u;

// GPU Vulkan Compute Cornell Box renderer (Ground Truth, 1-bounce, Wavefront PT + CyNRC, and G-Buffer Raster GI).
class VkCornellRenderer {
public:
    VkCornellRenderer();
    ~VkCornellRenderer();

    VkCornellRenderer(const VkCornellRenderer&) = delete;
    VkCornellRenderer& operator=(const VkCornellRenderer&) = delete;
    VkCornellRenderer(VkCornellRenderer&&) noexcept;
    VkCornellRenderer& operator=(VkCornellRenderer&&) noexcept;

    static Result<VkCornellRenderer> create(const cynnl::vk::VkContext& ctx,
                                            uint32_t width,
                                            uint32_t height);

    // Command-buffer recording helpers (zero CPU sync, ideal for Timestamp Query benchmarks)
    Status recordPathTraceNrc(VkCommandBuffer cmd,
                              const CornellSceneParams& scene,
                              VkNrcSession& session,
                              uint32_t frameIndex,
                              uint32_t spp = 1u,
                              uint32_t trainPixelStride = 50u,
                              bool runTraining = true,
                              bool forceFirstBounce = false,
                              bool resetAccum = true);

    Status recordGenerateGBuffer(VkCommandBuffer cmd,
                                 const CornellSceneParams& scene,
                                 uint32_t frameIndex = 1u);

    // High-level synchronous helpers (for quality validation tests & --dump-images)
    Result<std::vector<Vec3>> renderReference(VkQueue queue,
                                              VkCommandPool pool,
                                              const CornellSceneParams& scene,
                                              uint32_t totalSpp = 256u,
                                              uint32_t maxBounces = 8u,
                                              bool indirectOnly = false,
                                              bool centerPrimary = false,
                                              uint32_t frameSeed = 100u);

    // Runs one full frame: BeginFrame -> PathTraceNrc -> ResolveQueries -> [Train]
    // If readbackImage is false, skips staging download for fast training warmup.
    Result<std::vector<Vec3>> runNrcFrame(VkQueue queue,
                                          VkCommandPool pool,
                                          const CornellSceneParams& scene,
                                          VkNrcSession& session,
                                          uint32_t frameIndex,
                                          uint32_t spp = 1u,
                                          uint32_t trainPixelStride = 32u,
                                          bool runTraining = true,
                                          bool useEma = true,
                                          bool forceFirstBounce = false,
                                          bool readbackImage = true,
                                          uint32_t trainStepsOverride = 0u);

    // Evaluates Mode 3 Raster GI on the Cornell Box G-Buffer (returns indirect GI, or direct+indirect if addDirect=true)
    Result<std::vector<Vec3>> renderRasterGi(VkQueue queue,
                                             VkCommandPool pool,
                                             const CornellSceneParams& scene,
                                             VkNrcSession& session,
                                             RasterGiResolution resolution = RasterGiResolution::Full,
                                             bool useEma = true,
                                             bool addDirect = false);

    // Accessors for custom command buffer recording & benchmarks
    [[nodiscard]] uint32_t width() const noexcept;
    [[nodiscard]] uint32_t height() const noexcept;
    [[nodiscard]] uint32_t pixelCount() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice hdrFramebuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice indirectGiBuffer() const noexcept;
    [[nodiscard]] RasterGiInputs rasterGiInputs(RasterGiResolution res = RasterGiResolution::Full) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynrc::vk
