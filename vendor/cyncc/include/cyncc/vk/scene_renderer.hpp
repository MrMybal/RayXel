// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// GPU analytic caustic scene renderer ("Glass Sphere + Gold Ring + Wavy Water"):
//   - GPU photon tracer (32k..131k+/frame -> NccPhotonHit buffer + negative candidates)
//   - GPU G-Buffer & direct lighting generator (for Mode 1 / Mode 3 / benchmarks)
//   - GPU pure 4 SPP Path Tracer (demonstrating missing L S+ D caustics)
//   - GPU Raw Photon Splatting & 10M-photon Ground Truth Light Tracing reference

#pragma once

#include "cyncc/core/caustic_scene.hpp"
#include "cyncc/vk/session.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/profiler.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace cyncc::vk {

class VkCausticSceneRenderer {
public:
    VkCausticSceneRenderer();
    ~VkCausticSceneRenderer();
    VkCausticSceneRenderer(const VkCausticSceneRenderer&) = delete;
    VkCausticSceneRenderer& operator=(const VkCausticSceneRenderer&) = delete;
    VkCausticSceneRenderer(VkCausticSceneRenderer&&) noexcept;
    VkCausticSceneRenderer& operator=(VkCausticSceneRenderer&&) noexcept;

    static Result<VkCausticSceneRenderer> create(const cynnl::vk::VkContext& ctx,
                                                 uint32_t maxWidth,
                                                 uint32_t maxHeight,
                                                 VkPipelineCache pipelineCache = VK_NULL_HANDLE);

    // Records GPU G-Buffer + direct lighting into internal buffers (also populates optional negative candidates).
    Status recordRenderGbuffer(VkCommandBuffer cmd,
                               const CausticSceneParams& scene,
                               uint32_t width,
                               uint32_t height,
                               cynnl::vk::BufferSlice negativeOut = {},
                               cynnl::vk::BufferSlice negativeCountOut = {},
                               uint32_t maxNegatives = 0u,
                               uint32_t frameSeed = 0u);

    // Records GPU caustic photon tracing (L -> S+ -> D) directly into VkNccSession's photon buffer.
    Status recordTracePhotons(VkCommandBuffer cmd,
                              const CausticSceneParams& scene,
                              uint32_t photonBudget,
                              uint32_t frameSeed,
                              cynnl::vk::BufferSlice photonOut,
                              cynnl::vk::BufferSlice photonCountOut,
                              uint32_t maxPhotons,
                              cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                              uint32_t tsStartIdx = 0u,
                              uint32_t tsEndIdx = 1u);

    // Records Mode 1 NccQuery emission for all diffuse pixels in the G-Buffer.
    Status recordEmitMode1Queries(VkCommandBuffer cmd,
                                  uint32_t width,
                                  uint32_t height,
                                  const NccSpaceParams& space,
                                  cynnl::vk::BufferSlice queryOut,
                                  cynnl::vk::BufferSlice queryCountOut,
                                  uint32_t maxQueries);

    // Copies direct lighting from G-Buffer into `hdrFramebuffer` (float4[W*H]).
    Status recordCopyDirectLight(VkCommandBuffer cmd,
                                 uint32_t width,
                                 uint32_t height,
                                 cynnl::vk::BufferSlice hdrFramebuffer);

    // Records GPU pure camera Path Tracing (no photon cache, e.g. 4 SPP).
    Status recordPathTrace(VkCommandBuffer cmd,
                           const CausticSceneParams& scene,
                           uint32_t width,
                           uint32_t height,
                           uint32_t spp,
                           uint32_t frameSeed,
                           cynnl::vk::BufferSlice hdrOut);

    // Renders Raw Photon Splatting (e.g. 64k photons) or Ground Truth Light Tracing (10M photons)
    // on GPU by accumulating caustic photon irradiance onto a high-res 2D floor grid and compositing.
    Status renderLightTracingReference(VkQueue queue,
                                       VkCommandPool pool,
                                       const CausticSceneParams& scene,
                                       uint32_t width,
                                       uint32_t height,
                                       uint32_t totalPhotons,
                                       uint32_t seed,
                                       cynnl::vk::BufferSlice hdrOut);

    // Downloads float4[W*H] HDR image from GPU into host Vec3 vector.
    Status downloadHdrImage(VkQueue queue,
                            VkCommandPool pool,
                            cynnl::vk::BufferSlice hdrBuf,
                            uint32_t width,
                            uint32_t height,
                            std::vector<Vec3>& outRgb) const;

    [[nodiscard]] RasterCausticsInputs rasterInputs(uint32_t width,
                                                      uint32_t height,
                                                      RasterCausticsResolution res = RasterCausticsResolution::Full) const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice gbufferPosRough() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice gbufferNormalValid() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice gbufferAlbedoDepth() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice gbufferDirectLight() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cyncc::vk
