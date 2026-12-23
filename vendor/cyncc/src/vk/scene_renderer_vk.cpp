// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/vk/scene_renderer.hpp"
#include "cyncc_scene_spirv.hpp"

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/vk/compute_kernel.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace cyncc::vk {

namespace {

constexpr uint32_t kLightGridRes = 512u;

std::span<const uint32_t> findSceneSpv(std::string_view name) noexcept {
    for (const auto& b : scene_detail::kBuiltinSpirv) {
        if (name == b.name) {
            return b.words;
        }
    }
    return {};
}

uint32_t divUp(uint32_t n, uint32_t g) noexcept {
    return (n == 0u) ? 0u : ((n + g - 1u) / g);
}

struct PhotonTracePC {
    uint32_t photonBudget;
    uint32_t maxPhotons;
    uint32_t frameSeed;
    uint32_t totalPhotonsNorm;
    uint32_t gridRes;
    uint32_t batchOffset;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(PhotonTracePC) == 32);

struct GbufPC {
    NccSpaceParams space;
    uint32_t width;
    uint32_t height;
    uint32_t maxNegatives;
    uint32_t frameSeed;
};
static_assert(sizeof(GbufPC) == 64);

struct EmitQueriesPC {
    NccSpaceParams space;
    uint32_t width;
    uint32_t height;
    uint32_t maxQueries;
    uint32_t pad0;
};
static_assert(sizeof(EmitQueriesPC) == 64);

struct CompositeGridPC {
    uint32_t width;
    uint32_t height;
    uint32_t gridRes;
    uint32_t pad0;
};
static_assert(sizeof(CompositeGridPC) == 16);

struct PathTracePC {
    uint32_t width;
    uint32_t height;
    uint32_t spp;
    uint32_t frameSeed;
};
static_assert(sizeof(PathTracePC) == 16);

Result<cynnl::vk::ComputeKernel> makeSceneKernel(const cynnl::vk::VkContext& ctx,
                                                 const char* name,
                                                 const char* entry,
                                                 uint32_t bufs,
                                                 uint32_t pcBytes,
                                                 VkPipelineCache cache) {
    cynnl::vk::ComputeKernelDesc desc{};
    desc.spirv = findSceneSpv(name);
    desc.entryPoint = entry;
    desc.storageBufferCount = bufs;
    desc.pushConstantBytes = pcBytes;
    desc.pipelineCache = cache;
    return cynnl::vk::ComputeKernel::create(ctx, desc);
}

} // namespace

struct VkCausticSceneRenderer::Impl : cynnl::HostAllocated {
    cynnl::vk::VkContext ctx{};
    cynnl::vk::DescriptorArena arena{};
    uint32_t maxWidth = 0u;
    uint32_t maxHeight = 0u;

    cynnl::vk::ComputeKernel kPhotonTrace{};
    cynnl::vk::ComputeKernel kSplatGrid{};
    cynnl::vk::ComputeKernel kGbuffer{};
    cynnl::vk::ComputeKernel kEmitQueries{};
    cynnl::vk::ComputeKernel kCompositeGrid{};
    cynnl::vk::ComputeKernel kPathTrace{};

    cynnl::vk::GpuBuffer sceneParamsBuf{};
    cynnl::vk::GpuBuffer gbufPosRough{};
    cynnl::vk::GpuBuffer gbufNormalValid{};
    cynnl::vk::GpuBuffer gbufAlbedoDepth{};
    cynnl::vk::GpuBuffer gbufDirectLight{};
    cynnl::vk::GpuBuffer floorGridBitsBuf{};
    cynnl::vk::GpuBuffer dummyBuf{};

    void updateSceneParams(VkCommandBuffer cmd, const CausticSceneParams& scene) const {
        ctx.barrierAllComputeTransfer(cmd); // the pass before may still read them
        ctx.table().vkCmdUpdateBuffer(cmd, sceneParamsBuf.handle(), 0, sizeof(CausticSceneParams), &scene);
        ctx.barrierTransferToCompute(cmd);
    }
};

VkCausticSceneRenderer::VkCausticSceneRenderer() = default;
VkCausticSceneRenderer::~VkCausticSceneRenderer() = default;
VkCausticSceneRenderer::VkCausticSceneRenderer(VkCausticSceneRenderer&&) noexcept = default;
VkCausticSceneRenderer& VkCausticSceneRenderer::operator=(VkCausticSceneRenderer&&) noexcept = default;

Result<VkCausticSceneRenderer> VkCausticSceneRenderer::create(const cynnl::vk::VkContext& ctx,
                                                              uint32_t maxWidth,
                                                              uint32_t maxHeight,
                                                              VkPipelineCache pipelineCache) {
    if (!ctx.valid() || maxWidth == 0u || maxHeight == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::create: invalid arguments");
    }

    auto impl = std::unique_ptr<Impl>(new Impl());
    impl->ctx = ctx;
    impl->maxWidth = maxWidth;
    impl->maxHeight = maxHeight;

    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = 3u;
    ad.setsPerPool = 128u;
    ad.maxBuffersPerSet = 12u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arenaRes.ok()) return arenaRes.status();
    impl->arena = std::move(arenaRes.value());

#define SCENE_KERNEL(member, name, entry, bufs, pc)                                \
    do {                                                                           \
        auto r = makeSceneKernel(ctx, name, entry, bufs, pc, pipelineCache);       \
        if (!r.ok()) return r.status();                                            \
        impl->member = std::move(r.value());                                       \
    } while (0)

    SCENE_KERNEL(kPhotonTrace,   "cyncc_scene_photon_trace",   "mainTracePhotons",       4u, sizeof(PhotonTracePC));
    SCENE_KERNEL(kSplatGrid,     "cyncc_scene_splat_grid",     "mainSplatPhotonsGrid",   4u, sizeof(PhotonTracePC));
    SCENE_KERNEL(kGbuffer,       "cyncc_scene_gbuffer",        "mainRenderGbuffer",      7u, sizeof(GbufPC));
    SCENE_KERNEL(kEmitQueries,   "cyncc_scene_emit_queries",   "mainEmitMode1Queries",   5u, sizeof(EmitQueriesPC));
    SCENE_KERNEL(kCompositeGrid, "cyncc_scene_composite_grid", "mainCompositeLightGrid", 7u, sizeof(CompositeGridPC));
    SCENE_KERNEL(kPathTrace,     "cyncc_scene_pathtrace",      "mainPathTrace",          2u, sizeof(PathTracePC));
#undef SCENE_KERNEL

    const VkBufferUsageFlags devUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkDeviceSize pixBytes = VkDeviceSize(maxWidth) * maxHeight * sizeof(Vec4);

#define SCENE_BUF(member, bytes)                                                                   \
    do {                                                                                           \
        auto r = cynnl::vk::GpuBuffer::create(ctx, (bytes), devUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); \
        if (!r.ok()) return r.status();                                                            \
        impl->member = std::move(r.value());                                                       \
    } while (0)

    SCENE_BUF(sceneParamsBuf,   sizeof(CausticSceneParams));
    SCENE_BUF(gbufPosRough,     pixBytes);
    SCENE_BUF(gbufNormalValid,  pixBytes);
    SCENE_BUF(gbufAlbedoDepth,  pixBytes);
    SCENE_BUF(gbufDirectLight,  pixBytes);
    SCENE_BUF(floorGridBitsBuf, VkDeviceSize(kLightGridRes) * kLightGridRes * 3u * sizeof(uint32_t));
    SCENE_BUF(dummyBuf,         64u);
#undef SCENE_BUF

    VkCausticSceneRenderer out{};
    out.impl_ = std::move(impl);
    return out;
}

Status VkCausticSceneRenderer::recordRenderGbuffer(VkCommandBuffer cmd,
                                                   const CausticSceneParams& scene,
                                                   uint32_t width,
                                                   uint32_t height,
                                                   cynnl::vk::BufferSlice negativeOut,
                                                   cynnl::vk::BufferSlice negativeCountOut,
                                                   uint32_t maxNegatives,
                                                   uint32_t frameSeed) {
    if (!impl_ || width > impl_->maxWidth || height > impl_->maxHeight) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::recordRenderGbuffer: invalid dimensions");
    }
    impl_->updateSceneParams(cmd, scene);

    const bool writeNegs = negativeOut.valid() && negativeCountOut.valid() && maxNegatives > 0u;
    const std::array<cynnl::vk::BufferSlice, 7> bufs = {
        impl_->sceneParamsBuf.slice(),
        impl_->gbufPosRough.slice(),
        impl_->gbufNormalValid.slice(),
        impl_->gbufAlbedoDepth.slice(),
        impl_->gbufDirectLight.slice(),
        writeNegs ? negativeOut : impl_->dummyBuf.slice(),
        writeNegs ? negativeCountOut : impl_->dummyBuf.slice()
    };
    GbufPC pc{makeSceneSpaceParams(scene), width, height, writeNegs ? maxNegatives : 0u, frameSeed};
    if (Status st = impl_->kGbuffer.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->kGbuffer.dispatch(cmd, divUp(width, 8u), divUp(height, 8u), 1u);
    impl_->ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkCausticSceneRenderer::recordTracePhotons(VkCommandBuffer cmd,
                                                  const CausticSceneParams& scene,
                                                  uint32_t photonBudget,
                                                  uint32_t frameSeed,
                                                  cynnl::vk::BufferSlice photonOut,
                                                  cynnl::vk::BufferSlice photonCountOut,
                                                  uint32_t maxPhotons,
                                                  cynnl::vk::VkTimestampProfiler* profiler,
                                                  uint32_t tsStartIdx,
                                                  uint32_t tsEndIdx) {
    if (!impl_ || !photonOut.valid() || !photonCountOut.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::recordTracePhotons: invalid arguments");
    }
    impl_->updateSceneParams(cmd, scene);
    if (profiler) profiler->writeTimestamp(cmd, tsStartIdx);

    const std::array<cynnl::vk::BufferSlice, 4> bufs = {
        impl_->sceneParamsBuf.slice(),
        photonOut,
        photonCountOut,
        impl_->dummyBuf.slice()
    };
    PhotonTracePC pc{photonBudget, maxPhotons, frameSeed, photonBudget, kLightGridRes, 0u, 0u, 0u};
    if (Status st = impl_->kPhotonTrace.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->kPhotonTrace.dispatchLinear(cmd, divUp(photonBudget, 128u));
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsEndIdx);
    return Status::success();
}

Status VkCausticSceneRenderer::recordEmitMode1Queries(VkCommandBuffer cmd,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      const NccSpaceParams& space,
                                                      cynnl::vk::BufferSlice queryOut,
                                                      cynnl::vk::BufferSlice queryCountOut,
                                                      uint32_t maxQueries) {
    if (!impl_ || !queryOut.valid() || !queryCountOut.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::recordEmitMode1Queries: invalid args");
    }
    const std::array<cynnl::vk::BufferSlice, 5> bufs = {
        impl_->gbufPosRough.slice(),
        impl_->gbufNormalValid.slice(),
        impl_->gbufAlbedoDepth.slice(),
        queryOut,
        queryCountOut
    };
    EmitQueriesPC pc{space, width, height, maxQueries, 0u};
    if (Status st = impl_->kEmitQueries.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->kEmitQueries.dispatch(cmd, divUp(width, 8u), divUp(height, 8u), 1u);
    impl_->ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkCausticSceneRenderer::recordCopyDirectLight(VkCommandBuffer cmd,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     cynnl::vk::BufferSlice hdrFramebuffer) {
    if (!impl_ || !hdrFramebuffer.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::recordCopyDirectLight: invalid args");
    }
    const VkDeviceSize bytes = VkDeviceSize(width) * height * sizeof(Vec4);
    impl_->ctx.barrierComputeToTransfer(cmd);
    VkBufferCopy region{0, hdrFramebuffer.offset, bytes};
    impl_->ctx.table().vkCmdCopyBuffer(cmd, impl_->gbufDirectLight.handle(), hdrFramebuffer.buffer, 1u, &region);
    impl_->ctx.barrierTransferToCompute(cmd);
    return Status::success();
}

Status VkCausticSceneRenderer::recordPathTrace(VkCommandBuffer cmd,
                                               const CausticSceneParams& scene,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t spp,
                                               uint32_t frameSeed,
                                               cynnl::vk::BufferSlice hdrOut) {
    if (!impl_ || !hdrOut.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::recordPathTrace: invalid args");
    }
    impl_->updateSceneParams(cmd, scene);
    const std::array<cynnl::vk::BufferSlice, 2> bufs = {impl_->sceneParamsBuf.slice(), hdrOut};
    PathTracePC pc{width, height, spp, frameSeed};
    if (Status st = impl_->kPathTrace.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->kPathTrace.dispatch(cmd, divUp(width, 8u), divUp(height, 8u), 1u);
    impl_->ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkCausticSceneRenderer::renderLightTracingReference(VkQueue queue,
                                                           VkCommandPool pool,
                                                           const CausticSceneParams& scene,
                                                           uint32_t width,
                                                           uint32_t height,
                                                           uint32_t totalPhotons,
                                                           uint32_t seed,
                                                           cynnl::vk::BufferSlice hdrOut) {
    if (!impl_ || !hdrOut.valid() || totalPhotons == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkCausticSceneRenderer::renderLightTracingReference: invalid args");
    }
    // 1. Render G-Buffer & clear floor irradiance grid
    Status st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
        (void)recordRenderGbuffer(cmd, scene, width, height);
        impl_->ctx.barrierComputeToTransfer(cmd);
        impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->floorGridBitsBuf.handle(), 0, impl_->floorGridBitsBuf.size(), 0u);
        impl_->ctx.barrierTransferToCompute(cmd);
    });
    if (!st.ok()) return st;

    // 2. Dispatch photons in chunks of 1M to stay responsive (no Windows TDR timeout!)
    constexpr uint32_t kChunk = 1000000u;
    for (uint32_t offset = 0u; offset < totalPhotons; offset += kChunk) {
        const uint32_t count = std::min(kChunk, totalPhotons - offset);
        st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
            const std::array<cynnl::vk::BufferSlice, 4> bufs = {
                impl_->sceneParamsBuf.slice(),
                impl_->dummyBuf.slice(),
                impl_->dummyBuf.slice(),
                impl_->floorGridBitsBuf.slice()
            };
            PhotonTracePC pc{count, 0u, seed, totalPhotons, kLightGridRes, offset, 0u, 0u};
            if (impl_->kSplatGrid.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena).ok()) {
                impl_->kSplatGrid.dispatchLinear(cmd, divUp(count, 128u));
            }
            impl_->ctx.barrierComputeToCompute(cmd);
        });
        if (!st.ok()) return st;
    }

    // 3. Composite splatted floor grid + direct lighting into hdrOut
    return cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
        const std::array<cynnl::vk::BufferSlice, 7> bufs = {
            impl_->sceneParamsBuf.slice(),
            impl_->gbufPosRough.slice(),
            impl_->gbufNormalValid.slice(),
            impl_->gbufAlbedoDepth.slice(),
            impl_->gbufDirectLight.slice(),
            impl_->floorGridBitsBuf.slice(),
            hdrOut
        };
        CompositeGridPC pc{width, height, kLightGridRes, 0u};
        if (impl_->kCompositeGrid.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena).ok()) {
            impl_->kCompositeGrid.dispatch(cmd, divUp(width, 8u), divUp(height, 8u), 1u);
        }
        impl_->ctx.barrierComputeToCompute(cmd);
    });
}

Status VkCausticSceneRenderer::downloadHdrImage(VkQueue queue,
                                                VkCommandPool pool,
                                                cynnl::vk::BufferSlice hdrBuf,
                                                uint32_t width,
                                                uint32_t height,
                                                std::vector<Vec3>& outRgb) const {
    if (!impl_ || !hdrBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "downloadHdrImage: invalid args");
    }
    const size_t pixelCount = static_cast<size_t>(width) * height;
    const VkDeviceSize bytes = VkDeviceSize(pixelCount) * sizeof(Vec4);
    auto stageRes = cynnl::vk::GpuBuffer::create(
        impl_->ctx, bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stageRes.ok()) return stageRes.status();

    Status st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
        impl_->ctx.barrierComputeToTransfer(cmd);
        VkBufferCopy copy{hdrBuf.offset, 0, bytes};
        impl_->ctx.table().vkCmdCopyBuffer(cmd, hdrBuf.buffer, stageRes.value().handle(), 1u, &copy);
        impl_->ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    std::vector<Vec4> tmp(pixelCount);
    if (Status dl = stageRes.value().downloadHost(tmp.data(), bytes); !dl.ok()) {
        return dl;
    }
    outRgb.resize(pixelCount);
    for (size_t i = 0; i < pixelCount; ++i) {
        outRgb[i] = {tmp[i].x, tmp[i].y, tmp[i].z};
    }
    return Status::success();
}

RasterCausticsInputs VkCausticSceneRenderer::rasterInputs(uint32_t width,
                                                          uint32_t height,
                                                          RasterCausticsResolution res) const noexcept {
    RasterCausticsInputs in{};
    if (!impl_) return in;
    in.gbufferPosRough = impl_->gbufPosRough.slice();
    in.gbufferNormalValid = impl_->gbufNormalValid.slice();
    in.gbufferAlbedoDepth = impl_->gbufAlbedoDepth.slice();
    in.width = width;
    in.height = height;
    in.resolution = res;
    return in;
}

cynnl::vk::BufferSlice VkCausticSceneRenderer::gbufferPosRough() const noexcept { return impl_ ? impl_->gbufPosRough.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkCausticSceneRenderer::gbufferNormalValid() const noexcept { return impl_ ? impl_->gbufNormalValid.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkCausticSceneRenderer::gbufferAlbedoDepth() const noexcept { return impl_ ? impl_->gbufAlbedoDepth.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkCausticSceneRenderer::gbufferDirectLight() const noexcept { return impl_ ? impl_->gbufDirectLight.slice() : cynnl::vk::BufferSlice{}; }

} // namespace cyncc::vk
