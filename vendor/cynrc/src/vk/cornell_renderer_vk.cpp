// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/vk/cornell_renderer.hpp"

#include "cynrc_cornell_spirv.hpp" // generated from cornell_programs.inc (always embedded)

#include "cynnl/vk/compute_kernel.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <vector>

namespace cynrc::vk {

namespace {

struct CornellGpuParams {
    float lightCenter[3];
    float lightHalfSizeX;

    float lightEmission[3];
    float lightHalfSizeZ;

    uint32_t width;
    uint32_t height;
    uint32_t frameIndex;
    uint32_t sppOffset;

    uint32_t sppCount;
    uint32_t maxBounces;
    uint32_t checkerboardCells;
    uint32_t flags;

    uint32_t trainPixelStride;
    uint32_t maxRenderBounces;
    uint32_t maxSuffixBounces;
    uint32_t maxQueries;

    uint32_t maxTrainRecords;
    uint32_t maxTrainVertices;
    float spreadTerminationC;
    float trainSpreadTerminationC;
};
static_assert(sizeof(CornellGpuParams) == 96);

Result<cynnl::vk::ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx,
                                            std::span<const uint32_t> spv,
                                            const char* entry,
                                            uint32_t bindingCount) {
    cynnl::vk::ComputeKernelDesc d{};
    d.spirv = spv;
    d.entryPoint = entry;
    d.storageBufferCount = bindingCount;
    d.pushConstantBytes = sizeof(CornellGpuParams);
    return cynnl::vk::ComputeKernel::create(ctx, d);
}

CornellGpuParams makeBaseParams(const CornellSceneParams& scene, uint32_t w, uint32_t h, uint32_t frameIdx) noexcept {
    CornellGpuParams p{};
    scene.light.center.storeTo(p.lightCenter);
    p.lightHalfSizeX = scene.light.halfSizeX;
    scene.light.emission.storeTo(p.lightEmission);
    p.lightHalfSizeZ = scene.light.halfSizeZ;
    p.width = w;
    p.height = h;
    p.frameIndex = frameIdx;
    p.checkerboardCells = scene.checkerboardCells;
    p.flags = scene.enableCheckerboard ? 1u : 0u;
    return p;
}

} // namespace

struct VkCornellRenderer::Impl {
    cynnl::vk::VkContext ctx;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t pixelCount = 0u;

    cynnl::vk::DescriptorArena arena; // only without VK_KHR_push_descriptor (implicit recycling)
    cynnl::vk::ComputeKernel kRef;
    cynnl::vk::ComputeKernel kNrc;
    cynnl::vk::ComputeKernel kGbuf;

    cynnl::vk::GpuBuffer hdrFb;
    cynnl::vk::GpuBuffer gPosRough;
    cynnl::vk::GpuBuffer gNormalValid;
    cynnl::vk::GpuBuffer gDiffuseDepth;
    cynnl::vk::GpuBuffer gSpecular;
    cynnl::vk::GpuBuffer gDirectLighting;
    cynnl::vk::GpuBuffer indirectGiOut;
    cynnl::vk::GpuBuffer readbackStaging;

    Status run(cynnl::vk::ComputeKernel& k, VkCommandBuffer cmd, std::span<const cynnl::vk::BufferSlice> bufs,
               const CornellGpuParams& pc, cynnl::vk::BindingHint hint) {
        if (auto st = k.bind(cmd, bufs, &pc, sizeof(pc), arena.valid() ? &arena : nullptr, hint); !st.ok()) {
            return st;
        }
        k.dispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
        return Status::success();
    }

    Result<std::vector<Vec3>> downloadFloat4Image(VkQueue queue, VkCommandPool pool,
                                                  const cynnl::vk::GpuBuffer& src,
                                                  bool divideByAlpha) const {
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(pixelCount) * 4u * sizeof(float);
        if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0u, 0u, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src.handle(), readbackStaging.handle(), 1u, &cp);
        }); !st.ok()) {
            return st;
        }
        std::vector<float> raw(static_cast<size_t>(pixelCount) * 4u, 0.0f);
        if (auto st = readbackStaging.downloadHost(raw.data(), bytes); !st.ok()) {
            return st;
        }
        std::vector<Vec3> img(pixelCount);
        for (uint32_t i = 0u; i < pixelCount; ++i) {
            const float invW = (divideByAlpha && raw[i * 4u + 3u] > 0.0f) ? (1.0f / raw[i * 4u + 3u]) : 1.0f;
            img[i] = Vec3(raw[i * 4u + 0u] * invW, raw[i * 4u + 1u] * invW, raw[i * 4u + 2u] * invW);
        }
        return img;
    }
};

VkCornellRenderer::VkCornellRenderer() = default;
VkCornellRenderer::~VkCornellRenderer() = default;
VkCornellRenderer::VkCornellRenderer(VkCornellRenderer&&) noexcept = default;
VkCornellRenderer& VkCornellRenderer::operator=(VkCornellRenderer&&) noexcept = default;

Result<VkCornellRenderer> VkCornellRenderer::create(const cynnl::vk::VkContext& ctx,
                                                    uint32_t width,
                                                    uint32_t height) {
    if (width == 0u || height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkCornellRenderer width/height must be > 0");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->width = width;
    impl->height = height;
    impl->pixelCount = width * height;

    if (!ctx.capabilities().supportsPushDescriptor) {
        auto arena = cynnl::vk::DescriptorArena::create(ctx);
        if (!arena.ok()) return arena.status();
        impl->arena = std::move(arena.value());
    }
    auto mk = [&](cynnl::vk::ComputeKernel& dst, std::span<const uint32_t> spv, const char* entry,
                  uint32_t bindings) -> Status {
        auto k = makeKernel(ctx, spv, entry, bindings);
        if (!k.ok()) return k.status();
        dst = std::move(k.value());
        return Status::success();
    };
    if (auto s = mk(impl->kRef, shaders::getCynrcCornellPathtraceRefSpv(), "mainCornellReference", 1u); !s.ok()) return s;
    if (auto s = mk(impl->kNrc, shaders::getCynrcCornellPathtraceNrcSpv(), "mainCornellPathTraceNrc", 7u); !s.ok()) return s;
    if (auto s = mk(impl->kGbuf, shaders::getCynrcCornellGbufferSpv(), "mainCornellGBuffer", 5u); !s.ok()) return s;

    const VkDeviceSize imgBytes = static_cast<VkDeviceSize>(impl->pixelCount) * 4u * sizeof(float);
    constexpr VkBufferUsageFlags kStorage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    auto allocDev = [&](cynnl::vk::GpuBuffer& dst) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, imgBytes, kStorage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    if (auto s = allocDev(impl->hdrFb); !s.ok()) return s;
    if (auto s = allocDev(impl->gPosRough); !s.ok()) return s;
    if (auto s = allocDev(impl->gNormalValid); !s.ok()) return s;
    if (auto s = allocDev(impl->gDiffuseDepth); !s.ok()) return s;
    if (auto s = allocDev(impl->gSpecular); !s.ok()) return s;
    if (auto s = allocDev(impl->gDirectLighting); !s.ok()) return s;
    if (auto s = allocDev(impl->indirectGiOut); !s.ok()) return s;

    auto stgRes = cynnl::vk::GpuBuffer::create(
        ctx, imgBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    impl->readbackStaging = std::move(stgRes.value());

    VkCornellRenderer renderer;
    renderer.impl_ = std::move(impl);
    return renderer;
}

Status VkCornellRenderer::recordPathTraceNrc(VkCommandBuffer cmd,
                                             const CornellSceneParams& scene,
                                             VkNrcSession& session,
                                             uint32_t frameIndex,
                                             uint32_t spp,
                                             uint32_t trainPixelStride,
                                             bool runTraining,
                                             bool forceFirstBounce,
                                             bool resetAccum) {
    if (session.config().maxSuffixBounces > kCornellGpuMaxSuffixBounces) {
        return Status::error(StatusCode::InvalidArgument,
                             "VkCornellRenderer: maxSuffixBounces exceeds kCornellGpuMaxSuffixBounces");
    }
    const std::array<cynnl::vk::BufferSlice, 7> bufs = {
        impl_->hdrFb.slice(),
        session.queryBuffer(),
        session.queryCountBuffer(),
        session.trainRecordBuffer(),
        session.trainRecordCountBuffer(),
        session.trainVertexBuffer(),
        session.trainVertexCountBuffer()
    };

    CornellGpuParams pc = makeBaseParams(scene, impl_->width, impl_->height, frameIndex);
    pc.sppOffset = 0u;
    pc.sppCount = std::max(spp, 1u);
    pc.maxBounces = 8u;
    if (resetAccum) pc.flags |= 2u;
    if (runTraining) pc.flags |= 8u;
    if (forceFirstBounce) pc.flags |= 16u;
    pc.trainPixelStride = std::max(trainPixelStride, 1u);
    pc.maxRenderBounces = 2u;
    pc.maxSuffixBounces = session.config().maxSuffixBounces;
    pc.maxQueries = static_cast<uint32_t>(session.queryBuffer().size / sizeof(NrcQuery));
    pc.maxTrainRecords = static_cast<uint32_t>(session.trainRecordBuffer().size / sizeof(NrcTrainRecord));
    pc.maxTrainVertices = static_cast<uint32_t>(session.trainVertexBuffer().size / sizeof(NrcTrainVertex));
    pc.spreadTerminationC = session.config().spreadTerminationC;
    pc.trainSpreadTerminationC = session.config().trainSpreadTerminationC;

    if (auto st = impl_->run(impl_->kNrc, cmd, bufs, pc, cynnl::vk::BindingHint::Static); !st.ok()) {
        return st;
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkCornellRenderer::recordGenerateGBuffer(VkCommandBuffer cmd,
                                                const CornellSceneParams& scene,
                                                uint32_t frameIndex) {
    const std::array<cynnl::vk::BufferSlice, 5> bufs = {
        impl_->gPosRough.slice(),
        impl_->gNormalValid.slice(),
        impl_->gDiffuseDepth.slice(),
        impl_->gSpecular.slice(),
        impl_->gDirectLighting.slice()
    };
    const CornellGpuParams pc = makeBaseParams(scene, impl_->width, impl_->height, frameIndex);
    if (auto st = impl_->run(impl_->kGbuf, cmd, bufs, pc, cynnl::vk::BindingHint::Static); !st.ok()) {
        return st;
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Result<std::vector<Vec3>> VkCornellRenderer::renderReference(VkQueue queue,
                                                             VkCommandPool pool,
                                                             const CornellSceneParams& scene,
                                                             uint32_t totalSpp,
                                                             uint32_t maxBounces,
                                                             bool indirectOnly,
                                                             bool centerPrimary,
                                                             uint32_t frameSeed) {
    constexpr uint32_t kChunkSpp = 32u;
    for (uint32_t done = 0u; done < totalSpp; done += kChunkSpp) {
        const uint32_t thisSpp = std::min(kChunkSpp, totalSpp - done);
        Status recSt = Status::success();
        auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
            const std::array<cynnl::vk::BufferSlice, 1> bufs = {impl_->hdrFb.slice()};

            CornellGpuParams pc = makeBaseParams(scene, impl_->width, impl_->height, frameSeed);
            pc.sppOffset = done;
            pc.sppCount = thisSpp;
            pc.maxBounces = maxBounces;
            if (done == 0u) pc.flags |= 2u;       // resetAccum
            if (indirectOnly) pc.flags |= 4u;     // indirectOnlyRef
            if (centerPrimary) pc.flags |= 32u;   // center-aligned primary ray (for G-Buffer GI comparison)

            recSt = impl_->run(impl_->kRef, cmd, bufs, pc, cynnl::vk::BindingHint::Static);
        });
        if (!st.ok()) return st;
        if (!recSt.ok()) return recSt;
    }

    return impl_->downloadFloat4Image(queue, pool, impl_->hdrFb, /*divideByAlpha=*/true);
}

Result<std::vector<Vec3>> VkCornellRenderer::runNrcFrame(VkQueue queue,
                                                         VkCommandPool pool,
                                                         const CornellSceneParams& scene,
                                                         VkNrcSession& session,
                                                         uint32_t frameIndex,
                                                         uint32_t spp,
                                                         uint32_t trainPixelStride,
                                                         bool runTraining,
                                                         bool useEma,
                                                         bool forceFirstBounce,
                                                         bool readbackImage,
                                                         uint32_t trainStepsOverride) {
    // When evaluating multiple SPP (e.g. 16 SPP for clean PSNR), accumulate 1 SPP per pass so
    // query buffer size never needs to exceed width * height!
    const uint32_t passes = std::max(spp, 1u);
    for (uint32_t p = 0u; p < passes; ++p) {
        const bool doTrainThisPass = runTraining && (p + 1u == passes);
        Status recSt = Status::success();
        auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
            session.recordBeginFrame(cmd);
            recSt = recordPathTraceNrc(cmd, scene, session, frameIndex + p * 997u, 1u,
                                       trainPixelStride, doTrainThisPass, forceFirstBounce, /*resetAccum=*/(p == 0u));
            if (recSt.ok()) {
                recSt = session.recordResolveQueries(cmd, impl_->hdrFb.slice(), impl_->pixelCount, useEma,
                                                     /*useAtomicAccum=*/false);
            }
            if (recSt.ok() && doTrainThisPass) {
                recSt = session.recordTrain(cmd, trainStepsOverride);
            }
        });
        if (!st.ok()) return st;
        if (!recSt.ok()) return recSt;
    }

    if (!readbackImage) {
        return std::vector<Vec3>{};
    }
    return impl_->downloadFloat4Image(queue, pool, impl_->hdrFb, /*divideByAlpha=*/true);
}

Result<std::vector<Vec3>> VkCornellRenderer::renderRasterGi(VkQueue queue,
                                                            VkCommandPool pool,
                                                            const CornellSceneParams& scene,
                                                            VkNrcSession& session,
                                                            RasterGiResolution resolution,
                                                            bool useEma,
                                                            bool addDirect) {
    Status recSt = Status::success();
    auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
        recSt = recordGenerateGBuffer(cmd, scene, 1u);
        if (recSt.ok()) {
            recSt = session.recordRasterGi(cmd, rasterGiInputs(resolution), impl_->indirectGiOut.slice(), useEma);
        }
    });
    if (!st.ok()) return st;
    if (!recSt.ok()) return recSt;

    auto giRes = impl_->downloadFloat4Image(queue, pool, impl_->indirectGiOut, /*divideByAlpha=*/false);
    if (!giRes.ok() || !addDirect) {
        return giRes;
    }

    auto dirRes = impl_->downloadFloat4Image(queue, pool, impl_->gDirectLighting, /*divideByAlpha=*/false);
    if (!dirRes.ok()) return dirRes.status();

    auto& gi = giRes.value();
    const auto& dir = dirRes.value();
    for (size_t i = 0; i < gi.size(); ++i) {
        gi[i] += dir[i];
    }
    return giRes;
}

uint32_t VkCornellRenderer::width() const noexcept { return impl_->width; }
uint32_t VkCornellRenderer::height() const noexcept { return impl_->height; }
uint32_t VkCornellRenderer::pixelCount() const noexcept { return impl_->pixelCount; }
cynnl::vk::BufferSlice VkCornellRenderer::hdrFramebuffer() const noexcept { return impl_->hdrFb.slice(); }
cynnl::vk::BufferSlice VkCornellRenderer::indirectGiBuffer() const noexcept { return impl_->indirectGiOut.slice(); }

RasterGiInputs VkCornellRenderer::rasterGiInputs(RasterGiResolution res) const noexcept {
    RasterGiInputs in{};
    in.gbufferPosRough = impl_->gPosRough.slice();
    in.gbufferNormalValid = impl_->gNormalValid.slice();
    in.gbufferDiffuseDepth = impl_->gDiffuseDepth.slice();
    in.gbufferSpecular = impl_->gSpecular.slice();
    in.cameraPos = Vec3(0.0f, 0.0f, 2.55f);
    in.width = impl_->width;
    in.height = impl_->height;
    in.resolution = res;
    in.bilateralDepthSigma = 0.05f;
    in.bilateralNormalPower = 32.0f;
    return in;
}

} // namespace cynrc::vk
