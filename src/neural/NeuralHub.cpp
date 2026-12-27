#include "rayxel/neural/NeuralHub.h"

#include "rayxel/core/Log.h"

// Include volk BEFORE VulkanInterop.h (required by volk when VK_NO_PROTOTYPES is active)
#include <volk.h>
#include "rayxel/interop/VulkanInterop.h"

#include <cynnl/core/types.hpp>
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/context.hpp>
#include <cynpg/vk/session.hpp>
#include <cynrc/vk/session.hpp>
#include <cynvc/vk/session.hpp>
#include <cyncc/vk/session.hpp>
#include <cybssrdf/bake/baker.hpp>
#include <cybssrdf/core/serializer.hpp>
#include <cybssrdf/vk/session_vk.hpp>
#include <cynkp/core/serializer.hpp>
#include <cynkp/vk/session_vk.hpp>
#include <cy3dgne/core/model.hpp>
#include <cy3dgne/vk/session_vk.hpp>
#include <cynfi/core/format.hpp>
#include <cynfi/vk/session.hpp>
#include <cyndl/vk.hpp>
#include <cyndl/quality_vk.hpp>
#include <cynm/core/container.hpp>
#include <cynm/vk/material.hpp>

#if defined(RAYXEL_DISTRIBUTION) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <ranges>
#include <span>
#include <string>

namespace rayxel::neural {

namespace {

constexpr u32 kNpgLobeCount = 4u;        // Preset::Balanced -> 4 vMF lobes
constexpr u32 kNvcClusterCount = 32u;    // LightCluster mode -> up to 32 light clusters in 1 pass
constexpr u32 kMaxNpgTrainSamples = 16384u;
constexpr u32 kMaxNvcTrainSamples = 32768u;
constexpr u32 kMaxTrainPaths = 16384u;
constexpr u32 kTrainHistoryStrideBytes = 1056u; // 32B header + 8 * 128B vertices (matches WavefrontCommon.slang)
constexpr f32 kNvcMinVisibility = 0.05f;

// 256-byte BDA descriptor for CyBSSRDF inline evaluation (matches WavefrontCommon.slang)
struct alignas(16) GpuBssrdfDeviceData {
    cynnl::vk::InlineEvalDesc desc{};        // 128 bytes
    cynnl::vk::InlineInferAddresses net{};   // 88 bytes
    f32 piMin = 0.05f;
    f32 sigmaMin = 0.05f;
    f32 deltaMax = 2.0f;
    f32 energyCap = 0.995f;                  // +16 = 232 bytes
    u32 flags = 0u;
    u32 pad[5]{};                            // +24 = 256 bytes
};
static_assert(sizeof(GpuBssrdfDeviceData) == 256, "GpuBssrdfDeviceData must be 256 bytes");
static_assert(offsetof(GpuBssrdfDeviceData, net) == 128 && offsetof(GpuBssrdfDeviceData, piMin) == 216);

// One CyNM material of the surface kernel (matches RxNeuralMaterial in NeuralMaterial.slang)
struct GpuNeuralMaterial {
    cynm::InlineMaterial net{};
    f32 sampling[4]{};
    f32 tiling = 1.0f;
    f32 pad[3]{};
};
static_assert(sizeof(GpuNeuralMaterial) == 288 && offsetof(GpuNeuralMaterial, sampling) == 256);

// GpuCameraParams of CyNKP (matches CynkpCameraParams in cynkp.slang). Positions are relative to
// the current camera, so large worlds keep their precision.
struct GpuNkpCamera {
    f32 posFov[4], forwardAspect[4], rightNear[4], upFar[4];
    f32 prevRow0[4], prevRow1[4], prevRow2[4], prevRow3[4];
};
static_assert(sizeof(GpuNkpCamera) == 128);

GpuNkpCamera packNkpCamera(const scene::GpuCamera& c) {
    const auto xyz = [](const scene::Vec4f& v) { return scene::Vec3f{v.x, v.y, v.z}; };
    const auto row = [](f32 (&out)[4], scene::Vec3f v, f32 w) { out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = w; };
    const scene::Vec3f prevFwd = xyz(c.prevForwardAndTanX), prevUp = xyz(c.prevUpAndTanY);
    const scene::Vec3f prevRight = scene::cross(prevFwd, prevUp), prevPos = xyz(c.prevCameraDelta);
    const f32 tanX = std::max(c.prevForwardAndTanX.w, 1e-6f), tanY = std::max(c.prevUpAndTanY.w, 1e-6f);
    GpuNkpCamera g{};
    row(g.posFov, {}, 2.0f * std::atan(c.upAndTanHalfY.w));
    row(g.forwardAspect, xyz(c.forwardAndFar), c.rightAndTanHalfX.w / std::max(c.upAndTanHalfY.w, 1e-6f));
    row(g.rightNear, xyz(c.rightAndTanHalfX), c.originAndNear.w);
    row(g.upFar, xyz(c.upAndTanHalfY), c.forwardAndFar.w);
    // CyNKP reads uv = clip / w * 0.5 + 0.5 with v down.
    row(g.prevRow0, prevRight * (1.0f / tanX), -scene::dot(prevRight, prevPos) / tanX);
    row(g.prevRow1, prevUp * (-1.0f / tanY), scene::dot(prevUp, prevPos) / tanY);
    row(g.prevRow2, prevFwd, -scene::dot(prevFwd, prevPos));
    row(g.prevRow3, prevFwd, -scene::dot(prevFwd, prevPos));
    return g;
}

// GbufferView::previousDepth of Cy3DGNE: depth of a still point in the previous view.
cy3dgne::Float4 previousDepth(const scene::GpuCamera& c) {
    const scene::Vec3f prevFwd{c.prevForwardAndTanX.x, c.prevForwardAndTanX.y, c.prevForwardAndTanX.z};
    const auto along = [&](const scene::Vec4f& v) { return scene::dot({v.x, v.y, v.z}, prevFwd); };
    const f32 right = along(c.rightAndTanHalfX) * c.rightAndTanHalfX.w;
    const f32 up = along(c.upAndTanHalfY) * c.upAndTanHalfY.w;
    return {2.0f * right, -2.0f * up, along(c.forwardAndFar) - right + up, -along(c.prevCameraDelta)};
}

std::filesystem::path resolveModelPath(const std::filesystem::path& file) {
    std::error_code ec;
    if (file.is_absolute()) return file;
#if defined(RAYXEL_DISTRIBUTION) && defined(_WIN32)
    wchar_t exe[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
    if (n && n < std::size(exe)) {
        const auto shipped = std::filesystem::path(exe).parent_path() / "models" / file;
        if (std::filesystem::is_regular_file(shipped, ec)) return shipped;
    }
#endif
    const std::filesystem::path local = std::filesystem::path("models") / file;
    if (std::filesystem::exists(local, ec)) return local;
#ifdef RAYXEL_MODELS_DIR
    const std::filesystem::path configured = std::filesystem::path(RAYXEL_MODELS_DIR) / file;
    if (std::filesystem::exists(configured, ec)) return configured;
#endif
    return local;
}

cynnl::vk::BufferSlice toSlice(rhi::Device& device, rhi::BufferHandle h,
                               u64 offset = 0ull, u64 size = 0ull) {
    auto vb = interop::vulkanBuffer(device, h);
    if (!vb) return {};
    const u64 sz = (size == 0ull) ? (vb.value().size - offset) : size;
    return cynnl::vk::BufferSlice{
        vb.value().buffer,
        vb.value().offset + offset,
        sz,
        vb.value().deviceAddress != 0ull ? (vb.value().deviceAddress + offset) : 0ull,
    };
}

Status toRayXelStatus(const cynnl::Status& st, const char* context) {
    if (st.ok()) return Status::ok();
    return Status::error(StatusCode::InternalError,
                         std::string(context) + ": " + std::string(st.message));
}

} // namespace

// ============================================================================
// NeuralDeviceRequest
// ============================================================================

struct NeuralDeviceRequest::Impl {
    bool enableCoopVec = true;
    bool enableCoopMat = true;
    bool asked = false;
    cynnl::vk::DeviceRequirements reqs{};
};

NeuralDeviceRequest::NeuralDeviceRequest(bool enableCoopVec, bool enableCoopMat)
    : impl_(std::make_unique<Impl>()) {
    impl_->enableCoopVec = enableCoopVec;
    impl_->enableCoopMat = enableCoopMat;
}

NeuralDeviceRequest::~NeuralDeviceRequest() = default;

rhi::HostDeviceRequestCallback NeuralDeviceRequest::callback() {
    Impl* impl = impl_.get();
    return [impl](const rhi::HostDeviceQuery& query) -> rhi::HostDeviceRequest {
        rhi::HostDeviceRequest out{};
        if (!impl || !query.instance || !query.physicalDevice) {
            return out;
        }
        impl->asked = true;
        cynnl::vk::DeviceRequirementsRequest req{};
        req.coopVec = impl->enableCoopVec;
        req.coopMat = impl->enableCoopMat;
        req.dp4a = true;
        req.floatAtomics = true;
        req.pushDescriptor = true;
        req.subgroupSizeControl = true;
        req.bufferDeviceAddress = true;

        auto pfn = reinterpret_cast<PFN_vkGetInstanceProcAddr>(query.getInstanceProcAddr);
        auto res = cynnl::vk::queryDeviceRequirements(
            reinterpret_cast<VkInstance>(query.instance),
            reinterpret_cast<VkPhysicalDevice>(query.physicalDevice),
            req, pfn);
        if (!res.ok()) {
            return out;
        }
        impl->reqs = res.value();
        for (const char* ext : impl->reqs.extensions) {
            if (ext != nullptr) {
                out.extensions.emplace_back(ext);
            }
        }
        out.featureChain = impl->reqs.featureChain();
        return out;
    };
}

bool NeuralDeviceRequest::usable() const noexcept {
    return impl_ && impl_->asked && impl_->reqs.usable();
}

// ============================================================================
// NeuralHub
// ============================================================================

struct NeuralHub::Impl {
    rhi::Device* device = nullptr;
    cynnl::vk::VkContext vkCtx{};
    std::unique_ptr<cyndl::VkNdlSession> ndl;
    std::unique_ptr<cyndl::VkQualitySession> quality;
    NdlSettings ndlCfg{};
    bool ndlMoving = false;
    const void* ndlScene = nullptr;
    u64 ndlWorld = 0;
    NdlStart ndlStart = NdlStart::Cold;
    std::string ndlWeights;            // NdlSettings::weights of the current session
    std::filesystem::path ndlSnapshot; // file it started from, empty for a cold start
    cyndl::Bounds ndlBounds{};         // of the baked grids
    bool ndlHybrid = false;
    u64 ndlUpdates = 0;
    u64 ndlFrames = 0, ndlTraced = 0;
    NdlModel ndlModel = NdlModel::Balanced;
    u32 ndlCapacity = 0;

    cynrc::vk::VkNrcSession nrc{};
    cynpg::vk::VkNpgSession npg{};
    cynvc::vk::VkNvcSession nvc{};
    cyncc::vk::VkNccSession ncc{};
    cybssrdf::vk::VkBssrdfSession bssrdf{};
    cynkp::vk::VkNkpSession nkp{};
    cy3dgne::vk::VkEnhancerSession enhancer3d{};
    cynfi::vk::VkNfiSession nfi{};

    // CyNM: one inference-only network per material, and the table the surface kernel reads.
    std::vector<cynm::VkNeuralMaterial> materials;
    std::vector<scene::NeuralMaterialDesc> materialKey;
    rhi::BufferHandle materialTableBuf{};

    u32 postWidth = 0u;
    u32 postHeight = 0u;
    bool nkpUpscale = false;
    bool interpolated = false;
    rhi::BufferHandle guideDepthBuf{};
    rhi::BufferHandle guideMotionBuf{};
    bool nkpReady = false;
    bool nkpAnalyticalMode = false;
    bool nkpFast = false;
    bool g3dReady = false;
    bool g3dHasNeuralModel = false;
    bool nfiReady = false;
    bool nfiHasPrevFrame = false;
    u64 nfiFrameId = 0ull; // names the content of postPrevHdrBuf
    rhi::BufferHandle nkpCameraBuf{};

    // Post-process flat exchange buffers (sized to postWidth * postHeight)
    rhi::BufferHandle postHdrBuf{};
    rhi::BufferHandle postHdrOutBuf{};
    rhi::BufferHandle postPrevHdrBuf{};
    rhi::BufferHandle postPrevDepthNormBuf{};
    rhi::BufferHandle postDiffDemodBuf{};
    rhi::BufferHandle postSpecDemodBuf{};
    rhi::BufferHandle postDiffAlbedoBuf{};
    rhi::BufferHandle postSpecAlbedoBuf{};
    rhi::BufferHandle postEmissiveBuf{};
    rhi::BufferHandle postDepthBuf{};
    rhi::BufferHandle postDepthNormBuf{};
    rhi::BufferHandle postNormalRoughBuf{};
    rhi::BufferHandle postNormalMetaViewBuf{};
    rhi::BufferHandle postMotionUvBuf{};
    rhi::BufferHandle postMotionPxBuf{};
    rhi::BufferHandle postMatClassBuf{};
    rhi::BufferHandle postAlbedoRoughBuf{};

    scene::Vec3f boundsMin{-1.5f, -0.5f, -1.5f};
    scene::Vec3f boundsMax{1.5f, 2.5f, 1.5f};

    // Wavefront exchange buffers (GPU-only + BDA)
    u32 pixelCapacity = 0u;
    rhi::BufferHandle nrcAccumBuf{};       // float4[pixelCapacity]
    rhi::BufferHandle nccAccumBuf{};       // float4[pixelCapacity]
    rhi::BufferHandle npgQueriesBuf{};     // CynpgQuery[pixelCapacity]
    rhi::BufferHandle npgLobesBuf{};       // CynpgLobe[pixelCapacity * kNpgLobeCount]
    rhi::BufferHandle nvcQueriesBuf{};     // CynvcQuery[pixelCapacity]
    rhi::BufferHandle nvcVisOutBuf{};      // float[pixelCapacity * kNvcClusterCount]

    // Fixed-size online training & descriptor buffers
    rhi::BufferHandle npgTrainSamplesBuf{};
    rhi::BufferHandle npgTrainCountBuf{};
    rhi::BufferHandle nvcTrainSamplesBuf{};
    rhi::BufferHandle nvcTrainCountBuf{};
    rhi::BufferHandle trainHistoryBuf{};
    rhi::BufferHandle trainHistoryCountBuf{};
    rhi::BufferHandle bssrdfDeviceDataBuf{};

    bool initialized = false;

    void destroyPixelBuffers() {
        if (!device) return;
        auto kill = [&](rhi::BufferHandle& b) {
            if (b.valid()) { device->destroyBuffer(b); b = {}; }
        };
        kill(nrcAccumBuf);
        kill(nccAccumBuf);
        kill(npgQueriesBuf);
        kill(npgLobesBuf);
        kill(nvcQueriesBuf);
        kill(nvcVisOutBuf);
        pixelCapacity = 0u;
    }

    void destroyPostBuffers() {
        if (!device) return;
        auto kill = [&](rhi::BufferHandle& b) {
            if (b.valid()) { device->destroyBuffer(b); b = {}; }
        };
        kill(guideDepthBuf);
        kill(guideMotionBuf);
        interpolated = false;
        kill(postHdrBuf);
        kill(postHdrOutBuf);
        kill(postPrevHdrBuf);
        kill(postPrevDepthNormBuf);
        kill(postDiffDemodBuf);
        kill(postSpecDemodBuf);
        kill(postDiffAlbedoBuf);
        kill(postSpecAlbedoBuf);
        kill(postEmissiveBuf);
        kill(postDepthBuf);
        kill(postDepthNormBuf);
        kill(postNormalRoughBuf);
        kill(postNormalMetaViewBuf);
        kill(postMotionUvBuf);
        kill(postMotionPxBuf);
        kill(postMatClassBuf);
        kill(postAlbedoRoughBuf);
        nkp = cynkp::vk::VkNkpSession{};
        enhancer3d = cy3dgne::vk::VkEnhancerSession{};
        nfi = cynfi::vk::VkNfiSession{};
        nkpReady = false;
        g3dReady = false;
        nfiReady = false;
        nfiHasPrevFrame = false;
        postWidth = 0u;
        postHeight = 0u;
    }

    void destroyFixedBuffers() {
        if (!device) return;
        auto kill = [&](rhi::BufferHandle& b) {
            if (b.valid()) { device->destroyBuffer(b); b = {}; }
        };
        kill(npgTrainSamplesBuf);
        kill(npgTrainCountBuf);
        kill(nvcTrainSamplesBuf);
        kill(nvcTrainCountBuf);
        kill(trainHistoryBuf);
        kill(trainHistoryCountBuf);
        kill(bssrdfDeviceDataBuf);
        kill(nkpCameraBuf);
        kill(materialTableBuf);
        materials.clear();
        materialKey.clear();
    }

    Status createGpuBuffer(u64 sizeBytes, const char* name, rhi::BufferHandle& out) {
        rhi::BufferDesc d{};
        d.size = std::max<u64>(sizeBytes, 64ull);
        d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                  rhi::BufferUsage::TransferSrc | rhi::BufferUsage::ShaderDeviceAddress;
        d.memory = rhi::MemoryUsage::GpuOnly;
        d.registerBindless = false;
        d.debugName = name;
        auto r = device->createBuffer(d);
        if (!r) return r.status();
        out = r.value();
        return Status::ok();
    }

    template <typename Fn>
    Status runStagingUpload(u64 stagingBytes, const char* debugName, Fn&& recordFn) {
        if (stagingBytes == 0ull) return Status::ok();
        rhi::BufferDesc sd{};
        sd.size = stagingBytes;
        sd.usage = rhi::BufferUsage::TransferSrc;
        sd.memory = rhi::MemoryUsage::CpuToGpu;
        sd.registerBindless = false;
        sd.debugName = debugName;
        auto sbRes = device->createBuffer(sd);
        if (!sbRes) return sbRes.status();
        const rhi::BufferHandle sb = sbRes.value();

        auto mapRes = device->mapBuffer(sb);
        if (!mapRes) { device->destroyBuffer(sb); return mapRes.status(); }

        auto vb = interop::vulkanBuffer(*device, sb);
        if (!vb) { device->unmapBuffer(sb); device->destroyBuffer(sb); return vb.status(); }

        cynnl::vk::StagingRange range{};
        range.buffer = cynnl::vk::BufferSlice{
            vb.value().buffer, vb.value().offset, stagingBytes, vb.value().deviceAddress};
        range.mapped = mapRes.value();

        Status recSt = Status::ok();
        Status runSt = interop::runOnQueue(*device, rhi::QueueType::Graphics, [&](VkCommandBuffer cmd) {
            recSt = recordFn(cmd, range);
        });
        device->unmapBuffer(sb);
        device->destroyBuffer(sb);
        if (!runSt) return runSt;
        return recSt;
    }

    // A larger inference grid needs a new session. Save the whole training
    // state, including the EMA and optimizer, only when we outgrow capacity.
    Status downloadNdl(cynnl::vk::VkNetwork& net, cynnl::CpuNetwork& model) {
        const auto bytes = net.downloadStagingBytes();
        std::vector<u8> data(bytes);
        rhi::BufferDesc desc{};
        desc.size = bytes;
        desc.usage = rhi::BufferUsage::TransferDst;
        desc.memory = rhi::MemoryUsage::GpuToCpu;
        desc.registerBindless = false;
        desc.debugName = "RayXel.CyNDL.Readback";
        auto buffer = device->createBuffer(desc);
        if (!buffer) return buffer.status();
        const auto handle = buffer.value();
        const auto slice = toSlice(*device, handle);
        Status recorded = Status::ok();
        auto st = interop::runOnQueue(*device, rhi::QueueType::Graphics, [&](VkCommandBuffer cmd) {
            recorded = toRayXelStatus(net.recordDownloadToCpu(cmd, slice), "CyNDL readback");
        });
        if (st && recorded) st = device->readBuffer(handle, data.data(), bytes);
        device->destroyBuffer(handle);
        if (!st) return st;
        if (!recorded) return recorded;
        return toRayXelStatus(net.applyDownloadToCpu(data.data(), bytes, model), "CyNDL resize");
    }

    u64 seed = 42ull;
    bool nrcReady = false;
    bool npgReady = false;
    bool nvcReady = false;
    bool nccReady = false;
    bool bssrdfReady = false;

    Status ensureNrc() {
        if (nrcReady) return Status::ok();
        cynrc::vk::VkNrcCreateInfo info{};
        info.config = cynrc::NrcConfig::makePreset(
            cynrc::NrcPreset::Balanced,
            {boundsMin.x, boundsMin.y, boundsMin.z},
            {boundsMax.x, boundsMax.y, boundsMax.z});
        info.config.seed = seed;
        info.config.trainBatchSize = 16384u;
        info.config.trainStepsPerFrame = 2u;
        info.config.bootstrapMinTrainSteps = 2u;
        info.config.enableReflectanceFactorization = true;
        info.config.maxTrainRadiance = 100.0f;
        info.modes = cynrc::vk::kNrcModeQueries; // no inline kernels, no raster GI buffers
        info.maxQueries = 1'048'576u;
        info.maxTrainRecords = kMaxTrainPaths;
        info.maxTrainVertices = kMaxTrainPaths * 8u;
        info.deviceAddressBuffers = true;

        auto res = cynrc::vk::VkNrcSession::create(vkCtx, info);
        if (!res.ok()) return toRayXelStatus(res.status(), "VkNrcSession::create");
        nrc = std::move(res.value());
        if (Status st = runStagingUpload(nrc.uploadStagingBytes(), "RayXel.NRC.InitStaging",
                                         [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                                             return toRayXelStatus(nrc.recordResetCache(cmd, r, seed),
                                                                   "CyNRC recordResetCache");
                                         }); !st) {
            return st;
        }
        nrcReady = true;
        return Status::ok();
    }

    Status ensureNpg() {
        if (npgReady) return Status::ok();
        cynpg::vk::VkNpgCreateInfo info{};
        info.config.preset = cynpg::Preset::Balanced;
        info.config.bounds = {
            {boundsMin.x, boundsMin.y, boundsMin.z},
            {boundsMax.x, boundsMax.y, boundsMax.z},
        };
        info.config.maxInferBatchSize = NeuralHub::bounceBatchSize;
        info.config.maxTrainBatchSize = kMaxNpgTrainSamples;
        info.config.seed = seed;
        info.deviceAddressBuffers = true;

        auto res = cynpg::vk::VkNpgSession::create(vkCtx, info);
        if (!res.ok()) return toRayXelStatus(res.status(), "VkNpgSession::create");
        npg = std::move(res.value());
        if (Status st = runStagingUpload(npg.uploadStagingBytes(), "RayXel.NPG.InitStaging",
                                         [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                                             return toRayXelStatus(npg.recordInitialize(cmd, r),
                                                                   "CyNPG recordInitialize");
                                         }); !st) {
            return st;
        }
        npgReady = true;
        return Status::ok();
    }

    Status ensureNvc() {
        if (nvcReady) return Status::ok();
        cynvc::vk::VkNvcSessionCreateInfo info{};
        info.config = cynvc::NvcConfig::fromPreset(
            cynvc::NvcPreset::Balanced,
            cynvc::EncodingMode::LightCluster,
            kNvcClusterCount);
        info.config.worldMin = {boundsMin.x, boundsMin.y, boundsMin.z};
        info.config.worldMax = {boundsMax.x, boundsMax.y, boundsMax.z};
        info.config.minVisibility = kNvcMinVisibility;
        info.config.maxTrackedLights = kNvcClusterCount;
        info.config.seed = seed;
        info.maxQueryBatchSize = NeuralHub::bounceBatchSize;
        info.maxTrainBatchSize = kMaxNvcTrainSamples;
        info.enableTraining = true;
        info.enableDeviceAddressBuffers = true;

        auto res = cynvc::vk::VkNvcSession::create(vkCtx, info);
        if (!res.ok()) return toRayXelStatus(res.status(), "VkNvcSession::create");
        nvc = std::move(res.value());
        if (Status st = runStagingUpload(nvc.uploadStagingBytes(), "RayXel.NVC.InitStaging",
                                         [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                                             return toRayXelStatus(nvc.recordReinitialize(cmd, r, seed),
                                                                   "CyNVC recordReinitialize");
                                         }); !st) {
            return st;
        }
        nvcReady = true;
        return Status::ok();
    }

    Status ensureNcc() {
        if (nccReady) return Status::ok();
        cyncc::NccSpaceParams sp{};
        sp.aabbMin = {boundsMin.x, boundsMin.y, boundsMin.z};
        sp.aabbMax = {boundsMax.x, boundsMax.y, boundsMax.z};
        sp.maxCausticIrradiance = 64.0f;
        sp.irradianceFloor = 0.05f;
        sp.flags = cyncc::kSpaceFlagDivideByPi;
        sp.causticScale = 1.0f;

        cyncc::vk::VkNccCreateInfo info{};
        info.config = cyncc::makePresetConfig(cyncc::NccPreset::Balanced, sp);
        info.config.density.fineCellSize = 0.025f;
        info.config.density.minFinePhotons = 4u;
        info.config.density.negativeTargetFloor = 0.0f;
        info.config.trainBatchSize = 16384u;
        info.config.trainStepsPerFrame = 2u;
        info.config.seed = seed + 1337ull;
        info.maxPhotons = 131072u;
        info.maxQueries = 1'048'576u;
        info.maxNegatives = 32768u;
        info.maxRasterWidth = 64u;
        info.maxRasterHeight = 64u;
        info.deviceAddressBuffers = true;

        auto res = cyncc::vk::VkNccSession::create(vkCtx, info);
        if (!res.ok()) return toRayXelStatus(res.status(), "VkNccSession::create");
        ncc = std::move(res.value());
        if (Status st = runStagingUpload(ncc.uploadStagingBytes(), "RayXel.NCC.InitStaging",
                                         [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                                             return toRayXelStatus(ncc.recordResetCache(cmd, r, seed + 1337ull),
                                                                   "CyNCC recordResetCache");
                                         }); !st) {
            return st;
        }
        nccReady = true;
        return Status::ok();
    }

    Status ensureBssrdf() {
        if (bssrdfReady) return Status::ok();
        // Models baked before the energy fix of December 2026 are too dark. They have no unit.
        const auto usable = [](const cybssrdf::BssrdfModel& m) { return m.metadata().unitsPerMeter > 0.0f; };
        const auto shipped = resolveModelPath("cybssrdf_universal.cybssrdf");
        std::error_code ec;
        const auto cache = std::filesystem::temp_directory_path(ec) / "rayxel_cybssrdf_universal_v2.cybssrdf";
        cybssrdf::BssrdfModel model{};
        bool loaded = false;
        for (const auto& path : {shipped, cache}) {
            if (loaded || !std::filesystem::exists(path, ec)) continue;
            auto res = cybssrdf::loadModelFromFile(path);
            if (!res.ok() || !usable(res.value())) {
                detail::log(LogLevel::Warning, "CyBSSRDF model refused: %s", pathText(path).c_str());
                continue;
            }
            model = std::move(res.value());
            loaded = true;
        }
        if (!loaded) {
            detail::log(LogLevel::Warning, "CyBSSRDF model missing, baking a small one on the CPU: %s", pathText(shipped).c_str());
            cybssrdf::BakeConfig bcfg{};
            bcfg.backend = cybssrdf::BakeBackend::Cpu;
            bcfg.preset = cybssrdf::ModelPreset::Balanced;
            bcfg.material = cybssrdf::MaterialPreset::Universal;
            bcfg.steps = 120u;
            bcfg.batchSize = 256u;
            bcfg.walksPerSample = 8u;
            bcfg.seed = seed;
            auto bakeRes = cybssrdf::bakeCpu(bcfg);
            if (!bakeRes.ok()) return toRayXelStatus(bakeRes.status(), "CyBSSRDF bakeCpu");
            model = std::move(bakeRes.value().model);
            (void)cybssrdf::saveModelToFile(model, cache);
        }

        cybssrdf::vk::VkBssrdfSessionCreateInfo info{};
        info.backend = cybssrdf::Backend::NeuralAuto;
        info.maxInferBatchSize = 65536u;
        info.useEmaWeights = true;
        info.enableInlineBda = true;
        auto sessRes = cybssrdf::vk::VkBssrdfSession::create(vkCtx, model, info);
        if (!sessRes.ok()) {
            return Status::error(StatusCode::InternalError,
                                 "VkBssrdfSession::create failed: " + sessRes.status().message);
        }
        bssrdf = std::move(sessRes.value());

        if (Status st = runStagingUpload(bssrdf.uploadStagingBytes(), "RayXel.BSSRDF.Staging",
                                         [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                                             return toRayXelStatus(bssrdf.recordUploadWeights(cmd, model, r),
                                                                   "CyBSSRDF recordUploadWeights");
                                         }); !st) {
            return st;
        }

        // Pack 256-byte BssrdfDeviceData BDA block for WavefrontShadeSurface
        auto addrRes = bssrdf.inlineAddresses();
        if (!addrRes.ok()) {
            return Status::error(StatusCode::InternalError,
                                 "CyBSSRDF inlineAddresses failed: " + addrRes.status().message);
        }
        GpuBssrdfDeviceData bd{};
        bd.desc = bssrdf.inlineDescBuffer().desc();
        bd.net = addrRes.value();
        const auto& decode = bssrdf.decodeConstants();
        bd.piMin = decode.piMin;
        bd.sigmaMin = decode.sigmaMin;
        bd.deltaMax = decode.deltaMax;
        bd.energyCap = decode.energyCap;
        bd.flags = 1u;

        if (!bssrdfDeviceDataBuf.valid()) {
            if (Status st = createGpuBuffer(sizeof(GpuBssrdfDeviceData), "RayXel.BSSRDF.DeviceData",
                                            bssrdfDeviceDataBuf); !st) return st;
        }
        if (Status st = device->uploadBuffer(bssrdfDeviceDataBuf, &bd, sizeof(bd)); !st) return st;

        bssrdfReady = true;
        return Status::ok();
    }

    Status ensureMaterials(std::span<const scene::NeuralMaterialDesc> wanted) {
        if (materialTableBuf.valid() && std::ranges::equal(wanted, materialKey)) return Status::ok();
        (void)device->waitIdle();
        if (materialTableBuf.valid()) { device->destroyBuffer(materialTableBuf); materialTableBuf = {}; }
        materials.clear();
        materialKey.clear();
        std::vector<GpuNeuralMaterial> table;
        for (const auto& d : wanted) {
            const auto path = resolveModelPath(d.asset);
            auto asset = cynm::load(path);
            if (!asset.ok()) return toRayXelStatus(asset.status(), ("CyNM " + pathText(path)).c_str());
            if (const u32 w = asset.value().network.config().mlp.hiddenWidth; w != 16u && w != 32u && w != 64u)
                return Status::error(StatusCode::UnsupportedFeature,
                                     "CyNM " + pathText(path) + ": hidden width must be 16, 32 or 64");
            cynm::VkNeuralMaterialDesc desc{};
            desc.maxSamples = 1024u; // evaluated inline, the batch buffers stay minimal
            desc.deviceAddresses = true;
            auto created = cynm::VkNeuralMaterial::create(vkCtx, asset.value(), desc);
            if (!created.ok()) return toRayXelStatus(created.status(), "VkNeuralMaterial::create");
            auto mat = std::move(created.value());
            if (Status st = runStagingUpload(mat.uploadStagingBytes(), "RayXel.CyNM.Staging",
                                             [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                                                 return toRayXelStatus(mat.recordUpload(cmd, asset.value(), r),
                                                                       "CyNM recordUpload");
                                             }); !st) return st;
            auto record = mat.inlineMaterial();
            if (!record.ok()) return toRayXelStatus(record.status(), "CyNM inlineMaterial");
            const auto& g = asset.value().samplingGuide;
            GpuNeuralMaterial gm{};
            gm.net = record.value();
            gm.sampling[0] = g.diffuseWeight;
            gm.sampling[1] = g.specRoughness;
            gm.sampling[2] = g.coatWeight;
            gm.sampling[3] = g.coatRoughness;
            gm.tiling = d.tiling;
            table.push_back(gm);
            materials.push_back(std::move(mat));
        }
        const u64 bytes = table.size() * sizeof(GpuNeuralMaterial);
        if (Status st = createGpuBuffer(bytes, "RayXel.CyNM.Table", materialTableBuf); !st) return st;
        if (bytes) {
            if (Status st = device->uploadBuffer(materialTableBuf, table.data(), bytes); !st) return st;
        }
        materialKey.assign(wanted.begin(), wanted.end());
        return Status::ok();
    }

    Status ensurePostBuffers(u32 w, u32 h) {
        if (w == 0u || h == 0u) return Status::ok();
        if (postWidth == w && postHeight == h && postHdrBuf.valid()) return Status::ok();
        (void)device->waitIdle();
        destroyPostBuffers();

        const u64 n = static_cast<u64>(w) * h;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.Hdr", postHdrBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.HdrOut", postHdrOutBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.PrevHdr", postPrevHdrBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 4ull,  "RayXel.Post.PrevDepthNorm", postPrevDepthNormBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.DiffDemod", postDiffDemodBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.SpecDemod", postSpecDemodBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.DiffAlbedo", postDiffAlbedoBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.SpecAlbedo", postSpecAlbedoBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.Emissive", postEmissiveBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 4ull,  "RayXel.Post.Depth", postDepthBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 4ull,  "RayXel.Post.DepthNorm", postDepthNormBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.NormalRough", postNormalRoughBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.NormalMetaView", postNormalMetaViewBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 8ull,  "RayXel.Post.MotionUv", postMotionUvBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 8ull,  "RayXel.Post.MotionPx", postMotionPxBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 4ull,  "RayXel.Post.MatClass", postMatClassBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 16ull, "RayXel.Post.AlbedoRough", postAlbedoRoughBuf); !st) return st;

        if (Status st = createGpuBuffer(n * 4ull, "RayXel.Post.GuideDepth", guideDepthBuf); !st) return st;
        if (Status st = createGpuBuffer(n * 8ull, "RayXel.Post.GuideMotion", guideMotionBuf); !st) return st;
        postWidth = w;
        postHeight = h;
        return Status::ok();
    }

    Status ensureNkp(u32 w, u32 h, bool analyticalFallback, bool upscale, bool fast) {
        if (nkpReady && postWidth == w && postHeight == h && nkpAnalyticalMode == analyticalFallback &&
            nkpUpscale == upscale && nkpFast == fast) {
            return Status::ok();
        }
        if (Status st = ensurePostBuffers(w, h); !st) return st;

        cynkp::vk::VkSessionConfig cfg{};
        cfg.mode = upscale ? cynkp::Mode::JointDenoiseUpscale : cynkp::Mode::DenoiseNative;
        cfg.inputWidth = upscale ? (w + 1u) / 2u : w;
        cfg.inputHeight = upscale ? (h + 1u) / 2u : h;
        cfg.outputWidth = w;
        cfg.outputHeight = h;
        cfg.enableATrous = !fast;
        cfg.useEmaWeights = true;

        std::optional<cynkp::NkpModel> modelOpt;
        if (!analyticalFallback) {
            const auto path = resolveModelPath(upscale ? "cynkp_joint_balanced.cynkp" : "cynkp_denoise_balanced.cynkp");
            auto loadRes = cynkp::loadModelFromFile(path);
            if (!loadRes.ok()) return toRayXelStatus(loadRes.status(), "CyNKP model");
            modelOpt = std::move(loadRes.value());
        }

        if (modelOpt.has_value()) {
            cfg.backend = cynkp::Backend::NeuralGpuAuto;
            const interop::VulkanDeviceInfo vdi = interop::vulkanDeviceInfo(*device);
            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            cpci.queueFamilyIndex = vdi.graphics.familyIndex;
            VkCommandPool pool = VK_NULL_HANDLE;
            if (vkCreateCommandPool(vdi.device, &cpci, nullptr, &pool) != VK_SUCCESS) {
                return Status::error(StatusCode::InternalError, "CyNKP: vkCreateCommandPool failed");
            }
            auto res = cynkp::vk::VkNkpSession::create(vkCtx, cfg, &modelOpt.value(), vdi.graphics.queue, pool);
            vkDestroyCommandPool(vdi.device, pool, nullptr);
            if (!res.ok()) return toRayXelStatus(res.status(), "VkNkpSession::create (neural)");
            nkp = std::move(res.value());
        } else {
            cfg.backend = cynkp::Backend::Analytical;
            auto res = cynkp::vk::VkNkpSession::create(vkCtx, cfg, nullptr);
            if (!res.ok()) return toRayXelStatus(res.status(), "VkNkpSession::create (analytical)");
            nkp = std::move(res.value());
        }

        nkpUpscale = upscale;
        nkpReady = true;
        nkpAnalyticalMode = analyticalFallback;
        nkpFast = fast;
        return Status::ok();
    }

    Status ensure3dgne(u32 w, u32 h) {
        if (g3dReady && postWidth == w && postHeight == h) return Status::ok();
        if (Status st = ensurePostBuffers(w, h); !st) return st;

        cy3dgne::vk::VkEnhancerCreateInfo ci{};
        ci.maxWidth = std::max(w, 64u);
        ci.maxHeight = std::max(h, 64u);
        ci.defaultBackend = cy3dgne::EnhancerBackend::Auto;
        auto res = cy3dgne::vk::VkEnhancerSession::create(vkCtx, ci);
        if (!res.ok()) return toRayXelStatus(res.status(), "VkEnhancerSession::create");
        enhancer3d = std::move(res.value());
        g3dHasNeuralModel = false;

        const auto path = resolveModelPath("cy3dgne_balanced.cy3dgne");
        if (std::filesystem::exists(path)) {
            auto loadRes = cy3dgne::loadModelFromFile(path);
            if (loadRes.ok()) {
                const auto& model = loadRes.value();
                auto prepRes = enhancer3d.prepareModel(0u, model);
                if (prepRes.ok()) {
                    Status upSt = runStagingUpload(
                        prepRes.value(), "RayXel.3DGNE.ModelStaging",
                        [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                            return toRayXelStatus(enhancer3d.recordLoadModel(cmd, 0u, model, r),
                                                  "Cy3DGNE recordLoadModel");
                        });
                    if (upSt) {
                        g3dHasNeuralModel = true;
                    }
                }
            }
        }
        g3dReady = true;
        return Status::ok();
    }

    Status ensureNfi(u32 w, u32 h) {
        if (nfiReady && postWidth == w && postHeight == h) return Status::ok();
        if (Status st = ensurePostBuffers(w, h); !st) return st;

        cynfi::vk::VkNfiSessionCreateInfo ci{};
        ci.width = w;
        ci.height = h;
        ci.backend = cynfi::Backend::Auto;
        ci.useEmaWeights = true;
        ci.enableTraining = false;
        auto res = cynfi::vk::VkNfiSession::create(vkCtx, ci);
        if (!res.ok()) return toRayXelStatus(res.status(), "VkNfiSession::create");
        nfi = std::move(res.value());

        const auto path = resolveModelPath("cynfi_balanced.cynfi");
        bool loadedNeural = false;
        if (std::filesystem::exists(path)) {
            auto loadRes = cynfi::loadCynfiFile(path);
            if (loadRes.ok()) {
                const auto& pkg = loadRes.value();
                auto prepRes = nfi.prepareModelPackage(pkg);
                if (prepRes.ok()) {
                    Status upSt = runStagingUpload(
                        prepRes.value(), "RayXel.NFI.ModelStaging",
                        [&](VkCommandBuffer cmd, const cynnl::vk::StagingRange& r) {
                            return toRayXelStatus(nfi.recordUploadModelPackage(cmd, pkg, r),
                                                  "CyNFI recordUploadModelPackage");
                        });
                    if (upSt) loadedNeural = true;
                }
            }
        }
        if (!loadedNeural) {
            (void)nfi.setBackend(cynfi::Backend::Analytical);
        }
        nfiReady = true;
        nfiHasPrevFrame = false;
        nfiFrameId += 2ull; // a new session has recorded no pyramid
        return Status::ok();
    }

    void resetAllSessions(u64 newSeed) {
        seed = newSeed;
        ndl.reset();
        quality.reset();
        ndlScene = nullptr;
        ndlUpdates = ndlFrames = ndlTraced = 0;
        ndlCapacity = 0;
        nrc = cynrc::vk::VkNrcSession{};
        npg = cynpg::vk::VkNpgSession{};
        nvc = cynvc::vk::VkNvcSession{};
        ncc = cyncc::vk::VkNccSession{};
        bssrdf = cybssrdf::vk::VkBssrdfSession{};
        nrcReady = false;
        npgReady = false;
        nvcReady = false;
        nccReady = false;
        bssrdfReady = false;
    }
};

NeuralHub::NeuralHub() : impl_(std::make_unique<Impl>()) {}
NeuralHub::~NeuralHub() { shutdown(); }

Status NeuralHub::initialize(rhi::Device& device, const NeuralDeviceRequest& request,
                             scene::Vec3f sceneBoundsMin, scene::Vec3f sceneBoundsMax) {
    shutdown();
    if (!request.usable()) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "GPU lacks required features for CyNNL neural rendering");
    }

    impl_->device = &device;
    impl_->boundsMin = sceneBoundsMin;
    impl_->boundsMax = sceneBoundsMax;

    const interop::VulkanDeviceInfo vdi = interop::vulkanDeviceInfo(device);
    cynnl::vk::ExternalVkContext ext{};
    ext.instance = vdi.instance;
    ext.physicalDevice = vdi.physicalDevice;
    ext.device = vdi.device;
    // Use Graphics queue family since Wavefront passes & CyNNL share the same Graphics command buffer
    ext.computeQueueFamilyIndex = vdi.graphics.familyIndex;
    ext.getInstanceProcAddr = vdi.getInstanceProcAddr;
    ext.enabledFeatureChain = vdi.enabledFeatureChain;
    ext.enabledExtensionNames = vdi.enabledExtensionNames;
    ext.enabledExtensionCount = vdi.enabledExtensionCount;
    ext.pipelineCache = vdi.pipelineCache;
    ext.allocationCallbacks = vdi.allocationCallbacks;

    auto ctxRes = cynnl::vk::VkContext::create(ext);
    if (!ctxRes.ok()) {
        return toRayXelStatus(ctxRes.status(), "cynnl::vk::VkContext::create");
    }
    impl_->vkCtx = std::move(ctxRes.value());

    // Create fixed training buffers
    if (Status st = impl_->createGpuBuffer(kMaxNpgTrainSamples * 64ull, "RayXel.NPG.TrainSamples",
                                           impl_->npgTrainSamplesBuf); !st) return st;
    if (Status st = impl_->createGpuBuffer(64ull, "RayXel.NPG.TrainCount",
                                           impl_->npgTrainCountBuf); !st) return st;
    if (Status st = impl_->createGpuBuffer(kMaxNvcTrainSamples * 32ull, "RayXel.NVC.TrainSamples",
                                           impl_->nvcTrainSamplesBuf); !st) return st;
    if (Status st = impl_->createGpuBuffer(64ull, "RayXel.NVC.TrainCount",
                                           impl_->nvcTrainCountBuf); !st) return st;
    if (Status st = impl_->createGpuBuffer(kMaxTrainPaths * static_cast<u64>(kTrainHistoryStrideBytes),
                                           "RayXel.Neural.TrainHistory",
                                           impl_->trainHistoryBuf); !st) return st;
    if (Status st = impl_->createGpuBuffer(64ull, "RayXel.Neural.TrainHistoryCount",
                                           impl_->trainHistoryCountBuf); !st) return st;

    impl_->initialized = true;
    return Status::ok();
}

void NeuralHub::shutdown() {
    if (!impl_) return;
    if (impl_->device) {
        (void)impl_->device->waitIdle();
    }
    impl_->destroyPixelBuffers();
    impl_->destroyPostBuffers();
    impl_->destroyFixedBuffers();
    impl_->resetAllSessions(42ull);
    impl_->vkCtx = cynnl::vk::VkContext{};
    impl_->device = nullptr;
    impl_->initialized = false;
}

bool NeuralHub::isInitialized() const noexcept {
    return impl_ && impl_->initialized;
}

NeuralHubInfo NeuralHub::info() const {
    NeuralHubInfo out{};
    if (!isInitialized()) return out;
    out.available = true;
    out.ndlReady = bool(impl_->ndl || impl_->quality);
    out.ndlUpdates = impl_->ndlUpdates;
    out.ndlFrames = impl_->ndlFrames;
    out.ndlTraced = impl_->ndlTraced;
    out.ndlPretrained = impl_->quality && !impl_->ndlSnapshot.empty();
    const auto& caps = impl_->vkCtx.capabilities();
    out.inferBackend = cynnl::executionBackendName(caps.bestInferBackend);
    out.trainBackend = cynnl::executionBackendName(caps.bestTrainBackend);
    out.allocatedDeviceBytes = impl_->vkCtx.deviceMemoryStats().allocatedBytes;
    out.hasCoopVec = caps.supportsCoopVec;
    out.hasCoopMat = caps.supportsCoopMat;
    out.nrcReady = impl_->nrcReady;
    out.npgReady = impl_->npgReady;
    out.nvcReady = impl_->nvcReady;
    out.nccReady = impl_->nccReady;
    out.bssrdfReady = impl_->bssrdfReady;
    out.nkpNeural = impl_->nkpReady && impl_->nkp.activeBackend() != cynkp::Backend::Analytical;
    out.nfiNeural = impl_->nfiReady && impl_->nfi.activeBackend() != cynfi::Backend::Analytical;
    out.g3dModelLoaded = impl_->g3dReady && impl_->enhancer3d.hasModel(0u);
    return out;
}

Status NeuralHub::ensurePixelCapacity(u32 numPixels, const NeuralSettings& settings) {
    if (!isInitialized()) {
        return Status::error(StatusCode::GraphInvalidState, "NeuralHub not initialized");
    }
    if (numPixels == 0u) return Status::ok();
    if (numPixels > impl_->pixelCapacity) {
        (void)impl_->device->waitIdle();
        impl_->destroyPixelBuffers();
        impl_->pixelCapacity = numPixels;
    }

    // Up to 352 bytes per pixel in total. Only pay for the modules in use.
    const u64 n = impl_->pixelCapacity;
    const auto need = [&](bool used, u64 stride, const char* name, rhi::BufferHandle& buffer) {
        return used && !buffer.valid() ? impl_->createGpuBuffer(n * stride, name, buffer) : Status::ok();
    };
    if (Status st = need(settings.enableNrc, 16ull, "RayXel.NRC.Accum", impl_->nrcAccumBuf); !st) return st;
    if (Status st = need(settings.enableNcc, 16ull, "RayXel.NCC.Accum", impl_->nccAccumBuf); !st) return st;
    if (Status st = need(settings.enableNpg, 32ull, "RayXel.NPG.Queries", impl_->npgQueriesBuf); !st) return st;
    if (Status st = need(settings.enableNpg, kNpgLobeCount * 32ull, "RayXel.NPG.Lobes", impl_->npgLobesBuf); !st) return st;
    if (Status st = need(settings.enableNvc, 32ull, "RayXel.NVC.Queries", impl_->nvcQueriesBuf); !st) return st;
    if (Status st = need(settings.enableNvc, kNvcClusterCount * sizeof(f32), "RayXel.NVC.VisOut", impl_->nvcVisOutBuf); !st) return st;
    return Status::ok();
}

Result<u64> NeuralHub::ensureMaterials(std::span<const scene::NeuralMaterialDesc> materials) {
    if (!isInitialized()) return Result<u64>::error(StatusCode::UnsupportedFeature, "CyNM needs CyNNL Vulkan");
    if (Status st = impl_->ensureMaterials(materials); !st) return st;
    return impl_->device->getBufferDeviceAddress(impl_->materialTableBuf);
}

Status NeuralHub::notifySceneChange(f32 intensity) {
    if (!isInitialized()) return Status::ok();
    // The caches keep what they learned and react for a few frames instead of holding the old light.
    if (impl_->nrcReady) {
        if (auto st = impl_->nrc.notifySceneChange(std::clamp(intensity, 0.05f, 1.0f)); !st.ok())
            return toRayXelStatus(st, "CyNRC notifySceneChange");
    }
    if (impl_->nvcReady) {
        for (u32 c = 0; c < kNvcClusterCount; ++c)
            if (auto st = impl_->nvc.notifyLightChanged(c); !st.ok())
                return toRayXelStatus(st, "CyNVC notifyLightChanged");
    }
    return Status::ok();
}

Result<scene::MaterialHandle> addNeuralMaterial(scene::Scene& scene, const std::string& asset, f32 tiling,
                                                scene::MaterialDesc base) {
    auto loaded = cynm::load(resolveModelPath(asset));
    if (!loaded.ok()) return toRayXelStatus(loaded.status(), ("CyNM " + asset).c_str());
    // The analytic fit of the network: every pass that does not evaluate CyNM shades with it.
    const auto& f = loaded.value().fallback;
    const f32 rx = std::clamp(f.roughnessX, 0.08f, 1.0f), ry = std::clamp(f.roughnessY, 0.08f, 1.0f);
    const f32 ratio = std::min(rx, ry) / std::max(rx, ry);
    base.baseColor = {f.albedo.x, f.albedo.y, f.albedo.z};
    base.metallic = f.metallic;
    base.roughness = std::sqrt(rx * ry);
    base.anisotropy = std::min((1.0f - ratio * ratio) / 0.9f, 0.95f) * (rx >= ry ? 1.0f : -1.0f);
    base.coatWeight = f.clearcoat;
    base.coatRoughness = f.clearcoatRoughness;
    base.fuzzWeight = std::max({f.sheenTint.x, f.sheenTint.y, f.sheenTint.z});
    if (base.fuzzWeight > 0.0f)
        base.fuzzColor = scene::Vec3f{f.sheenTint.x, f.sheenTint.y, f.sheenTint.z} * (1.0f / base.fuzzWeight);
    base.fuzzRoughness = f.sheenRoughness;
    auto id = scene.addNeuralMaterial({asset, tiling});
    if (!id) return id.status();
    base.neuralMaterialId = id.value();
    return scene.addMaterial(base);
}

void NeuralHub::resetNdl() noexcept {
    if (!impl_) return;
    // Invalidate the learned state only. The next frame uploads initial weights
    // and optimizer state without rebuilding compatible Vulkan pipelines.
    impl_->ndlScene = nullptr;
    impl_->ndlUpdates = impl_->ndlFrames = impl_->ndlTraced = 0;
}

Status NeuralHub::ensureNdl(const void* scene, u64 world, u32 width, u32 height, u32 scale,
                            const NdlSettings& cfg) {
    if (!isInitialized()) return Status::error(StatusCode::UnsupportedFeature, "CyNDL needs CyNNL Vulkan");
    try {
        const u32 count = cyndl::reduced({width, height}, static_cast<cyndl::Resolution>(scale)).count();
        auto& i = *impl_;
        const auto model = cfg.model;
        const bool sameModel = !cfg.profile && i.ndl && i.ndlModel == model;
        const bool sameScene = sameModel && i.ndlScene == scene && i.ndlWorld == world;
        if (sameScene && count <= i.ndlCapacity) return Status::ok();
        // Keep enough capacity for the three inference scales in a typical live window.
        cyndl::VkOptions options{};
        options.config.bounds = {{i.boundsMin.x, i.boundsMin.y, i.boundsMin.z},
                                 {i.boundsMax.x, i.boundsMax.y, i.boundsMax.z}};
        switch (model) {
        case NdlModel::Lite: options.config.preset = cyndl::Preset::Lite; break;
        case NdlModel::Balanced: options.config.preset = cyndl::Preset::Balanced; break;
        case NdlModel::Ultra: options.config.preset = cyndl::Preset::Ultra; break;
        default: return Status::error(StatusCode::InvalidArgument, "Invalid CyNDL model");
        }
        options.config.mode = cyndl::Mode::OnlineLive;
        // Average over noisy path-traced targets on the visible surfaces.
        options.config.emaDecay = 0.985f;
        if (cfg.profile) {
            cyndl::QualityConfig q{};
            q.base = options.config;
            q.base.emaDecay = .985f;
            q.guided = cfg.profile == 3;
            q.stableDiffuse = q.guided;
            q.separate = cfg.profile == 2 || q.guided;
            q.logHDR = cfg.logHDR;
            q.seed = cfg.seed;
            const auto pixels = cyndl::Extent{width, height}.count();
            i.ndlCfg = cfg;
            const NdlStart start = cfg.pretrained() ? cfg.start : NdlStart::Cold;
            const bool sameStart = i.ndlStart == start && i.ndlWeights == cfg.weights;
            if (!sameStart || !i.quality) {
                i.ndlSnapshot.clear();
                i.ndlHybrid = false;
                if (start == NdlStart::Trained && !cfg.weights.empty()) {
                    i.ndlSnapshot = resolveModelPath(cfg.weights);
                    i.ndlHybrid = std::filesystem::is_regular_file(i.ndlSnapshot);
                    if (i.ndlHybrid) i.ndlBounds = cyndl::QualityModel::snapshotBounds(i.ndlSnapshot);
                }
                if (start != NdlStart::Cold && !i.ndlHybrid) {
                    i.ndlSnapshot = resolveModelPath("cyndl/decoder.cyndl");
                    if (!std::filesystem::is_regular_file(i.ndlSnapshot)) {
                        detail::log(LogLevel::Warning, "models/cyndl/decoder.cyndl is missing: CyNDL starts cold");
                        i.ndlSnapshot.clear();
                    }
                }
            }
            // Baked grids cover the part of the scene they were trained on. The MLP stays fixed and
            // only the grids adapt. These must match loadHybrid(), or every frame would start again.
            if (i.ndlHybrid) {
                q.base.bounds = i.ndlBounds;
                q.emaWarmup = false;
                q.mlpRate = cyndl::QualityModel::hybridMlpRate;
                q.gridRate = cyndl::QualityModel::hybridGridRate;
                q.rawGradient = false;
            }
            const bool keepWeights = i.quality && sameStart && i.quality->config() == q &&
                                     i.ndlScene == scene && i.ndlWorld == world;
            if (keepWeights && pixels <= i.ndlCapacity) return Status::ok();
            auto initial = keepWeights || i.ndlSnapshot.empty() ? cyndl::QualityModel(q)
                         : i.ndlHybrid ? cyndl::QualityModel::loadHybrid(i.ndlSnapshot, q)
                                       : cyndl::QualityModel::loadDecoder(i.ndlSnapshot, q);
            if (keepWeights) {
                for (u32 k = 0; k < q.count(); ++k) {
                    if (auto st = i.downloadNdl(i.quality->network(k), initial.network(k)); !st) return st;
                }
            }
            auto next = std::make_unique<cyndl::VkQualitySession>(i.vkCtx, initial.config(), pixels, NdlSettings::maxPoints);
            next->beginFrame();
            for (u32 k = 0; k < q.count(); ++k) {
                auto st = i.runStagingUpload(next->network(k).uploadStagingBytes(), "RayXel.CyNDL.Quality",
                    [&](VkCommandBuffer cmd, cynnl::vk::StagingRange staging) -> Status {
                        next->recordUpload(cmd, initial, k, staging);
                        return Status::ok();
                    });
                if (!st) return st;
            }
            i.ndl.reset();
            i.quality = std::move(next);
            i.ndlCapacity = pixels;
            i.ndlScene = scene;
            i.ndlWorld = world;
            i.ndlModel = model;
            i.ndlStart = start;
            i.ndlWeights = cfg.weights;
            if (!keepWeights) i.ndlUpdates = i.ndlFrames = i.ndlTraced = 0;
            return Status::ok();
        }
        options.maxTrainBatchSize = NdlSettings::maxPoints;
        constexpr u32 chunk = 512u * 512u;
        options.maxInferBatchSize = std::max(sameModel ? i.ndlCapacity : 0u, ((count + chunk - 1u) / chunk) * chunk);
        options.frameSlots = 1; // RenderSession waits for each submission.
        cyndl::CpuNdlSession initial(options.config);
        if (sameScene) {
            if (auto st = i.downloadNdl(i.ndl->network(), initial.network()); !st) return st;
        }
        std::unique_ptr<cyndl::VkNdlSession> replacement;
        if (!sameModel || count > i.ndlCapacity)
            replacement = std::make_unique<cyndl::VkNdlSession>(i.vkCtx, options);
        auto& target = replacement ? *replacement : *i.ndl;
        target.beginFrame(0);
        auto st = i.runStagingUpload(target.network().uploadStagingBytes(), "RayXel.CyNDL.Upload",
            [&](VkCommandBuffer cmd, cynnl::vk::StagingRange staging) -> Status {
                try {
                    target.recordUpload(cmd, initial, staging);
                    return Status::ok();
                } catch (const std::exception& e) {
                    return Status::error(StatusCode::InternalError, std::string("CyNDL upload: ") + e.what());
                }
            });
        if (!st) return st;
        if (replacement) i.ndl = std::move(replacement);
        i.quality.reset();
        i.ndlCapacity = options.maxInferBatchSize;
        i.ndlScene = scene;
        i.ndlWorld = world;
        i.ndlModel = model;
        if (!sameScene) i.ndlUpdates = i.ndlFrames = i.ndlTraced = 0;
        return Status::ok();
    } catch (const std::exception& e) {
        return Status::error(StatusCode::InternalError, std::string("CyNDL initialization: ") + e.what());
    }
}

Status NeuralHub::selectNdl(rhi::CommandList& cmd, const NdlBuffers& buffers, u32 width, u32 height, u32 points, bool moving, bool resetHistory) {
    if (!isInitialized() || !impl_->quality)
        return Status::error(StatusCode::GraphInvalidState, "CyNDL quality session missing");
    auto& i = *impl_;
    try {
        // Selection also reads the previous view. Invalidate it before either
        // pass, without replacing the networks, optimizer or training counters.
        if (resetHistory) i.quality->resetHistory();
        i.quality->beginFrame();
        i.ndlMoving = moving;
        // The indices are dead by the time the lighting pass writes the lobes.
        if (points) i.quality->recordSelect(interop::vulkanCommandBuffer(cmd), {width, height},
            toSlice(*i.device, buffers.gbuffer), toSlice(*i.device, buffers.lobes), points,
            static_cast<u32>(i.ndlTraced), i.ndlCfg.mixed);
        interop::invalidateCommandListState(cmd);
        return Status::ok();
    } catch (const std::exception& e) {
        interop::invalidateCommandListState(cmd);
        return Status::error(StatusCode::InternalError, std::string("CyNDL selection: ") + e.what());
    }
}

Status NeuralHub::recordNdl(rhi::CommandList& cmd, const NdlBuffers& buffers, u32 width, u32 height,
                            u32 scale, u32 tracedSamples, u32 trainingPoints, u32 steps, float pixelSpread,
                            float lightingChange) {
    if (!isInitialized() || (!impl_->ndl && !impl_->quality))
        return Status::error(StatusCode::GraphInvalidState, "CyNDL is not initialized");
    auto& dev = *impl_->device;
    try {
        auto vkCmd = interop::vulkanCommandBuffer(cmd);
        if (impl_->quality) {
            cyndl::QualityFrame frame{{width, height}, toSlice(dev, buffers.gbuffer),
                toSlice(dev, buffers.samples), toSlice(dev, buffers.hdr), toSlice(dev, buffers.lobes),
                static_cast<cyndl::Resolution>(scale), trainingPoints, steps, impl_->ndlCfg.temporal, impl_->ndlMoving};
            frame.lightingChange = lightingChange;
            if (impl_->quality->config().guided) {
                frame.directDiffuse = toSlice(dev, buffers.direct);
                if (impl_->ndlCfg.grid) frame.indirectGuide = toSlice(dev, buffers.guide);
                if (impl_->ndlCfg.screenLighting()) {
                    // Resolve consumes the guide before the screen pass reuses
                    // its 16 bytes/pixel. The host refreshes it on every frame.
                    frame.screenOutput = toSlice(dev, buffers.guide);
                    frame.gtao = impl_->ndlCfg.gtao;
                    frame.ssgi = impl_->ndlCfg.ssgi;
                    frame.pixelSpread = pixelSpread;
                }
                if (frame.temporal) {
                    frame.reflections = toSlice(dev, buffers.reflections);
                    frame.reconstructed = toSlice(dev, buffers.reconstructed);
                }
                if (impl_->ndlCfg.corrected()) frame.correction = tracedSamples;
            }
            impl_->quality->recordLighting(vkCmd, frame);
            interop::invalidateCommandListState(cmd);
            if (tracedSamples) ++impl_->ndlTraced;
            if (trainingPoints) {
                impl_->ndlUpdates += steps;
                ++impl_->ndlFrames;
            }
            return Status::ok();
        }
        auto& session = *impl_->ndl;
        session.beginFrame(0);
        session.setWeightsFrozen(!trainingPoints);
        if (trainingPoints)
            session.recordTrain(vkCmd, toSlice(dev, buffers.samples), trainingPoints, steps);
        cyndl::VkRender r{};
        r.size = {width, height};
        r.gbuffer = toSlice(dev, buffers.gbuffer);
        r.outHdr = toSlice(dev, buffers.hdr);
        r.split = toSlice(dev, buffers.lobes);
        r.resolution = static_cast<cyndl::Resolution>(scale);
        session.recordRenderLighting(vkCmd, r);
        interop::invalidateCommandListState(cmd);
        if (trainingPoints) {
            impl_->ndlUpdates += steps;
            ++impl_->ndlFrames;
            ++impl_->ndlTraced;
        }
        return Status::ok();
    } catch (const std::exception& e) {
        interop::invalidateCommandListState(cmd);
        return Status::error(StatusCode::InternalError, std::string("CyNDL recording: ") + e.what());
    }
}

Status NeuralHub::ensureSessionsFor(const NeuralSettings& settings) {
    if (!isInitialized()) return Status::ok();
    if (settings.enableNrc) {
        if (Status st = impl_->ensureNrc(); !st) return st;
    }
    if (settings.enableNpg) {
        if (Status st = impl_->ensureNpg(); !st) return st;
    }
    if (settings.enableNvc) {
        if (Status st = impl_->ensureNvc(); !st) return st;
    }
    if (settings.enableNcc) {
        if (Status st = impl_->ensureNcc(); !st) return st;
    }
    if (settings.enableBssrdf && !settings.bssrdfBurleyFallback) {
        if (Status st = impl_->ensureBssrdf(); !st) return st;
    }
    return Status::ok();
}

Status NeuralHub::ensurePostSessionsFor(u32 width, u32 height, const NeuralSettings& settings) {
    if (!isInitialized() || !hasAnyPostProcess(settings)) return Status::ok();
    if (settings.enableNkp) {
        if (Status st = impl_->ensureNkp(width, height, settings.nkpAnalyticalFallback, settings.nkpUpscale,
                                        settings.nkpFast); !st) return st;
    }
    if (settings.enable3dgne) {
        if (Status st = impl_->ensure3dgne(width, height); !st) return st;
        if (settings.g3dUseNeuralModel && !impl_->g3dHasNeuralModel)
            return Status::error(StatusCode::IoError, "Cy3DGNE look model could not be loaded");
    }
    if (settings.enableNfi) {
        if (Status st = impl_->ensureNfi(width, height); !st) return st;
    }
    return Status::ok();
}

PostProcessGpuAddresses NeuralHub::postProcessAddresses() const noexcept {
    PostProcessGpuAddresses a{};
    if (!isInitialized() || !impl_->device || !impl_->postHdrBuf.valid()) return a;
    auto& dev = *impl_->device;
    a.interpolatedHdr = dev.getBufferDeviceAddress(impl_->postHdrOutBuf);
    a.guideDepth = dev.getBufferDeviceAddress(impl_->guideDepthBuf);
    a.guideMotion = dev.getBufferDeviceAddress(impl_->guideMotionBuf);
    a.hdrInOut = dev.getBufferDeviceAddress(impl_->postHdrBuf);
    a.diffDemod = dev.getBufferDeviceAddress(impl_->postDiffDemodBuf);
    a.specDemod = dev.getBufferDeviceAddress(impl_->postSpecDemodBuf);
    a.diffAlbedo = dev.getBufferDeviceAddress(impl_->postDiffAlbedoBuf);
    a.specAlbedo = dev.getBufferDeviceAddress(impl_->postSpecAlbedoBuf);
    a.emissive = dev.getBufferDeviceAddress(impl_->postEmissiveBuf);
    a.depth = dev.getBufferDeviceAddress(impl_->postDepthBuf);
    a.depthNorm = dev.getBufferDeviceAddress(impl_->postDepthNormBuf);
    a.normalRough = dev.getBufferDeviceAddress(impl_->postNormalRoughBuf);
    a.normalMetallicView = dev.getBufferDeviceAddress(impl_->postNormalMetaViewBuf);
    a.motionUv = dev.getBufferDeviceAddress(impl_->postMotionUvBuf);
    a.motionPx = dev.getBufferDeviceAddress(impl_->postMotionPxBuf);
    a.materialClass = dev.getBufferDeviceAddress(impl_->postMatClassBuf);
    a.albedoRough = dev.getBufferDeviceAddress(impl_->postAlbedoRoughBuf);
    return a;
}

bool NeuralHub::hasInterpolatedFrame() const noexcept {
    return isInitialized() && impl_->interpolated;
}

Status NeuralHub::recordPostProcess(rhi::CommandList& cmd, u32 width, u32 height,
                                    const NeuralSettings& settings, const PostProcessView& view) {
    impl_->interpolated = false;
    if (!isInitialized() || !hasAnyPostProcess(settings) || !impl_->postHdrBuf.valid()) {
        return Status::ok();
    }
    const bool resetHistory = view.resetHistory;
    auto& dev = *impl_->device;
    VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
    const u64 numPixels = static_cast<u64>(width) * height;
    const u64 hdrBytes = numPixels * 16ull;

    auto computeBarrier = [&]() {
        rhi::BarrierBatch b{};
        rhi::MemoryBarrierDesc mb{};
        mb.srcStage = rhi::PipelineStage::ComputeShader | rhi::PipelineStage::Transfer;
        mb.srcAccess = rhi::AccessFlags::ShaderWrite | rhi::AccessFlags::TransferWrite;
        mb.dstStage = rhi::PipelineStage::ComputeShader | rhi::PipelineStage::Transfer;
        mb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite |
                       rhi::AccessFlags::TransferRead | rhi::AccessFlags::TransferWrite;
        b.memoryBarriers.push_back(mb);
        cmd.pipelineBarrier(b);
    };

    // 1. CyNKP — Neural Kernel Prediction Denoiser (Mode 2: Diffuse + Specular + A-Trous)
    if (settings.enableNkp && impl_->nkpReady) {
        cynkp::vk::VkFrameBindings fb{};
        fb.primaryHdrIn = toSlice(dev, impl_->postDiffDemodBuf, 0ull, hdrBytes);
        fb.specularDemodIn = toSlice(dev, impl_->postSpecDemodBuf, 0ull, hdrBytes);
        fb.depthIn = toSlice(dev, impl_->postDepthBuf, 0ull, numPixels * 4ull);
        fb.normalRoughIn = toSlice(dev, impl_->postNormalRoughBuf, 0ull, hdrBytes);
        fb.motionVectorsIn = toSlice(dev, impl_->postMotionUvBuf, 0ull, numPixels * 8ull);
        fb.diffuseAlbedoOut = toSlice(dev, impl_->postDiffAlbedoBuf, 0ull, hdrBytes);
        fb.specularAlbedoOut = toSlice(dev, impl_->postSpecAlbedoBuf, 0ull, hdrBytes);
        fb.emissiveOut = toSlice(dev, impl_->postEmissiveBuf, 0ull, hdrBytes);
        fb.colorHdrOut = toSlice(dev, impl_->postHdrOutBuf, 0ull, hdrBytes);

        // The camera lets the history test compare depths from the previous viewpoint and
        // follow what a glossy surface reflects instead of the surface itself.
        if (!impl_->nkpCameraBuf.valid()) {
            rhi::BufferDesc d{};
            d.size = sizeof(GpuNkpCamera);
            d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst | rhi::BufferUsage::ShaderDeviceAddress;
            d.memory = rhi::MemoryUsage::CpuToGpu;
            d.registerBindless = false;
            d.debugName = "RayXel.NKP.Camera";
            auto r = dev.createBuffer(d);
            if (!r) return r.status();
            impl_->nkpCameraBuf = r.value();
        }
        const GpuNkpCamera camera = packNkpCamera(view.camera);
        if (Status st = dev.uploadBuffer(impl_->nkpCameraBuf, &camera, sizeof(camera)); !st) return st;
        fb.cameraParamsBuf = toSlice(dev, impl_->nkpCameraBuf, 0ull, sizeof(camera));

        cynkp::vk::VkFrameUniforms u{};
        u.jitterPixels = {view.jitterX, view.jitterY};
        u.hasCameraMatrices = true;
        u.resetHistory = resetHistory;
        u.hasAlbedoOut = true;
        auto st = impl_->nkp.recordFrame(vkCmd, fb, u);
        interop::invalidateCommandListState(cmd);
        if (!st.ok()) return toRayXelStatus(st, "CyNKP recordFrame");

        computeBarrier();
        cmd.copyBuffer(impl_->postHdrOutBuf, impl_->postHdrBuf, hdrBytes);
        computeBarrier();
    }

    // 2. Cy3DGNE — 3D-Guided Neural HDR Enhancement
    if (settings.enable3dgne && impl_->g3dReady) {
        cy3dgne::vk::VkGbufferViews gv{};
        gv.width = width;
        gv.height = height;
        gv.baseColorHDR = toSlice(dev, impl_->postHdrBuf, 0ull, hdrBytes);
        gv.albedoRoughness = toSlice(dev, impl_->postAlbedoRoughBuf, 0ull, hdrBytes);
        gv.normalMetallic = toSlice(dev, impl_->postNormalMetaViewBuf, 0ull, hdrBytes);
        gv.depth = toSlice(dev, impl_->guideDepthBuf, 0ull, numPixels * 4ull);
        gv.motionVectors = toSlice(dev, impl_->guideMotionBuf, 0ull, numPixels * 8ull);
        gv.materialClassId = toSlice(dev, impl_->postMatClassBuf, 0ull, numPixels * 4ull);
        gv.depthToMeters = 1.0f;
        gv.exposureScale = std::clamp(view.exposure, 1e-4f, 1e4f);
        gv.previousDepth = previousDepth(view.camera);

        cy3dgne::EnhanceParams ep{};
        ep.backend = (settings.g3dUseNeuralModel && impl_->g3dHasNeuralModel)
                         ? cy3dgne::EnhancerBackend::Auto
                         : cy3dgne::EnhancerBackend::Analytical;
        ep.structureIntensity = std::clamp(settings.g3dStructureIntensity, 0.0f, 1.0f);
        ep.toneIntensity = std::clamp(settings.g3dToneIntensity, 0.0f, 1.0f);
        ep.temporal.enabled = true;
        ep.temporal.resetHistory = resetHistory;

        auto st = impl_->enhancer3d.recordEnhance(
            vkCmd, gv, toSlice(dev, impl_->postHdrOutBuf, 0ull, hdrBytes), ep);
        interop::invalidateCommandListState(cmd);
        if (!st.ok()) return toRayXelStatus(st, "Cy3DGNE recordEnhance");

        computeBarrier();
        cmd.copyBuffer(impl_->postHdrOutBuf, impl_->postHdrBuf, hdrBytes);
        computeBarrier();
    }

    // 3. CyNFI — Neural Frame Interpolation (between previous real frame & current frame)
    if (settings.enableNfi && impl_->nfiReady) {
        if (impl_->nfiHasPrevFrame && !resetHistory) {
            cynfi::vk::VkFrameInputs fi{};
            fi.color0 = toSlice(dev, impl_->postPrevHdrBuf, 0ull, hdrBytes);
            fi.color1 = toSlice(dev, impl_->postHdrBuf, 0ull, hdrBytes);
            fi.depth0 = toSlice(dev, impl_->postPrevDepthNormBuf, 0ull, numPixels * 4ull);
            fi.depth1 = toSlice(dev, impl_->postDepthNormBuf, 0ull, numPixels * 4ull);
            fi.mv1To0 = toSlice(dev, impl_->postMotionPxBuf, 0ull, numPixels * 8ull);
            fi.frameId0 = impl_->nfiFrameId; // the pyramid of the last frame is reused
            fi.frameId1 = impl_->nfiFrameId + 1ull;

            cynfi::FrameGenerateRequest req{};
            req.mode = cynfi::GenerationMode::Interpolation;
            req.fraction = std::clamp(settings.nfiFraction, 0.0f, 1.0f);

            auto st = impl_->nfi.recordGenerateFrame(
                vkCmd, fi, req, toSlice(dev, impl_->postHdrOutBuf, 0ull, hdrBytes));
            interop::invalidateCommandListState(cmd);
            if (!st.ok()) return toRayXelStatus(st, "CyNFI recordGenerateFrame");

            computeBarrier();
            impl_->interpolated = true;
        }
        // Keep both frames. A synthetic image must never feed the next temporal
        // pass, the primary display, or an export of the current real frame.
        computeBarrier();
        cmd.copyBuffer(impl_->postHdrBuf, impl_->postPrevHdrBuf, hdrBytes);
        cmd.copyBuffer(impl_->postDepthNormBuf, impl_->postPrevDepthNormBuf, numPixels * 4ull);
        computeBarrier();
        impl_->nfiHasPrevFrame = true;
        ++impl_->nfiFrameId;
    } else {
        impl_->nfiHasPrevFrame = false;
    }

    return Status::ok();
}

Status NeuralHub::setSceneBounds(scene::Vec3f boundsMin, scene::Vec3f boundsMax) {
    if (!isInitialized()) return Status::ok();
    impl_->boundsMin = boundsMin;
    impl_->boundsMax = boundsMax;
    (void)impl_->device->waitIdle();
    impl_->resetAllSessions(impl_->seed);
    return Status::ok();
}

Status NeuralHub::resetNetworks(u64 seed) {
    if (!isInitialized()) return Status::ok();
    (void)impl_->device->waitIdle();
    impl_->resetAllSessions(seed);
    return Status::ok();
}

NeuralGpuAddresses NeuralHub::gpuAddresses() const noexcept {
    NeuralGpuAddresses a{};
    if (!isInitialized() || !impl_->device) return a;
    auto& dev = *impl_->device;
    a.cynrcData = impl_->nrcReady ? impl_->nrc.deviceDataAddress() : 0ull;
    a.nrcAccumBuf = impl_->nrcAccumBuf.valid() ? dev.getBufferDeviceAddress(impl_->nrcAccumBuf) : 0ull;
    a.npgQueriesBuf = impl_->npgQueriesBuf.valid() ? dev.getBufferDeviceAddress(impl_->npgQueriesBuf) : 0ull;
    a.npgLobesBuf = impl_->npgLobesBuf.valid() ? dev.getBufferDeviceAddress(impl_->npgLobesBuf) : 0ull;
    a.npgTrainSamples = dev.getBufferDeviceAddress(impl_->npgTrainSamplesBuf);
    a.npgTrainCount = dev.getBufferDeviceAddress(impl_->npgTrainCountBuf);
    a.nvcQueriesBuf = impl_->nvcQueriesBuf.valid() ? dev.getBufferDeviceAddress(impl_->nvcQueriesBuf) : 0ull;
    a.nvcVisOutBuf = impl_->nvcVisOutBuf.valid() ? dev.getBufferDeviceAddress(impl_->nvcVisOutBuf) : 0ull;
    a.nvcTrainSamples = dev.getBufferDeviceAddress(impl_->nvcTrainSamplesBuf);
    a.nvcTrainCount = dev.getBufferDeviceAddress(impl_->nvcTrainCountBuf);
    a.trainHistoryBuf = dev.getBufferDeviceAddress(impl_->trainHistoryBuf);
    a.trainHistoryCount = dev.getBufferDeviceAddress(impl_->trainHistoryCountBuf);
    a.cynccData = impl_->nccReady ? impl_->ncc.deviceDataAddress() : 0ull;
    a.nccAccumBuf = impl_->nccAccumBuf.valid() ? dev.getBufferDeviceAddress(impl_->nccAccumBuf) : 0ull;
    a.bssrdfData = (impl_->bssrdfReady && impl_->bssrdfDeviceDataBuf.valid())
                       ? dev.getBufferDeviceAddress(impl_->bssrdfDeviceDataBuf)
                       : 0ull;
    a.npgLobeCount = kNpgLobeCount;
    a.nvcClusterCount = kNvcClusterCount;
    a.maxNpgTrainSamples = kMaxNpgTrainSamples;
    a.maxNvcTrainSamples = kMaxNvcTrainSamples;
    a.maxTrainPaths = kMaxTrainPaths;
    a.nvcMinVisibility = kNvcMinVisibility;
    return a;
}

Status NeuralHub::recordBeginSample(rhi::CommandList& cmd, const NeuralSettings& settings, u32 numPixels) {
    if (!isInitialized()) return Status::ok();

    if (impl_->nrcReady) impl_->nrc.setWeightsFrozen(settings.freezeWeights);
    if (impl_->npgReady) impl_->npg.setWeightsFrozen(settings.freezeWeights);
    if (impl_->nvcReady) impl_->nvc.setWeightsFrozen(settings.freezeWeights);
    if (impl_->nccReady) impl_->ncc.setWeightsFrozen(settings.freezeWeights);

    if (settings.enableNrc && impl_->nrcAccumBuf.valid()) {
        cmd.fillBuffer(impl_->nrcAccumBuf, 0ull, static_cast<u64>(numPixels) * 16ull, 0u);
    }
    if (settings.enableNcc && impl_->nccAccumBuf.valid()) {
        cmd.fillBuffer(impl_->nccAccumBuf, 0ull, static_cast<u64>(numPixels) * 16ull, 0u);
    }
    if (settings.enableNpg || settings.enableNrc) {
        cmd.fillBuffer(impl_->trainHistoryCountBuf, 0ull, 4ull, 0u);
    }
    if (settings.enableNpg) {
        cmd.fillBuffer(impl_->npgTrainCountBuf, 0ull, 4ull, 0u);
    }
    if (settings.enableNvc) {
        cmd.fillBuffer(impl_->nvcTrainCountBuf, 0ull, 4ull, 0u);
    }

    if (settings.enableNrc && impl_->nrcReady) {
        VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
        impl_->nrc.recordBeginFrame(vkCmd);
        interop::invalidateCommandListState(cmd);
    }
    if (settings.enableNcc && impl_->nccReady) {
        VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
        impl_->ncc.recordBeginFrame(vkCmd);
        interop::invalidateCommandListState(cmd);
    }

    rhi::BarrierBatch b{};
    rhi::MemoryBarrierDesc mb{};
    mb.srcStage = rhi::PipelineStage::Transfer | rhi::PipelineStage::ComputeShader;
    mb.srcAccess = rhi::AccessFlags::TransferWrite | rhi::AccessFlags::ShaderWrite;
    mb.dstStage = rhi::PipelineStage::ComputeShader;
    mb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
    b.memoryBarriers.push_back(mb);
    cmd.pipelineBarrier(b);
    return Status::ok();
}

Status NeuralHub::recordBounceQueries(rhi::CommandList& cmd,
                                      rhi::BufferHandle countersBuf,
                                      u64 surfaceHitCountOffset,
                                      u32 maxHits,
                                      const NeuralSettings& settings, u32 firstHit) {
    if (!isInitialized() || (!settings.enableNpg && !settings.enableNvc)) {
        return Status::ok();
    }

    if (!maxHits || maxHits > bounceBatchSize || u64(firstHit) + maxHits > impl_->pixelCapacity)
        return Status::error(StatusCode::InvalidArgument, "Invalid neural hit batch");

    VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
    auto& dev = *impl_->device;
    const auto countSlice = toSlice(dev, countersBuf, surfaceHitCountOffset, sizeof(u32));

    const auto hitSlice = [&](rhi::BufferHandle buffer, u64 stride) {
        return toSlice(dev, buffer, firstHit * stride, maxHits * stride);
    };

    if (settings.enableNpg && impl_->npgReady) {
        const auto qSlice = hitSlice(impl_->npgQueriesBuf, 32ull);
        const auto lSlice = hitSlice(impl_->npgLobesBuf, kNpgLobeCount * 32ull);
        auto st = impl_->npg.recordQueryGuideIndirect(vkCmd, qSlice, lSlice, countSlice, maxHits);
        if (!st.ok()) return toRayXelStatus(st, "CyNPG recordQueryGuideIndirect");
    }

    if (settings.enableNvc && impl_->nvcReady) {
        const auto qSlice = hitSlice(impl_->nvcQueriesBuf, 32ull);
        const auto vSlice = hitSlice(impl_->nvcVisOutBuf, kNvcClusterCount * sizeof(f32));
        auto st = impl_->nvc.recordQueryIndirect(vkCmd, qSlice, vSlice, countSlice, maxHits,
                                                 /*applyDefensiveFloor=*/true,
                                                 /*useEmaWeights=*/true,
                                                 /*allClusters=*/true);
        if (!st.ok()) return toRayXelStatus(st, "CyNVC recordQueryIndirect");
    }

    interop::invalidateCommandListState(cmd);
    return Status::ok();
}

Status NeuralHub::recordResolveQueries(rhi::CommandList& cmd, u32 numPixels,
                                       const NeuralSettings& settings) {
    if (!isInitialized()) return Status::ok();
    bool ranAny = false;

    if (settings.enableNrc && impl_->nrcReady) {
        VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
        const auto fbSlice = toSlice(*impl_->device, impl_->nrcAccumBuf, 0ull,
                                     static_cast<u64>(numPixels) * 16ull);
        auto st = impl_->nrc.recordResolveQueries(vkCmd, fbSlice, numPixels,
                                                  /*useEma=*/true, /*useAtomicAccum=*/false);
        interop::invalidateCommandListState(cmd);
        if (!st.ok()) return toRayXelStatus(st, "CyNRC recordResolveQueries");
        ranAny = true;
    }

    if (settings.enableNcc && impl_->nccReady) {
        VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
        const auto fbSlice = toSlice(*impl_->device, impl_->nccAccumBuf, 0ull,
                                     static_cast<u64>(numPixels) * 16ull);
        auto st = impl_->ncc.recordQueryIndirect(vkCmd, fbSlice, numPixels,
                                                 /*useEma=*/true, /*useAtomicAccum=*/true);
        interop::invalidateCommandListState(cmd);
        if (!st.ok()) return toRayXelStatus(st, "CyNCC recordQueryIndirect");
        ranAny = true;
    }

    if (ranAny) {
        rhi::BarrierBatch b{};
        rhi::MemoryBarrierDesc mb{};
        mb.srcStage = rhi::PipelineStage::ComputeShader;
        mb.srcAccess = rhi::AccessFlags::ShaderWrite;
        mb.dstStage = rhi::PipelineStage::ComputeShader;
        mb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
        b.memoryBarriers.push_back(mb);
        cmd.pipelineBarrier(b);
    }
    return Status::ok();
}

Status NeuralHub::recordOnlineTraining(rhi::CommandList& cmd, const NeuralSettings& settings) {
    if (!isInitialized() || settings.freezeWeights) {
        return Status::ok();
    }
    VkCommandBuffer vkCmd = interop::vulkanCommandBuffer(cmd);
    auto& dev = *impl_->device;

    if (settings.enableNrc && settings.trainNrc && impl_->nrcReady) {
        auto st = impl_->nrc.recordTrain(vkCmd);
        if (!st.ok()) {
            interop::invalidateCommandListState(cmd);
            return toRayXelStatus(st, "CyNRC recordTrain");
        }
    }

    if (settings.enableNpg && settings.trainNpg && impl_->npgReady) {
        const auto sSlice = toSlice(dev, impl_->npgTrainSamplesBuf);
        const auto cSlice = toSlice(dev, impl_->npgTrainCountBuf, 0ull, sizeof(u32));
        auto st = impl_->npg.recordTrainStep(vkCmd, sSlice, cSlice, kMaxNpgTrainSamples);
        if (!st.ok()) {
            interop::invalidateCommandListState(cmd);
            return toRayXelStatus(st, "CyNPG recordTrainStep");
        }
    }

    if (settings.enableNvc && settings.trainNvc && impl_->nvcReady) {
        const auto sSlice = toSlice(dev, impl_->nvcTrainSamplesBuf);
        const auto cSlice = toSlice(dev, impl_->nvcTrainCountBuf, 0ull, sizeof(u32));
        auto st = impl_->nvc.recordTrainIndirect(vkCmd, sSlice, cSlice, kMaxNvcTrainSamples);
        if (!st.ok()) {
            interop::invalidateCommandListState(cmd);
            return toRayXelStatus(st, "CyNVC recordTrainIndirect");
        }
    }

    if (settings.enableNcc && settings.trainNcc && impl_->nccReady) {
        auto st = impl_->ncc.recordTrain(vkCmd);
        if (!st.ok()) {
            interop::invalidateCommandListState(cmd);
            return toRayXelStatus(st, "CyNCC recordTrain");
        }
    }

    interop::invalidateCommandListState(cmd);
    return Status::ok();
}

} // namespace rayxel::neural
