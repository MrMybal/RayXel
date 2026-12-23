// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/vk/session.hpp"
#include "cyncc/vk/shader_source.hpp"

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/gather_kernel.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <string>

namespace cyncc::vk {

namespace {

// Push constant layouts matching shaders/kernels/*.slang bit-for-bit (-fvk-use-scalar-layout).
struct IndirectDispatchPC {
    uint32_t maxCount;
    uint32_t workgroupSize;
    uint32_t maxGroupsX;
    uint32_t pad0;
};
static_assert(sizeof(IndirectDispatchPC) == 16);

struct AccumulatePC {
    NccSpaceParams space;
    uint32_t maxPhotons;
    uint32_t fineTableMask;
    uint32_t coarseTableMask;
    float invFineCellSize;
    Vec3 gridOrigin;
    float fluxToFixed;
    float maxFixedFlux;
    float offsetToFixed;
    float normalToFixed;
    uint32_t pad0;
};
static_assert(sizeof(AccumulatePC) == 96);

struct ResolvePC {
    NccSpaceParams space;
    uint32_t fineTableSize;
    uint32_t coarseTableSize;
    float fineCellSize;
    uint32_t minFinePhotons;
    uint32_t maxTrainSamples;
    uint32_t targetNegativeSamples;
    uint32_t boundaryNegativesPerCell;
    uint32_t maxExplicitNegatives;
    uint32_t frameSeed;
    float negativeTargetFloor;
    uint32_t maxPrevCells;
    float maxTargetIrradiance;
    Vec3 gridOrigin;
    float invFineCellSize;
    float fluxFromFixed;
    float offsetFromFixed;
    uint32_t maxVacatedCells;
    uint32_t negativeStage;
};
static_assert(sizeof(ResolvePC) == 128); // what every device guarantees

// Scales of the integer sums of the hash grids (shaders/kernels/density_cells.slang). Each is the largest
// that keeps maxPhotons photons in one cell inside the integer.
struct DensityFixedPoint {
    float fluxToFixed;
    float maxFixedFlux;
    float offsetToFixed;
    float normalToFixed;
};

DensityFixedPoint densityFixedPoint(uint32_t maxPhotons, float fineCellSize, float maxTargetIrradiance) noexcept {
    // Flux: 64 bits. A photon of 4 areas * maxTargetIrradiance saturates the target of its fine cell alone,
    // whatever the blend with the coarse one: 16 times more loses nothing. The network is read in FP16, so
    // no larger clamp is of use (it would only coarsen the steps).
    const double photons = std::max(1u, maxPhotons);
    const double area = double(fineCellSize) * double(fineCellSize);
    const double maxFlux = 64.0 * area * std::clamp(double(maxTargetIrradiance), 1e-6, 65504.0);
    const double maxFixedFlux = 9223372036854775808.0 / photons; // 2^63
    // Offset (-0.5 .. 0.5) and unit normal: signed 32 bits, the precision of a float at most
    const double unit = std::min(2147483648.0 / photons - 1.0, 16777216.0); // 2^31, 2^24
    return {static_cast<float>(maxFixedFlux / maxFlux), static_cast<float>(maxFixedFlux),
            static_cast<float>(2.0 * unit), static_cast<float>(unit)};
}

struct PrepareQueriesPC {
    NccSpaceParams space;
    uint32_t maxQueries;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(PrepareQueriesPC) == 64);

struct CompositeQueriesPC {
    NccSpaceParams space;
    uint32_t maxQueries;
    uint32_t maxPixels;
    uint32_t useAtomicAccum;
    uint32_t pad0;
};
static_assert(sizeof(CompositeQueriesPC) == 64);

struct RasterQueryPC {
    NccSpaceParams space;
    uint32_t width;
    uint32_t height;
    uint32_t qWidth;
    uint32_t qHeight;
    uint32_t stride;
    uint32_t maxSamples;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(RasterQueryPC) == 80);

struct RasterScatterPC {
    NccSpaceParams space;
    uint32_t maxSamples;
    uint32_t gridCount;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(RasterScatterPC) == 64);

struct RasterUpsamplePC {
    NccSpaceParams space;
    uint32_t width;
    uint32_t height;
    uint32_t qWidth;
    uint32_t qHeight;
    uint32_t stride;
    float depthSigma;
    float normalPower;
    uint32_t additiveComposite;
};
static_assert(sizeof(RasterUpsamplePC) == 80);

struct InlineEvalPC {
    NccSpaceParams space;
    uint32_t sampleCount;
    uint32_t useBda;
    uint64_t deviceDataAddr;
};
static_assert(sizeof(InlineEvalPC) == 64);

constexpr uint32_t kGpuFineCellBytes = 72u;
constexpr uint32_t kGpuCoarseCellBytes = 32u;
constexpr uint32_t kMaxPrevCells = 8192u;

// NccDeviceData of the EMA weights, then of the trained ones: a storage buffer offset may need 256
constexpr VkDeviceSize kDeviceDataStride = 512u;
static_assert(sizeof(NccDeviceData) <= kDeviceDataStride);
constexpr VkDeviceSize deviceDataOffset(bool useEma) noexcept { return useEma ? 0u : kDeviceDataStride; }

std::span<const uint32_t> resolveProgramSpirv(const cynnl::vk::VkContext& ctx,
                                              const cynnl::vk::IShaderBinarySource* sessionSource,
                                              std::string_view name) {
    if (sessionSource != nullptr) {
        if (auto s = sessionSource->spirv(name); !s.empty()) {
            return s;
        }
    }
    if (const auto* ctxSrc = ctx.shaderSource(); ctxSrc != nullptr) {
        if (auto s = ctxSrc->spirv(name); !s.empty()) {
            return s;
        }
    }
    return embeddedSpirv(name);
}

Result<cynnl::vk::ComputeKernel> createKernel(const cynnl::vk::VkContext& ctx,
                                              const cynnl::vk::IShaderBinarySource* source,
                                              const char* progName,
                                              uint32_t storageBuffers,
                                              uint32_t pushBytes,
                                              VkPipelineCache cache) {
    const SpirvProgramInfo* info = findSpirvProgram(progName);
    if (!info) {
        return Status::error(StatusCode::InvalidArgument, std::string("Unknown CyNCC program: ") + progName);
    }
    const auto spv = resolveProgramSpirv(ctx, source, progName);
    if (spv.empty()) {
        return Status::error(StatusCode::InvalidFormat,
                             std::string("Missing SPIR-V for CyNCC program '") + progName +
                                 "' (supply VkNccCreateInfo::shaderSource or build with CYNCC_EMBED_SPIRV=ON)");
    }
    cynnl::vk::ComputeKernelDesc desc{};
    desc.spirv = spv;
    desc.entryPoint = info->entryPoint;
    desc.storageBufferCount = storageBuffers;
    desc.pushConstantBytes = pushBytes;
    desc.pipelineCache = cache;
    return cynnl::vk::ComputeKernel::create(ctx, desc);
}

uint32_t divUp(uint32_t n, uint32_t g) noexcept {
    return (n == 0u) ? 0u : ((n + g - 1u) / g);
}

} // namespace

struct VkNccSession::Impl : cynnl::HostAllocated {
    cynnl::vk::VkContext ctx{};
    VkNccCreateInfo createInfo{};
    NccConfig config{};
    cynnl::vk::VkNetwork network{};
    cynnl::vk::GatherKernel gather{};
    cynnl::vk::DescriptorArena arena{};

    // Inline descriptors (EMA & Master) + BDA device data buffer
    cynnl::vk::InlineEvalDescBuffer inlineDescEma{};
    cynnl::vk::InlineEvalDescBuffer inlineDescMaster{};
    cynnl::vk::GpuBuffer deviceDataBuf{};
    bool deviceAddressEnabled = false;
    bool supportsInlineCoopVec = false;

    // Compute kernels
    cynnl::vk::ComputeKernel kIndirectDispatch{};
    cynnl::vk::ComputeKernel kHashAccumulate{};
    cynnl::vk::ComputeKernel kResolvePositives{};
    cynnl::vk::ComputeKernel kResolveNegatives{};
    cynnl::vk::ComputeKernel kBalancePositives{};
    cynnl::vk::ComputeKernel kPrepareQueries{};
    cynnl::vk::ComputeKernel kCompositeQueries{};
    cynnl::vk::ComputeKernel kRasterQuery{};
    cynnl::vk::ComputeKernel kRasterScatter{};
    cynnl::vk::ComputeKernel kRasterUpsample{};
    cynnl::vk::ComputeKernel kInlineEvalFp16{};
    cynnl::vk::ComputeKernel kInlineEvalBda{};
    cynnl::vk::ComputeKernel kInlineEvalCoopVec{};
    cynnl::Vector<uint32_t> inlineFp16Spv{};
    cynnl::Vector<uint32_t> inlineBdaSpv{};
    cynnl::Vector<uint32_t> coopVecInlineSpv{};
    bool inlineFp16Compiled = false;
    bool inlineBdaCompiled = false;
    bool coopVecInlineCompiled = false;

    // Engine-accessible buffers (Mode 1 & photon deposit)
    cynnl::vk::GpuBuffer photonBuf{};
    cynnl::vk::GpuBuffer photonCountBuf{};
    cynnl::vk::GpuBuffer queryBuf{};
    cynnl::vk::GpuBuffer queryCountBuf{};
    cynnl::vk::GpuBuffer negativeBuf{};
    cynnl::vk::GpuBuffer negativeCountBuf{};

    // Spatial hash density estimator + temporal ping-pong vacated-cell buffers
    cynnl::vk::GpuBuffer fineTableBuf{};
    cynnl::vk::GpuBuffer coarseTableBuf{};
    cynnl::vk::GpuBuffer prevCellsBuf[2]{};
    cynnl::vk::GpuBuffer prevCellCountBuf[2]{};
    uint32_t prevPingPong = 0u;
    bool prevCellsCleared = false;

    // Resolved training pool & CyNNL gather batch buffers
    cynnl::vk::GpuBuffer trainInputsBuf{};
    cynnl::vk::GpuBuffer trainTargetsBuf{};
    cynnl::vk::GpuBuffer trainCountersBuf{}; // One NccDensityCounters
    cynnl::vk::GpuBuffer gatherInputsBuf{};
    cynnl::vk::GpuBuffer gatherTargetsBuf{};
    cynnl::vk::GpuBuffer gatherCountBuf{};

    // Mode 1 query staging buffers
    cynnl::vk::GpuBuffer queryPackedInBuf{};
    cynnl::vk::GpuBuffer queryActiveIdxBuf{};
    cynnl::vk::GpuBuffer queryActiveCountBuf{};
    cynnl::vk::GpuBuffer queryPredIrrBuf{};

    // Mode 3 raster buffers
    uint32_t maxRasterSamples = 0u;
    cynnl::vk::GpuBuffer rasterPackedInBuf{};
    cynnl::vk::GpuBuffer rasterSampleToGridBuf{};
    cynnl::vk::GpuBuffer rasterActiveCountBuf{};
    cynnl::vk::GpuBuffer rasterPredIrrBuf{};
    cynnl::vk::GpuBuffer rasterLowResGridBuf{};

    // Shared indirect dispatch command buffer (16 bytes)
    cynnl::vk::GpuBuffer indirectCmdBuf{};
    // Fallback dummy buffer for unused CoopVec bindings when CoopVec is inactive
    cynnl::vk::GpuBuffer dummyBuf{};

    uint64_t ownDeviceBytes = 0ull;
    uint64_t frameIndex = 0ull;
    uint64_t recordedSteps = 0ull;
    bool weightsFrozen = false;

    Result<cynnl::vk::GpuBuffer> allocDeviceBuf(VkDeviceSize size, VkBufferUsageFlags usage) {
        auto res = cynnl::vk::GpuBuffer::create(
            ctx,
            std::max<VkDeviceSize>(size, 16u),
            usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (res.ok()) {
            ownDeviceBytes += res.value().size();
        }
        return res;
    }

    Status buildIndirect(VkCommandBuffer cmd, cynnl::vk::BufferSlice countSlice, uint32_t maxCount, uint32_t wgSize) {
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {countSlice, indirectCmdBuf.slice()};
        IndirectDispatchPC pc{maxCount, wgSize, cynnl::vk::effectiveMaxGroupCountX(ctx.limits()), 0u};
        if (Status st = kIndirectDispatch.bind(cmd, bufs, &pc, sizeof(pc), &arena); !st.ok()) {
            return st;
        }
        kIndirectDispatch.dispatch(cmd, 1u, 1u, 1u);
        ctx.barrierComputeToIndirectAndCompute(cmd);
        return Status::success();
    }

    Result<NccDeviceData> buildDeviceDataStruct(bool useEma) const {
        if (!deviceAddressEnabled) {
            return Status::error(StatusCode::Unsupported,
                                 "VkNccSession: deviceData requires VkNccCreateInfo::deviceAddressBuffers=true");
        }
        auto descRes = cynnl::vk::makeInlineEvalDesc(network, useEma && config.useEma);
        if (!descRes.ok()) return descRes.status();
        auto addrRes = cynnl::vk::inlineInferAddresses(network, useEma && config.useEma);
        if (!addrRes.ok()) return addrRes.status();

        NccDeviceData d{};
        d.desc = descRes.value();
        d.space = config.space;
        d.maxPhotons = createInfo.maxPhotons;
        d.maxQueries = createInfo.maxQueries;
        d.maxNegatives = createInfo.maxNegatives;
        d.flags = 0u;
        d.network = addrRes.value();
        d.photons = photonBuf.deviceAddress();
        d.photonCount = photonCountBuf.deviceAddress();
        d.queries = queryBuf.deviceAddress();
        d.queryCount = queryCountBuf.deviceAddress();
        d.negatives = negativeBuf.deviceAddress();
        d.negativeCount = negativeCountBuf.deviceAddress();
        d.reserved = 0ull;
        return d;
    }
};

VkNccSession::VkNccSession() = default;
VkNccSession::~VkNccSession() = default;
VkNccSession::VkNccSession(VkNccSession&&) noexcept = default;
VkNccSession& VkNccSession::operator=(VkNccSession&&) noexcept = default;

Result<VkNccSession> VkNccSession::create(const cynnl::vk::VkContext& ctx, const VkNccCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNccSession::create: invalid VkContext");
    }
    if (Status st = validateNccConfig(info.config); !st.ok()) {
        return st;
    }
    if (info.maxPhotons == 0u || info.maxQueries == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNccSession::create: maxPhotons and maxQueries must be > 0");
    }
    if (info.deviceAddressBuffers &&
        (!ctx.capabilities().supportsBufferDeviceAddress || !ctx.capabilities().supportsInt64)) {
        return Status::error(StatusCode::Unsupported,
                             "VkNccSession::create: deviceAddressBuffers requires bufferDeviceAddress + shaderInt64");
    }

    auto impl = std::unique_ptr<Impl>(new Impl());
    impl->ctx = ctx;
    impl->createInfo = info;
    impl->config = info.config;
    impl->deviceAddressEnabled = info.deviceAddressBuffers;

    const uint32_t maxRasterPixels = std::max(1u, info.maxRasterWidth) * std::max(1u, info.maxRasterHeight);
    impl->maxRasterSamples = maxRasterPixels;

    // 1. Create CyNNL 0.4.0 VkNetwork with fused FP16 inference and split infer/train batch caps
    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = buildNetworkConfig(info.config);
    netInfo.maxBatchSize = std::max({info.maxQueries, maxRasterPixels, info.config.trainBatchSize});
    netInfo.maxInferBatchSize = std::max(info.maxQueries, maxRasterPixels);
    netInfo.maxTrainBatchSize = info.config.trainBatchSize;
    netInfo.inferBackend = info.inferBackend;
    netInfo.trainBackend = info.trainBackend;
    netInfo.enableTraining = true;
    netInfo.enableFusedInference = true;
    netInfo.maxFramesInFlight = info.maxFramesInFlight;
    netInfo.pipelineCache = info.pipelineCache;
    netInfo.deterministicReductions = info.deterministicTraining;
    netInfo.deviceAddressBuffers = info.deviceAddressBuffers;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) return netRes.status();
    impl->network = std::move(netRes.value());

    // 2. Create CyNNL GatherKernel & DescriptorArena
    auto gatherRes = cynnl::vk::GatherKernel::create(ctx, info.maxFramesInFlight, info.pipelineCache);
    if (!gatherRes.ok()) return gatherRes.status();
    impl->gather = std::move(gatherRes.value());

    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = std::max(info.maxFramesInFlight, 3u);
    arenaDesc.setsPerPool = 256u;
    arenaDesc.maxBuffersPerSet = 16u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) return arenaRes.status();
    impl->arena = std::move(arenaRes.value());

    // 3. Inline eval descriptors
    auto descEmaRes = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, true);
    if (!descEmaRes.ok()) return descEmaRes.status();
    impl->inlineDescEma = std::move(descEmaRes.value());

    auto descMasterRes = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, false);
    if (!descMasterRes.ok()) return descMasterRes.status();
    impl->inlineDescMaster = std::move(descMasterRes.value());

    // 4. Compile/load compute kernels
    const auto* src = info.shaderSource;
    const VkPipelineCache cache = info.pipelineCache;

#define CYNCC_MAKE_KERNEL(member, name, bufs, pcSize)                                                 \
    do {                                                                                              \
        auto r = createKernel(ctx, src, name, bufs, pcSize, cache);                                   \
        if (!r.ok()) return r.status();                                                               \
        impl->member = std::move(r.value());                                                          \
    } while (0)

    CYNCC_MAKE_KERNEL(kIndirectDispatch, "cyncc_indirect_dispatch", 2u, sizeof(IndirectDispatchPC));
    CYNCC_MAKE_KERNEL(kHashAccumulate,   "cyncc_hash_accumulate",   5u, sizeof(AccumulatePC));
    CYNCC_MAKE_KERNEL(kResolvePositives, "cyncc_resolve_positives", 11u, sizeof(ResolvePC));
    CYNCC_MAKE_KERNEL(kResolveNegatives, "cyncc_resolve_negatives", 11u, sizeof(ResolvePC));
    CYNCC_MAKE_KERNEL(kBalancePositives, "cyncc_balance_positives", 11u, sizeof(ResolvePC));
    CYNCC_MAKE_KERNEL(kPrepareQueries,   "cyncc_prepare_queries",   5u, sizeof(PrepareQueriesPC));
    CYNCC_MAKE_KERNEL(kCompositeQueries, "cyncc_composite_queries", 5u, sizeof(CompositeQueriesPC));
    CYNCC_MAKE_KERNEL(kRasterQuery,      "cyncc_raster_query",      5u, sizeof(RasterQueryPC));
    CYNCC_MAKE_KERNEL(kRasterScatter,    "cyncc_raster_scatter",    4u, sizeof(RasterScatterPC));
    CYNCC_MAKE_KERNEL(kRasterUpsample,   "cyncc_raster_upsample",   5u, sizeof(RasterUpsamplePC));
#undef CYNCC_MAKE_KERNEL

    // Inline eval kernels (FP16 Buffers, FP16 BDA, optional CoopVec BDA) are compiled lazily on first
    // recordInlineEval() call so session creation stays fast when the engine uses Mode 1/3 or its own shader.
    {
        auto fp16Spv = resolveProgramSpirv(ctx, src, "cyncc_inline_eval");
        if (fp16Spv.empty()) {
            return Status::error(StatusCode::InvalidFormat,
                                 "cyncc::vk: missing SPIR-V for 'cyncc_inline_eval'");
        }
        impl->inlineFp16Spv.assign(fp16Spv.begin(), fp16Spv.end());

        auto bdaSpv = resolveProgramSpirv(ctx, src, "cyncc_inline_eval_bda");
        if (bdaSpv.empty()) {
            return Status::error(StatusCode::InvalidFormat,
                                 "cyncc::vk: missing SPIR-V for 'cyncc_inline_eval_bda'");
        }
        impl->inlineBdaSpv.assign(bdaSpv.begin(), bdaSpv.end());
    }

    // Optional CoopVec inline kernel (cached SPIR-V; Vulkan pipeline compiled lazily on first
    // preferCoopVec=true call to keep session creation instantaneous when unused)
    const auto inlineCompat = cynnl::vk::queryInlineCompatibility(impl->network.config(), ctx.capabilities());
    const bool coopVecLive = (impl->inlineDescEma.desc().flags & cynnl::vk::kInlineFlagCoopVecReady) != 0u;
    if (inlineCompat.coopVec.supported && coopVecLive && info.deviceAddressBuffers) {
        auto cvSpv = resolveProgramSpirv(ctx, src, "cyncc_inline_eval_coopvec");
        if (!cvSpv.empty()) {
            impl->coopVecInlineSpv.assign(cvSpv.begin(), cvSpv.end());
            impl->supportsInlineCoopVec = true;
        }
    }

    // 5. Allocate GPU buffers
    const VkBufferUsageFlags storageUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        (info.deviceAddressBuffers ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
    const VkBufferUsageFlags internalUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

#define CYNCC_ALLOC_BUF(member, bytes, usage)                    \
    do {                                                         \
        auto r = impl->allocDeviceBuf((bytes), (usage));         \
        if (!r.ok()) return r.status();                          \
        impl->member = std::move(r.value());                     \
    } while (0)

    CYNCC_ALLOC_BUF(photonBuf,        VkDeviceSize(info.maxPhotons) * sizeof(NccPhotonHit), storageUsage);
    CYNCC_ALLOC_BUF(photonCountBuf,   16u, storageUsage);
    CYNCC_ALLOC_BUF(queryBuf,         VkDeviceSize(info.maxQueries) * sizeof(NccQuery), storageUsage);
    CYNCC_ALLOC_BUF(queryCountBuf,    16u, storageUsage);
    CYNCC_ALLOC_BUF(negativeBuf,      VkDeviceSize(std::max(info.maxNegatives, 1u)) * sizeof(NccNegativeSample), storageUsage);
    CYNCC_ALLOC_BUF(negativeCountBuf, 16u, storageUsage);

    CYNCC_ALLOC_BUF(fineTableBuf,   VkDeviceSize(info.config.density.fineTableSize) * kGpuFineCellBytes, internalUsage);
    CYNCC_ALLOC_BUF(coarseTableBuf, VkDeviceSize(info.config.density.coarseTableSize) * kGpuCoarseCellBytes, internalUsage);
    for (int i = 0; i < 2; ++i) {
        CYNCC_ALLOC_BUF(prevCellsBuf[i],     VkDeviceSize(kMaxPrevCells + kMaxVacatedCells) * sizeof(NccNegativeSample), internalUsage);
        CYNCC_ALLOC_BUF(prevCellCountBuf[i], 16u, internalUsage);
    }

    const uint32_t maxTrainPool = info.config.density.maxTrainSamples;
    CYNCC_ALLOC_BUF(trainInputsBuf,   VkDeviceSize(maxTrainPool) * kNccInputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(trainTargetsBuf,  VkDeviceSize(maxTrainPool) * kNccOutputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(trainCountersBuf, sizeof(NccDensityCounters), internalUsage);

    CYNCC_ALLOC_BUF(gatherInputsBuf,  VkDeviceSize(info.config.trainBatchSize) * kNccInputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(gatherTargetsBuf, VkDeviceSize(info.config.trainBatchSize) * kNccOutputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(gatherCountBuf,   16u, internalUsage);

    CYNCC_ALLOC_BUF(queryPackedInBuf,    VkDeviceSize(info.maxQueries) * kNccInputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(queryActiveIdxBuf,   VkDeviceSize(info.maxQueries) * sizeof(uint32_t), internalUsage);
    CYNCC_ALLOC_BUF(queryActiveCountBuf, 16u, internalUsage);
    CYNCC_ALLOC_BUF(queryPredIrrBuf,     VkDeviceSize(info.maxQueries) * kNccOutputDim * sizeof(float), internalUsage);

    CYNCC_ALLOC_BUF(rasterPackedInBuf,     VkDeviceSize(impl->maxRasterSamples) * kNccInputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(rasterSampleToGridBuf, VkDeviceSize(impl->maxRasterSamples) * sizeof(uint32_t), internalUsage);
    CYNCC_ALLOC_BUF(rasterActiveCountBuf,  16u, internalUsage);
    CYNCC_ALLOC_BUF(rasterPredIrrBuf,      VkDeviceSize(impl->maxRasterSamples) * kNccOutputDim * sizeof(float), internalUsage);
    CYNCC_ALLOC_BUF(rasterLowResGridBuf,   VkDeviceSize(impl->maxRasterSamples) * sizeof(Vec4), internalUsage);

    CYNCC_ALLOC_BUF(indirectCmdBuf, 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    CYNCC_ALLOC_BUF(dummyBuf, 64u, internalUsage);

    if (info.deviceAddressBuffers) {
        CYNCC_ALLOC_BUF(deviceDataBuf, 2u * kDeviceDataStride, storageUsage);
    }
#undef CYNCC_ALLOC_BUF

    VkNccSession session{};
    session.impl_ = std::move(impl);
    return session;
}

void VkNccSession::beginFrame(uint32_t frameSlot) noexcept {
    if (!impl_) return;
    impl_->network.beginFrame(frameSlot);
    impl_->gather.beginFrame(frameSlot);
    impl_->arena.beginFrame(frameSlot);
}

void VkNccSession::recordBeginFrame(VkCommandBuffer cmd) {
    if (!impl_) return;
    const auto& tbl = impl_->ctx.table();
    // The frame before may still read these counters and NccDeviceData, from any stage of the host
    impl_->ctx.barrierAllComputeTransfer(cmd);
    tbl.vkCmdFillBuffer(cmd, impl_->photonCountBuf.handle(), 0, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->queryCountBuf.handle(), 0, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->negativeCountBuf.handle(), 0, 16u, 0u);

    if (!impl_->prevCellsCleared) {
        tbl.vkCmdFillBuffer(cmd, impl_->prevCellCountBuf[0].handle(), 0, 16u, 0u);
        tbl.vkCmdFillBuffer(cmd, impl_->prevCellCountBuf[1].handle(), 0, 16u, 0u);
        impl_->prevCellsCleared = true;
    }

    if (impl_->deviceAddressEnabled) {
        for (const bool useEma : {true, false}) {
            auto dd = impl_->buildDeviceDataStruct(useEma);
            if (dd.ok()) {
                tbl.vkCmdUpdateBuffer(cmd, impl_->deviceDataBuf.handle(), deviceDataOffset(useEma),
                                      sizeof(NccDeviceData), &dd.value());
            }
        }
    }
    impl_->ctx.memoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

cynnl::vk::BufferSlice VkNccSession::photonBuffer() const noexcept { return impl_ ? impl_->photonBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::photonCountBuffer() const noexcept { return impl_ ? impl_->photonCountBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::queryBuffer() const noexcept { return impl_ ? impl_->queryBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::queryCountBuffer() const noexcept { return impl_ ? impl_->queryCountBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::negativeBuffer() const noexcept { return impl_ ? impl_->negativeBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::negativeCountBuffer() const noexcept { return impl_ ? impl_->negativeCountBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::resolvedTrainInputsBuffer() const noexcept { return impl_ ? impl_->trainInputsBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::resolvedTrainTargetsBuffer() const noexcept { return impl_ ? impl_->trainTargetsBuf.slice() : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::resolvedTrainCountBuffer() const noexcept { return impl_ ? impl_->trainCountersBuf.slice(0, 4u) : cynnl::vk::BufferSlice{}; }
cynnl::vk::BufferSlice VkNccSession::densityCountersBuffer() const noexcept { return impl_ ? impl_->trainCountersBuf.slice() : cynnl::vk::BufferSlice{}; }

Status VkNccSession::recordResolveTargetsOnly(VkCommandBuffer cmd,
                                              cynnl::vk::VkTimestampProfiler* profiler,
                                              uint32_t tsBaseIdx) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    const auto& tbl = impl_->ctx.table();
    const auto& dcfg = impl_->config.density;

    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 0u);

    const uint32_t prevSlot = impl_->prevPingPong;
    const uint32_t curSlot = prevSlot ^ 1u;

    // 1. Clear spatial hash grids, train counters, and current-frame cell list
    impl_->ctx.barrierAllComputeTransfer(cmd);
    tbl.vkCmdFillBuffer(cmd, impl_->fineTableBuf.handle(), 0, impl_->fineTableBuf.size(), 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->coarseTableBuf.handle(), 0, impl_->coarseTableBuf.size(), 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->trainCountersBuf.handle(), 0, sizeof(NccDensityCounters), 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->prevCellCountBuf[curSlot].handle(), 0, 16u, 0u);
    impl_->ctx.barrierTransferToCompute(cmd);

    // The grids move every frame, on the same path as the CPU session (see densityGridOrigin)
    const float fineCellSize = std::max(dcfg.fineCellSize, 1e-5f);
    const Vec3 gridOrigin = densityGridOrigin(
        impl_->config.space, fineCellSize, densityFrameSeed(impl_->config.seed, impl_->frameIndex));

    const float maxTargetIrradiance = std::min(dcfg.maxIrradianceClamp, impl_->config.space.maxCausticIrradiance);
    const DensityFixedPoint fixedPoint =
        densityFixedPoint(impl_->createInfo.maxPhotons, fineCellSize, maxTargetIrradiance);

    // 2. Accumulate photons into fine & coarse spatial hash tables (indirect on photonCount)
    if (Status st = impl_->buildIndirect(cmd, impl_->photonCountBuf.slice(), impl_->createInfo.maxPhotons, 128u); !st.ok()) {
        return st;
    }
    {
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            impl_->photonBuf.slice(),
            impl_->photonCountBuf.slice(),
            impl_->fineTableBuf.slice(),
            impl_->coarseTableBuf.slice(),
            impl_->trainCountersBuf.slice()
        };
        AccumulatePC pc{};
        pc.space = impl_->config.space;
        pc.maxPhotons = impl_->createInfo.maxPhotons;
        pc.fineTableMask = dcfg.fineTableSize - 1u;
        pc.coarseTableMask = dcfg.coarseTableSize - 1u;
        pc.invFineCellSize = 1.0f / fineCellSize;
        pc.gridOrigin = gridOrigin;
        pc.fluxToFixed = fixedPoint.fluxToFixed;
        pc.maxFixedFlux = fixedPoint.maxFixedFlux;
        pc.offsetToFixed = fixedPoint.offsetToFixed;
        pc.normalToFixed = fixedPoint.normalToFixed;
        if (Status st = impl_->kHashAccumulate.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 0);
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 1u);

    // 3. Resolve positive density targets + boundary-ring negatives + explicit/temporal/fallback negatives + class balance
    const std::array<cynnl::vk::BufferSlice, 11> resBufs = {
        impl_->fineTableBuf.slice(),
        impl_->coarseTableBuf.slice(),
        impl_->negativeBuf.slice(),
        impl_->negativeCountBuf.slice(),
        impl_->prevCellsBuf[prevSlot].slice(),
        impl_->prevCellCountBuf[prevSlot].slice(),
        impl_->prevCellsBuf[curSlot].slice(),
        impl_->prevCellCountBuf[curSlot].slice(),
        impl_->trainInputsBuf.slice(),
        impl_->trainTargetsBuf.slice(),
        impl_->trainCountersBuf.slice()
    };

    ResolvePC rpc{};
    rpc.space = impl_->config.space;
    rpc.fineTableSize = dcfg.fineTableSize;
    rpc.coarseTableSize = dcfg.coarseTableSize;
    rpc.fineCellSize = fineCellSize;
    rpc.minFinePhotons = dcfg.minFinePhotons;
    rpc.maxTrainSamples = dcfg.maxTrainSamples;
    rpc.targetNegativeSamples = dcfg.targetNegativeSamples;
    rpc.boundaryNegativesPerCell = dcfg.boundaryNegativesPerCell;
    rpc.maxExplicitNegatives = impl_->createInfo.maxNegatives;
    rpc.frameSeed = static_cast<uint32_t>(impl_->config.seed ^ (impl_->frameIndex * 2654435761ull + 17ull));
    rpc.negativeTargetFloor = dcfg.negativeTargetFloor;
    rpc.maxPrevCells = kMaxPrevCells;
    rpc.maxVacatedCells = kMaxVacatedCells;
    rpc.gridOrigin = gridOrigin;
    rpc.invFineCellSize = 1.0f / fineCellSize;
    rpc.maxTargetIrradiance = maxTargetIrradiance;
    rpc.fluxFromFixed = 1.0f / fixedPoint.fluxToFixed;
    rpc.offsetFromFixed = 1.0f / fixedPoint.offsetToFixed;

    if (Status st = impl_->kResolvePositives.bind(cmd, resBufs, &rpc, sizeof(rpc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->kResolvePositives.dispatchLinear(cmd, divUp(dcfg.fineTableSize, 128u));
    impl_->ctx.barrierComputeToCompute(cmd);

    // Vacated cells, candidates of the host, fallback: each takes what the ones before left of the budget
    const uint32_t negWork[] = {kMaxPrevCells + kMaxVacatedCells, impl_->createInfo.maxNegatives, dcfg.targetNegativeSamples};
    for (uint32_t stage = 0u; stage < std::size(negWork); ++stage) {
        if (negWork[stage] == 0u) continue;
        rpc.negativeStage = stage;
        if (Status st = impl_->kResolveNegatives.bind(cmd, resBufs, &rpc, sizeof(rpc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kResolveNegatives.dispatchLinear(cmd, divUp(negWork[stage], 128u));
        impl_->ctx.barrierComputeToCompute(cmd);
    }

    const uint32_t maxExtraPos = std::min(dcfg.targetNegativeSamples, dcfg.maxTrainSamples / 2u);
    if (maxExtraPos > 0u) {
        if (Status st = impl_->kBalancePositives.bind(cmd, resBufs, &rpc, sizeof(rpc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kBalancePositives.dispatchLinear(cmd, divUp(maxExtraPos, 128u));
        impl_->ctx.barrierComputeToCompute(cmd);
    }

    impl_->prevPingPong = curSlot;
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 2u);
    return Status::success();
}

Status VkNccSession::recordTrain(VkCommandBuffer cmd,
                                 uint32_t stepsOverride,
                                 cynnl::vk::VkTimestampProfiler* profiler,
                                 uint32_t tsBaseIdx) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    if (impl_->weightsFrozen) {
        if (profiler) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                profiler->writeTimestamp(cmd, tsBaseIdx + k);
            }
        }
        return Status::success();
    }

    if (Status st = recordResolveTargetsOnly(cmd, profiler, tsBaseIdx); !st.ok()) {
        return st;
    }

    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : impl_->config.trainStepsPerFrame;
    const uint32_t maxPool = impl_->config.density.maxTrainSamples;
    const uint32_t batchSize = impl_->config.trainBatchSize;

    for (uint32_t s = 0u; s < steps; ++s) {
        const uint64_t stepSeed = impl_->config.seed + impl_->recordedSteps * 0x517CC1B727220A95ull + s * 17ull + 1ull;
        if (Status st = impl_->gather.record(
                cmd,
                impl_->trainInputsBuf.slice(),
                impl_->trainTargetsBuf.slice(),
                impl_->trainCountersBuf.slice(0, 4u),
                /*poolCount=*/0u,
                maxPool,
                batchSize,
                stepSeed,
                /*sequentialIfFits=*/false,
                kNccInputDim,
                kNccOutputDim,
                impl_->gatherInputsBuf.slice(),
                impl_->gatherTargetsBuf.slice(),
                impl_->gatherCountBuf.slice(0, 4u));
            !st.ok()) {
            return st;
        }
        if (Status st = impl_->network.recordTrainStepIndirect(
                cmd,
                impl_->gatherInputsBuf.slice(),
                impl_->gatherTargetsBuf.slice(),
                impl_->gatherCountBuf.slice(0, 4u),
                batchSize,
                /*networkId=*/0u);
            !st.ok()) {
            return st;
        }
        ++impl_->recordedSteps;
    }

    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 3u);
    ++impl_->frameIndex;
    return Status::success();
}

void VkNccSession::setWeightsFrozen(bool frozen) noexcept {
    if (!impl_) return;
    impl_->weightsFrozen = frozen;
    impl_->network.setWeightsFrozen(frozen);
}

bool VkNccSession::weightsFrozen() const noexcept {
    return impl_ ? impl_->weightsFrozen : false;
}

Status VkNccSession::recordQueryIndirect(VkCommandBuffer cmd,
                                         cynnl::vk::BufferSlice hdrFramebuffer,
                                         uint32_t maxPixels,
                                         bool useEma,
                                         bool useAtomicAccum,
                                         cynnl::vk::VkTimestampProfiler* profiler,
                                         uint32_t tsBaseIdx) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    if (!hdrFramebuffer.valid() || maxPixels == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNccSession::recordQueryIndirect: invalid hdrFramebuffer");
    }
    const auto& tbl = impl_->ctx.table();

    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 0u);

    // 1. Reset activeQueryCount & AABB-cull NccQuery[]
    impl_->ctx.barrierAllComputeTransfer(cmd);
    tbl.vkCmdFillBuffer(cmd, impl_->queryActiveCountBuf.handle(), 0, 16u, 0u);
    impl_->ctx.barrierTransferToCompute(cmd);

    if (Status st = impl_->buildIndirect(cmd, impl_->queryCountBuf.slice(), impl_->createInfo.maxQueries, 128u); !st.ok()) {
        return st;
    }
    {
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            impl_->queryBuf.slice(),
            impl_->queryCountBuf.slice(),
            impl_->queryPackedInBuf.slice(),
            impl_->queryActiveIdxBuf.slice(),
            impl_->queryActiveCountBuf.slice()
        };
        PrepareQueriesPC pc{impl_->config.space, impl_->createInfo.maxQueries, 0u, 0u, 0u};
        if (Status st = impl_->kPrepareQueries.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 0);
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 1u);

    // 2. CyNNL Fused Indirect Inference on AABB-culled queries only
    if (Status st = impl_->network.recordInferIndirect(
            cmd,
            impl_->queryPackedInBuf.slice(),
            impl_->queryPredIrrBuf.slice(),
            impl_->queryActiveCountBuf.slice(0, 4u),
            impl_->createInfo.maxQueries,
            useEma && impl_->config.useEma,
            /*networkId=*/0u);
        !st.ok()) {
        return st;
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 2u);

    // 3. Composite remodulated caustic radiance into HDR framebuffer
    if (Status st = impl_->buildIndirect(cmd, impl_->queryActiveCountBuf.slice(), impl_->createInfo.maxQueries, 128u); !st.ok()) {
        return st;
    }
    {
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            impl_->queryBuf.slice(),
            impl_->queryActiveIdxBuf.slice(),
            impl_->queryActiveCountBuf.slice(),
            impl_->queryPredIrrBuf.slice(),
            hdrFramebuffer
        };
        CompositeQueriesPC pc{impl_->config.space, impl_->createInfo.maxQueries, maxPixels, useAtomicAccum ? 1u : 0u, 0u};
        if (Status st = impl_->kCompositeQueries.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 0);
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 3u);
    return Status::success();
}

InlineWeightBuffers VkNccSession::inlineWeights(bool useEma) const noexcept {
    InlineWeightBuffers out{};
    if (!impl_) return out;
    const bool ema = useEma && impl_->config.useEma;
    out.desc = ema ? impl_->inlineDescEma.slice() : impl_->inlineDescMaster.slice();
    out.network = cynnl::vk::inlineInferBindings(impl_->network, ema);
    out.useEma = ema;
    out.coopVecLive = impl_->supportsInlineCoopVec;
    out.valid = out.desc.valid();
    return out;
}

Status VkNccSession::recordInlineEval(VkCommandBuffer cmd,
                                      cynnl::vk::BufferSlice queriesBuf,
                                      cynnl::vk::BufferSlice outRadBuf,
                                      uint32_t sampleCount,
                                      bool preferCoopVec,
                                      bool useBda,
                                      bool useEma,
                                      cynnl::vk::VkTimestampProfiler* profiler,
                                      uint32_t tsBaseIdx) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    if (sampleCount == 0u) return Status::success();
    if (!queriesBuf.valid() || !outRadBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNccSession::recordInlineEval: invalid buffers");
    }
    if (useBda && !impl_->deviceAddressEnabled) {
        return Status::error(StatusCode::Unsupported,
                             "VkNccSession::recordInlineEval: useBda=true requires deviceAddressBuffers=true");
    }

    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 0u);
    impl_->ctx.barrierAllComputeTransfer(cmd);

    bool runCoopVec = preferCoopVec && useBda && impl_->supportsInlineCoopVec && !impl_->coopVecInlineSpv.empty();
    if (runCoopVec && !impl_->coopVecInlineCompiled) {
        cynnl::vk::ComputeKernelDesc desc{};
        desc.spirv = impl_->coopVecInlineSpv;
        desc.entryPoint = "mainInlineEval";
        desc.storageBufferCount = 2u;
        desc.pushConstantBytes = sizeof(InlineEvalPC);
        desc.pipelineCache = impl_->createInfo.pipelineCache;
        auto cvRes = cynnl::vk::ComputeKernel::create(impl_->ctx, desc);
        if (cvRes.ok()) {
            impl_->kInlineEvalCoopVec = std::move(cvRes.value());
            impl_->coopVecInlineCompiled = true;
        } else {
            runCoopVec = false;
        }
    }

    InlineEvalPC pc{};
    pc.space = impl_->config.space;
    pc.sampleCount = sampleCount;
    pc.useBda = useBda ? 1u : 0u;
    pc.deviceDataAddr = useBda ? deviceDataAddress(useEma) : 0ull;

    if (useBda) {
        if (!runCoopVec && !impl_->inlineBdaCompiled) {
            cynnl::vk::ComputeKernelDesc desc{};
            desc.spirv = impl_->inlineBdaSpv;
            desc.entryPoint = "mainInlineEval";
            desc.storageBufferCount = 2u;
            desc.pushConstantBytes = sizeof(InlineEvalPC);
            desc.pipelineCache = impl_->createInfo.pipelineCache;
            auto bdaRes = cynnl::vk::ComputeKernel::create(impl_->ctx, desc);
            if (!bdaRes.ok()) return bdaRes.status();
            impl_->kInlineEvalBda = std::move(bdaRes.value());
            impl_->inlineBdaCompiled = true;
        }
        auto& kernel = runCoopVec ? impl_->kInlineEvalCoopVec : impl_->kInlineEvalBda;
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {queriesBuf, outRadBuf};
        if (Status st = kernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        kernel.dispatchLinear(cmd, divUp(sampleCount, 64u));
    } else {
        if (!impl_->inlineFp16Compiled) {
            cynnl::vk::ComputeKernelDesc desc{};
            desc.spirv = impl_->inlineFp16Spv;
            desc.entryPoint = "mainInlineEval";
            desc.storageBufferCount = 11u;
            desc.pushConstantBytes = sizeof(InlineEvalPC);
            desc.pipelineCache = impl_->createInfo.pipelineCache;
            auto fpRes = cynnl::vk::ComputeKernel::create(impl_->ctx, desc);
            if (!fpRes.ok()) return fpRes.status();
            impl_->kInlineEvalFp16 = std::move(fpRes.value());
            impl_->inlineFp16Compiled = true;
        }
        const auto w = inlineWeights(useEma);
        const auto safeSlice = [&](cynnl::vk::InlineBinding b) -> cynnl::vk::BufferSlice {
            const auto s = w.network[b];
            return s.valid() ? s : impl_->dummyBuf.slice();
        };
        const std::array<cynnl::vk::BufferSlice, 11> bufs = {
            queriesBuf,
            outRadBuf,
            w.desc,
            safeSlice(cynnl::vk::InlineBinding::EncodingSlices),
            safeSlice(cynnl::vk::InlineBinding::GridLevels),
            safeSlice(cynnl::vk::InlineBinding::EncodingParamsFp16),
            safeSlice(cynnl::vk::InlineBinding::MlpLayers),
            safeSlice(cynnl::vk::InlineBinding::MlpFp16),
            safeSlice(cynnl::vk::InlineBinding::CoopLayers),
            safeSlice(cynnl::vk::InlineBinding::CoopWeights),
            safeSlice(cynnl::vk::InlineBinding::CoopBiases)
        };
        if (Status st = impl_->kInlineEvalFp16.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kInlineEvalFp16.dispatchLinear(cmd, divUp(sampleCount, 64u));
    }

    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 1u);
    return Status::success();
}

Result<NccDeviceData> VkNccSession::deviceData(bool useEma) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->buildDeviceDataStruct(useEma);
}

VkDeviceAddress VkNccSession::deviceDataAddress(bool useEma) const noexcept {
    return (impl_ && impl_->deviceAddressEnabled) ? impl_->deviceDataBuf.deviceAddress() + deviceDataOffset(useEma)
                                                  : VkDeviceAddress{0};
}

cynnl::vk::BufferSlice VkNccSession::deviceDataBuffer(bool useEma) const noexcept {
    return (impl_ && impl_->deviceAddressEnabled)
               ? impl_->deviceDataBuf.slice(deviceDataOffset(useEma), sizeof(NccDeviceData)) : cynnl::vk::BufferSlice{};
}

bool VkNccSession::deviceAddressBuffersEnabled() const noexcept {
    return impl_ ? impl_->deviceAddressEnabled : false;
}

Status VkNccSession::recordRasterCaustics(VkCommandBuffer cmd,
                                          const RasterCausticsInputs& gbuf,
                                          cynnl::vk::BufferSlice causticOut,
                                          bool useEma,
                                          cynnl::vk::VkTimestampProfiler* profiler,
                                          uint32_t tsBaseIdx) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    if (gbuf.width == 0u || gbuf.height == 0u ||
        !gbuf.gbufferPosRough.valid() || !gbuf.gbufferNormalValid.valid() ||
        !gbuf.gbufferAlbedoDepth.valid() || !causticOut.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNccSession::recordRasterCaustics: invalid inputs");
    }
    const uint32_t stride = static_cast<uint32_t>(gbuf.resolution);
    const uint32_t qWidth = divUp(gbuf.width, stride);
    const uint32_t qHeight = divUp(gbuf.height, stride);
    const uint32_t gridCount = qWidth * qHeight;
    if (gridCount > impl_->maxRasterSamples) {
        return Status::error(StatusCode::OutOfRange,
                             "VkNccSession::recordRasterCaustics: query grid exceeds maxRasterWidth * maxRasterHeight");
    }
    const auto& tbl = impl_->ctx.table();

    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 0u);

    // 1. Clear active count & low-res irradiance grid
    impl_->ctx.barrierAllComputeTransfer(cmd);
    tbl.vkCmdFillBuffer(cmd, impl_->rasterActiveCountBuf.handle(), 0, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->rasterLowResGridBuf.handle(), 0, VkDeviceSize(gridCount) * sizeof(Vec4), 0u);
    impl_->ctx.barrierTransferToCompute(cmd);

    // 2. Pack AABB-culled G-Buffer queries
    {
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            gbuf.gbufferPosRough,
            gbuf.gbufferNormalValid,
            impl_->rasterPackedInBuf.slice(),
            impl_->rasterSampleToGridBuf.slice(),
            impl_->rasterActiveCountBuf.slice()
        };
        RasterQueryPC pc{impl_->config.space, gbuf.width, gbuf.height, qWidth, qHeight, stride, gridCount, 0u, 0u};
        if (Status st = impl_->kRasterQuery.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kRasterQuery.dispatch(cmd, divUp(qWidth, 8u), divUp(qHeight, 8u), 1u);
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 1u);

    // 3. CyNNL Fused Indirect Inference
    if (Status st = impl_->network.recordInferIndirect(
            cmd,
            impl_->rasterPackedInBuf.slice(),
            impl_->rasterPredIrrBuf.slice(),
            impl_->rasterActiveCountBuf.slice(0, 4u),
            gridCount,
            useEma && impl_->config.useEma,
            /*networkId=*/0u);
        !st.ok()) {
        return st;
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 2u);

    // 4. Scatter compact predictions -> low-res grid -> edge-aware bilateral upsample + albedo remodulation
    if (Status st = impl_->buildIndirect(cmd, impl_->rasterActiveCountBuf.slice(), gridCount, 128u); !st.ok()) {
        return st;
    }
    {
        const std::array<cynnl::vk::BufferSlice, 4> bufs = {
            impl_->rasterSampleToGridBuf.slice(),
            impl_->rasterActiveCountBuf.slice(),
            impl_->rasterPredIrrBuf.slice(),
            impl_->rasterLowResGridBuf.slice()
        };
        RasterScatterPC pc{impl_->config.space, gridCount, gridCount, 0u, 0u};
        if (Status st = impl_->kRasterScatter.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        tbl.vkCmdDispatchIndirect(cmd, impl_->indirectCmdBuf.handle(), 0);
    }
    impl_->ctx.barrierComputeToCompute(cmd);

    {
        const std::array<cynnl::vk::BufferSlice, 5> bufs = {
            gbuf.gbufferPosRough,
            gbuf.gbufferNormalValid,
            gbuf.gbufferAlbedoDepth,
            impl_->rasterLowResGridBuf.slice(),
            causticOut
        };
        RasterUpsamplePC pc{
            impl_->config.space,
            gbuf.width,
            gbuf.height,
            qWidth,
            qHeight,
            stride,
            gbuf.bilateralDepthSigma,
            gbuf.bilateralNormalPower,
            gbuf.additiveComposite ? 1u : 0u
        };
        if (Status st = impl_->kRasterUpsample.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
            return st;
        }
        impl_->kRasterUpsample.dispatch(cmd, divUp(gbuf.width, 8u), divUp(gbuf.height, 8u), 1u);
    }
    impl_->ctx.barrierComputeToCompute(cmd);
    if (profiler) profiler->writeTimestamp(cmd, tsBaseIdx + 3u);
    return Status::success();
}

uint64_t VkNccSession::uploadStagingBytes() const noexcept {
    return impl_ ? impl_->network.uploadStagingBytes() : 0ull;
}

uint64_t VkNccSession::downloadStagingBytes() const noexcept {
    return impl_ ? impl_->network.downloadStagingBytes() : 0ull;
}

Status VkNccSession::recordUploadFromCpu(VkCommandBuffer cmd, const CpuNccSession& cpu, const cynnl::vk::StagingRange& staging) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    impl_->config.space = cpu.spaceParams();
    impl_->frameIndex = cpu.frameIndex();
    impl_->recordedSteps = cpu.totalTrainSteps();
    return impl_->network.recordUploadFromCpu(cmd, cpu.network(), staging);
}

Status VkNccSession::recordDownloadToCpu(VkCommandBuffer cmd, cynnl::vk::BufferSlice staging) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->network.recordDownloadToCpu(cmd, staging);
}

Status VkNccSession::applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNccSession& cpu) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    Status st = impl_->network.applyDownloadToCpu(stagingData, bytes, cpu.network());
    if (st.ok()) cpu.setSpaceParams(impl_->config.space); // the weights are of no use without their box
    return st;
}

Status VkNccSession::recordResetCache(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging, uint64_t newSeed) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    const uint64_t seed = (newSeed != 0ull) ? newSeed : impl_->config.seed;
    impl_->config.seed = seed;
    impl_->frameIndex = 0ull;
    impl_->recordedSteps = 0ull;
    impl_->prevCellsCleared = false;
    const auto& tbl = impl_->ctx.table();
    impl_->ctx.barrierAllComputeTransfer(cmd);
    tbl.vkCmdFillBuffer(cmd, impl_->prevCellCountBuf[0].handle(), 0, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, impl_->prevCellCountBuf[1].handle(), 0, 16u, 0u);
    return impl_->network.recordReinitialize(cmd, staging, seed);
}

Status VkNccSession::recordTrainStateReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->network.recordTrainStateReadback(cmd, dst, 0u);
}

Status VkNccSession::recordLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->network.recordLossReadback(cmd, dst, 0u);
}

Status VkNccSession::uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNccSession& cpu) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    impl_->config.space = cpu.spaceParams();
    impl_->frameIndex = cpu.frameIndex();
    impl_->recordedSteps = cpu.totalTrainSteps();
    return impl_->network.uploadFromCpu(queue, pool, cpu.network());
}

Status VkNccSession::downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNccSession& cpu) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    Status st = impl_->network.downloadToCpu(queue, pool, cpu.network());
    if (st.ok()) cpu.setSpaceParams(impl_->config.space);
    return st;
}

Status VkNccSession::resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    const uint64_t seed = (newSeed != 0ull) ? newSeed : impl_->config.seed;
    impl_->config.seed = seed;
    impl_->frameIndex = 0ull;
    impl_->recordedSteps = 0ull;
    impl_->prevCellsCleared = false;
    return impl_->network.reinitialize(queue, pool, seed);
}

Result<float> VkNccSession::readLastLoss(VkQueue queue, VkCommandPool pool) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->network.readLastLoss(queue, pool);
}

Result<uint64_t> VkNccSession::readTotalTrainSteps(VkQueue queue, VkCommandPool pool) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->network.readStepCount(queue, pool, 0u);
}

Result<cynnl::vk::VkNetwork::TrainState> VkNccSession::readTrainState(VkQueue queue, VkCommandPool pool) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "VkNccSession: not initialized");
    return impl_->network.readTrainState(queue, pool, 0u);
}

void VkNccSession::setSpaceParams(const NccSpaceParams& params) noexcept {
    if (impl_) {
        impl_->config.space = params;
    }
}

const cynnl::vk::VkNetwork& VkNccSession::network() const noexcept { return impl_->network; }
const NccConfig& VkNccSession::config() const noexcept { return impl_->config; }
const NccSpaceParams& VkNccSession::spaceParams() const noexcept { return impl_->config.space; }
uint64_t VkNccSession::frameIndex() const noexcept { return impl_ ? impl_->frameIndex : 0ull; }
bool VkNccSession::supportsInlineCoopVec() const noexcept { return impl_ ? impl_->supportsInlineCoopVec : false; }
cynnl::ExecutionBackend VkNccSession::activeInferBackend() const noexcept {
    return impl_ ? impl_->network.activeInferBackend() : cynnl::ExecutionBackend::GpuFp16;
}
cynnl::ExecutionBackend VkNccSession::activeTrainBackend() const noexcept {
    return impl_ ? impl_->network.activeTrainBackend() : cynnl::ExecutionBackend::GpuFp16;
}
uint64_t VkNccSession::allocatedDeviceMemoryBytes() const noexcept {
    return impl_ ? (impl_->ownDeviceBytes + impl_->network.allocatedDeviceMemoryBytes()) : 0ull;
}

} // namespace cyncc::vk
