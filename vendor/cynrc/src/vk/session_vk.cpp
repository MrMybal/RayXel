// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/vk/session.hpp"

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/gather_kernel.hpp"
#include "cynrc/vk/shader_source.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <vector>

#define CYNRC_TRY(expr)                        \
    do {                                       \
        if (auto _cynrc_st = (expr); !_cynrc_st.ok()) { \
            return _cynrc_st;                  \
        }                                      \
    } while (false)

namespace cynrc::vk {

namespace {

using cynnl::vk::BindingHint;
using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;

// ---------------------------------------------------------------------------
// Push-constant structs (bit-exact with shaders/kernels/*.slang)
// ---------------------------------------------------------------------------
struct IndirectDispatchPC {
    uint32_t maxItems;
    uint32_t workgroupSize;
    uint32_t countOffsetU32;
    uint32_t dstOffsetU32;
    uint32_t maxGroupsX;
};
static_assert(sizeof(IndirectDispatchPC) == 20);

struct PrepareQueriesPC {
    NrcSpaceParams space;
    uint32_t maxQueries;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(PrepareQueriesPC) == 64);

struct CompositeQueriesPC {
    NrcSpaceParams space;
    uint32_t maxQueries;
    uint32_t maxPixels;
    uint32_t useAtomicAccum;
    uint32_t pad0;
};
static_assert(sizeof(CompositeQueriesPC) == 64);

struct PrepareBootstrapPC {
    NrcSpaceParams space;
    uint32_t maxRecords;
    uint32_t maxVertices;
    uint32_t allowBootstrap;
    uint32_t minTrainSteps;
};
static_assert(sizeof(PrepareBootstrapPC) == 64);

struct ResolveTrainingPC {
    NrcSpaceParams space;
    uint32_t maxRecords;
    uint32_t maxVertices;
    uint32_t maxTrainSamples;
    uint32_t pad0;
};
static_assert(sizeof(ResolveTrainingPC) == 64);

struct RasterGiQueryPC {
    NrcSpaceParams space;
    float cameraPos[3];
    uint32_t fullWidth;
    uint32_t fullHeight;
    uint32_t lowWidth;
    uint32_t lowHeight;
    uint32_t resDivisor;
};
static_assert(sizeof(RasterGiQueryPC) == 80);

struct RasterGiUpsamplePC {
    NrcSpaceParams space;
    uint32_t fullWidth;
    uint32_t fullHeight;
    uint32_t lowWidth;
    uint32_t lowHeight;
    uint32_t resDivisor;
    float bilateralDepthSigma;
    float bilateralNormalPow;
    uint32_t pad0;
};
static_assert(sizeof(RasterGiUpsamplePC) == 80);

struct InlineEvalPC {
    NrcSpaceParams space;
    uint32_t sampleCount;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(InlineEvalPC) == 64);

struct BlendEmaPC {
    uint32_t count;
    float blend;
};
static_assert(sizeof(BlendEmaPC) == 8);

// shaders/kernels/inline_eval.slang: queries, descriptor, 8 network buffers, output.
constexpr uint32_t kInlineEvalBuffers = 11u;

// Indirect dispatch slots in indirectCmdBuf (16 bytes each).
constexpr uint32_t kSlotQueries = 0u;
constexpr uint32_t kSlotTrainRecords = 16u;

// SPIR-V of a CyNRC program: VkNrcCreateInfo::shaderSource, then ExternalVkContext::shaderSource,
// then the embedded copy (see cynrc/vk/shader_source.hpp).
std::span<const uint32_t> findProgram(const cynnl::vk::IShaderBinarySource* own,
                                      const cynnl::vk::IShaderBinarySource* fromContext, std::string_view name) {
    if (own != nullptr) {
        if (auto w = own->spirv(name); !w.empty()) return w;
    }
    if (fromContext != nullptr) {
        if (auto w = fromContext->spirv(name); !w.empty()) return w;
    }
    return embeddedSpirv(name);
}

Result<ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx,
                                 const cynnl::vk::IShaderBinarySource* source,
                                 const char* program,
                                 uint32_t storageBuffers,
                                 uint32_t pushConstantBytes,
                                 VkPipelineCache cache) {
    const SpirvProgramInfo* info = findSpirvProgram(program);
    if (info == nullptr) {
        return Status::error(StatusCode::InvalidArgument, std::string("CyNRC: unknown program ") + program);
    }
    const std::span<const uint32_t> spv = findProgram(source, ctx.shaderSource(), program);
    if (spv.empty()) {
        return Status::error(StatusCode::Unsupported,
                             std::string("CyNRC: no SPIR-V for program ") + program +
                                 " (built without embedded SPIR-V: give it through VkNrcCreateInfo::shaderSource "
                                 "or ExternalVkContext::shaderSource)");
    }
    if (Status st = cynnl::vk::validateSpirv(spv, program); !st.ok()) {
        return st;
    }
    cynnl::vk::ComputeKernelDesc d{};
    d.spirv = spv;
    d.entryPoint = info->entryPoint;
    d.storageBufferCount = storageBuffers;
    d.pushConstantBytes = pushConstantBytes;
    d.pipelineCache = cache;
    auto k = ComputeKernel::create(ctx, d);
    if (!k.ok()) {
        return Status::error(k.status().code, std::string("CyNRC: program ") + program + ": " + k.status().message);
    }
    return k;
}

} // namespace

// ===========================================================================
// VkNrcSession::Impl
// ===========================================================================
// Long-lived CPU memory of the session: through CyNNL's host allocator (cynnl::setHostAllocator).
struct VkNrcSession::Impl : cynnl::HostAllocated {
    NrcSpaceParams space{};
    cynnl::vk::VkContext ctx;
    NrcConfig cfg{};
    cynnl::vk::VkNetwork network;
    cynnl::vk::GatherKernel gather;
    cynnl::vk::DescriptorArena arena; // only without VK_KHR_push_descriptor

    uint32_t modes = 0u;              // kNrcMode* flags
    uint32_t maxQueries = 0u;         // 0 without kNrcModeQueries
    uint32_t maxTrainRecords = 0u;
    uint32_t maxTrainVertices = 0u;
    uint32_t maxRasterPixels = 0u;    // 0 without kNrcModeRasterGi
    uint32_t maxFramesInFlight = 0u;

    uint64_t frameIndex = 0ull;
    NrcSceneReaction reaction{};
    bool deviceAddresses = false;
    uint64_t ownDeviceBytes = 0ull; // requested sizes of the session's own DEVICE_LOCAL buffers

    ComputeKernel kIndirect;
    ComputeKernel kPrepareQueries;
    ComputeKernel kCompositeQueries;
    ComputeKernel kPrepareBootstrap;
    ComputeKernel kResolveTraining;
    ComputeKernel kBlendEma; // only with an EMA
    ComputeKernel kRasterGiQuery;
    ComputeKernel kRasterGiUpsample;
    ComputeKernel kInlineFp16;
    ComputeKernel kInlineCoopVec;
    bool supportsInlineCoopVec = false;

    // Mode 1 Wavefront PT buffers (kNrcModeQueries; the count always exists, host shaders may append)
    cynnl::vk::GpuBuffer queryBuf;
    cynnl::vk::GpuBuffer queryCountBuf;
    cynnl::vk::GpuBuffer queryInBuf;
    cynnl::vk::GpuBuffer queryPredBuf;

    // Self-training buffers
    cynnl::vk::GpuBuffer trainRecordBuf;
    cynnl::vk::GpuBuffer trainRecordCountBuf;
    cynnl::vk::GpuBuffer trainVertexBuf;
    cynnl::vk::GpuBuffer trainVertexCountBuf;
    cynnl::vk::GpuBuffer recToBootBuf;
    cynnl::vk::GpuBuffer bootInBuf;
    cynnl::vk::GpuBuffer bootPredBuf;
    cynnl::vk::GpuBuffer bootCountBuf;
    cynnl::vk::GpuBuffer trainInBuf;
    cynnl::vk::GpuBuffer trainTgtBuf;
    cynnl::vk::GpuBuffer trainSampleCountBuf;
    cynnl::vk::GpuBuffer batchInBuf;
    cynnl::vk::GpuBuffer batchTgtBuf;
    cynnl::vk::GpuBuffer batchCountBuf;

    // Mode 3 Raster GI buffers (kNrcModeRasterGi)
    cynnl::vk::GpuBuffer rasterInBuf;
    cynnl::vk::GpuBuffer rasterPredBuf;
    cynnl::vk::GpuBuffer rasterSlotBuf;  // low-res pixel -> compacted row (raster GI)
    cynnl::vk::GpuBuffer rasterCountBuf; // valid low-res pixels (raster GI)

    // Indirect dispatch commands: 4 slots x 16 bytes
    cynnl::vk::GpuBuffer indirectCmdBuf;

    // NrcDeviceData block (deviceAddressBuffers) and a 16-byte placeholder bound where a network buffer
    // is absent (the CoopVec buffers of a network that does not keep them)
    cynnl::vk::GpuBuffer deviceDataBuf;
    cynnl::vk::GpuBuffer placeholderBuf;

    // Mode 2: CyNNL inline descriptors (EMA and raw weights) over the live network buffers
    cynnl::vk::InlineEvalDescBuffer inlineDescEma;
    cynnl::vk::InlineEvalDescBuffer inlineDescMaster;

    Status bind(ComputeKernel& k, VkCommandBuffer cmd, std::span<const BufferSlice> bufs,
                const void* pc, uint32_t pcBytes, BindingHint hint) {
        return k.bind(cmd, bufs, pc, pcBytes, arena.valid() ? &arena : nullptr, hint);
    }

    Status requireMode(uint32_t mode, const char* function, const char* flag) const {
        if ((modes & mode) != 0u) {
            return Status::success();
        }
        return Status::error(StatusCode::InvalidArgument, std::string("CyNRC: ") + function + " needs " + flag +
                                                              " in VkNrcCreateInfo::modes");
    }

    Status recordBuildIndirect(VkCommandBuffer cmd, BufferSlice countBuf, uint32_t maxItems,
                               uint32_t wgSize, uint32_t dstSlotByteOffset) {
        const std::array<BufferSlice, 2> bufs = {countBuf, indirectCmdBuf.slice()};
        IndirectDispatchPC pc{};
        pc.maxItems = maxItems;
        pc.workgroupSize = wgSize;
        pc.countOffsetU32 = 0u;
        pc.dstOffsetU32 = dstSlotByteOffset / 4u;
        pc.maxGroupsX = cynnl::vk::effectiveMaxGroupCountX(ctx.limits());
        CYNRC_TRY(bind(kIndirect, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        kIndirect.dispatch(cmd, 1u);
        return Status::success();
    }

    const cynnl::vk::InlineEvalDescBuffer& inlineDesc(bool useEma) const noexcept {
        return (useEma && cfg.enableEma) ? inlineDescEma : inlineDescMaster;
    }

    BufferSlice orPlaceholder(const BufferSlice& s) const noexcept {
        return s.valid() ? s : placeholderBuf.slice();
    }

    Result<NrcDeviceData> makeDeviceData(bool useEma) const {
        if (!deviceAddresses) {
            return Status::error(StatusCode::InvalidArgument,
                                 "CyNRC: device addresses need VkNrcCreateInfo::deviceAddressBuffers");
        }
        auto addr = cynnl::vk::inlineInferAddresses(network, useEma);
        if (!addr.ok()) {
            return addr.status();
        }
        NrcDeviceData d{};
        d.desc = inlineDesc(useEma).desc();
        d.space = space;
        d.maxQueries = maxQueries;
        d.maxTrainRecords = maxTrainRecords;
        d.maxTrainVertices = maxTrainVertices;
        d.network = addr.value();
        d.queries = queryBuf.deviceAddress();
        d.queryCount = queryCountBuf.deviceAddress();
        d.trainRecords = trainRecordBuf.deviceAddress();
        d.trainRecordCount = trainRecordCountBuf.deviceAddress();
        d.trainVertices = trainVertexBuf.deviceAddress();
        d.trainVertexCount = trainVertexCountBuf.deviceAddress();
        return d;
    }

    void writeTs(cynnl::vk::VkTimestampProfiler* prof, VkCommandBuffer cmd, uint32_t idx) const noexcept {
        if (prof != nullptr) {
            prof->writeTimestamp(cmd, idx, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
    }

    Status recordResolveTraining(VkCommandBuffer cmd, bool allowBootstrap, uint32_t minTrainSteps,
                                 cynnl::vk::VkTimestampProfiler* profiler, uint32_t tsBaseIdx);
    Status recordBlendEma(VkCommandBuffer cmd, float blend);
};

// ===========================================================================
// VkNrcSession public lifecycle
// ===========================================================================
VkNrcSession::VkNrcSession() = default;
VkNrcSession::~VkNrcSession() = default;
VkNrcSession::VkNrcSession(VkNrcSession&&) noexcept = default;
VkNrcSession& VkNrcSession::operator=(VkNrcSession&&) noexcept = default;

Result<VkNrcSession> VkNrcSession::create(const cynnl::vk::VkContext& ctx, const VkNrcCreateInfo& info) {
    if (auto st = validateNrcConfig(info.config); !st.ok()) {
        return st;
    }

    const auto& caps = ctx.capabilities();
    if (info.deviceAddressBuffers && !(caps.supportsBufferDeviceAddress && caps.supportsInt64)) {
        return Status::error(StatusCode::Unsupported,
                             "CyNRC: deviceAddressBuffers needs bufferDeviceAddress and shaderInt64 on the device");
    }

    if ((info.modes & ~kNrcModeAll) != 0u) {
        return Status::error(StatusCode::InvalidArgument, "CyNRC: unknown flag in VkNrcCreateInfo::modes");
    }
    const bool useQueries = (info.modes & kNrcModeQueries) != 0u;
    const bool useInlineEval = (info.modes & kNrcModeInlineEval) != 0u;
    const bool useRasterGi = (info.modes & kNrcModeRasterGi) != 0u;

    // The capacity of a mode left out is 0: it takes no part in the checks and limits below.
    const cynnl::NetworkConfig netCfg = buildCynnlNetworkConfig(info.config);
    const uint32_t maxQ = useQueries ? std::max(64u, info.maxQueries) : 0u;
    const uint32_t maxRec = std::max(64u, info.maxTrainRecords);
    const uint32_t maxVtx = std::max(maxRec, info.maxTrainVertices);
    const uint64_t rasterPx =
        useRasterGi ? std::max<uint64_t>(64u, static_cast<uint64_t>(info.maxRasterWidth) * info.maxRasterHeight) : 0u;
    if (rasterPx > UINT32_MAX) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyNRC: maxRasterWidth * maxRasterHeight exceeds 2^32 - 1 pixels");
    }
    const uint32_t maxRasterPx = static_cast<uint32_t>(rasterPx);

    // Every buffer below is bound whole to a storage descriptor: it must fit maxStorageBufferRange
    // (2^27 bytes guaranteed by Vulkan, usually 2^32 - 1 on desktop GPUs).
    const VkDeviceSize maxRange = ctx.limits().maxStorageBufferRange;
    const auto fits = [&](VkDeviceSize bytes) { return maxRange == 0u || bytes <= maxRange; };
    if (!fits(static_cast<VkDeviceSize>(maxQ) * sizeof(NrcQuery)) ||
        !fits(static_cast<VkDeviceSize>(maxQ) * kNrcInputDim * sizeof(float)) ||
        !fits(static_cast<VkDeviceSize>(maxVtx) * sizeof(NrcTrainVertex)) ||
        !fits(static_cast<VkDeviceSize>(maxVtx) * kNrcInputDim * sizeof(float)) ||
        !fits(static_cast<VkDeviceSize>(maxRasterPx) * kNrcInputDim * sizeof(float)) ||
        !fits(static_cast<VkDeviceSize>(maxRasterPx) * 4u * sizeof(float))) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyNRC: a query / training / raster capacity exceeds maxStorageBufferRange; "
                             "reduce maxQueries, maxTrainVertices or the maximum raster size");
    }

    // Inference is fused (encoding + MLP in one pass): the inference batch limit costs no device
    // memory, so it covers the largest batch the session records (indirect calls are clamped to it).
    // Training activations follow maxTrainBatchSize = trainBatchSize.
    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = netCfg;
    netInfo.maxInferBatchSize = std::max({maxQ, maxRasterPx, maxRec});
    netInfo.maxTrainBatchSize = info.config.trainBatchSize;
    netInfo.maxBatchSize = std::max(netInfo.maxInferBatchSize, netInfo.maxTrainBatchSize);
    netInfo.inferBackend = info.inferBackend;
    netInfo.trainBackend = info.trainBackend;
    netInfo.enableTraining = true;
    netInfo.enableFusedInference = true;
    netInfo.maxFramesInFlight = info.maxFramesInFlight;
    netInfo.pipelineCache = info.pipelineCache;
    netInfo.deviceAddressBuffers = info.deviceAddressBuffers;
    netInfo.deterministicReductions = info.deterministicTraining;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) {
        return netRes.status();
    }

    std::unique_ptr<Impl> impl(new Impl());
    impl->network = std::move(netRes.value());
    impl->ctx = ctx;
    impl->cfg = info.config;
    impl->space = info.config.toSpaceParams();
    impl->modes = info.modes;
    impl->maxQueries = maxQ;
    impl->maxTrainRecords = maxRec;
    impl->maxTrainVertices = maxVtx;
    impl->maxRasterPixels = maxRasterPx;
    impl->maxFramesInFlight = info.maxFramesInFlight;
    impl->deviceAddresses = info.deviceAddressBuffers;

    auto gatherRes = cynnl::vk::GatherKernel::create(ctx, info.maxFramesInFlight, info.pipelineCache);
    if (!gatherRes.ok()) {
        return gatherRes.status();
    }
    impl->gather = std::move(gatherRes.value());

    if (!ctx.capabilities().supportsPushDescriptor) {
        cynnl::vk::DescriptorArenaDesc ad{};
        ad.frameSlots = std::max(1u, info.maxFramesInFlight == 0u ? 3u : info.maxFramesInFlight);
        ad.maxBuffersPerSet = 16u;
        auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, ad);
        if (!arenaRes.ok()) {
            return arenaRes.status();
        }
        impl->arena = std::move(arenaRes.value());
    }

    const VkPipelineCache cache = info.pipelineCache;
    auto mk = [&](ComputeKernel& dst, const char* program, uint32_t buffers, uint32_t pcBytes) -> Status {
        auto k = makeKernel(ctx, info.shaderSource, program, buffers, pcBytes, cache);
        if (!k.ok()) return k.status();
        dst = std::move(k.value());
        return Status::success();
    };
    CYNRC_TRY(mk(impl->kIndirect, "cynrc_indirect_dispatch", 2u, sizeof(IndirectDispatchPC)));
    if (useQueries) {
        CYNRC_TRY(mk(impl->kPrepareQueries, "cynrc_prepare_queries", 3u, sizeof(PrepareQueriesPC)));
        CYNRC_TRY(mk(impl->kCompositeQueries, "cynrc_composite_queries", 4u, sizeof(CompositeQueriesPC)));
    }
    CYNRC_TRY(mk(impl->kPrepareBootstrap, "cynrc_prepare_bootstrap", 8u, sizeof(PrepareBootstrapPC)));
    CYNRC_TRY(mk(impl->kResolveTraining, "cynrc_resolve_training", 9u, sizeof(ResolveTrainingPC)));
    if (info.config.enableEma) {
        CYNRC_TRY(mk(impl->kBlendEma, "cynrc_blend_ema", 3u, sizeof(BlendEmaPC)));
    }
    if (useRasterGi) {
        CYNRC_TRY(mk(impl->kRasterGiQuery, "cynrc_raster_gi_query", 7u, sizeof(RasterGiQueryPC)));
        CYNRC_TRY(mk(impl->kRasterGiUpsample, "cynrc_raster_gi_upsample", 6u, sizeof(RasterGiUpsamplePC)));
    }
    if (useInlineEval) {
        CYNRC_TRY(mk(impl->kInlineFp16, "cynrc_inline_eval", kInlineEvalBuffers, sizeof(InlineEvalPC)));
    }

    // Mode 2: descriptors of the live CyNNL buffers (EMA and raw weights)
    auto descEma = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, /*useEma=*/true);
    if (!descEma.ok()) return descEma.status();
    impl->inlineDescEma = std::move(descEma.value());
    auto descMaster = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, /*useEma=*/false);
    if (!descMaster.ok()) return descMaster.status();
    impl->inlineDescMaster = std::move(descMaster.value());

    const cynnl::vk::InlineCompatibility compat = cynnl::vk::queryInlineCompatibility(netCfg, ctx.capabilities());
    const bool coopVecLive = (impl->inlineDescEma.desc().flags & cynnl::vk::kInlineFlagCoopVecLive) != 0u;
    if (compat.coopVec.supported && coopVecLive) {
        // Optional program: without its SPIR-V (or a pipeline) the CoopVec inline path is disabled.
        // Without kNrcModeInlineEval nothing is built: the answer is for the host's own shaders.
        impl->supportsInlineCoopVec =
            !useInlineEval ||
            mk(impl->kInlineCoopVec, "cynrc_inline_eval_coopvec", kInlineEvalBuffers, sizeof(InlineEvalPC)).ok();
    }

    // Persistent DEVICE_LOCAL buffers
    constexpr VkBufferUsageFlags kStorage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkBufferUsageFlags kAddress = info.deviceAddressBuffers ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u;
    auto allocDev = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes, VkBufferUsageFlags extra = 0u) -> Status {
        const VkDeviceSize size = std::max<VkDeviceSize>(16u, bytes);
        auto r = cynnl::vk::GpuBuffer::create(ctx, size, kStorage | extra, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        impl->ownDeviceBytes += size;
        return Status::success();
    };
    const VkDeviceSize inStride = kNrcInputDim * sizeof(float);
    const VkDeviceSize outStride = kNrcOutputDim * sizeof(float);
    const uint32_t batch = info.config.trainBatchSize;

    // Mode 1 buffers (written by the host's shaders: device addresses when asked). The counter stays without
    // the mode: recordBeginFrame clears it and cynrcAppendQueryAt may add to it.
    CYNRC_TRY(allocDev(impl->queryCountBuf, 16u, kAddress));
    if (useQueries) {
        CYNRC_TRY(allocDev(impl->queryBuf, static_cast<VkDeviceSize>(maxQ) * sizeof(NrcQuery), kAddress));
        CYNRC_TRY(allocDev(impl->queryInBuf, maxQ * inStride));
        CYNRC_TRY(allocDev(impl->queryPredBuf, maxQ * outStride));
    }

    // Self-training buffers
    CYNRC_TRY(allocDev(impl->trainRecordBuf, static_cast<VkDeviceSize>(maxRec) * sizeof(NrcTrainRecord), kAddress));
    CYNRC_TRY(allocDev(impl->trainRecordCountBuf, 16u, kAddress));
    CYNRC_TRY(allocDev(impl->trainVertexBuf, static_cast<VkDeviceSize>(maxVtx) * sizeof(NrcTrainVertex), kAddress));
    CYNRC_TRY(allocDev(impl->trainVertexCountBuf, 16u, kAddress));
    CYNRC_TRY(allocDev(impl->recToBootBuf, static_cast<VkDeviceSize>(maxRec) * sizeof(uint32_t)));
    CYNRC_TRY(allocDev(impl->bootInBuf, maxRec * inStride));
    CYNRC_TRY(allocDev(impl->bootPredBuf, maxRec * outStride));
    CYNRC_TRY(allocDev(impl->bootCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->trainInBuf, maxVtx * inStride));
    CYNRC_TRY(allocDev(impl->trainTgtBuf, maxVtx * outStride));
    CYNRC_TRY(allocDev(impl->trainSampleCountBuf, 16u));
    CYNRC_TRY(allocDev(impl->batchInBuf, batch * inStride));
    CYNRC_TRY(allocDev(impl->batchTgtBuf, batch * outStride));
    CYNRC_TRY(allocDev(impl->batchCountBuf, 16u));

    // Mode 3 Raster GI buffers
    if (useRasterGi) {
        CYNRC_TRY(allocDev(impl->rasterInBuf, maxRasterPx * inStride));
        CYNRC_TRY(allocDev(impl->rasterPredBuf, maxRasterPx * outStride));
        CYNRC_TRY(allocDev(impl->rasterSlotBuf, static_cast<VkDeviceSize>(maxRasterPx) * sizeof(uint32_t)));
        CYNRC_TRY(allocDev(impl->rasterCountBuf, 16u));
    }

    // Indirect dispatch commands
    CYNRC_TRY(allocDev(impl->indirectCmdBuf, 64u, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT));
    CYNRC_TRY(allocDev(impl->placeholderBuf, 16u));
    if (info.deviceAddressBuffers) {
        CYNRC_TRY(allocDev(impl->deviceDataBuf, sizeof(NrcDeviceData),
                           kAddress | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
    }

    VkNrcSession session;
    session.impl_ = std::move(impl);
    return session;
}

// ===========================================================================
// 1. Frame Lifecycle & Buffers
// ===========================================================================
void VkNrcSession::beginFrame(uint32_t frameSlot) noexcept {
    if (impl_->maxFramesInFlight == 0u) {
        return; // implicit recycling (no explicit frames)
    }
    impl_->network.beginFrame(frameSlot);
    impl_->gather.beginFrame(frameSlot);
    if (impl_->arena.valid()) {
        impl_->arena.beginFrame(frameSlot % std::max(1u, impl_->arena.frameSlotCount()));
    }
}

void VkNrcSession::recordBeginFrame(VkCommandBuffer cmd) {
    auto& im = *impl_;
    const auto& tbl = im.ctx.table();
    // Earlier readers and writers of the counters and of the block (previous frame in this command buffer).
    im.ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    tbl.vkCmdFillBuffer(cmd, im.queryCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, im.trainRecordCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, im.trainVertexCountBuf.handle(), 0u, 16u, 0u);
    if (im.deviceAddresses && im.deviceDataBuf.valid()) {
        if (auto d = im.makeDeviceData(/*useEma=*/true); d.ok()) {
            tbl.vkCmdUpdateBuffer(cmd, im.deviceDataBuf.handle(), 0u, sizeof(NrcDeviceData), &d.value());
        }
    }
    // Host shaders of any stage (ray tracing, fragment, compute) append right after.
    im.ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

cynnl::vk::BufferSlice VkNrcSession::queryBuffer() const noexcept { return impl_->queryBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::queryCountBuffer() const noexcept { return impl_->queryCountBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainRecordBuffer() const noexcept { return impl_->trainRecordBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainRecordCountBuffer() const noexcept { return impl_->trainRecordCountBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainVertexBuffer() const noexcept { return impl_->trainVertexBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::trainVertexCountBuffer() const noexcept { return impl_->trainVertexCountBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::resolvedTrainInputsBuffer() const noexcept { return impl_->trainInBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::resolvedTrainTargetsBuffer() const noexcept { return impl_->trainTgtBuf.slice(); }
cynnl::vk::BufferSlice VkNrcSession::resolvedTrainCountBuffer() const noexcept { return impl_->trainSampleCountBuf.slice(); }

// ===========================================================================
// 2. Mode 1 — Wavefront PT Resolve (Indirect)
// ===========================================================================
Status VkNrcSession::recordResolveQueries(VkCommandBuffer cmd,
                                          cynnl::vk::BufferSlice hdrFramebuffer,
                                          uint32_t maxPixels,
                                          bool useEma,
                                          bool useAtomicAccum,
                                          cynnl::vk::VkTimestampProfiler* profiler,
                                          uint32_t tsBaseIdx) {
    auto& im = *impl_;
    CYNRC_TRY(im.requireMode(kNrcModeQueries, "recordResolveQueries", "kNrcModeQueries"));
    const auto& tbl = im.ctx.table();
    im.writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Indirect dispatch for PrepareQueries & CompositeQueries (wg = 64)
    CYNRC_TRY(im.recordBuildIndirect(cmd, im.queryCountBuf.slice(), im.maxQueries, 64u, kSlotQueries));
    im.ctx.barrierComputeToIndirectAndCompute(cmd);

    // Pass 1: PrepareQueries (NrcQuery[] -> queryInBuf[N*16])
    {
        const std::array<BufferSlice, 3> bufs = {im.queryBuf.slice(), im.queryCountBuf.slice(), im.queryInBuf.slice()};
        PrepareQueriesPC pc{};
        pc.space = im.space;
        pc.maxQueries = im.maxQueries;
        CYNRC_TRY(im.bind(im.kPrepareQueries, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        tbl.vkCmdDispatchIndirect(cmd, im.indirectCmdBuf.handle(), kSlotQueries);
    }
    im.writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass 2: CyNNL fused indirect inference (its entry barrier makes Pass 1 visible)
    CYNRC_TRY(im.network.recordInferIndirect(cmd, im.queryInBuf.slice(), im.queryPredBuf.slice(),
                                             im.queryCountBuf.slice(), im.maxQueries, useEma, 0u));
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 2u);

    // Pass 3: CompositeQueries (remodulate & accumulate into the HDR framebuffer)
    {
        const std::array<BufferSlice, 4> bufs = {im.queryBuf.slice(), im.queryCountBuf.slice(),
                                                 im.queryPredBuf.slice(), hdrFramebuffer};
        CompositeQueriesPC pc{};
        pc.space = im.space;
        pc.maxQueries = im.maxQueries;
        pc.maxPixels = maxPixels;
        pc.useAtomicAccum = useAtomicAccum ? 1u : 0u;
        CYNRC_TRY(im.bind(im.kCompositeQueries, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
        tbl.vkCmdDispatchIndirect(cmd, im.indirectCmdBuf.handle(), kSlotQueries);
    }
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 3u);
    return Status::success();
}

// ===========================================================================
// 3. Self-Training (Bootstrap + Backward Resolution + Multi-Step CyNNL Train)
// ===========================================================================
Status VkNrcSession::Impl::recordResolveTraining(VkCommandBuffer cmd, bool allowBootstrap, uint32_t minTrainSteps,
                                                 cynnl::vk::VkTimestampProfiler* profiler, uint32_t tsBaseIdx) {
    const auto& tbl = ctx.table();
    writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Zero the internal training counters, after any earlier use of them in this command buffer.
    ctx.barrierAllComputeTransfer(cmd);
    tbl.vkCmdFillBuffer(cmd, bootCountBuf.handle(), 0u, 16u, 0u);
    tbl.vkCmdFillBuffer(cmd, trainSampleCountBuf.handle(), 0u, 16u, 0u);
    ctx.barrierTransferToCompute(cmd);

    CYNRC_TRY(recordBuildIndirect(cmd, trainRecordCountBuf.slice(), maxTrainRecords, 64u, kSlotTrainRecords));
    ctx.barrierComputeToIndirectAndCompute(cmd);

    // Pass A: PrepareBootstrap (gated on the GPU optimizer step count of the CyNNL train state)
    {
        const std::array<BufferSlice, 8> bufs = {
            trainRecordBuf.slice(), trainRecordCountBuf.slice(), trainVertexBuf.slice(), trainVertexCountBuf.slice(),
            recToBootBuf.slice(), bootInBuf.slice(), bootCountBuf.slice(), network.trainStateBuffer(0u)};
        PrepareBootstrapPC pc{};
        pc.space = space;
        pc.maxRecords = maxTrainRecords;
        pc.maxVertices = maxTrainVertices;
        pc.allowBootstrap = allowBootstrap ? 1u : 0u;
        pc.minTrainSteps = minTrainSteps;
        CYNRC_TRY(bind(kPrepareBootstrap, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), kSlotTrainRecords);
    }

    // Pass B: EMA cache on the terminal bootstrap vertices (0 samples when bootCount == 0)
    if (allowBootstrap) {
        CYNRC_TRY(network.recordInferIndirect(cmd, bootInBuf.slice(), bootPredBuf.slice(), bootCountBuf.slice(),
                                              maxTrainRecords, /*useEmaWeights=*/true, 0u));
    }
    ctx.barrierComputeToCompute(cmd);
    writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass C: ResolveTrainingTargets (backward chain walk + demod + clamp HDR)
    {
        const std::array<BufferSlice, 9> bufs = {
            trainRecordBuf.slice(), trainRecordCountBuf.slice(), trainVertexBuf.slice(), trainVertexCountBuf.slice(),
            recToBootBuf.slice(), bootPredBuf.slice(), trainInBuf.slice(), trainTgtBuf.slice(),
            trainSampleCountBuf.slice()};
        ResolveTrainingPC pc{};
        pc.space = space;
        pc.maxRecords = maxTrainRecords;
        pc.maxVertices = maxTrainVertices;
        pc.maxTrainSamples = maxTrainVertices;
        CYNRC_TRY(bind(kResolveTraining, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        tbl.vkCmdDispatchIndirect(cmd, indirectCmdBuf.handle(), kSlotTrainRecords);
    }
    ctx.barrierComputeToCompute(cmd);
    writeTs(profiler, cmd, tsBaseIdx + 2u);
    return Status::success();
}

// Moves the EMA parameters (MLP, encoding) towards the trained ones. The inference weights follow at the end
// of the next CyNNL training step, which must be recorded after it.
Status VkNrcSession::Impl::recordBlendEma(VkCommandBuffer cmd, float blend) {
    const std::array<std::array<BufferSlice, 2>, 2> params = {{
        {network.mlpFloatParamsBuffer(/*useEma=*/true), network.mlpFloatParamsBuffer(/*useEma=*/false)},
        {network.encodingParamsBuffer(/*useEma=*/true), network.encodingParamsBuffer(/*useEma=*/false)},
    }};
    ctx.barrierAllComputeTransfer(cmd); // earlier readers and writers of the weights
    for (const auto& [ema, trained] : params) {
        if (!ema.valid()) {
            continue; // an encoding without parameters
        }
        const std::array<BufferSlice, 3> bufs = {ema, trained, trainSampleCountBuf.slice()};
        BlendEmaPC pc{};
        pc.count = static_cast<uint32_t>(ema.size / sizeof(float));
        pc.blend = blend;
        CYNRC_TRY(bind(kBlendEma, cmd, bufs, &pc, sizeof(pc), BindingHint::Static));
        kBlendEma.dispatchLinear(cmd, (static_cast<uint64_t>(pc.count) + 63u) / 64u);
    }
    return Status::success();
}

Status VkNrcSession::recordResolveTrainingOnly(VkCommandBuffer cmd,
                                               bool allowBootstrap,
                                               cynnl::vk::VkTimestampProfiler* profiler,
                                               uint32_t tsBaseIdx) {
    return impl_->recordResolveTraining(cmd, allowBootstrap, /*minTrainSteps=*/0u, profiler, tsBaseIdx);
}

Status VkNrcSession::recordTrain(VkCommandBuffer cmd,
                                 uint32_t stepsOverride,
                                 cynnl::vk::VkTimestampProfiler* profiler,
                                 uint32_t tsBaseIdx) {
    auto& im = *impl_;
    if (im.network.weightsFrozen()) {
        // Inference only: nothing to resolve or optimize, and the frame index (gather seed) stays put.
        for (uint32_t i = 0u; i < 4u; ++i) {
            im.writeTs(profiler, cmd, tsBaseIdx + i);
        }
        return Status::success();
    }
    CYNRC_TRY(im.recordResolveTraining(cmd, /*allowBootstrap=*/true, im.cfg.bootstrapMinTrainSteps, profiler, tsBaseIdx));

    // A reaction to a scene change runs more steps, each on an EMA moved towards the trained weights.
    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : im.reaction.trainSteps(im.cfg.trainStepsPerFrame);
    const float emaBlend = im.cfg.enableEma ? im.reaction.emaBlend() : 0.0f;
    const uint32_t batchSize = im.cfg.trainBatchSize;

    for (uint32_t s = 0u; s < steps; ++s) {
        if (emaBlend > 0.0f) {
            CYNRC_TRY(im.recordBlendEma(cmd, emaBlend));
        }
        // CyNNL reservoir gather: same rule as CpuNetwork::trainStepGather (CpuNrcSession::resolveAndTrain)
        cynnl::vk::GatherRecordInfo gi{};
        gi.poolInputs = im.trainInBuf.slice();
        gi.poolTargets = im.trainTgtBuf.slice();
        gi.poolCountSlice = im.trainSampleCountBuf.slice(0u, sizeof(uint32_t));
        gi.maxPool = im.maxTrainVertices;
        gi.batchSize = batchSize;
        gi.seed = nrcTrainBatchSeed(im.frameIndex, s);
        gi.sequentialIfFits = (steps == 1u);
        gi.inputDim = kNrcInputDim;
        gi.targetDim = kNrcOutputDim;
        gi.outInputs = im.batchInBuf.slice();
        gi.outTargets = im.batchTgtBuf.slice();
        gi.outCount = im.batchCountBuf.slice(0u, sizeof(uint32_t));
        CYNRC_TRY(im.gather.record(cmd, gi));

        // Online training step (RelativeL2 + Adam + EMA); an empty batch is skipped on the GPU.
        CYNRC_TRY(im.network.recordTrainStepIndirect(cmd, gi.outInputs, gi.outTargets, gi.outCount, batchSize, 0u));
    }
    im.ctx.barrierComputeToCompute(cmd);

    im.reaction.advance();
    ++im.frameIndex;
    im.writeTs(profiler, cmd, tsBaseIdx + 3u);
    return Status::success();
}

// ===========================================================================
// 4. Mode 2 — Inline Slang evaluation over the live CyNNL buffers
// ===========================================================================
InlineWeightBuffers VkNrcSession::inlineWeights(bool useEma) const noexcept {
    InlineWeightBuffers w{};
    const auto& desc = impl_->inlineDesc(useEma);
    w.desc = desc.slice();
    w.network = cynnl::vk::inlineInferBindings(impl_->network, useEma);
    w.useEma = useEma && impl_->cfg.enableEma;
    w.coopVecLive = (desc.desc().flags & cynnl::vk::kInlineFlagCoopVecLive) != 0u;
    w.valid = desc.valid();
    return w;
}

Status VkNrcSession::recordInlineEval(VkCommandBuffer cmd,
                                      cynnl::vk::BufferSlice samplesBuf,
                                      cynnl::vk::BufferSlice outRadBuf,
                                      uint32_t sampleCount,
                                      bool preferCoopVec,
                                      bool useEma) {
    auto& im = *impl_;
    CYNRC_TRY(im.requireMode(kNrcModeInlineEval, "recordInlineEval", "kNrcModeInlineEval"));
    if (sampleCount == 0u) {
        return Status::success();
    }
    const InlineWeightBuffers w = inlineWeights(useEma);
    const bool coopVec = preferCoopVec && im.supportsInlineCoopVec;

    // shaders/kernels/inline_eval.slang: queries, descriptor, the CynnlInlineBuffers fields, output.
    using cynnl::vk::InlineBinding;
    const std::array<BufferSlice, kInlineEvalBuffers> bufs = {
        samplesBuf,
        w.desc,
        im.orPlaceholder(w.network[InlineBinding::EncodingSlices]),
        im.orPlaceholder(w.network[InlineBinding::GridLevels]),
        im.orPlaceholder(w.network[InlineBinding::EncodingParamsFp16]),
        im.orPlaceholder(w.network[InlineBinding::MlpLayers]),
        im.orPlaceholder(w.network[InlineBinding::MlpFp16]),
        im.orPlaceholder(w.network[InlineBinding::CoopLayers]),
        im.orPlaceholder(w.network[InlineBinding::CoopWeights]),
        im.orPlaceholder(w.network[InlineBinding::CoopBiases]),
        outRadBuf};

    InlineEvalPC pc{};
    pc.space = im.space;
    pc.sampleCount = sampleCount;

    // The network buffers may have just been written by recordTrain in this command buffer.
    im.ctx.barrierComputeToCompute(cmd);
    ComputeKernel& k = coopVec ? im.kInlineCoopVec : im.kInlineFp16;
    CYNRC_TRY(im.bind(k, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
    k.dispatchLinear(cmd, (static_cast<uint64_t>(sampleCount) + 63u) / 64u);
    return Status::success();
}

// ===========================================================================
// 5. Mode 3 — Raster GI (Full / Half / Quarter + Edge-Aware Bilateral Upsample)
// ===========================================================================
Status VkNrcSession::recordRasterGi(VkCommandBuffer cmd,
                                    const RasterGiInputs& gbuf,
                                    cynnl::vk::BufferSlice indirectGiOut,
                                    bool useEma,
                                    cynnl::vk::VkTimestampProfiler* profiler,
                                    uint32_t tsBaseIdx) {
    auto& im = *impl_;
    CYNRC_TRY(im.requireMode(kNrcModeRasterGi, "recordRasterGi", "kNrcModeRasterGi"));
    if (gbuf.width == 0u || gbuf.height == 0u) {
        return Status::success();
    }
    const uint32_t div = std::max<uint32_t>(1u, static_cast<uint32_t>(gbuf.resolution));
    const uint32_t lowW = (gbuf.width + div - 1u) / div;
    const uint32_t lowH = (gbuf.height + div - 1u) / div;
    if (static_cast<uint64_t>(lowW) * lowH > im.maxRasterPixels) {
        return Status::error(StatusCode::InvalidArgument,
                             "CyNRC: recordRasterGi: G-buffer query resolution exceeds maxRasterWidth * maxRasterHeight");
    }
    const uint32_t lowPixels = lowW * lowH;
    im.writeTs(profiler, cmd, tsBaseIdx + 0u);

    // Reset the compaction counter (after any earlier use of it in this command buffer).
    im.ctx.barrierAllComputeTransfer(cmd);
    im.ctx.table().vkCmdFillBuffer(cmd, im.rasterCountBuf.handle(), 0u, 16u, 0u);
    im.ctx.barrierTransferToCompute(cmd);

    // Pass A: RasterGiQuery (pack the valid G-buffer pixels at Full/Half/Quarter resolution, compacted)
    {
        const std::array<BufferSlice, 7> bufs = {gbuf.gbufferPosRough, gbuf.gbufferNormalValid,
                                                 gbuf.gbufferDiffuseDepth, gbuf.gbufferSpecular, im.rasterInBuf.slice(),
                                                 im.rasterSlotBuf.slice(), im.rasterCountBuf.slice()};
        RasterGiQueryPC pc{};
        pc.space = im.space;
        gbuf.cameraPos.storeTo(pc.cameraPos);
        pc.fullWidth = gbuf.width;
        pc.fullHeight = gbuf.height;
        pc.lowWidth = lowW;
        pc.lowHeight = lowH;
        pc.resDivisor = div;
        CYNRC_TRY(im.bind(im.kRasterGiQuery, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
        im.kRasterGiQuery.dispatch(cmd, (lowW + 7u) / 8u, (lowH + 7u) / 8u, 1u);
    }
    im.writeTs(profiler, cmd, tsBaseIdx + 1u);

    // Pass B: CyNNL fused inference on the valid pixels only (indirect count; its entry barrier makes
    // Pass A visible). lowPixels <= maxRasterPixels <= maxInferBatchSize, so nothing is capped.
    CYNRC_TRY(im.network.recordInferIndirect(cmd, im.rasterInBuf.slice(), im.rasterPredBuf.slice(),
                                             im.rasterCountBuf.slice(), lowPixels, useEma, 0u));
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 2u);

    // Pass C: RasterGiUpsample (full-res remodulation, or bilateral upsample + remodulation)
    {
        const std::array<BufferSlice, 6> bufs = {gbuf.gbufferNormalValid, gbuf.gbufferDiffuseDepth,
                                                 gbuf.gbufferSpecular, im.rasterPredBuf.slice(), indirectGiOut,
                                                 im.rasterSlotBuf.slice()};
        RasterGiUpsamplePC pc{};
        pc.space = im.space;
        pc.fullWidth = gbuf.width;
        pc.fullHeight = gbuf.height;
        pc.lowWidth = lowW;
        pc.lowHeight = lowH;
        pc.resDivisor = div;
        pc.bilateralDepthSigma = gbuf.bilateralDepthSigma;
        pc.bilateralNormalPow = gbuf.bilateralNormalPower;
        CYNRC_TRY(im.bind(im.kRasterGiUpsample, cmd, bufs, &pc, sizeof(pc), BindingHint::Transient));
        im.kRasterGiUpsample.dispatch(cmd, (gbuf.width + 7u) / 8u, (gbuf.height + 7u) / 8u, 1u);
    }
    im.ctx.barrierComputeToCompute(cmd);
    im.writeTs(profiler, cmd, tsBaseIdx + 3u);
    return Status::success();
}

// ===========================================================================
// 6. Transfers, reset & inspection
// ===========================================================================
uint64_t VkNrcSession::uploadStagingBytes() const noexcept { return impl_->network.uploadStagingBytes(); }
uint64_t VkNrcSession::downloadStagingBytes() const noexcept { return impl_->network.downloadStagingBytes(); }

Status VkNrcSession::recordUploadFromCpu(VkCommandBuffer cmd, const CpuNrcSession& cpu,
                                         const cynnl::vk::StagingRange& staging) {
    CYNRC_TRY(impl_->network.recordUploadFromCpu(cmd, cpu.network(), staging));
    impl_->space = cpu.spaceParams();
    impl_->frameIndex = cpu.frameIndex();
    impl_->reaction = cpu.sceneReaction();
    return Status::success();
}

Status VkNrcSession::recordDownloadToCpu(VkCommandBuffer cmd, cynnl::vk::BufferSlice staging) const {
    return impl_->network.recordDownloadToCpu(cmd, staging);
}

Status VkNrcSession::applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNrcSession& cpu) const {
    return impl_->network.applyDownloadToCpu(stagingData, bytes, cpu.network());
}

Status VkNrcSession::recordResetCache(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging, uint64_t newSeed) {
    const uint64_t seed = (newSeed != 0ull) ? newSeed : impl_->cfg.seed;
    // Same weights as CpuNrcSession::create / resetCache with this seed (outputLayerInitScale included).
    CYNRC_TRY(impl_->network.recordReinitialize(cmd, staging, seed));
    impl_->cfg.seed = seed;
    impl_->frameIndex = 0ull;
    impl_->reaction = NrcSceneReaction{};
    return Status::success();
}

Status VkNrcSession::recordTrainStateReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const {
    return impl_->network.recordTrainStateReadback(cmd, dst, 0u);
}

Status VkNrcSession::recordLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const {
    return impl_->network.recordLossReadback(cmd, dst, 0u);
}

Status VkNrcSession::uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNrcSession& cpu) {
    CYNRC_TRY(impl_->network.uploadFromCpu(queue, pool, cpu.network()));
    impl_->space = cpu.spaceParams();
    impl_->frameIndex = cpu.frameIndex();
    impl_->reaction = cpu.sceneReaction();
    return Status::success();
}

Status VkNrcSession::downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNrcSession& cpu) const {
    return impl_->network.downloadToCpu(queue, pool, cpu.network());
}

Status VkNrcSession::resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed) {
    const uint64_t seed = (newSeed != 0ull) ? newSeed : impl_->cfg.seed;
    CYNRC_TRY(impl_->network.reinitialize(queue, pool, seed));
    impl_->cfg.seed = seed;
    impl_->frameIndex = 0ull;
    impl_->reaction = NrcSceneReaction{};
    return Status::success();
}

Result<float> VkNrcSession::readLastLoss(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readLastLoss(queue, pool);
}

Result<uint64_t> VkNrcSession::readTotalTrainSteps(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readStepCount(queue, pool, 0u);
}

Result<cynnl::vk::VkNetwork::TrainState> VkNrcSession::readTrainState(VkQueue queue, VkCommandPool pool) const {
    return impl_->network.readTrainState(queue, pool, 0u);
}

Status VkNrcSession::notifySceneChange(float intensity, uint32_t frames) {
    return addSceneChange(impl_->reaction, intensity, frames);
}
const NrcSceneReaction& VkNrcSession::sceneReaction() const noexcept { return impl_->reaction; }

void VkNrcSession::setWeightsFrozen(bool frozen) noexcept { impl_->network.setWeightsFrozen(frozen); }
bool VkNrcSession::weightsFrozen() const noexcept { return impl_->network.weightsFrozen(); }

Result<NrcDeviceData> VkNrcSession::deviceData(bool useEma) const { return impl_->makeDeviceData(useEma); }
VkDeviceAddress VkNrcSession::deviceDataAddress() const noexcept { return impl_->deviceDataBuf.deviceAddress(); }
cynnl::vk::BufferSlice VkNrcSession::deviceDataBuffer() const noexcept {
    return impl_->deviceDataBuf.valid() ? impl_->deviceDataBuf.slice(0u, sizeof(NrcDeviceData)) : cynnl::vk::BufferSlice{};
}
bool VkNrcSession::deviceAddressBuffersEnabled() const noexcept { return impl_->deviceAddresses; }

Status VkNrcSession::setSpaceParams(const NrcSpaceParams& params) {
    CYNRC_TRY(validateSpaceParams(params));
    impl_->space = params;
    return Status::success();
}

const cynnl::vk::VkNetwork& VkNrcSession::network() const noexcept { return impl_->network; }
const NrcConfig& VkNrcSession::config() const noexcept { return impl_->cfg; }
const NrcSpaceParams& VkNrcSession::spaceParams() const noexcept { return impl_->space; }
uint32_t VkNrcSession::modes() const noexcept { return impl_->modes; }
uint64_t VkNrcSession::frameIndex() const noexcept { return impl_->frameIndex; }
bool VkNrcSession::supportsInlineCoopVec() const noexcept { return impl_->supportsInlineCoopVec; }
cynnl::ExecutionBackend VkNrcSession::activeInferBackend() const noexcept { return impl_->network.activeInferBackend(); }
cynnl::ExecutionBackend VkNrcSession::activeTrainBackend() const noexcept { return impl_->network.activeTrainBackend(); }
uint64_t VkNrcSession::allocatedDeviceMemoryBytes() const noexcept {
    return impl_->ownDeviceBytes + impl_->network.allocatedDeviceMemoryBytes();
}

} // namespace cynrc::vk
