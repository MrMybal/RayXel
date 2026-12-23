// SPDX-License-Identifier: MIT
#include "pass.hpp"
#include <cynnl/core/host_allocator.hpp>
#include <cynpg/vk/session.hpp>

namespace cynpg::vk {
using namespace cynnl;
using namespace cynnl::vk;
using detail::ComputePass;
namespace {
Status invalid(const char* s) {
    return Status::error(StatusCode::InvalidArgument, s);
}
struct DispatchPC {
    uint32_t capacity, maxGroupsX, pad0, pad1;
};
struct QueryPC {
    uint32_t count, indirect, inputDim, outputDim, lobeCount, training;
    float kmax;
    uint32_t pad;
    Vec3 lower;
    float pad1;
    Vec3 upper;
    float pad2;
};
struct KlPC {
    uint32_t capacity, outputDim, lobeCount, normalizeWeights;
    float clip, maxWeight, kmax, epsilon;
};
struct WeightPC {
    uint32_t count, indirect;
    float decay;
    uint32_t pad;
};
static_assert(sizeof(DispatchPC) == 16 && sizeof(QueryPC) == 64 && sizeof(KlPC) == 32 &&
              sizeof(WeightPC) == 16);
// Layout of countQuery / countTrain (indirect_dispatch.slang): the active rows, then the
// VkDispatchIndirectCommand of the 64-thread passes over them.
constexpr VkDeviceSize kDispatchOffset = 16;
uint64_t groups64(uint32_t n) {
    return (uint64_t(n) + 63) / 64;
}
} // namespace
// Host-allocator memory (cynnl::setHostAllocator); Vulkan objects go through CyNNL, hence through
// the context's ExternalVkContext::allocationCallbacks.
struct VkNpgSession::Impl : HostAllocated {
    VkContext ctx;
    NpgConfig config;
    VkNetwork net;
    ComputePass dispatch, prepare, unpack, weightSums, weightMean, kl;
    GpuBuffer queryFeatures, predictions, trainFeatures, gradients, countQuery, countTrain, dummy;
    GpuBuffer partialSums, meanState; // weights.slang (normalizeTrainingWeight only)
    GpuBuffer guides; // InlineGuide EMA at 0, master at 256 (deviceAddressBuffers only)
    InlineEvalDescBuffer descEma, descMaster;
    uint32_t framesInFlight = 0;
    bool batchedQueries = true; // false: no queryFeatures, predictions, countQuery nor unpack
    bool initialized = false;
    Status upload(VkCommandBuffer cmd, const CpuNetwork& cpu, const StagingRange& staging) {
        if (!cmd)
            return invalid("upload requires a command buffer");
        if (auto s = net.recordUploadFromCpu(cmd, cpu, staging); !s)
            return s;
        clearWeightMean(cmd);
        // The host's passes reading the network (inline) follow in the same queue: make the upload
        // (transfers and CyNNL's derivation passes) visible to compute.
        ctx.barrierAllComputeTransfer(cmd);
        initialized = true;
        return {};
    }
    // The running mean of the training weights starts again with the network it was measured for.
    void clearWeightMean(VkCommandBuffer cmd) const {
        if (!config.normalizeTrainingWeight)
            return;
        ctx.barrierAllComputeTransfer(cmd);
        ctx.table().vkCmdFillBuffer(cmd, meanState.handle(), 0, VK_WHOLE_SIZE, 0);
    }
    Status reset(VkCommandBuffer cmd, const StagingRange& staging, uint64_t seed) {
        NpgConfig c = config;
        c.seed = seed;
        auto cpu = makeInitialNetwork(c);
        if (!cpu)
            return cpu.status();
        return upload(cmd, cpu.value(), staging);
    }
    Status check(BufferSlice b, uint64_t bytes) const {
        const auto& l = ctx.limits();
        if (!b.valid() || b.size < bytes || b.offset % l.minStorageBufferOffsetAlignment ||
            b.size > l.maxStorageBufferRange)
            return invalid("invalid storage BufferSlice: size, alignment or device range limit");
        return {};
    }
    Status ready(VkCommandBuffer cmd) const {
        if (!initialized || !cmd)
            return invalid("initialize the session and provide a command buffer before recording");
        return {};
    }
    QueryPC pc(uint32_t n, bool indirect, bool train) const {
        return {n,
                uint32_t(indirect),
                net.inputDim(),
                net.outputDim(),
                config.lobeCount(),
                uint32_t(train),
                config.kappaMax,
                0,
                config.bounds.lower,
                0,
                config.bounds.upper,
                0};
    }
    // GPU count: writes the active rows and the dispatch command of `state` (countQuery or
    // countTrain), visible to every later pass. One thread, whatever the capacity.
    Status buildDispatch(VkCommandBuffer cmd, BufferSlice count, const GpuBuffer& state,
                         uint32_t capacity) {
        const DispatchPC p{capacity, effectiveMaxGroupCountX(ctx.limits()), 0, 0};
        const std::array<BufferSlice, 2> b{count, state.slice()};
        if (auto s = dispatch.record(cmd, b, &p, 1); !s)
            return s;
        ctx.barrierComputeToIndirectAndCompute(cmd);
        return {};
    }
    // One of CyNPG's 64-thread passes over the active rows: exactly the GPU count's groups after
    // buildDispatch (indirect), n rows otherwise.
    Status rows(ComputePass& pass, VkCommandBuffer cmd, std::span<const BufferSlice> buffers,
                const void* push, const GpuBuffer& state, uint32_t n, bool indirect) {
        return indirect ? pass.recordIndirect(
                              ctx, cmd, buffers, push,
                              state.slice(kDispatchOffset, sizeof(VkDispatchIndirectCommand)))
                        : pass.record(cmd, buffers, push, groups64(n));
    }
    Status query(VkCommandBuffer cmd, BufferSlice in, BufferSlice out, BufferSlice count,
                 uint32_t n, bool indirect) {
        if (!batchedQueries)
            return invalid("the session was created without batched queries "
                           "(VkNpgCreateInfo::batchedQueries)");
        if (auto s = ready(cmd); !s)
            return s;
        if (n > config.maxInferBatchSize)
            return invalid("query capacity exceeded");
        if (!n)
            return {};
        if (auto s = check(in, uint64_t(n) * sizeof(GuideQuery)); !s)
            return s;
        if (auto s = check(out, uint64_t(n) * config.lobeCount() * sizeof(VmfLobe)); !s)
            return s;
        if (indirect) {
            if (auto s = check(count, 4); !s)
                return s;
        }
        // Validate CyNNL's part before recording anything, so a failure records nothing.
        if (auto s = net.validateInfer(queryFeatures.slice(), predictions.slice(), n); !s)
            return s;
        auto p = pc(n, indirect, false);
        const std::array<BufferSlice, 5> b{in, queryFeatures.slice(), countQuery.slice(),
                                           predictions.slice(), out};
        ctx.barrierComputeToCompute(cmd);
        if (indirect)
            if (auto s = buildDispatch(cmd, count, countQuery, n); !s)
                return s;
        if (auto s = rows(prepare, cmd, b, &p, countQuery, n, indirect); !s)
            return s;
        // record* start with their own entry barrier (CyNNL 0.3+): no host barrier needed here.
        if (auto s =
                indirect
                    ? net.recordInferIndirect(cmd, queryFeatures.slice(), predictions.slice(),
                                              countQuery.slice(), n, true)
                    : net.recordInfer(cmd, queryFeatures.slice(), predictions.slice(), n, true);
            !s)
            return s;
        ctx.barrierComputeToCompute(cmd);
        if (auto s = rows(unpack, cmd, b, &p, countQuery, n, indirect); !s)
            return s;
        ctx.barrierComputeToCompute(cmd);
        return {};
    }
    Status train(VkCommandBuffer cmd, BufferSlice samples, BufferSlice count, uint32_t n,
                 bool indirect) {
        if (auto s = ready(cmd); !s)
            return s;
        if (n > config.maxTrainBatchSize)
            return invalid("training capacity exceeded");
        if (!n)
            return {};
        if (auto s = check(samples, uint64_t(n) * sizeof(TrainingSample)); !s)
            return s;
        if (indirect) {
            if (auto s = check(count, 4); !s)
                return s;
        }
        if (auto s = net.validateTrainStep(trainFeatures.slice(), gradients.slice(), n); !s)
            return s;
        if (net.weightsFrozen())
            return {}; // nothing recorded: weights, EMA, moments and train state stay as they are
        auto p = pc(n, indirect, true);
        const std::array<BufferSlice, 5> b{samples, trainFeatures.slice(), countTrain.slice(),
                                           dummy.slice(), dummy.slice()};
        ctx.barrierComputeToCompute(cmd);
        if (indirect)
            if (auto s = buildDispatch(cmd, count, countTrain, n); !s)
                return s;
        if (auto s = rows(prepare, cmd, b, &p, countTrain, n, indirect); !s)
            return s;
        if (config.normalizeTrainingWeight) {
            const WeightPC wp{n, uint32_t(indirect), config.trainingWeightDecay, 0};
            const std::array<BufferSlice, 4> wb{samples, countTrain.slice(), partialSums.slice(),
                                                meanState.slice()};
            if (auto s = rows(weightSums, cmd, wb, &wp, countTrain, n, indirect); !s)
                return s;
            ctx.barrierComputeToCompute(cmd);
            if (auto s = weightMean.record(cmd, wb, &wp, 1); !s)
                return s;
        }
        // Split training (CyNNL 0.3+): forward in training precision -> KL dL/dOutput -> backward,
        // Adam and EMA. The GPU count drives every pass; a count of 0 skips the optimizer step.
        if (auto s = net.recordTrainForwardIndirect(cmd, trainFeatures.slice(), BufferSlice{},
                                                    countTrain.slice(), n);
            !s)
            return s;
        ctx.barrierComputeToCompute(cmd);
        KlPC kp{n,
                net.outputDim(),
                config.lobeCount(),
                uint32_t(config.normalizeTrainingWeight),
                config.gradientClip,
                config.maxTrainingWeight,
                config.kappaMax,
                1e-12f};
        const std::array<BufferSlice, 5> kb{
            net.trainOutputsBuffer(), samples, gradients.slice(), countTrain.slice(),
            config.normalizeTrainingWeight ? meanState.slice() : dummy.slice()};
        if (auto s = rows(kl, cmd, kb, &kp, countTrain, n, indirect); !s)
            return s;
        // The KL pass already applies the batch mean (1/count): gradScale = 1.
        if (auto s = net.recordTrainBackwardIndirect(cmd, trainFeatures.slice(), gradients.slice(),
                                                     countTrain.slice(), n, 0, 1.0f);
            !s)
            return s;
        ctx.barrierComputeToCompute(cmd);
        return {};
    }
};
VkNpgSession::VkNpgSession() = default;
VkNpgSession::~VkNpgSession() = default;
VkNpgSession::VkNpgSession(VkNpgSession&&) noexcept = default;
VkNpgSession& VkNpgSession::operator=(VkNpgSession&&) noexcept = default;
Result<VkNpgSession> VkNpgSession::create(const VkContext& ctx, const VkNpgCreateInfo& info) {
    if (auto s = validateConfig(info.config); !s)
        return s;
    if (!ctx.valid())
        return invalid("invalid VkContext");
    const auto& c = info.config;
    const auto& limits = ctx.limits();
    const uint64_t range = limits.maxStorageBufferRange;
    if (info.batchedQueries &&
        (uint64_t(c.maxInferBatchSize) * c.lobeCount() * sizeof(VmfLobe) > range ||
         uint64_t(c.maxInferBatchSize) * c.outputDim() * 4 > range ||
         uint64_t(c.maxInferBatchSize) * sizeof(GuideQuery) > range))
        return invalid("batch capacity exceeds maxStorageBufferRange; split queries into smaller "
                       "batches");
    auto p = std::make_unique<Impl>();
    p->ctx = ctx;
    p->config = c;
    p->framesInFlight = info.maxFramesInFlight;
    p->batchedQueries = info.batchedQueries;
    VkNetworkCreateInfo ni;
    auto nc = makeNetworkConfig(c);
    if (!nc)
        return nc.status();
    ni.config = std::move(nc).value();
    ni.maxInferBatchSize = c.maxInferBatchSize;
    ni.maxTrainBatchSize = c.maxTrainBatchSize;
    ni.enableFusedInference = true;
    ni.inferBackend = info.inferBackend;
    ni.trainBackend = info.trainBackend;
    ni.maxFramesInFlight = info.maxFramesInFlight;
    ni.pipelineCache = info.pipelineCache;
    ni.deviceAddressBuffers = info.deviceAddressBuffers;
    auto nr = VkNetwork::create(ctx, ni);
    if (!nr)
        return nr.status();
    p->net = std::move(nr).value();
    auto pass = [&](ComputePass& out, const char* program, uint32_t bindings,
                    uint32_t bytes) -> Status {
        auto spv = programSpirv(ctx, program, info.shaderSource);
        if (!spv)
            return spv.status();
        auto r = ComputePass::create(ctx, spv.value(), findSpirvProgram(program)->entryPoint,
                                     bindings, bytes, info.pipelineCache, info.maxFramesInFlight);
        if (!r)
            return r.status();
        out = std::move(r).value();
        return {};
    };
    if (auto s = pass(p->dispatch, "cynpg_indirect_dispatch", 2, sizeof(DispatchPC)); !s)
        return s;
    if (auto s = pass(p->prepare, "cynpg_prepare_queries", 5, sizeof(QueryPC)); !s)
        return s;
    if (info.batchedQueries)
        if (auto s = pass(p->unpack, "cynpg_unpack_lobes", 5, sizeof(QueryPC)); !s)
            return s;
    if (c.normalizeTrainingWeight) {
        if (auto s = pass(p->weightSums, "cynpg_weight_sums", 4, sizeof(WeightPC)); !s)
            return s;
        if (auto s = pass(p->weightMean, "cynpg_weight_mean", 4, sizeof(WeightPC)); !s)
            return s;
    }
    if (auto s = pass(p->kl, "cynpg_kl_gradients", 5, sizeof(KlPC)); !s)
        return s;
    auto alloc = [&](GpuBuffer& b, uint64_t bytes, VkBufferUsageFlags extra = 0) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 64),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r)
            return r.status();
        b = std::move(r).value();
        return {};
    };
    if (info.batchedQueries) {
        const uint64_t queries = c.maxInferBatchSize;
        if (auto s = alloc(p->queryFeatures, queries * p->net.inputDim() * 4); !s)
            return s;
        if (auto s = alloc(p->predictions, queries * c.outputDim() * 4); !s)
            return s;
        if (auto s = alloc(p->countQuery, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); !s)
            return s;
    }
    if (auto s = alloc(p->trainFeatures, uint64_t(c.maxTrainBatchSize) * p->net.inputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->gradients, uint64_t(c.maxTrainBatchSize) * c.outputDim() * 4); !s)
        return s;
    if (c.normalizeTrainingWeight) {
        if (auto s = alloc(p->partialSums, groups64(c.maxTrainBatchSize) * 4); !s)
            return s;
        if (auto s = alloc(p->meanState, 16); !s)
            return s;
    }
    if (auto s = alloc(p->countTrain, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); !s)
        return s;
    if (auto s = alloc(p->dummy, 64); !s)
        return s;
    auto ema = InlineEvalDescBuffer::create(ctx, p->net, true);
    if (!ema)
        return ema.status();
    p->descEma = std::move(ema).value();
    auto master = InlineEvalDescBuffer::create(ctx, p->net, false);
    if (!master)
        return master.status();
    p->descMaster = std::move(master).value();
    if (info.deviceAddressBuffers) {
        std::array<InlineGuide, 2> guides{};
        for (int set = 0; set < 2; ++set) {
            auto desc = makeInlineEvalDesc(p->net, set == 0);
            if (!desc)
                return desc.status();
            auto addresses = inlineInferAddresses(p->net, set == 0);
            if (!addresses)
                return addresses.status();
            guides[size_t(set)] = {desc.value(),
                                   c.bounds.lower,
                                   c.lobeCount(),
                                   c.bounds.upper,
                                   c.kappaMax,
                                   addresses.value(),
                                   {}};
        }
        auto r = GpuBuffer::create(
            ctx, sizeof(guides),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!r)
            return r.status();
        p->guides = std::move(r).value();
        // Host write before any submission reads it: no queue work involved.
        if (auto s = p->guides.uploadHost(guides.data(), sizeof(guides)); !s)
            return s;
    }
    VkNpgSession session;
    session.impl_ = std::move(p);
    return session;
}
Status VkNpgSession::initialize(VkQueue q, VkCommandPool pool) {
    if (!impl_)
        return invalid("empty session");
    if (!q || !pool)
        return invalid("initialize requires a queue and command pool");
    if (impl_->initialized)
        return invalid("session is already initialized");
    auto cpu = makeInitialNetwork(impl_->config);
    if (!cpu)
        return cpu.status();
    if (auto s = impl_->net.uploadFromCpu(q, pool, cpu.value()); !s)
        return s;
    if (auto s = submitOneShot(impl_->ctx, q, pool,
                               [&](VkCommandBuffer cmd) {
                                   impl_->clearWeightMean(cmd);
                                   impl_->ctx.barrierTransferToCompute(cmd);
                               });
        !s)
        return s;
    impl_->initialized = true;
    return {};
}
uint64_t VkNpgSession::uploadStagingBytes() const noexcept {
    return impl_ ? impl_->net.uploadStagingBytes() : 0;
}
Status VkNpgSession::recordInitialize(VkCommandBuffer cmd, const StagingRange& staging) {
    if (!impl_)
        return invalid("empty session");
    return impl_->reset(cmd, staging, impl_->config.seed);
}
Status VkNpgSession::recordReset(VkCommandBuffer cmd, const StagingRange& staging, uint64_t seed) {
    if (!impl_)
        return invalid("empty session");
    return impl_->reset(cmd, staging, seed);
}
Status VkNpgSession::recordUploadFromCpu(VkCommandBuffer cmd, const CpuNetwork& cpu,
                                         const StagingRange& staging) {
    if (!impl_)
        return invalid("empty session");
    return impl_->upload(cmd, cpu, staging);
}
uint64_t VkNpgSession::downloadStagingBytes() const noexcept {
    return impl_ ? impl_->net.downloadStagingBytes() : 0;
}
Status VkNpgSession::recordDownloadToCpu(VkCommandBuffer cmd, BufferSlice staging) const {
    if (!impl_)
        return invalid("empty session");
    if (auto s = impl_->ready(cmd); !s)
        return s;
    return impl_->net.recordDownloadToCpu(cmd, staging);
}
Status VkNpgSession::applyDownloadToCpu(const void* data, uint64_t bytes, CpuNetwork& cpu) const {
    if (!impl_)
        return invalid("empty session");
    return impl_->net.applyDownloadToCpu(data, bytes, cpu);
}
Status VkNpgSession::recordTrainStateReadback(VkCommandBuffer cmd, BufferSlice dst) const {
    if (!impl_)
        return invalid("empty session");
    if (auto s = impl_->ready(cmd); !s)
        return s;
    return impl_->net.recordTrainStateReadback(cmd, dst, 0);
}
Result<VkNetwork::TrainState> VkNpgSession::decodeTrainState(const void* data, uint64_t bytes) {
    return VkNetwork::decodeTrainState(data, bytes);
}
void VkNpgSession::setWeightsFrozen(bool frozen) noexcept {
    if (impl_)
        impl_->net.setWeightsFrozen(frozen);
}
bool VkNpgSession::weightsFrozen() const noexcept {
    return impl_ && impl_->net.weightsFrozen();
}
Status VkNpgSession::recordQueryGuide(VkCommandBuffer cmd, BufferSlice q, BufferSlice l,
                                      uint32_t n) {
    if (!impl_)
        return invalid("empty session");
    return impl_->query(cmd, q, l, {}, n, false);
}
Status VkNpgSession::recordQueryGuideIndirect(VkCommandBuffer cmd, BufferSlice q, BufferSlice l,
                                              BufferSlice count, uint32_t max) {
    if (!impl_)
        return invalid("empty session");
    return impl_->query(cmd, q, l, count, max ? max : impl_->config.maxInferBatchSize, true);
}
Status VkNpgSession::recordTrainStep(VkCommandBuffer cmd, BufferSlice samples, uint32_t n) {
    if (!impl_)
        return invalid("empty session");
    return impl_->train(cmd, samples, {}, n, false);
}
Status VkNpgSession::recordTrainStep(VkCommandBuffer cmd, BufferSlice samples, BufferSlice count,
                                     uint32_t max) {
    if (!impl_)
        return invalid("empty session");
    return impl_->train(cmd, samples, count, max ? max : impl_->config.maxTrainBatchSize, true);
}
void VkNpgSession::beginFrame(uint32_t slot) noexcept {
    if (!impl_ || !impl_->framesInFlight)
        return;
    impl_->net.beginFrame(slot);
    for (auto* p : {&impl_->dispatch, &impl_->prepare, &impl_->unpack, &impl_->weightSums,
                    &impl_->weightMean, &impl_->kl})
        p->beginFrame(slot);
}
InlineBindings VkNpgSession::inlineBindings(bool ema) const {
    if (!impl_)
        return {};
    const auto all = inlineInferBindings(impl_->net, ema);
    const auto at = [&](InlineBinding b) {
        const BufferSlice s = all.slices[size_t(b)];
        return s.valid() ? s : impl_->dummy.slice();
    };
    const auto desc = (ema ? impl_->descEma : impl_->descMaster).slice();
    InlineBindings out;
    out.desc = desc;
    out.slices = at(InlineBinding::EncodingSlices);
    out.gridLevels = at(InlineBinding::GridLevels);
    out.encodingHalf = at(InlineBinding::EncodingParamsFp16);
    out.layers = at(InlineBinding::MlpLayers);
    out.weightsHalf = at(InlineBinding::MlpFp16);
    out.coopLayers = at(InlineBinding::CoopLayers);
    out.coopWeights = at(InlineBinding::CoopWeights);
    out.coopBiases = at(InlineBinding::CoopBiases);
    out.lobeCount = impl_->config.lobeCount();
    out.kappaMax = impl_->config.kappaMax;
    out.bounds = impl_->config.bounds;
    auto d = makeInlineEvalDesc(impl_->net, ema);
    out.coopVecReady = d && (d.value().flags & kInlineFlagCoopVecReady) != 0;
    return out;
}
Result<InlineGuide> VkNpgSession::inlineGuide(bool ema) const {
    if (!impl_)
        return invalid("empty session");
    auto desc = makeInlineEvalDesc(impl_->net, ema);
    if (!desc)
        return desc.status();
    auto addresses = inlineInferAddresses(impl_->net, ema);
    if (!addresses)
        return addresses.status();
    const auto& c = impl_->config;
    return InlineGuide{desc.value(),
                       c.bounds.lower,
                       c.lobeCount(),
                       c.bounds.upper,
                       c.kappaMax,
                       addresses.value(),
                       {}};
}
VkDeviceAddress VkNpgSession::inlineGuideAddress(bool ema) const noexcept {
    if (!impl_ || !impl_->guides.deviceAddress())
        return 0;
    return impl_->guides.deviceAddress() + (ema ? 0 : sizeof(InlineGuide));
}
const VkNetwork& VkNpgSession::network() const {
    static const VkNetwork empty;
    return impl_ ? impl_->net : empty;
}
const NpgConfig& VkNpgSession::config() const {
    static const NpgConfig defaults{};
    return impl_ ? impl_->config : defaults;
}
BufferSlice VkNpgSession::outputGradientsBuffer() const {
    return impl_ ? impl_->gradients.slice() : BufferSlice{};
}
BufferSlice VkNpgSession::weightMeanBuffer() const {
    return impl_ && impl_->meanState.valid() ? impl_->meanState.slice(0, 16) : BufferSlice{};
}
BufferSlice VkNpgSession::trainOutputsBuffer() const {
    return impl_ ? impl_->net.trainOutputsBuffer() : BufferSlice{};
}
Result<uint64_t> VkNpgSession::readStepCount(VkQueue q, VkCommandPool pool) const {
    if (!impl_)
        return invalid("empty session");
    return impl_->net.readStepCount(q, pool, 0);
}
Status VkNpgSession::downloadToCpu(VkQueue q, VkCommandPool pool, CpuNetwork& cpu) const {
    if (!impl_)
        return invalid("empty session");
    return impl_->net.downloadToCpu(q, pool, cpu);
}
} // namespace cynpg::vk
