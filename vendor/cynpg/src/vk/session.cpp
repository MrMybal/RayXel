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
struct QueryPC {
    uint32_t capacity, indirect, inputDim, outputDim, lobeCount, training;
    float kmax;
    uint32_t pad;
    Vec3 lower;
    float pad1;
    Vec3 upper;
    float pad2;
};
struct KlPC {
    uint32_t capacity, outputDim, lobeCount, pad0;
    float clip, maxWeight, kmax, epsilon;
};
static_assert(sizeof(QueryPC) == 64 && sizeof(KlPC) == 32);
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
    ComputePass prepare, unpack, kl;
    GpuBuffer queryFeatures, predictions, trainFeatures, gradients, countQuery, countTrain, dummy;
    GpuBuffer guides; // InlineGuide EMA at 0, master at 256 (deviceAddressBuffers only)
    InlineEvalDescBuffer descEma, descMaster;
    uint32_t framesInFlight = 0;
    bool initialized = false;
    Status upload(VkCommandBuffer cmd, const CpuNetwork& cpu, const StagingRange& staging) {
        if (!cmd)
            return invalid("upload requires a command buffer");
        if (auto s = net.recordUploadFromCpu(cmd, cpu, staging); !s)
            return s;
        // The host's passes reading the network (inline) follow in the same queue: make the upload
        // (transfers and CyNNL's derivation passes) visible to compute.
        ctx.barrierAllComputeTransfer(cmd);
        initialized = true;
        return {};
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
    Status query(VkCommandBuffer cmd, BufferSlice in, BufferSlice out, BufferSlice count,
                 uint32_t n, bool indirect) {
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
        const std::array<BufferSlice, 6> b{in,
                                           queryFeatures.slice(),
                                           indirect ? count : dummy.slice(),
                                           countQuery.slice(),
                                           predictions.slice(),
                                           out};
        ctx.barrierComputeToCompute(cmd);
        if (auto s = prepare.record(cmd, b, &p, groups64(n)); !s)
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
        if (auto s = unpack.record(cmd, b, &p, groups64(n)); !s)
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
        const std::array<BufferSlice, 6> b{samples,
                                           trainFeatures.slice(),
                                           indirect ? count : dummy.slice(),
                                           countTrain.slice(),
                                           dummy.slice(),
                                           dummy.slice()};
        ctx.barrierComputeToCompute(cmd);
        if (auto s = prepare.record(cmd, b, &p, groups64(n)); !s)
            return s;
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
                0,
                config.gradientClip,
                config.maxTrainingWeight,
                config.kappaMax,
                1e-12f};
        const std::array<BufferSlice, 4> kb{net.trainOutputsBuffer(), samples, gradients.slice(),
                                            countTrain.slice()};
        if (auto s = kl.record(cmd, kb, &kp, groups64(n)); !s)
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
    if (uint64_t(c.maxInferBatchSize) * c.lobeCount() * sizeof(VmfLobe) > range ||
        uint64_t(c.maxInferBatchSize) * c.outputDim() * 4 > range ||
        uint64_t(c.maxInferBatchSize) * sizeof(GuideQuery) > range)
        return invalid("batch capacity exceeds maxStorageBufferRange; split queries into smaller "
                       "batches");
    auto p = std::make_unique<Impl>();
    p->ctx = ctx;
    p->config = c;
    p->framesInFlight = info.maxFramesInFlight;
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
    if (auto s = pass(p->prepare, "cynpg_prepare_queries", 6, sizeof(QueryPC)); !s)
        return s;
    if (auto s = pass(p->unpack, "cynpg_unpack_lobes", 6, sizeof(QueryPC)); !s)
        return s;
    if (auto s = pass(p->kl, "cynpg_kl_gradients", 4, sizeof(KlPC)); !s)
        return s;
    auto alloc = [&](GpuBuffer& b, uint64_t bytes) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 64),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r)
            return r.status();
        b = std::move(r).value();
        return {};
    };
    if (auto s = alloc(p->queryFeatures, uint64_t(c.maxInferBatchSize) * p->net.inputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->predictions, uint64_t(c.maxInferBatchSize) * c.outputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->trainFeatures, uint64_t(c.maxTrainBatchSize) * p->net.inputDim() * 4); !s)
        return s;
    if (auto s = alloc(p->gradients, uint64_t(c.maxTrainBatchSize) * c.outputDim() * 4); !s)
        return s;
    for (auto* b : {&p->countQuery, &p->countTrain, &p->dummy})
        if (auto s = alloc(*b, 64); !s)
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
    for (auto* p : {&impl_->prepare, &impl_->unpack, &impl_->kl})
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
