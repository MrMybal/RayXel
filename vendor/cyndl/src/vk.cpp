// SPDX-License-Identifier: MIT
#include "checked.hpp"
#include <cynnl/vk/compute_kernel.hpp>
#include <fstream>

namespace cyndl {
using namespace detail;
namespace {
#ifdef CYNDL_EMBEDDED
#include "cyndl_spv.hpp"
#endif
struct Params {
    Bounds bounds;
    LightCond light;
    uint width, height, scale = 1, dim;
    uint count, frame = 0, spp = 1, bounces = 8;
    uint contract, split = 0, mask = 0, vary = 0;
    float threshold = 0;
    uint firstPixel = 0;
    uint direction = 0;
    float testRoughness = -1.f, cameraX = 0;
    uint referenceSeed = 0;
    void setView(scene::ReflectionView view) {
        view.validate();
        testRoughness = view.roughness;
        cameraX = view.cameraX;
        referenceSeed = view.referenceSeed;
    }
};
static_assert(sizeof(Params) == 128 && offsetof(Params, direction) == 112);
struct Metadata {
    vk::InlineEvalDesc desc;
    vk::InlineInferAddresses addresses;
};
static_assert(sizeof(Metadata) == 216);
void require(bool v, const char* message) {
    if (!v)
        throw std::invalid_argument(message);
}
} // namespace
vk::ComputeKernel detail::cyndlKernel(const vk::VkContext& ctx, const std::filesystem::path& shaderDirectory,
                                      const char* name, uint buffers, uint pcBytes,
                                      std::span<const uint> spec) {
    std::span<const uint> words;
    Vector<uint> disk;
    if (ctx.shaderSource())
        words = ctx.shaderSource()->spirv(name);
#ifdef CYNDL_EMBEDDED
    if (words.empty() && shaderDirectory.empty())
        words = builtin(name);
#endif
    if (words.empty()) {
        auto dir = shaderDirectory.empty() ? std::filesystem::path(CYNDL_BIN_DIR) : shaderDirectory;
        auto path = dir / (std::string(name) + ".spv");
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        auto bytes = in.tellg();
        if (bytes < 20 || bytes > 64 * 1024 * 1024 || bytes % 4)
            throw std::runtime_error("Missing or invalid SPIR-V: " + path.string());
        disk.resize(size_t(bytes) / 4);
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(disk.data()), bytes))
            throw std::runtime_error("SPIR-V read failed");
        words = disk;
    }
    check(vk::validateSpirv(words, name));
    vk::ComputeKernelDesc desc{};
    desc.spirv = words;
    desc.entryPoint = name;
    desc.storageBufferCount = buffers;
    desc.pushConstantBytes = pcBytes;
    desc.specializationConstants = spec;
    return take(vk::ComputeKernel::create(ctx, desc));
}
struct VkNdlSession::Impl {
    vk::VkContext ctx;
    VkOptions opts;
    vk::VkNetwork net;
    vk::DescriptorArena arena;
    vk::GpuBuffer inputs, low, trainX, trainY, meta, dummy, live;
    vk::ComputeKernel pack, compose, prepare, primary, trace, reference, fp16, coop;

    vk::ComputeKernel kernel(const char* name, uint buffers, std::span<const uint> spec = {}) {
        return cyndlKernel(ctx, opts.shaderDirectory, name, buffers, sizeof(Params), spec);
    }
    Impl(const vk::VkContext& context, const VkOptions& o) : ctx(context), opts(o) {
        require(ctx.valid() && o.frameSlots && o.maxInferBatchSize && (!o.training || o.maxTrainBatchSize),
                "Invalid VkOptions");
        vk::VkNetworkCreateInfo info{};
        info.config = networkConfig(o.config);
        info.enableTraining = o.training;
        info.enableFusedInference = true;
        info.maxInferBatchSize = o.maxInferBatchSize;
        info.maxTrainBatchSize = o.maxTrainBatchSize;
        info.inferBackend = o.inferBackend;
        info.trainBackend = o.trainBackend;
        // On the 164e iGPU long conditioned 64-wide runs diverged in CoopMat
        // after ~200 steps. Keep the online path and explicit requests intact.
        const auto& caps = ctx.capabilities();
        if (o.training && o.config.mode == Mode::BakedConditioned && info.config.mlp.hiddenWidth == 64 &&
            caps.vendorId == 0x1002 && caps.deviceId == 0x164e &&
            info.trainBackend == cynnl::ExecutionBackend::Auto)
            info.trainBackend = cynnl::ExecutionBackend::GpuFp16;
        info.maxFramesInFlight = o.frameSlots;
        info.deviceAddressBuffers = o.inlineBda;
        info.imageInference = o.imageInference;
        require(!o.imageInference || o.config.mode == Mode::OnlineLive,
                "19 inputs exceed the CyNNL image path");
        net = take(vk::VkNetwork::create(ctx, info));
        arena = take(vk::DescriptorArena::create(ctx, {o.frameSlots}));
        auto alloc = [&](uint count, uint stride) {
            uint64_t bytes = uint64_t(count) * stride;
            require(bytes <= ctx.limits().maxStorageBufferRange, "Storage range exceeded");
            return buffer(ctx, bytes);
        };
        inputs = alloc(o.maxInferBatchSize, net.inputDim() * 4);
        low = alloc(o.maxInferBatchSize, sizeof(Lobes));
        dummy = alloc(1, 32);
        live = buffer(ctx, 16, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        pack = kernel("PackGbufferInputs", 4);
        compose = kernel("BilateralUpsampleAndCompose", 5);
        if (o.training) {
            trainX = alloc(o.maxTrainBatchSize, net.inputDim() * 4);
            trainY = alloc(o.maxTrainBatchSize, sizeof(Lobes));
            prepare = kernel("PrepareOnlineTrainSamples", 3);
        } else
            net.setWeightsFrozen(true);
        if (o.validationScene) {
            primary = kernel("GenerateGBuffer", 1);
            trace = kernel("TraceSamples", 2);
            reference = kernel("GroundTruth", 2);
        }
        if (o.inlineBda) {
            require(ctx.capabilities().supportsInt64, "Inline BDA needs shaderInt64");
            Metadata m{take(vk::makeInlineEvalDesc(net, o.config.ema)),
                       take(vk::inlineInferAddresses(net, o.config.ema))};
            meta = buffer(ctx, sizeof(m), true);
            check(meta.uploadHost(&m, sizeof(m)));
            const std::array<uint, 2> spec{m.desc.hiddenWidth, m.desc.paddedEncodedDim};
            fp16 = kernel("InlineFp16", 3, spec);
            if (m.desc.flags & vk::kInlineFlagCoopVecReady)
                coop = kernel("InlineCoopVec", 3, spec);
        }
    }
    void validate(BufferSlice b, uint64_t size) const {
        require(b.valid() && b.size >= size && b.size <= ctx.limits().maxStorageBufferRange &&
                    b.offset % ctx.limits().minStorageBufferOffsetAlignment == 0,
                "Invalid storage buffer range");
    }
    Params pc(Extent e, uint n, LightCond light = {}) const {
        Params a{};
        a.bounds = opts.config.bounds;
        a.light = light;
        a.width = e.width;
        a.height = e.height;
        a.dim = net.inputDim();
        a.count = n;
        a.contract = opts.config.contract;
        a.direction = uint(opts.config.direction);
        return a;
    }
    void run(VkCommandBuffer cmd, vk::ComputeKernel& k, Params a,
             std::initializer_list<BufferSlice> bindings, VkBuffer groups = VK_NULL_HANDLE) {
        require(k.valid(), "Kernel not enabled in VkOptions or unsupported on this device");
        uint x = (a.count + 127) / 128;
        require(x <= ctx.limits().maxComputeWorkGroupCount[0], "Too many dispatch groups");
        ctx.barrierAllComputeTransfer(cmd);
        check(k.bind(cmd, {bindings.begin(), bindings.size()}, &a, sizeof(a), &arena));
        if (groups) {
            ctx.barrierComputeToIndirectAndCompute(cmd);
            ctx.table().vkCmdDispatchIndirect(cmd, groups, 4);
        } else
            k.dispatch(cmd, x);
        ctx.barrierComputeToCompute(cmd);
    }
};
VkNdlSession::VkNdlSession(const vk::VkContext& c, const VkOptions& o) : p(std::make_unique<Impl>(c, o)) {}
VkNdlSession::VkNdlSession(const ExternalVkContext& c, const VkOptions& o)
    : VkNdlSession(take(vk::VkContext::create(c)), o) {}
VkNdlSession::~VkNdlSession() = default;
VkNdlSession::VkNdlSession(VkNdlSession&&) noexcept = default;
VkNdlSession& VkNdlSession::operator=(VkNdlSession&&) noexcept = default;
vk::VkNetwork& VkNdlSession::network() {
    return p->net;
}
void VkNdlSession::beginFrame(uint slot) {
    require(slot < p->opts.frameSlots, "Invalid frame slot");
    p->arena.beginFrame(slot);
    p->net.beginFrame(slot);
}
void VkNdlSession::recordUpload(VkCommandBuffer cmd, const CpuNdlSession& model, StagingRange staging) {
    require(p->opts.config == model.config(), "Model and session configuration differ");
    check(p->net.recordUploadFromCpu(cmd, model.network(), staging));
    if (model.weightsFrozen())
        setWeightsFrozen(true);
}
void VkNdlSession::setWeightsFrozen(bool value) {
    p->net.setWeightsFrozen(value);
}
void VkNdlSession::recordTrain(VkCommandBuffer cmd, BufferSlice samples, uint n, uint steps,
                               BufferSlice count) {
    require(p->opts.training && !p->net.weightsFrozen(), "Training disabled");
    require(n && n <= p->opts.maxTrainBatchSize && steps && steps <= 2,
            "Invalid training batch or step count");
    p->validate(samples, uint64_t(n) * sizeof(Sample));
    if (count.buffer)
        p->validate(count, 4);
    auto x = p->trainX.slice(), y = p->trainY.slice();
    p->run(cmd, p->prepare, p->pc({}, n), {samples, x, y});
    for (uint i = 0; i < steps; i++) {
        if (count.valid())
            check(p->net.recordTrainStepIndirect(cmd, x, y, count, n));
        else
            check(p->net.recordTrainStep(cmd, x, y, n));
    }
    p->ctx.barrierComputeToCompute(cmd);
}
void VkNdlSession::recordInferIndirect(VkCommandBuffer cmd, BufferSlice x, BufferSlice y, BufferSlice count,
                                       uint maximum) {
    require(maximum && maximum <= p->opts.maxInferBatchSize, "Invalid inference count");
    p->validate(x, uint64_t(maximum) * network().inputDim() * 4);
    p->validate(y, uint64_t(maximum) * sizeof(Lobes));
    p->validate(count, 4);
    check(p->net.recordInferIndirect(cmd, x, y, count, maximum, p->opts.config.ema));
    p->ctx.barrierComputeToCompute(cmd);
}
void VkNdlSession::recordInferImages(VkCommandBuffer cmd, const vk::ImageInferInfo& info) {
    check(p->net.recordInferImages(cmd, info));
    p->ctx.barrierComputeToCompute(cmd);
}
void VkNdlSession::recordRenderLighting(VkCommandBuffer cmd, const VkRender& r) {
    uint n = reduced(r.size, r.resolution).count(), full = r.size.count();
    require(n <= p->opts.maxInferBatchSize, "Inference capacity exceeded");
    p->validate(r.gbuffer, uint64_t(full) * sizeof(GBuffer));
    p->validate(r.outHdr, uint64_t(full) * sizeof(Pixel));
    auto pc = p->pc(r.size, n, r.light);
    pc.scale = uint(r.resolution);
    pc.split = r.split.valid();
    pc.mask = r.hybridDirectSunMask.valid();
    pc.threshold = r.mirrorRoughnessThreshold;
    if (pc.split)
        p->validate(r.split, uint64_t(full) * sizeof(Lobes));
    if (pc.mask)
        p->validate(r.hybridDirectSunMask, uint64_t(full) * sizeof(SunMask));
    auto stamp = [&](uint i) {
        if (r.profiler)
            r.profiler->writeTimestamp(cmd, r.firstQuery + i);
    };
    auto x = p->inputs.slice(), y = p->low.slice(), live = p->live.slice();
    stamp(0);
    // The packing adds the thin pixels to the points of the reduced image.
    p->ctx.barrierAllComputeTransfer(cmd);
    const std::array<uint, 4> start{n, (n + 127) / 128, 1, 1};
    p->ctx.table().vkCmdUpdateBuffer(cmd, live.buffer, 0, sizeof(start), start.data());
    pc.count = full;
    p->run(cmd, p->pack, pc, {r.gbuffer, x, r.outHdr, live});
    stamp(1);
    const uint most = std::min(full, p->opts.maxInferBatchSize);
    pc.count = most;
    if (r.path != InferPath::Batch)
        p->run(cmd, r.path == InferPath::InlineFp16 ? p->fp16 : p->coop, pc, {x, y, p->meta.slice()},
               live.buffer);
    else if (n == full)
        check(p->net.recordInfer(cmd, x, y, n, p->opts.config.ema));
    else
        check(p->net.recordInferIndirect(cmd, x, y, live, most, p->opts.config.ema));
    stamp(2);
    pc.count = full;
    p->run(cmd, p->compose, pc,
           {r.gbuffer, y, r.outHdr, pc.split ? r.split : p->dummy.slice(),
            pc.mask ? r.hybridDirectSunMask : p->dummy.slice()});
    stamp(3);
}
void VkNdlSession::recordGBuffer(VkCommandBuffer cmd, Extent e, BufferSlice g) {
    recordGBuffer(cmd, e, g, {});
}
uint64_t VkNdlSession::allocatedDeviceBytes() const {
    return p->net.allocatedDeviceMemoryBytes() + p->inputs.size() + p->low.size() + p->trainX.size() +
           p->trainY.size() + p->dummy.size() + p->live.size();
}
void VkNdlSession::recordGBuffer(VkCommandBuffer cmd, Extent e, BufferSlice g, scene::ReflectionView view) {
    p->validate(g, uint64_t(e.count()) * sizeof(GBuffer));
    auto a = p->pc(e, e.count());
    a.setView(view);
    p->run(cmd, p->primary, a, {g});
}
void VkNdlSession::recordTrace(VkCommandBuffer cmd, Extent e, BufferSlice g, BufferSlice samples,
                               const TraceOptions& t) {
    require(t.count && t.spp && t.bounces && t.bounces <= 8, "Invalid path tracing settings");
    p->validate(g, uint64_t(e.count()) * sizeof(GBuffer));
    p->validate(samples, uint64_t(t.count) * sizeof(Sample));
    auto a = p->pc(e, t.count, t.light);
    a.frame = t.frame;
    a.spp = t.spp;
    a.bounces = t.bounces;
    a.vary = t.varyLight;
    a.setView(t.view);
    p->run(cmd, p->trace, a, {g, samples});
}
void VkNdlSession::recordReference(VkCommandBuffer cmd, Extent e, BufferSlice g, BufferSlice hdr, LightCond l,
                                   uint spp, uint bounces) {
    recordReference(cmd, e, g, hdr, l, spp, bounces, 0, 0);
}
void VkNdlSession::recordReference(VkCommandBuffer cmd, Extent e, BufferSlice g, BufferSlice hdr, LightCond l,
                                   uint spp, uint bounces, uint firstRow, uint rowCount) {
    recordReference(cmd, e, g, hdr, l, spp, bounces, firstRow, rowCount, {});
}
void VkNdlSession::recordReference(VkCommandBuffer cmd, Extent e, BufferSlice g, BufferSlice hdr, LightCond l,
                                   uint spp, uint bounces, uint firstRow, uint rowCount,
                                   scene::ReflectionView view) {
    require(spp && bounces && bounces <= 8, "Invalid path tracing settings");
    p->validate(g, uint64_t(e.count()) * sizeof(GBuffer));
    p->validate(hdr, uint64_t(e.count()) * sizeof(Pixel));
    require(firstRow < e.height && rowCount <= e.height - firstRow, "Invalid reference row range");
    auto a = p->pc(e, (rowCount ? rowCount : e.height - firstRow) * e.width, l);
    a.firstPixel = firstRow * e.width;
    a.setView(view);
    a.spp = spp;
    a.bounces = bounces;
    p->run(cmd, p->reference, a, {g, hdr});
}
} // namespace cyndl
