// SPDX-License-Identifier: MIT
#include <cyndl/quality_vk.hpp>
#include "checked.hpp"
#include <cmath>
namespace cyndl {
using namespace detail;
namespace {
struct QParams {
    Bounds bounds;
    uint width, height, scale, count, frame, history, separate, logged, contract, direction, temporal, mixed;
    uint batch = 0, cursor = 0, available = 0, saveCount = 0;
    uint guided = 0, hasGuide = 0;
    uint reconstruct = 0, track = 0, reuse = 0;
    uint screen = 0;
    float pixelSpread = 0.f, radius = 0.f;
};
static_assert(sizeof(QParams) == 120);
constexpr uint cacheSize = 65536;
void need(bool test, const char* why) {
    if (!test)
        throw std::invalid_argument(why);
}
} // namespace
struct VkQualitySession::Impl {
    vk::VkContext ctx;
    QualityConfig cfg;
    uint capacity, trainCapacity;
    vk::VkNetwork nets[2];
    vk::GpuBuffer inputs, trainX, outputs[2], labels[2], prev, next, indices, count;
    vk::GpuBuffer replay, statistics[2];
    bool reconstructed = false, tracked = false, hadGuide = false;
    uint cursor = 0, stored = 0, sequence = 0;
    vk::ComputeKernel select, prepare, gradient, pack, resolve, residual, filter, gather;
    vk::DescriptorArena arena;
    Extent last{};
    bool locked = false;
    Impl(const vk::VkContext& c, const QualityConfig& config, uint n, uint batch,
         const std::filesystem::path& dir)
        : ctx(c), cfg(config), capacity(n), trainCapacity(batch) {
        need(ctx.valid() && n && batch && batch <= (128ull * ctx.limits().maxComputeWorkGroupCount[0]) / 9 &&
                 std::max(n, batch) <= 128ull * ctx.limits().maxComputeWorkGroupCount[0],
             "Invalid quality capacity");
        auto alloc = [&](uint size, uint stride) {
            uint64_t bytes = uint64_t(size) * stride;
            need(bytes <= ctx.limits().maxStorageBufferRange, "Quality storage range exceeded");
            return buffer(ctx, bytes);
        };
        for (uint k = 0; k < cfg.count(); ++k) {
            vk::VkNetworkCreateInfo info{};
            info.config = qualityNetwork(cfg, k);
            info.enableTraining = true;
            info.enableFusedInference = true;
            info.maxInferBatchSize = n;
            info.maxTrainBatchSize = batch;
            info.maxFramesInFlight = 1;
            nets[k] = take(vk::VkNetwork::create(ctx, info));
            outputs[k] = alloc(n, 4 * info.config.mlp.outputDim);
            labels[k] = alloc(batch, 4 * info.config.mlp.outputDim);
        }
        if (!cfg.separate) {
            outputs[1] = alloc(1, 4);
            labels[1] = alloc(1, 4);
        }
        inputs = alloc(n, 60);
        trainX = alloc(batch, 60);
        replay = alloc(cacheSize, 24 * sizeof(float));
        prev = alloc(n, 84);
        next = alloc(n, 84);
        if (cfg.guided) {
            statistics[0] = alloc(n, 24);
            statistics[1] = alloc(n, 24);
        }
        indices = alloc(n, 4);
        count = alloc(1, 4);
        arena = take(vk::DescriptorArena::create(ctx, {1}));
        select = cyndlKernel(ctx, dir, "QualitySelect", 3, sizeof(QParams));
        prepare = cyndlKernel(ctx, dir, "QualityPrepare", 8, sizeof(QParams));
        gradient = cyndlKernel(ctx, dir, "QualityGradient", 3, sizeof(QParams));
        pack = cyndlKernel(ctx, dir, "QualityPack", 4, sizeof(QParams));
        resolve = cyndlKernel(ctx, dir, "QualityResolve", 12, sizeof(QParams));
        if (cfg.guided) {
            filter = cyndlKernel(ctx, dir, "QualityFilter", 7, sizeof(QParams));
            gather = cyndlKernel(ctx, dir, "QualityGather", 3, sizeof(QParams));
        }
        residual = cyndlKernel(ctx, dir, "QualityResidual", 4, sizeof(QParams));
    }
    void validate(BufferSlice b, uint64_t sz) {
        need(b.valid() && b.size >= sz && b.size <= ctx.limits().maxStorageBufferRange &&
                 b.offset % ctx.limits().minStorageBufferOffsetAlignment == 0,
             "Invalid quality slice");
    }
    QParams params(Extent size, BufferSlice g, uint points) {
        uint n = size.count();
        need(n <= capacity && points <= trainCapacity && points <= n,
             "Quality batch or image exceeds capacity");
        validate(g, uint64_t(n) * sizeof(QualitySurface));
        bool history = last.width == size.width && last.height == size.height;
        QParams pc{};
        pc.bounds = cfg.base.bounds;
        pc.width = size.width;
        pc.height = size.height;
        pc.scale = 1;
        pc.count = points;
        pc.history = uint(history);
        pc.separate = uint(cfg.separate);
        pc.logged = uint(cfg.logHDR);
        pc.contract = uint(cfg.base.contract);
        pc.direction = uint(cfg.base.direction);
        // Selection and lighting both decode the same history layout.
        pc.guided = uint(cfg.guided);
        return pc;
    }
    void run(VkCommandBuffer cmd, vk::ComputeKernel& kernel, QParams pc, uint n,
             std::initializer_list<BufferSlice> b) {
        ctx.barrierAllComputeTransfer(cmd);
        check(kernel.bind(cmd, {b.begin(), b.size()}, &pc, sizeof(pc), &arena));
        kernel.dispatch(cmd, (n + 127) / 128);
        ctx.barrierComputeToCompute(cmd);
    }
};
VkQualitySession::VkQualitySession(const vk::VkContext& c, const QualityConfig& config, uint n, uint b,
                                   const std::filesystem::path& dir)
    : p(std::make_unique<Impl>(c, config, n, b, dir)) {}
VkQualitySession::~VkQualitySession() = default;
const QualityConfig& VkQualitySession::config() const {
    return p->cfg;
}
vk::VkNetwork& VkQualitySession::network(uint i) {
    need(i < config().count(), "Invalid quality network");
    return p->nets[i];
}
uint64_t VkQualitySession::deviceBytes() const {
    uint64_t bytes = p->inputs.size() + p->trainX.size() + p->prev.size() + p->next.size() +
                     p->indices.size() + p->count.size() + p->replay.size();
    for (uint i = 0; i < 2; ++i) {
        bytes += p->outputs[i].size() + p->labels[i].size() + p->statistics[i].size();
        if (i < config().count())
            bytes += p->nets[i].allocatedDeviceMemoryBytes();
    }
    return bytes;
}
void VkQualitySession::beginFrame() {
    p->arena.beginFrame(0);
    for (uint i = 0; i < config().count(); ++i)
        network(i).beginFrame(0);
}
void VkQualitySession::resetHistory() {
    p->last = {};
    p->reconstructed = p->tracked = p->hadGuide = false;
    p->cursor = p->stored = p->sequence = 0;
}
void VkQualitySession::recordUpload(VkCommandBuffer cmd, const QualityModel& model, uint i,
                                    StagingRange staging) {
    need(model.config() == config(), "Incompatible quality model");
    check(network(i).recordUploadFromCpu(cmd, model.network(i), staging));
    p->locked = model.frozen();
    resetHistory();
}
void VkQualitySession::recordSelect(VkCommandBuffer cmd, Extent e, BufferSlice g, BufferSlice dst, uint n,
                                    uint frame, bool mixed) {
    need(n > 0, "Empty selection");
    auto pc = p->params(e, g, n);
    p->validate(dst, 4ull * n);
    pc.frame = frame + p->cfg.seed * 1664525u;
    pc.mixed = mixed;
    p->run(cmd, p->select, pc, n, {g, p->prev.slice(), dst});
}
BufferSlice VkQualitySession::inferenceCount() const {
    return p->count.slice();
}
void VkQualitySession::recordLighting(VkCommandBuffer cmd, const QualityFrame& f) {
    uint n = f.size.count(), low = reduced(f.size, f.scale).count();
    auto pc = p->params(f.size, f.surface, f.points);
    pc.scale = uint(f.scale);
    pc.temporal = f.temporal;
    pc.hasGuide = f.indirectGuide.valid();
    pc.reconstruct = f.reconstructed.valid();
    pc.track = f.reflections.valid();
    pc.screen = uint(f.gtao) | (uint(f.ssgi) << 1);
    if (pc.screen) {
        need(pc.guided && std::isfinite(f.pixelSpread) && f.pixelSpread > 0 &&
                 std::isfinite(f.screenRadius) && f.screenRadius > 0,
             "Screen-space lighting needs guided weights, pixel spread and radius");
        p->validate(f.screenOutput, uint64_t(n) * sizeof(Pixel));
        for (auto src : {f.surface, f.radiance, f.hdr, f.reconstructed}) {
            if (src.valid() && src.buffer == f.screenOutput.buffer)
                need(src.offset + src.size <= f.screenOutput.offset ||
                         f.screenOutput.offset + f.screenOutput.size <= src.offset,
                     "Screen output overlaps a lighting input");
        }
        pc.pixelSpread = f.pixelSpread;
        pc.radius = f.screenRadius;
    }
    need(!pc.track || pc.reconstruct, "Reflections require a reconstruction output");
    if (pc.reconstruct) {
        need(pc.guided && pc.temporal, "Reconstruction requires guided temporal lighting");
        p->validate(f.reconstructed, uint64_t(n) * sizeof(Pixel));
        need(f.reconstructed.buffer != f.hdr.buffer || f.reconstructed.offset != f.hdr.offset,
             "Raw and reconstructed HDR must be distinct");
        if (pc.track)
            p->validate(f.reflections, uint64_t(reduced(f.size, Resolution::Half).count()) * sizeof(ReflectionGuide));
        pc.reuse = pc.history && p->reconstructed && p->tracked == bool(pc.track) &&
                   p->hadGuide == bool(pc.hasGuide);
    }
    need(pc.guided || (!pc.hasGuide && !f.directDiffuse.valid()), "Guides require guided weights");
    if (pc.hasGuide)
        p->validate(f.indirectGuide, uint64_t(n) * sizeof(IndirectGuide));
    p->validate(f.hdr, uint64_t(n) * sizeof(Pixel));
    p->validate(f.radiance, uint64_t(n) * sizeof(Radiance));
    if (f.points) {
        need(!p->locked && f.steps && f.steps <= 2, "Invalid training or frozen snapshot");
        p->validate(f.samples, uint64_t(f.points) * sizeof(QualitySample));
        if (pc.guided)
            p->validate(f.directDiffuse, uint64_t(f.points) * sizeof(Vec3));
        // Retain a stratified subset of earlier camera views. The read range
        // ends before the new writes, including when the ring wraps around.
        // Use the stable, filtered prediction as the memory target. Reusing
        // a noisy one-path sample repeatedly can burn bright spots into the grid.
        pc.saveCount =
            f.temporal && (!f.cameraMoving || pc.guided) && pc.history && p->sequence >= 16
                ? std::min(f.points, f.cameraMoving ? 128u : 512u) : 0u;
        pc.cursor = p->cursor;
        pc.available = std::min(p->stored, cacheSize - pc.saveCount);
        pc.frame = p->sequence++;
        pc.batch = f.points;
        if (f.cameraMoving && f.temporal)
            pc.batch += std::min({pc.available / 4, f.points / 2, std::min(n, p->trainCapacity) - f.points});
        p->run(cmd, p->prepare, pc, pc.batch,
               {f.surface, p->trainX.slice(), f.samples, p->labels[0].slice(), p->labels[1].slice(),
                p->replay.slice(), p->prev.slice(), pc.guided ? f.directDiffuse : f.samples});
        p->cursor = (pc.cursor + pc.saveCount) % cacheSize;
        p->stored = std::min(cacheSize, p->stored + pc.saveCount);
    }
    for (uint i = 0; i < config().count(); ++i) {
        network(i).setWeightsFrozen(!f.points);
        if (f.points) {
            auto gp = pc;
            gp.count = pc.batch * (config().separate ? (i || pc.guided ? 6 : 3) : 9);
            auto grad = p->outputs[i].slice();
            for (uint step = 0; step < f.steps; ++step) {
                check(network(i).recordTrainForward(cmd, p->trainX.slice(), {}, pc.batch));
                p->run(cmd, p->gradient, gp, gp.count,
                       {network(i).trainOutputsBuffer(), p->labels[i].slice(), grad});
                check(network(i).recordTrainBackward(cmd, p->trainX.slice(), grad, pc.batch));
            }
        }
    }
    p->ctx.barrierAllComputeTransfer(cmd);
    p->ctx.table().vkCmdFillBuffer(cmd, p->count.handle(), 0, 4, low);
    p->run(cmd, p->pack, pc, n, {f.surface, p->inputs.slice(), p->indices.slice(), p->count.slice()});
    // A subpixel movement must not replace the entire lighting model. Keep
    // the same weights across start/stop events and adapt per surface instead.
    const bool useEma = config().base.ema;
    for (uint i = 0; i < config().count(); ++i) {
        auto x = p->inputs.slice(), y = p->outputs[i].slice();
        if (pc.scale == 1)
            check(network(i).recordInfer(cmd, x, y, n, useEma));
        else
            check(network(i).recordInferIndirect(cmd, x, y, p->count.slice(), n, useEma));
    }
    p->run(cmd, p->resolve, pc, n,
           {f.surface, p->prev.slice(), p->outputs[0].slice(), p->outputs[1].slice(), p->indices.slice(),
            p->next.slice(), f.radiance, f.hdr, pc.hasGuide ? f.indirectGuide : f.surface,
            pc.track ? f.reflections : f.surface,
            pc.reconstruct ? p->statistics[0].slice() : f.surface,
            pc.reconstruct ? p->statistics[1].slice() : p->inputs.slice()});
    // Reuse the now-dead inference inputs as 20-byte half-resolution gathers.
    // The effect never enters the training residuals, replay or histories.
    if (pc.screen)
        p->run(cmd, p->gather, pc, reduced(f.size, Resolution::Half).count(),
               {f.surface, f.radiance, p->inputs.slice()});
    if (pc.reconstruct || pc.screen) {
        p->run(cmd, p->filter, pc, n,
               {f.surface, p->next.slice(), p->statistics[1].slice(), f.radiance,
                pc.reconstruct ? f.reconstructed : p->outputs[0].slice(), p->inputs.slice(),
                pc.screen ? f.screenOutput : p->outputs[1].slice()});
    }
    if (pc.reconstruct)
        std::swap(p->statistics[0], p->statistics[1]);
    p->reconstructed = pc.reconstruct;
    p->tracked = pc.track;
    p->hadGuide = pc.hasGuide;
    if (f.points)
        p->run(cmd, p->residual, pc, f.points, {f.surface, f.samples, f.radiance, p->next.slice()});
    std::swap(p->prev, p->next);
    p->last = f.size;
}
} // namespace cyndl
