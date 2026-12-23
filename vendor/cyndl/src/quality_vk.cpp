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
    uint rawGradient = 0;
    uint step = 0;
};
static_assert(sizeof(QParams) == 128);
constexpr uint cacheSize = 65536;
// Strides of History and PackedStatistics in quality.slang.
constexpr uint historyBytes = 48, statisticsBytes = 16;
// Passes of the regional comparison of the correction, and the strides of
// CellMeans, CellKey, CellPacked, CellStat and CellResult in quality.slang.
constexpr uint gatePasses = 3;
constexpr uint meansBytes = 80, keyBytes = 32, workBytes = 64, statBytes = 28, resultBytes = 84;
// Share of the earlier samples the correction keeps each frame.
constexpr float correctionKeep = 31.f / 32.f;
// Predictions are not saved as examples before the model has followed the light.
constexpr uint settleFrames = 16;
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
    uint cursor = 0, stored = 0, sequence = 0, settled = 0;
    vk::ComputeKernel select, prepare, gradient, pack, resolve, residual, filter, gather;
    // Correction by the traced samples. Created by the first frame that asks for it.
    vk::ComputeKernel mark, collect, smooth, gate, correct;
    vk::GpuBuffer tags, means[2], keys, work[2], stat[2], result;
    std::filesystem::path shaders;
    uint cells = 0, cellSide = 0;
    bool corrected = false;
    vk::DescriptorArena arena;
    Extent last{};
    bool locked = false;
    // What belongs to one frame in flight. The commands of the slot are complete
    // when beginFrame returns to it, and those submitted before them as well.
    struct Slot {
        VkQueryPool queries = VK_NULL_HANDLE;
        uint stamps = 0;
        Vector<vk::GpuBuffer> retired;
        vk::GpuBuffer demand; // the predictions its last frame asked for
        bool counted = false;
    };
    Vector<Slot> slots;
    uint current = 0;
    bool profiling = false;
    QualityTimings timings{};
    static constexpr uint stages = 9;
    ~Impl() {
        for (auto& s : slots)
            if (s.queries)
                ctx.table().vkDestroyQueryPool(ctx.device(), s.queries, nullptr);
    }
    void stamp(VkCommandBuffer cmd) {
        auto& s = slots[current];
        if (profiling)
            ctx.table().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.queries, s.stamps++);
    }
    // Predictions that the inference buffers hold, and the most that a finished
    // frame asked for at Half or Quarter.
    uint evaluated = 0, needed = 0;
    // At reduced resolution the buffers hold the low-resolution points and a
    // margin for the pixels that no point can light. How many there are depends
    // on the scene: the buffers grow before a frame needs all of them.
    void fitInference(uint n, uint low) {
        uint want = n;
        if (low < n) {
            want = std::min(n, low + std::max(n / 8, 16384u));
            if (needed > evaluated - evaluated / 10)
                want = std::max(want, std::min(n, needed + needed / 4));
        }
        if (want <= evaluated)
            return;
        evaluated = want;
        replace(inputs, uint64_t(want) * 60);
        // The training also keeps its gradients in the outputs.
        for (uint k = 0; k < cfg.count(); ++k)
            replace(outputs[k], uint64_t(std::max(want, trainCapacity)) * 4 * nets[k].outputDim());
    }
    // Earlier frames may still read the buffer that this one replaces.
    void replace(vk::GpuBuffer& old, uint64_t bytes) {
        auto fresh = buffer(ctx, bytes);
        if (old.size())
            slots[current].retired.push_back(std::move(old));
        old = std::move(fresh);
    }
    Impl(const vk::VkContext& c, const QualityConfig& config, uint n, uint batch,
         const std::filesystem::path& dir, uint frameSlots)
        : ctx(c), cfg(config), capacity(n), trainCapacity(batch), shaders(dir), slots(frameSlots) {
        need(frameSlots > 0, "Invalid frame slot count");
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
            info.maxFramesInFlight = frameSlots;
            nets[k] = take(vk::VkNetwork::create(ctx, info));
            labels[k] = alloc(batch, 4 * info.config.mlp.outputDim);
        }
        if (!cfg.separate) {
            outputs[1] = alloc(1, 4);
            labels[1] = alloc(1, 4);
        }
        // The inference buffers follow the resolution of the first frame.
        need(n * 60ull <= ctx.limits().maxStorageBufferRange, "Quality storage range exceeded");
        for (auto& s : slots) {
            const uint none = 0;
            s.demand = buffer(ctx, 4, true);
            check(s.demand.uploadHost(&none, 4));
        }
        trainX = alloc(batch, 60);
        replay = alloc(cacheSize, 24 * sizeof(float));
        prev = alloc(n, historyBytes);
        next = alloc(n, historyBytes);
        if (cfg.guided) {
            statistics[0] = alloc(n, statisticsBytes);
            statistics[1] = alloc(n, statisticsBytes);
        }
        indices = alloc(n, 4);
        count = alloc(1, 4);
        arena = take(vk::DescriptorArena::create(ctx, {frameSlots}));
        select = cyndlKernel(ctx, dir, "QualitySelect", 4, sizeof(QParams));
        prepare = cyndlKernel(ctx, dir, "QualityPrepare", 9, sizeof(QParams));
        gradient = cyndlKernel(ctx, dir, "QualityGradient", 3, sizeof(QParams));
        pack = cyndlKernel(ctx, dir, "QualityPack", 4, sizeof(QParams));
        resolve = cyndlKernel(ctx, dir, "QualityResolve", 14, sizeof(QParams));
        if (cfg.guided) {
            filter = cyndlKernel(ctx, dir, "QualityFilter", 7, sizeof(QParams));
            gather = cyndlKernel(ctx, dir, "QualityGather", 3, sizeof(QParams));
        }
        residual = cyndlKernel(ctx, dir, "QualityResidual", 4, sizeof(QParams));
    }
    static uint cellCount(Extent size, uint side) {
        return ((size.width + side - 1) / side) * ((size.height + side - 1) / side);
    }
    void prepareCorrection(Extent size, uint side) {
        if (!mark.valid()) {
            mark = cyndlKernel(ctx, shaders, "QualityMark", 3, sizeof(QParams));
            collect = cyndlKernel(ctx, shaders, "QualityCollect", 10, sizeof(QParams));
            smooth = cyndlKernel(ctx, shaders, "QualitySmooth", 4, sizeof(QParams));
            gate = cyndlKernel(ctx, shaders, "QualityGate", 6, sizeof(QParams));
            correct = cyndlKernel(ctx, shaders, "QualityCorrect", 7, sizeof(QParams));
            tags = buffer(ctx, uint64_t(capacity) * 4);
        }
        if (side != cellSide)
            corrected = false;
        cellSide = side;
        if (cellCount(size, side) <= cells)
            return;
        cells = cellCount(size, side);
        for (uint i = 0; i < 2; ++i) {
            replace(means[i], uint64_t(cells) * meansBytes);
            replace(work[i], uint64_t(cells) * workBytes);
            replace(stat[i], uint64_t(cells) * statBytes);
        }
        replace(keys, uint64_t(cells) * keyBytes);
        replace(result, uint64_t(cells) * resultBytes);
        corrected = false;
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
        pc.rawGradient = uint(cfg.rawGradient);
        pc.contract = uint(cfg.base.contract);
        pc.direction = uint(cfg.base.direction);
        // Selection and lighting both decode the same history layout.
        pc.guided = uint(cfg.guided);
        return pc;
    }
    // Four bytes hold no Vec3: the shaders then take every surface as fixed.
    BufferSlice displacement(BufferSlice given, uint n) {
        if (!given.valid())
            return count.slice();
        validate(given, uint64_t(n) * sizeof(Vec3));
        return given;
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
                                   const std::filesystem::path& dir, uint frameSlots)
    : p(std::make_unique<Impl>(c, config, n, b, dir, frameSlots)) {}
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
                     p->indices.size() + p->count.size() + p->replay.size() + p->tags.size() + p->keys.size() +
                     p->result.size();
    for (uint i = 0; i < 2; ++i)
        bytes += p->means[i].size() + p->work[i].size() + p->stat[i].size();
    for (uint i = 0; i < 2; ++i) {
        bytes += p->outputs[i].size() + p->labels[i].size() + p->statistics[i].size();
        if (i < config().count())
            bytes += p->nets[i].allocatedDeviceMemoryBytes();
    }
    return bytes;
}
void VkQualitySession::setProfiling(bool on) {
    if (on == p->profiling)
        return;
    // The pools stay until the session ends: frames in flight may write to them.
    for (auto& s : p->slots) {
        if (on && !s.queries) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = Impl::stages + 1;
            need(p->ctx.table().vkCreateQueryPool(p->ctx.device(), &info, nullptr, &s.queries) == VK_SUCCESS,
                 "Cannot create the timestamp pool");
        }
        s.stamps = 0;
    }
    p->profiling = on;
    p->timings = {};
}
const QualityTimings& VkQualitySession::timings() const {
    return p->timings;
}
uint VkQualitySession::frameSlots() const {
    return uint(p->slots.size());
}
void VkQualitySession::beginFrame(uint slot) {
    need(slot < frameSlots(), "Invalid frame slot");
    p->current = slot;
    auto& s = p->slots[slot];
    s.retired.clear();
    if (p->profiling && s.stamps == Impl::stages + 1) {
        // Keep the previous timings if the frame was not submitted or has not finished.
        uint64_t t[Impl::stages + 1];
        bool ready =
            p->ctx.table().vkGetQueryPoolResults(p->ctx.device(), s.queries, 0, Impl::stages + 1, sizeof(t),
                                                 t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
        float* out = &p->timings.prepare;
        for (uint i = 0; ready && i < Impl::stages; ++i)
            out[i] = float(double(t[i + 1] - t[i]) * p->ctx.capabilities().timestampPeriodNs * 1e-6);
    }
    s.stamps = 0;
    if (s.counted) {
        uint asked = 0;
        check(s.demand.downloadHost(&asked, 4));
        p->needed = std::max(p->needed, asked);
        s.counted = false;
    }
    p->arena.beginFrame(slot);
    for (uint i = 0; i < config().count(); ++i)
        network(i).beginFrame(slot);
}
void VkQualitySession::resetHistory() {
    p->last = {};
    p->reconstructed = p->tracked = p->hadGuide = p->corrected = false;
    p->cursor = p->stored = p->sequence = p->settled = 0;
}
void VkQualitySession::recordUpload(VkCommandBuffer cmd, const QualityModel& model, uint i,
                                    StagingRange staging) {
    need(model.config() == config(), "Incompatible quality model");
    check(network(i).recordUploadFromCpu(cmd, model.network(i), staging));
    p->locked = model.frozen();
    resetHistory();
}
void VkQualitySession::recordSelect(VkCommandBuffer cmd, Extent e, BufferSlice g, BufferSlice dst, uint n,
                                    uint frame, bool mixed, BufferSlice displacement) {
    // More than the training batch can be selected, for the correction.
    need(n > 0 && n <= e.count(), "Invalid selection");
    auto pc = p->params(e, g, 0);
    pc.count = n;
    p->validate(dst, 4ull * n);
    pc.frame = frame + p->cfg.seed * 1664525u;
    pc.mixed = mixed;
    p->run(cmd, p->select, pc, n, {g, p->prev.slice(), dst, p->displacement(displacement, e.count())});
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
    need(f.lightingChange >= 0 && f.lightingChange <= 1, "Invalid lighting change");
    if (p->profiling) {
        need(!p->slots[p->current].stamps, "One profiled recordLighting per beginFrame");
        p->ctx.table().vkCmdResetQueryPool(cmd, p->slots[p->current].queries, 0, Impl::stages + 1);
    }
    if (pc.hasGuide)
        p->validate(f.indirectGuide, uint64_t(n) * sizeof(IndirectGuide));
    const auto displacement = p->displacement(f.displacement, n);
    p->validate(f.hdr, uint64_t(n) * sizeof(Pixel));
    p->validate(f.radiance, uint64_t(n) * sizeof(Radiance));
    p->fitInference(n, low);
    // The oldest examples go first. After a full change none remains, and the
    // next ones wait until the predictions they save have followed the light.
    p->stored = uint(float(p->stored) * (1.f - f.lightingChange));
    p->settled = uint(float(p->settled) * (1.f - f.lightingChange));
    p->stamp(cmd);
    if (f.correction)
        p->validate(f.samples, uint64_t(f.correction) * sizeof(QualitySample));
    // The training takes its points all over the samples of the correction.
    const uint stride = f.points && f.correction > f.points ? f.correction / f.points : 1;
    if (f.points) {
        need(!p->locked && f.steps && f.steps <= 2, "Invalid training or frozen snapshot");
        p->validate(f.samples, uint64_t(f.points) * stride * sizeof(QualitySample));
        if (pc.guided)
            p->validate(f.directDiffuse, uint64_t(f.points) * stride * sizeof(Vec3));
        // Retain a stratified subset of earlier camera views. The read range
        // ends before the new writes, including when the ring wraps around.
        // Use the stable, filtered prediction as the memory target. Reusing
        // a noisy one-path sample repeatedly can burn bright spots into the grid.
        pc.saveCount =
            f.temporal && (!f.cameraMoving || pc.guided) && pc.history && p->settled >= settleFrames
                ? std::min(f.points, f.cameraMoving ? 128u : 512u)
                : 0u;
        pc.cursor = p->cursor;
        pc.available = std::min(p->stored, cacheSize - pc.saveCount);
        pc.frame = p->sequence++;
        ++p->settled;
        pc.batch = f.points;
        if (f.cameraMoving && f.temporal)
            pc.batch += std::min({pc.available / 4, f.points / 2, std::min(n, p->trainCapacity) - f.points});
        auto pp = pc;
        pp.step = stride;
        p->run(cmd, p->prepare, pp, pc.batch,
               {f.surface, p->trainX.slice(), f.samples, p->labels[0].slice(), p->labels[1].slice(),
                p->replay.slice(), p->prev.slice(), pc.guided ? f.directDiffuse : f.samples, displacement});
        p->cursor = (pc.cursor + pc.saveCount) % cacheSize;
        p->stored = std::min(cacheSize, p->stored + pc.saveCount);
    }
    p->stamp(cmd);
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
    p->stamp(cmd);
    p->ctx.barrierAllComputeTransfer(cmd);
    p->ctx.table().vkCmdFillBuffer(cmd, p->count.handle(), 0, 4, low);
    p->run(cmd, p->pack, pc, n, {f.surface, p->inputs.slice(), p->indices.slice(), p->count.slice()});
    p->stamp(cmd);
    // A subpixel movement must not replace the entire lighting model. Keep
    // the same weights across start/stop events and adapt per surface instead.
    const bool useEma = config().base.ema;
    for (uint i = 0; i < config().count(); ++i) {
        auto x = p->inputs.slice(), y = p->outputs[i].slice();
        if (pc.scale == 1)
            check(network(i).recordInfer(cmd, x, y, n, useEma));
        else
            check(network(i).recordInferIndirect(cmd, x, y, p->count.slice(), p->evaluated, useEma));
    }
    if (pc.scale != 1) {
        auto& slot = p->slots[p->current];
        const VkBufferCopy all{0, 0, 4};
        p->ctx.barrierAllComputeTransfer(cmd);
        p->ctx.table().vkCmdCopyBuffer(cmd, p->count.handle(), slot.demand.handle(), 1, &all);
        p->ctx.barrierToHost(cmd);
        slot.counted = true;
    }
    p->stamp(cmd);
    p->run(cmd, p->resolve, pc, n,
           {f.surface, p->prev.slice(), p->outputs[0].slice(), p->outputs[1].slice(), p->indices.slice(),
            p->next.slice(), f.radiance, f.hdr, pc.hasGuide ? f.indirectGuide : f.surface,
            pc.track ? f.reflections : f.surface,
            pc.reconstruct ? p->statistics[0].slice() : f.surface,
            pc.reconstruct ? p->statistics[1].slice() : p->inputs.slice(),
            pc.reconstruct ? f.reconstructed : p->inputs.slice(), displacement});
    p->stamp(cmd);
    // Reuse the now-dead inference inputs as 20-byte half-resolution gathers.
    // The effect never enters the training residuals, replay or histories.
    if (pc.screen)
        p->run(cmd, p->gather, pc, reduced(f.size, Resolution::Half).count(),
               {f.surface, f.radiance, p->inputs.slice()});
    p->stamp(cmd);
    if (pc.reconstruct || pc.screen) {
        p->run(cmd, p->filter, pc, n,
               {f.surface, p->next.slice(), p->statistics[1].slice(), f.radiance,
                pc.reconstruct ? f.reconstructed : p->outputs[0].slice(), p->inputs.slice(),
                pc.screen ? f.screenOutput : p->outputs[1].slice()});
    }
    p->stamp(cmd);
    if (f.correction) {
        // Cells gather the samples. Under one for 16 pixels, cells of 4 hold too
        // few of them to tell a change of light from noise on its first frames.
        // With one per pixel they are the pixels, and more passes reach as far.
        const uint spacing = n / f.correction;
        const uint side = spacing < 2 ? 1 : spacing <= 16 ? 4 : 8;
        const uint smoothPasses = side == 1 ? 5 : 3;
        p->prepareCorrection(f.size, side);
        const uint cells = Impl::cellCount(f.size, side);
        auto cc = pc;
        cc.count = f.correction;
        cc.history = pc.history && p->corrected;
        cc.radius = correctionKeep * (1.f - f.lightingChange);
        cc.step = side << 16;
        p->ctx.barrierAllComputeTransfer(cmd);
        p->ctx.table().vkCmdFillBuffer(cmd, p->tags.handle(), 0, 4ull * n, 0);
        p->run(cmd, p->mark, cc, f.correction, {f.surface, f.samples, p->tags.slice()});
        // prev is still the history of the last frame, and next that of this one.
        p->run(cmd, p->collect, cc, cells,
               {f.surface, p->prev.slice(), p->tags.slice(), f.samples, f.radiance, p->means[0].slice(),
                p->means[1].slice(), p->keys.slice(), p->work[0].slice(), displacement});
        std::swap(p->means[0], p->means[1]);
        for (uint k = 0; k < smoothPasses; ++k) {
            cc.step = (side << 16) | (1u << k);
            p->run(cmd, p->smooth, cc, cells, {f.surface, p->keys.slice(), p->work[0].slice(), p->work[1].slice()});
            std::swap(p->work[0], p->work[1]);
        }
        // The halves are compared over a larger region than their filter. Cells
        // with few samples differ from their neighbours: without the small steps
        // first, each would leave a grid of copies.
        const uint start = side == 1 ? smoothPasses : 0, stop = smoothPasses + gatePasses;
        for (uint k = start; k < stop; ++k) {
            cc.step = (side << 16) | (1u << k) | (k == start ? 0x40000000u : 0u) |
                      (k + 1 == stop ? 0x80000000u : 0u);
            p->run(cmd, p->gate, cc, cells,
                   {f.surface, p->keys.slice(), p->work[0].slice(), p->stat[0].slice(), p->stat[1].slice(),
                    p->result.slice()});
            std::swap(p->stat[0], p->stat[1]);
        }
        cc.step = side << 16;
        p->run(cmd, p->correct, cc, n,
               {f.surface, p->keys.slice(), p->result.slice(), f.radiance, f.hdr,
                pc.reconstruct ? f.reconstructed : p->inputs.slice(), pc.screen ? f.screenOutput : p->outputs[0].slice()});
    }
    p->corrected = f.correction != 0;
    p->stamp(cmd);
    if (pc.reconstruct)
        std::swap(p->statistics[0], p->statistics[1]);
    p->reconstructed = pc.reconstruct;
    p->tracked = pc.track;
    p->hadGuide = pc.hasGuide;
    if (f.points) {
        // Every traced sample tells where the prediction is wrong.
        auto rp = pc;
        rp.count = std::max(f.points, f.correction);
        p->run(cmd, p->residual, rp, rp.count, {f.surface, f.samples, f.radiance, p->next.slice()});
    }
    p->stamp(cmd);
    std::swap(p->prev, p->next);
    p->last = f.size;
}
} // namespace cyndl
