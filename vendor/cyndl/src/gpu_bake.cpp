// SPDX-License-Identifier: MIT
#include <cyndl/bake.hpp>
#include <cyndl/headless.hpp>
#include "checked.hpp"
#include <cstdlib>
namespace cyndl {
using namespace detail;
namespace {
struct Mapping {
    const vk::VkContext& ctx;
    VkDeviceMemory memory;
    void* data = nullptr;
    Mapping(const vk::VkContext& c, const vk::GpuBuffer& b) : ctx(c), memory(b.memory()) {
        if (ctx.table().vkMapMemory(ctx.device(), memory, 0, VK_WHOLE_SIZE, 0, &data) != VK_SUCCESS)
            throw std::runtime_error("Cannot map staging buffer");
    }
    ~Mapping() { ctx.table().vkUnmapMemory(ctx.device(), memory); }
    Mapping(const Mapping&) = delete;
};
} // namespace
Headless::Headless(std::string device) {
    vk::HeadlessHostOptions options;
    options.deviceNameFilter = std::move(device);
    options.scalarBlockLayout = true; // the programs use the scalar layout
    host_ = take(vk::HeadlessHost::create(options));
    auto external = host_->externalContext();
    if (!vk::hasEmbeddedSpirv()) {
        const char* dir = std::getenv("CYNNL_SPIRV_DIR");
        take(library_.loadDirectory(dir ? dir : CYNNL_BIN_DIR, true));
        external.shaderSource = &library_;
    }
    const auto& ctx = host_->ctx();
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (ctx.table().vkCreatePipelineCache(ctx.device(), &ci, nullptr, &cache_) != VK_SUCCESS)
        throw std::runtime_error("Cannot create pipeline cache");
    external.pipelineCache = cache_;
    auto result = vk::VkContext::create(external);
    if (!result)
        ctx.table().vkDestroyPipelineCache(ctx.device(), cache_, nullptr);
    ctx_ = take(std::move(result));
}
Headless::~Headless() {
    ctx_.table().vkDestroyPipelineCache(ctx_.device(), cache_, nullptr);
}
void Headless::submit(const std::function<void(VkCommandBuffer)>& fn) const {
    check(host_->submitAndWait(fn));
    if (host_->validationErrorCount())
        throw std::runtime_error(host_->lastValidationError());
}
void Headless::upload(VkNdlSession& gpu, const CpuNdlSession& cpu) const {
    auto staging = buffer(ctx_, gpu.network().uploadStagingBytes(), true);
    gpu.beginFrame(0);
    Mapping map(ctx_, staging);
    submit([&](VkCommandBuffer cmd) { gpu.recordUpload(cmd, cpu, {staging.slice(), map.data}); });
}
BakeResult bakeGpu(const BakeOptions& o) {
    Headless device(o.device);
    return device.bakeScene(o);
}
BakeResult Headless::bakeScene(const BakeOptions& o) const {
    if (!o.steps || !o.batch || !o.spp || !o.bounces || o.bounces > 8 ||
        o.config.mode != Mode::BakedConditioned)
        throw std::invalid_argument("Invalid GPU bake parameters");
    const Headless& device = *this;
    const auto& ctx = device.context();
    CpuNdlSession model(o.config);
    VkOptions v;
    v.config = o.config;
    v.maxInferBatchSize = 1;
    v.maxTrainBatchSize = o.batch;
    v.validationScene = !o.sampler;
    VkNdlSession session(ctx, v);
    device.upload(session, model);
    auto samples = buffer(ctx, sizeof(Sample) * o.batch, bool(o.sampler));
    vk::GpuBuffer surfaces;
    Vector<Sample> batch;
    if (o.sampler)
        batch.resize(o.batch);
    else {
        surfaces = buffer(ctx, sizeof(GBuffer) * o.size.count());
        device.submit([&](auto cmd) { session.recordGBuffer(cmd, o.size, surfaces.slice()); });
    }
    for (uint step = 0; step < o.steps;) {
        if (o.sampler) {
            o.sampler(step, batch);
            check(samples.uploadHost(batch.data(), samples.size()));
        }
        session.beginFrame(0);
        uint chunk = std::min(o.steps - step, o.sampler ? 1u : 16u);
        device.submit([&](auto cmd) {
            for (uint j = 0; j < chunk; ++j) {
                if (!o.sampler)
                    session.recordTrace(cmd, o.size, surfaces.slice(), samples.slice(),
                                        {{}, o.batch, step + j, o.spp, o.bounces, true});
                session.recordTrain(cmd, samples.slice(), o.batch);
            }
        });
        step += chunk;
    }
    auto& net = session.network();
    auto state = take(net.readTrainState(device.host().queue(), device.host().commandPool()));
    if (state.skippedSteps || !std::isfinite(state.loss) || state.mlpStep != o.steps)
        throw std::runtime_error("Incomplete GPU training");
    auto staging = buffer(ctx, net.downloadStagingBytes(), true);
    device.submit([&](auto cmd) { check(net.recordDownloadToCpu(cmd, staging.slice())); });
    Mapping map(ctx, staging);
    check(net.applyDownloadToCpu(map.data, staging.size(), model.network()));
    model.setWeightsFrozen(true);
    return {std::move(model), ctx.capabilities().deviceName, state.loss};
}
} // namespace cyndl
