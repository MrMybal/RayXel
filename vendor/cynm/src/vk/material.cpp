// SPDX-License-Identifier: MIT
#include "cynm/vk/material.hpp"
#include "cynm/vk/shader_source.hpp"
#include <cynnl/vk/compute_kernel.hpp>
#include <cstring>
#include <numeric>
namespace cynm {
namespace {
struct Push {
    uint32_t count, mode, indirect, countWord, base, chunkCount, pad0, pad1;
    float guide[4];
};
static_assert(sizeof(Push) == 48);
// Samples per chunk: recordInfer writes into one intermediate output buffer of this size.
constexpr uint64_t kChunkSamples = 1u << 21;
} // namespace
struct VkNeuralMaterial::Impl {
    cynnl::vk::VkContext ctx;
    cynnl::vk::VkNetwork net;
    cynnl::vk::InlineEvalDescBuffer desc;
    cynnl::vk::ComputeKernel kernel, countKernel;
    cynnl::vk::DescriptorArena arena;
    cynnl::vk::GpuBuffer raw, chunkCounts, dummy;
    MaterialMode mode;
    Guide guide;
    uint32_t maxSamples = 0;
    uint32_t batchLimit = 0;
    uint64_t alignment = 1;
    bool uploaded = false;
    cynnl::vk::DescriptorArena *arenaPtr() { return arena.valid() ? &arena : nullptr; }
};
VkNeuralMaterial::VkNeuralMaterial() = default;
VkNeuralMaterial::~VkNeuralMaterial() = default;
VkNeuralMaterial::VkNeuralMaterial(VkNeuralMaterial &&) noexcept = default;
VkNeuralMaterial &VkNeuralMaterial::operator=(VkNeuralMaterial &&) noexcept = default;
Result<VkNeuralMaterial> VkNeuralMaterial::create(const cynnl::vk::VkContext &ctx, const MaterialAsset &a,
                                                  const VkNeuralMaterialDesc &md) {
    const uint32_t maxSamples = md.maxSamples, maxDispatchSamples = md.maxDispatchSamples,
                   maxFramesInFlight = md.maxFramesInFlight;
    auto st = validateAsset(a);
    if (!st)
        return st;
    if (!ctx.valid() || !maxSamples || maxSamples > 16u * 1024 * 1024)
        return Status::error(StatusCode::InvalidArgument, "Invalid context or inference capacity");
    VkNeuralMaterial m;
    m.impl_ = std::make_unique<Impl>();
    auto &p = *m.impl_;
    p.ctx = ctx;
    p.mode = a.mode;
    p.guide = sanitize(a.guide);
    p.maxSamples = maxSamples;
    const auto &limits = ctx.limits();
    p.alignment = std::max<uint64_t>(1, limits.minStorageBufferOffsetAlignment);
    const uint64_t inputStride = inputDimension(a.mode) * 4, outputStride = outputDimension(a.mode) * 4;
    // Chunks start on aligned input and output offsets and stay below maxStorageBufferRange.
    const uint64_t alignSamples = std::lcm(p.alignment / std::gcd(p.alignment, inputStride),
                                           p.alignment / std::gcd(p.alignment, outputStride));
    uint64_t limit = uint64_t(limits.maxStorageBufferRange) / std::max(inputStride, outputStride);
    if (maxDispatchSamples)
        limit = std::min(limit, uint64_t(maxDispatchSamples));
    auto alignedLimit = [&](uint64_t l) { return std::min((l / alignSamples) * alignSamples, uint64_t(maxSamples)); };
    if (!alignedLimit(limit))
        return Status::error(StatusCode::Unsupported, "Dispatch capacity is smaller than descriptor alignment");
    cynnl::vk::VkNetworkCreateInfo info;
    info.config = a.network.config();
    info.maxInferBatchSize = uint32_t(alignedLimit(std::min(limit, kChunkSamples)));
    info.maxTrainBatchSize = 1;
    info.enableTraining = false;
    info.enableFusedInference = true;
    info.inferBackend = md.backend;
    info.maxFramesInFlight = maxFramesInFlight;
    info.deviceAddressBuffers = md.deviceAddresses;
    auto net = cynnl::vk::VkNetwork::create(ctx, info);
    if (!net)
        return net.status();
    p.net = std::move(net.value());
    // The descriptor is a host write into host-visible memory; nothing is recorded or submitted.
    auto desc = cynnl::vk::InlineEvalDescBuffer::create(ctx, p.net, true);
    if (!desc)
        return desc.status();
    p.desc = std::move(desc.value());
    // CyNNL's batch kernels (recordInfer) then one decode pass: on an RTX 3090 this beats a fused kernel
    // built on the per-thread inline evaluators by 1.1x to 9x on FP16, DP4a and CoopVec, every profile.
    p.batchLimit = info.maxInferBatchSize;
    auto makeKernel = [&](const char *program, const char *entry,
                          uint32_t buffers) -> Result<cynnl::vk::ComputeKernel> {
        auto spirv = resolveSpirv(ctx, program);
        if (!spirv)
            return spirv.status();
        cynnl::vk::ComputeKernelDesc kd;
        kd.spirv = spirv.value();
        kd.entryPoint = entry;
        kd.storageBufferCount = buffers;
        kd.pushConstantBytes = sizeof(Push);
        return cynnl::vk::ComputeKernel::create(ctx, kd);
    };
    auto kernel = makeKernel("cynm_material_decode", "mainDecodeRaw", 4);
    if (!kernel)
        return kernel.status();
    p.kernel = std::move(kernel.value());
    auto storage = [&](uint64_t bytes) {
        return cynnl::vk::GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    };
    // Bound in place of the count slice by direct calls; never read.
    auto dummy = storage(4);
    if (!dummy)
        return dummy.status();
    p.dummy = std::move(dummy.value());
    {
        auto count = makeKernel("cynm_material_count", "mainChunkCount", 4);
        if (!count)
            return count.status();
        p.countKernel = std::move(count.value());
        auto raw = storage(uint64_t(p.batchLimit) * outputStride);
        if (!raw)
            return raw.status();
        p.raw = std::move(raw.value());
        auto counts = storage(4ull * ((maxSamples + p.batchLimit - 1) / p.batchLimit));
        if (!counts)
            return counts.status();
        p.chunkCounts = std::move(counts.value());
    }
    if (!p.kernel.usesPushDescriptors()) {
        cynnl::vk::DescriptorArenaDesc ad;
        ad.maxBuffersPerSet = 4;
        if (maxFramesInFlight)
            ad.frameSlots = maxFramesInFlight;
        auto arena = cynnl::vk::DescriptorArena::create(ctx, ad);
        if (!arena)
            return arena.status();
        p.arena = std::move(arena.value());
    }
    return m;
}
uint64_t VkNeuralMaterial::uploadStagingBytes() const noexcept {
    return impl_ ? impl_->net.uploadStagingBytes() : 0;
}
Status VkNeuralMaterial::recordUpload(VkCommandBuffer cmd, const MaterialAsset &a,
                                      const cynnl::vk::StagingRange &staging) {
    if (!impl_)
        return Status::error(StatusCode::InvalidArgument, "Material was not created");
    auto st = validateAsset(a);
    if (!st)
        return st;
    if (a.mode != impl_->mode)
        return Status::error(StatusCode::InvalidArgument, "Asset mode differs from the created material");
    st = impl_->net.recordUploadFromCpu(cmd, a.network, staging);
    if (!st)
        return st;
    impl_->guide = sanitize(a.guide);
    impl_->uploaded = true;
    return Status::success();
}
Result<VkNeuralMaterial> VkNeuralMaterial::createAndUpload(const cynnl::vk::VkContext &ctx, const MaterialAsset &a,
                                                           VkQueue queue, VkCommandPool cmdPool,
                                                           const VkNeuralMaterialDesc &desc) {
    auto m = create(ctx, a, desc);
    if (!m)
        return m;
    const uint64_t bytes = m.value().uploadStagingBytes();
    auto staging = cynnl::vk::GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging)
        return staging.status();
    auto &buffer = staging.value();
    void *mapped = nullptr;
    if (auto r = ctx.table().vkMapMemory(ctx.device(), buffer.memory(), buffer.memoryOffset(), bytes, 0, &mapped);
        r != VK_SUCCESS)
        return Status::deviceError(r, "Cannot map the upload staging buffer");
    Status recorded;
    auto st = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        recorded = m.value().recordUpload(cmd, a, {buffer.slice(0, bytes), mapped});
    });
    ctx.table().vkUnmapMemory(ctx.device(), buffer.memory());
    if (!recorded)
        return recorded;
    if (!st)
        return st;
    return m;
}
Status VkNeuralMaterial::recordEvalParametric(VkCommandBuffer cmd, cynnl::vk::BufferSlice in,
                                              cynnl::vk::BufferSlice out, uint32_t n) {
    if (!impl_ || impl_->mode != MaterialMode::NeuralParametric)
        return Status::error(StatusCode::InvalidArgument, "Material is not parametric");
    return record(cmd, in, out, n);
}
Status VkNeuralMaterial::recordEvalBrdf(VkCommandBuffer cmd, cynnl::vk::BufferSlice in,
                                        cynnl::vk::BufferSlice out, uint32_t n) {
    if (!impl_ || impl_->mode != MaterialMode::NeuralBrdf)
        return Status::error(StatusCode::InvalidArgument, "Material is not BRDF");
    return record(cmd, in, out, n);
}
Status VkNeuralMaterial::recordEvalBrdfIndirect(VkCommandBuffer cmd, cynnl::vk::BufferSlice in,
                                                cynnl::vk::BufferSlice out, cynnl::vk::BufferSlice count,
                                                uint32_t n) {
    if (!impl_ || impl_->mode != MaterialMode::NeuralBrdf || !count.valid() || count.size < 4 ||
        count.offset % 4)
        return Status::error(StatusCode::InvalidArgument, "Invalid indirect BRDF call");
    return record(cmd, in, out, n, count);
}
Status VkNeuralMaterial::record(VkCommandBuffer cmd, cynnl::vk::BufferSlice in, cynnl::vk::BufferSlice out,
                                uint32_t n, cynnl::vk::BufferSlice indirect) {
    auto &p = *impl_;
    if (!p.uploaded)
        return Status::error(StatusCode::InvalidArgument, "Record the weights (recordUpload) before evaluating");
    if (n == 0)
        return Status::success();
    const uint64_t inputStride = inputDimension(p.mode) * 4, outputStride = outputDimension(p.mode) * 4;
    if (!cmd || n > p.maxSamples || !in.valid() || !out.valid() || in.size < uint64_t(n) * inputStride ||
        out.size < uint64_t(n) * outputStride || in.offset % p.alignment || out.offset % p.alignment)
        return Status::error(StatusCode::OutOfRange, "Invalid buffer extents, alignment or dispatch size");
    // Count slices only need 4-byte offsets: bind the aligned range around the word.
    cynnl::vk::BufferSlice countBinding = p.dummy.slice();
    uint32_t countWord = 0;
    if (indirect.valid()) {
        const uint64_t aligned = indirect.offset - indirect.offset % p.alignment;
        countBinding = {indirect.buffer, aligned, indirect.offset - aligned + 4};
        countWord = uint32_t((indirect.offset - aligned) / 4);
    }
    Push push{0,
              uint32_t(p.mode),
              indirect.valid() ? 1u : 0u,
              countWord,
              0,
              0,
              0,
              0,
              {p.guide.diffuseWeight, p.guide.specRoughness, p.guide.coatWeight, p.guide.coatRoughness}};
    const uint32_t chunks = (n + p.batchLimit - 1) / p.batchLimit;
    auto &ctx = p.ctx;
    // Our kernels read host inputs directly: same entry barrier as CyNNL's record* calls.
    ctx.barrierAllComputeTransfer(cmd);
    if (indirect.valid() && chunks > 1) {
        // One pass writes every chunk's clamped count; chunk k reads the word at offset 4k.
        Push count = push;
        count.count = p.batchLimit;
        count.chunkCount = chunks;
        cynnl::vk::BufferSlice countSlices[4] = {p.dummy.slice(), p.dummy.slice(), p.chunkCounts.slice(),
                                            countBinding};
        auto st = p.countKernel.bind(cmd, countSlices, &count, sizeof(count), p.arenaPtr());
        if (!st)
            return st;
        p.countKernel.dispatch(cmd, (chunks + 63) / 64);
    }
    for (uint32_t k = 0; k < chunks; k++) {
        const uint32_t base = k * p.batchLimit, count = std::min(p.batchLimit, n - base);
        cynnl::vk::BufferSlice input{in.buffer, in.offset + uint64_t(base) * inputStride,
                                     uint64_t(count) * inputStride};
        cynnl::vk::BufferSlice output{out.buffer, out.offset + uint64_t(base) * outputStride,
                                      uint64_t(count) * outputStride};
        push.count = count;
        push.base = base;
        auto raw = p.raw.slice(0, uint64_t(count) * outputStride);
        Status st = indirect.valid() ? p.net.recordInferIndirect(
                                           cmd, input, raw, chunks > 1 ? p.chunkCounts.slice(4ull * k, 4) : indirect,
                                           count)
                                     : p.net.recordInfer(cmd, input, raw, count);
        if (!st)
            return st;
        ctx.barrierComputeToCompute(cmd);
        cynnl::vk::BufferSlice decode[4] = {input, raw, output, countBinding};
        st = p.kernel.bind(cmd, decode, &push, sizeof(push), p.arenaPtr());
        if (!st)
            return st;
        p.kernel.dispatchLinear(cmd, (count + 63) / 64);
    }
    ctx.barrierComputeToCompute(cmd);
    return Status::success();
}
void VkNeuralMaterial::beginFrame(uint32_t slot) {
    if (!impl_)
        return;
    impl_->net.beginFrame(slot);
    if (impl_->arena.valid())
        impl_->arena.beginFrame(slot);
}
cynnl::vk::BufferSlice VkNeuralMaterial::inlineDesc() const {
    return impl_->desc.slice();
}
cynnl::vk::InlineInferBindings VkNeuralMaterial::inlineBindings() const {
    return cynnl::vk::inlineInferBindings(impl_->net, true);
}
Result<cynnl::vk::InlineInferAddresses> VkNeuralMaterial::inlineAddresses() const {
    if (!impl_)
        return Status::error(StatusCode::InvalidArgument, "Material was not created");
    return cynnl::vk::inlineInferAddresses(impl_->net, true);
}
Result<InlineMaterial> VkNeuralMaterial::inlineMaterial() const {
    auto net = inlineAddresses();
    if (!net)
        return net.status();
    InlineMaterial m;
    m.desc = impl_->desc.desc();
    m.net = net.value();
    m.guide = inlineGuide();
    m.mode = uint32_t(impl_->mode);
    return m;
}
MaterialMode VkNeuralMaterial::mode() const {
    return impl_->mode;
}
std::array<float, 4> VkNeuralMaterial::inlineGuide() const {
    const auto &g = impl_->guide;
    return {g.diffuseWeight, g.specRoughness, g.coatWeight, g.coatRoughness};
}
uint64_t VkNeuralMaterial::allocatedDeviceMemoryBytes() const noexcept {
    if (!impl_)
        return 0;
    const auto &p = *impl_;
    return p.net.allocatedDeviceMemoryBytes() + p.raw.size() + p.chunkCounts.size() + p.dummy.size() +
           sizeof(cynnl::vk::InlineEvalDesc);
}
const cynnl::vk::VkNetwork &VkNeuralMaterial::network() const {
    return impl_->net;
}
} // namespace cynm
