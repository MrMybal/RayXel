// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/vk/random_walk_vk.hpp"

#include <array>

namespace cybssrdf::vk {

namespace {

struct RandomWalkGenPC {
    uint32_t sampleCount;
    uint32_t walksPerSample;
    uint32_t materialPreset;
    uint32_t maxBounces;
    uint32_t rrStart;
    uint32_t seedLo;
    uint32_t seedHi;
    float farRadiusSplit;
    float boundaryEps;
    uint32_t useFixedQueries;
    float rrMin;
};
static_assert(sizeof(RandomWalkGenPC) == 44, "RandomWalkGenPC layout mismatch");

struct BssrdfLossGradPC {
    uint32_t sampleCount;
    float wNll;
    float wFront;
    float wBack;
    float wFar;
    float wEnergy;
    float wOrder;
    float relL2Eps;
    float uvClamp;
    float piMin;
    float sigmaMin;
    float deltaMax;
    float energyCap;
    float invSampleCount;
};
static_assert(sizeof(BssrdfLossGradPC) == 56, "BssrdfLossGradPC layout mismatch");

// Threads per group of both kernels. dispatchLinear folds large counts into rows within the device limits; the
// kernels rebuild the query index with cynnlLinearThreadIndex.
constexpr uint64_t workgroupCount(uint32_t sampleCount) noexcept {
    return (static_cast<uint64_t>(sampleCount) + 63u) / 64u;
}

} // namespace

Result<VkRandomWalkGenerator> VkRandomWalkGenerator::create(const cynnl::vk::VkContext& ctx,
                                                            const IShaderBinarySource* shaderSource) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkRandomWalkGenerator: invalid VkContext");
    }
    auto spvRes = resolveProgramSpirv("random_walk_gen", shaderSource);
    if (!spvRes.ok()) {
        return spvRes.status();
    }

    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spvRes.value();
    kd.entryPoint = "mainRandomWalkGen";
    kd.storageBufferCount = 3u;
    kd.pushConstantBytes = sizeof(RandomWalkGenPC);

    auto kernelRes = cynnl::vk::ComputeKernel::create(ctx, kd);
    if (!kernelRes.ok()) {
        return kernelRes.status();
    }
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }
    auto dummyRes = cynnl::vk::GpuBuffer::create(
        ctx, sizeof(FixedQueryRecord),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dummyRes.ok()) {
        return dummyRes.status();
    }

    VkRandomWalkGenerator gen;
    gen.ctx_ = ctx;
    gen.kernel_ = std::move(kernelRes.value());
    gen.arena_ = std::move(arenaRes.value());
    gen.dummyFixed_ = std::move(dummyRes.value());
    return gen;
}

Status VkRandomWalkGenerator::recordGenerate(VkCommandBuffer cmd,
                                             cynnl::vk::BufferSlice outFeatures,
                                             cynnl::vk::BufferSlice outTargets,
                                             uint32_t sampleCount,
                                             uint32_t walksPerSample,
                                             MaterialPreset material,
                                             uint64_t seed,
                                             const RandomWalkConfig& cfg) {
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkRandomWalkGenerator: not initialized");
    }
    if (sampleCount == 0u) {
        return Status::success();
    }

    RandomWalkGenPC pc{};
    pc.sampleCount = sampleCount;
    pc.walksPerSample = std::max(walksPerSample, 1u);
    pc.materialPreset = static_cast<uint32_t>(material);
    pc.maxBounces = cfg.maxBounces;
    pc.rrStart = cfg.russianRouletteStart;
    pc.seedLo = static_cast<uint32_t>(seed & 0xffffffffull);
    pc.seedHi = static_cast<uint32_t>(seed >> 32u);
    pc.farRadiusSplit = cfg.farRadiusSplit;
    pc.boundaryEps = cfg.boundaryEpsilon;
    pc.useFixedQueries = 0u;
    pc.rrMin = cfg.russianRouletteMin;

    const std::array<cynnl::vk::BufferSlice, 3> bufs = {outFeatures, outTargets, dummyFixed_.slice()};
    if (auto st = kernel_.bind(cmd, bufs, &pc, sizeof(pc), &arena_, cynnl::vk::BindingHint::Transient); !st.ok()) {
        return st;
    }
    kernel_.dispatchLinear(cmd, workgroupCount(sampleCount));
    return Status::success();
}

Status VkRandomWalkGenerator::recordEstimateFixed(VkCommandBuffer cmd,
                                                  cynnl::vk::BufferSlice fixedQueries,
                                                  cynnl::vk::BufferSlice outFeatures,
                                                  cynnl::vk::BufferSlice outTargets,
                                                  uint32_t sampleCount,
                                                  uint32_t walksPerSample,
                                                  uint64_t seed,
                                                  const RandomWalkConfig& cfg) {
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkRandomWalkGenerator: not initialized");
    }
    if (sampleCount == 0u) {
        return Status::success();
    }

    RandomWalkGenPC pc{};
    pc.sampleCount = sampleCount;
    pc.walksPerSample = std::max(walksPerSample, 1u);
    pc.materialPreset = static_cast<uint32_t>(MaterialPreset::HumanSkin);
    pc.maxBounces = cfg.maxBounces;
    pc.rrStart = cfg.russianRouletteStart;
    pc.seedLo = static_cast<uint32_t>(seed & 0xffffffffull);
    pc.seedHi = static_cast<uint32_t>(seed >> 32u);
    pc.farRadiusSplit = cfg.farRadiusSplit;
    pc.boundaryEps = cfg.boundaryEpsilon;
    pc.useFixedQueries = 1u;
    pc.rrMin = cfg.russianRouletteMin;

    const std::array<cynnl::vk::BufferSlice, 3> bufs = {outFeatures, outTargets, fixedQueries};
    if (auto st = kernel_.bind(cmd, bufs, &pc, sizeof(pc), &arena_, cynnl::vk::BindingHint::Transient); !st.ok()) {
        return st;
    }
    kernel_.dispatchLinear(cmd, workgroupCount(sampleCount));
    return Status::success();
}

Result<VkBssrdfLossGradKernel> VkBssrdfLossGradKernel::create(const cynnl::vk::VkContext& ctx,
                                                              const IShaderBinarySource* shaderSource) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfLossGradKernel: invalid VkContext");
    }
    auto spvRes = resolveProgramSpirv("bssrdf_loss_grad", shaderSource);
    if (!spvRes.ok()) {
        return spvRes.status();
    }

    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spvRes.value();
    kd.entryPoint = "mainBssrdfLossGrad";
    kd.storageBufferCount = 4u;
    kd.pushConstantBytes = sizeof(BssrdfLossGradPC);

    auto kernelRes = cynnl::vk::ComputeKernel::create(ctx, kd);
    if (!kernelRes.ok()) {
        return kernelRes.status();
    }
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }

    VkBssrdfLossGradKernel lg;
    lg.ctx_ = ctx;
    lg.kernel_ = std::move(kernelRes.value());
    lg.arena_ = std::move(arenaRes.value());
    return lg;
}

Status VkBssrdfLossGradKernel::recordLossAndGrad(VkCommandBuffer cmd,
                                                 cynnl::vk::BufferSlice rawOutputs,
                                                 cynnl::vk::BufferSlice targets,
                                                 cynnl::vk::BufferSlice outGrads,
                                                 cynnl::vk::BufferSlice outSampleLossFloat4,
                                                 uint32_t sampleCount,
                                                 const BssrdfLossWeights& weights,
                                                 const DecodeConstants& dc) {
    if (!valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfLossGradKernel: not initialized");
    }
    if (sampleCount == 0u) {
        return Status::success();
    }

    BssrdfLossGradPC pc{};
    pc.sampleCount = sampleCount;
    pc.wNll = weights.wNll;
    pc.wFront = weights.wFront;
    pc.wBack = weights.wBack;
    pc.wFar = weights.wFar;
    pc.wEnergy = weights.wEnergy;
    pc.wOrder = weights.wOrder;
    pc.relL2Eps = weights.relL2Eps;
    pc.uvClamp = weights.uvClamp;
    pc.piMin = dc.piMin;
    pc.sigmaMin = dc.sigmaMin;
    pc.deltaMax = dc.deltaMax;
    pc.energyCap = dc.energyCap;
    pc.invSampleCount = 1.0f / static_cast<float>(sampleCount);

    const std::array<cynnl::vk::BufferSlice, 4> bufs = {rawOutputs, targets, outGrads, outSampleLossFloat4};
    if (auto st = kernel_.bind(cmd, bufs, &pc, sizeof(pc), &arena_, cynnl::vk::BindingHint::Transient); !st.ok()) {
        return st;
    }
    kernel_.dispatchLinear(cmd, workgroupCount(sampleCount));
    return Status::success();
}

} // namespace cybssrdf::vk
