// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/geometry.hpp"
#include "cybssrdf/core/loss.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/random_walk.hpp"
#include "cybssrdf/core/types.hpp"
#include "cybssrdf/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>

namespace cybssrdf::vk {

// 80-byte POD matching Slang FixedQueryRecord in random_walk_gen.slang
struct FixedQueryRecord {
    OpticalParams optical{};
    GeometryParams geom{};
    float viewLocal[4] = {0.0f, 0.0f, 1.0f, 0.0f};
};
static_assert(sizeof(FixedQueryRecord) == 80, "FixedQueryRecord must be 80 bytes");

// GPU volumetric Random-Walk dataset generator (non-owning VkContext).
class VkRandomWalkGenerator {
public:
    VkRandomWalkGenerator() = default;

    [[nodiscard]] static Result<VkRandomWalkGenerator> create(
        const cynnl::vk::VkContext& ctx,
        const IShaderBinarySource* shaderSource = nullptr);

    [[nodiscard]] bool valid() const noexcept { return kernel_.valid(); }

    // Records GPU Random-Walk generation of `sampleCount` random calibrated queries.
    // Writes `sampleCount * 16` floats to `outFeatures` and `sampleCount` BssrdfTrainTargets to `outTargets`.
    Status recordGenerate(VkCommandBuffer cmd,
                          cynnl::vk::BufferSlice outFeatures,
                          cynnl::vk::BufferSlice outTargets,
                          uint32_t sampleCount,
                          uint32_t walksPerSample,
                          MaterialPreset material,
                          uint64_t seed,
                          const RandomWalkConfig& cfg = {});

    // Records GPU Random-Walk estimation on caller-supplied FixedQueryRecords (for CPU vs GPU parity).
    Status recordEstimateFixed(VkCommandBuffer cmd,
                               cynnl::vk::BufferSlice fixedQueries,
                               cynnl::vk::BufferSlice outFeatures,
                               cynnl::vk::BufferSlice outTargets,
                               uint32_t sampleCount,
                               uint32_t walksPerSample,
                               uint64_t seed,
                               const RandomWalkConfig& cfg = {});

private:
    cynnl::vk::VkContext ctx_{};
    cynnl::vk::ComputeKernel kernel_;
    cynnl::vk::DescriptorArena arena_;
    cynnl::vk::GpuBuffer dummyFixed_;
};

// GPU combined NLL + RelativeL2 + Energy Conservation loss & dL/dOutput pass
// for CyNNL 0.4.0 split forward/backward training.
class VkBssrdfLossGradKernel {
public:
    VkBssrdfLossGradKernel() = default;

    [[nodiscard]] static Result<VkBssrdfLossGradKernel> create(
        const cynnl::vk::VkContext& ctx,
        const IShaderBinarySource* shaderSource = nullptr);

    [[nodiscard]] bool valid() const noexcept { return kernel_.valid(); }

    // Computes per-sample loss (float4: total, nll, frontRelL2, backRelL2) and dL/dOutput
    // scaled by 1/sampleCount into `outGrads` (ready for VkNetwork::recordTrainBackward).
    Status recordLossAndGrad(VkCommandBuffer cmd,
                             cynnl::vk::BufferSlice rawOutputs,
                             cynnl::vk::BufferSlice targets,
                             cynnl::vk::BufferSlice outGrads,
                             cynnl::vk::BufferSlice outSampleLossFloat4,
                             uint32_t sampleCount,
                             const BssrdfLossWeights& weights = {},
                             const DecodeConstants& dc = {});

private:
    cynnl::vk::VkContext ctx_{};
    cynnl::vk::ComputeKernel kernel_;
    cynnl::vk::DescriptorArena arena_;
};

} // namespace cybssrdf::vk
