// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/scene.hpp"
#include "cybssrdf/core/types.hpp"
#include "cybssrdf/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"

#include <cstdint>

namespace cybssrdf::vk {

struct VkBssrdfSessionCreateInfo {
    Backend backend = Backend::NeuralAuto; // NeuralAuto, GpuFp16, GpuDp4a, GpuCoopMat, GpuCoopVec
    uint32_t maxInferBatchSize = 65536u;
    bool useEmaWeights = true;
    bool enableInlineBda = true;           // Enables CynnlInlineAddresses (BDA) inline kernels
    bool enableTraining = false;
    uint32_t maxTrainBatchSize = 0u;
    const IShaderBinarySource* shaderSource = nullptr; // Optional external SPIR-V (CYBSSRDF_EMBED_SPIRV=OFF)
};

// Non-owning Vulkan 1.3/1.4 BSSRDF inference & scene evaluation session built on CyNNL 0.4.0.
// Supports ExternalVkContext, StagingRange non-blocking uploads, batch inference (FP16/DP4a/CoopMat/CoopVec),
// and inline cynnlEvalInline evaluation via both CynnlInlineAddresses (BDA) and CynnlInlineBuffers.
class VkBssrdfSession {
public:
    VkBssrdfSession() = default;

    // Creates a session from an existing non-owning cynnl::vk::VkContext (built from ExternalVkContext).
    [[nodiscard]] static Result<VkBssrdfSession> create(
        const cynnl::vk::VkContext& ctx,
        const BssrdfModel& model,
        const VkBssrdfSessionCreateInfo& info = {});

    // Convenience overload accepting ExternalVkContext directly (Cyngine engine integration).
    [[nodiscard]] static Result<VkBssrdfSession> create(
        const cynnl::vk::ExternalVkContext& extCtx,
        const BssrdfModel& model,
        const VkBssrdfSessionCreateInfo& info = {});

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] const cynnl::vk::VkContext& context() const noexcept { return ctx_; }
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept { return net_; }
    [[nodiscard]] cynnl::vk::VkNetwork& network() noexcept { return net_; }
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept { return net_.activeInferBackend(); }
    [[nodiscard]] bool coopVecInlineActive() const noexcept { return coopVecInlineActive_; }
    [[nodiscard]] bool bdaInlineActive() const noexcept { return bdaInlineActive_; }

    // Non-blocking upload using caller-owned StagingRange (zero vkQueueWaitIdle).
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept { return net_.uploadStagingBytes(); }
    Status recordUploadWeights(VkCommandBuffer cmd,
                               const BssrdfModel& model,
                               const cynnl::vk::StagingRange& staging);

    // Synchronous upload helper (for tools/tests).
    Status uploadWeightsSync(VkQueue queue, VkCommandPool cmdPool, const BssrdfModel& model);

    // Inline descriptor + BDA addresses for embedding CyBSSRDF inside external path-tracing/raster shaders.
    [[nodiscard]] const cynnl::vk::InlineEvalDescBuffer& inlineDescBuffer() const noexcept { return inlineDesc_; }
    [[nodiscard]] Result<cynnl::vk::InlineInferAddresses> inlineAddresses() const;
    [[nodiscard]] cynnl::vk::InlineInferBindings inlineBindings() const;
    // Constants of the last uploaded model. An external shader must fill CyBssrdfDecodeConstants with them, as
    // cybssrdfDefaultDecodeConstants() only suits models baked with the default ones.
    [[nodiscard]] const DecodeConstants& decodeConstants() const noexcept { return decode_; }

    // Batch inference via VkNetwork::recordInfer (supports FP16, DP4a, CoopMat, CoopVec).
    Status recordInferBatch(VkCommandBuffer cmd,
                            cynnl::vk::BufferSlice inFeatures,
                            cynnl::vk::BufferSlice outRaw,
                            uint32_t sampleCount);

    // Inline inference via cynnlEvalInline using CynnlInlineAddresses (BDA) or CynnlInlineBuffers.
    // When `preferCoopVec` is true and supported, dispatches the CoopVec SPIR-V variant; else FP16.
    // `outputDecoded` writes, for each sample, 16 floats that hold every decoded parameter:
    //   lobe0 weight, sigmaX, sigmaY, deltaX | far fraction green, lobe1 sigmaX, sigmaY, deltaX |
    //   front reflectance RGB | backlit transmittance RGB | far fraction red, blue
    // The weight of lobe1 is 1 - that of lobe0.
    Status recordEvalInline(VkCommandBuffer cmd,
                            cynnl::vk::BufferSlice inFeatures,
                            cynnl::vk::BufferSlice outBuffer,
                            uint32_t sampleCount,
                            bool useBda = true,
                            bool outputDecoded = false,
                            bool preferCoopVec = true);

    // GPU backlit validation scene renderer (methods: 0=RW GT, 1=Burley, 2=Inline Mode 1, 3=Inline Mode 2,
    // 4=Batch Mode 1 using preEvalOut, 5=Pack 16-float features into outImage).
    Status recordRenderScene(VkCommandBuffer cmd,
                             cynnl::vk::BufferSlice outImage,
                             cynnl::vk::BufferSlice outBacklitMask,
                             const SceneRenderParams& params,
                             uint32_t method,
                             cynnl::vk::BufferSlice preEvalOut = {},
                             bool preferCoopVec = true);

private:
    // Builds a pipeline on first use
    Status ensureKernel(cynnl::vk::ComputeKernel& slot,
                        const char* programName,
                        uint32_t storageBufferCount,
                        uint32_t pushConstantBytes);
    bool ensureCoopVecKernel(cynnl::vk::ComputeKernel& slot,
                             const char* programName,
                             uint32_t storageBufferCount,
                             uint32_t pushConstantBytes);

    bool valid_ = false;
    bool useEmaWeights_ = true;
    bool bdaInlineActive_ = false;
    bool coopVecInlineActive_ = false;
    const IShaderBinarySource* shaderSource_ = nullptr;
    cynnl::vk::VkContext ctx_{};
    cynnl::vk::VkNetwork net_;
    cynnl::vk::InlineEvalDescBuffer inlineDesc_;
    cynnl::vk::InlineInferAddresses bdaAddrs_{};
    DecodeConstants decode_{};
    cynnl::vk::DescriptorArena arena_;
    cynnl::vk::GpuBuffer dummyPreEval_;

    cynnl::vk::ComputeKernel kInlineBdaFp16_;
    cynnl::vk::ComputeKernel kInlineBdaCoopVec_;
    cynnl::vk::ComputeKernel kInlineBufFp16_;
    cynnl::vk::ComputeKernel kInlineBufCoopVec_;
    cynnl::vk::ComputeKernel kRenderSceneRw_;
    cynnl::vk::ComputeKernel kRenderSceneFp16_;
    cynnl::vk::ComputeKernel kRenderSceneCoopVec_;
};

} // namespace cybssrdf::vk
