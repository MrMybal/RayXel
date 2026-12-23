// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/material.hpp"
#include <array>
#include <cstddef>
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>
namespace cynm {
struct VkNeuralMaterialDesc {
    // Samples one recordEval* call may evaluate (at most 2^24).
    uint32_t maxSamples = 65536;
    cynnl::ExecutionBackend backend = cynnl::ExecutionBackend::Auto;
    // Upper bound of one batch dispatch (0 = the device limits and 2^21).
    uint32_t maxDispatchSamples = 0;
    // Only without VK_KHR_push_descriptor: when non-zero, call beginFrame once per frame; when zero,
    // descriptor sets are recycled implicitly (bounded in-flight work).
    uint32_t maxFramesInFlight = 0;
    // Network buffers with device addresses (VkNetworkCreateInfo::deviceAddressBuffers): needed by
    // inlineAddresses() and inlineMaterial(). Needs bufferDeviceAddress and shaderInt64.
    bool deviceAddresses = false;
};

// Everything one material needs in a host shader, 256 bytes: mirrors the Slang struct
// CynmInlineMaterial (cynm.slang), the same in scalar and std430 layouts.
struct InlineMaterial {
    cynnl::vk::InlineEvalDesc desc;       // CynnlInlineEvalDesc
    cynnl::vk::InlineInferAddresses net;  // CynnlInlineAddresses
    uint64_t reserved = 0;
    std::array<float, 4> guide{};         // diffuseWeight, specRoughness, coatWeight, coatRoughness
    uint32_t mode = 0;                    // MaterialMode: 1 parametric, 2 BRDF
    uint32_t pad[3]{};
};
static_assert(sizeof(InlineMaterial) == 256 && offsetof(InlineMaterial, net) == 128 &&
                  offsetof(InlineMaterial, guide) == 224 && offsetof(InlineMaterial, mode) == 240,
              "InlineMaterial must match CynmInlineMaterial");

// GPU material evaluation. The context handle is copied (CyNNL contexts are shared handles); the
// host's VkDevice must outlive this object and its submitted work. Recording is not thread-safe.
// CyNM never creates a context, a queue or a command pool and never submits: every GPU command is
// recorded into the host's command buffer.
//
// Every backend runs VkNetwork::recordInfer (CyNNL's batch kernels) into an internal buffer, then one
// decode pass (parameter clamps or GGX envelope), in chunks of at most 2^21 samples. The network is
// inference only (VkNetworkCreateInfo::enableTraining = false, CyNNL's permanent frozen form): its
// weights change only through recordUpload, so evaluation is the same frame after frame.
class VkNeuralMaterial {
  public:
    VkNeuralMaterial();
    ~VkNeuralMaterial();
    VkNeuralMaterial(VkNeuralMaterial &&) noexcept;
    VkNeuralMaterial &operator=(VkNeuralMaterial &&) noexcept;
    VkNeuralMaterial(const VkNeuralMaterial &) = delete;
    VkNeuralMaterial &operator=(const VkNeuralMaterial &) = delete;
    // Creates the buffers and pipelines; records and submits nothing. The weights are given by
    // recordUpload, which must be recorded before the first evaluation.
    static Result<VkNeuralMaterial> create(const cynnl::vk::VkContext &, const MaterialAsset &,
                                           const VkNeuralMaterialDesc & = {});
    // Size of the host-visible staging range recordUpload writes (StagingRange::mapped, at least
    // this many bytes, host-coherent or flushed by the host before submission).
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    // Copies the asset's weights into `staging` now and records their upload. The asset must have the
    // mode and network configuration given to create; its guide replaces the current one. The staging
    // range must stay alive until the submission completed.
    Status recordUpload(VkCommandBuffer, const MaterialAsset &, const cynnl::vk::StagingRange &staging);
    // Tools and tests only: create, then one submission on `queue` that the call waits for. Never in
    // a frame.
    static Result<VkNeuralMaterial> createAndUpload(const cynnl::vk::VkContext &, const MaterialAsset &, VkQueue,
                                                    VkCommandPool, const VkNeuralMaterialDesc & = {});
    // Inputs are makeFeatures AoS floats; outputs are 14 packed parameters or 3 BRDF floats.
    // Input/output offsets follow minStorageBufferOffsetAlignment; count slices need 4-byte offsets.
    // Every call starts with a barrier on prior writes and ends with a compute-to-compute barrier;
    // add your own barrier before a non-compute consumer or a host readback.
    Status recordEvalParametric(VkCommandBuffer, cynnl::vk::BufferSlice input, cynnl::vk::BufferSlice output,
                                uint32_t count);
    Status recordEvalBrdf(VkCommandBuffer, cynnl::vk::BufferSlice input, cynnl::vk::BufferSlice output,
                          uint32_t count);
    Status recordEvalBrdfIndirect(VkCommandBuffer, cynnl::vk::BufferSlice input,
                                  cynnl::vk::BufferSlice output, cynnl::vk::BufferSlice count,
                                  uint32_t maxSamples);
    // Only with maxFramesInFlight > 0: after the frame that last used `slot` completed.
    void beginFrame(uint32_t slot);
    // Inline evaluation in host shaders (cynm.slang, cynm_coopvec.slang). Directions are in the
    // shading (tangent) frame; see cynmToTangent. The descriptor matches the network's EMA weights.
    //   bound buffers : inlineDesc() + inlineBindings() (CynnlInlineBuffers, InlineBinding order)
    //   addresses     : inlineAddresses() (CynnlInlineAddresses), or inlineMaterial(), the whole
    //                   256-byte record a host copies into its own table (CynmInlineMaterial)
    cynnl::vk::BufferSlice inlineDesc() const;
    cynnl::vk::InlineInferBindings inlineBindings() const;
    Result<cynnl::vk::InlineInferAddresses> inlineAddresses() const;
    Result<InlineMaterial> inlineMaterial() const;
    MaterialMode mode() const;
    std::array<float, 4> inlineGuide() const;
    // Device memory held by the network and CyNM's own buffers.
    uint64_t allocatedDeviceMemoryBytes() const noexcept;
    const cynnl::vk::VkNetwork &network() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Status record(VkCommandBuffer, cynnl::vk::BufferSlice, cynnl::vk::BufferSlice, uint32_t,
                  cynnl::vk::BufferSlice indirect = {});
};
} // namespace cynm
