// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/compute_kernel.hpp>
#include <optional>
#include <span>

namespace cynpg::vk::detail {
// Thin wrapper over CyNNL's public ComputeKernel: N storage buffers + push constants.
// Bindings use VK_KHR_push_descriptor when the host enabled it; otherwise a DescriptorArena owned
// by the pass (frameSlots slots). Without beginFrame() calls the arena recycles its sets implicitly
// (CyNNL 0.2-style), with beginFrame(slot) the host controls the reuse explicitly.
class ComputePass {
  public:
    static cynnl::Result<ComputePass> create(const cynnl::vk::VkContext&,
                                             std::span<const uint32_t> spv, const char* entry,
                                             uint32_t bindings, uint32_t pushBytes,
                                             VkPipelineCache cache = VK_NULL_HANDLE,
                                             uint32_t frameSlots = 0);
    // Dispatches `groups` 1D workgroups, folded under maxComputeWorkGroupCount[0]
    // (shaders index with cynnlLinearThreadIndex).
    cynnl::Status record(VkCommandBuffer, std::span<const cynnl::vk::BufferSlice>, const void* push,
                         uint64_t groups);
    // Same with the VkDispatchIndirectCommand at `args` (its writes visible to the indirect stage).
    cynnl::Status recordIndirect(const cynnl::vk::VkContext&, VkCommandBuffer,
                                 std::span<const cynnl::vk::BufferSlice>, const void* push,
                                 const cynnl::vk::BufferSlice& args);
    // Only after every command buffer recorded while `slot` was current has completed.
    void beginFrame(uint32_t slot) noexcept;
    [[nodiscard]] bool valid() const noexcept { return kernel_.valid(); }

  private:
    cynnl::vk::ComputeKernel kernel_;
    std::optional<cynnl::vk::DescriptorArena> arena_; // no heap block: host memory stays in CyNNL
    uint32_t pushBytes_ = 0;
};
} // namespace cynpg::vk::detail
