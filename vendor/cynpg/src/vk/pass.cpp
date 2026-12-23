// SPDX-License-Identifier: MIT
#include "pass.hpp"
#include <algorithm>
#include <utility>

namespace cynpg::vk::detail {
using namespace cynnl;
using namespace cynnl::vk;

Result<ComputePass> ComputePass::create(const VkContext& ctx, std::span<const uint32_t> spv,
                                        const char* entry, uint32_t bindings, uint32_t pushBytes,
                                        VkPipelineCache cache, uint32_t frameSlots) {
    ComputeKernelDesc desc;
    desc.spirv = spv;
    desc.entryPoint = entry;
    desc.storageBufferCount = bindings;
    desc.pushConstantBytes = pushBytes;
    desc.pipelineCache = cache;
    auto kernel = ComputeKernel::create(ctx, desc);
    if (!kernel)
        return kernel.status();
    ComputePass pass;
    pass.kernel_ = std::move(kernel).value();
    pass.pushBytes_ = pushBytes;
    if (!pass.kernel_.usesPushDescriptors()) {
        DescriptorArenaDesc ad;
        if (frameSlots)
            ad.frameSlots = frameSlots;
        ad.maxBuffersPerSet = std::max(bindings, 1u);
        auto arena = DescriptorArena::create(ctx, ad);
        if (!arena)
            return arena.status();
        pass.arena_.emplace(std::move(arena).value());
    }
    return pass;
}

Status ComputePass::record(VkCommandBuffer cmd, std::span<const BufferSlice> buffers,
                           const void* push, uint64_t groups) {
    if (auto s = kernel_.bind(cmd, buffers, push, pushBytes_, arena_ ? &*arena_ : nullptr); !s)
        return s;
    if (groups)
        kernel_.dispatchLinear(cmd, groups);
    return {};
}

Status ComputePass::recordIndirect(const VkContext& ctx, VkCommandBuffer cmd,
                                   std::span<const BufferSlice> buffers, const void* push,
                                   const BufferSlice& args) {
    if (auto s = kernel_.bind(cmd, buffers, push, pushBytes_, arena_ ? &*arena_ : nullptr); !s)
        return s;
    ctx.table().vkCmdDispatchIndirect(cmd, args.buffer, args.offset);
    return {};
}

void ComputePass::beginFrame(uint32_t slot) noexcept {
    if (arena_)
        arena_->beginFrame(slot % arena_->frameSlotCount());
}
} // namespace cynpg::vk::detail
