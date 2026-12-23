// SPDX-License-Identifier: MIT
#pragma once
#include <cyndl/vk.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <stdexcept>
namespace cyndl::detail {
vk::ComputeKernel cyndlKernel(const vk::VkContext&, const std::filesystem::path&, const char*, uint, uint,
                              std::span<const uint> spec = {});
inline void check(cynnl::Status st) {
    if (!st)
        throw std::runtime_error(st.message);
}
template <class T> T take(cynnl::Result<T> r) {
    check(r.status());
    return std::move(r).value();
}
inline vk::GpuBuffer buffer(const vk::VkContext& ctx, uint64_t bytes, bool host = false,
                            VkBufferUsageFlags extra = 0) {
    return take(vk::GpuBuffer::create(
        ctx, bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra,
        host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
}
} // namespace cyndl::detail
