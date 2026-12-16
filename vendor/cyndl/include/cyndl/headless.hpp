// SPDX-License-Identifier: MIT
#pragma once
#include "vk.hpp"
#include "bake.hpp"
#include <cynnl/vk/headless_host.hpp>
namespace cyndl {
// Offline tools only. Runtime integrations pass their own context to VkNdlSession.
class Headless {
  public:
    explicit Headless(std::string device = {});
    ~Headless();
    const vk::VkContext& context() const { return ctx_; }
    const vk::HeadlessHost& host() const { return *host_; }
    void submit(const std::function<void(VkCommandBuffer)>&) const;
    void upload(VkNdlSession&, const CpuNdlSession&) const;
    BakeResult bakeScene(const BakeOptions&) const;

  private:
    std::unique_ptr<vk::HeadlessHost> host_;
    vk::SpirvLibrary library_;
    vk::VkContext ctx_;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
};
} // namespace cyndl
