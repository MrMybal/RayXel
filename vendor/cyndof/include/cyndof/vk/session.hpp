#pragma once
#include <cyndof/core/session.hpp>
#include <cynnl/vk/network.hpp>
namespace cyndof {
struct Binding {
    VkDeviceAddress address;
    VkDeviceSize bytes;
};
struct VkFrame {
    U width, height, spp;
    LensParams lens;
    Binding input, output, model, samples;
    U hidden = 0;
};
// Borrows a compatible pipeline and layout. The application owns the queue and transitions.
class VkSession {
    VkPipeline pipeline;
    VkPipelineLayout layout;
    U slots;
    bool ready = false;

  public:
    VkSession(VkPipeline p, VkPipelineLayout l, U count) : pipeline(p), layout(l), slots(count) {}
    void beginFrame(U slot);
    void record(VkCommandBuffer, const VkFrame &);
    // Optional batched inference for hosts that prepare separate feature buffers.
    static cynnl::Status infer(cynnl::vk::VkNetwork &, VkCommandBuffer, U slot, cynnl::vk::BufferSlice,
                               cynnl::vk::BufferSlice, U count);
};
} // namespace cyndof
