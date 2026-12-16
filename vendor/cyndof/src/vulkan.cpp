#include <volk.h>
#include <cyndof/vk/session.hpp>
namespace cyndof {
struct Push {
    VkDeviceAddress input, output, model, samples;
    U w, h, hidden, spp;
    float scale, invFocus, cap, rotation;
    U blades;
};
static_assert(offsetof(Push, blades) == 64);
void VkSession::beginFrame(U slot) {
    if (slot >= slots || ready)
        throw std::invalid_argument("slot");
    ready = true;
}
void VkSession::record(VkCommandBuffer cmd, const VkFrame &f) {
    if (!ready || !cmd || !pipeline || !layout)
        throw std::invalid_argument("session");
    ready = false;
    const auto n = uint64_t(f.width) * f.height;
    if (!n || f.width > 16384 || f.height > 16384 || n > 8400000 ||
        (f.spp && f.spp != 1 && f.spp != 2 && f.spp != 4) || (f.hidden && f.hidden != 16 && f.hidden != 32))
        throw std::invalid_argument("dimensions");
    if (!f.lens.scale(f.height))
        return;
    std::array<Binding, 4> groups{f.input, f.output, f.model, f.samples};
    std::array<uint64_t, 4> bytes{n * 16, n * 16, f.hidden ? 4ull * (f.hidden * (13 + f.hidden) + 3) : 0,
                                  n * f.spp * 40};
    for (U i = 0; i < 4; i++) {
        auto g = groups[i];
        if (!bytes[i] && !g.address)
            continue;
        if (!bytes[i] || !g.address || g.address % 8 || g.bytes < bytes[i] ||
            g.address > UINT64_MAX - bytes[i])
            throw std::invalid_argument("binding");
        for (U j = 0; j < i; j++)
            if (bytes[j] && g.address < groups[j].address + bytes[j] &&
                groups[j].address < g.address + bytes[i])
                throw std::invalid_argument("alias");
    }
    Push p{f.input.address, f.output.address, f.model.address, f.samples.address,      f.width,
           f.height,        f.hidden,         f.spp,           f.lens.scale(f.height), 1 / f.lens.focus,
           f.lens.cap,      f.lens.rotation,  f.lens.blades};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 68, &p);
    vkCmdDispatch(cmd, (f.width + 7) / 8, (f.height + 7) / 8, 1);
}
cynnl::Status VkSession::infer(cynnl::vk::VkNetwork &net, VkCommandBuffer cmd, U slot,
                               cynnl::vk::BufferSlice x, cynnl::vk::BufferSlice y, U n) {
    if (!cmd || !n || n > net.maxInferBatchSize() || slot >= net.maxFramesInFlight())
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, "slot or count");
    if (auto r = net.validateInfer(x, y, n); !r)
        return r;
    net.beginFrame(slot);
    return net.recordInfer(cmd, x, y, n, false);
}
} // namespace cyndof
