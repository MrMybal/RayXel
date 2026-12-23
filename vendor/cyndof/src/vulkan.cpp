#include <volk.h>
#include <cyndof/vk/session.hpp>
namespace cyndof {
struct Push {
    VkDeviceAddress input, output, model, samples;
    U w, h, hidden, spp;
    float scale, invFocus, cap, rotation;
    U blades, step;
    VkDeviceAddress work;
    float exact;
};
static_assert(offsetof(Push, work) == 72 && offsetof(Push, exact) + 4 == VkSession::pushBytes);
// The steps of Resolve.slang and the size in pixels of what one invocation computes.
struct Step {
    U id, size;
};
constexpr Step direct{0, 1}, tiles{1, 8}, spread{2, 8}, blocks2{3, 2}, blocks4{4, 4}, tiled{5, 1};
VkDeviceSize VkFrame::workBytes() const {
    auto cells = [&](VkDeviceSize size) { return (width + size - 1) / size * ((height + size - 1) / size); };
    // 16 bytes per tile, twice. 32 bytes per block.
    return 32 * (cells(8) + (lens.cap > exactRadius ? cells(2) : 0) + (lens.cap > 2 * exactRadius ? cells(4) : 0));
}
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
    const bool work = f.work.address && !f.spp;
    if (work && !(f.exactRadius >= 1 && std::isfinite(f.exactRadius)))
        throw std::invalid_argument("exact radius");
    std::array<Binding, 5> groups{f.input, f.output, f.model, f.samples, work ? f.work : Binding{}};
    std::array<uint64_t, 5> bytes{n * 16, n * 16, f.hidden ? 4ull * (f.hidden * (13 + f.hidden) + 3) : 0,
                                  n * f.spp * 40, work ? f.workBytes() : 0};
    for (U i = 0; i < 5; i++) {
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
           f.lens.cap,      f.lens.rotation,  f.lens.blades,   0,                      groups[4].address,
           f.exactRadius};
    const auto bind = table ? table->vkCmdBindPipeline : vkCmdBindPipeline;
    const auto push = table ? table->vkCmdPushConstants : vkCmdPushConstants;
    const auto dispatch = table ? table->vkCmdDispatch : vkCmdDispatch;
    const auto wait = table ? table->vkCmdPipelineBarrier : vkCmdPipelineBarrier;
    bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    auto run = [&](Step s) {
        p.step = s.id;
        push(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, VkSession::pushBytes, &p);
        dispatch(cmd, (f.width + 8 * s.size - 1) / (8 * s.size), (f.height + 8 * s.size - 1) / (8 * s.size), 1);
    };
    if (!work)
        return run(direct);
    auto barrier = [&] {
        VkMemoryBarrier all{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        wait(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &all, 0, nullptr,
             0, nullptr);
    };
    barrier(); // the previous image may still read the work memory
    run(tiles);
    if (f.lens.cap > f.exactRadius)
        run(blocks2);
    if (f.lens.cap > 2 * f.exactRadius)
        run(blocks4);
    barrier();
    run(spread);
    barrier();
    run(tiled);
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
