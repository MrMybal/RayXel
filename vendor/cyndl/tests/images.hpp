// SPDX-License-Identifier: MIT
#pragma once
#include "../tools/lab.hpp"
namespace lab {
// One texel per input. The first 11 FP32 channels carry one OnlineLive sample.
struct Texels {
    const vk::VkContext& ctx;
    VkImage image[4]{};
    VkImageView view[4]{};
    VkDeviceMemory memory[4]{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    void create() {
        auto d = ctx.device();
        auto& api = ctx.table();
        for (uint i = 0; i < 4; i++) {
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R32G32B32A32_SFLOAT;
            ci.extent = {1, 1, 1};
            ci.mipLevels = ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.usage = i < 3 ? (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                             : (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            ensure(api.vkCreateImage(d, &ci, nullptr, &image[i]) == VK_SUCCESS, "Image creation");
            VkMemoryRequirements req;
            api.vkGetImageMemoryRequirements(d, image[i], &req);
            VkMemoryAllocateInfo mem{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mem.allocationSize = req.size;
            mem.memoryTypeIndex =
                take(ctx.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
            ensure(api.vkAllocateMemory(d, &mem, nullptr, &memory[i]) == VK_SUCCESS, "Image memory");
            ensure(api.vkBindImageMemory(d, image[i], memory[i], 0) == VK_SUCCESS, "Bind image");
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = image[i];
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = ci.format;
            info.subresourceRange = range;
            ensure(api.vkCreateImageView(d, &info, nullptr, &view[i]) == VK_SUCCESS, "Image view");
        }
    }
    ~Texels() {
        auto d = ctx.device();
        for (uint i = 0; i < 4; i++) {
            ctx.table().vkDestroyImageView(d, view[i], nullptr);
            ctx.table().vkDestroyImage(d, image[i], nullptr);
            ctx.table().vkFreeMemory(d, memory[i], nullptr);
        }
    }
};
inline void imageParity(Lab& lab, VkNdlSession& session, const CpuNdlSession& model, GBuffer g,
                        LightCond light) {
    Texels tex{lab.ctx};
    tex.create();
    auto input = pack(model.config(), g, light);
    auto output = buffer(lab.ctx, 16, true);
    auto& api = lab.ctx.table();
    session.beginFrame(0);
    lab.device.submit([&](auto cmd) {
        std::array<vk::ImageInput, 3> inputs;
        for (uint i = 0; i < 4; i++) {
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.dstAccessMask = i < 3 ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.image = tex.image[i];
            bar.subresourceRange = tex.range;
            api.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
            if (i < 3) {
                inputs[i] = {tex.view[i], VK_IMAGE_LAYOUT_GENERAL, i * 4, i == 2 ? 3u : 4u};
                VkClearColorValue value{};
                std::copy_n(input.data() + 4 * i, 4, value.float32);
                api.vkCmdClearColorImage(cmd, tex.image[i], VK_IMAGE_LAYOUT_GENERAL, &value, 1, &tex.range);
            }
        }
        lab.ctx.barrierTransferToCompute(cmd);
        session.recordInferImages(cmd, {{}, {1, 1}, inputs, {tex.view[3], VK_IMAGE_LAYOUT_GENERAL, 0, 3}});
        lab.ctx.barrierComputeToTransfer(cmd);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {1, 1, 1};
        api.vkCmdCopyImageToBuffer(cmd, tex.image[3], VK_IMAGE_LAYOUT_GENERAL, output.handle(), 1, &copy);
        lab.ctx.barrierToHost(cmd);
    });
    auto ref = model.renderLighting({1, 1}, {&g, 1}, light, {Resolution::Full, true});
    auto diff = read<Pixel>(output)[0].litHDR - ref.split[0].diffuseIncident;
    ensure(dot(diff, diff) < .001f, "Image inference parity");
    std::cout << "recordInferImages RGB error=" << std::sqrt(dot(diff, diff)) << std::endl;
}
} // namespace lab
