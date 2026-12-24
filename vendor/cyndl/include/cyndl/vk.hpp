// SPDX-License-Identifier: MIT
// The device must have the scalarBlockLayout feature enabled: the programs use the scalar layout.
#pragma once
#include "scene.hpp"
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>
#include <cynnl/vk/profiler.hpp>
#include <cynnl/vk/shader_source.hpp>
namespace cyndl {
namespace vk = cynnl::vk;
using vk::BufferSlice;
using vk::ExternalVkContext;
using vk::StagingRange;
struct VkOptions {
    Config config{};
    // At Half and Quarter, thin objects in front of the sky are evaluated per pixel,
    // after the reduced image. Those beyond maxInferBatchSize stay black: leave room.
    uint maxInferBatchSize = 1920 * 1080, maxTrainBatchSize = 32768, frameSlots = 3;
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
    bool training = true, inlineBda = false, imageInference = false, validationScene = false;
    std::filesystem::path shaderDirectory;
};
enum class InferPath { Batch, InlineFp16, InlineCoopVec };
struct VkRender {
    Extent size;
    BufferSlice gbuffer, outHdr;
    LightCond light{};
    Resolution resolution = Resolution::Full;
    BufferSlice split{}, hybridDirectSunMask{};
    float mirrorRoughnessThreshold = 0;
    InferPath path = InferPath::Batch;
    const vk::VkTimestampProfiler* profiler = nullptr;
    uint firstQuery = 0; // 4 timestamps, before pack and after each pass
};
struct TraceOptions {
    LightCond light{};
    uint count = 1, frame = 0, spp = 1, bounces = 8;
    bool varyLight = false;
    scene::ReflectionView view{};
};
class VkNdlSession {
  public:
    VkNdlSession(const vk::VkContext&, const VkOptions&);
    VkNdlSession(const ExternalVkContext&, const VkOptions&);
    ~VkNdlSession();
    VkNdlSession(VkNdlSession&&) noexcept;
    VkNdlSession& operator=(VkNdlSession&&) noexcept;
    vk::VkNetwork& network();
    void beginFrame(uint slot);
    void recordUpload(VkCommandBuffer, const CpuNdlSession&, StagingRange);
    void setWeightsFrozen(bool);
    void recordTrain(VkCommandBuffer, BufferSlice samples, uint maxSamples, uint steps = 1,
                     BufferSlice indirectCount = {});
    void recordRenderLighting(VkCommandBuffer, const VkRender&);
    void recordInferIndirect(VkCommandBuffer, BufferSlice packed, BufferSlice lobes, BufferSlice count,
                             uint maximum);
    void recordInferImages(VkCommandBuffer, const vk::ImageInferInfo&);
    // Optional analytical test scene. These passes are never used by recordRenderLighting.
    void recordGBuffer(VkCommandBuffer, Extent, BufferSlice);
    void recordGBuffer(VkCommandBuffer, Extent, BufferSlice, scene::ReflectionView);
    void recordTrace(VkCommandBuffer, Extent, BufferSlice gbuffer, BufferSlice samples, const TraceOptions&);
    void recordReference(VkCommandBuffer, Extent, BufferSlice gbuffer, BufferSlice hdr, LightCond,
                         uint spp = 256, uint bounces = 8);
    // Both buffers cover the full image. A zero row count means all remaining rows.
    void recordReference(VkCommandBuffer, Extent, BufferSlice gbuffer, BufferSlice hdr, LightCond, uint spp,
                         uint bounces, uint firstRow, uint rowCount = 0);
    void recordReference(VkCommandBuffer, Extent, BufferSlice gbuffer, BufferSlice hdr, LightCond, uint spp,
                         uint bounces, uint firstRow, uint rowCount, scene::ReflectionView);
    uint64_t allocatedDeviceBytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace cyndl
