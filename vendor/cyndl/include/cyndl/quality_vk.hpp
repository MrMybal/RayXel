// SPDX-License-Identifier: MIT
#pragma once
#include "quality.hpp"
#include "vk.hpp"
namespace cyndl {
struct QualityFrame {
    Extent size;
    BufferSlice surface, samples, hdr, radiance;
    Resolution scale = Resolution::Full;
    uint points = 0, steps = 2;
    bool temporal = true;
    bool cameraMoving = false; // Reuse earlier training examples if temporal and capacity permit.
    // Guided profile only. One direct RGB per fresh training point (part of
    // QualitySample.light.diffuse), and optionally one IndirectGuide per pixel.
    BufferSlice directDiffuse{}, indirectGuide{};
    // Optional guided temporal reconstruction. One Pixel per output pixel,
    // distinct from hdr. reflections holds ceil(W/2)*ceil(H/2) ReflectionGuide
    // values. Omit reflections to use surface motion only.
    BufferSlice reconstructed{}, reflections{};
    // Optional screen-space output for guided lighting, independent of temporal
    // reconstruction. One Pixel per pixel. May reuse indirectGuide after Resolve.
    // pixelSpread = 2*tan(verticalFov/2)/height for a pinhole camera.
    BufferSlice screenOutput{};
    bool gtao = false, ssgi = false;
    float pixelSpread = 0.f, screenRadius = .45f;
};
// Single queue. Call beginFrame only after the previous submission completes.
// Selection and training must use the same per-pixel surfaces in the same frame.
class VkQualitySession {
  public:
    VkQualitySession(const vk::VkContext&, const QualityConfig&, uint maxPixels, uint maxPoints,
                     const std::filesystem::path& shaderDirectory = {});
    ~VkQualitySession();
    const QualityConfig& config() const;
    vk::VkNetwork& network(uint head);
    uint64_t deviceBytes() const;
    void beginFrame();
    void resetHistory();
    void recordUpload(VkCommandBuffer, const QualityModel&, uint head, StagingRange);
    void recordSelect(VkCommandBuffer, Extent, BufferSlice surface, BufferSlice indices, uint points,
                      uint frame, bool mixed = true);
    // points == 0 freezes weights. No tracing or training in that path.
    void recordLighting(VkCommandBuffer, const QualityFrame&);
    BufferSlice inferenceCount() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace cyndl
