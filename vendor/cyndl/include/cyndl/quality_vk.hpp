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
    // Guided profile only. One direct RGB per sample (part of
    // QualitySample.light.diffuse), and optionally one IndirectGuide per pixel.
    BufferSlice directDiffuse{}, indirectGuide{};
    // Optional guided temporal reconstruction. One Pixel per output pixel,
    // distinct from hdr, radiance and surface. reflections holds ceil(W/2)*ceil(H/2) ReflectionGuide
    // values. Omit reflections to use surface motion only.
    BufferSlice reconstructed{}, reflections{};
    // Optional screen-space output for guided lighting, independent of temporal
    // reconstruction. One Pixel per pixel. May reuse indirectGuide after Resolve.
    // pixelSpread = 2*tan(verticalFov/2)/height for a pinhole camera.
    BufferSlice screenOutput{};
    bool gtao = false, ssgi = false;
    float pixelSpread = 0.f, screenRadius = .45f;
    // Correct hdr, reconstructed and screenOutput with the first `correction`
    // entries of samples, traced with frozen weights or not. Where the traced
    // light and the prediction disagree beyond the noise, as after entering an
    // area the model has not learned, the image follows the samples. radiance
    // is not changed. With more of them than `points`, the training takes its
    // points all over these samples, one in correction / points, and
    // directDiffuse holds one entry per sample. Samples spread over the image
    // are averaged in cells of 4x4 pixels, or 8x8 under one for 16 pixels, with
    // 460 bytes of buffers for each cell and 4 for each pixel. One per pixel are
    // filtered per pixel.
    // Reflections and refraction are left as predicted below a roughness of .1,
    // where neighbours do not see the same thing, and fully corrected from .3.
    uint correction = 0;
    // How much the lighting changed since the last frame, from 0 to 1: the share
    // of what was measured before that no longer holds. Give 1 when a lamp is
    // switched or the sun jumps, and .25 on each frame of a gradual change, as
    // of a moving lamp. It drops the replayed examples and the earlier samples of
    // the correction, which would otherwise hold the image to the former light.
    // The weights are kept and learn on: without a correction, the image follows
    // only as fast as they do.
    float lightingChange = 0.f;
    // Needed for moving objects to keep their history. One Vec3 per pixel: the
    // world position of its surface minus that of the same point of the object
    // in the last frame, zero where nothing moves. The camera does not count.
    // Without it every surface is taken as fixed, and an object that moves by
    // more than about two pixels per frame starts again each time.
    BufferSlice displacement{};
};
// GPU time of each stage of recordLighting, in milliseconds. train covers the
// forward, gradient and backward passes of both networks.
struct QualityTimings {
    float prepare = 0, train = 0, pack = 0, infer = 0, resolve = 0, gather = 0, filter = 0, correct = 0,
          residual = 0;
    float total() const {
        return prepare + train + pack + infer + resolve + gather + filter + correct + residual;
    }
};
// Single queue, frames submitted in the order they are recorded. As for
// VkNdlSession, call beginFrame(slot) once per frame, after the frame that last
// used this slot has completed. With frameSlots of 1, that is the previous one.
// With more, a buffer the host writes for a frame needs one copy per slot.
// Selection and training must use the same per-pixel surfaces in the same frame.
// Destroy the session only once its last frame has completed.
// Memory, besides the networks: 172 bytes per pixel of maxPixels at Half with
// guided weights, 240 at Full. The first recordLighting allocates the share that
// depends on the resolution, up to 108 of them, and later ones enlarge it if the
// scene needs more predictions. It does not shrink.
class VkQualitySession {
  public:
    VkQualitySession(const vk::VkContext&, const QualityConfig&, uint maxPixels, uint maxPoints,
                     const std::filesystem::path& shaderDirectory = {}, uint frameSlots = 1);
    ~VkQualitySession();
    const QualityConfig& config() const;
    vk::VkNetwork& network(uint head);
    uint64_t deviceBytes() const;
    void beginFrame(uint slot = 0);
    uint frameSlots() const;
    // Forget the previous frames, as after a cut. For a change of lighting alone,
    // prefer QualityFrame::lightingChange, which keeps the surface history.
    void resetHistory();
    void recordUpload(VkCommandBuffer, const QualityModel&, uint head, StagingRange);
    // points may exceed maxPoints, up to one per pixel, to trace samples for the correction.
    // displacement: that of QualityFrame, for the same frame.
    void recordSelect(VkCommandBuffer, Extent, BufferSlice surface, BufferSlice indices, uint points,
                      uint frame, bool mixed = true, BufferSlice displacement = {});
    // points == 0 freezes weights. No tracing or training in that path.
    void recordLighting(VkCommandBuffer, const QualityFrame&);
    // The predictions the last frame asked for, as one uint.
    BufferSlice inferenceCount() const;
    // Optional timestamps around the stages of recordLighting. beginFrame reads
    // those of the frame that last used the slot, so timings() lags behind by
    // the number of slots.
    void setProfiling(bool);
    const QualityTimings& timings() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace cyndl
