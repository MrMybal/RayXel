// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/network.hpp"
#include "cynrc/core/config.hpp"
#include "cynrc/core/math.hpp"
#include "cynrc/core/records.hpp"
#include "cynrc/core/scene_change.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynrc {

// Seed of training step `step` of frame `frameIndex` for the reservoir gather (cynnl::gatherIndex),
// shared by CpuNrcSession::resolveAndTrain and VkNrcSession::recordTrain.
[[nodiscard]] constexpr uint64_t nrcTrainBatchSeed(uint64_t frameIndex, uint32_t step) noexcept {
    return (frameIndex << 32u) | step;
}

struct NrcTrainStats {
    uint32_t resolvedSamples = 0u;
    uint32_t bootstrapQueries = 0u;
    uint32_t stepsExecuted = 0u;     // optimizer steps applied this frame (empty / non-finite steps are skipped)
    float lastLoss = 0.0f;
    uint64_t totalTrainSteps = 0ull; // optimizer steps applied since creation / reset
};

struct ResolvedTrainingData {
    std::vector<float> inputs;   // count * kNrcInputDim
    std::vector<float> targets;  // count * kNrcOutputDim
    uint32_t sampleCount = 0u;
    uint32_t bootstrapCount = 0u;
};

// Complete CPU Neural Radiance Cache session (headless CI & GPU numerical parity reference).
class CpuNrcSession {
public:
    static Result<CpuNrcSession> create(const NrcConfig& cfg);

    // Mode 1 equivalent on CPU: batch-resolve NrcQuery[] using EMA (or train) weights
    // and accumulate throughput * remod(pred) into hdrFramebuffer[query.pixelIndex].
    void resolveQueries(std::span<const NrcQuery> queries,
                        std::span<Vec3> hdrFramebuffer,
                        bool useEma = true,
                        cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32) const;

    // Mode 2 equivalent on CPU: direct single-surface cache query (returns remodulated scattered radiance).
    [[nodiscard]] Vec3 querySurface(const NrcSurfaceSample& sample,
                                    bool useEma = true,
                                    cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32) const;

    // Batched surface query returning demodulated or remodulated radiance (used by Raster GI parity)
    void querySurfaces(std::span<const NrcSurfaceSample> samples,
                       std::span<Vec3> outRadiance,
                       bool remodulate = true,
                       bool useEma = true,
                       cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32) const;

    // Self-training Pass A+B+C only (without running optimizer):
    // Evaluates EMA cache on terminal vertices (when allowBootstrap is true), walks suffixes backward,
    // demodulates by reflectance, sanitizes NaN/Inf and clamps HDR fireflies.
    [[nodiscard]] ResolvedTrainingData resolveTrainingTargets(std::span<const NrcTrainRecord> records,
                                                              std::span<const NrcTrainVertex> vertices,
                                                              bool allowBootstrap = true) const;

    // Full online self-training step: resolveTrainingTargets -> CyNNL trainStepGather (deterministic
    // reservoir mini-batches, identical to the GPU GatherKernel rule)
    NrcTrainStats resolveAndTrain(std::span<const NrcTrainRecord> records,
                                  std::span<const NrcTrainVertex> vertices,
                                  uint32_t stepsOverride = 0u);

    // Tells the session that the lighting or the geometry changed: the next `frames` calls of
    // resolveAndTrain react, so the cache forgets the old light in a few frames instead of some tens (see
    // scene_change.hpp). `intensity` in (0, 1]: 1 for a light switched on or off, less for a small change.
    // A call during a reaction extends it; an invalid argument returns an error and does nothing.
    Status notifySceneChange(float intensity = 1.0f, uint32_t frames = 8u);

    // Clean cache reset (scene cut / camera teleportation); ends a reaction in progress
    Status resetCache(uint64_t newSeed = 0ull);

    // Update scene space parameters dynamically (e.g. moving AABB). Parameters that validateSpaceParams
    // refuses return its error and leave the session unchanged.
    Status setSpaceParams(const NrcSpaceParams& params);

    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return network_; }
    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return network_; }
    [[nodiscard]] const NrcConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const NrcSpaceParams& spaceParams() const noexcept { return space_; }
    [[nodiscard]] uint64_t frameIndex() const noexcept { return frameIndex_; }
    [[nodiscard]] const NrcSceneReaction& sceneReaction() const noexcept { return reaction_; }
    // Optimizer steps applied by the cache network (its MLP step counter): steps without samples or
    // with non-finite gradients are not counted.
    [[nodiscard]] uint64_t totalTrainSteps() const noexcept;

private:
    NrcConfig cfg_{};
    NrcSpaceParams space_{};
    cynnl::CpuNetwork network_;
    uint64_t frameIndex_ = 0ull;
    NrcSceneReaction reaction_{};
};

} // namespace cynrc
