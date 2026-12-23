// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// CPU Neural Caustics Cache session (cyncc::core), built on cynnl::CpuNetwork.
// Runs 100% headless on CPU (with optional cynnl::IParallelExecutor & host allocator).

#pragma once

#include "cyncc/core/config.hpp"
#include "cyncc/core/density_estimator.hpp"
#include "cyncc/core/records.hpp"
#include "cyncc/core/types.hpp"
#include "cynnl/core/network.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace cyncc {

struct CpuTrainFrameResult {
    DensityResolveStats density{};
    uint32_t stepsExecuted = 0u;
    float lastLoss = 0.0f;
};

class CpuNccSession {
public:
    CpuNccSession() = default;

    [[nodiscard]] static Result<CpuNccSession> create(const NccConfig& config);

    // Online training for one frame:
    //   photons            : caustic photon hits L -> S+ -> D
    //   negativeCandidates : optional visible diffuse surface candidates for zero-target sampling
    //   stepsOverride      : 0 uses config().trainStepsPerFrame
    // When weightsFrozen() is true, performs no training update and returns stepsExecuted = 0.
    [[nodiscard]] Result<CpuTrainFrameResult> trainFrame(std::span<const NccPhotonHit> photons,
                                                         std::span<const NccNegativeSample> negativeCandidates = {},
                                                         uint32_t stepsOverride = 0u);

    // Direct training on pre-resolved inputs [sampleCount * 6] and targets [sampleCount * 3].
    [[nodiscard]] Result<float> trainResolvedBatch(std::span<const float> inputs,
                                                   std::span<const float> targets,
                                                   uint32_t sampleCount,
                                                   uint32_t stepsOverride = 0u);

    // Queries caustic irradiance RGB for a single world-space diffuse point (AABB-culled).
    [[nodiscard]] Vec3 queryIrradiance(const Vec3& worldPos,
                                       const Vec3& surfaceNormal,
                                       bool useEma = true,
                                       cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Batched AABB-culled query of NccQuery[] -> caustic outgoing radiance RGB (remodulated by albedo/pi).
    void queryBatch(std::span<const NccQuery> queries,
                    std::span<Vec3> outRadiance,
                    bool useEma = true,
                    cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Resets the neural cache (e.g. camera cut / scene reset) to fresh weights with `newSeed`
    // (0 = keep config.seed). Resets frameIndex and totalTrainSteps to 0.
    [[nodiscard]] Status resetCache(uint64_t newSeed = 0ull);

    // Taken as they are: validateNccConfig() tells whether a configuration with them is usable.
    void setSpaceParams(const NccSpaceParams& space) noexcept { config_.space = space; }
    void setWeightsFrozen(bool frozen) noexcept { weightsFrozen_ = frozen; }
    [[nodiscard]] bool weightsFrozen() const noexcept { return weightsFrozen_; }

    // Files: the weights with the scene box and the configuration they were learned with (config()).
    //  * loadNetwork() refuses a file from another scene box, another network or a damaged one, and then
    //    changes nothing. It keeps the other settings of the session; a session without a configuration
    //    (default constructor) takes all of them from the file.
    //  * Files of CyNCC 0.1.0 (plain .cynnl) are still read, but do not tell their box: it is not checked.
    //  * readSavedConfig() reads the configuration alone, to create a session (or a VkNccSession) that fits.
    [[nodiscard]] Status saveNetwork(const std::filesystem::path& path) const;
    [[nodiscard]] Status loadNetwork(const std::filesystem::path& path);
    [[nodiscard]] static Result<NccConfig> readSavedConfig(const std::filesystem::path& path);

    // Inspection & accessors (for Vulkan upload/download parity)
    [[nodiscard]] const NccConfig& config() const noexcept { return config_; }
    [[nodiscard]] const NccSpaceParams& spaceParams() const noexcept { return config_.space; }
    [[nodiscard]] uint64_t frameIndex() const noexcept { return frameIndex_; }
    [[nodiscard]] uint64_t totalTrainSteps() const noexcept { return totalTrainSteps_; }
    // Training samples of the last trainFrame() (positives first)
    [[nodiscard]] const DensityResolveOutput& resolvedTrainingPool() const noexcept { return resolvedScratch_; }
    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return *network_; }
    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return *network_; }

private:
    NccConfig config_{};
    std::unique_ptr<cynnl::CpuNetwork> network_;
    struct TemporalProbe {
        NccNegativeSample sample{};
        uint32_t ttl = 0u;
    };

    CpuDensityEstimator estimator_{};
    DensityResolveOutput resolvedScratch_{};
    std::vector<NccNegativeSample> prevFrameCells_; // Unique positive cells of previous frame
    std::vector<TemporalProbe> vacatedProbes_;      // Recently vacated cells (fresh TTL on departure)
    uint64_t frameIndex_ = 0ull;
    uint64_t totalTrainSteps_ = 0ull;
    bool weightsFrozen_ = false;
};

} // namespace cyncc
