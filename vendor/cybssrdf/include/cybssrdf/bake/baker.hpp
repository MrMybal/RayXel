// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/loss.hpp"
#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/random_walk.hpp"
#include "cybssrdf/core/types.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace cybssrdf {

enum class BakeBackend : uint32_t {
    Auto = 0,
    Cpu = 1,
    Gpu = 2
};

struct BakeConfig {
    BakeBackend backend = BakeBackend::Auto;
    ModelPreset preset = ModelPreset::Balanced;
    MaterialPreset material = MaterialPreset::Universal;
    uint32_t steps = 400u;
    uint32_t batchSize = 4096u;
    uint32_t walksPerSample = 32u;
    float learningRate = 3e-3f;
    uint64_t seed = 42ull;
    BssrdfLossWeights lossWeights{};
    RandomWalkConfig rwConfig{};
    std::string deviceFilter;   // Optional substring for Vulkan device selection (GPU baker)
    std::string spirvDirectory; // Optional .spv directory when CYBSSRDF_EMBED_SPIRV=OFF
    uint32_t logInterval = 0u;  // 0 = silent
};

struct BakeStats {
    BakeBackend usedBackend = BakeBackend::Cpu;
    std::string deviceName;
    uint32_t stepsCompleted = 0u;
    uint64_t totalWalksTraced = 0ull;
    double elapsedSeconds = 0.0;
    double walksPerSecond = 0.0;
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    BssrdfLossBreakdown finalBreakdown{};
};

struct BakeResult {
    BssrdfModel model;
    BakeStats stats{};
};

// Pure C++20 CPU baker using exact CPU Random-Walk + CyNNL CpuNetwork::trainStepFromOutputGrad.
[[nodiscard]] Result<BakeResult> bakeCpu(const BakeConfig& cfg);

// GPU baker using Slang Random-Walk + CyNNL VkNetwork split forward/backward.
// When CYBSSRDF_HAS_VULKAN == 0, returns StatusCode::Unsupported.
[[nodiscard]] Result<BakeResult> bakeGpu(const BakeConfig& cfg);

// Auto-dispatches GPU when available and requested, falling back cleanly to CPU.
[[nodiscard]] Result<BakeResult> bakeModel(const BakeConfig& cfg);

} // namespace cybssrdf
