// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynrc/core/records.hpp"
#include "cynrc/core/types.hpp"

#include <cstdint>

namespace cynrc {

// Scale of the output layer weights at initialization (cynnl::MlpConfig::outputLayerInitScale).
inline constexpr float kNrcOutputLayerInitScale = 0.05f;

enum class NrcPreset : uint8_t {
    Ultra = 0,     // HashGrid3D 12L x 2F + SH3 + SH3 + OneBlob8 + Id6 -> MLP 4x64 (paddedIn=64, W64 CoopMat)
    Balanced = 1,  // HashGrid3D 10L x 2F + SH3 + SH2 + OneBlob8 + Id6 -> MLP 3x64 (paddedIn=48, W64 CoopMat)
    Lite = 2       // TriangleWave (or HashGrid3D 8L) + SH2 + Id3 + OneBlob4 + Id3 -> MLP 2x32 (paddedIn=32)
};

struct NrcConfig {
    NrcPreset preset = NrcPreset::Balanced;
    bool liteUseHashGrid = false;              // For Lite preset: false = TriangleWave, true = HashGrid3D 8L x 2F

    // Scene normalization & radiometry
    Vec3 aabbMin{-1.0f, -1.0f, -1.0f};
    Vec3 aabbMax{ 1.0f,  1.0f,  1.0f};
    SpaceMappingMode spaceMapping = SpaceMappingMode::AabbLinear;
    float contractionRadius = 1.0f;

    bool enableReflectanceFactorization = true;
    bool cacheIndirectOnly = false;            // false = total radiance (PT NRC), true = pure indirect GI (Raster GI)
    float demodEpsilon = 1e-2f;
    float maxTrainRadiance = 100.0f;

    // Area / Spread path termination heuristic (Mueller et al. SIGGRAPH 2021)
    float spreadTerminationC = 0.01f;
    float trainSpreadTerminationC = 0.01f;

    // Self-training & online optimization
    uint32_t maxSuffixBounces = 4u;
    uint32_t trainBatchSize = 16384u;
    uint32_t trainStepsPerFrame = 2u;
    uint32_t bootstrapMinTrainSteps = 1u;       // Skip cache bootstrap until cache has trained >= N steps

    // CyNNL optimizer & EMA parameters
    float learningRate = 1e-2f;
    float encodingLearningRate = 2e-2f;
    float weightDecay = 1e-6f;
    float lossEpsilon = 1e-2f;
    float lossScale = 128.0f;
    bool enableEma = true;
    float emaDecay = 0.99f;
    bool emaBiasCorrectedWarmup = true;
    cynnl::Activation outputActivation = cynnl::Activation::None;
    uint64_t seed = 42ull;

    // Convenience builders for the 3 standard presets
    [[nodiscard]] static NrcConfig makePreset(NrcPreset preset,
                                              Vec3 sceneMin = {-1.0f, -1.0f, -1.0f},
                                              Vec3 sceneMax = { 1.0f,  1.0f,  1.0f});

    // Convert spatial & radiometric fields to GPU-ready std430 struct
    [[nodiscard]] NrcSpaceParams toSpaceParams() const noexcept;
};

[[nodiscard]] Status validateNrcConfig(const NrcConfig& cfg);
// The rules of the fields of NrcSpaceParams (finite, non-empty scene box, known mapping mode, positive
// radius, epsilon and radiance limit): part of validateNrcConfig, and checked by setSpaceParams.
[[nodiscard]] Status validateSpaceParams(const NrcSpaceParams& space);
[[nodiscard]] cynnl::NetworkConfig buildCynnlNetworkConfig(const NrcConfig& cfg);

} // namespace cynrc
