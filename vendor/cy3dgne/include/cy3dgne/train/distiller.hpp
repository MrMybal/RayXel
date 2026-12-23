// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/model.hpp"
#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cy3dgne {

enum class DistillBackend : uint8_t {
    Auto = 0u,
    Gpu  = 1u,
    Cpu  = 2u
};

// Range accepted for DistillConfig::lightMin / lightMax.
inline constexpr float kMinTrainingLight = 1.0e-4f;
inline constexpr float kMaxTrainingLight = 1.0e4f;

struct DistillConfig {
    DistillBackend backend = DistillBackend::Auto;
    ModelPreset preset = ModelPreset::Balanced;
    LookStyle lookStyle = LookStyle::PhotorealPT;
    std::string lookNameOverride;

    uint32_t width = 128u;
    uint32_t height = 96u;
    uint32_t teacherSpp = 128u;
    uint32_t viewCount = 3u;     // Multi-view camera angles for generalization
    uint32_t trainSteps = 2000u;
    float learningRate = 4e-3f;
    uint64_t seed = 42ull;
    // Light of the scene during the training: every step multiplies it (G-buffer colour and reference)
    // by a value between the two, evenly spread on a log scale, at a constant exposureScale. The model
    // then stays correct when the exposure of the host is late or missing. 1 and 1 = no variation.
    float lightMin = 0.01f;
    float lightMax = 100.0f;
    int32_t gpuDeviceIndex = -1; // -1 = auto discrete GPU
    // GPU distillation: folder of Cy3DGNE's SPIR-V (<name>.spv, cy3dgne::vk::SpirvLibrary). Empty =
    // the SPIR-V embedded in cy3dgne_vk (required when it is built with CY3DGNE_EMBED_SPIRV=OFF).
    std::string spirvDirectory;

    ResidualBounds bounds{};
    EnhancementLossConfig loss{};
    bool verbose = false;
};

struct DistillReport {
    Cy3dgneModel model;
    // Mean over the validation views, which the training never sees. validationViewCount = 0: no
    // validation view was given with precomputed training frames; the metrics are then those of the
    // first training view and say nothing about new images.
    uint32_t validationViewCount = 0u;
    QualityMetrics baselineRaster{};
    QualityMetrics analyticalBaseline{};
    QualityMetrics neuralEnhanced{};
    QualityMetrics neuralTrainingView{}; // the first training view: far above neuralEnhanced = overfitting
    // Losses of the first and of the last step, both at the light of the frames
    double initialLoss = 0.0;
    double finalLoss = 0.0;
    double elapsedSec = 0.0;
    std::string activeBackendName;
};

// Argument checks shared by both distillers (called by them before any work):
//   config: valid enums, 1 <= width/height <= 16384, trainSteps >= 1, finite learningRate > 0,
//           1e-4 <= lightMin <= 1 <= lightMax <= 1e4, validateResidualBounds(bounds),
//           validateEnhancementLossConfig(loss);
//   frames: non-empty, each G-buffer valid, the teacher image of the same size and finite wherever
//           baseColorHDR.w > 0 (see excludeInvalidReference in training_pair.hpp).
[[nodiscard]] Status validateDistillConfig(const DistillConfig& cfg);
[[nodiscard]] Status validateTrainingFrames(const std::vector<SceneFrame>& frames);

// precomputedFrames: the frames to learn (null: viewCount views of the built-in scene, and one other view
// for the validation). Pairs written by an engine: loadTrainingPairs() in training_pair.hpp.
// validationFrames: frames to measure, never learned. Take them from other places than the training
// frames: the neighbour frame of a sequence is almost a training frame.

// Pure C++20 CPU distillation (always available, zero Vulkan)
[[nodiscard]] Result<DistillReport> distillOnCpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr,
    const std::vector<SceneFrame>* validationFrames = nullptr);

// GPU Vulkan Compute distillation (available when CY3DGNE_HAS_VULKAN == 1)
[[nodiscard]] Result<DistillReport> distillOnGpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr,
    const std::vector<SceneFrame>* validationFrames = nullptr);

// Auto-dispatch (GPU if available & requested, otherwise CPU)
[[nodiscard]] Result<DistillReport> distillModel(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr,
    const std::vector<SceneFrame>* validationFrames = nullptr);

} // namespace cy3dgne
