// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

// Internal: what the CPU and the GPU distillers do the same way.

#pragma once

#include "cy3dgne/train/distiller.hpp"

#include <vector>

namespace cy3dgne::detail {

// The frames of one training: those of the caller, or the views of the built-in scene.
struct TrainingSet {
    std::vector<SceneFrame> ownedTraining;
    std::vector<SceneFrame> ownedValidation;
    const std::vector<SceneFrame>* training = nullptr;
    const std::vector<SceneFrame>* validation = nullptr; // null: no view was kept apart
};

// Checks the configuration and the frames, and renders the built-in views when `training` is null.
[[nodiscard]] Status prepareTrainingSet(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* training,
    const std::vector<SceneFrame>* validation,
    TrainingSet& out);

// Light of a training step: a multiplier of the scene in [lightMin, lightMax]. The colours only enter
// the features and the loss times exposureScale, so the distillers apply it to exposureScale. 1 at the
// first and the last step, whose losses are reported.
[[nodiscard]] float trainingLight(const DistillConfig& cfg, uint32_t step) noexcept;

// Loss of a step at this light.
[[nodiscard]] EnhancementLossConfig lossAtLight(const EnhancementLossConfig& loss, float light) noexcept;

// Measures the trained model on the validation views (the first training view without them), and fills
// the report and the metrics of the model.
[[nodiscard]] Status evaluateTraining(
    const TrainingSet& set,
    Cy3dgneModel model,
    uint32_t appliedSteps,
    double initialLoss,
    double finalLoss,
    DistillReport& report);

} // namespace cy3dgne::detail
