// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/random_walk.hpp"
#include "cybssrdf/core/types.hpp"

#include <span>

namespace cybssrdf {

// Weights for the combined CyBSSRDF loss (identical on CPU and GPU Slang kernel):
//   L = wNll * L_nll + wFront * L_relL2_front + wBack * L_relL2_back
//     + wFar * L_relL2_far + wEnergy * L_energy + wOrder * L_order
// The L_relL2 terms are relative squared errors whose minimum is the mean of noisy targets (see loss.cpp).
struct BssrdfLossWeights {
    float wNll = 0.25f;
    float wFront = 1.0f;
    float wBack = 1.5f;      // Emphasize thin backlit accuracy where analytical dipoles fail
    float wFar = 0.5f;       // Chromatic near/far lobe separation
    float wEnergy = 4.0f;    // Energy conservation penalty max(0, albedo_eff - energyCap)^2
    float wOrder = 0.02f;    // Gentle lobe ordering: sigma0 <= sigma1
    float relL2Eps = 0.15f;  // Epsilon of the relative errors: value^2 + eps (balanced for 0..1 backlit targets)
    float uvClamp = 8.0f;    // Clamp extreme outlier walk offsets for NLL stability
};

struct BssrdfLossBreakdown {
    float total = 0.0f;
    float nll = 0.0f;
    float frontRelL2 = 0.0f;
    float backRelL2 = 0.0f;
    float farRelL2 = 0.0f;
    float energyPenalty = 0.0f;
    float orderPenalty = 0.0f;
};

// Computes exact loss and analytical gradient dL/d(rawOutput[0..15]) for a single sample.
[[nodiscard]] BssrdfLossBreakdown computeSampleLossAndGrad(std::span<const float, kOutputDim> rawOutput,
                                                           const BssrdfTrainTarget& target,
                                                           std::span<float, kOutputDim> outGrad,
                                                           const BssrdfLossWeights& weights = {},
                                                           const DecodeConstants& dc = {}) noexcept;

// Computes mean batch loss and per-sample dL/dOutput scaled by 1/sampleCount (ready for CyNNL
// CpuNetwork::trainStepFromOutputGrad with gradScale = 1.0f). Uses cynnl::parallelFor.
[[nodiscard]] BssrdfLossBreakdown computeBatchLossAndGrad(std::span<const float> rawOutputs,
                                                          std::span<const BssrdfTrainTarget> targets,
                                                          std::span<float> outGrads,
                                                          uint32_t sampleCount,
                                                          const BssrdfLossWeights& weights = {},
                                                          const DecodeConstants& dc = {});

struct GradCheckResult {
    bool passed = false;
    float maxAbsError = 0.0f;
    float maxRelError = 0.0f;
    uint32_t worstIndex = 0u;
};

// Verifies analytical dL/dOutput of computeSampleLossAndGrad against central finite differences.
[[nodiscard]] GradCheckResult checkLossGradFiniteDiff(std::span<const float, kOutputDim> rawOutput,
                                                      const BssrdfTrainTarget& target,
                                                      float eps = 1e-3f,
                                                      float maxAllowedRelErr = 1e-2f,
                                                      const BssrdfLossWeights& weights = {},
                                                      const DecodeConstants& dc = {}) noexcept;

} // namespace cybssrdf
