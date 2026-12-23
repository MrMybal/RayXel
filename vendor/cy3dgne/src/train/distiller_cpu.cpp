// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/train/distiller.hpp"
#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/residual.hpp"
#include "distiller_common.hpp"

#include <chrono>
#include <cstdio>
#include <utility>

namespace cy3dgne {

Result<DistillReport> distillOnCpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames,
    const std::vector<SceneFrame>* validationFrames) {
    const auto tStart = std::chrono::steady_clock::now();
    detail::TrainingSet set;
    if (auto st = detail::prepareTrainingSet(cfg, precomputedFrames, validationFrames, set); !st.ok()) return st;
    const std::vector<SceneFrame>& frames = *set.training;

    const std::string resolvedLook = cfg.lookNameOverride.empty()
        ? std::string(lookName(cfg.lookStyle))
        : cfg.lookNameOverride;

    auto modelRes = Cy3dgneModel::createEmpty(
        cfg.preset, cfg.lookStyle, resolvedLook, cfg.learningRate, cfg.seed);
    if (!modelRes.ok()) {
        return modelRes.status();
    }
    Cy3dgneModel model = std::move(modelRes.value());
    model.bounds = cfg.bounds;

    // Pyramid and 48-D features of the current step. They depend on its view and on its light.
    const size_t numViews = frames.size();
    PyramidCpu pyramid;
    std::vector<float> features;
    size_t featuresView = numViews; // none yet
    float featuresLight = 0.0f;

    const size_t maxPixels = frames[0].gbuffer.view().pixelCount();
    std::vector<float> predRawZ(maxPixels * kResidualDim, 0.0f);
    std::vector<float> pseudoTargets(maxPixels * kResidualDim, 0.0f); // scratch (L2 view, unused)
    std::vector<float> outputGrad(maxPixels * kResidualDim, 0.0f);    // exact dL/dz, already / N
    uint32_t appliedSteps = 0u;
    uint32_t skippedSteps = 0u;

    double initialLoss = 0.0;
    double finalLoss = 0.0;

    for (uint32_t step = 0u; step < cfg.trainSteps; ++step) {
        const size_t vIdx = step % numViews;
        const float light = detail::trainingLight(cfg, step);
        auto gview = frames[vIdx].gbuffer.view();
        gview.exposureScale *= light;
        const uint32_t nPixels = static_cast<uint32_t>(gview.pixelCount());
        if (vIdx != featuresView || light != featuresLight) {
            buildGbufferPyramidCpu(gview, pyramid);
            features.resize(gview.pixelCount() * kFeatureDim);
            extractImageFeaturesCpu(gview, pyramid, features);
            featuresView = vIdx;
            featuresLight = light;
        }

        predRawZ.resize(static_cast<size_t>(nPixels) * kResidualDim);
        pseudoTargets.resize(static_cast<size_t>(nPixels) * kResidualDim);
        outputGrad.resize(static_cast<size_t>(nPixels) * kResidualDim);

        // 1. Forward pass with master weights (no EMA) to get current raw z
        model.network.infer(features, predRawZ, nPixels, false, cynnl::CpuPrecisionMode::Fp32, 0u);

        // 2. Exact analytic gradient dL/dz (divided by N)
        const PseudoTargetResult pt = computeEnhancementPseudoTargetsCpu(
            gview,
            pyramid,
            frames[vIdx].teacherHDR,
            predRawZ,
            pseudoTargets,
            outputGrad,
            model.bounds,
            detail::lossAtLight(cfg.loss, light));

        if (step == 0u) {
            initialLoss = pt.totalLoss;
        }
        finalLoss = pt.totalLoss;

        // 3. CyNNL 0.3 output-gradient step (Adam + EMA): the gradient is applied as-is (gradScale 1,
        //    the 1/N is already in outputGrad). Non-finite gradients skip the step (OutOfRange).
        auto stepRes = model.network.trainStepFromOutputGrad(
            features, outputGrad, nPixels, 0u, 1.0f, static_cast<float>(pt.totalLoss));
        if (stepRes.ok()) {
            ++appliedSteps;
        } else if (stepRes.status().code == cynnl::StatusCode::OutOfRange) {
            ++skippedSteps;
        } else {
            return stepRes.status();
        }

        if (cfg.verbose && (step == 0u || (step + 1u) % 50u == 0u || step + 1u == cfg.trainSteps)) {
            std::printf("[cy3dgne-train CPU] step %4u/%u | loss=%.5f (color=%.5f grad=%.5f reg=%.5f)\n",
                        step + 1u, cfg.trainSteps, pt.totalLoss, pt.colorLoss, pt.gradLoss, pt.regLoss);
        }
    }

    if (cfg.verbose && skippedSteps > 0u) {
        std::printf("[cy3dgne-train CPU] %u step(s) skipped (non-finite gradients)\n", skippedSteps);
    }
    model.network.syncDerivedWeights();

    DistillReport report{};
    if (auto st = detail::evaluateTraining(set, std::move(model), appliedSteps, initialLoss, finalLoss, report); !st.ok()) {
        return st;
    }
    report.elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    report.activeBackendName = "CPU (C++20)";
    return report;
}

#if !CY3DGNE_HAS_VULKAN
Result<DistillReport> distillOnGpu(
    const DistillConfig&,
    const std::vector<SceneFrame>*,
    const std::vector<SceneFrame>*) {
    return Status::error(StatusCode::Unsupported, "Cy3DGNE was built with CY3DGNE_ENABLE_VULKAN=OFF");
}
#endif

Result<DistillReport> distillModel(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames,
    const std::vector<SceneFrame>* validationFrames) {
    if (cfg.backend == DistillBackend::Cpu) {
        return distillOnCpu(cfg, precomputedFrames, validationFrames);
    }
#if CY3DGNE_HAS_VULKAN
    if (cfg.backend == DistillBackend::Gpu) {
        return distillOnGpu(cfg, precomputedFrames, validationFrames);
    }
    auto gpuRes = distillOnGpu(cfg, precomputedFrames, validationFrames);
    if (gpuRes.ok()) {
        return gpuRes;
    }
    if (cfg.verbose) {
        std::printf("[cy3dgne-train] GPU backend unavailable (%s); falling back to CPU.\n",
                    gpuRes.status().message.c_str());
    }
    return distillOnCpu(cfg, precomputedFrames, validationFrames);
#else
    if (cfg.backend == DistillBackend::Gpu) {
        return Status::error(StatusCode::Unsupported, "GPU distillation requested but Vulkan is disabled");
    }
    return distillOnCpu(cfg, precomputedFrames, validationFrames);
#endif
}

} // namespace cy3dgne
