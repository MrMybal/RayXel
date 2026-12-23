// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "distiller_common.hpp"

#include "cy3dgne/core/residual.hpp"
#include "cy3dgne/core/session_cpu.hpp"
#include "cy3dgne/train/training_pair.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <string>
#include <utility>

namespace cy3dgne {

Status validateDistillConfig(const DistillConfig& cfg) {
    if (static_cast<uint32_t>(cfg.preset) > static_cast<uint32_t>(ModelPreset::Ultra)) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: invalid preset");
    }
    if (static_cast<uint32_t>(cfg.lookStyle) > static_cast<uint32_t>(LookStyle::MoodyNoir)) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: invalid lookStyle");
    }
    constexpr uint32_t kMaxDim = 16384u;
    if (cfg.width == 0u || cfg.height == 0u || cfg.width > kMaxDim || cfg.height > kMaxDim) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: width/height must be in [1, 16384]");
    }
    if (cfg.trainSteps == 0u) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: trainSteps must be >= 1");
    }
    if (!std::isfinite(cfg.learningRate) || !(cfg.learningRate > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: learningRate must be finite and > 0");
    }
    // Also false for NaN.
    if (!(cfg.lightMin >= kMinTrainingLight && cfg.lightMin <= 1.0f && cfg.lightMax >= 1.0f &&
          cfg.lightMax <= kMaxTrainingLight)) {
        return Status::error(StatusCode::InvalidArgument,
                             "DistillConfig: lightMin must be in [1e-4, 1] and lightMax in [1, 1e4]");
    }
    if (auto st = validateResidualBounds(cfg.bounds); !st.ok()) return st;
    return validateEnhancementLossConfig(cfg.loss);
}

Status validateTrainingFrames(const std::vector<SceneFrame>& frames) {
    if (frames.empty()) {
        return Status::error(StatusCode::InvalidArgument, "No training frames available");
    }
    for (const SceneFrame& f : frames) {
        const auto v = f.gbuffer.view();
        if (!v.valid() || v.width != f.width || v.height != f.height ||
            f.teacherHDR.size() != v.pixelCount()) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Training frame: G-buffer / teacher sizes do not match width x height");
        }
        if (!isValidExposureScale(v.exposureScale * kMinTrainingLight) ||
            !isValidExposureScale(v.exposureScale * kMaxTrainingLight)) {
            return Status::error(StatusCode::InvalidArgument, "Training frame: exposureScale is too extreme");
        }
        for (size_t i = 0u; i < f.teacherHDR.size(); ++i) {
            const Float4& t = f.teacherHDR[i];
            if (v.baseColorHDR[i].w > 0.0f && !(std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z))) {
                return Status::error(StatusCode::InvalidArgument,
                                     "Training frame: the reference has values that are not finite "
                                     "(see excludeInvalidReference)");
            }
        }
    }
    return Status::success();
}

namespace detail {

namespace {

[[nodiscard]] SceneFrame renderView(const DistillConfig& cfg, float timeSec, uint64_t seed) {
    SceneRenderConfig sc{};
    sc.width = cfg.width;
    sc.height = cfg.height;
    sc.teacherSpp = cfg.teacherSpp;
    sc.maxBounces = 4u;
    sc.lookStyle = cfg.lookStyle;
    sc.seed = seed;
    sc.timeSec = timeSec;
    sc.prevTimeSec = (timeSec == 0.0f) ? 0.0f : timeSec - 0.05f;
    sc.renderTeacher = true;
    return renderShowcaseScene(sc);
}

// Mean over the views. A mask without any pixel in a view leaves its metric at its default value: that
// view does not count for it.
[[nodiscard]] QualityMetrics averageMetrics(std::span<const QualityMetrics> views) noexcept {
    auto mean = [&](double QualityMetrics::*field, bool skipZero, double none) noexcept {
        double sum = 0.0;
        size_t count = 0u;
        for (const QualityMetrics& m : views) {
            if (skipZero && m.*field == 0.0) continue;
            sum += m.*field;
            ++count;
        }
        return count > 0u ? sum / static_cast<double>(count) : none;
    };
    QualityMetrics out{};
    out.mseGlobal = mean(&QualityMetrics::mseGlobal, false, 0.0);
    out.relMseGlobal = mean(&QualityMetrics::relMseGlobal, false, 0.0);
    out.psnrGlobalDb = mean(&QualityMetrics::psnrGlobalDb, false, 0.0);
    out.ssimGlobal = mean(&QualityMetrics::ssimGlobal, false, 0.0);
    out.psnrSssDb = mean(&QualityMetrics::psnrSssDb, true, 0.0);
    out.psnrContactDb = mean(&QualityMetrics::psnrContactDb, true, 0.0);
    out.checkerSharpnessPred = mean(&QualityMetrics::checkerSharpnessPred, true, 0.0);
    out.checkerSharpnessTeacher = mean(&QualityMetrics::checkerSharpnessTeacher, true, 0.0);
    if (out.checkerSharpnessTeacher > 0.0) {
        out.checkerSharpnessRatio = out.checkerSharpnessPred / std::max(out.checkerSharpnessTeacher, 1e-6);
    }
    return out;
}

[[nodiscard]] QualityMetrics measure(const SceneFrame& f, std::span<const Float4> image) {
    return evaluateQualityMetrics(image, f.teacherHDR, f.width, f.height, f.sssMask, f.contactMask, f.checkerMask,
                                  f.gbuffer.exposureScale);
}

} // namespace

Status prepareTrainingSet(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* training,
    const std::vector<SceneFrame>* validation,
    TrainingSet& out) {
    if (auto st = validateDistillConfig(cfg); !st.ok()) return st;
    if (training != nullptr) {
        out.training = training;
    } else {
        const uint32_t views = std::max(cfg.viewCount, 1u);
        for (uint32_t v = 0u; v < views; ++v) {
            out.ownedTraining.push_back(
                renderView(cfg, static_cast<float>(v) * 0.85f, cfg.seed + static_cast<uint64_t>(v) * 10007ull));
        }
        out.training = &out.ownedTraining;
        if (validation == nullptr) {
            // Before time 0: the camera is on the side that the first training views do not show.
            out.ownedValidation.push_back(renderView(cfg, -0.9f, cfg.seed ^ 0x5bd1e995ull));
            out.validation = &out.ownedValidation;
        }
    }
    if (validation != nullptr) out.validation = validation;
    if (auto st = validateTrainingFrames(*out.training); !st.ok()) return st;
    return out.validation != nullptr ? validateTrainingFrames(*out.validation) : Status::success();
}

float trainingLight(const DistillConfig& cfg, uint32_t step) noexcept {
    if (step == 0u || step + 1u >= cfg.trainSteps || !(cfg.lightMin < cfg.lightMax)) return 1.0f;
    // Golden ratio sequence: any run of consecutive steps covers the range evenly, on a log scale.
    const double phase = static_cast<double>(step) * 0.6180339887498949 + static_cast<double>(cfg.seed % 1024u) / 1024.0;
    const double u = phase - std::floor(phase);
    const double lo = std::log(static_cast<double>(cfg.lightMin));
    const double hi = std::log(static_cast<double>(cfg.lightMax));
    return static_cast<float>(std::exp(lo + (hi - lo) * u));
}

EnhancementLossConfig lossAtLight(const EnhancementLossConfig& loss, float light) noexcept {
    // relEpsilon is a brightness: left as it is, a scene 100 times darker would hardly count. Scaled by
    // the whole light, its gradients would dominate the others. The fourth root gave the best images
    // from x0.01 to x100 on a view that was not learned.
    EnhancementLossConfig out = loss;
    out.relEpsilon = loss.relEpsilon * std::sqrt(std::sqrt(light));
    return out;
}

Status evaluateTraining(
    const TrainingSet& set,
    Cy3dgneModel model,
    uint32_t appliedSteps,
    double initialLoss,
    double finalLoss,
    DistillReport& report) {
    CpuEnhancerSession session;
    if (auto st = session.setModel(0u, std::move(model)); !st.ok()) return st;

    std::vector<Float4> image;
    auto run = [&](const SceneFrame& f, EnhancerBackend backend, QualityMetrics& out) -> Status {
        EnhanceParams p{};
        p.backend = backend;
        p.modelA = 0u;
        p.useEmaWeights = true;
        p.temporal.enabled = false;
        const auto view = f.gbuffer.view();
        image.resize(view.pixelCount());
        if (auto st = session.enhance(view, image, p); !st.ok()) return st;
        out = measure(f, image);
        return Status::success();
    };

    const SceneFrame& firstTraining = set.training->front();
    if (auto st = run(firstTraining, EnhancerBackend::CpuRef, report.neuralTrainingView); !st.ok()) return st;

    const std::span<const SceneFrame> views = set.validation != nullptr
        ? std::span<const SceneFrame>(*set.validation)
        : std::span<const SceneFrame>(&firstTraining, 1u);
    std::vector<QualityMetrics> raster(views.size()), analytical(views.size()), neural(views.size());
    for (size_t v = 0u; v < views.size(); ++v) {
        raster[v] = measure(views[v], views[v].gbuffer.baseColorHDR);
        if (auto st = run(views[v], EnhancerBackend::Analytical, analytical[v]); !st.ok()) return st;
        if (auto st = run(views[v], EnhancerBackend::CpuRef, neural[v]); !st.ok()) return st;
    }
    report.baselineRaster = averageMetrics(raster);
    report.analyticalBaseline = averageMetrics(analytical);
    report.neuralEnhanced = averageMetrics(neural);
    report.validationViewCount = set.validation != nullptr ? static_cast<uint32_t>(views.size()) : 0u;
    report.initialLoss = initialLoss;
    report.finalLoss = finalLoss;

    report.model = std::move(*session.takeModel(0u));
    DistillationMetrics& m = report.model.metrics;
    m.trainSteps = appliedSteps;
    m.finalLoss = static_cast<float>(finalLoss);
    m.psnrGlobalDb = static_cast<float>(report.neuralEnhanced.psnrGlobalDb);
    m.ssimGlobal = static_cast<float>(report.neuralEnhanced.ssimGlobal);
    m.psnrSssDb = static_cast<float>(report.neuralEnhanced.psnrSssDb);
    m.psnrContactDb = static_cast<float>(report.neuralEnhanced.psnrContactDb);
    m.checkerSharpnessRatio = static_cast<float>(report.neuralEnhanced.checkerSharpnessRatio);
    return Status::success();
}

} // namespace detail

} // namespace cy3dgne
