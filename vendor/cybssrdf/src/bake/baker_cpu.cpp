// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/bake/baker.hpp"

#include "cybssrdf/core/loss.hpp"
#include "cybssrdf/core/random_walk.hpp"

#include <chrono>
#include <cstdio>

namespace cybssrdf {

Result<BakeResult> bakeCpu(const BakeConfig& cfg) {
    if (cfg.steps == 0u || cfg.batchSize == 0u || cfg.walksPerSample == 0u) {
        return Status::error(StatusCode::InvalidArgument, "bakeCpu: steps, batchSize, walksPerSample must be > 0");
    }

    auto modelRes = BssrdfModel::create(cfg.preset, cfg.material, cfg.seed, cfg.learningRate);
    if (!modelRes.ok()) {
        return modelRes.status();
    }
    BssrdfModel model = std::move(modelRes.value());

    Vector<float> features(static_cast<size_t>(cfg.batchSize) * kFeatureDim);
    Vector<BssrdfTrainTarget> targets(cfg.batchSize);
    Vector<float> rawOut(static_cast<size_t>(cfg.batchSize) * kOutputDim);
    Vector<float> dLdOut(static_cast<size_t>(cfg.batchSize) * kOutputDim);

    auto wsRes = cynnl::CpuInferWorkspace::create(model.network(), cfg.batchSize);
    if (!wsRes.ok()) {
        return wsRes.status();
    }
    cynnl::CpuInferWorkspace ws = std::move(wsRes.value());

    const auto tStart = std::chrono::steady_clock::now();
    float initialLoss = 0.0f;
    BssrdfLossBreakdown lastBreakdown{};

    for (uint32_t step = 0u; step < cfg.steps; ++step) {
        const uint64_t stepSeed = cfg.seed ^ (static_cast<uint64_t>(step + 1u) * 0x9e3779b97f4a7c15ull);
        generateRandomWalkBatchCpu(cfg.material, cfg.batchSize, cfg.walksPerSample,
                                   stepSeed, features, targets, cfg.rwConfig);

        // Forward pass on master weights (not EMA) for gradient computation
        if (auto st = model.network().infer(features, rawOut, cfg.batchSize, ws,
                                            /*useEmaWeights=*/false, 0u, cynnl::CpuPrecisionMode::Fp32);
            !st.ok()) {
            return st;
        }

        // Exact analytical loss + dL/dOutput (already scaled by 1 / batchSize)
        lastBreakdown = computeBatchLossAndGrad(rawOut, targets, dLdOut, cfg.batchSize,
                                                cfg.lossWeights, model.metadata().decode);
        if (step == 0u) {
            initialLoss = lastBreakdown.total;
        }

        // CyNNL 0.4.0 host-gradient training step
        auto stepRes = model.network().trainStepFromOutputGrad(
            features, dLdOut, cfg.batchSize, 0u, /*gradScale=*/1.0f, lastBreakdown.total);
        if (!stepRes.ok()) {
            return stepRes.status();
        }

        if (cfg.logInterval > 0u && (((step + 1u) % cfg.logInterval) == 0u || step + 1u == cfg.steps)) {
            std::printf("[bake-cpu] step %4u/%u  loss=%.5f (nll=%.4f front=%.4f back=%.4f far=%.4f energy=%.5f)\n",
                        step + 1u, cfg.steps, lastBreakdown.total, lastBreakdown.nll,
                        lastBreakdown.frontRelL2, lastBreakdown.backRelL2, lastBreakdown.farRelL2,
                        lastBreakdown.energyPenalty);
        }
    }

    const auto tEnd = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(tEnd - tStart).count();

    model.metadata().trainSteps = cfg.steps;
    model.metadata().finalLoss = lastBreakdown.total;
    model.metadata().finalNll = lastBreakdown.nll;
    model.metadata().finalFrontRelL2 = lastBreakdown.frontRelL2;
    model.metadata().finalBackRelL2 = lastBreakdown.backRelL2;

    BakeResult res{};
    res.model = std::move(model);
    res.stats.usedBackend = BakeBackend::Cpu;
    res.stats.deviceName = "CPU (C++20)";
    res.stats.stepsCompleted = cfg.steps;
    res.stats.totalWalksTraced = static_cast<uint64_t>(cfg.steps) * cfg.batchSize * cfg.walksPerSample;
    res.stats.elapsedSeconds = elapsed;
    res.stats.walksPerSecond = (elapsed > 1e-9) ? (static_cast<double>(res.stats.totalWalksTraced) / elapsed) : 0.0;
    res.stats.initialLoss = initialLoss;
    res.stats.finalLoss = lastBreakdown.total;
    res.stats.finalBreakdown = lastBreakdown;
    return res;
}

#if !CYBSSRDF_HAS_VULKAN
Result<BakeResult> bakeGpu(const BakeConfig&) {
    return Status::error(StatusCode::Unsupported,
                         "bakeGpu: CyBSSRDF was built with CYBSSRDF_ENABLE_VULKAN=OFF");
}
#endif

Result<BakeResult> bakeModel(const BakeConfig& cfg) {
    if (cfg.backend == BakeBackend::Cpu) {
        return bakeCpu(cfg);
    }
    if (cfg.backend == BakeBackend::Gpu) {
        return bakeGpu(cfg);
    }
    // Auto: prefer GPU when compiled with Vulkan and device is available, else CPU
#if CYBSSRDF_HAS_VULKAN
    auto gpuRes = bakeGpu(cfg);
    if (gpuRes.ok()) {
        return gpuRes;
    }
#endif
    return bakeCpu(cfg);
}

} // namespace cybssrdf
