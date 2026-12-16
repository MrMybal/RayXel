// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/burley.hpp"
#include "cybssrdf/core/features.hpp"
#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <span>

namespace cybssrdf {

struct CpuBssrdfSessionCreateInfo {
    Backend backend = Backend::NeuralCpu; // NeuralCpu or AnalyticalBurley
    uint32_t maxBatchSize = 4096u;
    bool useEmaWeights = true;
    cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32;
};

// Pure C++20 CPU BSSRDF evaluation session (zero Vulkan dependency).
// Uses cynnl::CpuInferWorkspace + cynnl::Vector<T> for zero-allocation steady-state evaluation.
class CpuBssrdfSession {
public:
    CpuBssrdfSession() = default;

    // Creates a neural session referencing an immutable BssrdfModel (model must outlive session)
    // or an analytical Christensen-Burley session (model may be nullptr when backend == AnalyticalBurley).
    [[nodiscard]] static Result<CpuBssrdfSession> create(const BssrdfModel* model,
                                                         const CpuBssrdfSessionCreateInfo& info = {});

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] Backend activeBackend() const noexcept { return backend_; }

    // Evaluates raw decoded BSSRDF parameters for a batch of surface queries.
    [[nodiscard]] Status evalDecodedBatch(std::span<const LocalSurfaceQuery> queries,
                                          std::span<DecodedBssrdfParams> outParams);

    // Evaluates raw decoded BSSRDF parameters directly from pre-packed [sampleCount * 16] features.
    [[nodiscard]] Status evalRawOutputsBatch(std::span<const float> packedFeatures,
                                             std::span<float> outRawOutputs,
                                             uint32_t sampleCount);

    // Mode 1: PathTraceSurrogate single-sample & batch helpers.
    [[nodiscard]] Result<PathTraceSample> samplePathTrace(const LocalSurfaceQuery& query,
                                                          float u0, float u1, float u2, float u3);

    // Mode 2: RealTimeEval single-sample & batch helpers.
    [[nodiscard]] Result<RealTimeEvalResult> evalRealTime(const LocalSurfaceQuery& query);
    [[nodiscard]] Status evalRealTimeBatch(std::span<const LocalSurfaceQuery> queries,
                                           std::span<RealTimeEvalResult> outResults);

private:
    bool valid_ = false;
    Backend backend_ = Backend::NeuralCpu;
    bool useEmaWeights_ = true;
    cynnl::CpuPrecisionMode precision_ = cynnl::CpuPrecisionMode::Fp32;
    const BssrdfModel* model_ = nullptr;
    cynnl::CpuInferWorkspace workspace_;
    Vector<float> featureScratch_;
    Vector<float> rawOutScratch_;
};

} // namespace cybssrdf
