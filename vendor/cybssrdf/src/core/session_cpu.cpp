// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/session_cpu.hpp"

#include <algorithm>

namespace cybssrdf {

Result<CpuBssrdfSession> CpuBssrdfSession::create(const BssrdfModel* model,
                                                  const CpuBssrdfSessionCreateInfo& info) {
    if (info.maxBatchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "CpuBssrdfSession: maxBatchSize must be > 0");
    }

    CpuBssrdfSession s;
    s.backend_ = info.backend;
    s.useEmaWeights_ = info.useEmaWeights;
    s.precision_ = info.precision;

    if (info.backend == Backend::AnalyticalBurley) {
        s.model_ = model;
        s.valid_ = true;
        return s;
    }

    if (info.backend != Backend::NeuralCpu && info.backend != Backend::NeuralAuto) {
        return Status::error(StatusCode::InvalidArgument,
                             "CpuBssrdfSession: unsupported backend (use NeuralCpu or AnalyticalBurley)");
    }
    if (!model || !model->valid()) {
        return Status::error(StatusCode::InvalidArgument,
                             "CpuBssrdfSession: valid BssrdfModel required for neural backend");
    }

    auto wsRes = cynnl::CpuInferWorkspace::create(model->network(), info.maxBatchSize);
    if (!wsRes.ok()) {
        return wsRes.status();
    }

    s.backend_ = Backend::NeuralCpu;
    s.model_ = model;
    s.workspace_ = std::move(wsRes.value());
    s.featureScratch_.resize(static_cast<size_t>(info.maxBatchSize) * kFeatureDim);
    s.rawOutScratch_.resize(static_cast<size_t>(info.maxBatchSize) * kOutputDim);
    s.valid_ = true;
    return s;
}

Status CpuBssrdfSession::evalRawOutputsBatch(std::span<const float> packedFeatures,
                                             std::span<float> outRawOutputs,
                                             uint32_t sampleCount) {
    if (!valid_) {
        return Status::error(StatusCode::InvalidArgument, "CpuBssrdfSession: not initialized");
    }
    if (backend_ != Backend::NeuralCpu) {
        return Status::error(StatusCode::Unsupported,
                             "CpuBssrdfSession::evalRawOutputsBatch requires NeuralCpu backend");
    }
    if (sampleCount == 0u) {
        return Status::success();
    }
    return model_->network().infer(packedFeatures, outRawOutputs, sampleCount,
                                   workspace_, useEmaWeights_, 0u, precision_);
}

Status CpuBssrdfSession::evalDecodedBatch(std::span<const LocalSurfaceQuery> queries,
                                          std::span<DecodedBssrdfParams> outParams) {
    if (!valid_) {
        return Status::error(StatusCode::InvalidArgument, "CpuBssrdfSession: not initialized");
    }
    if (outParams.size() < queries.size()) {
        return Status::error(StatusCode::InvalidArgument, "CpuBssrdfSession: outParams span too small");
    }
    const size_t total = queries.size();
    if (total == 0u) {
        return Status::success();
    }

    if (backend_ == Backend::AnalyticalBurley) {
        for (size_t i = 0u; i < total; ++i) {
            outParams[i] = evalBurleyFallback(queries[i]);
        }
        return Status::success();
    }

    const DecodeConstants dc = model_->metadata().decode;
    const size_t chunkCap = workspace_.maxBatch();
    size_t offset = 0u;
    while (offset < total) {
        const uint32_t count = static_cast<uint32_t>(std::min(chunkCap, total - offset));
        for (uint32_t i = 0u; i < count; ++i) {
            packFeatures(queries[offset + i],
                         std::span<float, kFeatureDim>(featureScratch_.data() + static_cast<size_t>(i) * kFeatureDim,
                                                       kFeatureDim));
        }
        if (auto st = model_->network().infer(featureScratch_, rawOutScratch_, count,
                                              workspace_, useEmaWeights_, 0u, precision_);
            !st.ok()) {
            return st;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            std::span<const float, kOutputDim> raw(rawOutScratch_.data() + static_cast<size_t>(i) * kOutputDim, kOutputDim);
            outParams[offset + i] = decodeBssrdfOutputs(raw, dc);
        }
        offset += count;
    }
    return Status::success();
}

Result<PathTraceSample> CpuBssrdfSession::samplePathTrace(const LocalSurfaceQuery& query,
                                                          float u0, float u1, float u2, float u3) {
    DecodedBssrdfParams decoded{};
    const LocalSurfaceQuery qArr[1] = {query};
    DecodedBssrdfParams dArr[1] = {};
    if (auto st = evalDecodedBatch(qArr, dArr); !st.ok()) {
        return st;
    }
    decoded = dArr[0];
    return samplePathTraceSurrogate(decoded, query.optical.referenceMfp(), u0, u1, u2, u3);
}

Result<RealTimeEvalResult> CpuBssrdfSession::evalRealTime(const LocalSurfaceQuery& query) {
    const LocalSurfaceQuery qArr[1] = {query};
    DecodedBssrdfParams dArr[1] = {};
    if (auto st = evalDecodedBatch(qArr, dArr); !st.ok()) {
        return st;
    }
    return evalRealTimeMode(dArr[0], query.optical.referenceMfp());
}

Status CpuBssrdfSession::evalRealTimeBatch(std::span<const LocalSurfaceQuery> queries,
                                           std::span<RealTimeEvalResult> outResults) {
    if (outResults.size() < queries.size()) {
        return Status::error(StatusCode::InvalidArgument, "CpuBssrdfSession: outResults span too small");
    }
    Vector<DecodedBssrdfParams> decoded(queries.size());
    if (auto st = evalDecodedBatch(queries, decoded); !st.ok()) {
        return st;
    }
    for (size_t i = 0u; i < queries.size(); ++i) {
        outResults[i] = evalRealTimeMode(decoded[i], queries[i].optical.referenceMfp());
    }
    return Status::success();
}

} // namespace cybssrdf
