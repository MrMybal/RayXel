// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/core/cpu_session.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cynrc {

namespace {

inline bool hasNonZeroReflectance(Vec3 kd, Vec3 ks) noexcept {
    const Vec3 r = computeReflectanceFactor(kd, ks);
    return std::max({r.x, r.y, r.z}) >= 1e-4f;
}

// shaders/kernels/blend_ema.slang
void blendTowards(std::span<float> ema, std::span<const float> trained, float blend) noexcept {
    for (size_t i = 0u; i < ema.size(); ++i) {
        ema[i] += blend * (trained[i] - ema[i]);
    }
}

} // namespace

Result<CpuNrcSession> CpuNrcSession::create(const NrcConfig& cfg) {
    if (auto st = validateNrcConfig(cfg); !st.ok()) {
        return st;
    }

    auto netRes = cynnl::CpuNetwork::create(buildCynnlNetworkConfig(cfg));
    if (!netRes.ok()) {
        return netRes.status();
    }

    CpuNrcSession session;
    session.cfg_ = cfg;
    session.space_ = cfg.toSpaceParams();
    session.network_ = std::move(netRes.value());
    return session;
}

Status CpuNrcSession::setSpaceParams(const NrcSpaceParams& params) {
    if (Status st = validateSpaceParams(params); !st.ok()) {
        return st;
    }
    space_ = params;
    return Status::success();
}

Status CpuNrcSession::notifySceneChange(float intensity, uint32_t frames) {
    return addSceneChange(reaction_, intensity, frames);
}

Status CpuNrcSession::resetCache(uint64_t newSeed) {
    if (newSeed != 0ull) {
        cfg_.seed = newSeed;
    }
    auto netRes = cynnl::CpuNetwork::create(buildCynnlNetworkConfig(cfg_));
    if (!netRes.ok()) {
        return netRes.status();
    }
    network_ = std::move(netRes.value());
    frameIndex_ = 0ull;
    reaction_ = NrcSceneReaction{};
    return Status::success();
}

Vec3 CpuNrcSession::querySurface(const NrcSurfaceSample& sample,
                                 bool useEma,
                                 cynnl::CpuPrecisionMode precision) const {
    std::array<float, kNrcInputDim> inArr{};
    packNrcInput(sample, space_, inArr);

    std::array<float, kNrcOutputDim> outArr{};
    network_.infer(inArr, outArr, 1u, useEma, precision, 0u);

    const Vec3 pred = sanitizeAndClampRadiance(Vec3(outArr.data()), space_.maxTrainRadiance);
    return remodulateRadiance(pred, sample.diffuseAlbedo, sample.specularAlbedo, space_.demodEpsilon,
                              (space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u);
}

void CpuNrcSession::querySurfaces(std::span<const NrcSurfaceSample> samples,
                                  std::span<Vec3> outRadiance,
                                  bool remodulate,
                                  bool useEma,
                                  cynnl::CpuPrecisionMode precision) const {
    const uint32_t count = static_cast<uint32_t>(std::min(samples.size(), outRadiance.size()));
    if (count == 0u) {
        return;
    }

    std::vector<float> packedIn(static_cast<size_t>(count) * kNrcInputDim);
    std::vector<float> rawOut(static_cast<size_t>(count) * kNrcOutputDim);

    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            std::span<float, kNrcInputDim> dst(packedIn.data() + static_cast<size_t>(i) * kNrcInputDim, kNrcInputDim);
            packNrcInput(samples[i], space_, dst);
        }
    });

    network_.infer(packedIn, rawOut, count, useEma, precision, 0u);

    const bool doRemod = remodulate && ((space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u);
    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            const Vec3 pred = sanitizeAndClampRadiance(
                Vec3(rawOut.data() + static_cast<size_t>(i) * kNrcOutputDim),
                space_.maxTrainRadiance);
            outRadiance[i] = remodulateRadiance(pred, samples[i].diffuseAlbedo, samples[i].specularAlbedo,
                                               space_.demodEpsilon, doRemod);
        }
    });
}

void CpuNrcSession::resolveQueries(std::span<const NrcQuery> queries,
                                   std::span<Vec3> hdrFramebuffer,
                                   bool useEma,
                                   cynnl::CpuPrecisionMode precision) const {
    const uint32_t count = static_cast<uint32_t>(queries.size());
    if (count == 0u) {
        return;
    }

    std::vector<float> packedIn(static_cast<size_t>(count) * kNrcInputDim);
    std::vector<float> rawOut(static_cast<size_t>(count) * kNrcOutputDim);

    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            std::span<float, kNrcInputDim> dst(packedIn.data() + static_cast<size_t>(i) * kNrcInputDim, kNrcInputDim);
            if ((queries[i].flags & kNrcQueryFlagValid) != 0u) {
                packQueryInput(queries[i], space_, dst);
            } else {
                std::fill(dst.begin(), dst.end(), 0.0f);
            }
        }
    });

    network_.infer(packedIn, rawOut, count, useEma, precision, 0u);

    const bool globalFactorize = (space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const auto& q = queries[i];
        if ((q.flags & kNrcQueryFlagValid) == 0u || q.pixelIndex >= hdrFramebuffer.size()) {
            continue;
        }
        const Vec3 pred = sanitizeAndClampRadiance(
            Vec3(rawOut.data() + static_cast<size_t>(i) * kNrcOutputDim),
            space_.maxTrainRadiance);
        const bool factorize = globalFactorize && ((q.flags & kNrcQueryFlagSkipDemod) == 0u);
        const Vec3 scattered = remodulateRadiance(pred, Vec3(q.diffuseAlbedo), Vec3(q.specularAlbedo),
                                                   space_.demodEpsilon, factorize);
        const Vec3 contrib = Vec3(q.throughput) * scattered;
        if (isFinite(contrib)) {
            hdrFramebuffer[q.pixelIndex] += contrib;
        }
    }
}

ResolvedTrainingData CpuNrcSession::resolveTrainingTargets(std::span<const NrcTrainRecord> records,
                                                           std::span<const NrcTrainVertex> vertices,
                                                           bool allowBootstrap) const {
    ResolvedTrainingData out;
    if (records.empty() || vertices.empty()) {
        return out;
    }

    const uint32_t recCount = static_cast<uint32_t>(records.size());
    const uint32_t vtxCount = static_cast<uint32_t>(vertices.size());

    // Pass A: Collect terminal vertices that require EMA cache bootstrapping
    std::vector<uint32_t> recToBootIdx(recCount, kInvalidIndex);
    std::vector<uint32_t> bootVertexIndices;
    bootVertexIndices.reserve(recCount);

    if (allowBootstrap) {
        for (uint32_t r = 0u; r < recCount; ++r) {
            const auto& rec = records[r];
            if ((rec.flags & kNrcRecordFlagHasBootstrap) != 0u && rec.terminalVertex < vtxCount) {
                const auto& tv = vertices[rec.terminalVertex];
                if ((tv.flags & kNrcVertexFlagValid) != 0u) {
                    recToBootIdx[r] = static_cast<uint32_t>(bootVertexIndices.size());
                    bootVertexIndices.push_back(rec.terminalVertex);
                }
            }
        }
    }

    // Pass B: Evaluate EMA cache on terminal vertices (infinite-bounce bootstrapping)
    const uint32_t bootCount = static_cast<uint32_t>(bootVertexIndices.size());
    std::vector<float> bootPred(static_cast<size_t>(bootCount) * kNrcOutputDim, 0.0f);
    if (bootCount > 0u) {
        std::vector<float> bootIn(static_cast<size_t>(bootCount) * kNrcInputDim);
        cynnl::parallelFor(bootCount, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t b = begin; b < end; ++b) {
                std::span<float, kNrcInputDim> dst(
                    bootIn.data() + static_cast<size_t>(b) * kNrcInputDim, kNrcInputDim);
                packTrainVertexInput(vertices[bootVertexIndices[b]], space_, dst);
            }
        });
        network_.infer(bootIn, bootPred, bootCount, /*useEmaWeights=*/true, cynnl::CpuPrecisionMode::Fp32, 0u);
    }

    // Pass C: Walk each suffix chain backward v_{k-1} -> v_0, demodulate & clamp HDR
    out.inputs.reserve(static_cast<size_t>(vtxCount) * kNrcInputDim);
    out.targets.reserve(static_cast<size_t>(vtxCount) * kNrcOutputDim);
    out.bootstrapCount = bootCount;

    const bool globalFactorize = (space_.radiometryFlags & kNrcSpaceFlagFactorize) != 0u;
    const bool indirectOnly = (space_.radiometryFlags & kNrcSpaceFlagIndirectOnly) != 0u;

    for (uint32_t r = 0u; r < recCount; ++r) {
        const auto& rec = records[r];
        if (rec.vertexCount == 0u || rec.vertexOffset >= vtxCount) {
            continue;
        }
        const uint32_t chainLen = std::min(rec.vertexCount, vtxCount - rec.vertexOffset);

        // Initialize L_next from terminal vertex cache bootstrap (remodulated to scattered radiance)
        Vec3 accumRadiance{0.0f, 0.0f, 0.0f};
        if (recToBootIdx[r] != kInvalidIndex) {
            const uint32_t bIdx = recToBootIdx[r];
            const auto& tv = vertices[rec.terminalVertex];
            const Vec3 rawBoot = sanitizeAndClampRadiance(
                Vec3(bootPred.data() + static_cast<size_t>(bIdx) * kNrcOutputDim),
                space_.maxTrainRadiance);
            const bool factorizeTerm = globalFactorize && ((tv.flags & kNrcVertexFlagSkipDemod) == 0u);
            accumRadiance = remodulateRadiance(rawBoot, Vec3(tv.diffuseAlbedo), Vec3(tv.specularAlbedo),
                                               space_.demodEpsilon, factorizeTerm);
            if (indirectOnly) {
                Vec3 termDirect = Vec3(tv.directRadiance);
                if (isFinite(termDirect)) {
                    accumRadiance = sanitizeAndClampRadiance(accumRadiance + termDirect, space_.maxTrainRadiance * 4.0f);
                }
            }
        }

        // Backward recurrence: L_total(v_i) = L_direct(v_i) + w_i * L_total(v_{i+1})
        for (int i = static_cast<int>(chainLen) - 1; i >= 0; --i) {
            const auto& v = vertices[rec.vertexOffset + static_cast<uint32_t>(i)];

            Vec3 direct = Vec3(v.directRadiance);
            if (!isFinite(direct)) {
                direct = Vec3(0.0f);
            }
            Vec3 w = Vec3(v.bounceThroughput);
            if (!isFinite(w)) {
                w = Vec3(0.0f);
            }

            const Vec3 indirect = sanitizeAndClampRadiance(w * accumRadiance, space_.maxTrainRadiance * 4.0f);
            const Vec3 totalScattered = sanitizeAndClampRadiance(direct + indirect, space_.maxTrainRadiance * 4.0f);
            accumRadiance = totalScattered;

            if ((v.flags & kNrcVertexFlagValid) == 0u) {
                continue;
            }

            const Vec3 kd(v.diffuseAlbedo);
            const Vec3 ks(v.specularAlbedo);
            const bool factorize = globalFactorize && ((v.flags & kNrcVertexFlagSkipDemod) == 0u);
            if (factorize && !hasNonZeroReflectance(kd, ks)) {
                continue;
            }

            const Vec3 targetScattered = indirectOnly ? indirect : totalScattered;
            const Vec3 demodTarget = demodulateRadiance(targetScattered, kd, ks, space_.demodEpsilon, factorize);
            const Vec3 cleanTarget = sanitizeAndClampRadiance(demodTarget, space_.maxTrainRadiance);

            const size_t inBase = out.inputs.size();
            out.inputs.resize(inBase + kNrcInputDim);
            std::span<float, kNrcInputDim> dstIn(out.inputs.data() + inBase, kNrcInputDim);
            packTrainVertexInput(v, space_, dstIn);

            out.targets.push_back(cleanTarget.x);
            out.targets.push_back(cleanTarget.y);
            out.targets.push_back(cleanTarget.z);
            ++out.sampleCount;
        }
    }

    return out;
}

uint64_t CpuNrcSession::totalTrainSteps() const noexcept {
    const auto& states = network_.mlpOptimStates();
    return states.empty() ? 0ull : states.front().step;
}

NrcTrainStats CpuNrcSession::resolveAndTrain(std::span<const NrcTrainRecord> records,
                                             std::span<const NrcTrainVertex> vertices,
                                             uint32_t stepsOverride) {
    NrcTrainStats stats{};
    const bool allowBootstrap = (totalTrainSteps() >= cfg_.bootstrapMinTrainSteps);
    const ResolvedTrainingData resolved = resolveTrainingTargets(records, vertices, allowBootstrap);
    stats.resolvedSamples = resolved.sampleCount;
    stats.bootstrapQueries = resolved.bootstrapCount;

    // Same batch rule as the GPU path (cynnl::vk::GatherKernel + recordTrainStepIndirect): a single
    // step trains on the whole pool when it fits the batch, otherwise every step draws trainBatchSize
    // samples with cynnl::gatherIndex(nrcTrainBatchSeed(frame, step), ...). Empty pools and steps
    // with non-finite gradients are skipped and do not advance the optimizer step count.
    // The reaction to a scene change runs more steps, and moves the EMA weights towards the trained ones
    // before each of them: the step then derives the inference weights from the result.
    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : reaction_.trainSteps(cfg_.trainStepsPerFrame);
    const float emaBlend = cfg_.enableEma ? reaction_.emaBlend() : 0.0f;
    const bool sequentialIfFits = (steps == 1u);
    for (uint32_t s = 0u; s < steps && resolved.sampleCount > 0u; ++s) {
        if (emaBlend > 0.0f) {
            blendTowards(network_.mlpEmaParams(), network_.mlpMasterParams(), emaBlend);
            blendTowards(network_.encEmaParams(), network_.encMasterParams(), emaBlend);
        }
        auto loss = network_.trainStepGather(resolved.inputs, resolved.targets, resolved.sampleCount,
                                             cfg_.trainBatchSize, nrcTrainBatchSeed(frameIndex_, s),
                                             sequentialIfFits, 0u);
        if (loss.ok()) {
            stats.lastLoss = loss.value();
            ++stats.stepsExecuted;
        }
    }

    reaction_.advance();
    ++frameIndex_;
    stats.totalTrainSteps = totalTrainSteps();
    return stats;
}

} // namespace cynrc
