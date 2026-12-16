// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/core/cpu_session.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>

namespace cyncc {

Result<CpuNccSession> CpuNccSession::create(const NccConfig& config) {
    if (Status st = validateNccConfig(config); !st.ok()) {
        return st;
    }
    const cynnl::NetworkConfig netCfg = buildNetworkConfig(config);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    if (!netRes.ok()) {
        return netRes.status();
    }

    CpuNccSession session{};
    session.config_ = config;
    session.network_ = std::make_unique<cynnl::CpuNetwork>(std::move(netRes.value()));
    return session;
}

Result<CpuTrainFrameResult> CpuNccSession::trainFrame(std::span<const NccPhotonHit> photons,
                                                      std::span<const NccNegativeSample> negativeCandidates,
                                                      uint32_t stepsOverride) {
    CpuTrainFrameResult result{};
    if (!network_) {
        return Status::error(StatusCode::InvalidArgument, "CpuNccSession: not initialized");
    }
    if (weightsFrozen_) {
        return result;
    }

    // Feed recently vacated caustic probes + previous-frame active cells first so any moving
    // caustic region immediately receives explicit zero-targets on departure (zero ghosting!).
    std::vector<NccNegativeSample> combinedNegatives;
    combinedNegatives.reserve(vacatedProbes_.size() + prevFrameCells_.size() + negativeCandidates.size());
    for (const TemporalProbe& tp : vacatedProbes_) {
        combinedNegatives.push_back(tp.sample);
    }
    combinedNegatives.insert(combinedNegatives.end(), prevFrameCells_.begin(), prevFrameCells_.end());
    combinedNegatives.insert(combinedNegatives.end(), negativeCandidates.begin(), negativeCandidates.end());

    const uint64_t frameSeed = config_.seed ^ (frameIndex_ * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull);
    estimator_.resolve(photons, combinedNegatives, config_.space, config_.density, frameSeed, resolvedScratch_);
    result.density = resolvedScratch_.stats;

    // Extract current frame's unique positive cell centers, sorted by irradiance descending
    // so the brightest caustic hotspots are ALWAYS prioritized if they vacate on the next frame!
    const uint32_t uniquePos = std::min(resolvedScratch_.stats.occupiedFineCells, resolvedScratch_.stats.positiveSamples);
    struct RankedCell {
        NccNegativeSample sample{};
        float lum = 0.0f;
        uint32_t tag = 0u;
    };
    std::vector<RankedCell> ranked;
    ranked.reserve(uniquePos);
    const Vec3 extent = config_.space.aabbMax - config_.space.aabbMin;
    const float invFine = 1.0f / std::max(config_.density.fineCellSize, 1e-5f);
    for (uint32_t i = 0u; i < uniquePos; ++i) {
        const size_t inBase = static_cast<size_t>(i) * kNccInputDim;
        const size_t tgBase = static_cast<size_t>(i) * kNccOutputDim;
        const Vec3 worldPos{
            config_.space.aabbMin.x + resolvedScratch_.trainInputs[inBase + 0u] * extent.x,
            config_.space.aabbMin.y + resolvedScratch_.trainInputs[inBase + 1u] * extent.y,
            config_.space.aabbMin.z + resolvedScratch_.trainInputs[inBase + 2u] * extent.z
        };
        const Vec3 normal{
            resolvedScratch_.trainInputs[inBase + 3u],
            resolvedScratch_.trainInputs[inBase + 4u],
            resolvedScratch_.trainInputs[inBase + 5u]
        };
        const float lum = luminance({
            resolvedScratch_.trainTargets[tgBase + 0u],
            resolvedScratch_.trainTargets[tgBase + 1u],
            resolvedScratch_.trainTargets[tgBase + 2u]
        });
        const Vec3 rel = worldPos - config_.space.aabbMin;
        const uint32_t tag = makeSpatialCellTag(
            static_cast<int32_t>(std::floor(rel.x * invFine)),
            static_cast<int32_t>(std::floor(rel.y * invFine)),
            static_cast<int32_t>(std::floor(rel.z * invFine)),
            encodeNormalBucket(normal));
        ranked.push_back({{worldPos, 1u, normal, 0.0f}, lum, tag});
    }
    std::sort(ranked.begin(), ranked.end(), [](const RankedCell& a, const RankedCell& b) {
        return a.lum > b.lum;
    });
    const uint32_t maxTracked = 2048u;
    std::vector<NccNegativeSample> curCells;
    curCells.reserve(std::min(uniquePos, maxTracked));
    constexpr uint32_t kTagMask = 65535u;
    std::vector<uint32_t> curTags(kTagMask + 1u, 0u);
    for (uint32_t i = 0u; i < uniquePos; ++i) {
        const Vec3 rel = ranked[i].sample.worldPos - config_.space.aabbMin;
        const uint32_t h = hashSpatialCell(
            static_cast<int32_t>(std::floor(rel.x * invFine)),
            static_cast<int32_t>(std::floor(rel.y * invFine)),
            static_cast<int32_t>(std::floor(rel.z * invFine)),
            encodeNormalBucket(ranked[i].sample.surfaceNormal));
        curTags[h & kTagMask] = ranked[i].tag;
        if (i < maxTracked) {
            curCells.push_back(ranked[i].sample);
        }
    }

    auto isOccupiedNow = [&](const NccNegativeSample& s) noexcept -> bool {
        const Vec3 rel = s.worldPos - config_.space.aabbMin;
        const int32_t cx = static_cast<int32_t>(std::floor(rel.x * invFine));
        const int32_t cy = static_cast<int32_t>(std::floor(rel.y * invFine));
        const int32_t cz = static_cast<int32_t>(std::floor(rel.z * invFine));
        const uint32_t nb = encodeNormalBucket(s.surfaceNormal);
        const uint32_t h = hashSpatialCell(cx, cy, cz, nb);
        const uint32_t tag = makeSpatialCellTag(cx, cy, cz, nb);
        return curTags[h & kTagMask] == tag;
    };

    // Update vacated probes: newly vacated hotspots first (TTL = 24), then surviving vacated probes
    std::vector<TemporalProbe> nextVacated;
    nextVacated.reserve(2048u);
    for (const NccNegativeSample& p : prevFrameCells_) {
        if (nextVacated.size() >= 1536u) {
            break;
        }
        if (!isOccupiedNow(p)) {
            nextVacated.push_back({p, 24u});
        }
    }
    for (const TemporalProbe& tp : vacatedProbes_) {
        if (tp.ttl > 1u && nextVacated.size() < 2048u && !isOccupiedNow(tp.sample)) {
            nextVacated.push_back({tp.sample, tp.ttl - 1u});
        }
    }
    vacatedProbes_ = std::move(nextVacated);
    prevFrameCells_ = std::move(curCells);

    if (resolvedScratch_.stats.totalSamples == 0u) {
        ++frameIndex_;
        return result;
    }

    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : config_.trainStepsPerFrame;
    auto lossRes = trainResolvedBatch(
        resolvedScratch_.trainInputs,
        resolvedScratch_.trainTargets,
        resolvedScratch_.stats.totalSamples,
        steps);
    if (!lossRes.ok()) {
        return lossRes.status();
    }
    result.stepsExecuted = steps;
    result.lastLoss = lossRes.value();
    ++frameIndex_;
    return result;
}

Result<float> CpuNccSession::trainResolvedBatch(std::span<const float> inputs,
                                                std::span<const float> targets,
                                                uint32_t sampleCount,
                                                uint32_t stepsOverride) {
    if (!network_) {
        return Status::error(StatusCode::InvalidArgument, "CpuNccSession: not initialized");
    }
    if (weightsFrozen_ || sampleCount == 0u) {
        return 0.0f;
    }
    if (inputs.size() < static_cast<size_t>(sampleCount) * kNccInputDim ||
        targets.size() < static_cast<size_t>(sampleCount) * kNccOutputDim) {
        return Status::error(StatusCode::InvalidArgument, "CpuNccSession::trainResolvedBatch: span too small");
    }

    const uint32_t steps = (stepsOverride > 0u) ? stepsOverride : config_.trainStepsPerFrame;
    float lastLoss = 0.0f;
    for (uint32_t s = 0u; s < steps; ++s) {
        const uint64_t stepSeed = config_.seed + totalTrainSteps_ * 0x517CC1B727220A95ull + s * 17ull + 1ull;
        auto res = network_->trainStepGather(
            inputs,
            targets,
            sampleCount,
            config_.trainBatchSize,
            stepSeed,
            /*sequentialIfFits=*/false,
            /*networkId=*/0u);
        if (!res.ok()) {
            return res.status();
        }
        lastLoss = res.value();
        ++totalTrainSteps_;
    }
    return lastLoss;
}

Vec3 CpuNccSession::queryIrradiance(const Vec3& worldPos,
                                    const Vec3& surfaceNormal,
                                    bool useEma,
                                    cynnl::CpuPrecisionMode mode) const {
    if (!network_ || !isFiniteVec3(worldPos) || !isInsideCausticAabb(worldPos, config_.space)) {
        return {0.0f, 0.0f, 0.0f};
    }
    float inBuf[kNccInputDim];
    float outBuf[kNccOutputDim] = {0.0f, 0.0f, 0.0f};
    packNccInput(worldPos, surfaceNormal, config_.space, inBuf);
    network_->infer(inBuf, outBuf, 1u, useEma && config_.useEma, mode, 0u);
    return finishCausticIrradiance({outBuf[0], outBuf[1], outBuf[2]}, config_.space);
}

void CpuNccSession::queryBatch(std::span<const NccQuery> queries,
                               std::span<Vec3> outRadiance,
                               bool useEma,
                               cynnl::CpuPrecisionMode mode) const {
    const size_t n = std::min(queries.size(), outRadiance.size());
    for (size_t i = 0; i < n; ++i) {
        outRadiance[i] = {0.0f, 0.0f, 0.0f};
    }
    if (!network_ || n == 0u) {
        return;
    }

    // AABB culling: only evaluate MLP on valid pixels inside the caustic volume!
    std::vector<uint32_t> activeIndices;
    activeIndices.reserve(n);
    std::vector<float> packedInputs;
    packedInputs.reserve(n * kNccInputDim);

    for (size_t i = 0; i < n; ++i) {
        const NccQuery& q = queries[i];
        if ((q.flags & kQueryFlagValid) == 0u) {
            continue;
        }
        if (!isFiniteVec3(q.worldPos) || !isInsideCausticAabb(q.worldPos, config_.space)) {
            continue;
        }
        activeIndices.push_back(static_cast<uint32_t>(i));
        float v[kNccInputDim];
        packNccInput(q.worldPos, q.surfaceNormal, config_.space, v);
        for (uint32_t d = 0u; d < kNccInputDim; ++d) {
            packedInputs.push_back(v[d]);
        }
    }

    const uint32_t activeCount = static_cast<uint32_t>(activeIndices.size());
    if (activeCount == 0u) {
        return;
    }

    std::vector<float> rawOutputs(static_cast<size_t>(activeCount) * kNccOutputDim, 0.0f);
    network_->infer(packedInputs, rawOutputs, activeCount, useEma && config_.useEma, mode, 0u);

    cynnl::parallelFor(activeCount, [&](uint32_t first, uint32_t last, uint32_t) {
        for (uint32_t k = first; k < last; ++k) {
            const uint32_t qi = activeIndices[k];
            const NccQuery& q = queries[qi];
            const Vec3 raw{
                rawOutputs[static_cast<size_t>(k) * 3u + 0u],
                rawOutputs[static_cast<size_t>(k) * 3u + 1u],
                rawOutputs[static_cast<size_t>(k) * 3u + 2u]
            };
            const Vec3 irr = finishCausticIrradiance(raw, config_.space);
            const bool skipAlbedo = (q.flags & kQueryFlagSkipAlbedo) != 0u;
            const Vec3 rad = remodulateCausticRadiance(irr, q.diffuseAlbedo, config_.space, skipAlbedo);
            outRadiance[qi] = rad * q.throughput;
        }
    });
}

Status CpuNccSession::resetCache(uint64_t newSeed) {
    if (newSeed != 0ull) {
        config_.seed = newSeed;
    }
    const cynnl::NetworkConfig netCfg = buildNetworkConfig(config_);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    network_ = std::make_unique<cynnl::CpuNetwork>(std::move(netRes.value()));
    prevFrameCells_.clear();
    vacatedProbes_.clear();
    frameIndex_ = 0ull;
    totalTrainSteps_ = 0ull;
    return Status::success();
}

Status CpuNccSession::saveNetwork(const std::filesystem::path& path) const {
    if (!network_) {
        return Status::error(StatusCode::InvalidArgument, "CpuNccSession: not initialized");
    }
    return network_->save(path);
}

Status CpuNccSession::loadNetwork(const std::filesystem::path& path) {
    auto res = cynnl::CpuNetwork::load(path);
    if (!res.ok()) {
        return res.status();
    }
    if (network_) {
        if (Status st = cynnl::checkCompatible(res.value().config(), network_->config()); !st.ok()) {
            return st;
        }
    }
    network_ = std::make_unique<cynnl::CpuNetwork>(std::move(res.value()));
    return Status::success();
}

} // namespace cyncc
