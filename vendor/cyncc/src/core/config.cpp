// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/core/config.hpp"

#include <algorithm>
#include <cmath>

namespace cyncc {

const char* presetName(NccPreset preset) noexcept {
    switch (preset) {
    case NccPreset::Ultra:    return "Ultra";
    case NccPreset::Balanced: return "Balanced";
    case NccPreset::Lite:     return "Lite";
    }
    return "Unknown";
}

NccConfig makePresetConfig(NccPreset preset, const NccSpaceParams& space) noexcept {
    NccConfig cfg{};
    cfg.preset = preset;
    cfg.space = space;
    cfg.density.maxIrradianceClamp = space.maxCausticIrradiance;

    switch (preset) {
    case NccPreset::Ultra:
        // HashGrid3D(12L x 2F, base=16, T=2^15) + SH2(n) -> MLP 3x64
        cfg.hashLevels = 12u;
        cfg.hashFeaturesPerLevel = 2u;
        cfg.hashBaseResolution = 16u;
        cfg.hashPerLevelScale = 1.40f;
        cfg.log2HashmapSize = 15u;
        cfg.useSphericalHarmonicsNormal = true;
        cfg.hiddenLayers = 3u;
        cfg.hiddenWidth = 64u;
        cfg.learningRate = 1.2e-2f;
        cfg.encodingLearningRate = 2.8e-2f;
        cfg.lossEpsilon = 5e-2f;
        cfg.weightDecay = 1e-6f;
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 2u;
        cfg.density.fineCellSize = 0.022f;
        break;

    case NccPreset::Balanced:
        // HashGrid3D(10L x 2F, base=16, T=2^14) + SH2(n) -> MLP 2x32
        cfg.hashLevels = 10u;
        cfg.hashFeaturesPerLevel = 2u;
        cfg.hashBaseResolution = 16u;
        cfg.hashPerLevelScale = 1.44f;
        cfg.log2HashmapSize = 14u;
        cfg.useSphericalHarmonicsNormal = true;
        cfg.hiddenLayers = 2u;
        cfg.hiddenWidth = 32u;
        cfg.learningRate = 1.2e-2f;
        cfg.encodingLearningRate = 2.8e-2f;
        cfg.lossEpsilon = 5e-2f;
        cfg.weightDecay = 1e-6f;
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 2u;
        cfg.density.fineCellSize = 0.025f;
        break;

    case NccPreset::Lite:
        // HashGrid3D(8L x 2F, base=16, T=2^13) + Id3(n) -> MLP 2x16
        cfg.hashLevels = 8u;
        cfg.hashFeaturesPerLevel = 2u;
        cfg.hashBaseResolution = 16u;
        cfg.hashPerLevelScale = 1.48f;
        cfg.log2HashmapSize = 13u;
        cfg.useSphericalHarmonicsNormal = false;
        cfg.hiddenLayers = 2u;
        cfg.hiddenWidth = 16u;
        cfg.learningRate = 1.2e-2f;
        cfg.encodingLearningRate = 2.8e-2f;
        cfg.lossEpsilon = 5e-2f;
        cfg.weightDecay = 1e-6f;
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 1u;
        cfg.density.fineCellSize = 0.030f;
        break;
    }

    cfg.density.fineTableSize = std::max(65536u, recommendedTableSize(space, cfg.density.fineCellSize));
    cfg.density.coarseTableSize = recommendedTableSize(space, cfg.density.fineCellSize * 2.0f);
    return cfg;
}

uint32_t recommendedTableSize(const NccSpaceParams& space, float cellSize) noexcept {
    const Vec3 e = space.aabbMax - space.aabbMin;
    const double face = std::max({double(e.x) * e.y, double(e.y) * e.z, double(e.z) * e.x});
    const double slots = face / (double(cellSize) * cellSize) / 0.6;
    uint32_t size = 32768u;
    while (size < 262144u && double(size) < slots) {
        size *= 2u;
    }
    return size;
}

static bool isPowerOfTwo(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

// Beyond these a setting is a mistake, and costs an overflow or a shader loop that the driver stops
static constexpr uint32_t kMaxTrainPool = 1u << 24;
static constexpr uint32_t kMaxMinFinePhotons = 1u << 20;
static constexpr uint32_t kMaxBoundaryNegatives = 256u;

Status validateNccConfig(const NccConfig& cfg) {
    if (!isFiniteVec3(cfg.space.aabbMin) || !isFiniteVec3(cfg.space.aabbMax)) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: space AABB must be finite");
    }
    if (cfg.space.aabbMax.x <= cfg.space.aabbMin.x ||
        cfg.space.aabbMax.y <= cfg.space.aabbMin.y ||
        cfg.space.aabbMax.z <= cfg.space.aabbMin.z) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: space aabbMax must exceed aabbMin on all axes");
    }
    if (!std::isfinite(cfg.space.maxCausticIrradiance) || cfg.space.maxCausticIrradiance <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: maxCausticIrradiance must be finite and > 0");
    }
    const auto finiteNotNegative = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    if (!finiteNotNegative(cfg.space.causticScale)) { // 0 turns the caustics off
        return Status::error(StatusCode::InvalidArgument, "NccConfig: causticScale must be finite and >= 0");
    }
    if (!finiteNotNegative(cfg.space.irradianceFloor)) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: irradianceFloor must be finite and >= 0");
    }
    if (!isPowerOfTwo(cfg.density.fineTableSize) || cfg.density.fineTableSize < 256u) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: fineTableSize must be a power of two >= 256");
    }
    if (!isPowerOfTwo(cfg.density.coarseTableSize) || cfg.density.coarseTableSize < 256u) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: coarseTableSize must be a power of two >= 256");
    }
    if (!std::isfinite(cfg.density.fineCellSize) || cfg.density.fineCellSize <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: fineCellSize must be > 0");
    }
    if (cfg.density.maxTrainSamples == 0u || cfg.density.maxTrainSamples > kMaxTrainPool) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: maxTrainSamples must be in [1, 2^24]");
    }
    if (cfg.density.targetNegativeSamples > cfg.density.maxTrainSamples) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: targetNegativeSamples must not exceed maxTrainSamples");
    }
    if (cfg.density.minFinePhotons > kMaxMinFinePhotons) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: minFinePhotons must not exceed 2^20");
    }
    if (cfg.density.boundaryNegativesPerCell > kMaxBoundaryNegatives) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: boundaryNegativesPerCell must not exceed 256");
    }
    if (!(cfg.density.maxIrradianceClamp > 0.0f)) { // infinity leaves maxCausticIrradiance alone
        return Status::error(StatusCode::InvalidArgument, "NccConfig: maxIrradianceClamp must be > 0");
    }
    if (!finiteNotNegative(cfg.density.negativeTargetFloor)) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: negativeTargetFloor must be finite and >= 0");
    }
    if (cfg.trainBatchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "NccConfig: trainBatchSize must be > 0");
    }
    const cynnl::NetworkConfig netCfg = buildNetworkConfig(cfg);
    return cynnl::validateNetworkConfig(netCfg);
}

cynnl::NetworkConfig buildNetworkConfig(const NccConfig& cfg) {
    cynnl::NetworkConfig net{};

    // Input layout (6 floats):
    //   [0..2] normalized caustic position in [0, 1]^3 -> MultiResHashGrid3D
    //   [3..5] unit surface normal                     -> SH2(n) (4 dims) or Identity(3)
    cynnl::EncodingSlice posSlice{};
    posSlice.inputOffset = 0u;
    posSlice.config = cynnl::EncodingConfig::makeHashGrid3D(
        cfg.hashLevels,
        cfg.hashFeaturesPerLevel,
        cfg.hashBaseResolution,
        cfg.hashPerLevelScale,
        cfg.log2HashmapSize);

    cynnl::EncodingSlice normalSlice{};
    normalSlice.inputOffset = 3u;
    if (cfg.useSphericalHarmonicsNormal) {
        normalSlice.config = cynnl::EncodingConfig::makeSphericalHarmonics(/*degree=*/2u, /*normalize=*/true);
    } else {
        normalSlice.config = cynnl::EncodingConfig::makeIdentity(3u);
    }

    net.encoding = cynnl::EncodingConfig::makeComposite(
        kNccInputDim,
        {std::move(posSlice), std::move(normalSlice)},
        /*alignTo16=*/true);

    net.mlp.hiddenWidth = cfg.hiddenWidth;
    net.mlp.hiddenLayers = cfg.hiddenLayers;
    net.mlp.outputDim = kNccOutputDim;
    net.mlp.hiddenActivation = cfg.hiddenActivation;
    net.mlp.outputActivation = cfg.outputActivation;
    net.mlp.softplusBeta = cfg.softplusBeta;
    net.mlp.safeExpMaxLog = cfg.safeExpMaxLog;
    net.mlp.useBias = true;
    net.mlp.outputLayerInitScale = cfg.outputLayerInitScale;

    net.loss = cfg.lossType;
    net.lossEpsilon = cfg.lossEpsilon;

    net.optimizer.type = cynnl::OptimizerType::Adam;
    net.optimizer.learningRate = cfg.learningRate;
    net.optimizer.encodingLearningRate = cfg.encodingLearningRate;
    net.optimizer.beta1 = cfg.adamBeta1;
    net.optimizer.beta2 = cfg.adamBeta2;
    net.optimizer.epsilon = 1e-15f;
    net.optimizer.weightDecay = cfg.weightDecay;
    net.optimizer.lossScale = 128.0f;
    net.optimizer.dynamicLossScale = false;

    net.ema.enabled = cfg.useEma;
    net.ema.decay = cfg.emaDecay;
    net.ema.biasCorrectedWarmup = cfg.emaBiasCorrectedWarmup;

    net.networkCount = 1u;
    net.seed = cfg.seed;
    return net;
}

} // namespace cyncc
