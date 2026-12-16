// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/core/config.hpp"

#include "cynnl/version.hpp"

#include <cmath>

static_assert(CYNNL_VERSION >= 300, "CyNRC requires CyNNL 0.3.0 or newer");

namespace cynrc {

NrcConfig NrcConfig::makePreset(NrcPreset preset, Vec3 sceneMin, Vec3 sceneMax) {
    NrcConfig cfg;
    cfg.preset = preset;
    cfg.aabbMin = sceneMin;
    cfg.aabbMax = sceneMax;

    switch (preset) {
    case NrcPreset::Ultra:    // Ultra and Balanced train the same way; they differ by their network
    case NrcPreset::Balanced: // (buildCynnlNetworkConfig)
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 2u;
        cfg.learningRate = 1.0e-2f;
        cfg.encodingLearningRate = 2.0e-2f;
        cfg.emaDecay = 0.99f;
        break;
    case NrcPreset::Lite:
        cfg.liteUseHashGrid = false;
        cfg.trainBatchSize = 8192u;
        cfg.trainStepsPerFrame = 1u;
        cfg.learningRate = 1.0e-2f;
        cfg.encodingLearningRate = 2.0e-2f;
        cfg.emaDecay = 0.96f;
        break;
    }
    return cfg;
}

NrcSpaceParams NrcConfig::toSpaceParams() const noexcept {
    NrcSpaceParams p{};
    aabbMin.storeTo(p.aabbMin);
    p.mappingMode = static_cast<uint32_t>(spaceMapping);
    aabbMax.storeTo(p.aabbMax);
    p.contractionRadius = contractionRadius;
    p.demodEpsilon = demodEpsilon;
    p.maxTrainRadiance = maxTrainRadiance;
    p.spreadTerminationC = spreadTerminationC;
    p.radiometryFlags = (enableReflectanceFactorization ? kNrcSpaceFlagFactorize : 0u) |
                        (cacheIndirectOnly ? kNrcSpaceFlagIndirectOnly : 0u);
    return p;
}

Status validateNrcConfig(const NrcConfig& cfg) {
    if (!isFinite(cfg.aabbMin) || !isFinite(cfg.aabbMax)) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig AABB must be finite");
    }
    if (cfg.aabbMax.x <= cfg.aabbMin.x ||
        cfg.aabbMax.y <= cfg.aabbMin.y ||
        cfg.aabbMax.z <= cfg.aabbMin.z) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig aabbMax must be strictly greater than aabbMin");
    }
    if (cfg.contractionRadius <= 0.0f || !std::isfinite(cfg.contractionRadius)) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig contractionRadius must be positive");
    }
    if (cfg.demodEpsilon <= 0.0f || !std::isfinite(cfg.demodEpsilon)) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig demodEpsilon must be positive");
    }
    if (cfg.maxTrainRadiance <= 0.0f || !std::isfinite(cfg.maxTrainRadiance)) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig maxTrainRadiance must be positive");
    }
    if (cfg.spreadTerminationC < 0.0f || !std::isfinite(cfg.spreadTerminationC)) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig spreadTerminationC must be >= 0");
    }
    if (cfg.trainSpreadTerminationC < 0.0f || !std::isfinite(cfg.trainSpreadTerminationC)) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig trainSpreadTerminationC must be >= 0");
    }
    if (cfg.maxSuffixBounces == 0u || cfg.maxSuffixBounces > 16u) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig maxSuffixBounces must be in [1, 16]");
    }
    if (cfg.trainBatchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig trainBatchSize must be > 0");
    }
    if (cfg.trainStepsPerFrame == 0u || cfg.trainStepsPerFrame > 16u) {
        return Status::error(StatusCode::InvalidArgument, "NrcConfig trainStepsPerFrame must be in [1, 16]");
    }

    const auto netCfg = buildCynnlNetworkConfig(cfg);
    return cynnl::validateNetworkConfig(netCfg);
}

cynnl::NetworkConfig buildCynnlNetworkConfig(const NrcConfig& cfg) {
    using cynnl::EncodingConfig;
    cynnl::NetworkConfig net{};

    switch (cfg.preset) {
    case NrcPreset::Ultra:
        // Raw dim: 24 (HashGrid 12x2) + 9 (SH3 dir) + 9 (SH3 normal) + 8 (OneBlob8 rough) + 6 (kd,ks) = 56 -> 64
        net.encoding = EncodingConfig::makeComposite(kNrcInputDim, {
            { 0u, EncodingConfig::makeHashGrid3D(12u, 2u, 16u, 1.4f, 15u)},
            { 3u, EncodingConfig::makeSphericalHarmonics(3u, true)},
            { 6u, EncodingConfig::makeSphericalHarmonics(3u, true)},
            { 9u, EncodingConfig::makeOneBlob(1u, 8u)},
            {10u, EncodingConfig::makeIdentity(6u)}
        }, true);
        net.mlp.hiddenWidth = 64u;
        net.mlp.hiddenLayers = 4u;
        break;

    case NrcPreset::Balanced:
        // Raw dim: 20 (HashGrid 10x2) + 9 (SH3 dir) + 4 (SH2 normal) + 8 (OneBlob8 rough) + 6 (kd,ks) = 47 -> 48
        net.encoding = EncodingConfig::makeComposite(kNrcInputDim, {
            { 0u, EncodingConfig::makeHashGrid3D(10u, 2u, 16u, 1.4f, 14u)},
            { 3u, EncodingConfig::makeSphericalHarmonics(3u, true)},
            { 6u, EncodingConfig::makeSphericalHarmonics(2u, true)},
            { 9u, EncodingConfig::makeOneBlob(1u, 8u)},
            {10u, EncodingConfig::makeIdentity(6u)}
        }, true);
        net.mlp.hiddenWidth = 64u;
        net.mlp.hiddenLayers = 3u;
        break;

    case NrcPreset::Lite:
        // Raw dim: (18 TriangleWave or 16 HashGrid 8x2) + 4 (SH2 dir) + 3 (Id3 normal) + 4 (OneBlob4 rough) + 3 (Id3 kd)
        //        = 32 (or 30 -> 32)
        net.encoding = EncodingConfig::makeComposite(kNrcInputDim, {
            { 0u, cfg.liteUseHashGrid
                    ? EncodingConfig::makeHashGrid3D(8u, 2u, 8u, 1.4f, 12u)
                    : EncodingConfig::makeTriangleWave(3u, 6u, false)},
            { 3u, EncodingConfig::makeSphericalHarmonics(2u, true)},
            { 6u, EncodingConfig::makeIdentity(3u)},
            { 9u, EncodingConfig::makeOneBlob(1u, 4u)},
            {10u, EncodingConfig::makeIdentity(3u)}
        }, true);
        net.mlp.hiddenWidth = 32u;
        net.mlp.hiddenLayers = 2u;
        break;
    }

    net.mlp.outputDim = kNrcOutputDim;
    net.mlp.hiddenActivation = cynnl::Activation::ReLU;
    net.mlp.outputActivation = cfg.outputActivation;
    net.mlp.useBias = true;
    // Start with predicted radiance near 0 even for unit-magnitude analytic encodings (TriangleWave):
    // avoids an initial bootstrap blow-up. Applied identically by CpuNetwork::create,
    // VkNetwork::create and VkNetwork::reinitialize.
    net.mlp.outputLayerInitScale = kNrcOutputLayerInitScale;

    net.loss = cynnl::LossType::RelativeL2;
    net.lossEpsilon = cfg.lossEpsilon;

    net.optimizer.type = cynnl::OptimizerType::Adam;
    net.optimizer.learningRate = cfg.learningRate;
    net.optimizer.encodingLearningRate = cfg.encodingLearningRate;
    net.optimizer.beta1 = 0.9f;
    net.optimizer.beta2 = 0.99f;
    net.optimizer.epsilon = 1e-15f;
    net.optimizer.weightDecay = cfg.weightDecay;
    net.optimizer.lossScale = cfg.lossScale;

    net.ema.enabled = cfg.enableEma;
    net.ema.decay = cfg.emaDecay;
    net.ema.biasCorrectedWarmup = cfg.emaBiasCorrectedWarmup;

    net.networkCount = 1u;
    net.seed = cfg.seed;

    return net;
}

} // namespace cynrc
