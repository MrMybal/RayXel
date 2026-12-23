// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/model.hpp"

#include <string>

namespace cybssrdf {

cynnl::NetworkConfig makePresetNetworkConfig(ModelPreset preset,
                                             uint64_t seed,
                                             float learningRate) noexcept {
    cynnl::NetworkConfig cfg{};
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(kFeatureDim);
    cfg.mlp.outputDim = kOutputDim;
    cfg.mlp.hiddenActivation = cynnl::Activation::SiLU;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.mlp.useBias = true;
    cfg.mlp.outputLayerInitScale = 0.5f;

    switch (preset) {
    case ModelPreset::Tiny:
        cfg.mlp.hiddenLayers = 2u;
        cfg.mlp.hiddenWidth = 16u;
        break;
    case ModelPreset::Ultra:
        cfg.mlp.hiddenLayers = 3u;
        cfg.mlp.hiddenWidth = 48u;
        break;
    case ModelPreset::Balanced:
    case ModelPreset::Custom:
    default:
        cfg.mlp.hiddenLayers = 2u;
        cfg.mlp.hiddenWidth = 32u;
        break;
    }

    // Split forward/backward with host-provided NLL + RelativeL2 + energy gradients
    cfg.loss = cynnl::LossType::External;
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = learningRate;
    cfg.optimizer.encodingLearningRate = learningRate;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.weightDecay = 1e-5f;
    cfg.optimizer.lossScale = 128.0f;
    cfg.optimizer.dynamicLossScale = true;

    cfg.ema.enabled = true;
    cfg.ema.decay = 0.99f;
    cfg.ema.biasCorrectedWarmup = true;
    cfg.networkCount = 1u;
    cfg.seed = seed;
    return cfg;
}

Status validateBssrdfNetwork(const cynnl::NetworkConfig& cfg) {
    if (cfg.encoding.type != cynnl::EncodingType::Identity || cfg.encoding.inputDim != kFeatureDim) {
        return Status::error(StatusCode::InvalidArgument,
                             "BssrdfModel: the network must read the 16 features directly (Identity encoding)");
    }
    if (cfg.mlp.outputDim != kOutputDim) {
        return Status::error(StatusCode::InvalidArgument, "BssrdfModel: the network must have 16 outputs");
    }
    if (cfg.mlp.hiddenWidth != 16u && cfg.mlp.hiddenWidth != 32u && cfg.mlp.hiddenWidth != 48u) {
        return Status::error(StatusCode::InvalidArgument,
                             "BssrdfModel: the hidden width must be 16, 32 or 48, not "
                             + std::to_string(cfg.mlp.hiddenWidth));
    }
    return Status::success();
}

Result<BssrdfModel> BssrdfModel::create(ModelPreset preset,
                                        MaterialPreset material,
                                        uint64_t seed,
                                        float learningRate) {
    const cynnl::NetworkConfig cfg = makePresetNetworkConfig(preset, seed, learningRate);
    auto netRes = cynnl::CpuNetwork::create(cfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    CybssrdfMetadata meta{};
    meta.featureDim = kFeatureDim;
    meta.outputDim = kOutputDim;
    meta.numLobes = kNumLobes;
    meta.referenceMaterial = getMaterialPreset(material);

    return fromNetwork(std::move(netRes.value()), preset, material, meta);
}

Result<BssrdfModel> BssrdfModel::fromNetwork(cynnl::CpuNetwork network,
                                             ModelPreset preset,
                                             MaterialPreset material,
                                             const CybssrdfMetadata& metadata) {
    if (auto st = validateBssrdfNetwork(network.config()); !st.ok()) {
        return st;
    }
    if (metadata.featureDim != kFeatureDim || metadata.outputDim != kOutputDim || metadata.numLobes != kNumLobes) {
        return Status::error(StatusCode::InvalidFormat,
                             "BssrdfModel: incompatible metadata dimensions");
    }
    BssrdfModel m;
    m.hasNetwork_ = true;
    m.preset_ = preset;
    m.material_ = material;
    m.metadata_ = metadata;
    m.network_ = std::move(network);
    return m;
}

} // namespace cybssrdf
