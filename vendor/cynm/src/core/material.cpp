// SPDX-License-Identifier: MIT
#include "cynm/core/material.hpp"
namespace cynm {
std::array<float, 9> makeFeatures(MaterialMode mode, const SurfaceSample &s) {
    float u = s.uv.x - std::floor(s.uv.x), v = s.uv.y - std::floor(s.uv.y),
          lod = std::clamp(s.lod / 3, 0.f, 1.f);
    if (mode == MaterialMode::NeuralParametric)
        return {u, v, s.wo.x, s.wo.y, s.wo.z, lod, 0, 0, 0};
    Vec3 a = (s.wi + s.wo) * .5f, b = abs(s.wi - s.wo) * .5f;
    return {u, v, a.x, a.y, a.z, b.x, b.y, b.z, lod};
}
cynnl::NetworkConfig networkConfig(MaterialMode mode, Profile profile, uint64_t seed, bool qat,
                                   uint32_t gridResolution) {
    cynnl::NetworkConfig c;
    std::vector<cynnl::EncodingSlice> slices;
    // Periodic, as uv is: makeFeatures and cynmFeatures wrap it, so a plain grid leaves a seam at the edges.
    slices.push_back({0, cynnl::EncodingConfig::makeGrid2D(4, 2, gridResolution / 8, 2.f, true)});
    if (mode == MaterialMode::NeuralParametric)
        slices.push_back({2, cynnl::EncodingConfig::makeSphericalHarmonics(2)});
    else
        slices.push_back({2, cynnl::EncodingConfig::makeIdentity(6)});
    slices.push_back({inputDimension(mode) - 1, cynnl::EncodingConfig::makeOneBlob(1, 4)});
    c.encoding = cynnl::EncodingConfig::makeComposite(inputDimension(mode), std::move(slices));
    c.mlp.hiddenWidth = profile == Profile::Tiny ? 16u : profile == Profile::Small ? 32u : 64u;
    c.mlp.hiddenLayers = profile == Profile::Medium ? 3u : 2u;
    c.mlp.outputDim = outputDimension(mode);
    c.mlp.hiddenActivation = cynnl::Activation::SiLU;
    c.mlp.outputActivation =
        mode == MaterialMode::NeuralBrdf ? cynnl::Activation::Softplus : cynnl::Activation::Sigmoid;
    c.loss = mode == MaterialMode::NeuralBrdf ? cynnl::LossType::RelativeL2 : cynnl::LossType::L2;
    c.lossEpsilon = .05f;
    c.optimizer.learningRate = .003f;
    c.optimizer.encodingLearningRate = .01f;
    c.optimizer.lossScale = 1;
    c.ema.decay = .95f;
    c.seed = seed;
    c.qat.enabled = qat;
    return c;
}
uint32_t gridResolution(const MaterialAsset &a) {
    for (const auto &slice : a.network.config().encoding.slices)
        if (slice.config.type == cynnl::EncodingType::MultiResGrid2D)
            return uint32_t(slice.config.baseResolution *
                            std::pow(double(slice.config.perLevelScale), int(slice.config.numLevels) - 1));
    return 0;
}
Status validateAsset(const MaterialAsset &a) {
    if (a.network.mlpMasterParams().empty())
        return Status::error(StatusCode::InvalidFormat, "Missing network");
    if ((a.mode != MaterialMode::NeuralParametric && a.mode != MaterialMode::NeuralBrdf) ||
        uint32_t(a.profile) > 2)
        return Status::error(StatusCode::InvalidFormat, "Unknown material mode/profile");
    if (a.network.inputDim() != inputDimension(a.mode) || a.network.outputDim() != outputDimension(a.mode) ||
        a.network.networkCount() != 1)
        return Status::error(StatusCode::InvalidFormat, "Incompatible CyNNL network dimensions");
    auto c = networkConfig(a.mode, a.profile);
    if (a.network.config().mlp.hiddenWidth != c.mlp.hiddenWidth ||
        a.network.config().mlp.hiddenLayers != c.mlp.hiddenLayers ||
        a.network.config().mlp.outputActivation != c.mlp.outputActivation)
        return Status::error(StatusCode::InvalidFormat, "Network profile/activation mismatch");
    auto p = packParameters(a.fallback);
    for (float x : p)
        if (!std::isfinite(x))
            return Status::error(StatusCode::InvalidFormat, "Non-finite fallback");
    for (float x : {a.guide.diffuseWeight, a.guide.specRoughness, a.guide.coatWeight, a.guide.coatRoughness,
                    a.quality.psnr, a.quality.relativeMse, a.quality.maxReciprocityError,
                    a.quality.maxDirectionalAlbedo, a.quality.initialPsnr, a.quality.finalLoss, a.quality.detail})
        if (!std::isfinite(x))
            return Status::error(StatusCode::InvalidFormat, "Non-finite metadata");
    for (float x : {a.samplingGuide.diffuseWeight, a.samplingGuide.specRoughness, a.samplingGuide.coatWeight,
                    a.samplingGuide.coatRoughness})
        if (!std::isfinite(x))
            return Status::error(StatusCode::InvalidFormat, "Non-finite sampling guide");
    return Status::success();
}
PbrParameters CpuNeuralMaterial::evalParametric(Vec2 uv, float lod, Vec3 wo) const {
    if (fallback_ || asset_->mode != MaterialMode::NeuralParametric)
        return asset_->fallback;
    auto in = makeFeatures(asset_->mode, {uv, lod, {0, 0, 1}, wo});
    std::array<float, 14> out{};
    asset_->network.infer(std::span(in.data(), 6), out, 1, true, precision_);
    return unpackParameters(out.data());
}
Vec3 CpuNeuralMaterial::evalBrdf(const SurfaceSample &s) const {
    if (s.wi.z <= 0 || s.wo.z <= 0)
        return {};
    if (fallback_)
        return evalPbr(asset_->fallback, s.wi, s.wo);
    if (asset_->mode == MaterialMode::NeuralParametric)
        return evalPbr(evalParametric(s.uv, s.lod, s.wo), s.wi, s.wo);
    auto in = makeFeatures(asset_->mode, s);
    std::array<float, 3> out{};
    asset_->network.infer(in, out, 1, true, precision_);
    return clamp01({out[0], out[1], out[2]}) * evalEnvelope(asset_->guide, s.wi, s.wo);
}
} // namespace cynm
