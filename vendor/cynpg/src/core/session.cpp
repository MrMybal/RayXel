// SPDX-License-Identifier: MIT
#include <cynnl/version.hpp>
#include <cynpg/core/session.hpp>

static_assert(CYNNL_VERSION >= 402 && CYNNL_VERSION < 500,
              "CyNPG targets the CyNNL 0.4 API, from 0.4.2 (shared SPIR-V library)");

namespace cynpg {
namespace {
cynnl::Status invalid(const char* msg) {
    return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, msg);
}
bool validQuery(const GuideQuery& q) {
    return finite(q.position) && finite(q.normal) && std::isfinite(q.roughness);
}
// Precondition: validQuery(q) and out.size() >= input dimension (checked by every caller).
void encodeValidQuery(const NpgConfig& c, const GuideQuery& q, std::span<float> out) noexcept {
    const auto p = c.bounds.normalizePosition(q.position);
    out[0] = p.x;
    out[1] = p.y;
    out[2] = p.z;
    if (c.useNormals()) {
        const auto n = normalize(q.normal);
        out[3] = n.x;
        out[4] = n.y;
        out[5] = n.z;
    }
}
} // namespace
cynnl::Status validateConfig(const NpgConfig& c) {
    if (c.preset != Preset::Lite && c.preset != Preset::Balanced && c.preset != Preset::Ultra)
        return invalid("unknown preset");
    if (!c.bounds.valid())
        return invalid("scene bounds must be finite and non-degenerate");
    if (!c.maxInferBatchSize || !c.maxTrainBatchSize || c.maxTrainBatchSize > c.maxInferBatchSize)
        return invalid("batch capacities must satisfy 0 < train <= infer");
    if (!std::isfinite(c.alpha) || c.alpha < .25f || c.alpha > .75f)
        return invalid("defensive alpha must be in [0.25, 0.75]");
    if (!std::isfinite(c.kappaMax) || c.kappaMax <= 0 || c.kappaMax > 500)
        return invalid("kappaMax must be in (0, 500]");
    if (!std::isfinite(c.gradientClip) || c.gradientClip <= 0 || c.gradientClip > 1000)
        return invalid("gradientClip must be in (0, 1000]");
    if (!std::isfinite(c.maxTrainingWeight) || c.maxTrainingWeight <= 0)
        return invalid("maxTrainingWeight must be positive and finite");
    if (!std::isfinite(c.trainingWeightDecay) || c.trainingWeightDecay < 0 ||
        c.trainingWeightDecay >= 1)
        return invalid("trainingWeightDecay must be in [0, 1)");
    if (!std::isfinite(c.learningRate) || c.learningRate <= 0 || !std::isfinite(c.emaDecay) ||
        c.emaDecay < 0 || c.emaDecay >= 1)
        return invalid("invalid learning rate or EMA decay");
    if (!std::isfinite(c.initialKappa) || c.initialKappa < 0 || c.initialKappa > c.kappaMax)
        return invalid("initialKappa out of range");
    return {};
}
cynnl::Result<cynnl::NetworkConfig> makeNetworkConfig(const NpgConfig& c) {
    if (auto s = validateConfig(c); !s)
        return s;
    const uint32_t levels = c.preset == Preset::Lite ? 6 : c.preset == Preset::Balanced ? 8 : 10;
    const uint32_t logT = c.preset == Preset::Lite ? 13 : c.preset == Preset::Balanced ? 14 : 15;
    auto grid = c.liteTriangleWave && c.preset == Preset::Lite
                    ? cynnl::EncodingConfig::makeTriangleWave(3, 4, true)
                    : cynnl::EncodingConfig::makeHashGrid3D(levels, 2, 16, 1.5f, logT);
    std::vector<cynnl::EncodingSlice> slices{{0, grid}};
    if (c.useNormals())
        slices.push_back({3, cynnl::EncodingConfig::makeSphericalHarmonics(2)});
    cynnl::NetworkConfig n;
    n.encoding =
        cynnl::EncodingConfig::makeComposite(c.useNormals() ? 6 : 3, std::move(slices), true);
    n.mlp.hiddenWidth = c.preset == Preset::Lite ? 32 : 64;
    n.mlp.hiddenLayers = c.preset == Preset::Ultra ? 3 : 2;
    n.mlp.outputDim = c.outputDim();
    n.mlp.outputActivation = cynnl::Activation::None;
    // dL/dOutput is computed by CyNPG (KL of the vMF mixture) and fed to CyNNL's split training
    // API.
    n.loss = cynnl::LossType::External;
    n.optimizer.learningRate = c.learningRate;
    n.optimizer.encodingLearningRate = c.learningRate;
    n.optimizer.epsilon = 1e-8f;
    n.optimizer.weightDecay = 0;
    n.optimizer.lossScale = 1;
    n.ema.enabled = true;
    n.ema.decay = c.emaDecay;
    n.seed = c.seed;
    return n;
}
cynnl::Result<cynnl::CpuNetwork> makeInitialNetwork(const NpgConfig& c) {
    if (auto s = validateConfig(c); !s)
        return s;
    auto nc = makeNetworkConfig(c);
    if (!nc)
        return nc.status();
    auto r = cynnl::CpuNetwork::create(nc.value());
    if (!r)
        return r.status();
    auto net = std::move(r).value();
    const auto layer = net.mlp().layers().back();
    auto& p = net.mlpMasterParams();
    // Break component symmetry with an isotropic deterministic spherical layout.
    // Keep CyNNL's initialized output weights: attenuating them would suppress
    // hash-grid gradients and delay spatial/parallax learning during warmup.
    for (uint32_t k = 0; k < c.lobeCount(); ++k) {
        const float z = 1 - 2 * (k + .5f) / c.lobeCount(), rxy = std::sqrt(1 - z * z),
                    phi = k * 2.39996323f;
        p[layer.biasOffset + 5 * k] = 0;
        p[layer.biasOffset + 5 * k + 1] = rxy * std::cos(phi);
        p[layer.biasOffset + 5 * k + 2] = rxy * std::sin(phi);
        p[layer.biasOffset + 5 * k + 3] = z;
        p[layer.biasOffset + 5 * k + 4] =
            c.initialKappa > 20 ? c.initialKappa
                                : std::log(std::expm1(std::max(c.initialKappa, 1e-6f)));
    }
    for (uint32_t i = 5 * c.lobeCount(); i < c.outputDim(); ++i)
        p[layer.biasOffset + i] = 0;
    net.mlpEmaParams() = p;
    net.syncDerivedWeights();
    return net;
}
cynnl::Status encodeQuery(const NpgConfig& c, const GuideQuery& q, std::span<float> out) {
    if (out.size() < (c.useNormals() ? 6u : 3u))
        return invalid("encodeQuery output span is smaller than the network input");
    if (!validQuery(q))
        return invalid("non-finite guide query");
    encodeValidQuery(c, q, out);
    return {};
}
cynnl::Result<CpuNpgSession> CpuNpgSession::create(const NpgConfig& c) {
    auto r = makeInitialNetwork(c);
    if (!r)
        return r.status();
    CpuNpgSession s;
    s.config_ = c;
    s.network_ = std::move(r).value();
    return s;
}
cynnl::Status CpuNpgSession::queryGuide(std::span<const GuideQuery> q, std::span<VmfMixture> out,
                                        bool ema) {
    if (q.size() > config_.maxInferBatchSize || out.size() != q.size())
        return invalid("query size exceeds capacity or output size mismatch");
    for (const auto& query : q)
        if (!validQuery(query))
            return invalid("non-finite guide query");
    if (q.empty())
        return {};
    const uint32_t d = network_.inputDim(), od = network_.outputDim();
    inputs_.resize(q.size() * d);
    predictions_.resize(q.size() * od);
    for (size_t i = 0; i < q.size(); ++i)
        encodeValidQuery(config_, q[i], std::span<float>(inputs_).subspan(i * d, d));
    network_.infer(inputs_, predictions_, uint32_t(q.size()), ema);
    for (size_t i = 0; i < q.size(); ++i)
        out[i] = decodeVmf(std::span<const float>(predictions_).subspan(i * od, od),
                           config_.lobeCount(), config_.kappaMax);
    return {};
}
cynnl::Result<TrainStats> CpuNpgSession::trainStep(std::span<const TrainingSample> samples) {
    if (samples.size() > config_.maxTrainBatchSize)
        return invalid("training batch exceeds capacity");
    for (const auto& s : samples)
        if (!validQuery(s.query) || !finite(s.direction) ||
            std::abs(dot(s.direction, s.direction) - 1) > 1e-3f || !finite(s.incidentRadiance) ||
            !std::isfinite(s.generatingPdf) || s.generatingPdf <= 0)
            return invalid(
                "training samples require finite unit directions and positive generating PDFs");
    TrainStats stats;
    stats.samples = uint32_t(samples.size());
    if (samples.empty())
        return stats;
    const uint32_t n = uint32_t(samples.size()), d = network_.inputDim(), od = network_.outputDim();
    inputs_.resize(size_t(n) * d);
    predictions_.resize(size_t(n) * od);
    gradients_.resize(size_t(n) * od);
    for (uint32_t i = 0; i < n; ++i)
        encodeValidQuery(config_, samples[i].query,
                         std::span<float>(inputs_).subspan(size_t(i) * d, d));
    network_.infer(inputs_, predictions_, n, false);
    for (float x : predictions_)
        if (!std::isfinite(x))
            return cynnl::Status::error(cynnl::StatusCode::OutOfRange,
                                        "non-finite network prediction: training step skipped");
    if (config_.normalizeTrainingWeight) {
        double sum = 0;
        for (const auto& s : samples)
            sum += importanceWeight(s.incidentRadiance, s.generatingPdf);
        const double decay = config_.trainingWeightDecay;
        weightAccumulated_ = decay * weightAccumulated_ + (1 - decay) * (sum / n);
        weightNormalization_ = decay * weightNormalization_ + (1 - decay);
        stats.weightScale = weightAccumulated_ / weightNormalization_;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const auto& s = samples[i];
        const double w = trainingWeight(s.incidentRadiance, s.generatingPdf,
                                        config_.maxTrainingWeight, 1e-12f, stats.weightScale);
        stats.meanWeight += w;
        stats.meanKl += computeKlOutputGradient(
            std::span<const float>(predictions_).subspan(size_t(i) * od, od), config_.lobeCount(),
            s.direction, w, std::span<float>(gradients_).subspan(size_t(i) * od, od),
            config_.gradientClip, 1e-12f, config_.kappaMax);
    }
    stats.meanKl /= n;
    stats.meanWeight /= n;
    // Batch mean: the gradient applied to the outputs is exactly gradients_ * (1/n).
    auto applied = network_.trainStepFromOutputGrad(inputs_, gradients_, n, 0, 1.f / float(n),
                                                    float(stats.meanKl));
    if (!applied)
        return applied.status();
    return stats;
}
} // namespace cynpg
