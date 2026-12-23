// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/core/host_allocator.hpp>
#include <cynnl/core/network.hpp>
#include <cynpg/core/math.hpp>

namespace cynpg {
enum class Preset : uint32_t { Lite, Balanced, Ultra };
struct NpgConfig {
    Preset preset = Preset::Balanced;
    Aabb bounds{};
    uint32_t maxInferBatchSize = 1'048'576;
    uint32_t maxTrainBatchSize = 16'384;
    float alpha = .5f, kappaMax = 500, gradientClip = 100, maxTrainingWeight = 100;
    float learningRate = .01f, emaDecay = .9f, initialKappa = 16;
    uint64_t seed = 42;
    bool liteTriangleWave = false;
    // Divide the training weights (luminance / pdf) by their running mean before maxTrainingWeight
    // caps them: the guide learns the same thing whatever the unit or the exposure of the radiance,
    // and maxTrainingWeight is a contrast (100: a hundred times the mean observation). false: the
    // absolute weights of CyNPG 0.2, for a host whose radiance stays around 1.
    bool normalizeTrainingWeight = true;
    // Decay of this exponential mean per training step, in [0, 1). It starts from the first batch
    // (bias-corrected) and starts again on every upload, initialization or reset.
    float trainingWeightDecay = .9f;
    [[nodiscard]] uint32_t lobeCount() const { return preset == Preset::Ultra ? 8u : 4u; }
    [[nodiscard]] bool useNormals() const { return preset != Preset::Lite; }
    [[nodiscard]] uint32_t outputDim() const { return cynnl::alignUp16(5 * lobeCount()); }
};
struct alignas(16) GuideQuery {
    Vec3 position{};
    float reserved0 = 0;
    Vec3 normal{0, 1, 0};
    float roughness = 1;
};
struct alignas(16) TrainingSample {
    GuideQuery query{};
    Vec3 direction{0, 0, 1};
    float generatingPdf = 1;
    Vec3 incidentRadiance{};
    float reserved = 0;
};
static_assert(sizeof(GuideQuery) == 32 && sizeof(TrainingSample) == 64);
static_assert(offsetof(GuideQuery, normal) == 16 && offsetof(TrainingSample, direction) == 32 &&
              offsetof(TrainingSample, incidentRadiance) == 48);
struct TrainStats {
    double meanKl = 0, meanWeight = 0; // with the weights of the KL loss (normalized and capped)
    uint32_t samples = 0;
    // What the importance weights were divided by: their running mean, 1 without normalization.
    double weightScale = 1;
};
cynnl::Status validateConfig(const NpgConfig& config);
// CyNNL network configuration of a preset (LossType::External). InvalidArgument when
// validateConfig fails.
cynnl::Result<cynnl::NetworkConfig> makeNetworkConfig(const NpgConfig& config);
cynnl::Result<cynnl::CpuNetwork> makeInitialNetwork(const NpgConfig& config);
// Network input of one query: position normalized by config.bounds, then (Balanced/Ultra) the unit
// normal. InvalidArgument for a non-finite query or output.size() < 3 (Lite) / 6.
cynnl::Status encodeQuery(const NpgConfig& config, const GuideQuery& query,
                          std::span<float> output);

// Not thread-safe: like CpuNetwork, reuses mutable inference/training scratch.
class CpuNpgSession {
  public:
    static cynnl::Result<CpuNpgSession> create(const NpgConfig& config = {});
    cynnl::Status queryGuide(std::span<const GuideQuery> queries, std::span<VmfMixture> output,
                             bool useEma = true);
    cynnl::Result<TrainStats> trainStep(std::span<const TrainingSample> samples);
    [[nodiscard]] const NpgConfig& config() const { return config_; }
    [[nodiscard]] const cynnl::CpuNetwork& network() const { return network_; }

  private:
    NpgConfig config_{};
    cynnl::CpuNetwork network_;
    // Host-allocator memory (cynnl::setHostAllocator), like the CpuNetwork containers.
    cynnl::Vector<float> inputs_, predictions_, gradients_;
    double weightAccumulated_ = 0, weightNormalization_ = 0; // running mean of the weights
};
} // namespace cynpg
