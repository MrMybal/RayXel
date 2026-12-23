// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/reference.hpp"
#include <array>
#include <cynnl/core/network.hpp>
namespace cynm {
using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;
enum class MaterialMode : uint32_t { NeuralParametric = 1, NeuralBrdf = 2 };
enum class Profile : uint32_t { Tiny = 0, Small = 1, Medium = 2 };
struct QualityReport {
    float psnr = 0, relativeMse = 0, maxReciprocityError = 0, maxDirectionalAlbedo = 0;
    float initialPsnr = 0, finalLoss = 0;
    uint32_t validationSamples = 0;
    // Part of the reference's variation over uv the network reproduces, at LoD 0 and fixed directions
    // (1 = all of it, 0 = the network only learned the average, below 0 = it adds a pattern of its own).
    // PSNR alone hides lost flakes and threads. A constant offset does not count here: PSNR has it. A
    // reference that does not vary over uv gives 1.
    // detailSamples = 0: not measured (assets written before CyNM 0.3.1).
    float detail = 0;
    uint32_t detailSamples = 0;
};
struct MaterialAsset {
    MaterialMode mode = MaterialMode::NeuralBrdf;
    Profile profile = Profile::Tiny;
    Guide guide{}, samplingGuide{};
    PbrParameters fallback{};
    QualityReport quality{};
    cynnl::CpuNetwork network;
};
constexpr uint32_t inputDimension(MaterialMode m) {
    return m == MaterialMode::NeuralParametric ? 6u : 9u;
}
constexpr uint32_t outputDimension(MaterialMode m) {
    return m == MaterialMode::NeuralParametric ? 14u : 3u;
}
std::array<float, 9> makeFeatures(MaterialMode, const SurfaceSample &);
// gridResolution: see standardGridResolution; a multiple of 8 from 16 to 1024.
cynnl::NetworkConfig networkConfig(MaterialMode, Profile, uint64_t seed = 42, bool qat = false,
                                   uint32_t gridResolution = standardGridResolution);
constexpr bool validGridResolution(uint32_t r) {
    return r >= 16 && r <= 1024 && r % 8 == 0;
}
// The one an asset was baked with.
uint32_t gridResolution(const MaterialAsset &);
Status validateAsset(const MaterialAsset &);
// Borrows the asset, which must outlive the material (temporaries are rejected at compile time).
// The eval*, sample and pdf calls are const and reentrant (CyNNL 0.3 CPU inference allocates its
// scratch per call): several threads may share one material and one asset.
class CpuNeuralMaterial {
  public:
    explicit CpuNeuralMaterial(const MaterialAsset &asset, bool fallbackOnly = false,
                               cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32)
        : asset_(&asset), fallback_(fallbackOnly), precision_(precision) {}
    explicit CpuNeuralMaterial(MaterialAsset &&, bool = false,
                               cynnl::CpuPrecisionMode = cynnl::CpuPrecisionMode::Fp32) = delete;
    PbrParameters evalParametric(Vec2 uv, float lod, Vec3 wo) const;
    Vec3 evalBrdf(const SurfaceSample &) const;
    BsdfSample sample(Vec3 wo, float choose, Vec2 u) const {
        return sampleGuide(asset_->samplingGuide, wo, choose, u);
    }
    float pdf(Vec3 wi, Vec3 wo) const { return guidePdf(asset_->samplingGuide, wi, wo); }

  private:
    const MaterialAsset *asset_;
    bool fallback_;
    cynnl::CpuPrecisionMode precision_;
};
} // namespace cynm
