// SPDX-License-Identifier: MIT
#pragma once
#include "core.hpp"
namespace cyndl {
struct QualitySurface {
    GBuffer g;
    Vec3 kd, f0, kt;
    float ior = 1.5f, transmission = 0, coat = 0, subsurface = 0;
    uint material = 0, instance = 0;
    float motionX = 0, motionY = 0; // previous UV minus current UV
};
struct Radiance {
    Vec3 diffuse, specular, transmitted;
};
struct QualitySample {
    uint pixel = 0;
    Radiance light;
}; // no primary emission
static_assert(sizeof(QualitySurface) == 140 && sizeof(Radiance) == 36 && sizeof(QualitySample) == 40);
// Optional host estimate of indirect diffuse radiance for a white Lambertian
// surface (incident irradiance / pi). Excludes direct lighting and emission.
struct IndirectGuide {
    Vec3 incident{};
    float confidence = 0;
};
static_assert(sizeof(IndirectGuide) == 16);
// At the top-left pixel of each 2x2 block. Extra previous-frame UV displacement
// of the virtual reflector image relative to the primary surface motion.
struct ReflectionGuide {
    float deltaU = 0, deltaV = 0, hitDistance = 0, confidence = 0;
};
static_assert(sizeof(ReflectionGuide) == 16);
struct QualityConfig {
    Config base{};
    bool separate = false;
    bool logHDR = true;
    uint seed = 42;
    bool guided = false; // split only, network 0 predicts direct and indirect separately
    bool stableDiffuse = false; // guided only, omit the view from the diffuse encoder
    bool emaWarmup = true; // optimizer only, not part of the inference snapshot
    // Optimizer only. The MLP is shared by every position, so its updates on one
    // view change the lighting of all the others. 0 trains the hash grids alone.
    float mlpRate = .006f;
    float gridRate = .008f; // optimizer only
    // Optimizer only. Hand the optimizer the gradient of the raw output instead
    // of the Softplus one, which fades with the prediction: an overshoot on a
    // dark view left the output black for good.
    bool rawGradient = true;
    uint count() const { return separate ? 2 : 1; }
    bool operator==(const QualityConfig&) const = default;
};
cynnl::NetworkConfig qualityNetwork(const QualityConfig&, uint index);
std::array<float, 15> packQuality(const QualityConfig&, const QualitySurface&);
Radiance encodeTarget(const QualitySurface&, Radiance light, bool logHDR = true);
Radiance decodeTarget(const QualitySurface&, Radiance target, bool logHDR = true);
Vec3 composite(const QualitySurface&, Radiance);
Vec3 guidedDiffuse(const QualitySurface&, Vec3 direct, Vec3 indirect, IndirectGuide);
struct QualityModel {
    explicit QualityModel(QualityConfig cfg = {});
    const QualityConfig& config() const { return cfg_; }
    cynnl::CpuNetwork& network(uint index) { return networks_.at(index); }
    const cynnl::CpuNetwork& network(uint index) const { return networks_.at(index); }
    float train(std::span<const QualitySurface>, std::span<const QualitySample>,
                std::span<const Vec3> directDiffuse = {});
    Vector<Radiance> infer(std::span<const QualitySurface>, std::span<const IndirectGuide> guide = {}) const;
    void save(const std::filesystem::path&) const;
    static QualityModel load(const std::filesystem::path&, const QualityConfig& expected);
    // Position bounds the snapshot was trained with. A large scene is trained
    // on the played area only: pass these to the configuration instead of the
    // scene bounds, otherwise the grid cells are far too coarse and load() refuses.
    static Bounds snapshotBounds(const std::filesystem::path&);
    // Warm start for Hybrid. Initialize both master and EMA from the snapshot,
    // with fresh optimizer state and full EMA decay from step one. Create the
    // VkQualitySession with the returned model.config(). load() stays frozen.
    // The pre-trained MLP stays fixed by default and only the grids adapt, so
    // learning one view cannot shift the brightness of the next one. The grids
    // learn at half the cold rate: with one noisy path per pixel a faster rate
    // wore a converged view down. The returned configuration also has
    // rawGradient off.
    static constexpr float hybridMlpRate = 0.f, hybridGridRate = .004f;
    static QualityModel loadHybrid(const std::filesystem::path&, const QualityConfig& expected,
                                   float mlpRate = hybridMlpRate, float gridRate = hybridGridRate);
    // Start in a scene the snapshot was not trained on. Keeps its MLPs and
    // starts the grids untrained over the bounds of `expected`, whatever those
    // of the snapshot: the grids hold the scene, the MLPs only decode them.
    // The optimizer settings of `expected` apply as given, as in a cold start.
    // Leave the MLP rate on: a fixed decoder measured 1 to 3 dB lower. Train the
    // snapshot with tools/decoder.py, since the MLPs of a per-scene snapshot
    // have never read untrained grids.
    static QualityModel loadDecoder(const std::filesystem::path&, const QualityConfig& expected);
    bool frozen() const { return frozen_; }

  private:
    QualityConfig cfg_;
    Vector<cynnl::CpuNetwork> networks_;
    bool frozen_ = false;
};
} // namespace cyndl
