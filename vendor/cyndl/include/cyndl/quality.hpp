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
    bool frozen() const { return frozen_; }

  private:
    QualityConfig cfg_;
    Vector<cynnl::CpuNetwork> networks_;
    bool frozen_ = false;
};
} // namespace cyndl
