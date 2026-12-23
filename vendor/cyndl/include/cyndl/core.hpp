// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/core/network.hpp>
#include <array>
#include <cmath>

namespace cyndl {
using cynnl::IParallelExecutor;
using cynnl::setHostAllocator;
using cynnl::setParallelExecutor;
using cynnl::Vector;
using uint = uint32_t;
struct Vec3 {
    float x = 0, y = 0, z = 0;
    bool operator==(const Vec3&) const = default;
    Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator*(Vec3 b) const { return {x * b.x, y * b.y, z * b.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3 operator/(Vec3 b) const { return {x / b.x, y / b.y, z / b.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
};
inline float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3 normalize(Vec3 v) {
    float d = dot(v, v);
    return d > 1e-18f ? v / std::sqrt(d) : Vec3{0, 1, 0};
}
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct GBuffer {
    Vec3 position;
    float depth = 0; // linear, <=0 is background
    Vec3 normal;
    float roughness = 1;
    Vec3 view; // unit surface-to-eye
    float metallic = 0;
    Vec3 albedo, emissive;
};
struct LightCond {
    Vec3 sunDir{0, 1, 0};
    float timeOfDay = 0.5f;
    float lamps[4]{};
};
struct Lobes {
    Vec3 diffuseIncident, specularRadiance;
};
struct Sample {
    GBuffer surface;
    LightCond light;
    Lobes target;
};
struct SunMask {
    Lobes unoccluded;
    float visibility = 1;
}; // direct sun only
struct Pixel {
    Vec3 litHDR;
    float mirror = 0;
};
struct Frame {
    Vector<Pixel> pixels;
    Vector<Lobes> split;
};
struct Extent {
    uint width = 0, height = 0;
    uint count() const;
};
enum class Resolution : uint { Full = 1, Half = 2, Quarter = 4 };
enum class Preset : uint { Lite, Balanced, Ultra };
enum class Mode : uint { OnlineLive, BakedConditioned };
enum class DirectionEncoding : uint { View = 0, Reflection = 1 };
struct Bounds {
    Vec3 lo{-3, 0, -3}, hi{3, 4, 4};
    bool operator==(const Bounds&) const = default;
};
struct Config {
    Preset preset = Preset::Balanced;
    Mode mode = Mode::OnlineLive;
    Bounds bounds{};
    bool contract = false;
    bool ema = true;
    float emaDecay = 0.90f;
    DirectionEncoding direction = DirectionEncoding::View;
    bool operator==(const Config&) const = default;
};
struct RenderOptions {
    Resolution resolution = Resolution::Full;
    bool split = false;
    float mirrorRoughnessThreshold = 0;
    std::span<const SunMask> hybridDirectSunMask{};
};
static_assert(sizeof(GBuffer) == 72 && sizeof(Sample) == 128 && sizeof(Pixel) == 16 && sizeof(SunMask) == 28);
Extent reduced(Extent size, Resolution scale);
cynnl::NetworkConfig networkConfig(const Config&);
std::array<float, 19> pack(const Config&, const GBuffer&, const LightCond&);
Vec3 fresnel(const GBuffer&);
Pixel compose(const GBuffer&, Lobes, float mirrorThreshold = 0);
// The pixels that no point of the reduced image can light, as those of a cable or
// a pole in front of the sky. In increasing order. None at full resolution.
Vector<uint> thinPixels(Extent, std::span<const GBuffer>, Resolution);
// low holds one prediction per point of the reduced image, then one for each of
// the thinPixels.
Frame reconstruct(Extent, std::span<const GBuffer>, std::span<const Lobes> low, const RenderOptions&);

class CpuNdlSession {
  public:
    explicit CpuNdlSession(Config config = {});
    const Config& config() const { return cfg_; }
    const cynnl::CpuNetwork& network() const { return net_; }
    cynnl::CpuNetwork& network() { return net_; }
    void setWeightsFrozen(bool value) { frozen_ = value; }
    bool weightsFrozen() const { return frozen_; }
    float train(std::span<const Sample>);
    Frame renderLighting(Extent, std::span<const GBuffer>, const LightCond&, const RenderOptions& = {}) const;
    void save(const std::filesystem::path&) const;
    static CpuNdlSession load(const std::filesystem::path&);
    static CpuNdlSession load(const std::filesystem::path&, const Config& expected);

  private:
    Config cfg_;
    cynnl::CpuNetwork net_;
    bool frozen_ = false;
};
} // namespace cyndl
