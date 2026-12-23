// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace cynpg {
inline constexpr double pi = 3.14159265358979323846;
inline constexpr uint32_t maxLobes = 8;
inline constexpr double uniformThreshold = static_cast<double>(1e-4f);
inline constexpr float uniformRawThreshold = -9.210290371559516f;
inline constexpr double directionEpsilon = 1e-6;
struct Vec3 {
    float x = 0, y = 0, z = 0;
    constexpr Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    constexpr Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const { return *this * (1 / s); }
};
inline constexpr Vec3 operator*(float s, Vec3 a) {
    return a * s;
}
inline constexpr Vec3 operator*(Vec3 a, Vec3 b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
inline constexpr float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline constexpr Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
Vec3 normalize(Vec3 v);
inline float luminance(Vec3 v) {
    return dot(v, {0.2126f, 0.7152f, 0.0722f});
}
struct Aabb {
    Vec3 lower{-2, 0, -1}, upper{2, 2, 1};
    [[nodiscard]] bool valid() const;
    // Position mapped to [0,1]^3 and clamped, like the GPU's saturate((p - lower) / extent).
    // Never throws: a non-finite component, or every component of an invalid box, maps to 0.5.
    [[nodiscard]] Vec3 normalizePosition(Vec3 p) const noexcept;
};
// std430-compatible storage, shared with Slang.
struct alignas(16) VmfLobe {
    Vec3 direction{0, 0, 1};
    float concentration = 0;
    float weight = 1;
    // reserved[0]: cached vMF normalization C(kappa) = kappa / (2 pi (1 - exp(-2 kappa))), or
    // 1 / (4 pi) for a uniform lobe, written by decodeVmf and the GPU unpack. 0 (the default)
    // means "compute it from concentration": reset it to 0 after editing concentration by hand.
    // reserved[1..2] stay 0.
    std::array<float, 3> reserved{};
};
static_assert(sizeof(VmfLobe) == 32);
static_assert(sizeof(Vec3) == 12 && offsetof(VmfLobe, weight) == 16);
struct VmfMixture {
    std::array<VmfLobe, maxLobes> lobes{};
    uint32_t count = 4;
    VmfMixture(); // count uniform lobes of weight 1/count; unused lobes have weight 0.
};
// vMF normalization C(kappa) (see VmfLobe::reserved), in double.
double vmfNormalization(double kappa);
// Small, identical C++/Slang PCG hash RNG; no mutable global state.
class Rng {
  public:
    explicit Rng(uint32_t seed = 1) : state_(seed) {}
    // Decorrelated initial state of stream `stream` (pixel, sample...) for a frame seed: two
    // PCG hash rounds, identical to cynpgStreamSeed in cynpg_math.slang.
    [[nodiscard]] static uint32_t streamSeed(uint32_t stream, uint32_t seed);
    uint32_t nextU32();
    float uniform(); // strictly (0,1), 23 random mantissa bits
  private:
    uint32_t state_;
};
struct DirectionSample {
    Vec3 direction;
    float pdf = 0;
    bool fromGuide = false;
};
double vmfLogPdf(Vec3 mu, double kappa, Vec3 omega);
double vmfPdf(Vec3 mu, double kappa, Vec3 omega);
Vec3 sampleVmf(Vec3 mu, double kappa, float u, float v);
// Precondition (throws std::invalid_argument otherwise): 1 <= count <= maxLobes and
// raw.size() >= 5 * count. Non-finite raw values decode to a uniform mixture (no throw).
VmfMixture decodeVmf(std::span<const float> raw, uint32_t count, float kappaMax = 500);
double cynpgEvalVmfMixturePdf(const VmfMixture& mixture, Vec3 omega);
DirectionSample cynpgSampleVmfMixture(const VmfMixture& mixture, Rng& rng);
float defensiveAlpha(float alpha);
// One-sample defensive MIS: pdf = (1 - alpha) * bsdfPdf + alpha * guidePdf. The density of the
// technique that drew the sample is reused (sample.pdf), so each density is evaluated once.
// sampleBsdf(rng).pdf must equal pdfBsdf(direction), as for every ICynpgBsdf.
template <class BsdfSample, class BsdfPdf>
DirectionSample cynpgSampleGuidedMis(const VmfMixture& lobes, BsdfSample&& sampleBsdf,
                                     BsdfPdf&& pdfBsdf, float alpha, Rng& rng) {
    alpha = defensiveAlpha(alpha);
    const bool guide = rng.uniform() < alpha;
    auto sample = guide ? cynpgSampleVmfMixture(lobes, rng) : sampleBsdf(rng);
    const double g = guide ? double(sample.pdf) : cynpgEvalVmfMixturePdf(lobes, sample.direction);
    const double b = guide ? double(pdfBsdf(sample.direction)) : double(sample.pdf);
    sample.pdf = static_cast<float>((1 - alpha) * b + alpha * g);
    sample.fromGuide = guide;
    return sample;
}
Vec3 toWorld(Vec3 axis, Vec3 local);
DirectionSample sampleCosineHemisphere(Vec3 normal, Rng& rng);
float cosineHemispherePdf(Vec3 normal, Vec3 direction);

struct KlResult {
    double loss = 0;
    std::array<double, 5 * maxLobes> gradient{};
};
// Precondition (throws std::invalid_argument otherwise): valid decodeVmf layout, finite raw values
// and direction, finite weight >= 0, finite epsilon > 0, finite kappaMax > 0. The sessions filter
// their inputs before calling it and never let it throw.
KlResult computeKlGradient(std::span<const float> raw, uint32_t count, Vec3 direction,
                           double weight, double epsilon = 1e-12, double kappaMax = 500);
// Per-sample dKL/dOutput, clipped componentwise to [-gradientClip, gradientClip], for CyNNL's split
// training API (trainStepFromOutputGrad / recordTrainBackward). The sessions scale the batch by
// 1/N, so the network receives the batch-mean KL gradient. Padding outputs get 0. Returns the KL
// loss. Same preconditions as computeKlGradient, plus gradient.size() == predictions.size() and a
// finite gradientClip > 0.
double computeKlOutputGradient(std::span<const float> predictions, uint32_t count, Vec3 direction,
                               double weight, std::span<float> gradient, float gradientClip = 10,
                               float epsilon = 1e-12f, float kappaMax = 500);
// Importance weight of an observation, luminance / pdf, in the unit of the radiance (at most 1e30);
// 0 for an invalid one.
double importanceWeight(Vec3 incidentRadiance, float generatingPdf, float epsilon = 1e-12f);
// Its weight in the KL loss: relative to `mean` (the running mean of the importance weights, see
// NpgConfig::normalizeTrainingWeight; 1 keeps the unit of the radiance), then capped to maxWeight.
// 0 when mean is 0: nothing has been lit yet.
double trainingWeight(Vec3 incidentRadiance, float generatingPdf, float maxWeight = 100,
                      float epsilon = 1e-12f, double mean = 1);
struct GradientCheck {
    double maxAbsoluteError = 0, maxRelativeError = 0;
    uint32_t worstIndex = 0;
    bool passed = true;
};
GradientCheck checkKlGradient(std::span<const float> raw, uint32_t count, Vec3 direction,
                              double weight = 1, double step = 2e-3, double tolerance = 3e-4);
} // namespace cynpg
