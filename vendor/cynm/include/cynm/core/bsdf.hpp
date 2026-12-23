// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/math.hpp"
#include <array>
namespace cynm {
struct PbrParameters {
    Vec3 albedo{.5f};
    Vec2 normalTangent{};
    float roughnessX = .4f, roughnessY = .4f, metallic = 0, clearcoat = 0, clearcoatRoughness = .2f;
    Vec3 sheenTint{};
    float sheenRoughness = .5f;
};
struct Guide {
    float diffuseWeight = .4f, specRoughness = .4f, coatWeight = .1f, coatRoughness = .2f;
};
struct BsdfSample {
    Vec3 wi{};
    float pdf = 0;
    bool aboveSurface = false;
};
PbrParameters sanitize(PbrParameters p);
Guide sanitize(Guide g);
float ggxD(Vec3 h, float alphaX, float alphaY);
float ggxG1(Vec3 w, float alphaX, float alphaY);
Vec3 evalPbr(const PbrParameters &, Vec3 wi, Vec3 wo);
float evalEnvelope(const Guide &, Vec3 wi, Vec3 wo);
float guidePdf(const Guide &, Vec3 wi, Vec3 wo);
// Below-surface GGX events are retained. Never rejection-resample this distribution.
BsdfSample sampleGuide(const Guide &, Vec3 wo, float choose, Vec2 u);
float powerHeuristic(float a, float b);
std::array<float, 14> packParameters(const PbrParameters &);
PbrParameters unpackParameters(const float *);
} // namespace cynm
