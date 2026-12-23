// SPDX-License-Identifier: MIT
#include "cynm/core/bsdf.hpp"
namespace cynm {
PbrParameters sanitize(PbrParameters p) {
    p.albedo = clamp01(p.albedo);
    p.normalTangent.x = std::clamp(p.normalTangent.x, -.8f, .8f);
    p.normalTangent.y = std::clamp(p.normalTangent.y, -.8f, .8f);
    p.roughnessX = std::clamp(p.roughnessX, .08f, 1.f);
    p.roughnessY = std::clamp(p.roughnessY, .08f, 1.f);
    p.metallic = saturate(p.metallic);
    p.clearcoat = saturate(p.clearcoat);
    p.clearcoatRoughness = std::clamp(p.clearcoatRoughness, .08f, 1.f);
    p.sheenTint = clamp01(p.sheenTint);
    p.sheenRoughness = std::clamp(p.sheenRoughness, .08f, 1.f);
    return p;
}
Guide sanitize(Guide g) {
    g.diffuseWeight = std::clamp(g.diffuseWeight, .05f, 1.f);
    g.coatWeight = std::clamp(g.coatWeight, 0.f, 1 - g.diffuseWeight);
    g.specRoughness = std::clamp(g.specRoughness, .08f, 1.f);
    g.coatRoughness = std::clamp(g.coatRoughness, .08f, 1.f);
    return g;
}
float ggxD(Vec3 h, float ax, float ay) {
    if (h.z <= 0)
        return 0;
    float q = (h.x / ax) * (h.x / ax) + (h.y / ay) * (h.y / ay) + h.z * h.z;
    return 1 / (pi * ax * ay * q * q);
}
float ggxG1(Vec3 w, float ax, float ay) {
    if (w.z <= 0)
        return 0;
    float a = (ax * w.x) * (ax * w.x) + (ay * w.y) * (ay * w.y);
    return 2 * w.z / (w.z + std::sqrt(w.z * w.z + a));
}
static float microfacet(Vec3 wi, Vec3 wo, float ax, float ay) {
    if (wi.z <= 0 || wo.z <= 0)
        return 0;
    Vec3 h = normalize(wi + wo);
    return ggxD(h, ax, ay) * (ggxG1(wi, ax, ay) * ggxG1(wo, ax, ay)) / (4 * (wi.z * wo.z));
}
Vec3 evalPbr(const PbrParameters &input, Vec3 wi, Vec3 wo) {
    if (wi.z <= 0 || wo.z <= 0)
        return {};
    auto p = sanitize(input);
    Vec3 h = normalize(wi + wo);
    float s = .25f + .45f * p.metallic, c = .2f * p.clearcoat, t = .15f * maxComponent(p.sheenTint),
          d = std::max(0.f, 1 - s - c - t); // s + c + t reaches 1.05: never a negative diffuse lobe
    float f = std::pow(1 - saturate(dot(wi, h)), 5.f);
    Vec3 f0 = lerp(Vec3(.04f), p.albedo, p.metallic);
    Vec3 fresnel = f0 + (Vec3(1) - f0) * f;
    Vec3 result = p.albedo * (d / pi) + fresnel * (s * microfacet(wi, wo, p.roughnessX * p.roughnessX,
                                                                  p.roughnessY * p.roughnessY));
    result = result + Vec3(c * (.04f + .96f * f) *
                           microfacet(wi, wo, p.clearcoatRoughness * p.clearcoatRoughness,
                                      p.clearcoatRoughness * p.clearcoatRoughness));
    float grazing = std::pow((1 - wi.z) * (1 - wo.z), p.sheenRoughness);
    return result + p.sheenTint * (.15f * grazing / pi);
}
float evalEnvelope(const Guide &input, Vec3 wi, Vec3 wo) {
    auto g = sanitize(input);
    return wi.z <= 0 || wo.z <= 0 ? 0
                                  : g.diffuseWeight / pi +
                                        (1 - g.diffuseWeight - g.coatWeight) *
                                            microfacet(wi, wo, g.specRoughness * g.specRoughness,
                                                       g.specRoughness * g.specRoughness) +
                                        g.coatWeight * microfacet(wi, wo, g.coatRoughness * g.coatRoughness,
                                                                  g.coatRoughness * g.coatRoughness);
}
static float reflectionPdf(Vec3 wi, Vec3 wo, float rough) {
    Vec3 sum = wi + wo;
    if (dot(sum, sum) < 1e-20f)
        return 0;
    Vec3 h = normalize(sum);
    if (h.z < 0)
        h = -h;
    float wh = std::abs(dot(wo, h));
    if (wh <= 1e-12f)
        return 0;
    return ggxD(h, rough * rough, rough * rough) * h.z / (4 * wh);
}
float guidePdf(const Guide &input, Vec3 wi, Vec3 wo) {
    if (wo.z <= 0)
        return 0;
    auto g = sanitize(input);
    return g.diffuseWeight * std::max(0.f, wi.z) / pi +
           (1 - g.diffuseWeight - g.coatWeight) * reflectionPdf(wi, wo, g.specRoughness) +
           g.coatWeight * reflectionPdf(wi, wo, g.coatRoughness);
}
BsdfSample sampleGuide(const Guide &input, Vec3 wo, float choose, Vec2 u) {
    if (wo.z <= 0)
        return {};
    auto g = sanitize(input);
    Vec3 wi;
    if (choose < g.diffuseWeight)
        wi = cosineHemisphere(u);
    else {
        float rough = choose < 1 - g.coatWeight ? g.specRoughness : g.coatRoughness;
        float a = rough * rough;
        float z = std::sqrt((1 - u.x) / (1 + (a * a - 1) * u.x)), r = std::sqrt(std::max(0.f, 1 - z * z)),
              p = 2 * pi * u.y;
        Vec3 h{r * std::cos(p), r * std::sin(p), z};
        wi = h * (2 * dot(wo, h)) - wo;
    }
    return {wi, guidePdf(g, wi, wo), wi.z > 0};
}
float powerHeuristic(float a, float b) {
    float m = std::max(a, b);
    if (m <= 0)
        return 0;
    a /= m;
    b /= m;
    return a * a / (a * a + b * b);
}
std::array<float, 14> packParameters(const PbrParameters &p) {
    return {p.albedo.x,
            p.albedo.y,
            p.albedo.z,
            .5f + .5f * p.normalTangent.x,
            .5f + .5f * p.normalTangent.y,
            p.roughnessX,
            p.roughnessY,
            p.metallic,
            p.clearcoat,
            p.clearcoatRoughness,
            p.sheenTint.x,
            p.sheenTint.y,
            p.sheenTint.z,
            p.sheenRoughness};
}
PbrParameters unpackParameters(const float *v) {
    return sanitize({{v[0], v[1], v[2]},
                     {2 * v[3] - 1, 2 * v[4] - 1},
                     v[5],
                     v[6],
                     v[7],
                     v[8],
                     v[9],
                     {v[10], v[11], v[12]},
                     v[13]});
}
} // namespace cynm
