// SPDX-License-Identifier: MIT
#include "cynm/core/reference.hpp"
namespace cynm {
float filteredBand(float c, float f, float lod) {
    float footprint = std::exp2(std::clamp(lod, 0.f, 3.f)) / 512.f;
    float k = 2 * pi * f * footprint;
    return std::sin(2 * pi * f * c) * std::exp(-.5f * k * k);
}
std::string_view ReferenceMaterial::name() const {
    switch (kind_) {
    case ReferenceKind::CarPaint:
        return "car-paint";
    case ReferenceKind::Velvet:
        return "velvet";
    case ReferenceKind::BrushedMetal:
        return "brushed-metal";
    default:
        return "woven-cloth";
    }
}
Guide ReferenceMaterial::guide() const {
    switch (kind_) {
    case ReferenceKind::CarPaint:
        return {.2f, .32f, .22f, .22f};
    case ReferenceKind::Velvet:
        return {.8f, .55f, .03f, .4f};
    case ReferenceKind::BrushedMetal:
        return {.12f, .4f, .08f, .28f};
    default:
        return {.72f, .55f, .03f, .4f};
    }
}
uint32_t ReferenceMaterial::gridResolution() const {
    return kind_ == ReferenceKind::BrushedMetal ? standardGridResolution : fineGridResolution;
}
PbrParameters ReferenceMaterial::parameters(Vec2 uv, float lod, Vec3 wo) const {
    PbrParameters p;
    float a = filteredBand(uv.x, 48, lod), b = filteredBand(uv.y, 64, lod),
          g = std::pow(1 - saturate(wo.z), 2.f);
    switch (kind_) {
    case ReferenceKind::CarPaint: {
        float flakes = .5f + .5f * a * b;
        p.albedo = {.38f + .18f * flakes, .035f + .035f * flakes, .018f};
        p.metallic = .85f;
        p.roughnessX = .22f + .16f * (1 - flakes);
        p.roughnessY = .34f;
        p.clearcoat = .95f;
        p.clearcoatRoughness = .2f;
        p.normalTangent = {.08f * a, .08f * b};
        break;
    }
    case ReferenceKind::Velvet: {
        float phase = 2 * pi * (.2f + .5f * g) + .25f * a;
        p.albedo = {.25f + .18f * std::sin(phase), .22f + .16f * std::sin(phase + 2.1f),
                    .28f + .2f * std::sin(phase + 4.2f)};
        p.roughnessX = .65f;
        p.roughnessY = .5f;
        p.sheenTint = {.5f + .4f * g, .25f, .6f};
        p.sheenRoughness = .25f;
        break;
    }
    case ReferenceKind::BrushedMetal: {
        float scratches = 0;
        for (int i = 0; i < 4; i++)
            scratches += filteredBand(uv.y, 16.f * std::exp2(float(i)), lod) * (.125f / (1 + i));
        p.albedo = Vec3(.65f + scratches);
        p.metallic = 1;
        p.roughnessX = .22f + .04f * lod;
        p.roughnessY = .58f + .02f * lod;
        p.normalTangent = {0, .12f * scratches};
        break;
    }
    case ReferenceKind::WovenCloth: {
        float weave = a * b;
        p.albedo = lerp(Vec3{.12f, .3f, .6f}, Vec3{.65f, .16f, .06f}, .5f + .5f * weave);
        p.roughnessX = .55f + .08f * a;
        p.roughnessY = .55f + .08f * b;
        p.normalTangent = {.18f * a, .18f * b};
        p.sheenTint = {.12f, .14f, .2f};
        break;
    }
    }
    return sanitize(p);
}
Vec3 ReferenceMaterial::modulation(const SurfaceSample &s) const {
    Vec3 sum = (s.wi + s.wo) * .5f, delta = abs(s.wi - s.wo) * .5f;
    float a = filteredBand(s.uv.x, 48, s.lod), b = filteredBand(s.uv.y, 64, s.lod);
    Vec3 c;
    switch (kind_) {
    case ReferenceKind::CarPaint: {
        float flakes = .5f + .5f * a * b;
        float sparkle = std::pow(saturate(sum.z), 8.f);
        c = {.35f + .38f * flakes + .18f * sparkle, .16f + .15f * flakes + .2f * sparkle,
             .12f + .1f * flakes + .2f * sparkle};
        break;
    }
    case ReferenceKind::Velvet: {
        float grazing = std::pow(saturate(1 - s.wi.z) * saturate(1 - s.wo.z), .35f),
              phase = 2 * pi * (sum.z + .2f * delta.x) + .15f * a;
        c = {.4f + .2f * std::sin(phase) + .25f * grazing,
             .35f + .18f * std::sin(phase + 2.1f) + .2f * grazing,
             .4f + .2f * std::sin(phase + 4.2f) + .25f * grazing};
        break;
    }
    case ReferenceKind::BrushedMetal: {
        float scratches = 0;
        for (int i = 0; i < 4; i++)
            scratches += filteredBand(s.uv.y, 16.f * std::exp2(float(i)), s.lod) * (.08f / (i + 1));
        float anis = .1f * (delta.x * delta.x - delta.y * delta.y);
        c = Vec3(.65f + scratches + anis);
        break;
    }
    default: {
        float weave = .5f + .5f * a * b;
        c = lerp(Vec3{.18f, .34f, .65f}, Vec3{.65f, .22f, .14f}, weave) * (.8f + .15f * sum.z);
        break;
    }
    }
    return clamp01(c);
}
Vec3 ReferenceMaterial::brdf(const SurfaceSample &s) const {
    return modulation(s) * evalEnvelope(guide(), s.wi, s.wo);
}
} // namespace cynm
