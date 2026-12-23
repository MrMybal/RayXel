// SPDX-License-Identifier: MIT
// Shared scalar-layout math for C++20 and Slang.
#ifdef __cplusplus
using float3 = Vec3;
using std::abs;
using std::cos;
using std::floor;
using std::max;
using std::min;
using std::pow;
using std::sin;
using std::sqrt;
float saturate(float x) {
    return std::clamp(x, 0.f, 1.f);
}
#else
struct GBuffer {
    float3 position;
    float depth;
    float3 normal;
    float roughness;
    float3 view;
    float metallic;
    float3 albedo;
    float3 emissive;
};
struct LightCond {
    float3 sunDir;
    float timeOfDay;
    float lamps[4];
};
struct Lobes {
    float3 diffuseIncident;
    float3 specularRadiance;
};
struct Sample {
    GBuffer surface;
    LightCond light;
    Lobes target;
};
struct Pixel {
    float3 litHDR;
    float mirror;
};
struct SunMask {
    Lobes unoccluded;
    float visibility;
};
struct Bounds {
    float3 lo;
    float3 hi;
};
#endif

float3 rgb(float f) {
    return float3(f, f, f);
}
float3 unitBox(float3 p, Bounds bounds, bool contract) {
    float3 t = (p - bounds.lo) / (bounds.hi - bounds.lo);
    if (contract) {
        float3 v = t * 2.f - rgb(1.f);
        float r = max(1.f, sqrt(dot(v, v)));
        t = rgb(.5f) + v * ((2.f - 1.f / r) * .25f / r);
    }
    return float3(saturate(t.x), saturate(t.y), saturate(t.z));
}
// V is the unit vector towards the eye. Keep V intact for Fresnel and tracing.
float3 lightingDirection(GBuffer g, uint encoding) {
    return encoding == 1u ? g.normal * (2.f * dot(g.normal, g.view)) - g.view : g.view;
}
float3 schlick(GBuffer g) {
    float m = saturate(g.metallic);
    float3 f0 = rgb(.04f * (1.f - m)) + g.albedo * m;
    float a = 1.f - saturate(dot(g.normal, g.view));
    return f0 + (rgb(1.f) - f0) * (a * a * a * a * a);
}
Pixel shade(GBuffer g, Lobes b, float threshold) {
    Pixel p;
    p.litHDR = g.emissive;
    p.mirror = 0.f;
    if (g.depth > 0.f) {
        p.litHDR = p.litHDR + g.albedo * (1.f - saturate(g.metallic)) * b.diffuseIncident +
                   schlick(g) * b.specularRadiance;
        p.mirror = g.roughness < threshold ? 1.f : 0.f;
    }
    return p;
}
float3 positive(float3 c) {
    return float3(max(0.f, c.x), max(0.f, c.y), max(0.f, c.z));
}
Lobes correctSun(Lobes b, SunMask mask) {
    float k = 1.f - saturate(mask.visibility);
    b.diffuseIncident = positive(b.diffuseIncident - mask.unoccluded.diffuseIncident * k);
    b.specularRadiance = positive(b.specularRadiance - mask.unoccluded.specularRadiance * k);
    return b;
}
float3 bilateralWeights(GBuffer g, GBuffer h, float spatial) {
    float dz = abs(g.depth - h.depth) / max(.001f, .04f * g.depth);
    float dn = 1.f - saturate(dot(g.normal, h.normal));
    float dr = (g.roughness - h.roughness) * 12.f;
    float d = h.depth > 0.f ? spatial / (1.f + dz * dz + 100.f * dn) : 0.f;
    return float3(d, d / (1.f + dr * dr), 0.f);
}
// Whether the low-resolution points around a pixel are all in the sky, or so far
// behind it that they tell nothing. The pixel then needs its own prediction.
bool unanchored(float weights) {
    return weights < 1e-8f;
}
