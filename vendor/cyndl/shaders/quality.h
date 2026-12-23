// SPDX-License-Identifier: MIT
// Include after shared.h. All radiances here exclude primary emission.
#ifdef __cplusplus
using std::exp2;
using std::log2;
inline uint asuint(float v) {
    return std::bit_cast<uint>(v);
}
#else
struct QualitySurface {
    GBuffer g;
    float3 kd, f0, kt;
    float ior, transmission, coat, subsurface;
    uint material, instance;
    float motionX, motionY;
};
struct Radiance {
    float3 diffuse, specular, transmitted;
};
struct QualitySample {
    uint pixel;
    Radiance light;
};
struct IndirectGuide {
    float3 incident;
    float confidence;
};
struct ReflectionGuide {
    float2 delta;
    float hitDistance, confidence;
};
#endif
// Whether two points of a surface are the same seen from here, d apart. A pixel
// of a floor seen at a low angle covers metres of it along the view, so within
// the plane that direction does not count.
bool qSamePlace(float3 d, float3 normal, float3 view, float tolerance) {
    float3 side = d - view * dot(d, view);
    return abs(dot(d, normal)) < tolerance && dot(side, side) < tolerance * tolerance;
}
// Storage of the history. A half float is rounded to the nearest here: a GPU may
// round its own conversion down, and what accumulates would darken.
uint qHalf(float v) {
    v = min(max(v, 0.f), 65504.f);
    return v < 6.1035156e-5f ? uint(v * 16777216.f + .5f) : ((asuint(v) + 0x1000u) >> 13) - 0x1c000u;
}
uint qHalves(float a, float b) {
    return qHalf(a) | (qHalf(b) << 16);
}
// The half float to keep of v, that blends `now` into `last`. The last steps of a
// blend are smaller than the rounding, and would leave it short of its target.
uint qSettled(float v, float last, float now) {
    uint h = qHalf(v), from = qHalf(last), to = qHalf(now);
    if (h != from || from == to)
        return h;
    return to > from ? h + 1u : h - 1u;
}
// A unit vector unfolded from an octahedron. Never has all its bits set.
uint qPackUnit(float3 v) {
    float s = 1.f / (abs(v.x) + abs(v.y) + abs(v.z));
    float x = v.x * s, y = v.y * s;
    if (v.z < 0.f) {
        float a = (1.f - abs(y)) * (x >= 0.f ? 1.f : -1.f);
        y = (1.f - abs(x)) * (y >= 0.f ? 1.f : -1.f);
        x = a;
    }
    return uint(x * 32767.f + 32767.5f) | (uint(y * 32767.f + 32767.5f) << 16);
}
float3 qUnpackUnit(uint v) {
    float x = (float(v & 65535u) - 32767.f) / 32767.f, y = (float(v >> 16) - 32767.f) / 32767.f;
    float z = 1.f - abs(x) - abs(y), t = max(-z, 0.f);
    return normalize(float3(x >= 0.f ? x - t : x + t, y >= 0.f ? y - t : y + t, z));
}
// Material and instance. The numbers of a scene are small, and stay distinct.
uint qSurfaceIds(uint material, uint instance) {
    return ((material ^ (material >> 16)) & 65535u) | ((instance ^ (instance >> 16)) << 16);
}
float3 qFresnel(QualitySurface s) {
    float a = 1.f - saturate(dot(s.g.normal, s.g.view));
    return s.f0 + (rgb(1.f) - s.f0) * (a * a * a * a * a);
}
float3 qDivisor(float3 v) {
    return float3(max(v.x, .001f), max(v.y, .001f), max(v.z, .001f));
}
float3 qEncode(float3 c, bool logged) {
    c = positive(c);
    return logged ? float3(log2(1.f + c.x), log2(1.f + c.y), log2(1.f + c.z)) : c;
}
float3 qDecode(float3 c, bool logged) {
    c = positive(c);
    // Guard exp2 against invalid peaks outside the trained range.
    return logged ? float3(exp2(min(c.x, 60.f)), exp2(min(c.y, 60.f)), exp2(min(c.z, 60.f))) - rgb(1.f) : c;
}
Radiance qTarget(QualitySurface s, Radiance light, bool logged) {
    float3 d = positive(light.diffuse) / qDivisor(s.kd);
    float3 t = positive(light.transmitted) / qDivisor(s.kt);
    // Keep energy from channels with zero or tiny modulation factors.
    float3 residual = positive(light.diffuse - s.kd * d) + positive(light.transmitted - s.kt * t);
    float3 r = (positive(light.specular) + residual) / qDivisor(qFresnel(s));
    Radiance result = {qEncode(d, logged), qEncode(r, logged), qEncode(t, logged)};
    return result;
}
Radiance qDecodeLobes(Radiance a, bool logged) {
    Radiance r = {qDecode(a.diffuse, logged), qDecode(a.specular, logged), qDecode(a.transmitted, logged)};
    return r;
}
// A negative label masks an unobservable lobe. Black glass should not teach
// the diffuse head, and opaque walls carry no information about transmission.
float3 qMasked(float3 x, float3 factor) {
    return float3(factor.x > 0 ? x.x : -1.f, factor.y > 0 ? x.y : -1.f, factor.z > 0 ? x.z : -1.f);
}
// Split only the observable part. Tiny-modulation residuals remain in the
// specular target computed by qLabels on the original, unsplit sample.
float3 qSeparateDiffuse(QualitySurface a, float3 total, float3 direct, bool logged,
#ifdef __cplusplus
                       Radiance& labels) {
#else
                       inout Radiance labels) {
#endif
    float3 d = positive(total);
    float3 indirect = positive(d - positive(direct));
    float3 divisor = qDivisor(a.kd);
    labels.diffuse = qMasked(qEncode((d - indirect) / divisor, logged), a.kd);
    return qMasked(qEncode(indirect / divisor, logged), a.kd);
}
float3 qGuidedDiffuse(QualitySurface a, float3 direct, float3 indirect, IndirectGuide guide) {
    // Values here are demodulated. The host decides whether a probe is
    // trustworthy. Unsupported materials use the neural result exclusively.
    float w = saturate(guide.confidence) * saturate(1.f - a.transmission) * saturate(1.f - a.subsurface);
    return a.kd * (direct + indirect * (1.f - w) + positive(guide.incident) * w);
}
Radiance qLabels(QualitySurface a, Radiance light, bool logged) {
    Radiance r=qTarget(a,light,logged);
    r.diffuse=qMasked(r.diffuse,a.kd);
    r.transmitted=qMasked(r.transmitted,a.kt);
    if (a.g.depth<=0) r.diffuse=r.specular=r.transmitted=rgb(-1.f);
    return r;
}
float qGradient(float pred,float target,bool logged,bool raw) {
    if (target<0.f) return 0.f;
    // d/dz [z*ln2 + (1+y)*2^-z], where z=log2(1+p). With noisy labels
    // the optimum is the arithmetic mean of y rather than its geometric mean.
    // Limit only the gradient ratio for rare outliers, never the saved HDR.
    float g = logged ? .69314718f*(1.f-exp2(min(6.f,target-pred))) : 2.f*(pred-target)/(pred*pred+.08f);
    // The network multiplies by the Softplus slope 1-exp(-pred). Cancel it down
    // to a black floor, so a prediction that fell too low can still come back.
    return raw ? g/max(1e-4f,1.f-exp(-pred)) : g;
}
Radiance qModulate(QualitySurface s, Radiance a) {
    Radiance r = {s.kd * a.diffuse, qDivisor(qFresnel(s)) * a.specular, s.kt * a.transmitted};
    if (s.g.depth <= 0.f) {
        r.diffuse = rgb(0.f);
        r.specular = rgb(0.f);
        r.transmitted = rgb(0.f);
    }
    return r;
}
float3 qSum(Radiance a) {
    return a.diffuse + a.specular + a.transmitted;
}
