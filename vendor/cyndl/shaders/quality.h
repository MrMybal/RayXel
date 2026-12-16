// SPDX-License-Identifier: MIT
// Include after shared.h. All radiances here exclude primary emission.
#ifdef __cplusplus
using std::exp2;
using std::log2;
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
float qGradient(float pred,float target,bool logged) {
    if (target<0.f) return 0.f;
    if (!logged) return 2.f*(pred-target)/(pred*pred+.08f);
    // d/dz [z*ln2 + (1+y)*2^-z], where z=log2(1+p). With noisy labels
    // the optimum is the arithmetic mean of y rather than its geometric mean.
    // Limit only the gradient ratio for rare outliers, never the saved HDR.
    return .69314718f*(1.f-exp2(min(6.f,target-pred)));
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
