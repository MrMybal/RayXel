// SPDX-License-Identifier: MIT
// One path per sample. Next-event estimation for the two delta lights.
// The first interaction keeps the two BRDF lobes factored out.
uint scramble(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float rand01(uint x) {
    return float(scramble(x) >> 8) * (1.f / 16777216.f);
}
LightCond daylight(float t, float lamp) {
    LightCond l;
    float a = t * 6.2831853f;
    l.sunDir = normalize(float3(sin(a), -cos(a), -.32f));
    l.timeOfDay = t;
    l.lamps[0] = lamp;
    l.lamps[1] = 0;
    l.lamps[2] = 0;
    l.lamps[3] = 0;
    return l;
}
struct Hit {
    float t;
    float3 n;
    uint id;
};
float invDir(float d) {
    return abs(d) < 1.e-7f ? (d < 0 ? -1.e7f : 1.e7f) : 1.f / d;
}
Hit boxHit(Hit h, float3 o, float3 inv, float3 lo, float3 hi, uint id) {
    float3 a = (lo - o) * inv, b = (hi - o) * inv;
    float x = min(a.x, b.x), y = min(a.y, b.y), z = min(a.z, b.z);
    float t = max(max(x, y), z);
    float farT = min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z));
    if (t > .0001f && t < farT && t < h.t) {
        h.t = t;
        h.id = id;
        h.n = t == x   ? float3(inv.x < 0 ? 1.f : -1.f, 0, 0)
              : t == y ? float3(0, inv.y < 0 ? 1.f : -1.f, 0)
                       : float3(0, 0, inv.z < 0 ? 1.f : -1.f);
    }
    return h;
}
Hit intersectScene(float3 o, float3 d, float distanceLimit) {
    Hit h = {distanceLimit, float3(0, 0, 0), 0};
    float3 inv = float3(invDir(d.x), invDir(d.y), invDir(d.z));
    h = boxHit(h, o, inv, float3(-3, -.1f, -3), float3(3, 0, 4), 1);
    h = boxHit(h, o, inv, float3(-3.1f, 0, -3), float3(-3, 3.8f, 4), 2);
    h = boxHit(h, o, inv, float3(3, 0, -3), float3(3.1f, 3.8f, 4), 3);
    h = boxHit(h, o, inv, float3(-3, 0, -3.1f), float3(3, 3.8f, -3), 4);
    h = boxHit(h, o, inv, float3(-1.85f, 0, -1.7f), float3(-.6f, 2.1f, -.35f), 5);
    h = boxHit(h, o, inv, float3(-.6f, 0, .4f), float3(.12f, .64f, 1.3f), 6);
    float3 c = o - float3(1.05f, .85f, -.45f);
    float b = dot(c, d), disc = b * b - dot(c, c) + .85f * .85f;
    if (disc > 0.f) {
        float t = -b - sqrt(disc);
        if (t > .0001f && t < h.t) {
            h.t = t;
            h.id = 7;
            h.n = normalize(c + d * t);
        }
    }
    return h;
}
GBuffer surfaceAt(float3 o, float3 d, Hit h) {
    GBuffer g;
    g.position = o + d * h.t;
    g.depth = h.id == 0 ? 0.f : h.t;
    g.normal = h.n;
    g.view = -d;
    g.metallic = h.id == 7 ? 1.f : 0.f;
    g.roughness = h.id == 7 ? .2f : .78f;
    g.albedo = rgb(.68f);
    g.emissive = rgb(0.f);
    if (h.id == 1) {
        int check = int(floor(g.position.x * 8.f)) + int(floor(g.position.z * 8.f));
        g.albedo = rgb((check & 1) == 0 ? .84f : .08f);
    }
    if (h.id == 2)
        g.albedo = float3(.82f, .09f, .055f);
    if (h.id == 3)
        g.albedo = float3(.065f, .65f, .17f);
    if (h.id == 6)
        g.albedo = float3(.26f, .39f, .8f);
    if (h.id == 7)
        g.albedo = float3(.95f, .71f, .42f);
    return g;
}
// A negative roughness preserves the original scene at every bounce.
GBuffer testSurface(float3 o, float3 d, Hit h, float roughness) {
    GBuffer g = surfaceAt(o, d, h);
    if (roughness >= 0.f && (h.id == 5 || h.id == 7)) {
        g.metallic = 1.f;
        g.roughness = roughness;
    }
    return g;
}
GBuffer primary(uint i, uint w, uint h, float roughness, float cameraX) {
    float x = (float(i % w) + .5f - .5f * w) / float(h);
    float y = (.5f * h - float(i / w) - .5f) / float(h);
    float3 o = float3(cameraX, 1.85f, 4.35f);
    float3 d = normalize(float3(x - cameraX * .24f, y - .185f, -1.16f - .16f * y));
    return testSurface(o, d, intersectScene(o, d, 20.f), roughness);
}
float3 sky(float3 d, LightCond light) {
    float k = max(0.f, light.sunDir.y);
    return float3(.014f, .02f, .045f) + float3(.34f, .48f, .78f) * (k * (.55f + .45f * max(0.f, d.y)));
}
float3 bounceDir(float3 axis, float u, float v, float exponent) {
    float3 t = normalize(cross(axis, abs(axis.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0)));
    float a = 6.2831853f * u, ct = pow(v, 1.f / (exponent + 1.f));
    return axis * ct + (t * cos(a) + cross(axis, t) * sin(a)) * sqrt(max(0.f, 1.f - ct * ct));
}
Lobes directLight(GBuffer g, float3 o, float3 reflection, float exponent, float3 wi, float distanceLimit,
                  float3 energy) {
    Lobes l = {rgb(0.f), rgb(0.f)};
    float cosine = dot(g.normal, wi);
    if (cosine > 0.f && intersectScene(o, wi, distanceLimit).id == 0) {
        l.diffuseIncident = energy * (cosine * .318309886f);
        float highlight = pow(saturate(dot(reflection, wi)), exponent);
        l.specularRadiance = l.diffuseIncident * (highlight * (exponent + 2.f) * .5f);
    }
    return l;
}
Lobes pathSample(GBuffer g, LightCond light, uint seed, uint bounces, float testRoughness) {
    Lobes total = {rgb(0.f), rgb(0.f)};
    float3 gain = rgb(1.f);
    bool firstSpec = false;
    for (uint depth = 0; depth < bounces; ++depth) {
        if (g.depth <= 0.f)
            break;
        float3 o = g.position + g.normal * .0007f;
        float3 r = g.normal * (2.f * dot(g.normal, g.view)) - g.view;
        float expn = max(1.f, 2.f / (g.roughness * g.roughness) - 2.f);
        float elevation = max(0.f, light.sunDir.y);
        float3 sun =
            float3(5.f, 3.1f + 1.6f * elevation, 1.8f + 2.55f * elevation) * min(1.f, elevation * 5.f);
        Lobes a = directLight(g, o, r, expn, light.sunDir, 30.f, sun);
        float3 lamp = testRoughness >= 0.f ? float3(-1.60f, 1.68f, 1.2f) : float3(1.85f, 2.48f, 1.05f);
        float3 delta = lamp - o;
        float dist2 = dot(delta, delta);
        Lobes b = directLight(g, o, r, expn, delta / sqrt(dist2), sqrt(dist2),
                              float3(22, 5, 1.7f) * (light.lamps[0] / dist2));
        Lobes lit = {a.diffuseIncident + b.diffuseIncident, a.specularRadiance + b.specularRadiance};
        if (depth == 0)
            total = lit;
        else {
            float3 add = gain * shade(g, lit, 0.f).litHDR;
            if (firstSpec)
                total.specularRadiance = total.specularRadiance + add;
            else
                total.diffuseIncident = total.diffuseIncident + add;
        }
        if (depth + 1 == bounces)
            break;
        uint key = seed + depth * 0x85ebca6bu;
        float prob = depth == 0 ? .5f : (g.metallic > .5f ? .95f : .12f);
        bool spec = rand01(key) < prob;
        if (depth == 0)
            firstSpec = spec;
        float3 d = bounceDir(spec ? r : g.normal, rand01(key + 1), rand01(key + 2), spec ? expn : 1.f);
        float cosine = dot(d, g.normal);
        if (cosine <= 0.f)
            break;
        if (depth > 0)
            gain = gain * (spec ? schlick(g) : g.albedo * (1.f - g.metallic));
        gain = gain * (spec ? cosine * (expn + 2.f) / ((expn + 1.f) * prob) : 1.f / (1.f - prob));
        Hit h = intersectScene(o, d, 30.f);
        if (h.id == 0) {
            float3 env = sky(d, light) * gain;
            if (firstSpec)
                total.specularRadiance = total.specularRadiance + env;
            else
                total.diffuseIncident = total.diffuseIncident + env;
            break;
        }
        g = testSurface(o, d, h, testRoughness);
    }
    return total;
}
Lobes integrate(GBuffer g, LightCond light, uint seed, uint spp, uint bounces, float testRoughness) {
    Lobes l = {rgb(0.f), rgb(0.f)};
    for (uint j = 0; j < spp; ++j) {
        Lobes s = pathSample(g, light, scramble(seed + 0x9e3779b9u * j), bounces, testRoughness);
        l.diffuseIncident = l.diffuseIncident + s.diffuseIncident;
        l.specularRadiance = l.specularRadiance + s.specularRadiance;
    }
    l.diffuseIncident = l.diffuseIncident / float(spp);
    l.specularRadiance = l.specularRadiance / float(spp);
    return l;
}
LightCond trainingLight(uint key) {
    // Sample the centres of 128 time bins. Tests interpolate at bin boundaries.
    return daylight((float(scramble(key) % 128u) + .5f) / 128.f, float(scramble(key + 3u) & 1u));
}
uint sampleIndex(uint i, uint count, uint n, uint key) {
    return min(n - 1, uint((float(i) + rand01(key + 4u)) * float(n) / float(count)));
}
