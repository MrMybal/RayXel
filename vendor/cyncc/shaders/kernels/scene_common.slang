// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Shared GPU analytic caustic scene geometry & optics ("Glass Sphere + Gold Ring + Wavy Water").
// Mirrors include/cyncc/core/caustic_scene.hpp and src/core/caustic_scene.cpp identically.

module scene_common;

__exported import cyncc;

public static const uint CASTER_GLASS_SPHERE = 1u << 0;
public static const uint CASTER_GOLD_RING    = 1u << 1;
public static const uint CASTER_WATER_WAVES  = 1u << 2;

public static const uint HIT_NONE         = 0u;
public static const uint HIT_FLOOR        = 1u;
public static const uint HIT_GLASS_SPHERE = 2u;
public static const uint HIT_GOLD_RING    = 3u;
public static const uint HIT_WATER        = 4u;

// Bit-exact mirror of cyncc::CausticSceneParams (176 bytes).
public struct CausticSceneParams {
    public float3 cameraPos;
    public float  cameraFovYDeg;

    public float3 cameraTarget;
    public float  time;

    public float3 lightPos;
    public float  lightPower;

    public float3 lightColor;
    public uint   activeCasters;

    public float3 sphereCenter;
    public float  sphereRadius;

    public float  glassCauchyA;
    public float  glassCauchyB;
    public uint   enableDispersion;
    public float  floorHalfExtent;

    public float3 ringCenter;
    public float  ringInnerRadius;

    public float3 goldF0;
    public float  ringHeight;

    public float  ringOuterRadius;
    public float  waterBaseY;
    public float  waterHalfX;
    public float  waterHalfZ;

    public float3 waterCenter;
    public float  waterWaveAmp;

    public float  waterIor;
    public float  waterWaveFreq;
    public float  waterWaveSpeed;
    public uint   floorCheckerboard;
};

public struct RayHit {
    public float  t;
    public float3 pos;
    public float3 normal;
    public uint   kind;
};

// Optics (Snell-Descartes, Fresnel, Cauchy dispersion)
public float sceneCauchyIor(float a, float b, float wavelengthUm) {
    float lam = max(wavelengthUm, 0.1);
    return a + b / (lam * lam);
}

public float sceneGlassIorForChannel(CausticSceneParams p, uint ch) {
    float lam = (ch == 0u) ? 0.650 : ((ch == 1u) ? 0.550 : 0.450);
    return sceneCauchyIor(p.glassCauchyA, (p.enableDispersion != 0u) ? p.glassCauchyB : 0.0, lam);
}

public float3 sceneReflect(float3 wi, float3 n) {
    return cynccSafeNormalize(wi - 2.0 * dot(wi, n) * n);
}

public float sceneFresnelDielectric(float cosThetaI, float etaI, float etaT) {
    cosThetaI = clamp(cosThetaI, 0.0, 1.0);
    float sin2I = max(0.0, 1.0 - cosThetaI * cosThetaI);
    float eta = etaI / max(etaT, 1e-6);
    float sin2T = eta * eta * sin2I;
    if (sin2T >= 1.0) return 1.0;
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    float rParl = ((etaT * cosThetaI) - (etaI * cosT)) / max((etaT * cosThetaI) + (etaI * cosT), 1e-8);
    float rPerp = ((etaI * cosThetaI) - (etaT * cosT)) / max((etaI * cosThetaI) + (etaT * cosT), 1e-8);
    return clamp(0.5 * (rParl * rParl + rPerp * rPerp), 0.0, 1.0);
}

public float3 sceneFresnelConductor(float cosThetaI, float3 f0) {
    float c = clamp(1.0 - clamp(cosThetaI, 0.0, 1.0), 0.0, 1.0);
    float c2 = c * c;
    return f0 + (float3(1.0, 1.0, 1.0) - f0) * (c2 * c2 * c);
}

public bool sceneRefractSnell(float3 wi, float3 n, float eta, out float3 wt) {
    float cosI = clamp(-dot(wi, n), 0.0, 1.0);
    float sin2T = eta * eta * max(0.0, 1.0 - cosI * cosI);
    if (sin2T >= 1.0) {
        wt = float3(0.0, 0.0, 0.0);
        return false;
    }
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    wt = cynccSafeNormalize(eta * wi + (eta * cosI - cosT) * n);
    return true;
}

public float3 sceneScatterDielectric(float3 rayDir, float3 outwardNormal, float ior, float uRand) {
    bool entering = dot(rayDir, outwardNormal) < 0.0;
    float3 n = entering ? outwardNormal : -outwardNormal;
    float etaI = entering ? 1.0 : ior;
    float etaT = entering ? ior : 1.0;
    float cosI = clamp(-dot(rayDir, n), 0.0, 1.0);
    float fR = sceneFresnelDielectric(cosI, etaI, etaT);
    float3 wt;
    if (uRand < fR || !sceneRefractSnell(rayDir, n, etaI / etaT, wt)) {
        return sceneReflect(rayDir, n);
    }
    return wt;
}

// Geometry
public void sceneEvalWater(CausticSceneParams p, float x, float z, out float outY, out float outDhDx, out float outDhDz) {
    float lx = x - p.waterCenter.x;
    float lz = z - p.waterCenter.z;
    float k = p.waterWaveFreq;
    float w = p.waterWaveSpeed * p.time;
    float a1 = p.waterWaveAmp;
    float a2 = p.waterWaveAmp * 0.55;

    float p1 = k * lx + w;
    float p2 = k * 0.85 * lz - 0.8 * w;
    float p3 = k * 1.15 * (0.7071 * lx + 0.7071 * lz) + 1.25 * w;
    float p4 = k * 0.95 * (0.7071 * lx - 0.7071 * lz) - 1.05 * w;

    float s1 = sin(p1), c1 = cos(p1);
    float s2 = sin(p2), c2 = cos(p2);
    float s3 = sin(p3), c3 = cos(p3);
    float s4 = sin(p4), c4 = cos(p4);

    outY = p.waterBaseY + a1 * (s1 * c2) + a2 * (0.5 * s3 + 0.5 * c4);
    outDhDx = a1 * (k * c1 * c2) + a2 * (0.5 * k * 1.15 * 0.7071 * c3 - 0.5 * k * 0.95 * 0.7071 * s4);
    outDhDz = a1 * (-k * 0.85 * s1 * s2) + a2 * (0.5 * k * 1.15 * 0.7071 * c3 + 0.5 * k * 0.95 * 0.7071 * s4);
}

public float3 sceneFloorAlbedo(CausticSceneParams p, float x, float z) {
    if (p.floorCheckerboard == 0u) return float3(0.75, 0.74, 0.72);
    int ix = int(floor(x * 2.0));
    int iz = int(floor(z * 2.0));
    bool even = ((ix + iz) & 1) == 0;
    return even ? float3(0.78, 0.76, 0.73) : float3(0.62, 0.61, 0.59);
}

bool intersectFloor(float3 ro, float3 rd, float halfExt, float tMin, float tMax, inout RayHit best) {
    if (abs(rd.y) < 1e-7) return false;
    float t = -ro.y / rd.y;
    if (t <= tMin || t >= tMax) return false;
    float x = ro.x + t * rd.x;
    float z = ro.z + t * rd.z;
    if (abs(x) > halfExt || abs(z) > halfExt) return false;
    best.t = t;
    best.pos = float3(x, 0.0, z);
    best.normal = float3(0.0, 1.0, 0.0);
    best.kind = HIT_FLOOR;
    return true;
}

bool intersectSphere(float3 ro, float3 rd, float3 center, float radius, float tMin, float tMax, inout RayHit best) {
    float3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0) return false;
    float s = sqrt(disc);
    float t = -b - s;
    if (t <= tMin || t >= tMax) {
        t = -b + s;
        if (t <= tMin || t >= tMax) return false;
    }
    best.t = t;
    best.pos = ro + t * rd;
    best.normal = (best.pos - center) / radius;
    best.kind = HIT_GLASS_SPHERE;
    return true;
}

void testRingWall(float3 ro, float3 rd, CausticSceneParams p, float radius, bool inward,
                  float tMin, inout float bestT, inout float3 bestPos, inout float3 bestN, inout bool found) {
    float ox = ro.x - p.ringCenter.x;
    float oz = ro.z - p.ringCenter.z;
    float a = rd.x * rd.x + rd.z * rd.z;
    if (a < 1e-10) return;
    float b = ox * rd.x + oz * rd.z;
    float c = ox * ox + oz * oz - radius * radius;
    float disc = b * b - a * c;
    if (disc < 0.0) return;
    float s = sqrt(disc);
    float ts[2] = { (-b - s) / a, (-b + s) / a };
    [unroll]
    for (int k = 0; k < 2; ++k) {
        float t = ts[k];
        if (t <= tMin || t >= bestT) continue;
        float y = ro.y + t * rd.y;
        if (y < 0.0 || y > p.ringHeight) continue;
        float hx = ox + t * rd.x;
        float hz = oz + t * rd.z;
        float3 n = float3(hx / radius, 0.0, hz / radius);
        if (inward) n = -n;
        bestT = t;
        bestPos = ro + t * rd;
        bestN = n;
        found = true;
    }
}

bool intersectGoldRing(float3 ro, float3 rd, CausticSceneParams p, float tMin, float tMax, inout RayHit best) {
    bool found = false;
    float bestT = tMax;
    float3 bestPos = float3(0.0, 0.0, 0.0);
    float3 bestN = float3(0.0, 1.0, 0.0);

    testRingWall(ro, rd, p, p.ringInnerRadius, true, tMin, bestT, bestPos, bestN, found);
    testRingWall(ro, rd, p, p.ringOuterRadius, false, tMin, bestT, bestPos, bestN, found);

    if (abs(rd.y) > 1e-7) {
        float tTop = (p.ringHeight - ro.y) / rd.y;
        if (tTop > tMin && tTop < bestT) {
            float hx = (ro.x - p.ringCenter.x) + tTop * rd.x;
            float hz = (ro.z - p.ringCenter.z) + tTop * rd.z;
            float r2 = hx * hx + hz * hz;
            if (r2 >= p.ringInnerRadius * p.ringInnerRadius && r2 <= p.ringOuterRadius * p.ringOuterRadius) {
                bestT = tTop;
                bestPos = ro + tTop * rd;
                bestN = float3(0.0, 1.0, 0.0);
                found = true;
            }
        }
    }
    if (found) {
        best.t = bestT;
        best.pos = bestPos;
        best.normal = bestN;
        best.kind = HIT_GOLD_RING;
    }
    return found;
}

bool slabAxis(float o, float d, float lo, float hi, inout float t0, inout float t1) {
    if (abs(d) < 1e-8) return (o >= lo && o <= hi);
    float inv = 1.0 / d;
    float a = (lo - o) * inv;
    float b = (hi - o) * inv;
    if (a > b) { float tmp = a; a = b; b = tmp; }
    t0 = max(t0, a);
    t1 = min(t1, b);
    return t0 <= t1;
}

bool intersectWater(float3 ro, float3 rd, CausticSceneParams p, float tMin, float tMax, inout RayHit best) {
    float maxAmp = p.waterWaveAmp * 1.75 + 0.005;
    float3 bMin = float3(p.waterCenter.x - p.waterHalfX, p.waterBaseY - maxAmp, p.waterCenter.z - p.waterHalfZ);
    float3 bMax = float3(p.waterCenter.x + p.waterHalfX, p.waterBaseY + maxAmp, p.waterCenter.z + p.waterHalfZ);

    float t0 = tMin;
    float t1 = tMax;
    if (!slabAxis(ro.x, rd.x, bMin.x, bMax.x, t0, t1)) return false;
    if (!slabAxis(ro.y, rd.y, bMin.y, bMax.y, t0, t1)) return false;
    if (!slabAxis(ro.z, rd.z, bMin.z, bMax.z, t0, t1)) return false;

    const int kSteps = 16;
    float dt = (t1 - t0) / float(kSteps);
    float prevT = t0;
    float h0, gx, gz;
    float3 pPrev = ro + prevT * rd;
    sceneEvalWater(p, pPrev.x, pPrev.z, h0, gx, gz);
    float prevF = pPrev.y - h0;

    for (int i = 1; i <= kSteps; ++i) {
        float curT = t0 + float(i) * dt;
        float3 pCur = ro + curT * rd;
        float hCur;
        sceneEvalWater(p, pCur.x, pCur.z, hCur, gx, gz);
        float curF = pCur.y - hCur;
        if ((prevF >= 0.0 && curF <= 0.0) || (prevF <= 0.0 && curF >= 0.0)) {
            float lo = prevT;
            float hi = curT;
            float fLo = prevF;
            for (int b = 0; b < 8; ++b) {
                float mid = 0.5 * (lo + hi);
                float3 pm = ro + mid * rd;
                float hm;
                sceneEvalWater(p, pm.x, pm.z, hm, gx, gz);
                float fm = pm.y - hm;
                if ((fLo >= 0.0 && fm <= 0.0) || (fLo <= 0.0 && fm >= 0.0)) {
                    hi = mid;
                } else {
                    lo = mid;
                    fLo = fm;
                }
            }
            float tHit = 0.5 * (lo + hi);
            float3 pos = ro + tHit * rd;
            float hh;
            sceneEvalWater(p, pos.x, pos.z, hh, gx, gz);
            best.t = tHit;
            best.pos = pos;
            best.normal = cynccSafeNormalize(float3(-gx, 1.0, -gz));
            best.kind = HIT_WATER;
            return true;
        }
        prevT = curT;
        prevF = curF;
    }
    return false;
}

public RayHit sceneIntersect(float3 ro, float3 rd, CausticSceneParams p, float tMin = 1e-4, float tMax = 1e6) {
    RayHit best;
    best.t = tMax;
    best.pos = float3(0.0, 0.0, 0.0);
    best.normal = float3(0.0, 1.0, 0.0);
    best.kind = HIT_NONE;

    intersectFloor(ro, rd, p.floorHalfExtent, tMin, best.t, best);
    if ((p.activeCasters & CASTER_GLASS_SPHERE) != 0u) {
        intersectSphere(ro, rd, p.sphereCenter, p.sphereRadius, tMin, best.t, best);
    }
    if ((p.activeCasters & CASTER_GOLD_RING) != 0u) {
        intersectGoldRing(ro, rd, p, tMin, best.t, best);
    }
    if ((p.activeCasters & CASTER_WATER_WAVES) != 0u) {
        intersectWater(ro, rd, p, tMin, best.t, best);
    }
    return best;
}

public void sceneCameraRay(CausticSceneParams p, uint px, uint py, uint width, uint height, float jx, float jy,
                           out float3 ro, out float3 rd) {
    float3 forward = cynccSafeNormalize(p.cameraTarget - p.cameraPos);
    float3 right = cynccSafeNormalize(cross(forward, float3(0.0, 1.0, 0.0)));
    float3 up = cross(right, forward);
    float aspect = float(width) / float(max(height, 1u));
    float tanHalfFov = tan(0.5 * p.cameraFovYDeg * (CYNCC_PI / 180.0));
    float u = (2.0 * (float(px) + jx) / float(width) - 1.0) * aspect * tanHalfFov;
    float v = (1.0 - 2.0 * (float(py) + jy) / float(height)) * tanHalfFov;
    ro = p.cameraPos;
    rd = cynccSafeNormalize(forward + right * u + up * v);
}

public float3 sceneSampleCone(float3 axis, float cosMax, float u1, float u2, out float solidAngle) {
    float cosT = 1.0 - u1 * (1.0 - cosMax);
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = CYNCC_TWO_PI * u2;
    float3 t, b;
    cynccBuildOrthonormalBasis(axis, t, b);
    solidAngle = CYNCC_TWO_PI * (1.0 - cosMax);
    return cynccSafeNormalize(t * (cos(phi) * sinT) + b * (sin(phi) * sinT) + axis * cosT);
}

public float3 sceneSampleCosineHemisphere(float3 n, float u1, float u2) {
    float r = sqrt(max(0.0, u1));
    float phi = CYNCC_TWO_PI * u2;
    float z = sqrt(max(0.0, 1.0 - u1));
    float3 t, b;
    cynccBuildOrthonormalBasis(n, t, b);
    return cynccSafeNormalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * z);
}
