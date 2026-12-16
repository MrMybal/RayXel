// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Shared analytical Cornell Box scene geometry & lighting (zero resource bindings,
// safely importable by both cornell_pathtrace.slang and cornell_gbuffer.slang).

module cornell_common;

import cynrc;

public struct CornellGpuParams {
    public float3 lightCenter;
    public float  lightHalfSizeX;

    public float3 lightEmission;
    public float  lightHalfSizeZ;

    public uint   width;
    public uint   height;
    public uint   frameIndex;
    public uint   sppOffset;

    public uint   sppCount;
    public uint   maxBounces;
    public uint   checkerboardCells;
    public uint   flags;

    public uint   trainPixelStride;
    public uint   maxRenderBounces;
    public uint   maxSuffixBounces;
    public uint   maxQueries;

    public uint   maxTrainRecords;
    public uint   maxTrainVertices;
    public float  spreadTerminationC;
    public float  trainSpreadTerminationC;
};

public struct PcgRng {
    public uint state;

    [mutating]
    public uint nextU32() {
        uint old = state;
        state = old * 747796405u + 2891336453u;
        uint word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
        return (word >> 22u) ^ word;
    }

    [mutating]
    public float next01() {
        return float(nextU32() >> 8u) * (1.0 / 16777216.0);
    }
};

public PcgRng makePixelRng(uint px, uint py, uint frame, uint sampleIdx) {
    uint s = px * 1973u + py * 9277u + frame * 26699u + sampleIdx * 104729u + 17u;
    PcgRng r;
    r.state = cynrcWangHash(s) ^ 0x9E3779B9u;
    (void)r.nextU32();
    return r;
}

public struct CornellHit {
    public bool   hit;
    public bool   isEmitter;
    public float  t;
    public float3 position;
    public float3 normal;
    public float3 diffuseAlbedo;
    public float3 specularAlbedo;
    public float3 emission;
    public float  roughness;
};

public float cornellLuminance(float3 c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

public void cornellBuildBasis(float3 n, out float3 t, out float3 b) {
    float signVal = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (signVal + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0 + signVal * n.x * n.x * a, signVal * bb, -signVal * n.x);
    b = float3(bb, signVal + n.y * n.y * a, -n.y);
}

public float3 cornellSampleCosineHemisphere(float3 n, float u1, float u2, out float outPdf) {
    float r = sqrt(max(0.0, u1));
    float phi = 2.0 * CYNRC_PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u1));

    float3 t, b;
    cornellBuildBasis(n, t, b);
    float3 dir = cynrcSafeNormalize(t * x + b * y + n * z);
    outPdf = max(z * CYNRC_INV_PI, 1e-6);
    return dir;
}

bool intersectSphere(float3 orig, float3 dir, float3 center, float radius,
                     float tMin, float tMax, out float outT, out float3 outNormal) {
    outT = tMax;
    outNormal = float3(0.0, 1.0, 0.0);
    float3 oc = orig - center;
    float b = dot(oc, dir);
    float c = dot(oc, oc) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0) return false;
    float sq = sqrt(disc);
    float t = -b - sq;
    if (t < tMin || t > tMax) {
        t = -b + sq;
        if (t < tMin || t > tMax) return false;
    }
    outT = t;
    outNormal = (orig + dir * t - center) / radius;
    return true;
}

bool intersectRotatedBox(float3 orig, float3 dir, float3 center, float3 halfExt, float angleY,
                         float tMin, float tMax, out float outT, out float3 outNormal) {
    outT = tMax;
    outNormal = float3(0.0, 1.0, 0.0);
    float cs = cos(angleY);
    float sn = sin(angleY);

    float3 d0 = orig - center;
    float3 lo = float3(cs * d0.x + sn * d0.z, d0.y, -sn * d0.x + cs * d0.z);
    float3 ld = float3(cs * dir.x + sn * dir.z, dir.y, -sn * dir.x + cs * dir.z);

    float tNear = tMin;
    float tFar = tMax;
    int hitAxis = -1;
    float hitSign = 1.0;

    if (abs(ld.x) < 1e-8) {
        if (lo.x < -halfExt.x || lo.x > halfExt.x) return false;
    } else {
        float invD = 1.0 / ld.x;
        float t0 = (-halfExt.x - lo.x) * invD;
        float t1 = ( halfExt.x - lo.x) * invD;
        float s0 = -1.0;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; s0 = 1.0; }
        if (t0 > tNear) { tNear = t0; hitAxis = 0; hitSign = s0; }
        tFar = min(tFar, t1);
        if (tNear > tFar) return false;
    }

    if (abs(ld.y) < 1e-8) {
        if (lo.y < -halfExt.y || lo.y > halfExt.y) return false;
    } else {
        float invD = 1.0 / ld.y;
        float t0 = (-halfExt.y - lo.y) * invD;
        float t1 = ( halfExt.y - lo.y) * invD;
        float s0 = -1.0;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; s0 = 1.0; }
        if (t0 > tNear) { tNear = t0; hitAxis = 1; hitSign = s0; }
        tFar = min(tFar, t1);
        if (tNear > tFar) return false;
    }

    if (abs(ld.z) < 1e-8) {
        if (lo.z < -halfExt.z || lo.z > halfExt.z) return false;
    } else {
        float invD = 1.0 / ld.z;
        float t0 = (-halfExt.z - lo.z) * invD;
        float t1 = ( halfExt.z - lo.z) * invD;
        float s0 = -1.0;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; s0 = 1.0; }
        if (t0 > tNear) { tNear = t0; hitAxis = 2; hitSign = s0; }
        tFar = min(tFar, t1);
        if (tNear > tFar) return false;
    }

    if (hitAxis < 0) return false;
    float3 ln = float3(0.0, 0.0, 0.0);
    if (hitAxis == 0) ln.x = hitSign;
    else if (hitAxis == 1) ln.y = hitSign;
    else ln.z = hitSign;

    outT = tNear;
    outNormal = cynrcSafeNormalize(float3(cs * ln.x - sn * ln.z, ln.y, sn * ln.x + cs * ln.z));
    return true;
}

bool tryHitPlane(float3 orig, float3 dir, int axis, float coord, float3 n,
                 float minA, float maxA, float minB, float maxB,
                 float tMin, inout float bestT, out float3 hitPos) {
    hitPos = float3(0.0, 0.0, 0.0);
    float d = (axis == 0) ? dir.x : ((axis == 1) ? dir.y : dir.z);
    if (abs(d) < 1e-8 || dot(dir, n) >= 0.0) return false;
    float o = (axis == 0) ? orig.x : ((axis == 1) ? orig.y : orig.z);
    float t = (coord - o) / d;
    if (t < tMin || t >= bestT) return false;
    float3 p = orig + dir * t;
    float pa = (axis == 0) ? p.y : p.x;
    float pb = (axis == 2) ? p.y : p.z;
    if (pa < minA || pa > maxA || pb < minB || pb > maxB) return false;
    bestT = t;
    hitPos = p;
    return true;
}

public CornellHit intersectCornellGpu(float3 orig, float3 dir, CornellGpuParams p, float tMin, float tMax) {
    CornellHit best;
    best.hit = false;
    best.isEmitter = false;
    best.t = tMax;
    best.position = float3(0.0, 0.0, 0.0);
    best.normal = float3(0.0, 1.0, 0.0);
    best.diffuseAlbedo = float3(0.0, 0.0, 0.0);
    best.specularAlbedo = float3(0.0, 0.0, 0.0);
    best.emission = float3(0.0, 0.0, 0.0);
    best.roughness = 1.0;

    float3 hp;
    if (tryHitPlane(orig, dir, 1, p.lightCenter.y, float3(0.0, -1.0, 0.0),
                    p.lightCenter.x - p.lightHalfSizeX, p.lightCenter.x + p.lightHalfSizeX,
                    p.lightCenter.z - p.lightHalfSizeZ, p.lightCenter.z + p.lightHalfSizeZ,
                    tMin, best.t, hp)) {
        best.hit = true; best.isEmitter = true; best.position = hp;
        best.normal = float3(0.0, -1.0, 0.0); best.emission = p.lightEmission;
    }

    if (tryHitPlane(orig, dir, 0, -1.0, float3(1.0, 0.0, 0.0), -1.0, 1.0, -1.0, 1.0, tMin, best.t, hp)) {
        best.hit = true; best.isEmitter = false; best.position = hp; best.normal = float3(1.0, 0.0, 0.0);
        best.diffuseAlbedo = float3(0.78, 0.11, 0.09); best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0); best.roughness = 0.95;
    }
    if (tryHitPlane(orig, dir, 0, 1.0, float3(-1.0, 0.0, 0.0), -1.0, 1.0, -1.0, 1.0, tMin, best.t, hp)) {
        best.hit = true; best.isEmitter = false; best.position = hp; best.normal = float3(-1.0, 0.0, 0.0);
        best.diffuseAlbedo = float3(0.11, 0.74, 0.13); best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0); best.roughness = 0.95;
    }
    if (tryHitPlane(orig, dir, 1, -1.0, float3(0.0, 1.0, 0.0), -1.0, 1.0, -1.0, 1.0, tMin, best.t, hp)) {
        best.hit = true; best.isEmitter = false; best.position = hp; best.normal = float3(0.0, 1.0, 0.0);
        best.diffuseAlbedo = float3(0.72, 0.72, 0.72); best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0); best.roughness = 0.95;
    }
    if (tryHitPlane(orig, dir, 1, 1.0, float3(0.0, -1.0, 0.0), -1.0, 1.0, -1.0, 1.0, tMin, best.t, hp)) {
        best.hit = true; best.isEmitter = false; best.position = hp; best.normal = float3(0.0, -1.0, 0.0);
        best.diffuseAlbedo = float3(0.72, 0.72, 0.72); best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0); best.roughness = 0.95;
    }
    if (tryHitPlane(orig, dir, 2, -1.0, float3(0.0, 0.0, 1.0), -1.0, 1.0, -1.0, 1.0, tMin, best.t, hp)) {
        best.hit = true; best.isEmitter = false; best.position = hp; best.normal = float3(0.0, 0.0, 1.0);
        if ((p.flags & 1u) != 0u) {
            float u = (hp.x + 1.0) * 0.5;
            float v = (hp.y + 1.0) * 0.5;
            int cx = int(floor(u * float(p.checkerboardCells)));
            int cy = int(floor(v * float(p.checkerboardCells)));
            bool bright = ((cx + cy) & 1) == 0;
            best.diffuseAlbedo = bright ? float3(0.85, 0.85, 0.85) : float3(0.08, 0.08, 0.08);
        } else {
            best.diffuseAlbedo = float3(0.72, 0.72, 0.72);
        }
        best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0);
        best.roughness = 0.95;
    }

    float tObj; float3 nObj;
    if (intersectRotatedBox(orig, dir, float3(-0.38, -0.45, -0.32), float3(0.26, 0.55, 0.26), 0.38, tMin, best.t, tObj, nObj)) {
        best.hit = true; best.isEmitter = false; best.t = tObj;
        best.position = orig + dir * tObj;
        best.normal = (dot(nObj, dir) < 0.0) ? nObj : -nObj;
        best.diffuseAlbedo = float3(0.76, 0.74, 0.70);
        best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0);
        best.roughness = 0.90;
    }
    if (intersectSphere(orig, dir, float3(0.42, -0.66, 0.18), 0.34, tMin, best.t, tObj, nObj)) {
        best.hit = true; best.isEmitter = false; best.t = tObj;
        best.position = orig + dir * tObj;
        best.normal = (dot(nObj, dir) < 0.0) ? nObj : -nObj;
        best.diffuseAlbedo = float3(0.78, 0.78, 0.78);
        best.specularAlbedo = float3(0.0, 0.0, 0.0);
        best.emission = float3(0.0, 0.0, 0.0);
        best.roughness = 0.95;
    }
    if (intersectSphere(orig, dir, float3(-0.32, -0.73, 0.42), 0.27, tMin, best.t, tObj, nObj)) {
        best.hit = true; best.isEmitter = false; best.t = tObj;
        best.position = orig + dir * tObj;
        best.normal = (dot(nObj, dir) < 0.0) ? nObj : -nObj;
        best.diffuseAlbedo = float3(0.55, 0.58, 0.65);
        best.specularAlbedo = float3(0.25, 0.25, 0.25);
        best.emission = float3(0.0, 0.0, 0.0);
        best.roughness = 0.25;
    }

    return best;
}

public void generateCameraRayGpu(uint px, uint py, uint width, uint height, float jx, float jy,
                                 out float3 outOrigin, out float3 outDir) {
    float fovYRad = 46.0 * (CYNRC_PI / 180.0);
    float tanHalf = tan(0.5 * fovYRad);
    float aspect = float(width) / float(max(height, 1u));
    float u = (float(px) + jx) / float(width);
    float v = (float(py) + jy) / float(height);
    float ndcX = (2.0 * u - 1.0) * aspect * tanHalf;
    float ndcY = (1.0 - 2.0 * v) * tanHalf;
    outOrigin = float3(0.0, 0.0, 2.55);
    outDir = cynrcSafeNormalize(float3(ndcX, ndcY, -1.0));
}

public float3 evalDirectNeeGpu(CornellHit hit, float3 wo, CornellGpuParams p, inout PcgRng rng) {
    float lx = p.lightCenter.x + (2.0 * rng.next01() - 1.0) * p.lightHalfSizeX;
    float lz = p.lightCenter.z + (2.0 * rng.next01() - 1.0) * p.lightHalfSizeZ;
    float3 lightPos = float3(lx, p.lightCenter.y, lz);
    float3 lightN = float3(0.0, -1.0, 0.0);

    float3 toL = lightPos - hit.position;
    float distSq = dot(toL, toL);
    if (distSq < 1e-8) return float3(0.0, 0.0, 0.0);
    float dist = sqrt(distSq);
    float3 wi = toL / dist;

    float cosSurf = dot(hit.normal, wi);
    float cosLight = dot(lightN, -wi);
    if (cosSurf <= 1e-5 || cosLight <= 1e-5) return float3(0.0, 0.0, 0.0);

    CornellHit occ = intersectCornellGpu(hit.position + hit.normal * 1e-3, wi, p, 1e-4, dist - 2e-3);
    if (occ.hit && !occ.isEmitter) return float3(0.0, 0.0, 0.0);

    float area = 4.0 * p.lightHalfSizeX * p.lightHalfSizeZ;
    float geom = (cosSurf * cosLight * area) / distSq;

    float3 brdf = hit.diffuseAlbedo * CYNRC_INV_PI;
    if (cornellLuminance(hit.specularAlbedo) > 1e-5) {
        // Energy-normalized modified Phong, the BRDF sampleBrdfGpu samples
        float3 refl = cynrcSafeNormalize(2.0 * dot(hit.normal, wo) * hit.normal - wo);
        float cosAlpha = max(0.0, dot(refl, wi));
        float rough = clamp(hit.roughness, 0.04, 1.0);
        float r2 = rough * rough;
        float shininess = max(1.0, 2.0 / (r2 * r2) - 2.0);
        float specNorm = (shininess + 2.0) / (2.0 * CYNRC_PI);
        brdf += hit.specularAlbedo * (specNorm * pow(cosAlpha, shininess));
    }
    return brdf * p.lightEmission * geom;
}

public float3 sampleBrdfGpu(CornellHit hit, float3 wo, inout PcgRng rng, out float3 outWeight, out float outPdf) {
    float kdLum = cornellLuminance(hit.diffuseAlbedo);
    float ksLum = cornellLuminance(hit.specularAlbedo);
    float totLum = kdLum + ksLum;
    float specProb = (totLum > 1e-6) ? clamp(ksLum / totLum, 0.0, 0.9) : 0.0;

    float uSel = rng.next01();
    float u1 = rng.next01();
    float u2 = rng.next01();

    if (specProb > 1e-4 && uSel < specProb) {
        float3 refl = cynrcSafeNormalize(2.0 * dot(hit.normal, wo) * hit.normal - wo);
        float rough = clamp(hit.roughness, 0.04, 1.0);
        float r2 = rough * rough;
        float shininess = max(1.0, 2.0 / (r2 * r2) - 2.0);
        float cosA = pow(max(1e-6, u1), 1.0 / (shininess + 1.0));
        float sinA = sqrt(max(0.0, 1.0 - cosA * cosA));
        float phi = 2.0 * CYNRC_PI * u2;

        float3 t, b;
        cornellBuildBasis(refl, t, b);
        float3 wi = cynrcSafeNormalize(t * (sinA * cos(phi)) + b * (sinA * sin(phi)) + refl * cosA);
        float lobePdf = ((shininess + 1.0) / (2.0 * CYNRC_PI)) * pow(cosA, shininess);
        outPdf = max(specProb * lobePdf, 1e-5);
        float cosIn = dot(wi, hit.normal);
        if (cosIn <= 0.0) {
            outWeight = float3(0.0, 0.0, 0.0); // below the surface: no energy, the path ends
            return wi;
        }
        outWeight = hit.specularAlbedo * (((shininess + 2.0) / (shininess + 1.0)) * cosIn / specProb);
        return wi;
    }

    float diffPdf = 0.0;
    float3 wi = cornellSampleCosineHemisphere(hit.normal, u1, u2, diffPdf);
    float diffProb = max(1.0 - specProb, 1e-4);
    outPdf = max(diffProb * diffPdf, 1e-5);
    outWeight = hit.diffuseAlbedo / diffProb;
    return wi;
}
