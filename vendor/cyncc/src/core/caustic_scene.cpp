// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/core/caustic_scene.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace cyncc {

namespace {

enum class HitKind : uint32_t {
    None = 0,
    Floor = 1,
    GlassSphere = 2,
    GoldRing = 3,
    WaterSurface = 4
};

struct RayHit {
    float t = 1e30f;
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    HitKind kind = HitKind::None;
};

inline bool intersectFloor(const Vec3& ro, const Vec3& rd, float halfExtent, float tMin, float tMax, RayHit& hit) noexcept {
    if (std::fabs(rd.y) < 1e-7f) {
        return false;
    }
    const float t = -ro.y / rd.y;
    if (t <= tMin || t >= tMax) {
        return false;
    }
    const float x = ro.x + t * rd.x;
    const float z = ro.z + t * rd.z;
    if (std::fabs(x) > halfExtent || std::fabs(z) > halfExtent) {
        return false;
    }
    hit.t = t;
    hit.pos = {x, 0.0f, z};
    hit.normal = {0.0f, 1.0f, 0.0f};
    hit.kind = HitKind::Floor;
    return true;
}

inline bool intersectSphere(const Vec3& ro, const Vec3& rd, const Vec3& center, float radius,
                            float tMin, float tMax, RayHit& hit) noexcept {
    const Vec3 oc = ro - center;
    const float b = dot(oc, rd);
    const float c = dot(oc, oc) - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) {
        return false;
    }
    const float s = std::sqrt(disc);
    float t = -b - s;
    if (t <= tMin || t >= tMax) {
        t = -b + s;
        if (t <= tMin || t >= tMax) {
            return false;
        }
    }
    hit.t = t;
    hit.pos = ro + t * rd;
    hit.normal = (hit.pos - center) / radius; // always outward
    hit.kind = HitKind::GlassSphere;
    return true;
}

// Hollow gold ring (open cylinder resting on y=0, y in [0, H], inner radius R_in, outer radius R_out, plus top rim).
inline bool intersectGoldRing(const Vec3& ro, const Vec3& rd, const CausticSceneParams& p,
                              float tMin, float tMax, RayHit& hit) noexcept {
    bool found = false;
    float bestT = tMax;
    Vec3 bestPos{};
    Vec3 bestN{};

    const float ox = ro.x - p.ringCenter.x;
    const float oz = ro.z - p.ringCenter.z;
    const float a = rd.x * rd.x + rd.z * rd.z;
    const float b = ox * rd.x + oz * rd.z;

    auto testCylinderWall = [&](float radius, bool inwardNormal) {
        if (a < 1e-10f) {
            return;
        }
        const float c = ox * ox + oz * oz - radius * radius;
        const float disc = b * b - a * c;
        if (disc < 0.0f) {
            return;
        }
        const float s = std::sqrt(disc);
        const float ts[2] = {(-b - s) / a, (-b + s) / a};
        for (float t : ts) {
            if (t <= tMin || t >= bestT) {
                continue;
            }
            const float y = ro.y + t * rd.y;
            if (y < 0.0f || y > p.ringHeight) {
                continue;
            }
            const float hx = ox + t * rd.x;
            const float hz = oz + t * rd.z;
            const float invR = 1.0f / radius;
            Vec3 n{hx * invR, 0.0f, hz * invR};
            if (inwardNormal) {
                n = -n;
            }
            bestT = t;
            bestPos = ro + t * rd;
            bestN = n;
            found = true;
        }
    };

    testCylinderWall(p.ringInnerRadius, /*inwardNormal=*/true);
    testCylinderWall(p.ringOuterRadius, /*inwardNormal=*/false);

    // Top annular rim at y = ringHeight
    if (std::fabs(rd.y) > 1e-7f) {
        const float tTop = (p.ringHeight - ro.y) / rd.y;
        if (tTop > tMin && tTop < bestT) {
            const float hx = ox + tTop * rd.x;
            const float hz = oz + tTop * rd.z;
            const float r2 = hx * hx + hz * hz;
            if (r2 >= p.ringInnerRadius * p.ringInnerRadius &&
                r2 <= p.ringOuterRadius * p.ringOuterRadius) {
                bestT = tTop;
                bestPos = ro + tTop * rd;
                bestN = {0.0f, 1.0f, 0.0f};
                found = true;
            }
        }
    }

    if (found) {
        hit.t = bestT;
        hit.pos = bestPos;
        hit.normal = bestN;
        hit.kind = HitKind::GoldRing;
    }
    return found;
}

inline void evalWaterHeightAndGrad(const CausticSceneParams& p, float x, float z,
                                   float& outY, float& outDhDx, float& outDhDz) noexcept {
    const float lx = x - p.waterCenter.x;
    const float lz = z - p.waterCenter.z;
    const float k = p.waterWaveFreq;
    const float w = p.waterWaveSpeed * p.time;
    const float a1 = p.waterWaveAmp;
    const float a2 = p.waterWaveAmp * 0.55f;

    const float p1 = k * lx + w;
    const float p2 = k * 0.85f * lz - 0.8f * w;
    const float p3 = k * 1.15f * (0.7071f * lx + 0.7071f * lz) + 1.25f * w;
    const float p4 = k * 0.95f * (0.7071f * lx - 0.7071f * lz) - 1.05f * w;

    const float s1 = std::sin(p1), c1 = std::cos(p1);
    const float s2 = std::sin(p2), c2 = std::cos(p2);
    const float s3 = std::sin(p3), c3 = std::cos(p3);
    const float s4 = std::sin(p4), c4 = std::cos(p4);

    outY = p.waterBaseY + a1 * (s1 * c2) + a2 * (0.5f * s3 + 0.5f * c4);
    outDhDx = a1 * (k * c1 * c2) + a2 * (0.5f * k * 1.15f * 0.7071f * c3 - 0.5f * k * 0.95f * 0.7071f * s4);
    outDhDz = a1 * (-k * 0.85f * s1 * s2) + a2 * (0.5f * k * 1.15f * 0.7071f * c3 + 0.5f * k * 0.95f * 0.7071f * s4);
}

inline bool intersectWater(const Vec3& ro, const Vec3& rd, const CausticSceneParams& p,
                           float tMin, float tMax, RayHit& hit) noexcept {
    const float maxAmp = p.waterWaveAmp * 1.75f + 0.005f;
    const Vec3 bMin{p.waterCenter.x - p.waterHalfX, p.waterBaseY - maxAmp, p.waterCenter.z - p.waterHalfZ};
    const Vec3 bMax{p.waterCenter.x + p.waterHalfX, p.waterBaseY + maxAmp, p.waterCenter.z + p.waterHalfZ};

    float t0 = tMin;
    float t1 = tMax;
    auto slab = [&](float o, float d, float lo, float hi) noexcept -> bool {
        if (std::fabs(d) < 1e-8f) {
            return o >= lo && o <= hi;
        }
        const float inv = 1.0f / d;
        float a = (lo - o) * inv;
        float b = (hi - o) * inv;
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        return t0 <= t1;
    };
    if (!slab(ro.x, rd.x, bMin.x, bMax.x) ||
        !slab(ro.y, rd.y, bMin.y, bMax.y) ||
        !slab(ro.z, rd.z, bMin.z, bMax.z)) {
        return false;
    }

    constexpr int kSteps = 16;
    const float dt = (t1 - t0) / static_cast<float>(kSteps);
    float prevT = t0;
    float h0 = 0.0f, gx = 0.0f, gz = 0.0f;
    Vec3 pPrev = ro + prevT * rd;
    evalWaterHeightAndGrad(p, pPrev.x, pPrev.z, h0, gx, gz);
    float prevF = pPrev.y - h0;

    for (int i = 1; i <= kSteps; ++i) {
        const float curT = t0 + static_cast<float>(i) * dt;
        const Vec3 pCur = ro + curT * rd;
        float hCur = 0.0f;
        evalWaterHeightAndGrad(p, pCur.x, pCur.z, hCur, gx, gz);
        const float curF = pCur.y - hCur;

        if ((prevF >= 0.0f && curF <= 0.0f) || (prevF <= 0.0f && curF >= 0.0f)) {
            float lo = prevT;
            float hi = curT;
            float fLo = prevF;
            for (int b = 0; b < 8; ++b) {
                const float mid = 0.5f * (lo + hi);
                const Vec3 pm = ro + mid * rd;
                float hm = 0.0f;
                evalWaterHeightAndGrad(p, pm.x, pm.z, hm, gx, gz);
                const float fm = pm.y - hm;
                if ((fLo >= 0.0f && fm <= 0.0f) || (fLo <= 0.0f && fm >= 0.0f)) {
                    hi = mid;
                } else {
                    lo = mid;
                    fLo = fm;
                }
            }
            const float tHit = 0.5f * (lo + hi);
            const Vec3 pos = ro + tHit * rd;
            float hh = 0.0f;
            evalWaterHeightAndGrad(p, pos.x, pos.z, hh, gx, gz);
            hit.t = tHit;
            hit.pos = pos;
            hit.normal = safeNormalize({-gx, 1.0f, -gz});
            hit.kind = HitKind::WaterSurface;
            return true;
        }
        prevT = curT;
        prevF = curF;
    }
    return false;
}

inline RayHit intersectScene(const Vec3& ro, const Vec3& rd, const CausticSceneParams& p,
                             float tMin = 1e-4f, float tMax = 1e6f) noexcept {
    RayHit best{};
    best.t = tMax;
    RayHit tmp{};

    if (intersectFloor(ro, rd, p.floorHalfExtent, tMin, best.t, tmp)) {
        best = tmp;
    }
    if ((p.activeCasters & kCasterGlassSphere) != 0u) {
        if (intersectSphere(ro, rd, p.sphereCenter, p.sphereRadius, tMin, best.t, tmp)) {
            best = tmp;
        }
    }
    if ((p.activeCasters & kCasterGoldRing) != 0u) {
        if (intersectGoldRing(ro, rd, p, tMin, best.t, tmp)) {
            best = tmp;
        }
    }
    if ((p.activeCasters & kCasterWaterWaves) != 0u) {
        if (intersectWater(ro, rd, p, tMin, best.t, tmp)) {
            best = tmp;
        }
    }
    return best;
}

// Samples a uniform direction inside a cone of half-angle cosMax around `axis`.
// Returns direction and writes cone solid angle Omega = 2*pi*(1 - cosMax).
inline Vec3 sampleCone(const Vec3& axis, float cosMax, float u1, float u2, float& outSolidAngle) noexcept {
    const float cosTheta = 1.0f - u1 * (1.0f - cosMax);
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = kTwoPi * u2;
    Vec3 t{}, b{};
    buildOrthonormalBasis(axis, t, b);
    outSolidAngle = kTwoPi * (1.0f - cosMax);
    return safeNormalize(t * (std::cos(phi) * sinTheta) + b * (std::sin(phi) * sinTheta) + axis * cosTheta, axis);
}

struct CasterCone {
    Vec3 targetCenter{0.0f, 0.0f, 0.0f};
    float boundingRadius = 0.5f;
};

inline uint32_t buildCasterCones(const CausticSceneParams& p, CasterCone outCones[3]) noexcept {
    uint32_t count = 0u;
    if ((p.activeCasters & kCasterGlassSphere) != 0u) {
        outCones[count++] = {p.sphereCenter, p.sphereRadius * 1.04f};
    }
    if ((p.activeCasters & kCasterGoldRing) != 0u) {
        const float rBound = std::sqrt(p.ringOuterRadius * p.ringOuterRadius +
                                       (0.5f * p.ringHeight) * (0.5f * p.ringHeight)) * 1.06f;
        outCones[count++] = {{p.ringCenter.x, p.ringCenter.y + 0.5f * p.ringHeight, p.ringCenter.z}, rBound};
    }
    if ((p.activeCasters & kCasterWaterWaves) != 0u) {
        const float rBound = std::sqrt(p.waterHalfX * p.waterHalfX + p.waterHalfZ * p.waterHalfZ +
                                       p.waterWaveAmp * p.waterWaveAmp) * 1.04f;
        outCones[count++] = {{p.waterCenter.x, p.waterBaseY, p.waterCenter.z}, rBound};
    }
    return count;
}

inline Vec3 sampleCosineHemisphere(const Vec3& n, float u1, float u2) noexcept {
    const float r = std::sqrt(std::max(0.0f, u1));
    const float phi = kTwoPi * u2;
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
    Vec3 t{}, b{};
    buildOrthonormalBasis(n, t, b);
    return safeNormalize(t * x + b * y + n * z, n);
}

inline float acesChannel(float x) noexcept {
    x = std::max(0.0f, x);
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline uint8_t linearToSrgb8(float x) noexcept {
    const float mapped = acesChannel(x);
    const float srgb = (mapped <= 0.0031308f)
                           ? (12.92f * mapped)
                           : (1.055f * std::pow(mapped, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::round(srgb * 255.0f), 0.0f, 255.0f));
}

} // namespace

CausticSceneParams makeSceneParams(CausticScenePreset preset, float time) noexcept {
    CausticSceneParams p{};
    p.time = time;

    switch (preset) {
    case CausticScenePreset::AllCombined:
        p.cameraPos = {0.0f, 2.55f, 3.25f};
        p.cameraTarget = {0.0f, 0.10f, -0.30f};
        p.cameraFovYDeg = 46.0f;
        p.lightPos = {0.35f, 2.30f, 2.45f};
        p.lightPower = 220.0f;
        p.activeCasters = kCasterGlassSphere | kCasterGoldRing | kCasterWaterWaves;
        p.sphereCenter = {-1.05f, 0.50f, 0.10f};
        p.sphereRadius = 0.46f;
        p.glassCauchyA = 1.54f;
        p.glassCauchyB = 0.042f;
        p.enableDispersion = 1u;
        p.ringCenter = {1.05f, 0.0f, 0.10f};
        p.ringInnerRadius = 0.56f;
        p.ringOuterRadius = 0.64f;
        p.ringHeight = 0.34f;
        p.waterCenter = {0.0f, 0.88f, -1.25f};
        p.waterBaseY = 0.88f;
        p.waterHalfX = 1.15f;
        p.waterHalfZ = 0.85f;
        p.waterWaveAmp = 0.042f;
        break;

    case CausticScenePreset::GlassSphere:
        p.cameraPos = {0.0f, 2.05f, 2.35f};
        p.cameraTarget = {-0.15f, 0.12f, -0.05f};
        p.cameraFovYDeg = 44.0f;
        p.lightPos = {1.55f, 1.65f, 0.40f};
        p.lightPower = 200.0f;
        p.activeCasters = kCasterGlassSphere;
        p.sphereCenter = {0.30f, 0.56f, 0.05f};
        p.sphereRadius = 0.50f;
        p.glassCauchyA = 1.44f;
        p.glassCauchyB = 0.080f;
        p.enableDispersion = 1u;
        break;

    case CausticScenePreset::GoldRing:
        p.cameraPos = {0.0f, 2.25f, 1.95f};
        p.cameraTarget = {0.0f, 0.05f, 0.0f};
        p.cameraFovYDeg = 44.0f;
        p.lightPos = {0.0f, 1.75f, 2.60f};
        p.lightPower = 200.0f;
        p.activeCasters = kCasterGoldRing;
        p.ringCenter = {0.0f, 0.0f, 0.0f};
        p.ringInnerRadius = 0.72f;
        p.ringOuterRadius = 0.82f;
        p.ringHeight = 0.40f;
        break;

    case CausticScenePreset::WaterWaves:
        p.cameraPos = {0.0f, 2.35f, 2.55f};
        p.cameraTarget = {0.0f, 0.0f, -0.35f};
        p.cameraFovYDeg = 46.0f;
        p.lightPos = {0.20f, 2.35f, 1.75f};
        p.lightPower = 240.0f;
        p.activeCasters = kCasterWaterWaves;
        p.waterCenter = {0.0f, 0.92f, -0.40f};
        p.waterBaseY = 0.92f;
        p.waterHalfX = 1.30f;
        p.waterHalfZ = 1.00f;
        p.waterWaveAmp = 0.068f;
        p.waterWaveFreq = 5.2f;
        p.waterWaveSpeed = 2.6f;
        break;
    }

    return p;
}

NccSpaceParams makeSceneSpaceParams(const CausticSceneParams& params) noexcept {
    NccSpaceParams s{};
    const float h = params.floorHalfExtent;
    s.aabbMin = {-h, -0.05f, -h};
    s.aabbMax = {h, 1.50f, h};
    s.maxCausticIrradiance = 64.0f;
    s.irradianceFloor = 0.0f;
    s.flags = kSpaceFlagDivideByPi;
    s.causticScale = 1.0f;
    return s;
}

CausticScene::CausticScene(const CausticSceneParams& params) noexcept : params_(params) {}

void CausticScene::evalWaterSurface(float x, float z, float& outY, Vec3& outNormal) const noexcept {
    float gx = 0.0f, gz = 0.0f;
    evalWaterHeightAndGrad(params_, x, z, outY, gx, gz);
    outNormal = safeNormalize({-gx, 1.0f, -gz});
}

Vec3 CausticScene::floorAlbedo(float x, float z) const noexcept {
    if (params_.floorCheckerboard == 0u) {
        return {0.75f, 0.74f, 0.72f};
    }
    const int ix = static_cast<int>(std::floor(x * 2.0f));
    const int iz = static_cast<int>(std::floor(z * 2.0f));
    const bool even = ((ix + iz) & 1) == 0;
    return even ? Vec3{0.78f, 0.76f, 0.73f} : Vec3{0.62f, 0.61f, 0.59f};
}

SceneCameraRay CausticScene::generateCameraRay(uint32_t px, uint32_t py,
                                               uint32_t width, uint32_t height,
                                               float jx, float jy) const noexcept {
    const Vec3 forward = safeNormalize(params_.cameraTarget - params_.cameraPos, {0.0f, 0.0f, -1.0f});
    const Vec3 right = safeNormalize(cross(forward, {0.0f, 1.0f, 0.0f}), {1.0f, 0.0f, 0.0f});
    const Vec3 up = cross(right, forward);

    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
    const float tanHalfFov = std::tan(0.5f * params_.cameraFovYDeg * (kPi / 180.0f));
    const float u = (2.0f * (static_cast<float>(px) + jx) / static_cast<float>(width) - 1.0f) * aspect * tanHalfFov;
    const float v = (1.0f - 2.0f * (static_cast<float>(py) + jy) / static_cast<float>(height)) * tanHalfFov;

    return {params_.cameraPos, safeNormalize(forward + right * u + up * v, forward)};
}

void CausticScene::traceCausticPhotons(uint32_t photonBudget,
                                       uint64_t seed,
                                       std::vector<NccPhotonHit>& outHits) const {
    outHits.clear();
    CasterCone cones[3];
    const uint32_t casterCount = buildCasterCones(params_, cones);
    if (casterCount == 0u || photonBudget == 0u) {
        return;
    }

    const Vec3 lightIntensity = params_.lightColor * (params_.lightPower * (1.0f / kFourPi));
    const CauchyParams glassCauchy{params_.glassCauchyA, params_.enableDispersion ? params_.glassCauchyB : 0.0f};
    const auto glassIorRgb = cauchyIorRgb(glassCauchy);

    // Keep the density estimator's accumulation order independent of worker completion.
    const uint32_t workers = cynnl::parallelWorkerCount(photonBudget);
    std::vector<std::vector<NccPhotonHit>> chunks(workers);
    cynnl::parallelForWorkers(photonBudget, workers, [&](uint32_t first, uint32_t last, uint32_t worker) {
        auto& localHits = chunks[worker];
        localHits.reserve(last - first);

        for (uint32_t i = first; i < last; ++i) {
            uint32_t rng = wangHash(i ^ static_cast<uint32_t>(seed) ^
                                    static_cast<uint32_t>((seed >> 32u) * 2654435761u));
            const uint32_t casterIdx = i % casterCount;
            const uint32_t photonsForCaster = (photonBudget + casterCount - 1u - casterIdx) / casterCount;
            const CasterCone& cone = cones[casterIdx];

            const Vec3 toTarget = cone.targetCenter - params_.lightPos;
            const float dist = length(toTarget);
            const Vec3 axis = toTarget / std::max(dist, 1e-6f);
            const float sinMax = std::clamp(cone.boundingRadius / std::max(dist, cone.boundingRadius * 1.001f), 0.0f, 0.9999f);
            const float cosMax = std::sqrt(std::max(0.0f, 1.0f - sinMax * sinMax));

            float solidAngle = 0.0f;
            // Draw azimuth first to preserve the seeded GCC/MSVC sample sequence.
            const float azimuth = rand01(rng);
            const float elevation = rand01(rng);
            Vec3 rd = sampleCone(axis, cosMax, elevation, azimuth, solidAngle);
            Vec3 ro = params_.lightPos;

            // Chromatic dispersion: pick one spectral channel (R/G/B) with 3x flux weight -> unbiased RGB!
            uint32_t channel = 1u;
            Vec3 throughput{1.0f, 1.0f, 1.0f};
            if (params_.enableDispersion != 0u) {
                channel = wangHash(rng + 7u) % 3u;
                throughput = {
                    (channel == 0u) ? 3.0f : 0.0f,
                    (channel == 1u) ? 3.0f : 0.0f,
                    (channel == 2u) ? 3.0f : 0.0f
                };
            }
            const float glassIor = glassIorRgb[channel];
            Vec3 flux = lightIntensity * (solidAngle / static_cast<float>(std::max(photonsForCaster, 1u))) * throughput;

            uint32_t specularBounces = 0u;
            uint32_t hitFlags = kPhotonFlagValid;

            for (uint32_t bounce = 0u; bounce < 8u; ++bounce) {
                const RayHit h = intersectScene(ro, rd, params_);
                if (h.kind == HitKind::None) {
                    break;
                }
                if (h.kind == HitKind::Floor) {
                    if (specularBounces > 0u) {
                        NccPhotonHit ph{};
                        ph.worldPos = h.pos;
                        ph.flags = hitFlags;
                        ph.surfaceNormal = h.normal;
                        ph.fluxRGB = flux;
                        localHits.push_back(ph);
                    }
                    break;
                }
                if (h.kind == HitKind::GlassSphere) {
                    const DielectricScatter sc = scatterDielectric(rd, h.normal, glassIor, rand01(rng));
                    rd = sc.outDir;
                    ro = h.pos + rd * 1e-4f;
                    ++specularBounces;
                    hitFlags |= kPhotonFlagRefractive;
                    continue;
                }
                if (h.kind == HitKind::WaterSurface) {
                    // Water sheet: thin refractive interface (air -> water, slight dispersion optional)
                    const float wIor = params_.waterIor + (params_.enableDispersion ? (static_cast<float>(channel) - 1.0f) * 0.012f : 0.0f);
                    const DielectricScatter sc = scatterDielectric(rd, h.normal, wIor, rand01(rng));
                    rd = sc.outDir;
                    ro = h.pos + rd * 1e-4f;
                    ++specularBounces;
                    hitFlags |= kPhotonFlagRefractive;
                    continue;
                }
                if (h.kind == HitKind::GoldRing) {
                    const float cosI = std::clamp(-dot(rd, h.normal), 0.0f, 1.0f);
                    flux *= fresnelConductorSchlick(cosI, params_.goldF0);
                    rd = reflectRay(rd, h.normal);
                    ro = h.pos + h.normal * 1e-4f;
                    ++specularBounces;
                    hitFlags |= kPhotonFlagReflective;
                    continue;
                }
            }
        }
    });
    outHits.reserve(photonBudget);
    for (const auto& chunk : chunks) {
        outHits.insert(outHits.end(), chunk.begin(), chunk.end());
    }
}

void CausticScene::generateFloorNegativeCandidates(uint32_t count,
                                                   uint64_t seed,
                                                   std::vector<NccNegativeSample>& outNegatives) const {
    outNegatives.resize(count);
    const float h = params_.floorHalfExtent;
    uint32_t rng = wangHash(static_cast<uint32_t>(seed ^ (seed >> 32u)) ^ 0x51F7D2A1u);
    for (uint32_t i = 0u; i < count; ++i) {
        const float x = (rand01(rng) * 2.0f - 1.0f) * h;
        const float z = (rand01(rng) * 2.0f - 1.0f) * h;
        outNegatives[i] = {{x, 0.0f, z}, 1u, {0.0f, 1.0f, 0.0f}, 0.0f};
    }
}

void CausticScene::renderGbufferCpu(uint32_t width, uint32_t height,
                                    std::vector<SceneGbufferPixel>& outGbuf) const {
    outGbuf.resize(static_cast<size_t>(width) * height);
    const Vec3 lightIntensity = params_.lightColor * (params_.lightPower * (1.0f / kFourPi));

    cynnl::parallelFor(height, [&](uint32_t y0, uint32_t y1, uint32_t) {
        for (uint32_t py = y0; py < y1; ++py) {
            for (uint32_t px = 0u; px < width; ++px) {
                const SceneCameraRay ray = generateCameraRay(px, py, width, height);
                const RayHit h = intersectScene(ray.origin, ray.dir, params_);
                SceneGbufferPixel pix{};

                if (h.kind == HitKind::Floor) {
                    const Vec3 kd = floorAlbedo(h.pos.x, h.pos.z);
                    pix.posRough = {h.pos.x, h.pos.y, h.pos.z, 1.0f};
                    pix.normalValid = {h.normal.x, h.normal.y, h.normal.z, 1.0f};
                    pix.albedoDepth = {kd.x, kd.y, kd.z, h.t};

                    // Direct shadow ray to point light (blocked by glass/ring/water -> crisp shadow!)
                    const Vec3 toL = params_.lightPos - h.pos;
                    const float distL = length(toL);
                    const Vec3 lDir = toL / std::max(distL, 1e-6f);
                    const float ndotl = std::max(0.0f, dot(h.normal, lDir));
                    const RayHit sh = intersectScene(h.pos + h.normal * 1e-4f, lDir, params_, 1e-4f, distL - 1e-3f);
                    Vec3 direct = kd * 0.03f; // subtle ambient
                    if (sh.kind == HitKind::None && ndotl > 0.0f) {
                        direct += (kd * kInvPi) * lightIntensity * (ndotl / std::max(distL * distL, 1e-4f));
                    }
                    pix.directLight = {direct.x, direct.y, direct.z, 0.0f};
                } else if (h.kind == HitKind::GlassSphere || h.kind == HitKind::GoldRing || h.kind == HitKind::WaterSurface) {
                    // Simple specular visualization for caustic caster silhouettes
                    const float cosI = std::clamp(-dot(ray.dir, h.normal), 0.0f, 1.0f);
                    Vec3 specColor{0.05f, 0.07f, 0.10f};
                    if (h.kind == HitKind::GoldRing) {
                        const Vec3 refl = reflectRay(ray.dir, h.normal);
                        const Vec3 toL = safeNormalize(params_.lightPos - h.pos);
                        const float spec = std::pow(std::max(0.0f, dot(refl, toL)), 48.0f);
                        specColor = fresnelConductorSchlick(cosI, params_.goldF0) * (0.28f + 1.8f * spec);
                    } else if (h.kind == HitKind::GlassSphere) {
                        const float f = fresnelDielectric(cosI, 1.0f, params_.glassCauchyA);
                        const Vec3 refl = reflectRay(ray.dir, h.normal);
                        const Vec3 toL = safeNormalize(params_.lightPos - h.pos);
                        const float spec = std::pow(std::max(0.0f, dot(refl, toL)), 96.0f);
                        specColor = Vec3{0.85f, 0.92f, 1.0f} * (0.12f + 0.85f * f + 2.5f * spec);
                    } else {
                        const float f = fresnelDielectric(cosI, 1.0f, params_.waterIor);
                        specColor = Vec3{0.35f, 0.65f, 0.85f} * (0.15f + 0.9f * f);
                    }
                    pix.posRough = {h.pos.x, h.pos.y, h.pos.z, 0.02f};
                    pix.normalValid = {h.normal.x, h.normal.y, h.normal.z, 0.0f}; // not a diffuse caustic receiver
                    pix.albedoDepth = {0.0f, 0.0f, 0.0f, h.t};
                    pix.directLight = {specColor.x, specColor.y, specColor.z, 1.0f};
                } else {
                    // Dark gradient background
                    const float t = std::clamp(0.5f * (ray.dir.y + 1.0f), 0.0f, 1.0f);
                    const Vec3 bg = Vec3{0.02f, 0.025f, 0.035f} * (1.0f - t) + Vec3{0.05f, 0.06f, 0.09f} * t;
                    pix.directLight = {bg.x, bg.y, bg.z, 0.0f};
                }
                outGbuf[static_cast<size_t>(py) * width + px] = pix;
            }
        }
    });
}

void CausticScene::renderGroundTruthLightTracingCpu(uint32_t width,
                                                    uint32_t height,
                                                    uint32_t totalPhotons,
                                                    uint64_t seed,
                                                    std::vector<Vec3>& outHdrRgb) const {
    std::vector<SceneGbufferPixel> gbuf;
    renderGbufferCpu(width, height, gbuf);
    outHdrRgb.resize(static_cast<size_t>(width) * height);

    std::vector<NccPhotonHit> hits;
    traceCausticPhotons(totalPhotons, seed, hits);

    // Fine 2D floor irradiance grid (high resolution for GT light tracing)
    constexpr uint32_t kGridRes = 512u;
    const float h = params_.floorHalfExtent;
    const float cellSize = (2.0f * h) / static_cast<float>(kGridRes);
    const float invCellArea = 1.0f / (cellSize * cellSize);
    std::vector<Vec3> irrGrid(static_cast<size_t>(kGridRes) * kGridRes, {0.0f, 0.0f, 0.0f});

    for (const NccPhotonHit& ph : hits) {
        const float u = (ph.worldPos.x + h) / (2.0f * h);
        const float v = (ph.worldPos.z + h) / (2.0f * h);
        if (u < 0.0f || u >= 1.0f || v < 0.0f || v >= 1.0f) {
            continue;
        }
        const uint32_t gx = std::min(static_cast<uint32_t>(u * kGridRes), kGridRes - 1u);
        const uint32_t gz = std::min(static_cast<uint32_t>(v * kGridRes), kGridRes - 1u);
        irrGrid[static_cast<size_t>(gz) * kGridRes + gx] += ph.fluxRGB * invCellArea;
    }

    for (size_t i = 0; i < gbuf.size(); ++i) {
        const SceneGbufferPixel& px = gbuf[i];
        Vec3 rgb{px.directLight.x, px.directLight.y, px.directLight.z};
        if (px.normalValid.w > 0.5f) {
            const float u = (px.posRough.x + h) / (2.0f * h);
            const float v = (px.posRough.z + h) / (2.0f * h);
            if (u >= 0.0f && u < 1.0f && v >= 0.0f && v < 1.0f) {
                const uint32_t gx = std::min(static_cast<uint32_t>(u * kGridRes), kGridRes - 1u);
                const uint32_t gz = std::min(static_cast<uint32_t>(v * kGridRes), kGridRes - 1u);
                const Vec3 irr = irrGrid[static_cast<size_t>(gz) * kGridRes + gx];
                const Vec3 kd{px.albedoDepth.x, px.albedoDepth.y, px.albedoDepth.z};
                rgb += kd * irr * kInvPi;
            }
        }
        outHdrRgb[i] = rgb;
    }
}

void CausticScene::renderPathTracingCpu(uint32_t width,
                                        uint32_t height,
                                        uint32_t spp,
                                        uint64_t seed,
                                        std::vector<Vec3>& outHdrRgb) const {
    outHdrRgb.resize(static_cast<size_t>(width) * height, {0.0f, 0.0f, 0.0f});
    const Vec3 lightIntensity = params_.lightColor * (params_.lightPower * (1.0f / kFourPi));
    const CauchyParams glassCauchy{params_.glassCauchyA, params_.enableDispersion ? params_.glassCauchyB : 0.0f};
    const auto glassIorRgb = cauchyIorRgb(glassCauchy);

    cynnl::parallelFor(height, [&](uint32_t y0, uint32_t y1, uint32_t) {
        for (uint32_t py = y0; py < y1; ++py) {
            for (uint32_t px = 0u; px < width; ++px) {
                Vec3 accum{0.0f, 0.0f, 0.0f};
                for (uint32_t s = 0u; s < spp; ++s) {
                    uint32_t rng = wangHash((py * width + px) * 1973u + s * 9277u + static_cast<uint32_t>(seed));
                    const float jitterY = rand01(rng);
                    const float jitterX = rand01(rng);
                    SceneCameraRay ray = generateCameraRay(px, py, width, height, jitterX, jitterY);
                    Vec3 ro = ray.origin;
                    Vec3 rd = ray.dir;
                    Vec3 throughput{1.0f, 1.0f, 1.0f};
                    Vec3 rad{0.0f, 0.0f, 0.0f};

                    for (uint32_t depth = 0u; depth < 6u; ++depth) {
                        const RayHit h = intersectScene(ro, rd, params_);
                        if (h.kind == HitKind::None) {
                            const float t = std::clamp(0.5f * (rd.y + 1.0f), 0.0f, 1.0f);
                            rad += throughput * (Vec3{0.02f, 0.025f, 0.035f} * (1.0f - t) + Vec3{0.05f, 0.06f, 0.09f} * t);
                            break;
                        }
                        if (h.kind == HitKind::Floor) {
                            const Vec3 kd = floorAlbedo(h.pos.x, h.pos.z);
                            // Next-Event Estimation to point light (cannot find L S+ D caustic paths!)
                            const Vec3 toL = params_.lightPos - h.pos;
                            const float distL = length(toL);
                            const Vec3 lDir = toL / std::max(distL, 1e-6f);
                            const float ndotl = std::max(0.0f, dot(h.normal, lDir));
                            const RayHit sh = intersectScene(h.pos + h.normal * 1e-4f, lDir, params_, 1e-4f, distL - 1e-3f);
                            if (sh.kind == HitKind::None && ndotl > 0.0f) {
                                rad += throughput * (kd * kInvPi) * lightIntensity * (ndotl / std::max(distL * distL, 1e-4f));
                            }
                            if (depth == 0u) {
                                rad += throughput * kd * 0.03f;
                            }
                            throughput *= kd;
                            const float azimuth = rand01(rng);
                            const float radius = rand01(rng);
                            rd = sampleCosineHemisphere(h.normal, radius, azimuth);
                            ro = h.pos + h.normal * 1e-4f;
                            continue;
                        }
                        if (h.kind == HitKind::GlassSphere) {
                            const uint32_t ch = params_.enableDispersion ? (wangHash(rng + 3u) % 3u) : 1u;
                            const DielectricScatter sc = scatterDielectric(rd, h.normal, glassIorRgb[ch], rand01(rng));
                            rd = sc.outDir;
                            ro = h.pos + rd * 1e-4f;
                            continue;
                        }
                        if (h.kind == HitKind::WaterSurface) {
                            const DielectricScatter sc = scatterDielectric(rd, h.normal, params_.waterIor, rand01(rng));
                            rd = sc.outDir;
                            ro = h.pos + rd * 1e-4f;
                            continue;
                        }
                        if (h.kind == HitKind::GoldRing) {
                            const float cosI = std::clamp(-dot(rd, h.normal), 0.0f, 1.0f);
                            throughput *= fresnelConductorSchlick(cosI, params_.goldF0);
                            rd = reflectRay(rd, h.normal);
                            ro = h.pos + h.normal * 1e-4f;
                            continue;
                        }
                    }
                    accum += rad;
                }
                outHdrRgb[static_cast<size_t>(py) * width + px] = accum * (1.0f / static_cast<float>(std::max(spp, 1u)));
            }
        }
    });
}

ImageMetrics computeImageMetrics(std::span<const Vec3> testImg,
                                 std::span<const Vec3> refImg,
                                 float relMseEps) noexcept {
    ImageMetrics m{};
    const size_t n = std::min(testImg.size(), refImg.size());
    if (n == 0u) {
        return m;
    }
    double sumSq = 0.0;
    double sumRelSq = 0.0;
    double sumToneSq = 0.0;
    float maxDiff = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        const float t[3] = {testImg[i].x, testImg[i].y, testImg[i].z};
        const float r[3] = {refImg[i].x, refImg[i].y, refImg[i].z};
        for (int c = 0; c < 3; ++c) {
            const float diff = t[c] - r[c];
            maxDiff = std::max(maxDiff, std::fabs(diff));
            sumSq += static_cast<double>(diff) * diff;
            const double denom = static_cast<double>(r[c]) * r[c] + static_cast<double>(relMseEps);
            sumRelSq += (static_cast<double>(diff) * diff) / denom;

            const double tmT = static_cast<double>(acesChannel(t[c]));
            const double tmR = static_cast<double>(acesChannel(r[c]));
            const double td = tmT - tmR;
            sumToneSq += td * td;
        }
    }

    const double invTotal = 1.0 / static_cast<double>(n * 3u);
    m.mse = static_cast<float>(sumSq * invTotal);
    m.relMse = static_cast<float>(sumRelSq * invTotal);
    m.maxAbsDiff = maxDiff;
    const double toneMse = sumToneSq * invTotal;
    m.psnrDb = (toneMse > 1e-12) ? static_cast<float>(10.0 * std::log10(1.0 / toneMse)) : 99.0f;
    return m;
}

Status writePpm(const std::filesystem::path& path,
                uint32_t width,
                uint32_t height,
                std::span<const Vec3> hdrRgb,
                float exposure) {
    if (hdrRgb.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "writePpm: buffer smaller than width*height");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return Status::error(StatusCode::IoError, "writePpm: failed to open " + path.string());
    }
    out << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> row(static_cast<size_t>(width) * 3u);
    for (uint32_t y = 0u; y < height; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            const Vec3& c = hdrRgb[static_cast<size_t>(y) * width + x];
            row[static_cast<size_t>(x) * 3u + 0u] = linearToSrgb8(c.x * exposure);
            row[static_cast<size_t>(x) * 3u + 1u] = linearToSrgb8(c.y * exposure);
            row[static_cast<size_t>(x) * 3u + 2u] = linearToSrgb8(c.z * exposure);
        }
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return out.good() ? Status::success() : Status::error(StatusCode::IoError, "writePpm: write failed");
}

Status writePpmFromRgba(const std::filesystem::path& path,
                        uint32_t width,
                        uint32_t height,
                        std::span<const Vec4> hdrRgba,
                        float exposure) {
    if (hdrRgba.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "writePpmFromRgba: buffer smaller than width*height");
    }
    std::vector<Vec3> rgb(static_cast<size_t>(width) * height);
    for (size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = {hdrRgba[i].x, hdrRgba[i].y, hdrRgba[i].z};
    }
    return writePpm(path, width, height, rgb, exposure);
}

} // namespace cyncc
