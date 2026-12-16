// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynrc/core/cornell_scene.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <vector>

namespace cynrc {

namespace {

inline uint64_t hashPixelSeed(uint32_t x, uint32_t y, uint64_t frame, uint32_t sppIdx) noexcept {
    uint64_t h = static_cast<uint64_t>(x) * 1973ull +
                 static_cast<uint64_t>(y) * 9277ull +
                 frame * 26699ull +
                 static_cast<uint64_t>(sppIdx) * 104729ull + 17ull;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

inline void buildOrthonormalBasis(Vec3 n, Vec3& t, Vec3& b) noexcept {
    const float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + n.z);
    const float bb = n.x * n.y * a;
    t = Vec3(1.0f + sign * n.x * n.x * a, sign * bb, -sign * n.x);
    b = Vec3(bb, sign + n.y * n.y * a, -n.y);
}

inline Vec3 sampleCosineHemisphere(Vec3 n, float u1, float u2, float& outPdf) noexcept {
    const float r = std::sqrt(std::max(0.0f, u1));
    const float phi = 2.0f * kPi * u2;
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u1));

    Vec3 t, b;
    buildOrthonormalBasis(n, t, b);
    const Vec3 dir = normalize(t * x + b * y + n * z);
    outPdf = std::max(z * kInvPi, 1e-6f);
    return dir;
}

inline float maxComponent(Vec3 v) noexcept {
    return std::max({v.x, v.y, v.z});
}

// Lambertian diffuse + energy-normalized modified Phong lobe ks * (n + 2) / (2 pi) * cos^n(alpha),
// alpha measured from the mirror direction (the same BRDF as evalDirectLightNee), sampled by
// probabilistic lobe selection. outWeight = f * cos(theta_i) / pdf, exact for the selected lobe; it is
// 0 when the Phong sample falls below the surface (the BRDF is 0 there): the caller ends the path.
inline Vec3 sampleBrdf(const CornellHit& hit,
                       Vec3 wo,
                       Rng& rng,
                       Vec3& outWeight,
                       float& outPdf) noexcept {
    const float kdLum = luminance(hit.diffuseAlbedo);
    const float ksLum = luminance(hit.specularAlbedo);
    const float totalLum = kdLum + ksLum;

    float specProb = (totalLum > 1e-6f) ? (ksLum / totalLum) : 0.0f;
    specProb = std::clamp(specProb, 0.0f, 0.9f);

    const float uSelect = rng.nextUniform01();
    const float u1 = rng.nextUniform01();
    const float u2 = rng.nextUniform01();

    if (specProb > 1e-4f && uSelect < specProb) {
        // Sample glossy lobe around perfect reflection vector
        const Vec3 refl = normalize(2.0f * dot(hit.normal, wo) * hit.normal - wo);
        const float rough = std::clamp(hit.roughness, 0.04f, 1.0f);
        const float shininess = std::max(1.0f, 2.0f / (rough * rough * rough * rough) - 2.0f);
        const float cosAlpha = std::pow(std::max(1e-6f, u1), 1.0f / (shininess + 1.0f));
        const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
        const float phi = 2.0f * kPi * u2;

        Vec3 t, b;
        buildOrthonormalBasis(refl, t, b);
        const Vec3 wi = normalize(t * (sinAlpha * std::cos(phi)) + b * (sinAlpha * std::sin(phi)) + refl * cosAlpha);
        const float lobePdf = ((shininess + 1.0f) / (2.0f * kPi)) * std::pow(cosAlpha, shininess);
        outPdf = std::max(specProb * lobePdf, 1e-5f);
        const float cosIn = dot(wi, hit.normal);
        if (cosIn <= 0.0f) {
            outWeight = Vec3(0.0f); // below the surface: no energy, the path ends
            return wi;
        }
        outWeight = hit.specularAlbedo * (((shininess + 2.0f) / (shininess + 1.0f)) * cosIn / specProb);
        return wi;
    }

    float diffPdf = 0.0f;
    const Vec3 wi = sampleCosineHemisphere(hit.normal, u1, u2, diffPdf);
    const float diffProb = std::max(1.0f - specProb, 1e-4f);
    outPdf = std::max(diffProb * diffPdf, 1e-5f);
    outWeight = hit.diffuseAlbedo * (1.0f / diffProb);
    return wi;
}

inline Vec3 evalDirectLightNee(const CornellHit& hit,
                               Vec3 wo,
                               const CornellSceneParams& scene,
                               Rng& rng) noexcept {
    const auto& L = scene.light;
    const float lx = L.center.x + (2.0f * rng.nextUniform01() - 1.0f) * L.halfSizeX;
    const float lz = L.center.z + (2.0f * rng.nextUniform01() - 1.0f) * L.halfSizeZ;
    const Vec3 lightPos{lx, L.center.y, lz};
    const Vec3 lightNormal{0.0f, -1.0f, 0.0f};

    const Vec3 toLight = lightPos - hit.position;
    const float distSq = lengthSq(toLight);
    if (distSq < 1e-8f) {
        return Vec3(0.0f);
    }
    const float dist = std::sqrt(distSq);
    const Vec3 wi = toLight * (1.0f / dist);

    const float cosSurf = dot(hit.normal, wi);
    const float cosLight = dot(lightNormal, -wi);
    if (cosSurf <= 1e-5f || cosLight <= 1e-5f) {
        return Vec3(0.0f);
    }

    // Shadow ray check (offset along shading normal)
    const Vec3 shadowOrig = hit.position + hit.normal * 1e-3f;
    const CornellHit occl = intersectCornellBox(shadowOrig, wi, scene, 1e-4f, dist - 2e-3f);
    if (occl.hit && !occl.isEmitter) {
        return Vec3(0.0f);
    }

    const float area = 4.0f * L.halfSizeX * L.halfSizeZ;
    const float geom = (cosSurf * cosLight * area) / distSq;

    // Diffuse + energy-normalized modified Phong (the BRDF sampleBrdf samples)
    Vec3 brdf = hit.diffuseAlbedo * kInvPi;
    const float ksLum = luminance(hit.specularAlbedo);
    if (ksLum > 1e-5f) {
        const Vec3 refl = normalize(2.0f * dot(hit.normal, wo) * hit.normal - wo);
        const float cosAlpha = std::max(0.0f, dot(refl, wi));
        const float rough = std::clamp(hit.roughness, 0.04f, 1.0f);
        const float shininess = std::max(1.0f, 2.0f / (rough * rough * rough * rough) - 2.0f);
        const float specNorm = (shininess + 2.0f) / (2.0f * kPi);
        brdf += hit.specularAlbedo * (specNorm * std::pow(cosAlpha, shininess));
    }

    return brdf * L.emission * geom;
}

inline bool intersectSphere(Vec3 orig, Vec3 dir, Vec3 center, float radius,
                            float tMin, float tMax, float& outT, Vec3& outNormal) noexcept {
    const Vec3 oc = orig - center;
    const float b = dot(oc, dir);
    const float c = dot(oc, oc) - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) {
        return false;
    }
    const float sq = std::sqrt(disc);
    float t = -b - sq;
    if (t < tMin || t > tMax) {
        t = -b + sq;
        if (t < tMin || t > tMax) {
            return false;
        }
    }
    outT = t;
    outNormal = (orig + dir * t - center) * (1.0f / radius);
    return true;
}

inline bool intersectRotatedBox(Vec3 orig, Vec3 dir,
                                Vec3 center, Vec3 halfExt, float angleYRad,
                                float tMin, float tMax,
                                float& outT, Vec3& outNormal) noexcept {
    const float cs = std::cos(angleYRad);
    const float sn = std::sin(angleYRad);

    auto worldToLocalVec = [&](Vec3 v) noexcept -> Vec3 {
        return {cs * v.x + sn * v.z, v.y, -sn * v.x + cs * v.z};
    };
    auto localToWorldVec = [&](Vec3 v) noexcept -> Vec3 {
        return {cs * v.x - sn * v.z, v.y, sn * v.x + cs * v.z};
    };

    const Vec3 lo = worldToLocalVec(orig - center);
    const Vec3 ld = worldToLocalVec(dir);

    float tNear = tMin;
    float tFar = tMax;
    int hitAxis = -1;
    float hitSign = 1.0f;

    for (int axis = 0; axis < 3; ++axis) {
        const float o = lo[static_cast<uint32_t>(axis)];
        const float d = ld[static_cast<uint32_t>(axis)];
        const float h = halfExt[static_cast<uint32_t>(axis)];
        if (std::fabs(d) < 1e-8f) {
            if (o < -h || o > h) {
                return false;
            }
            continue;
        }
        const float invD = 1.0f / d;
        float t0 = (-h - o) * invD;
        float t1 = (h - o) * invD;
        float s0 = -1.0f;
        if (t0 > t1) {
            std::swap(t0, t1);
            s0 = 1.0f;
        }
        if (t0 > tNear) {
            tNear = t0;
            hitAxis = axis;
            hitSign = s0;
        }
        tFar = std::min(tFar, t1);
        if (tNear > tFar) {
            return false;
        }
    }

    if (hitAxis < 0) {
        return false;
    }

    Vec3 localN{0.0f, 0.0f, 0.0f};
    localN[static_cast<uint32_t>(hitAxis)] = hitSign;
    outT = tNear;
    outNormal = normalize(localToWorldVec(localN));
    return true;
}

inline void tryHitWallPlane(Vec3 orig, Vec3 dir,
                            int axis, float planeCoord, Vec3 normal,
                            float minA, float maxA, float minB, float maxB,
                            float tMin, float& bestT,
                            bool& hitOut, Vec3& hitPosOut) noexcept {
    const float d = dir[static_cast<uint32_t>(axis)];
    if (std::fabs(d) < 1e-8f) {
        return;
    }
    // Only hit front-facing inner walls (or back-face aware)
    if (dot(dir, normal) >= 0.0f) {
        return;
    }
    const float t = (planeCoord - orig[static_cast<uint32_t>(axis)]) / d;
    if (t < tMin || t >= bestT) {
        return;
    }
    const Vec3 p = orig + dir * t;
    const uint32_t aAxis = (axis == 0) ? 1u : 0u;
    const uint32_t bAxis = (axis == 2) ? 1u : 2u;
    if (p[aAxis] < minA || p[aAxis] > maxA || p[bAxis] < minB || p[bAxis] > maxB) {
        return;
    }
    bestT = t;
    hitOut = true;
    hitPosOut = p;
}

inline NrcTrainVertex makeTrainVertex(const CornellHit& hit, Vec3 wo, Vec3 directRad, Vec3 bounceW) noexcept {
    NrcTrainVertex v{};
    hit.position.storeTo(v.position);
    v.roughness = hit.roughness;
    wo.storeTo(v.viewDir);
    v.flags = kNrcVertexFlagValid;
    hit.normal.storeTo(v.normal);
    hit.diffuseAlbedo.storeTo(v.diffuseAlbedo);
    hit.specularAlbedo.storeTo(v.specularAlbedo);
    directRad.storeTo(v.directRadiance);
    bounceW.storeTo(v.bounceThroughput);
    return v;
}

} // namespace

CornellHit intersectCornellBox(Vec3 orig, Vec3 dir,
                               const CornellSceneParams& scene,
                               float tMin, float tMax) noexcept {
    CornellHit best{};
    best.t = tMax;

    // 1. Dynamic ceiling area light quad (y = L.center.y, normal = -Y)
    {
        const auto& L = scene.light;
        bool h = false;
        Vec3 p{};
        tryHitWallPlane(orig, dir, 1, L.center.y, Vec3(0.0f, -1.0f, 0.0f),
                        L.center.x - L.halfSizeX, L.center.x + L.halfSizeX,
                        L.center.z - L.halfSizeZ, L.center.z + L.halfSizeZ,
                        tMin, best.t, h, p);
        if (h) {
            best.hit = true;
            best.isEmitter = true;
            best.position = p;
            best.normal = Vec3(0.0f, -1.0f, 0.0f);
            best.diffuseAlbedo = Vec3(0.0f);
            best.specularAlbedo = Vec3(0.0f);
            best.emission = L.emission;
            best.roughness = 1.0f;
            best.materialId = 7u;
        }
    }

    // 2. Cornell Box walls in [-1, 1]^3
    auto testWall = [&](int axis, float coord, Vec3 n, Vec3 albedo, uint32_t matId, bool checker) {
        bool h = false;
        Vec3 p{};
        tryHitWallPlane(orig, dir, axis, coord, n, -1.0f, 1.0f, -1.0f, 1.0f, tMin, best.t, h, p);
        if (h) {
            best.hit = true;
            best.isEmitter = false;
            best.position = p;
            best.normal = n;
            if (checker && scene.enableCheckerboard) {
                const float u = (p.x + 1.0f) * 0.5f;
                const float v = (p.y + 1.0f) * 0.5f;
                const int cx = static_cast<int>(std::floor(u * static_cast<float>(scene.checkerboardCells)));
                const int cy = static_cast<int>(std::floor(v * static_cast<float>(scene.checkerboardCells)));
                const bool bright = ((cx + cy) & 1) == 0;
                best.diffuseAlbedo = bright ? Vec3(0.85f, 0.85f, 0.85f) : Vec3(0.08f, 0.08f, 0.08f);
            } else {
                best.diffuseAlbedo = albedo;
            }
            best.specularAlbedo = Vec3(0.0f);
            best.emission = Vec3(0.0f);
            best.roughness = 0.95f;
            best.materialId = matId;
        }
    };

    testWall(0, -1.0f, Vec3( 1.0f,  0.0f,  0.0f), Vec3(0.78f, 0.11f, 0.09f), 1u, false); // Left red
    testWall(0,  1.0f, Vec3(-1.0f,  0.0f,  0.0f), Vec3(0.11f, 0.74f, 0.13f), 2u, false); // Right green
    testWall(1, -1.0f, Vec3( 0.0f,  1.0f,  0.0f), Vec3(0.72f, 0.72f, 0.72f), 0u, false); // Floor
    testWall(1,  1.0f, Vec3( 0.0f, -1.0f,  0.0f), Vec3(0.72f, 0.72f, 0.72f), 0u, false); // Ceiling
    testWall(2, -1.0f, Vec3( 0.0f,  0.0f,  1.0f), Vec3(0.72f, 0.72f, 0.72f), 3u, true);  // Back checkerboard

    // 3. Rotated matte box (left-back)
    {
        float t = best.t;
        Vec3 n{};
        if (intersectRotatedBox(orig, dir, Vec3(-0.38f, -0.45f, -0.32f), Vec3(0.26f, 0.55f, 0.26f),
                                0.38f, tMin, best.t, t, n)) {
            best.hit = true;
            best.isEmitter = false;
            best.t = t;
            best.position = orig + dir * t;
            best.normal = (dot(n, dir) < 0.0f) ? n : -n;
            best.diffuseAlbedo = Vec3(0.76f, 0.74f, 0.70f);
            best.specularAlbedo = Vec3(0.0f);
            best.emission = Vec3(0.0f);
            best.roughness = 0.90f;
            best.materialId = 4u;
        }
    }

    // 4. Matte sphere (right-front)
    {
        float t = best.t;
        Vec3 n{};
        if (intersectSphere(orig, dir, Vec3(0.42f, -0.66f, 0.18f), 0.34f, tMin, best.t, t, n)) {
            best.hit = true;
            best.isEmitter = false;
            best.t = t;
            best.position = orig + dir * t;
            best.normal = (dot(n, dir) < 0.0f) ? n : -n;
            best.diffuseAlbedo = Vec3(0.78f, 0.78f, 0.78f);
            best.specularAlbedo = Vec3(0.0f);
            best.emission = Vec3(0.0f);
            best.roughness = 0.95f;
            best.materialId = 5u;
        }
    }

    // 5. Glossy sphere (left-front)
    {
        float t = best.t;
        Vec3 n{};
        if (intersectSphere(orig, dir, Vec3(-0.32f, -0.73f, 0.42f), 0.27f, tMin, best.t, t, n)) {
            best.hit = true;
            best.isEmitter = false;
            best.t = t;
            best.position = orig + dir * t;
            best.normal = (dot(n, dir) < 0.0f) ? n : -n;
            best.diffuseAlbedo = Vec3(0.55f, 0.58f, 0.65f);
            best.specularAlbedo = Vec3(0.25f, 0.25f, 0.25f);
            best.emission = Vec3(0.0f);
            best.roughness = 0.25f;
            best.materialId = 6u;
        }
    }

    return best;
}

void generateCornellCameraRay(uint32_t px, uint32_t py,
                              uint32_t width, uint32_t height,
                              float jx, float jy,
                              Vec3& outOrigin, Vec3& outDir) noexcept {
    constexpr float fovYRad = 46.0f * (kPi / 180.0f);
    const float tanHalfFov = std::tan(0.5f * fovYRad);
    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));

    const float u = (static_cast<float>(px) + jx) / static_cast<float>(width);
    const float v = (static_cast<float>(py) + jy) / static_cast<float>(height);

    const float ndcX = (2.0f * u - 1.0f) * aspect * tanHalfFov;
    const float ndcY = (1.0f - 2.0f * v) * tanHalfFov;

    outOrigin = Vec3(0.0f, 0.0f, 2.55f);
    outDir = normalize(Vec3(ndcX, ndcY, -1.0f));
}

std::vector<Vec3> renderCornellReferenceCpu(const CornellSceneParams& scene,
                                            const CornellRenderConfig& cfg) {
    const uint32_t totalPixels = cfg.width * cfg.height;
    std::vector<Vec3> img(totalPixels, Vec3(0.0f));
    const float invSpp = 1.0f / static_cast<float>(std::max(cfg.samplesPerPixel, 1u));

    cynnl::parallelFor(totalPixels, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t idx = begin; idx < end; ++idx) {
            const uint32_t px = idx % cfg.width;
            const uint32_t py = idx / cfg.width;
            Vec3 accum{0.0f, 0.0f, 0.0f};

            for (uint32_t s = 0u; s < cfg.samplesPerPixel; ++s) {
                Rng rng(hashPixelSeed(px, py, cfg.frameSeed, s));
                Vec3 ro{}, rd{};
                generateCornellCameraRay(px, py, cfg.width, cfg.height,
                                         rng.nextUniform01(), rng.nextUniform01(), ro, rd);

                Vec3 throughput{1.0f, 1.0f, 1.0f};
                Vec3 rad{0.0f, 0.0f, 0.0f};

                for (uint32_t bounce = 0u; bounce < cfg.maxBounces; ++bounce) {
                    const CornellHit hit = intersectCornellBox(ro, rd, scene);
                    if (!hit.hit) {
                        break;
                    }
                    if (hit.isEmitter) {
                        if (bounce == 0u) {
                            rad += throughput * hit.emission;
                        }
                        break;
                    }

                    const Vec3 wo = -rd;
                    rad += throughput * evalDirectLightNee(hit, wo, scene, rng);

                    if (bounce + 1u >= cfg.maxBounces) {
                        break;
                    }

                    Vec3 brdfW{};
                    float pdf = 1.0f;
                    const Vec3 wi = sampleBrdf(hit, wo, rng, brdfW, pdf);
                    if (maxComponent(brdfW) <= 0.0f) {
                        break;
                    }
                    throughput *= brdfW;

                    // Russian roulette after bounce 2
                    if (bounce >= 2u) {
                        const float pSurvive = std::clamp(std::max({throughput.x, throughput.y, throughput.z}), 0.05f, 0.95f);
                        if (rng.nextUniform01() > pSurvive) {
                            break;
                        }
                        throughput *= (1.0f / pSurvive);
                    }

                    ro = hit.position + hit.normal * 1e-3f;
                    rd = wi;
                }

                accum += rad;
            }

            img[idx] = accum * invSpp;
        }
    }, 64u);

    return img;
}

CornellNrcFrameResult renderCornellNrcFrameCpu(const CornellSceneParams& scene,
                                               const CornellRenderConfig& cfg,
                                               CpuNrcSession& session,
                                               bool runTraining) {
    CornellNrcFrameResult res{};
    const uint32_t totalPixels = cfg.width * cfg.height;
    res.image.assign(totalPixels, Vec3(0.0f));

    const uint32_t spp = std::max(cfg.samplesPerPixel, 1u);
    const float invSpp = 1.0f / static_cast<float>(spp);
    const uint32_t stride = std::max(cfg.trainPixelStride, 1u);
    const uint32_t frameOffset = static_cast<uint32_t>((cfg.frameSeed * 7u) % stride);
    const uint32_t maxSuffix = session.config().maxSuffixBounces;
    const float termC = session.config().spreadTerminationC;
    const float trainC = session.config().trainSpreadTerminationC;

    // Pixels are traced in parallel, each static chunk into its own lists; the lists are then joined
    // in chunk (= pixel) order, so queries and training data match a sequential trace exactly.
    struct ChunkOut {
        std::vector<NrcQuery> queries;
        std::vector<NrcTrainRecord> trainRecords;
        std::vector<NrcTrainVertex> trainVertices;
    };
    constexpr uint32_t kPixelGrain = 64u;
    const uint32_t chunkCount = std::max(1u, cynnl::parallelWorkerCount(totalPixels, kPixelGrain));
    std::vector<ChunkOut> chunks(chunkCount);

    cynnl::parallelForWorkers(totalPixels, chunkCount, [&](uint32_t begin, uint32_t end, uint32_t chunkIdx) {
        ChunkOut& out = chunks[chunkIdx];
        auto& queries = out.queries;
        auto& trainRecords = out.trainRecords;
        auto& trainVertices = out.trainVertices;
        queries.reserve(static_cast<size_t>(end - begin) * spp);

        for (uint32_t idx = begin; idx < end; ++idx) {
            const uint32_t px = idx % cfg.width;
            const uint32_t py = idx / cfg.width;
            const bool isTrainPixel = runTraining && (((idx + frameOffset) % stride) == 0u);

            for (uint32_t s = 0u; s < spp; ++s) {
                Rng rng(hashPixelSeed(px, py, cfg.frameSeed, s));
                Vec3 ro{}, rd{};
                generateCornellCameraRay(px, py, cfg.width, cfg.height,
                                         rng.nextUniform01(), rng.nextUniform01(), ro, rd);

                Vec3 throughput{invSpp, invSpp, invSpp};
                float primarySpreadA0 = 0.0f;
                float spreadSqrt = 0.0f;
                bool renderTerminated = false;

                // Training suffix storage for this ray
                const uint32_t recVtxOffset = static_cast<uint32_t>(trainVertices.size());
                uint32_t suffixCount = 0u;
                uint32_t terminalVertexIdx = kInvalidIndex;
                bool hasBootstrap = false;
                bool inTrainingSuffix = false;
                bool trainingDone = false; // terminal vertex recorded: the suffix is complete
                float trainSpreadSqrt = 0.0f;

                const uint32_t maxTotalBounces = isTrainPixel ? (cfg.maxRenderBounces + maxSuffix + 1u) : (cfg.maxRenderBounces + 1u);
                CornellHit hit = intersectCornellBox(ro, rd, scene);

                for (uint32_t bounce = 0u; bounce < maxTotalBounces; ++bounce) {
                    if (!hit.hit) {
                        break;
                    }
                    if (hit.isEmitter) {
                        if (bounce == 0u && !renderTerminated) {
                            res.image[idx] += throughput * hit.emission;
                        }
                        break;
                    }

                    const Vec3 wo = -rd;
                    const float absCos = std::fabs(dot(hit.normal, wo));

                    if (bounce == 0u) {
                        primarySpreadA0 = computePrimarySpread(hit.t, absCos);
                    }

                    // Check whether render path should terminate into the NRC cache at this vertex (bounce >= 1)
                    const bool shouldQueryHere =
                        !renderTerminated &&
                        (bounce >= 1u) &&
                        (cfg.forceQueryAtFirstBounce ||
                         shouldTerminatePath(spreadSqrt, primarySpreadA0, termC) ||
                         bounce >= cfg.maxRenderBounces);

                    if (shouldQueryHere) {
                        NrcQuery q{};
                        hit.position.storeTo(q.position);
                        q.roughness = hit.roughness;
                        wo.storeTo(q.viewDir);
                        q.pixelIndex = idx;
                        hit.normal.storeTo(q.normal);
                        q.flags = kNrcQueryFlagValid;
                        hit.diffuseAlbedo.storeTo(q.diffuseAlbedo);
                        hit.specularAlbedo.storeTo(q.specularAlbedo);
                        throughput.storeTo(q.throughput);
                        queries.push_back(q);
                        renderTerminated = true;

                        if (!isTrainPixel || trainingDone) {
                            break;
                        }
                        if (!inTrainingSuffix) {
                            inTrainingSuffix = true;
                            trainSpreadSqrt = 0.0f;
                        }
                    }

                    const Vec3 direct = evalDirectLightNee(hit, wo, scene, rng);
                    if (!renderTerminated) {
                        res.image[idx] += throughput * direct;
                    }

                    if (isTrainPixel && !inTrainingSuffix && !trainingDone && bounce == 0u) {
                        inTrainingSuffix = true;
                        trainSpreadSqrt = 0.0f;
                    }

                    // Sample next bounce direction
                    Vec3 brdfW{};
                    float pdf = 1.0f;
                    const Vec3 wi = sampleBrdf(hit, wo, rng, brdfW, pdf);

                    if (inTrainingSuffix) {
                        const bool suffixFull = (suffixCount >= maxSuffix) ||
                                                (suffixCount >= 2u && shouldTerminatePath(trainSpreadSqrt, primarySpreadA0, trainC));
                        if (suffixFull) {
                            // Terminal bootstrap vertex, right after the last suffix vertex: queried from the
                            // EMA cache during ResolveTrainingTargets. Its direct lighting is added there in
                            // indirect-only mode. The render path goes on if it has not queried the cache yet.
                            NrcTrainVertex tv = makeTrainVertex(hit, wo, direct, Vec3(0.0f));
                            tv.flags |= kNrcVertexFlagTerminal;
                            terminalVertexIdx = static_cast<uint32_t>(trainVertices.size());
                            trainVertices.push_back(tv);
                            hasBootstrap = true;
                            inTrainingSuffix = false;
                            trainingDone = true;
                            if (renderTerminated) {
                                break;
                            }
                        } else {
                            trainVertices.push_back(makeTrainVertex(hit, wo, direct, brdfW));
                            ++suffixCount;
                        }
                    }

                    if (!renderTerminated) {
                        throughput *= brdfW;
                    }
                    if (maxComponent(brdfW) <= 0.0f) {
                        break; // sampled direction carries no energy (Phong lobe below the surface)
                    }

                    // Advance ray once and reuse nextHit on next iteration
                    const Vec3 nextOrig = hit.position + hit.normal * 1e-3f;
                    const CornellHit nextHit = intersectCornellBox(nextOrig, wi, scene);
                    if (!nextHit.hit) {
                        break;
                    }
                    const float nextCos = std::fabs(dot(nextHit.normal, -wi));
                    if (!renderTerminated) {
                        spreadSqrt = updatePathSpread(spreadSqrt, nextHit.t, pdf, nextCos);
                    }
                    if (inTrainingSuffix) {
                        trainSpreadSqrt = updatePathSpread(trainSpreadSqrt, nextHit.t, pdf, nextCos);
                    }

                    ro = nextOrig;
                    rd = wi;
                    hit = nextHit;
                }

                if (suffixCount > 0u) {
                    NrcTrainRecord rec{};
                    rec.vertexOffset = recVtxOffset;
                    rec.vertexCount = suffixCount;
                    rec.terminalVertex = hasBootstrap ? terminalVertexIdx : kInvalidIndex;
                    rec.flags = hasBootstrap ? kNrcRecordFlagHasBootstrap : 0u;
                    trainRecords.push_back(rec);
                }
            }
        }
    });

    std::vector<NrcQuery> queries;
    std::vector<NrcTrainRecord> trainRecords;
    std::vector<NrcTrainVertex> trainVertices;
    {
        size_t nq = 0u, nr = 0u, nv = 0u;
        for (const auto& c : chunks) {
            nq += c.queries.size();
            nr += c.trainRecords.size();
            nv += c.trainVertices.size();
        }
        queries.reserve(nq);
        trainRecords.reserve(nr);
        trainVertices.reserve(nv);
        for (const auto& c : chunks) {
            const auto vBase = static_cast<uint32_t>(trainVertices.size());
            queries.insert(queries.end(), c.queries.begin(), c.queries.end());
            trainVertices.insert(trainVertices.end(), c.trainVertices.begin(), c.trainVertices.end());
            for (NrcTrainRecord rec : c.trainRecords) {
                rec.vertexOffset += vBase;
                if (rec.terminalVertex != kInvalidIndex) {
                    rec.terminalVertex += vBase;
                }
                trainRecords.push_back(rec);
            }
        }
    }

    res.queryCount = static_cast<uint32_t>(queries.size());
    res.trainRecordCount = static_cast<uint32_t>(trainRecords.size());
    res.trainVertexCount = static_cast<uint32_t>(trainVertices.size());

    // Resolve rendering queries using current EMA cache
    session.resolveQueries(queries, res.image, cfg.useEmaForRender);

    // Online self-training step on collected suffixes
    if (runTraining && !trainRecords.empty()) {
        res.trainStats = session.resolveAndTrain(trainRecords, trainVertices);
    }
    if (cfg.keepTrainingData) {
        res.trainRecords = std::move(trainRecords);
        res.trainVertices = std::move(trainVertices);
    }

    return res;
}

void generateCornellGBufferCpu(const CornellSceneParams& scene,
                               uint32_t width, uint32_t height,
                               std::vector<NrcSurfaceSample>& outSamples,
                               std::vector<uint8_t>& outValidMask,
                               std::vector<Vec3>& outDirectLighting) {
    const uint32_t total = width * height;
    outSamples.assign(total, NrcSurfaceSample{});
    outValidMask.assign(total, 0u);
    outDirectLighting.assign(total, Vec3(0.0f));

    cynnl::parallelFor(total, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t idx = begin; idx < end; ++idx) {
            const uint32_t px = idx % width;
            const uint32_t py = idx / width;
            Vec3 ro{}, rd{};
            generateCornellCameraRay(px, py, width, height, 0.5f, 0.5f, ro, rd);
            const CornellHit hit = intersectCornellBox(ro, rd, scene);
            if (!hit.hit) {
                continue;
            }
            if (hit.isEmitter) {
                outDirectLighting[idx] = hit.emission;
                continue;
            }

            NrcSurfaceSample s{};
            s.position = hit.position;
            s.viewDir = -rd;
            s.normal = hit.normal;
            s.roughness = hit.roughness;
            s.diffuseAlbedo = hit.diffuseAlbedo;
            s.specularAlbedo = hit.specularAlbedo;
            outSamples[idx] = s;
            outValidMask[idx] = 1u;

            // 16-sample clean direct lighting estimate for G-Buffer reference
            Rng rng(hashPixelSeed(px, py, 999ull, 0u));
            Vec3 direct{0.0f};
            for (uint32_t k = 0u; k < 16u; ++k) {
                direct += evalDirectLightNee(hit, -rd, scene, rng);
            }
            outDirectLighting[idx] = direct * (1.0f / 16.0f);
        }
    }, 64u);
}

CornellImageMetrics computeRegionMetrics(std::span<const Vec3> testImg,
                                         std::span<const Vec3> refImg,
                                         uint32_t width, uint32_t height,
                                         uint32_t x0, uint32_t y0,
                                         uint32_t x1, uint32_t y1,
                                         float relMseEps,
                                         float peakValue) {
    CornellImageMetrics m{};
    x1 = std::min(x1, width);
    y1 = std::min(y1, height);
    if (x0 >= x1 || y0 >= y1) {
        return m;
    }

    double sumSq = 0.0;
    double sumRelSq = 0.0;
    uint64_t count = 0ull;

    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const uint32_t idx = y * width + x;
            if (idx >= testImg.size() || idx >= refImg.size()) {
                continue;
            }
            const Vec3 a = testImg[idx];
            const Vec3 b = refImg[idx];
            if (!isFinite(a)) {
                ++m.nanOrInfCount;
                continue;
            }
            for (uint32_t c = 0u; c < 3u; ++c) {
                const double av = std::clamp(static_cast<double>(a[c]), 0.0, static_cast<double>(peakValue));
                const double bv = std::clamp(static_cast<double>(b[c]), 0.0, static_cast<double>(peakValue));
                const double diff = av - bv;
                sumSq += diff * diff;

                const double rDiff = static_cast<double>(a[c]) - static_cast<double>(b[c]);
                const double denom = static_cast<double>(b[c]) * static_cast<double>(b[c]) + static_cast<double>(relMseEps);
                sumRelSq += (rDiff * rDiff) / denom;
                ++count;
            }
        }
    }

    if (count > 0ull) {
        m.mse = sumSq / static_cast<double>(count);
        m.relativeMse = sumRelSq / static_cast<double>(count);
        const double peakSq = static_cast<double>(peakValue) * static_cast<double>(peakValue);
        m.psnrDb = (m.mse > 1e-12) ? (10.0 * std::log10(peakSq / m.mse)) : 120.0;
    }
    return m;
}

CornellImageMetrics computeImageMetrics(std::span<const Vec3> testImg,
                                        std::span<const Vec3> refImg,
                                        float relMseEps,
                                        float peakValue) {
    const uint32_t n = static_cast<uint32_t>(std::min(testImg.size(), refImg.size()));
    return computeRegionMetrics(testImg, refImg, n, 1u, 0u, 0u, n, 1u, relMseEps, peakValue);
}

Status writePpmImage(const std::filesystem::path& path,
                     std::span<const Vec3> hdrImage,
                     uint32_t width, uint32_t height,
                     float exposure) {
    if (hdrImage.size() < static_cast<size_t>(width) * height) {
        return Status::error(StatusCode::InvalidArgument, "writePpmImage: buffer smaller than width*height");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Failed to open PPM file for writing: " + path.string());
    }

    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3u);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        const Vec3 c = hdrImage[i];
        for (uint32_t ch = 0u; ch < 3u; ++ch) {
            float v = std::isfinite(c[ch]) ? std::max(0.0f, c[ch] * exposure) : 0.0f;
            // Reinhard tonemap + sRGB gamma 2.2
            v = v / (1.0f + v);
            v = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
            rgb[i * 3u + ch] = static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), 0l, 255l));
        }
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "Failed writing PPM data");
}

} // namespace cynrc
