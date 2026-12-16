// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/random_walk.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cybssrdf {

namespace {

inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline float rand01(uint64_t& state) noexcept {
    return static_cast<float>(splitmix64(state) >> 40) * (1.0f / 16777216.0f);
}

inline float randRange(uint64_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * rand01(state);
}

} // namespace

RandomWalkPathResult traceRandomWalkSingle(const OpticalParams& optical,
                                           const GeometryParams& geom,
                                           const Vec3& viewLocal,
                                           uint64_t& rngState,
                                           const RandomWalkConfig& cfg) noexcept {
    RandomWalkPathResult res{};
    const float dRef = optical.referenceMfp();
    const Vec3 sigmaT{
        1.0f / std::max(optical.meanFreePath.x, 1e-6f),
        1.0f / std::max(optical.meanFreePath.y, 1e-6f),
        1.0f / std::max(optical.meanFreePath.z, 1e-6f)
    };
    const Vec3 alpha = diffuseAlbedoToSingleScatter(optical.diffuseAlbedo, optical.anisotropy);

    const Vec3 nO{0.0f, 0.0f, 1.0f};
    const Vec3 wo = normalize(Vec3{viewLocal.x, viewLocal.y, std::max(viewLocal.z, 1e-4f)});
    const float f12 = fresnelDielectric(wo.z, optical.ior);
    const float t12 = std::max(0.0f, 1.0f - f12);

    Vec3 dir{0.0f, 0.0f, -1.0f};
    if (!refractDirection(wo, nO, optical.ior, dir)) {
        return res;
    }

    const LocalGeometryDescriptor gd = describeGeometry(geom);
    const float epsPush = std::min(cfg.boundaryEpsilon * dRef, 0.1f * std::max(gd.thickness, 1e-5f));
    Vec3 pos{0.0f, 0.0f, -epsPush};
    Vec3 beta{t12, t12, t12};

    for (uint32_t bounce = 0u; bounce < cfg.maxBounces; ++bounce) {
        const BoundaryHit hit = intersectInteriorBoundary(geom, pos, dir);
        const float tBound = hit.hit ? hit.t : 1e30f;

        // Hero-wavelength channel probability proportional to current throughput
        const float sumBeta = beta.x + beta.y + beta.z;
        Vec3 pCh{1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
        if (sumBeta > 1e-12f) {
            pCh = beta / sumBeta;
        }
        const float uCh = rand01(rngState);
        const uint32_t hero = (uCh < pCh.x) ? 0u : ((uCh < pCh.x + pCh.y) ? 1u : 2u);

        const float uDist = std::clamp(rand01(rngState), 1e-7f, 1.0f - 1e-7f);
        const float tScatter = -std::log(1.0f - uDist) / sigmaT[hero];

        if (hit.hit && tScatter >= tBound) {
            // Reached surface boundary at hit.position
            const Vec3 tr{
                std::exp(-sigmaT.x * tBound),
                std::exp(-sigmaT.y * tBound),
                std::exp(-sigmaT.z * tBound)
            };
            const float pdfTrans = pCh.x * tr.x + pCh.y * tr.y + pCh.z * tr.z;
            if (pdfTrans <= 1e-12f) {
                return res;
            }
            beta *= (tr / pdfTrans);

            // Internal Fresnel reflectance (medium -> air, eta = 1 / ior)
            const float cosInt = std::max(0.0f, dot(dir, hit.outwardNormal));
            const float fInt = fresnelDielectric(cosInt, 1.0f / std::max(optical.ior, 1.0f));
            if (rand01(rngState) < fInt) {
                // Internal reflection / TIR
                dir = normalize(dir - hit.outwardNormal * (2.0f * dot(dir, hit.outwardNormal)));
                pos = hit.position - hit.outwardNormal * epsPush;
                continue;
            }

            // Exited the medium!
            res.exited = true;
            res.isBacklit = (hit.outwardNormal.z < 0.0f);
            res.bounces = bounce + 1u;
            res.exitPosition = hit.position;
            res.exitNormal = hit.outwardNormal;
            res.throughput = clampVec3(beta, 0.0f, 4.0f);
            return res;
        }

        // Internal volume scatter at distance tScatter
        pos += dir * tScatter;
        const Vec3 tr{
            std::exp(-sigmaT.x * tScatter),
            std::exp(-sigmaT.y * tScatter),
            std::exp(-sigmaT.z * tScatter)
        };
        const float pdfScat = pCh.x * sigmaT.x * tr.x
                            + pCh.y * sigmaT.y * tr.y
                            + pCh.z * sigmaT.z * tr.z;
        if (pdfScat <= 1e-12f) {
            return res;
        }
        beta = (beta * alpha * sigmaT * tr) / pdfScat;

        const float u1 = rand01(rngState);
        const float u2 = rand01(rngState);
        dir = sampleHenyeyGreenstein(dir, optical.anisotropy, u1, u2);

        if (bounce >= cfg.russianRouletteStart) {
            const float q = std::clamp(maxComponent(beta), cfg.russianRouletteMin, 0.95f);
            if (rand01(rngState) >= q) {
                return res;
            }
            beta = beta / q;
        }
    }

    return res;
}

BssrdfTrainTarget estimateRandomWalkTarget(const OpticalParams& optical,
                                           const GeometryParams& geom,
                                           const Vec3& viewLocal,
                                           uint32_t walksPerSample,
                                           uint64_t seed,
                                           const RandomWalkConfig& cfg) noexcept {
    BssrdfTrainTarget out{};
    const uint32_t nWalks = std::max(walksPerSample, 1u);
    const float invWalks = 1.0f / static_cast<float>(nWalks);
    const float invDRef = 1.0f / optical.referenceMfp();

    uint64_t rng = seed ^ 0xA5A55A5A12345678ull;
    Vec3 sumFront{};
    Vec3 sumBack{};
    Vec3 sumFar{};
    float sumRadius = 0.0f;
    uint32_t exitCount = 0u;

    // Reservoir sampling of a representative surviving front entry offset weighted by throughput luminance
    float frontWeightSum = 0.0f;
    Vec2 chosenUv{};
    float chosenWeight = 0.0f;

    for (uint32_t w = 0u; w < nWalks; ++w) {
        const RandomWalkPathResult path = traceRandomWalkSingle(optical, geom, viewLocal, rng, cfg);
        if (!path.exited) {
            continue;
        }
        ++exitCount;
        const Vec2 uv{path.exitPosition.x * invDRef, path.exitPosition.y * invDRef};
        const float rad = std::sqrt(uv.x * uv.x + uv.y * uv.y);
        sumRadius += rad;

        if (path.isBacklit) {
            sumBack += path.throughput;
        } else {
            sumFront += path.throughput;
            if (rad > cfg.farRadiusSplit) {
                sumFar += path.throughput;
            }
            const float lum = std::max(luminance(path.throughput), 0.0f);
            if (lum > 1e-6f) {
                frontWeightSum += lum;
                if (rand01(rng) * frontWeightSum <= lum) {
                    chosenUv = uv;
                    chosenWeight = lum;
                }
            }
        }
    }

    for (uint32_t c = 0u; c < 3u; ++c) {
        const float f = std::clamp(sumFront[c] * invWalks, 0.0f, 0.995f);
        const float b = std::clamp(sumBack[c] * invWalks, 0.0f, 0.995f - f);
        const float farVal = std::clamp(sumFar[c] * invWalks, 0.0f, f);
        out.targetFrontRgb[c] = f;
        out.targetBackRgb[c] = b;
        out.targetFarRgb[c] = farVal;
    }

    out.entryU = chosenUv.x;
    out.entryV = chosenUv.y;
    out.entryWeight = (frontWeightSum > 1e-6f)
        ? std::clamp(frontWeightSum * invWalks, 0.0f, 1.0f)
        : 0.0f;
    (void)chosenWeight;
    out.meanRadius = (exitCount > 0u) ? (sumRadius / static_cast<float>(exitCount)) : 0.0f;
    out.survivalRate = static_cast<float>(exitCount) * invWalks;
    return out;
}

void sampleTrainingQuery(MaterialPreset material,
                         uint64_t& rngState,
                         OpticalParams& outOptical,
                         GeometryParams& outGeom,
                         Vec3& outViewLocal) noexcept {
    if (material == MaterialPreset::Universal) {
        const float uMat = rand01(rngState);
        if (uMat < 0.55f) {
            // Sample around the 5 built-in physical presets with small jitter
            const uint32_t idx = static_cast<uint32_t>(splitmix64(rngState) % 5ull);
            outOptical = getMaterialPreset(static_cast<MaterialPreset>(idx));
            for (uint32_t c = 0u; c < 3u; ++c) {
                outOptical.diffuseAlbedo[c] = std::clamp(
                    outOptical.diffuseAlbedo[c] * randRange(rngState, 0.85f, 1.15f), 0.05f, 0.97f);
                outOptical.meanFreePath[c] = std::max(
                    1e-4f, outOptical.meanFreePath[c] * std::exp(randRange(rngState, -0.35f, 0.35f)));
            }
            outOptical.anisotropy = std::clamp(outOptical.anisotropy + randRange(rngState, -0.15f, 0.15f), -0.5f, 0.90f);
            outOptical.ior = std::clamp(outOptical.ior + randRange(rngState, -0.06f, 0.06f), 1.1f, 1.75f);
        } else {
            // Broad physical domain
            const float baseMfp = std::exp(randRange(rngState, std::log(0.001f), std::log(0.020f)));
            for (uint32_t c = 0u; c < 3u; ++c) {
                outOptical.diffuseAlbedo[c] = randRange(rngState, 0.10f, 0.96f);
                outOptical.meanFreePath[c] = baseMfp * randRange(rngState, 0.15f, 1.0f);
            }
            outOptical.anisotropy = randRange(rngState, -0.2f, 0.88f);
            outOptical.ior = randRange(rngState, 1.20f, 1.65f);
        }
    } else {
        outOptical = getMaterialPreset(material);
        // Mild augmentation around the preset so the model generalizes across lighting/scale
        for (uint32_t c = 0u; c < 3u; ++c) {
            outOptical.diffuseAlbedo[c] = std::clamp(
                outOptical.diffuseAlbedo[c] * randRange(rngState, 0.92f, 1.08f), 0.05f, 0.97f);
        }
    }

    const float dRef = outOptical.referenceMfp();

    // Sample across all 5 calibrated geometries (emphasizing thin slabs, wedges, spheres, cylinders)
    const uint32_t shapeIdx = static_cast<uint32_t>(splitmix64(rngState) % 5ull);
    outGeom = GeometryParams{};
    outGeom.shape = shapeIdx;
    switch (static_cast<GeometryShape>(shapeIdx)) {
    case GeometryShape::SemiInfiniteSlab:
        outGeom.thickness = 1e6f;
        outGeom.radius = 1e6f;
        break;
    case GeometryShape::ThinSlab:
        // Log-uniform dimensionless thickness from 0.15 * dRef (paper-thin) to 12 * dRef (thick)
        outGeom.thickness = dRef * std::exp(randRange(rngState, std::log(0.15f), std::log(12.0f)));
        break;
    case GeometryShape::Sphere:
        // Log-uniform radius from 0.35 * dRef (sharp fingertip/nose) to 20 * dRef (cheek)
        outGeom.radius = dRef * std::exp(randRange(rngState, std::log(0.35f), std::log(20.0f)));
        break;
    case GeometryShape::ThinWedge:
        outGeom.thickness = dRef * std::exp(randRange(rngState, std::log(0.15f), std::log(6.0f)));
        outGeom.wedgeSlope = randRange(rngState, 0.08f, 0.70f);
        break;
    case GeometryShape::Cylinder:
        outGeom.radius = dRef * std::exp(randRange(rngState, std::log(0.35f), std::log(18.0f)));
        break;
    }

    // Cosine-hemisphere view direction (biased slightly away from grazing)
    const float cosTheta = randRange(rngState, 0.15f, 1.0f);
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = kTwoPi * rand01(rngState);
    outViewLocal = {sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta};
}

void generateRandomWalkBatchCpu(MaterialPreset material,
                                uint32_t sampleCount,
                                uint32_t walksPerSample,
                                uint64_t batchSeed,
                                std::span<float> outFeatures,
                                std::span<BssrdfTrainTarget> outTargets,
                                const RandomWalkConfig& cfg) {
    if (sampleCount == 0u) {
        return;
    }
    cynnl::parallelFor(sampleCount, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            uint64_t s = batchSeed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x517cc1b727220a95ull);
            OpticalParams opt{};
            GeometryParams geom{};
            Vec3 view{};
            sampleTrainingQuery(material, s, opt, geom, view);

            LocalSurfaceQuery q{};
            q.optical = opt;
            q.geom = describeGeometry(geom);
            q.viewLocal = view;
            packFeatures(q, std::span<float, kFeatureDim>(outFeatures.data() + static_cast<size_t>(i) * kFeatureDim, kFeatureDim));

            outTargets[i] = estimateRandomWalkTarget(opt, geom, view, walksPerSample, splitmix64(s), cfg);
        }
    }, 16u);
}

} // namespace cybssrdf
