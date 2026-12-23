// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/random_walk.hpp"

#include "cynnl/core/thread_pool.hpp"

#include "training_ranges.h"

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

inline float randLogRange(uint64_t& state, float lo, float hi) noexcept {
    return std::exp(randRange(state, std::log(lo), std::log(hi)));
}

// `value` varied by up to +/- `relative`, within the albedos used for training
inline float varyAlbedo(uint64_t& state, float value, float relative) noexcept {
    return std::clamp(value * randRange(state, 1.0f - relative, 1.0f + relative),
                      CYBSSRDF_TRAIN_ALBEDO_MIN, CYBSSRDF_TRAIN_ALBEDO_MAX);
}

} // namespace

RandomWalkPathResult traceRandomWalkSingle(const OpticalParams& optical,
                                           const GeometryParams& geom,
                                           const Vec3& viewLocal,
                                           uint64_t& rngState,
                                           const RandomWalkConfig& cfg) noexcept {
    RandomWalkPathResult res{};
    const float dRef = optical.referenceMfp();
    // A channel a thousand times shorter than the longest one already behaves like a surface
    const float minMfp = 1e-3f * dRef;
    const Vec3 sigmaT{
        1.0f / std::max(optical.meanFreePath.x, minMfp),
        1.0f / std::max(optical.meanFreePath.y, minMfp),
        1.0f / std::max(optical.meanFreePath.z, minMfp)
    };
    const Vec3 sigmaRel = sigmaT * dRef; // same coefficients without unit, for the scattering weights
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
    const float epsPush = std::min(cfg.boundaryEpsilon * dRef, 0.1f * gd.thickness);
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
            res.throughput = beta;
            return res;
        }

        // Internal volume scatter at distance tScatter
        pos += dir * tScatter;
        const Vec3 tr{
            std::exp(-sigmaT.x * tScatter),
            std::exp(-sigmaT.y * tScatter),
            std::exp(-sigmaT.z * tScatter)
        };
        const float pdfScat = pCh.x * sigmaRel.x * tr.x
                            + pCh.y * sigmaRel.y * tr.y
                            + pCh.z * sigmaRel.z * tr.z;
        if (pdfScat <= 1e-12f) {
            return res;
        }
        beta = (beta * alpha * sigmaRel * tr) / pdfScat;

        const float u1 = rand01(rngState);
        const float u2 = rand01(rngState);
        dir = sampleHenyeyGreenstein(dir, optical.anisotropy, u1, u2);

        // Survival follows the strongest channel and reaches 1: a path that has lost nothing is never
        // killed. Any ceiling below 1 would make the weight of long paths grow without bound.
        if (bounce >= cfg.russianRouletteStart) {
            const float q = std::clamp(maxComponent(beta), cfg.russianRouletteMin, 1.0f);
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

    // Plain averages, not capped to 1: few walks give noisy values, and cutting only the high ones would
    // darken what the network learns (thin skin lost 5 % of its red transmittance at 32 walks).
    for (uint32_t c = 0u; c < 3u; ++c) {
        out.targetFrontRgb[c] = sumFront[c] * invWalks;
        out.targetBackRgb[c] = sumBack[c] * invWalks;
        out.targetFarRgb[c] = sumFar[c] * invWalks;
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
    // Same draws as sampleTrainingQueryGpu in random_walk_gen.slang; the ranges are in training_ranges.h
    if (material == MaterialPreset::Universal) {
        if (rand01(rngState) < CYBSSRDF_TRAIN_PRESET_SHARE) {
            const uint32_t idx = static_cast<uint32_t>(splitmix64(rngState) % CYBSSRDF_TRAIN_PRESET_COUNT);
            outOptical = getMaterialPreset(static_cast<MaterialPreset>(idx));
            if (rand01(rngState) < CYBSSRDF_TRAIN_VARIED_SHARE) {
                for (uint32_t c = 0u; c < 3u; ++c) {
                    outOptical.diffuseAlbedo[c] =
                        varyAlbedo(rngState, outOptical.diffuseAlbedo[c], CYBSSRDF_TRAIN_VARIED_ALBEDO);
                }
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const float logMfp = randRange(rngState, -CYBSSRDF_TRAIN_VARIED_LOG_MFP, CYBSSRDF_TRAIN_VARIED_LOG_MFP);
                    outOptical.meanFreePath[c] =
                        std::max(CYBSSRDF_TRAIN_MFP_FLOOR, outOptical.meanFreePath[c] * std::exp(logMfp));
                }
                const float dg = randRange(rngState, -CYBSSRDF_TRAIN_VARIED_ANISOTROPY, CYBSSRDF_TRAIN_VARIED_ANISOTROPY);
                const float dn = randRange(rngState, -CYBSSRDF_TRAIN_VARIED_IOR, CYBSSRDF_TRAIN_VARIED_IOR);
                outOptical.anisotropy = std::clamp(outOptical.anisotropy + dg,
                                                   CYBSSRDF_TRAIN_ANISOTROPY_MIN, CYBSSRDF_TRAIN_ANISOTROPY_MAX);
                outOptical.ior = std::clamp(outOptical.ior + dn, CYBSSRDF_TRAIN_IOR_MIN, CYBSSRDF_TRAIN_IOR_MAX);
            }
        } else {
            const float baseMfp = randLogRange(rngState, CYBSSRDF_TRAIN_ANY_MFP_MIN, CYBSSRDF_TRAIN_ANY_MFP_MAX);
            for (uint32_t c = 0u; c < 3u; ++c) {
                outOptical.diffuseAlbedo[c] =
                    randRange(rngState, CYBSSRDF_TRAIN_ANY_ALBEDO_MIN, CYBSSRDF_TRAIN_ANY_ALBEDO_MAX);
            }
            for (uint32_t c = 0u; c < 3u; ++c) {
                outOptical.meanFreePath[c] = baseMfp * randRange(rngState, CYBSSRDF_TRAIN_ANY_MFP_RATIO_MIN, 1.0f);
            }
            outOptical.anisotropy =
                randRange(rngState, CYBSSRDF_TRAIN_ANY_ANISOTROPY_MIN, CYBSSRDF_TRAIN_ANY_ANISOTROPY_MAX);
            outOptical.ior = randRange(rngState, CYBSSRDF_TRAIN_ANY_IOR_MIN, CYBSSRDF_TRAIN_ANY_IOR_MAX);
        }
    } else {
        outOptical = getMaterialPreset(material);
        for (uint32_t c = 0u; c < 3u; ++c) {
            outOptical.diffuseAlbedo[c] =
                varyAlbedo(rngState, outOptical.diffuseAlbedo[c], CYBSSRDF_TRAIN_PRESET_ALBEDO);
        }
    }

    const float dRef = outOptical.referenceMfp();
    const uint32_t shapeIdx = static_cast<uint32_t>(splitmix64(rngState) % CYBSSRDF_TRAIN_SHAPE_COUNT);
    outGeom = GeometryParams{};
    outGeom.shape = shapeIdx;
    outGeom.thickness = kInfiniteThickness;
    outGeom.radius = kInfiniteThickness;
    switch (static_cast<GeometryShape>(shapeIdx)) {
    case GeometryShape::SemiInfiniteSlab:
        break;
    case GeometryShape::ThinSlab: // paper-thin to thick
        outGeom.thickness =
            dRef * randLogRange(rngState, CYBSSRDF_TRAIN_SLAB_THICKNESS_MIN, CYBSSRDF_TRAIN_SLAB_THICKNESS_MAX);
        break;
    case GeometryShape::Sphere: // fingertip to cheek
        outGeom.radius =
            dRef * randLogRange(rngState, CYBSSRDF_TRAIN_SPHERE_RADIUS_MIN, CYBSSRDF_TRAIN_SPHERE_RADIUS_MAX);
        break;
    case GeometryShape::ThinWedge:
        outGeom.thickness =
            dRef * randLogRange(rngState, CYBSSRDF_TRAIN_WEDGE_THICKNESS_MIN, CYBSSRDF_TRAIN_WEDGE_THICKNESS_MAX);
        outGeom.wedgeSlope = randRange(rngState, CYBSSRDF_TRAIN_WEDGE_SLOPE_MIN, CYBSSRDF_TRAIN_WEDGE_SLOPE_MAX);
        break;
    case GeometryShape::Cylinder:
        outGeom.radius =
            dRef * randLogRange(rngState, CYBSSRDF_TRAIN_CYLINDER_RADIUS_MIN, CYBSSRDF_TRAIN_CYLINDER_RADIUS_MAX);
        break;
    }

    const float cosTheta = randRange(rngState, CYBSSRDF_TRAIN_VIEW_COSINE_MIN, 1.0f);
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
