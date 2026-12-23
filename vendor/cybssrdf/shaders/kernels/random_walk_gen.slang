// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// GPU volumetric Random-Walk simulator generating millions of internal scattering paths/sec
// directly into device-local feature [N * 16] and target [N] buffers for CyNNL 0.4.0 training.

#include "../shared/training_ranges.h"

import cybssrdf;

struct RandomWalkGenPC {
    uint sampleCount;
    uint walksPerSample;
    uint materialPreset;
    uint maxBounces;
    uint rrStart;
    uint seedLo;
    uint seedHi;
    float farRadiusSplit;
    float boundaryEps;
    uint useFixedQueries; // 0: sample random calibrated queries; 1: read optical/geom from gFixedQueries
    float rrMin;
};

[[vk::push_constant]] ConstantBuffer<RandomWalkGenPC> pc;

// Optional fixed-query buffer (only read when pc.useFixedQueries != 0): 80 bytes per query
struct FixedQueryRecord {
    CyBssrdfOpticalParams optical;
    CyBssrdfGeometryParams geom;
    float4 viewLocal; // xyz = viewLocal
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float>               gOutFeatures;
[[vk::binding(1, 0)]] RWStructuredBuffer<CyBssrdfTrainTarget> gOutTargets;
[[vk::binding(2, 0)]] StructuredBuffer<FixedQueryRecord>      gFixedQueries;

uint pcgNext(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    return float(pcgNext(state) & 0x00ffffffu) * (1.0 / 16777216.0);
}

float randRange(inout uint state, float lo, float hi) {
    return lo + (hi - lo) * rand01(state);
}

float randLogRange(inout uint state, float lo, float hi) {
    return exp(randRange(state, log(lo), log(hi)));
}

// `value` varied by up to +/- `relative`, within the albedos used for training
float varyAlbedo(inout uint state, float value, float relative) {
    return clamp(value * randRange(state, 1.0 - relative, 1.0 + relative),
                 CYBSSRDF_TRAIN_ALBEDO_MIN, CYBSSRDF_TRAIN_ALBEDO_MAX);
}

// Same draws as sampleTrainingQuery in random_walk.cpp; the ranges are in training_ranges.h
void sampleTrainingQueryGpu(uint material, inout uint rng,
                            out CyBssrdfOpticalParams opt,
                            out CyBssrdfGeometryParams geom,
                            out float3 viewLocal)
{
    if (material == CYBSSRDF_MAT_UNIVERSAL) {
        if (rand01(rng) < CYBSSRDF_TRAIN_PRESET_SHARE) {
            opt = cybssrdfGetMaterialPreset(pcgNext(rng) % CYBSSRDF_TRAIN_PRESET_COUNT);
            if (rand01(rng) < CYBSSRDF_TRAIN_VARIED_SHARE) {
                [unroll]
                for (uint c = 0u; c < 3u; ++c) {
                    opt.diffuseAlbedo[c] = varyAlbedo(rng, opt.diffuseAlbedo[c], CYBSSRDF_TRAIN_VARIED_ALBEDO);
                }
                [unroll]
                for (uint c = 0u; c < 3u; ++c) {
                    float logMfp = randRange(rng, -CYBSSRDF_TRAIN_VARIED_LOG_MFP, CYBSSRDF_TRAIN_VARIED_LOG_MFP);
                    opt.meanFreePath[c] = max(CYBSSRDF_TRAIN_MFP_FLOOR, opt.meanFreePath[c] * exp(logMfp));
                }
                float dg = randRange(rng, -CYBSSRDF_TRAIN_VARIED_ANISOTROPY, CYBSSRDF_TRAIN_VARIED_ANISOTROPY);
                float dn = randRange(rng, -CYBSSRDF_TRAIN_VARIED_IOR, CYBSSRDF_TRAIN_VARIED_IOR);
                opt.anisotropy = clamp(opt.anisotropy + dg, CYBSSRDF_TRAIN_ANISOTROPY_MIN, CYBSSRDF_TRAIN_ANISOTROPY_MAX);
                opt.ior = clamp(opt.ior + dn, CYBSSRDF_TRAIN_IOR_MIN, CYBSSRDF_TRAIN_IOR_MAX);
            }
        } else {
            float baseMfp = randLogRange(rng, CYBSSRDF_TRAIN_ANY_MFP_MIN, CYBSSRDF_TRAIN_ANY_MFP_MAX);
            [unroll]
            for (uint c = 0u; c < 3u; ++c) {
                opt.diffuseAlbedo[c] = randRange(rng, CYBSSRDF_TRAIN_ANY_ALBEDO_MIN, CYBSSRDF_TRAIN_ANY_ALBEDO_MAX);
            }
            [unroll]
            for (uint c = 0u; c < 3u; ++c) {
                opt.meanFreePath[c] = baseMfp * randRange(rng, CYBSSRDF_TRAIN_ANY_MFP_RATIO_MIN, 1.0);
            }
            opt.anisotropy = randRange(rng, CYBSSRDF_TRAIN_ANY_ANISOTROPY_MIN, CYBSSRDF_TRAIN_ANY_ANISOTROPY_MAX);
            opt.ior = randRange(rng, CYBSSRDF_TRAIN_ANY_IOR_MIN, CYBSSRDF_TRAIN_ANY_IOR_MAX);
        }
    } else {
        opt = cybssrdfGetMaterialPreset(material);
        [unroll]
        for (uint c = 0u; c < 3u; ++c) {
            opt.diffuseAlbedo[c] = varyAlbedo(rng, opt.diffuseAlbedo[c], CYBSSRDF_TRAIN_PRESET_ALBEDO);
        }
    }

    float dRef = cybssrdfReferenceMfp(opt);
    uint shapeIdx = pcgNext(rng) % CYBSSRDF_TRAIN_SHAPE_COUNT;
    geom.shape = shapeIdx;
    geom.radius = CYBSSRDF_INFINITE_THICKNESS;
    geom.thickness = CYBSSRDF_INFINITE_THICKNESS;
    geom.wedgeSlope = 0.25;
    geom.pad0 = 0.0; geom.pad1 = 0.0; geom.pad2 = 0.0; geom.pad3 = 0.0;

    if (shapeIdx == CYBSSRDF_SHAPE_THIN_SLAB) {
        geom.thickness = dRef * randLogRange(rng, CYBSSRDF_TRAIN_SLAB_THICKNESS_MIN, CYBSSRDF_TRAIN_SLAB_THICKNESS_MAX);
    } else if (shapeIdx == CYBSSRDF_SHAPE_SPHERE) {
        geom.radius = dRef * randLogRange(rng, CYBSSRDF_TRAIN_SPHERE_RADIUS_MIN, CYBSSRDF_TRAIN_SPHERE_RADIUS_MAX);
    } else if (shapeIdx == CYBSSRDF_SHAPE_THIN_WEDGE) {
        geom.thickness = dRef * randLogRange(rng, CYBSSRDF_TRAIN_WEDGE_THICKNESS_MIN, CYBSSRDF_TRAIN_WEDGE_THICKNESS_MAX);
        geom.wedgeSlope = randRange(rng, CYBSSRDF_TRAIN_WEDGE_SLOPE_MIN, CYBSSRDF_TRAIN_WEDGE_SLOPE_MAX);
    } else if (shapeIdx == CYBSSRDF_SHAPE_CYLINDER) {
        geom.radius = dRef * randLogRange(rng, CYBSSRDF_TRAIN_CYLINDER_RADIUS_MIN, CYBSSRDF_TRAIN_CYLINDER_RADIUS_MAX);
    }

    float cosTheta = randRange(rng, CYBSSRDF_TRAIN_VIEW_COSINE_MIN, 1.0);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = CYBSSRDF_TWO_PI * rand01(rng);
    viewLocal = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mainRandomWalkGen(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, groupThreadId, 64u); // the dispatch may be folded into rows
    if (idx >= pc.sampleCount) {
        return;
    }

    uint rng = (idx * 747796405u) ^ (pc.seedLo * 2654435761u) ^ (pc.seedHi * 2246822519u) ^ 0x9e3779b9u;
    pcgNext(rng);

    CyBssrdfOpticalParams opt;
    CyBssrdfGeometryParams geom;
    float3 viewLocal;
    if (pc.useFixedQueries != 0u) {
        FixedQueryRecord rec = gFixedQueries[idx];
        opt = rec.optical;
        geom = rec.geom;
        viewLocal = rec.viewLocal.xyz;
    } else {
        sampleTrainingQueryGpu(pc.materialPreset, rng, opt, geom, viewLocal);
    }

    CyBssrdfLocalGeometry gd = cybssrdfDescribeGeometry(geom);
    CyBssrdfSurfaceQuery q;
    q.optical = opt;
    q.geom = gd;
    q.viewLocal = viewLocal;

    float feats[CYNNL_MAX_HIDDEN];
    cybssrdfPackFeatures(q, feats);
    for (uint f = 0u; f < CYBSSRDF_FEATURE_DIM; ++f) {
        gOutFeatures[idx * CYBSSRDF_FEATURE_DIM + f] = feats[f];
    }

    // Exact volumetric Random-Walk simulation (hero-wavelength spectral MIS + HG + Fresnel/TIR)
    float dRef = cybssrdfReferenceMfp(opt);
    float invDRef = 1.0 / dRef;
    // Same floor and same coefficients without unit as traceRandomWalkSingle
    float3 sigmaT = float3(1.0) / max(opt.meanFreePath, float3(1e-3 * dRef));
    float3 sigmaRel = sigmaT * dRef;
    float3 alpha = cybssrdfDiffuseToSingleScatter(opt.diffuseAlbedo, opt.anisotropy);

    float3 nO = float3(0.0, 0.0, 1.0);
    float3 wo = normalize(float3(viewLocal.x, viewLocal.y, max(viewLocal.z, 1e-4)));
    float f12 = cybssrdfFresnelDielectric(wo.z, opt.ior);
    float t12 = max(0.0, 1.0 - f12);
    float3 initDir;
    bool okEntry = cybssrdfRefract(wo, nO, opt.ior, initDir);
    float epsPush = min(pc.boundaryEps * dRef, 0.1 * gd.thickness);

    uint nWalks = max(pc.walksPerSample, 1u);
    float invWalks = 1.0 / float(nWalks);

    float3 sumFront = float3(0.0);
    float3 sumBack = float3(0.0);
    float3 sumFar = float3(0.0);
    float sumRadius = 0.0;
    uint exitCount = 0u;
    float frontWeightSum = 0.0;
    float2 chosenUv = float2(0.0);

    // One flat loop over the bounces of all walks: a lane starts its next walk as soon as one ends, instead
    // of idling until the longest walk of its wave is over (walks last from 1 to thousands of bounces).
    float3 startPos = float3(0.0, 0.0, -epsPush);
    float3 pos = startPos;
    float3 dir = initDir;
    float3 beta = float3(t12);
    uint bounce = 0u;
    uint walk = okEntry ? 0u : nWalks;
    while (walk < nWalks) {
        bool ended = false;
        CyBssrdfBoundaryHit hit = cybssrdfIntersectInterior(geom, pos, dir);
        float tBound = hit.hit ? hit.t : 1e30;

        float sumB = beta.x + beta.y + beta.z;
        float3 pCh = (sumB > 1e-12) ? (beta / sumB) : float3(1.0 / 3.0);
        float uCh = rand01(rng);
        float heroSigmaT = (uCh < pCh.x) ? sigmaT.x : ((uCh < pCh.x + pCh.y) ? sigmaT.y : sigmaT.z);

        float uDist = clamp(rand01(rng), 1e-7, 1.0 - 1e-7);
        float tScatter = -log(1.0 - uDist) / heroSigmaT;

        if (hit.hit && tScatter >= tBound) {
            float3 tr = exp(-sigmaT * tBound);
            float pdfTrans = dot(pCh, tr);
            if (pdfTrans <= 1e-12) {
                ended = true;
            } else {
                beta *= (tr / pdfTrans);

                float cosInt = max(0.0, dot(dir, hit.outwardNormal));
                float fInt = cybssrdfFresnelDielectric(cosInt, 1.0 / max(opt.ior, 1.0));
                if (rand01(rng) < fInt) {
                    dir = normalize(dir - hit.outwardNormal * (2.0 * dot(dir, hit.outwardNormal)));
                    pos = hit.position - hit.outwardNormal * epsPush;
                } else {
                    // Exited boundary
                    ended = true;
                    exitCount += 1u;
                    float2 uv = float2(hit.position.x * invDRef, hit.position.y * invDRef);
                    float rad = length(uv);
                    sumRadius += rad;

                    if (hit.outwardNormal.z < 0.0) {
                        sumBack += beta;
                    } else {
                        sumFront += beta;
                        if (rad > pc.farRadiusSplit) {
                            sumFar += beta;
                        }
                        float lum = max(cybssrdfLuminance(beta), 0.0);
                        if (lum > 1e-6) {
                            frontWeightSum += lum;
                            if (rand01(rng) * frontWeightSum <= lum) {
                                chosenUv = uv;
                            }
                        }
                    }
                }
            }
        } else {
            // Internal scatter
            pos += dir * tScatter;
            float3 tr = exp(-sigmaT * tScatter);
            float pdfScat = dot(pCh, sigmaRel * tr);
            if (pdfScat <= 1e-12) {
                ended = true;
            } else {
                beta = (beta * alpha * sigmaRel * tr) / pdfScat;
                float u1 = rand01(rng);
                float u2 = rand01(rng);
                dir = cybssrdfSampleHG(dir, opt.anisotropy, u1, u2);

                // Survival reaches 1 (see traceRandomWalkSingle): a ceiling would let weights grow without bound
                if (bounce >= pc.rrStart) {
                    float qSurv = clamp(max(beta.x, max(beta.y, beta.z)), pc.rrMin, 1.0);
                    if (rand01(rng) >= qSurv) {
                        ended = true;
                    } else {
                        beta /= qSurv;
                    }
                }
            }
        }

        ++bounce;
        if (ended || bounce >= pc.maxBounces) {
            ++walk;
            bounce = 0u;
            pos = startPos;
            dir = initDir;
            beta = float3(t12);
        }
    }

    // Plain averages, not capped to 1 (see estimateRandomWalkTarget): a cap on noisy values darkens the mean
    float3 front = sumFront * invWalks;
    float3 back = sumBack * invWalks;
    float3 farV = sumFar * invWalks;

    CyBssrdfTrainTarget tgt;
    tgt.targetFrontR = front.x;
    tgt.targetFrontG = front.y;
    tgt.targetFrontB = front.z;
    tgt.entryU = chosenUv.x;
    tgt.targetBackR = back.x;
    tgt.targetBackG = back.y;
    tgt.targetBackB = back.z;
    tgt.entryV = chosenUv.y;
    tgt.targetFarR = farV.x;
    tgt.targetFarG = farV.y;
    tgt.targetFarB = farV.z;
    tgt.entryWeight = (frontWeightSum > 1e-6) ? clamp(frontWeightSum * invWalks, 0.0, 1.0) : 0.0;
    tgt.meanRadius = (exitCount > 0u) ? (sumRadius / float(exitCount)) : 0.0;
    tgt.survivalRate = float(exitCount) * invWalks;
    tgt.pad0 = 0.0;
    tgt.pad1 = 0.0;
    gOutTargets[idx] = tgt;
}
