// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// GPU volumetric Random-Walk simulator generating millions of internal scattering paths/sec
// directly into device-local feature [N * 16] and target [N] buffers for CyNNL 0.4.0 training.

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

void sampleTrainingQueryGpu(uint material, inout uint rng,
                            out CyBssrdfOpticalParams opt,
                            out CyBssrdfGeometryParams geom,
                            out float3 viewLocal)
{
    if (material == CYBSSRDF_MAT_UNIVERSAL) {
        float uMat = rand01(rng);
        if (uMat < 0.78) {
            uint idx = pcgNext(rng) % 5u;
            opt = cybssrdfGetMaterialPreset(idx);
            if (rand01(rng) < 0.5) {
                opt.diffuseAlbedo.x = clamp(opt.diffuseAlbedo.x * randRange(rng, 0.90, 1.10), 0.05, 0.97);
                opt.diffuseAlbedo.y = clamp(opt.diffuseAlbedo.y * randRange(rng, 0.90, 1.10), 0.05, 0.97);
                opt.diffuseAlbedo.z = clamp(opt.diffuseAlbedo.z * randRange(rng, 0.90, 1.10), 0.05, 0.97);
                opt.meanFreePath.x = max(1e-4, opt.meanFreePath.x * exp(randRange(rng, -0.25, 0.25)));
                opt.meanFreePath.y = max(1e-4, opt.meanFreePath.y * exp(randRange(rng, -0.25, 0.25)));
                opt.meanFreePath.z = max(1e-4, opt.meanFreePath.z * exp(randRange(rng, -0.25, 0.25)));
                opt.anisotropy = clamp(opt.anisotropy + randRange(rng, -0.10, 0.10), -0.5, 0.90);
                opt.ior = clamp(opt.ior + randRange(rng, -0.05, 0.05), 1.1, 1.75);
            }
        } else {
            float baseMfp = exp(randRange(rng, log(0.001), log(0.020)));
            opt.diffuseAlbedo = float3(
                randRange(rng, 0.10, 0.96),
                randRange(rng, 0.10, 0.96),
                randRange(rng, 0.10, 0.96)
            );
            opt.meanFreePath = float3(
                baseMfp * randRange(rng, 0.15, 1.0),
                baseMfp * randRange(rng, 0.15, 1.0),
                baseMfp * randRange(rng, 0.15, 1.0)
            );
            opt.anisotropy = randRange(rng, -0.2, 0.88);
            opt.ior = randRange(rng, 1.20, 1.65);
        }
    } else {
        opt = cybssrdfGetMaterialPreset(material);
        opt.diffuseAlbedo.x = clamp(opt.diffuseAlbedo.x * randRange(rng, 0.92, 1.08), 0.05, 0.97);
        opt.diffuseAlbedo.y = clamp(opt.diffuseAlbedo.y * randRange(rng, 0.92, 1.08), 0.05, 0.97);
        opt.diffuseAlbedo.z = clamp(opt.diffuseAlbedo.z * randRange(rng, 0.92, 1.08), 0.05, 0.97);
    }

    float dRef = cybssrdfReferenceMfp(opt);
    uint shapeIdx = pcgNext(rng) % 5u;
    geom.shape = shapeIdx;
    geom.radius = 1e6;
    geom.thickness = 1e6;
    geom.wedgeSlope = 0.25;
    geom.pad0 = 0.0; geom.pad1 = 0.0; geom.pad2 = 0.0; geom.pad3 = 0.0;

    if (shapeIdx == CYBSSRDF_SHAPE_THIN_SLAB) {
        geom.thickness = dRef * exp(randRange(rng, log(0.15), log(12.0)));
    } else if (shapeIdx == CYBSSRDF_SHAPE_SPHERE) {
        geom.radius = dRef * exp(randRange(rng, log(0.35), log(20.0)));
    } else if (shapeIdx == CYBSSRDF_SHAPE_THIN_WEDGE) {
        geom.thickness = dRef * exp(randRange(rng, log(0.15), log(6.0)));
        geom.wedgeSlope = randRange(rng, 0.08, 0.70);
    } else if (shapeIdx == CYBSSRDF_SHAPE_CYLINDER) {
        geom.radius = dRef * exp(randRange(rng, log(0.35), log(18.0)));
    }

    float cosTheta = randRange(rng, 0.15, 1.0);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = CYBSSRDF_TWO_PI * rand01(rng);
    viewLocal = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mainRandomWalkGen(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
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
    float3 sigmaT = float3(1.0) / max(opt.meanFreePath, float3(1e-6));
    float3 alpha = cybssrdfDiffuseToSingleScatter(opt.diffuseAlbedo, opt.anisotropy);

    float3 nO = float3(0.0, 0.0, 1.0);
    float3 wo = normalize(float3(viewLocal.x, viewLocal.y, max(viewLocal.z, 1e-4)));
    float f12 = cybssrdfFresnelDielectric(wo.z, opt.ior);
    float t12 = max(0.0, 1.0 - f12);
    float3 initDir;
    bool okEntry = cybssrdfRefract(wo, nO, opt.ior, initDir);
    float epsPush = min(pc.boundaryEps * dRef, 0.1 * max(gd.thickness, 1e-5));

    uint nWalks = max(pc.walksPerSample, 1u);
    float invWalks = 1.0 / float(nWalks);

    float3 sumFront = float3(0.0);
    float3 sumBack = float3(0.0);
    float3 sumFar = float3(0.0);
    float sumRadius = 0.0;
    uint exitCount = 0u;
    float frontWeightSum = 0.0;
    float2 chosenUv = float2(0.0);

    if (okEntry) {
        for (uint w = 0u; w < nWalks; ++w) {
            float3 pos = float3(0.0, 0.0, -epsPush);
            float3 dir = initDir;
            float3 beta = float3(t12);

            for (uint b = 0u; b < pc.maxBounces; ++b) {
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
                        break;
                    }
                    beta *= (tr / pdfTrans);

                    float cosInt = max(0.0, dot(dir, hit.outwardNormal));
                    float fInt = cybssrdfFresnelDielectric(cosInt, 1.0 / max(opt.ior, 1.0));
                    if (rand01(rng) < fInt) {
                        dir = normalize(dir - hit.outwardNormal * (2.0 * dot(dir, hit.outwardNormal)));
                        pos = hit.position - hit.outwardNormal * epsPush;
                        continue;
                    }

                    // Exited boundary
                    float3 tp = clamp(beta, float3(0.0), float3(4.0));
                    exitCount += 1u;
                    float2 uv = float2(hit.position.x * invDRef, hit.position.y * invDRef);
                    float rad = length(uv);
                    sumRadius += rad;

                    if (hit.outwardNormal.z < 0.0) {
                        sumBack += tp;
                    } else {
                        sumFront += tp;
                        if (rad > pc.farRadiusSplit) {
                            sumFar += tp;
                        }
                        float lum = max(cybssrdfLuminance(tp), 0.0);
                        if (lum > 1e-6) {
                            frontWeightSum += lum;
                            if (rand01(rng) * frontWeightSum <= lum) {
                                chosenUv = uv;
                            }
                        }
                    }
                    break;
                }

                // Internal scatter
                pos += dir * tScatter;
                float3 tr = exp(-sigmaT * tScatter);
                float pdfScat = dot(pCh, sigmaT * tr);
                if (pdfScat <= 1e-12) {
                    break;
                }
                beta = (beta * alpha * sigmaT * tr) / pdfScat;
                dir = cybssrdfSampleHG(dir, opt.anisotropy, rand01(rng), rand01(rng));

                if (b >= pc.rrStart) {
                    float qSurv = clamp(max(beta.x, max(beta.y, beta.z)), 0.05, 0.95);
                    if (rand01(rng) >= qSurv) {
                        break;
                    }
                    beta /= qSurv;
                }
            }
        }
    }

    float3 front = clamp(sumFront * invWalks, float3(0.0), float3(0.995));
    float3 back = clamp(sumBack * invWalks, float3(0.0), float3(0.995) - front);
    float3 farV = clamp(sumFar * invWalks, float3(0.0), front);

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
