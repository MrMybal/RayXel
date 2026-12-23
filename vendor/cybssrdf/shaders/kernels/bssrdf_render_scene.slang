// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// GPU backlit validation scene renderer (skin sphere + thin backlit ear wedge + wax cylinder + marble).
// Two separate register-lean entry points sharing the exact same scene geometry & lighting:
//   - mainRenderRandomWalk: Method 0 (exact volumetric Random-Walk Ground Truth, up to pc.maxRwBounces)
//   - mainRenderBssrdf:
//       method 1: Christensen-Burley analytical dipole baseline
//       method 2: CyBSSRDF Mode 1 (PathTraceSurrogate: 1 inline MLP eval via cynnlEvalInline BDA + 1 probe)
//       method 3: CyBSSRDF Mode 2 (RealTimeEval: 1 inline MLP eval via cynnlEvalInline BDA backlit + diffuse)
//       method 4: CyBSSRDF Mode 1 using pre-evaluated batch MLP outputs from gPreEvalOut (CoopMat / DP4a)
//       method 5: Feature extraction pass (writes packed 16-float features per pixel for batch recordInfer)

import cybssrdf;
#if defined(CYBSSRDF_COOPVEC)
import cybssrdf_coopvec;
#endif

struct RenderScenePC {
    uint width;
    uint height;
    uint spp;
    uint maxRwBounces;
    uint method;
    uint seed;
    uint closeupEar;
    float piMin; // decode constants of the model
    float sigmaMin;
    float deltaMax;
    CynnlInlineAddresses net; // 88 bytes -> total push constant = 128 bytes, all that Vulkan guarantees
};

[[vk::push_constant]] ConstantBuffer<RenderScenePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gDesc;
[[vk::binding(1, 0)]] RWStructuredBuffer<float>             gOutImage;    // [W * H * 3] linear RGB (or [W*H*16] in method 5)
[[vk::binding(2, 0)]] RWStructuredBuffer<uint>              gBacklitMask; // [W * H] 1 on thin ear / wax cylinder
[[vk::binding(3, 0)]] StructuredBuffer<float>               gPreEvalOut;  // [W * H * 16] pre-evaluated MLP outputs (method 4)

uint hashU32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float rngNext(inout uint s) {
    s = hashU32(s + 0x9e3779b9u);
    return float(s & 0x00ffffffu) * (1.0 / 16777216.0);
}

struct SceneHit {
    bool hit;
    float t;
    float3 p;
    float3 n;
    uint objId; // 0: SkinSphere, 1: SkinEarWedge, 2: WaxCylinder, 3: MarblePedestal
    CyBssrdfOpticalParams optical;
    CyBssrdfLocalGeometry geom;
    CyBssrdfGeometryParams rwGeom;
};

// This scene is in metres, hence the unit passed to every material preset
SceneHit traceScene(float3 ro, float3 rd) {
    SceneHit best;
    best.hit = false;
    best.t = 1e30;
    best.p = float3(0.0);
    best.n = float3(0.0, 1.0, 0.0);
    best.objId = 255u;
    best.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_SKIN, CYBSSRDF_METER_UNITS);
    best.rwGeom.shape = CYBSSRDF_SHAPE_SEMI_INFINITE;
    best.rwGeom.radius = 1.0;
    best.rwGeom.thickness = 1e6;
    best.rwGeom.wedgeSlope = 0.0;
    best.rwGeom.pad0 = 0.0; best.rwGeom.pad1 = 0.0; best.rwGeom.pad2 = 0.0; best.rwGeom.pad3 = 0.0;
    best.geom = cybssrdfDescribeGeometry(best.rwGeom);

    // 0. SkinSphere at (-0.095, 0.046, 0.0), R = 0.046
    {
        float3 center = float3(-0.095, 0.046, 0.0);
        float r = 0.046;
        float3 oc = ro - center;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - r * r;
        float disc = b * b - c;
        if (disc >= 0.0) {
            float t = -b - sqrt(disc);
            if (t > 1e-5 && t < best.t) {
                best.hit = true;
                best.t = t;
                best.p = ro + rd * t;
                best.n = normalize(best.p - center);
                best.objId = 0u;
                best.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_SKIN, CYBSSRDF_METER_UNITS);
                best.rwGeom.shape = CYBSSRDF_SHAPE_SPHERE;
                best.rwGeom.radius = r;
                best.geom = cybssrdfDescribeGeometry(best.rwGeom);
            }
        }
    }

    // 1. SkinEarWedge: thin tapered fin/ear proxy
    {
        float xMin = -0.038, xMax = 0.038;
        float yMin = 0.001, yMax = 0.102;
        float zFront = 0.002;
        float slope = 0.14;
        float backC = zFront - 0.0012 + slope * xMin;
        float invNBack = 1.0 / sqrt(1.0 + slope * slope);
        float3 nBack = float3(-slope * invNBack, 0.0, -invNBack);

        float tEnter = 1e-5;
        float tExit = best.t;
        float3 enterN = float3(0.0, 0.0, 1.0);
        bool ok = true;

        float3 pN[6] = {
            float3(-1.0, 0.0, 0.0), float3(1.0, 0.0, 0.0),
            float3(0.0, -1.0, 0.0), float3(0.0, 1.0, 0.0),
            float3(0.0, 0.0, 1.0),  nBack
        };
        float pD[6] = { -xMin, xMax, -yMin, yMax, zFront, -backC * invNBack };

        [unroll]
        for (uint k = 0u; k < 6u; ++k) {
            float num = pD[k] - dot(pN[k], ro);
            float den = dot(pN[k], rd);
            if (abs(den) < 1e-8) {
                if (num < 0.0) { ok = false; }
            } else {
                float t = num / den;
                if (den < 0.0) {
                    if (t > tEnter) { tEnter = t; enterN = pN[k]; }
                } else {
                    if (t < tExit) { tExit = t; }
                }
            }
        }

        if (ok && tEnter <= tExit && tEnter > 1e-5 && tEnter < best.t) {
            float3 hp = ro + rd * tEnter;
            float u = hp.x / 0.038;
            float v = (hp.y - 0.0515) / 0.0505;
            if (u * u + v * v <= 1.0) {
                best.hit = true;
                best.t = tEnter;
                best.p = hp;
                best.n = enterN;
                best.objId = 1u;
                best.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_SKIN, CYBSSRDF_METER_UNITS);
                float localThick = max(0.0010, 0.0012 + slope * (hp.x - xMin));
                best.rwGeom.shape = CYBSSRDF_SHAPE_THIN_WEDGE;
                best.rwGeom.thickness = localThick;
                best.rwGeom.wedgeSlope = slope;
                best.geom = cybssrdfDescribeGeometry(best.rwGeom);
            }
        }
    }

    // 2. WaxCylinder at (+0.095, y in [0, 0.095], 0), R = 0.032
    {
        float cx = 0.095;
        float r = 0.032;
        float yMax = 0.095;
        float ox = ro.x - cx;
        float oz = ro.z;
        float a = rd.x * rd.x + rd.z * rd.z;
        if (a > 1e-10) {
            float b = ox * rd.x + oz * rd.z;
            float c = ox * ox + oz * oz - r * r;
            float disc = b * b - a * c;
            if (disc >= 0.0) {
                float t = (-b - sqrt(disc)) / a;
                if (t > 1e-5 && t < best.t) {
                    float3 hp = ro + rd * t;
                    if (hp.y >= 0.0 && hp.y <= yMax) {
                        best.hit = true;
                        best.t = t;
                        best.p = hp;
                        best.n = normalize(float3(hp.x - cx, 0.0, hp.z));
                        best.objId = 2u;
                        best.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_WAX, CYBSSRDF_METER_UNITS);
                        best.rwGeom.shape = CYBSSRDF_SHAPE_CYLINDER;
                        best.rwGeom.radius = r;
                        best.geom = cybssrdfDescribeGeometry(best.rwGeom);
                    }
                }
            }
        }
        if (abs(rd.y) > 1e-6) {
            float tCap = (yMax - ro.y) / rd.y;
            if (tCap > 1e-5 && tCap < best.t) {
                float3 hp = ro + rd * tCap;
                float dx = hp.x - cx;
                if (dx * dx + hp.z * hp.z <= r * r) {
                    best.hit = true;
                    best.t = tCap;
                    best.p = hp;
                    best.n = float3(0.0, 1.0, 0.0);
                    best.objId = 2u;
                    best.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_WAX, CYBSSRDF_METER_UNITS);
                    best.rwGeom.shape = CYBSSRDF_SHAPE_THIN_SLAB;
                    best.rwGeom.thickness = 0.025;
                    best.geom = cybssrdfDescribeGeometry(best.rwGeom);
                }
            }
        }
    }

    // 3. MarblePedestal plane y = 0
    if (rd.y < -1e-6) {
        float t = -ro.y / rd.y;
        if (t > 1e-5 && t < best.t) {
            float3 hp = ro + rd * t;
            if (hp.x * hp.x + hp.z * hp.z < 0.45 * 0.45) {
                best.hit = true;
                best.t = t;
                best.p = hp;
                best.n = float3(0.0, 1.0, 0.0);
                best.objId = 3u;
                best.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_MARBLE, CYBSSRDF_METER_UNITS);
                best.rwGeom.shape = CYBSSRDF_SHAPE_SEMI_INFINITE;
                best.geom = cybssrdfDescribeGeometry(best.rwGeom);
            }
        }
    }
    return best;
}

// Fast single-object geometric probe (models 1 rayQuery projection onto the hit mesh)
void probeObjectSurface(uint objId, float3 probeOrig, float3 probeDir, inout float3 outPos, inout float3 outN) {
    if (objId == 0u) {
        // SkinSphere
        float3 center = float3(-0.095, 0.046, 0.0);
        float r = 0.046;
        float3 oc = probeOrig - center;
        float b = dot(oc, probeDir);
        float c = dot(oc, oc) - r * r;
        float disc = b * b - c;
        if (disc >= 0.0) {
            float t = -b - sqrt(disc);
            if (t > 1e-5) {
                outPos = probeOrig + probeDir * t;
                outN = normalize(outPos - center);
            }
        }
    } else if (objId == 2u) {
        // WaxCylinder curved wall
        float cx = 0.095;
        float r = 0.032;
        float ox = probeOrig.x - cx;
        float oz = probeOrig.z;
        float a = probeDir.x * probeDir.x + probeDir.z * probeDir.z;
        if (a > 1e-10) {
            float b = ox * probeDir.x + oz * probeDir.z;
            float c = ox * ox + oz * oz - r * r;
            float disc = b * b - a * c;
            if (disc >= 0.0) {
                float t = (-b - sqrt(disc)) / a;
                if (t > 1e-5) {
                    float3 hp = probeOrig + probeDir * t;
                    if (hp.y >= 0.0 && hp.y <= 0.095) {
                        outPos = hp;
                        outN = normalize(float3(hp.x - cx, 0.0, hp.z));
                    }
                }
            }
        }
    }
}

float3 evalIrradiance(float3 p, float3 n) {
    float3 backLightDir = normalize(float3(0.0, 0.08, -0.35) - p);
    float3 backLightRad = float3(5.8, 4.1, 2.7);
    float3 frontLightDir = normalize(float3(0.18, 0.25, 0.35) - p);
    float3 frontLightRad = float3(1.15, 1.12, 1.18);
    float3 ambient = float3(0.08, 0.09, 0.11);
    return ambient
         + backLightRad * max(0.0, dot(n, backLightDir))
         + frontLightRad * max(0.0, dot(n, frontLightDir));
}

float3 evalBackground(float3 rd) {
    float t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
    float3 sky = lerp(float3(0.03, 0.035, 0.045), float3(0.07, 0.09, 0.13), t);
    float3 sunDir = normalize(float3(0.0, 0.08, -0.35));
    float sun = pow(max(0.0, dot(rd, sunDir)), 48.0);
    return sky + float3(3.0, 2.1, 1.3) * sun;
}

void buildCameraRay(uint x, uint y, out float3 camPos, out float3 rd) {
    camPos = (pc.closeupEar != 0u) ? float3(0.0, 0.052, 0.145) : float3(0.0, 0.062, 0.33);
    float3 camTarget = (pc.closeupEar != 0u) ? float3(0.0, 0.052, 0.0) : float3(0.0, 0.048, 0.0);
    float3 fwd = normalize(camTarget - camPos);
    float3 right = normalize(cross(fwd, float3(0.0, 1.0, 0.0)));
    float3 up = cross(right, fwd);
    float aspect = float(pc.width) / float(pc.height);
    float fovScale = (pc.closeupEar != 0u) ? 0.42 : 0.48;
    float ndcX = ((float(x) + 0.5) / float(pc.width) * 2.0 - 1.0) * aspect * fovScale;
    float ndcY = (1.0 - (float(y) + 0.5) / float(pc.height) * 2.0) * fovScale;
    rd = normalize(fwd + right * ndcX + up * ndcY);
}

void buildSurfaceFrame(SceneHit hit, out float3 t, out float3 b) {
    if (hit.hit && hit.objId == 2u && abs(hit.n.y) < 0.9) {
        b = float3(0.0, 1.0, 0.0);
        t = normalize(cross(b, hit.n));
    } else if (hit.hit && hit.objId == 1u && hit.n.z > 0.9) {
        t = float3(1.0, 0.0, 0.0);
        b = float3(0.0, 1.0, 0.0);
    } else {
        cybssrdfBuildOrthonormalBasis(hit.n, t, b);
    }
}

// ===========================================================================
// Entry point 1: Volumetric Random-Walk Ground Truth (zero neural registers)
// ===========================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void mainRenderRandomWalk(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) {
        return;
    }

    uint pixIdx = y * pc.width + x;
    uint rng = hashU32(pixIdx * 1664525u ^ pc.seed);

    float3 camPos, rd;
    buildCameraRay(x, y, camPos, rd);
    SceneHit hit = traceScene(camPos, rd);
    gBacklitMask[pixIdx] = (hit.hit && (hit.objId == 1u || hit.objId == 2u)) ? 1u : 0u;

    if (!hit.hit) {
        float3 bg = evalBackground(rd);
        gOutImage[pixIdx * 3u + 0u] = bg.x;
        gOutImage[pixIdx * 3u + 1u] = bg.y;
        gOutImage[pixIdx * 3u + 2u] = bg.z;
        return;
    }

    float3 t, b;
    buildSurfaceFrame(hit, t, b);
    float3 woWorld = -rd;
    float3 viewLocal = float3(dot(woWorld, t), dot(woWorld, b), max(0.0, dot(woWorld, hit.n)));

    float fSpec = cybssrdfFresnelDielectric(max(0.0, dot(hit.n, woWorld)), hit.optical.ior);
    float3 reflDir = normalize(rd - hit.n * (2.0 * dot(rd, hit.n)));
    float3 specRad = evalBackground(reflDir) * fSpec;

    float dRef = cybssrdfReferenceMfp(hit.optical);
    // Same floor and same coefficients without unit as traceRandomWalkSingle
    float3 sigmaT = float3(1.0) / max(hit.optical.meanFreePath, float3(1e-3 * dRef));
    float3 sigmaRel = sigmaT * dRef;
    float3 alpha = cybssrdfDiffuseToSingleScatter(hit.optical.diffuseAlbedo, hit.optical.anisotropy);
    float3 nO = float3(0.0, 0.0, 1.0);
    float3 wo = normalize(float3(viewLocal.x, viewLocal.y, max(viewLocal.z, 1e-4)));
    float t12 = max(0.0, 1.0 - cybssrdfFresnelDielectric(wo.z, hit.optical.ior));
    float3 initDir;
    bool okEntry = cybssrdfRefract(wo, nO, hit.optical.ior, initDir);
    float epsPush = min(1e-4 * dRef, 0.1 * hit.geom.thickness);

    float3 sssRad = float3(0.0);
    uint spp = max(pc.spp, 1u);
    // One flat loop over the bounces of all samples, as in random_walk_gen.slang: a lane starts its next
    // walk as soon as one ends instead of waiting for the longest of its wave.
    float3 startPos = float3(0.0, 0.0, -epsPush);
    float3 pos = startPos;
    float3 dir = initDir;
    float3 beta = float3(t12);
    uint bounce = 0u;
    uint walk = okEntry ? 0u : spp;
    while (walk < spp) {
        bool ended = false;
        CyBssrdfBoundaryHit bh = cybssrdfIntersectInterior(hit.rwGeom, pos, dir);
        float tBound = bh.hit ? bh.t : 1e30;

        float sumB = beta.x + beta.y + beta.z;
        float3 pCh = (sumB > 1e-12) ? (beta / sumB) : float3(1.0 / 3.0);
        float uCh = rngNext(rng);
        float heroSigmaT = (uCh < pCh.x) ? sigmaT.x : ((uCh < pCh.x + pCh.y) ? sigmaT.y : sigmaT.z);
        float uDist = clamp(rngNext(rng), 1e-7, 1.0 - 1e-7);
        float tScat = -log(1.0 - uDist) / heroSigmaT;

        if (bh.hit && tScat >= tBound) {
            float3 tr = exp(-sigmaT * tBound);
            float pdfTrans = dot(pCh, tr);
            if (pdfTrans <= 1e-12) {
                ended = true;
            } else {
                beta *= (tr / pdfTrans);

                float cosInt = max(0.0, dot(dir, bh.outwardNormal));
                float fInt = cybssrdfFresnelDielectric(cosInt, 1.0 / max(hit.optical.ior, 1.0));
                if (rngNext(rng) < fInt) {
                    dir = normalize(dir - bh.outwardNormal * (2.0 * dot(dir, bh.outwardNormal)));
                    pos = bh.position - bh.outwardNormal * epsPush;
                } else {
                    ended = true;
                    float3 entryPosW = hit.p + t * bh.position.x + b * bh.position.y + hit.n * bh.position.z;
                    float3 entryNW = normalize(t * bh.outwardNormal.x + b * bh.outwardNormal.y + hit.n * bh.outwardNormal.z);
                    sssRad += beta * evalIrradiance(entryPosW, entryNW);
                }
            }
        } else {
            pos += dir * tScat;
            float3 tr = exp(-sigmaT * tScat);
            float pdfScat = dot(pCh, sigmaRel * tr);
            if (pdfScat <= 1e-12) {
                ended = true;
            } else {
                beta = (beta * alpha * sigmaRel * tr) / pdfScat;
                float u1 = rngNext(rng);
                float u2 = rngNext(rng);
                dir = cybssrdfSampleHG(dir, hit.optical.anisotropy, u1, u2);
                // Survival reaches 1 (see traceRandomWalkSingle): a ceiling would let weights grow without bound
                if (bounce >= 4u) {
                    float qSurv = clamp(max(beta.x, max(beta.y, beta.z)), 0.05, 1.0);
                    if (rngNext(rng) >= qSurv) {
                        ended = true;
                    } else {
                        beta /= qSurv;
                    }
                }
            }
        }

        ++bounce;
        if (ended || bounce >= pc.maxRwBounces) {
            ++walk;
            bounce = 0u;
            pos = startPos;
            dir = initDir;
            beta = float3(t12);
        }
    }
    float3 total = specRad + sssRad / float(spp);
    gOutImage[pixIdx * 3u + 0u] = total.x;
    gOutImage[pixIdx * 3u + 1u] = total.y;
    gOutImage[pixIdx * 3u + 2u] = total.z;
}

// ===========================================================================
// Entry point 2: Analytical Burley & Neural CyBSSRDF (Mode 1 / Mode 2 / Batch)
// ===========================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void mainRenderBssrdf(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) {
        return;
    }

    uint pixIdx = y * pc.width + x;
    uint rng = hashU32(pixIdx * 1664525u ^ pc.seed);

    float3 camPos, rd;
    buildCameraRay(x, y, camPos, rd);
    SceneHit hit = traceScene(camPos, rd);
    gBacklitMask[pixIdx] = (hit.hit && (hit.objId == 1u || hit.objId == 2u)) ? 1u : 0u;

    float3 t, b;
    buildSurfaceFrame(hit, t, b);
    float3 woWorld = -rd;
    CyBssrdfSurfaceQuery q;
    q.optical = hit.optical;
    q.geom = hit.geom;
    q.viewLocal = float3(dot(woWorld, t), dot(woWorld, b), max(0.0, dot(woWorld, hit.n)));

    // Method 5: pack 16-float features for batch VkNetwork::recordInfer (CoopMat / DP4a benchmarks)
    if (pc.method == 5u) {
        float feats[CYNNL_MAX_HIDDEN];
        if (hit.hit) {
            cybssrdfPackFeatures(q, feats);
        } else {
            [unroll] for (uint i = 0u; i < 16u; ++i) { feats[i] = 0.0; }
        }
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            gOutImage[pixIdx * 16u + i] = feats[i];
        }
        return;
    }

    // Uniform subgroup control flow for inline neural BSSRDF evaluation:
    // Sky-only warps skip the MLP completely via WaveActiveAnyTrue(hit.hit), while silhouette
    // warps execute VK_NV_cooperative_vector uniformly across all lanes.
    CyBssrdfDecodeConstants dc = cybssrdfMakeDecodeConstants(pc.piMin, pc.sigmaMin, pc.deltaMax);
    CyBssrdfDecodedParams dec = (CyBssrdfDecodedParams)0;
    if ((pc.method == 2u || pc.method == 3u) && WaveActiveAnyTrue(hit.hit)) {
        CynnlInlineEvalDesc desc = gDesc[0];
        dec = cybssrdfEvalInline(desc, 0u, pc.net, q, dc);
    }

    if (!hit.hit) {
        float3 bg = evalBackground(rd);
        gOutImage[pixIdx * 3u + 0u] = bg.x;
        gOutImage[pixIdx * 3u + 1u] = bg.y;
        gOutImage[pixIdx * 3u + 2u] = bg.z;
        return;
    }

    if (pc.method == 1u) {
        dec = cybssrdfEvalBurley(q);
    } else if (pc.method == 4u) {
        float raw[CYNNL_MAX_HIDDEN];
        [unroll] for (uint i = 0u; i < 16u; ++i) { raw[i] = gPreEvalOut[pixIdx * 16u + i]; }
        dec = cybssrdfDecodeOutputs(raw, dc);
    }

    float fSpec = cybssrdfFresnelDielectric(max(0.0, dot(hit.n, woWorld)), hit.optical.ior);
    float3 reflDir = normalize(rd - hit.n * (2.0 * dot(rd, hit.n)));
    float3 specRad = evalBackground(reflDir) * fSpec;

    float dRef = cybssrdfReferenceMfp(hit.optical);
    float3 nO = float3(0.0, 0.0, 1.0);
    float3 wo = normalize(float3(q.viewLocal.x, q.viewLocal.y, max(q.viewLocal.z, 1e-4)));
    float3 initDir;
    bool okEntry = cybssrdfRefract(wo, nO, hit.optical.ior, initDir);
    float epsPush = min(1e-4 * dRef, 0.1 * hit.geom.thickness);

    float3 backPos = hit.p - hit.n * min(hit.geom.thickness, 0.25);
    float3 backN = -hit.n;
    if (pc.method != 1u && okEntry) {
        CyBssrdfBoundaryHit bhBack = cybssrdfIntersectInterior(hit.rwGeom, float3(0.0, 0.0, -epsPush), initDir);
        if (bhBack.hit) {
            backPos = hit.p + t * bhBack.position.x + b * bhBack.position.y + hit.n * bhBack.position.z;
            backN = normalize(t * bhBack.outwardNormal.x + b * bhBack.outwardNormal.y + hit.n * bhBack.outwardNormal.z);
        }
    }
    float3 irrBack = evalIrradiance(backPos, backN);

    float3 sssRad = float3(0.0);
    uint spp = max(pc.spp, 1u);
    if (pc.method == 3u) {
        CyBssrdfRealTimeResult rt = cybssrdfEvalRealTime(dec, dRef);
        float3 irrFront = evalIrradiance(hit.p, hit.n);
        sssRad = rt.frontReflectance * irrFront + rt.backlitTransmittance * irrBack;
    } else {
        for (uint s = 0u; s < spp; ++s) {
            CyBssrdfPathTraceSample pts = cybssrdfSamplePathTrace(
                dec, dRef, rngNext(rng), rngNext(rng), rngNext(rng), rngNext(rng));
            float3 frontPos = hit.p + t * pts.tangentOffsetWorld.x + b * pts.tangentOffsetWorld.y;
            float3 frontN = hit.n;
            if (pc.method != 1u) {
                float probeLift = max(dRef, length(pts.tangentOffsetWorld)) * 1.5;
                probeObjectSurface(hit.objId, frontPos + hit.n * probeLift, -hit.n, frontPos, frontN);
            }
            float3 irrFront = evalIrradiance(frontPos, frontN);
            sssRad += pts.frontTransmittance * irrFront + pts.backlitTransmittance * irrBack;
        }
        sssRad /= float(spp);
    }

    float3 total = specRad + sssRad;
    gOutImage[pixIdx * 3u + 0u] = total.x;
    gOutImage[pixIdx * 3u + 1u] = total.y;
    gOutImage[pixIdx * 3u + 2u] = total.z;
}
