import rayxel.common.Bindless;
import rayxel.common.PrimaryRay;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.common.RayXelScene;
import rayxel.material.SlabInterface;
import rayxel.material.OpenPbrBsdf;
import rayxel.material.MaterialSampling;
import rayxel.wavefront.WavefrontCommon;
import rayxel.wavefront.RandomWalk;
import cynrc;
import cynpg_math;
import cynvc_common;
import cyncc;
import cybssrdf;
#ifdef RAYXEL_NEURAL_MATERIALS
import rayxel.material.NeuralMaterial;
#endif

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

// Diffuse and glossy lobes can both contribute to the sampled direction.
// Preserve the per-channel BSDF ratio through all later vertices.
void addEmitter(inout WavefrontPathState st, float3 energy) {
    st.radiance += energy;
    if (st.bounce == 0u) {
        st.primaryEmission += energy;
        return;
    }
    float3 diffuse = energy * st.aovExtra.xyz;
    st.diffRadiance += diffuse;
    st.specRadiance += energy - diffuse;
    if ((st.flags & kNdlTransmitted) != 0u) {
        st.padPath0 += energy.x; st.padPath1 += energy.y; st.padPath2 += energy.z;
    }
    if (st.bounce == 1u) {
        st.directDiffuse += diffuse;
        st.directSpecular += energy - diffuse;
    }
}

// Writes a path back. The guide passes only change at the first vertex, so later ones leave them out:
// neither their load nor their store then reaches the GPU.
void storePath(WavefrontParams* p, uint index, WavefrontPathState st, uint entryBounce) {
    if (entryBounce == 0u) {
        p.pathStates[index] = st;
        return;
    }
    WavefrontPathState* o = &p.pathStates[index];
    o.radiance = st.radiance;
    o.rngState = st.rngState;
    o.throughput = st.throughput;
    o.flags = st.flags;
    o.rayOrigin = st.rayOrigin;
    o.prevBsdfPdf = st.prevBsdfPdf;
    o.rayDir = st.rayDir;
    o.bounce = st.bounce;
    o.diffRadiance = st.diffRadiance;
    o.specRadiance = st.specRadiance;
    o.rayTMin = st.rayTMin;
    if ((st.flags & kNdlTransmitted) != 0u) {
        o.padPath0 = st.padPath0;
        o.padPath1 = st.padPath1;
        o.padPath2 = st.padPath2;
    }
    if (entryBounce == 1u) {
        o.primaryHitDist = st.primaryHitDist;
        o.directDiffuse = st.directDiffuse;
        o.directSpecular = st.directSpecular;
    }
}

// The cached and guided transport keeps many values alive across the whole kernel, also when it is off.
// Images that do not use it run a kernel compiled without it. A macro, because slangc only removes the
// code behind a null pointer that it sees as a constant.
#ifdef RAYXEL_PLAIN_TRANSPORT
#define NEURAL_TRANSPORT(params) nullptr
#else
#define NEURAL_TRANSPORT(params) params.neural
#endif

// Finite lights are found by light sampling and by the BSDF, or by light sampling alone.
bool twoWayLights(WavefrontParams* p) {
    return p.ptReplay == 0ull || (p.flags & 4u) != 0u;
}

// MIS weight of an emitter met by the BSDF sample of the last scattering vertex.
float emitterWeight(WavefrontParams* p, WavefrontPathState st, AreaLightHit light) {
    // CyNCC already holds light -> specular surfaces -> last diffuse vertex.
    WavefrontNeuralParams* np = NEURAL_TRANSPORT(p);
    if (np != nullptr && (np.flags & kNeuralNcc) != 0u && (st.flags & kPathCausticChain) != 0u) return 0.0;
    if ((st.flags & kPathPrevDelta) != 0u) return 1.0;
    // Light sampling ignores the occluders of a light without shadows, so it takes all of it.
    if (!twoWayLights(p) || st.prevBsdfPdf <= 0.0 || !light.shadows) return 0.0;
    return powerHeuristic(st.prevBsdfPdf, light.pdfSolidAngle / float(max(p.lightCount, 1u)));
}

// Same for a sky met by the BSDF sample: light sampling aims at the parts of an HDRI that stand out.
float skyWeight(WavefrontParams* p, WavefrontPathState st, uint depth) {
    if (depth == 0u || (st.flags & kPathPrevDelta) != 0u || st.prevBsdfPdf <= 0.0) return 1.0;
    float pdf = skyPdf(*p.environment, st.rayDir, st.rayOrigin);
    return pdf > 0.0 ? powerHeuristic(st.prevBsdfPdf, pdf) : 1.0;
}

// The radiance found after the last recorded vertex of a training path belongs to that vertex.
bool recordsTail(WavefrontPathState st) {
    return st.trainSlot != kInvalidTrainSlot && st.bounce <= kMaxTrainPathVerts;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontShadeBackground(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint idx = wavefrontQueueIndex(tid);
    if (idx >= p.counters.missCount) {
        return;
    }

    uint pathIdx = p.missQueue[idx];
    WavefrontPathState st = p.pathStates[pathIdx];
    uint entryBounce = st.bounce;
    WavefrontNeuralParams* np = NEURAL_TRANSPORT(p);
    uint depth = pathDepth(st);

    AreaLightHit alh = intersectAreaLights(p.lights, p.areaLightCount, st.rayOrigin, st.rayDir, p.camera.forwardAndFar.w, true, depth > 1u, depth == 0u);
    if (alh.hit) {
        float misW = emitterWeight(p, st, alh);
        float3 contrib = st.throughput * alh.radiance * misW;
        if (st.bounce == 1u) st.primaryHitDist = alh.t;
        addEmitter(st, contrib);
        st.flags &= ~kPathAlive;
        if (recordsTail(st) && np != nullptr && np.trainHistory != nullptr) {
            np.trainHistory[st.trainSlot].tailEnvRadiance = alh.radiance * misW;
        }
        if (st.bounce == 0u) {
            st.aovAlbedo = float4(1.0, 1.0, 1.0, 1.0);
            st.aovNormal = float4(-st.rayDir, alh.t);
            st.aovMotion = float2(0.0);
        }
        storePath(p, pathIdx, st, entryBounce);
        return;
    }

    float3 envRad = evalEnvironment(*p.environment, st.rayDir, depth == 0u, st.rayOrigin) * skyWeight(p, st, depth);
    float3 envContrib = st.throughput * envRad;
    if (st.bounce == 1u) st.primaryHitDist = p.camera.forwardAndFar.w;
    addEmitter(st, envContrib);
    st.flags &= ~kPathAlive;
    if (recordsTail(st) && np != nullptr && np.trainHistory != nullptr) {
        np.trainHistory[st.trainSlot].tailEnvRadiance = envRad;
    }

    if (st.bounce == 0u) {
        st.aovAlbedo = float4(0.0, 0.0, 0.0, 1.0);
        st.aovNormal = float4(0.0, 0.0, 0.0, p.camera.forwardAndFar.w);
        st.aovMotion = float2(0.0);
    }

    storePath(p, pathIdx, st, entryBounce);
}

float2 projectToPrevNdc(GpuCamera cam, float3 posInPrevCamSpace) {
    float3 prevFwd = cam.prevForwardAndTanX.xyz;
    float3 prevUp = cam.prevUpAndTanY.xyz;
    float3 prevRight = normalize(cross(prevFwd, prevUp));
    float z = dot(posInPrevCamSpace, prevFwd);
    if (z <= 1e-4) return float2(8.0); // behind the previous camera: no history, not the screen centre
    float x = dot(posInPrevCamSpace, prevRight) / max(z * cam.prevForwardAndTanX.w, 1e-5);
    float y = dot(posInPrevCamSpace, prevUp) / max(z * cam.prevUpAndTanY.w, 1e-5);
    return float2(x, y);
}

// Hemisphere-folded vMF mixture PDF (mirrors directions below the surface across N, so 100%
// of reflected samples stay on the positive hemisphere with exact solid-angle density).
float foldedGuidePdf(CynpgMixture m, float3 N, float3 wi) {
    if (dot(N, wi) <= 0.0) return 0.0;
    float3 mirrored = wi - 2.0 * dot(wi, N) * N;
    return cynpgEvalVmfMixturePdf(m, wi) + cynpgEvalVmfMixturePdf(m, mirrored);
}

float3 sampleFoldedGuide(CynpgMixture m, float3 N, inout uint rngState, out float pdf) {
    CynpgDirectionSample s = cynpgSampleVmfMixture(m, rngState);
    float3 wi = s.direction;
    if (dot(wi, N) < 0.0) {
        wi = wi - 2.0 * dot(wi, N) * N;
    }
    wi = normalize(wi);
    pdf = foldedGuidePdf(m, N, wi);
    return wi;
}

// Direct light comes from the lamps, then from the table of an HDRI in the kernels compiled for it.
#ifdef RAYXEL_SKY_SAMPLING
static const uint kDirectSources = 2u;
#else
static const uint kDirectSources = 1u;
#endif

// Cheap unoccluded luminance estimate to choose a light. Zero only where the light sends nothing.
float estimateLightUnoccludedWeight(GpuLight l, float3 p, float3 N, bool indirect) {
    uint type = asuint(l.posAndType.w);
    float3 col = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
    float lum = dot(col, float3(0.2126, 0.7152, 0.0722)) * lightFalloff(l, p, indirect);
    if (!(lum > 0.0)) return 0.0;
    if (type == kLightDirectional) {
        // Never zero: the angular radius, a normal map or a rough transmission can still reach it.
        float cosTheta = max(dot(N, normalize(-l.dirAndRadius.xyz)), 0.05);
        return lum * cosTheta;
    }
    float3 toL = l.posAndType.xyz - p;
    float dist2 = max(dot(toL, toL), 1e-3);
    float3 wi = toL * rsqrt(dist2);
    float cosTheta = max(dot(N, wi), 0.05);
    if (type == kLightAreaRect) {
        float3 ln = normalize(l.dirAndRadius.xyz);
        float cosL = dot(ln, -wi);
        if (l.extra.z > 0.5) cosL = abs(cosL);
        if (cosL <= 0.0) return 0.0;
        float area = max(l.tangentAndWidth.w * l.bitangentAndHeight.w, 1e-4);
        // Seen from close by, the centre says little about the rest of the rectangle.
        return lum * area * max(cosL, 0.05) * cosTheta / max(dist2, 0.25 * area);
    }
    if (type == kLightSpot) lum *= smoothstep(l.extra.y, l.extra.x, dot(normalize(l.dirAndRadius.xyz), -wi));
    return lum * cosTheta / dist2;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWavefrontShadeSurface(uint3 tid : SV_DispatchThreadID) {
    WavefrontParams* p = pc.params;
    uint idx = wavefrontQueueIndex(tid);
    if (idx >= p.counters.surfaceHitCount) {
        return;
    }

    WavefrontHit hit = p.hitQueue[idx];
    uint pathIdx = hit.pathIndex;
    WavefrontPathState st = p.pathStates[pathIdx];
    uint entryBounce = st.bounce;
    WavefrontNeuralParams* np = NEURAL_TRANSPORT(p);
    uint depth = pathDepth(st);

    AreaLightHit alh = intersectAreaLights(p.lights, p.areaLightCount, st.rayOrigin, st.rayDir, hit.tHit, true, depth > 1u, depth == 0u);
    if (alh.hit) {
        float misW = emitterWeight(p, st, alh);
        float3 contrib = st.throughput * alh.radiance * misW;
        if (st.bounce == 1u) st.primaryHitDist = alh.t;
        addEmitter(st, contrib);
        st.flags &= ~kPathAlive;
        if (recordsTail(st) && np != nullptr && np.trainHistory != nullptr) {
            np.trainHistory[st.trainSlot].tailEnvRadiance = alh.radiance * misW;
        }
        if (st.bounce == 0u) {
            st.aovAlbedo = float4(1.0, 1.0, 1.0, 1.0);
            st.aovNormal = float4(-st.rayDir, alh.t);
            st.aovMotion = float2(0.0);
        }
        storePath(p, pathIdx, st, entryBounce);
        return;
    }

    RngState rng;
    rng.state = st.rngState;

    GpuInstance inst = p.instances[hit.instanceIndex];
    GpuMesh mesh = p.meshes[inst.meshIndex];
    uint i0 = mesh.indices[hit.primitiveIndex * 3u + 0u];
    uint i1 = mesh.indices[hit.primitiveIndex * 3u + 1u];
    uint i2 = mesh.indices[hit.primitiveIndex * 3u + 2u];

    GpuVertex v0 = mesh.vertices[i0];
    GpuVertex v1 = mesh.vertices[i1];
    GpuVertex v2 = mesh.vertices[i2];

    float3 bary = float3(1.0 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    float3 pLocal = v0.position * bary.x + v1.position * bary.y + v2.position * bary.z;
    float3 nLocal = v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z;
    float4 tLocal = v0.tangent * bary.x + v1.tangent * bary.y + v2.tangent * bary.z;
    float2 uv = float2(v0.u, v0.v) * bary.x + float2(v1.u, v1.v) * bary.y + float2(v2.u, v2.v) * bary.z;

    float3 posCamRel = cameraPoint(inst.modelMatrix, pLocal, p.camera.originAndNear.xyz);
    float3 posWorld = (np != nullptr) ? (posCamRel + np.cameraWorld) : posCamRel;

    // Edges in object space: subtracting positions relative to a distant camera loses the small ones.
    float3 e1 = v1.position - v0.position, e2 = v2.position - v0.position;
    float3 geomN = transformNormalInvTranspose(inst.invModelMatrix, cross(e1, e2));
    e1 = mulMat4Dir(inst.modelMatrix, e1);
    e2 = mulMat4Dir(inst.modelMatrix, e2);
    if (dot(geomN, -st.rayDir) < 0.0) {
        geomN = -geomN;
    }

    float3 dpdu, dpdv;
    bool uvValid = computeTriangleUvDerivatives(v0.position, v1.position, v2.position,
                                                float2(v0.u, v0.v), float2(v1.u, v1.v),
                                                float2(v2.u, v2.v), dpdu, dpdv);
    float3 N, T, B;
    bool hasTangent = (abs(tLocal.w) > 0.5) && (dot(tLocal.xyz, tLocal.xyz) > 1e-6);
    buildWorldShadingFrame(inst.modelMatrix, inst.invModelMatrix, nLocal, tLocal.xyz,
                           hasTangent, dpdu, dpdv, uvValid, N, T, B);

    bool frontFace = (hit.frontFace != 0u);
    bool probeBack = p.ndlRays != 0u && pathIdx >= p.ndlCount && dot(N, st.rayDir) > 0;
    if (dot(N, geomN) < 0.0) {
        flipShadingFrame(N, T, B);
    }

    uint matIdx = (mesh.triMaterials != nullptr) ? mesh.triMaterials[hit.primitiveIndex] : inst.materialIndex;
    GpuMaterial rawMat = p.materials[matIdx];
    float3 wo = -st.rayDir;

    float mip = st.bounce == 0u ? terrainMip(rawMat, *p.camera, p.height, posCamRel,
                                               e1, e2, v0,v1,v2) : 0.0;
    ResolvedSurfaceMaterial surf = resolveMaterialTextures(rawMat, uv, N, T, B, mip);
    N = surf.normal;
    T = surf.tangent;
    B = surf.bitangent;
    ensureShadingFrameFacesView(wo, N, T, B);

    OpenPbrSlab slab;
    slab.mat = surf.mat;
#ifdef RAYXEL_NEURAL_MATERIALS
    // The scene has CyNM materials. This hit may use one or plain OpenPBR.
    NeuralSurface neuralSurf = makeNeuralSurface(p.neuralMaterials, rawMat.surfaceFlags);
    if (neuralSurf.material != nullptr) {
        float tiling = neuralSurf.material.tiling;
        neuralSurf.uv = uv * tiling;
        neuralSurf.lod = neuralMaterialLod(*p.camera, p.height, hit.tHit, abs(dot(geomN, wo)),
                                           (st.flags & kPathPrevDelta) != 0u, e1, e2,
                                           float2(v0.u, v0.v), float2(v1.u, v1.v), float2(v2.u, v2.v), tiling);
    }
#define EVAL_BSDF(wiDir) (neuralSurf.material != nullptr ? neuralSurf.eval(wo, wiDir, N, T, B) \
                                                         : slab.evalWithSide(wo, wiDir, N, T, B, frontFace))
#define SAMPLE_BSDF(u2, uLobe) (neuralSurf.material != nullptr ? neuralSurf.sample(wo, N, T, B, u2, uLobe) \
                                                               : slab.sampleWithSplit(wo, N, T, B, u2, uLobe, frontFace, split))
#else
#define EVAL_BSDF(wiDir) slab.evalWithSide(wo, wiDir, N, T, B, frontFace)
#define SAMPLE_BSDF(u2, uLobe) slab.sampleWithSplit(wo, N, T, B, u2, uLobe, frontFace, split)
#endif

    float3 baseCol = clamp(surf.mat.baseColorWeight.rgb * surf.mat.baseColorWeight.w, float3(0.0), float3(1.0));
    float metallic = clamp(surf.mat.baseParams.x, 0.0, 1.0);
    float roughness = clamp(surf.mat.baseParams.y, 0.0, 1.0);
    float transW = clamp(surf.mat.diffuseAndSubsurface.y, 0.0, 1.0);
    float coatW = clamp(surf.mat.thinFilmParams.z, 0.0, 1.0);
    float3 diffuseAlbedo = baseCol * (1.0 - metallic) * (1.0 - transW);
    float3 specularAlbedo = max(lerp(float3(0.04), baseCol, metallic), float3(0.04) * coatW + transW * baseCol);
#ifdef RAYXEL_NEURAL_MATERIALS
    // Give the denoisers the pattern the network draws, not its average colour.
    if (neuralSurf.material != nullptr && st.bounce == 0u) {
        baseCol = neuralSurf.albedo(wo, N, T, B);
        float diffuseShare = neuralSurf.material.net.guide.x;
        diffuseAlbedo = baseCol * diffuseShare;
        specularAlbedo = baseCol * (1.0 - diffuseShare);
        metallic = 0.0;
    }
#endif
    // A segment ending at the inner side of a closed transmissive surface
    // has traversed that medium. Apply extinction before any light is added.
    float3 arriving = st.throughput;
    if (!frontFace && transW > 0.0) {
        st.throughput *= exp(-computeBeerLambertSigmaA(surf.mat) * (hit.tHit - st.rayTMin));
    }
    float3 em = slab.emission();

    if (st.bounce == 1u) {
        st.primaryHitDist = hit.tHit;
    }

    // Primary AOVs & GpuPrimarySurface G-Buffer (bounce 0)
    if (st.bounce == 0u) {
        st.aovAlbedo = float4(baseCol, roughness);
        st.aovNormal = float4(N, hit.tHit);
        st.aovExtra = float4(0.0, 0.0, 0.0, asfloat(inst.objectId));

        GpuCamera cam = *p.camera;
        // Project the same hit at both times. Subpixel jitter is not motion.
        float z = max(dot(posCamRel, cam.forwardAndFar.xyz), 1e-5);
        float2 curUv = 0.5 + float2(dot(posCamRel, cam.rightAndTanHalfX.xyz) / cam.rightAndTanHalfX.w,
                                    -dot(posCamRel, cam.upAndTanHalfY.xyz) / cam.upAndTanHalfY.w) * (0.5 / z);
        float3 prevPosInPrevCam = cameraPoint(inst.prevModelMatrix, pLocal, cam.prevOrigin.xyz);
        float2 prevNdc = projectToPrevNdc(cam, prevPosInPrevCam);
        float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
        st.aovMotion = p.hasMotion != 0u ? prevUv - curUv : float2(0.0);

        float sssWeight0 = clamp(surf.mat.diffuseAndSubsurface.z, 0.0, 1.0);
        uint matClass = (metallic > 0.5) ? 1u : ((sssWeight0 > 0.1) ? 2u : 0u);
        st.primaryFlags = matClass | (probeBack ? kNdlBackface : 0u);

        if (p.ndlCount == 0u && p.primarySurfaces != nullptr && (p.ptReplay == 0ull || p.sampleIndex == 0u)) {
            GpuPrimarySurface ps;
            ps.posAndDepth = float4(posCamRel, hit.tHit);
            ps.normalAndMatId = float4(N, asfloat(matIdx));
            ps.diffAlbedoAndRough = float4(diffuseAlbedo, roughness);
            ps.specAlbedoAndMeta = float4(specularAlbedo, metallic);
            ps.emissionAndObjId = float4(em, asfloat(inst.objectId));
            uint psFlags = (frontFace ? 1u : 0u) | ((matClass & 0xFu) << 1u);
            ps.geomNormalAndFlags = float4(geomN, asfloat(psFlags));
            p.primarySurfaces[pathIdx] = ps;
        }
    }

    // Emissive mesh contribution
    if (any(em > float3(0.0))) {
        addEmitter(st, st.throughput * em);
    }

    // -------------------------------------------------------------------------
    // CyNCC Mode 1 Wavefront Caustic Cache Query (on first diffuse receiver E S* D)
    // -------------------------------------------------------------------------
    // A sheet that light crosses without bending is neither a caster nor a receiver.
    bool sheet = (surf.mat.surfaceFlags & 8u) != 0u && transW > 0.0;
    bool isSpecularCaster = !sheet && ((transW > 0.3) || (metallic > 0.8 && roughness < 0.06));
    bool isDiffuseReceiver = (!isSpecularCaster) && (roughness >= 0.25) && any(diffuseAlbedo > float3(1e-4));
    if (np != nullptr && ((np.flags & kNeuralNcc) != 0u) && np.cynccData != 0ull && !sheet) {
        // The cache covers the specular chain that starts at the vertex it was queried for. Any other
        // surface that is not a caster ends that chain.
        if (!isSpecularCaster) st.flags &= ~(kPathNccCovered | kPathCausticChain);
        if (isDiffuseReceiver) {
            if ((st.flags & kPathSawDiffuse) == 0u) {
                NccDeviceData nccData = cynccLoadDeviceData(np.cynccData);
                if (cynccIsInsideAabb(posWorld, nccData.space)) {
                    if (nccData.queries != 0ull && nccData.queryCount != 0ull) {
                        uint qSlot = 0u;
                        InterlockedAdd(((uint*)nccData.queryCount)[0], 1u, qSlot);
                        if (qSlot < nccData.maxQueries) {
                            NccQuery cq;
                            cq.worldPos = posWorld;
                            cq.pixelIndex = pathIdx;
                            cq.surfaceNormal = N;
                            cq.flags = CYNCC_QUERY_FLAG_VALID;
                            cq.diffuseAlbedo = diffuseAlbedo;
                            cq.pad0 = 0.0;
                            cq.throughput = st.throughput;
                            cq.pad1 = 0.0;
                            ((NccQuery*)nccData.queries)[qSlot] = cq;
                            st.flags |= kPathNccCovered;
                        }
                    }
                    // Explicit negative samples on diffuse hits keep background sharp (zero fog)
                    if (((np.flags & kNeuralNccTrain) != 0u) && nccData.negatives != 0ull && nccData.negativeCount != 0ull) {
                        uint nh = pcgHash(pathIdx ^ (np.frameSeed * 7919u) ^ (st.bounce * 313u));
                        if ((nh & 7u) == 0u) {
                            uint nSlot = 0u;
                            InterlockedAdd(((uint*)nccData.negativeCount)[0], 1u, nSlot);
                            if (nSlot < nccData.maxNegatives) {
                                NccNegativeSample ns;
                                ns.worldPos = posWorld;
                                ns.flags = 1u;
                                ns.surfaceNormal = N;
                                ns.pad0 = 0.0;
                                ((NccNegativeSample*)nccData.negatives)[nSlot] = ns;
                            }
                        }
                    }
                }
                st.flags |= kPathSawDiffuse;
            }
        } else if (isSpecularCaster && ((st.flags & kPathNccCovered) != 0u)) {
            st.flags |= kPathCausticChain;
        }
    }
    // Light sampled at a caster of that chain is the same path as a photon of the cache.
    bool cachedCaustic = isSpecularCaster && (st.flags & kPathCausticChain) != 0u;

    // -------------------------------------------------------------------------
    // CyBSSRDF Neural Shape-Adaptive Subsurface Scattering (1 MLP + 1 probe)
    // -------------------------------------------------------------------------
    float sssW = clamp(surf.mat.diffuseAndSubsurface.z, 0.0, 1.0);
    if ((p.flags & 2u) != 0u && permitsWalk(surf.mat, frontFace)) {
        if (!scatterSubsurface(p.tlasIndex, p.camera.originAndNear.xyz, p.instances, p.meshes, hit.instanceIndex,
                               slab, rng, st.throughput, posCamRel, geomN, N, wo, T, B)) {
            st.flags &= ~kPathAlive;
            storePath(p, pathIdx, st, entryBounce);
            return;
        }
        posWorld = (np != nullptr) ? posCamRel + np.cameraWorld : posCamRel;
    } else if (sssW > 0.01 && np != nullptr && ((np.flags & kNeuralBssrdf) != 0u) && transW < 0.5 && metallic < 0.01) {
        float sssRadius = max(surf.mat.diffuseAndSubsurface.w, 0.002);
        float3 mfp = max(surf.mat.absorptionAndThinFilm.rgb, float3(0.05)) * sssRadius;
        float maxProbeDist = max(sssRadius * 20.0, 0.4);

        // 1 geometric probe inward along -N to measure exact local thickness & backface exit
        RaytracingAccelerationStructure tlas =
            gAccelerationStructures[NonUniformResourceIndex(p.tlasIndex)];
        RayDesc probeRay;
        probeRay.Origin = offsetRayOrigin(posCamRel, geomN, -1.0);
        probeRay.Direction = -N;
        probeRay.TMin = 1e-4;
        probeRay.TMax = maxProbeDist;

        RayQuery<RAY_FLAG_NONE> pq;
        pq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(probeRay, p.camera.originAndNear.xyz));
        while (pq.Proceed()) {
            if (pq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                pq.CommitNonOpaqueTriangleHit();
            }
        }
        bool hasBackHit = (pq.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
        float localThickness = hasBackHit ? pq.CommittedRayT() : maxProbeDist;

        CyBssrdfSurfaceQuery bq;
        bq.optical.diffuseAlbedo = clamp(baseCol, float3(0.01), float3(0.99));
        bq.optical.anisotropy = 0.6;
        bq.optical.meanFreePath = mfp;
        bq.optical.ior = max(surf.mat.baseParams.z, 1.1);
        bq.geom.kappa1 = 0.0;
        bq.geom.kappa2 = 0.0;
        bq.geom.thickness = localThickness;
        bq.geom.thicknessAvg = localThickness;
        bq.viewLocal = float3(dot(wo, T), dot(wo, B), max(dot(wo, N), 0.05));

        CyBssrdfDecodedParams decoded;
        if (((np.flags & kNeuralBssrdfBurley) == 0u) && np.bssrdfData != 0ull) {
            RayXelBssrdfDeviceData bd = *((RayXelBssrdfDeviceData*)np.bssrdfData);
            CyBssrdfDecodeConstants dc;
            dc.piMin = bd.piMin;
            dc.sigmaMin = bd.sigmaMin;
            dc.deltaMax = bd.deltaMax;
            dc.energyCap = bd.energyCap;
            decoded = cybssrdfEvalInline(bd.desc, 0u, bd.net, bq, dc);
        } else {
            decoded = cybssrdfEvalBurley(bq);
        }

        // Choose between the surface lobes and the light that enters the base, as the random walk does.
        // Neither side keeps the diffuse approximation of subsurface scattering.
        float3 entry = slab.baseEntry(saturate(dot(N, wo))) * sssW;
        float entryProb = clamp(max(entry.x, max(entry.y, entry.z)), 0.01, 0.9);
        surf.mat.diffuseAndSubsurface.z = 0.0;
        if (rng.nextFloat() >= entryProb) {
            st.throughput /= 1.0 - entryProb;
            surf.mat.baseColorWeight.w *= 1.0 - sssW;
            slab.mat = surf.mat;
        } else {
            st.throughput *= entry / entryProb;
            float refMfp = cybssrdfReferenceMfp(bq.optical);
            CyBssrdfPathTraceSample sss = cybssrdfSamplePathTrace(
                decoded, refMfp, rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat());
            if (sss.sampleBacklit && hasBackHit) {
                // Backlit translucency: jump to opposite exit face so NEE & bounce gather back-light!
                float3 exitPos = probeRay.Origin + probeRay.Direction * localThickness;
                posCamRel = exitPos;
                posWorld = posCamRel + np.cameraWorld;
                flipShadingFrame(N, T, B);
                geomN = -geomN;
                wo = N;
                float3 transWeight = sss.backlitTransmittance / max(sss.backlitSelectProb, 0.05);
                st.throughput *= min(transWeight, float3(4.0));
                // Replace slab with matte exiting diffuse lobe (energy already carried in throughput)
                surf.mat.baseColorWeight = float4(1.0, 1.0, 1.0, 1.0);
                surf.mat.baseParams.x = 0.0;
                surf.mat.baseParams.y = 0.9;
                surf.mat.specularColorWeight.w = 0.0;
                surf.mat.thinFilmParams.z = 0.0;
                surf.mat.fuzzColorWeight.w = 0.0;
                slab.mat = surf.mat;
            } else {
                // Front-side lateral diffusion: offset entry point along tangent plane and project onto surface
                float3 shifted = posCamRel + T * sss.tangentOffsetWorld.x + B * sss.tangentOffsetWorld.y;
                RayDesc projRay;
                projRay.Origin = shifted + N * (refMfp * 2.0);
                projRay.Direction = -N;
                projRay.TMin = 1e-4;
                projRay.TMax = refMfp * 4.0;
                RayQuery<RAY_FLAG_NONE> jq;
                jq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, tlasRay(projRay, p.camera.originAndNear.xyz));
                while (jq.Proceed()) {
                    if (jq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) jq.CommitNonOpaqueTriangleHit();
                }
                if (jq.CommittedStatus() == COMMITTED_TRIANGLE_HIT && jq.CommittedInstanceID() == hit.instanceIndex) {
                    posCamRel = projRay.Origin + projRay.Direction * jq.CommittedRayT();
                    posWorld = posCamRel + np.cameraWorld;
                }
                float3 frontWeight = sss.frontTransmittance / max(1.0 - sss.backlitSelectProb, 0.05);
                st.throughput *= min(frontWeight, float3(4.0));
                surf.mat.baseColorWeight = float4(1.0, 1.0, 1.0, 1.0);
                surf.mat.baseParams.x = 0.0;
                surf.mat.baseParams.y = 0.9;
                surf.mat.specularColorWeight.w = 0.0;
                surf.mat.thinFilmParams.z = 0.0;
                surf.mat.fuzzColorWeight.w = 0.0;
                slab.mat = surf.mat;
            }
        }
    }

    // -------------------------------------------------------------------------
    // CyNRC Mode 1 Wavefront Termination:
    // Non-training, non-delta paths at bounce >= nrcCacheBounce queue an NrcQuery
    // to be evaluated in batch on CyNNL's CoopVec/CoopMat path and terminate here!
    // -------------------------------------------------------------------------
    bool isSmoothTransmissive = transW > 0.5 && (roughness < 0.08 || sheet);
    if (np != nullptr && ((np.flags & kNeuralNrc) != 0u) && np.cynrcData != 0ull &&
        st.trainSlot == kInvalidTrainSlot && depth >= np.nrcCacheBounce && !isSmoothTransmissive) {
        NrcDeviceData d = cynrcLoadDeviceData(np.cynrcData);
        if (d.queries != 0ull && d.queryCount != 0ull) {
            uint qSlot = 0u;
            InterlockedAdd(((uint*)d.queryCount)[0], 1u, qSlot);
            if (qSlot < d.maxQueries) {
                NrcQuery nq;
                nq.position = posWorld;
                nq.roughness = roughness;
                nq.viewDir = wo;
                nq.pixelIndex = pathIdx;
                nq.normal = N;
                nq.flags = CYNRC_QUERY_FLAG_VALID;
                nq.diffuseAlbedo = diffuseAlbedo;
                nq.pad0 = 0.0;
                nq.specularAlbedo = specularAlbedo;
                nq.pad1 = 0.0;
                nq.throughput = st.throughput;
                nq.pad2 = 0.0;
                ((NrcQuery*)d.queries)[qSlot] = nq;
                st.flags &= ~kPathAlive;
                st.rngState = rng.state;
                storePath(p, pathIdx, st, entryBounce);
                return;
            }
        }
        // The queue is full: this path goes on without the cache.
    }

    // Initialize training vertex slot if this is a training path
    uint trainVertIdx = st.bounce;
    bool recordTrainVert = (st.trainSlot != kInvalidTrainSlot) && (trainVertIdx < kMaxTrainPathVerts) &&
                           (np != nullptr) && (np.trainHistory != nullptr);
    // Absorption and subsurface transport since the previous vertex are part of what it receives.
    if (st.trainSlot != kInvalidTrainSlot && trainVertIdx > 0u && trainVertIdx <= kMaxTrainPathVerts &&
        np != nullptr && np.trainHistory != nullptr) {
        np.trainHistory[st.trainSlot].vertices[trainVertIdx - 1u].bounceThroughput *=
            st.throughput / max(arriving, float3(1e-20));
    }
    if (recordTrainVert) {
        WavefrontTrainVertex tv;
        tv.posWorld = posWorld;
        tv.roughness = roughness;
        tv.wo = wo;
        tv.flags = kTrainVertValid;
        tv.normal = N;
        tv.wiPdf = 0.0;
        tv.diffuseAlbedo = diffuseAlbedo;
        tv.emissionR = em.r;
        tv.specularAlbedo = specularAlbedo;
        tv.emissionG = em.g;
        tv.directRadiance = float3(0.0);
        tv.emissionB = em.b;
        tv.bounceThroughput = float3(0.0);
        tv.pad3 = 0.0;
        tv.wi = float3(0.0);
        tv.pad4 = 0.0;
        np.trainHistory[st.trainSlot].vertices[trainVertIdx] = tv;
        np.trainHistory[st.trainSlot].vertexCount = trainVertIdx + 1u;
    }

    // -------------------------------------------------------------------------
    bool useNpg = (np != nullptr) && ((np.flags & kNeuralNpg) != 0u) && (np.npgLobes != nullptr) &&
                  (roughness >= np.npgMinRoughness) && (transW < 0.5) && (np.npgGuideFraction > 0.0);

    CynpgMixture mix = {};
    float alpha = 0.0;
    if (useNpg) {
        alpha = clamp(np.npgGuideFraction, 0.1, 0.85);
        mix.count = min(np.npgLobeCount, CYNPG_MAX_LOBES);
        uint lobeBase = idx * np.npgLobeCount;
        for (uint k = 0u; k < mix.count; ++k) {
            mix.lobes[k] = np.npgLobes[lobeBase + k];
        }
    }

    bool twoWay = twoWayLights(p);
    // Next Event Estimation (unbiased RIS over the lights, guided by CyNVC when it is on, + MIS).
    // An HDRI that has bright parts then gets a sample and a shadow ray of its own.
    // -------------------------------------------------------------------------
    uint shadowSlot = 0u, firstMeta = 0u;
    bool shadowed = false;
    for (uint source = 0u; source < kDirectSources; ++source) {
        LightSample ls = {};
        float selectionWeight = 1.0; // 1 / P(pick light)
        float misPdf = 0.0;          // of this sample, for a direction the BSDF continuation can also draw
        uint rayMeta = trainVertIdx & 0xFFu;
        if (source == 0u) {
            if (p.lightCount == 0u || cachedCaustic) continue;
            uint chosenLight = 0u;
            selectionWeight = float(p.lightCount);
            // The MIS heuristics use this fixed density on both sides: the RIS weight corrects the choice
            // and the MIS weights still sum to one.
            float lightPickPdf = 1.0 / float(p.lightCount);

            bool useNvc = (np != nullptr) && ((np.flags & kNeuralNvc) != 0u) &&
                          (np.nvcVisOut != nullptr);
            if (p.lightCount > 1u) {
                uint clusterCount = useNvc ? max(np.nvcClusterCount, 1u) : 1u;
                uint visBase = idx * clusterCount;
                uint candCount = min(p.lightCount, 8u);
                CynvcReservoir r = cynvcEmptyReservoir();
                float propPdf = 1.0 / float(p.lightCount);
                for (uint c = 0u; c < candCount; ++c) {
                    uint lIdx = (candCount == p.lightCount)
                        ? c
                        : min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
                    float pGuided = estimateLightUnoccludedWeight(p.lights[lIdx], posCamRel, N, depth > 0u);
                    if (useNvc)
                        pGuided = cynvcGuidedTargetPdf(pGuided, np.nvcVisOut[visBase + (lIdx % clusterCount)], np.nvcMinVisibility);
                    cynvcWeightedReservoirUpdate(r, lIdx, pGuided, propPdf, rng.nextFloat());
                }
                if (r.weightSum > 0.0 && r.selectedTargetPdf > 0.0) {
                    chosenLight = r.lightIndex;
                    // Unbiased RIS weight: W = weightSum / (M * p_target(chosen))
                    selectionWeight = r.weightSum / max(float(r.candidateCount) * r.selectedTargetPdf, 1e-8);
                } else {
                    chosenLight = min(uint(rng.nextFloat() * float(p.lightCount)), p.lightCount - 1u);
                }
            }

            GpuLight light = p.lights[chosenLight];
            // sampleLight divides by 1/lightCount internally; rescale to our actual selectionWeight
            ls = sampleLight(light, posCamRel, rng.nextFloat2(), 1u, true, depth > 0u);
            uint lType = asuint(light.posAndType.w);
            if (ls.valid && lType == kLightDirectional)
                ls.radiance *= cloudTransmission(*p.environment, posCamRel, ls.wi);
            // Only apply MIS when a BSDF continuation can actually reach the emitter.
            if (twoWay && (lType == kLightAreaRect || isSphereLight(light)) && castsShadow(light) &&
                depth + 1u < p.maxBounces)
                misPdf = ls.pdf * lightPickPdf;
            uint clusterId = (np != nullptr && np.nvcClusterCount > 0u) ? (chosenLight % np.nvcClusterCount) : 0u;
            bool recordNvc = (np != nullptr) && ((np.flags & kNeuralNvcTrain) != 0u);
            rayMeta |= ((clusterId & 0xFFu) << 8u) | (recordNvc ? (1u << 16u) : 0u);
            if (!castsShadow(light)) rayMeta |= 1u << 18u;
        }
#ifdef RAYXEL_SKY_SAMPLING
        else {
            // The sky lights the vertices that a continuation can leave towards it, with or without this sample.
            if (depth + 1u >= p.maxBounces) continue;
            ls = sampleSky(*p.environment, posCamRel, rng.nextFloat2(), rng.nextFloat2(), p.camera.forwardAndFar.w);
            // A lamp in front of the sky hides it from the continuation as well.
            if (ls.valid && intersectAreaLights(p.lights, p.areaLightCount, posCamRel, ls.wi, ls.dist, true).hit)
                ls.valid = false;
            misPdf = ls.pdf;
            rayMeta |= 1u << 19u;
        }
#endif
        if (!ls.valid) continue;
        float NdotL = dot(N, ls.wi);
        bool transmit = (NdotL < 0.0);
        if (!(NdotL > 1e-5 || (transmit && transW > 1e-4))) continue;
        BsdfEval ev = EVAL_BSDF(ls.wi);
        if (!any(ev.f > float3(0.0))) continue;
        float misWeight = 1.0;
        if (misPdf > 0.0 && ev.pdf > 1e-7) {
            float continuationPdf = ev.pdf;
            if (useNpg) {
                float guided = transmit ? 0.0 : foldedGuidePdf(mix, N, ls.wi);
                continuationPdf = lerp(ev.pdf, guided, alpha);
            }
            misWeight = powerHeuristic(misPdf, continuationPdf);
        }
        float3 localDirect = ev.f * abs(NdotL) * (ls.radiance * selectionWeight) * misWeight;
        float3 localDiffDirect = ev.fDiffuse * abs(NdotL) * (ls.radiance * selectionWeight) * misWeight;
        float3 contrib = st.throughput * localDirect;
        float3 diffContrib = (st.bounce == 0u)
            ? (st.throughput * localDiffDirect)
            : contrib * st.aovExtra.xyz;
        if (!all(isfinite(contrib)) || max(contrib.x, max(contrib.y, contrib.z)) <= 1e-7) continue;
        WavefrontShadowRay sr;
        sr.origin = offsetRayOrigin(posCamRel, geomN, transmit ? -1.0 : 1.0);
        sr.tMax = ls.dist;
        sr.dir = ls.wi;
        sr.pathIndex = pathIdx;
        sr.radiance = contrib;
        sr.trainSlot = recordTrainVert ? st.trainSlot : kInvalidTrainSlot;
        sr.localDirect = localDirect;
        sr.meta = rayMeta;
        // Snapshot the lobe at the originating vertex. The BSDF sample below
        // can advance the path before shadow visibility is evaluated.
        if ((p.flags & kNdlQuality) != 0u &&
            (st.bounce == 0u ? transmit : (st.flags & kNdlTransmitted) != 0u))
            sr.meta |= 1u << 17u;
        sr.worldPos = posWorld;
        sr.pad0 = 0.0;
        sr.diffuseRadiance = clamp(diffContrib, float3(0.0), contrib);
        sr.pad1 = 0.0;
        if (!shadowed) {
            InterlockedAdd(p.counters.shadowRayCount, 1u, shadowSlot);
            p.shadowQueue[shadowSlot] = sr;
            firstMeta = sr.meta;
            shadowed = true;
        } else {
            // Both rays add to the same path: one thread of the shadow pass must take the two.
            p.skyShadowQueue[shadowSlot] = sr;
            p.shadowQueue[shadowSlot].meta = firstMeta | (1u << 20u);
        }
    }

    // -------------------------------------------------------------------------
    // Continuation Bounce Sampling (OpenPBR BSDF or CyNPG vMF Defensive MIS)
    // -------------------------------------------------------------------------
    // The last vertex still lets the light through a sheet.
    bool lastBounce = depth + 1u >= p.maxBounces;
    if (lastBounce && !sheet) {
        st.flags &= ~kPathAlive;
        st.rngState = rng.state;
        storePath(p, pathIdx, st, entryBounce);
        return;
    }

    BsdfSample bs = makeInvalidBsdfSample(N);
    float3 split = float3(0.0); // diffuse share of the sampled direction
    if (useNpg) {
        bool fromGuide = (rng.nextFloat() < alpha);
        if (fromGuide) {
            float gPdf = 0.0;
            float3 wi = sampleFoldedGuide(mix, N, rng.state, gPdf);
            float NdotL = dot(N, wi);
            if (NdotL > 1e-5 && gPdf > 1e-7) {
                BsdfEval ev = EVAL_BSDF(wi);
                float mixPdf = alpha * gPdf + (1.0 - alpha) * ev.pdf;
                if (mixPdf > 1e-7 && any(ev.f > float3(0.0))) {
                    split = saturate(ev.fDiffuse / max(ev.f, float3(1e-8)));
                    bs.wi = wi;
                    bs.pdf = mixPdf;
                    bs.weight = ev.f * NdotL / mixPdf;
                    bs.isTransmission = false;
                    bs.isDelta = false;
                }
            }
        } else {
            float2 uBsdf = rng.nextFloat2();
            float uLobe = rng.nextFloat();
            bs = SAMPLE_BSDF(uBsdf, uLobe);
            if (bs.pdf > 1e-7) {
                if (bs.isDelta) {
                    bs.weight /= max(1.0 - alpha, 1e-5);
                    bs.pdf *= (1.0 - alpha);
                } else {
                    float gPdf = bs.isTransmission ? 0.0 : foldedGuidePdf(mix, N, bs.wi);
                    float mixPdf = alpha * gPdf + (1.0 - alpha) * bs.pdf;
                    bs.weight *= (bs.pdf / max(mixPdf, 1e-7));
                    bs.pdf = mixPdf;
                }
            }
        }
    } else {
        float2 uBsdf = rng.nextFloat2();
        float uLobe = rng.nextFloat();
        bs = SAMPLE_BSDF(uBsdf, uLobe);
    }

    bool straight = sheet && bs.isTransmission;
    if (bs.pdf <= 1e-7 || !all(isfinite(bs.weight)) || (lastBounce && !straight) ||
        max(bs.weight.x, max(bs.weight.y, bs.weight.z)) <= 1e-7) {
        st.flags &= ~kPathAlive;
        st.rngState = rng.state;
        storePath(p, pathIdx, st, entryBounce);
        return;
    }

    float3 bounceWeight = bs.weight;
    float3 nextThroughput = st.throughput * bounceWeight;

    // Unbiased Russian Roulette starting at bounce 2
    if (depth >= 2u) {
        float surv = clamp(max(nextThroughput.x, max(nextThroughput.y, nextThroughput.z)), 0.05, 0.95);
        if (rng.nextFloat() > surv) {
            st.flags &= ~kPathAlive;
            st.rngState = rng.state;
            storePath(p, pathIdx, st, entryBounce);
            return;
        }
        bounceWeight /= surv;
        nextThroughput /= surv;
    }

    float3 nextDir = normalize(bs.wi);

    if (st.bounce == 0u) {
        if (bs.isTransmission && (p.flags & kNdlQuality) != 0u) st.flags |= kNdlTransmitted;
        if (!bs.isDelta && !bs.isTransmission) {
#ifdef RAYXEL_NEURAL_MATERIALS
            if (neuralSurf.material != nullptr) {
                st.aovExtra.xyz = float3(neuralSurf.diffuseShare(wo, nextDir, N, T, B));
            } else
#endif
            {
                st.aovExtra.xyz = split;
            }
        }
    }

    if (recordTrainVert) {
        uint vFlags = kTrainVertValid | kTrainVertHasNext | (bs.isDelta ? kTrainVertDelta : 0u);
        np.trainHistory[st.trainSlot].vertices[trainVertIdx].flags = vFlags;
        np.trainHistory[st.trainSlot].vertices[trainVertIdx].wi = nextDir;
        np.trainHistory[st.trainSlot].vertices[trainVertIdx].wiPdf = bs.pdf;
        np.trainHistory[st.trainSlot].vertices[trainVertIdx].bounceThroughput = bounceWeight;
    }

    st.throughput = nextThroughput;
    st.bounce += 1u;
    if (straight) {
        // Same ray, further on: origin, densities and flags stay those of the last scattering vertex.
        st.flags += 1u << kPathStraightShift;
        st.rayTMin = hit.tHit + max(1e-4, 1e-6 * hit.tHit);
    } else {
        if (sheet) st.flags &= ~(kPathNccCovered | kPathCausticChain);
        st.rayOrigin = offsetRayOrigin(posCamRel, geomN, bs.isTransmission ? -1.0 : 1.0);
        st.rayDir = nextDir;
        st.rayTMin = 1e-4;
        st.prevBsdfPdf = bs.pdf;
        if (bs.isDelta) {
            st.flags |= kPathPrevDelta;
        } else {
            st.flags &= ~kPathPrevDelta;
        }
    }
    st.rngState = rng.state;
    storePath(p, pathIdx, st, entryBounce);

    uint nextSlot;
    InterlockedAdd(p.counters.nextRayCount, 1u, nextSlot);
    p.nextQueue[nextSlot] = pathIdx;
}
