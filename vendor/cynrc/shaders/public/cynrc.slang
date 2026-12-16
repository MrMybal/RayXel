// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Public umbrella Slang module for CyNRC (Mode 1 helpers + Mode 2 inline evaluation):
//   import cynrc;
//   #if defined(CYVEYL_COOPVEC)      // or any define of the host's CoopVec variant
//   import cynrc_coopvec;            // its cynrcEvalInline overloads take precedence
//   #endif
//
// Conventions (the same as the C++ headers, see cynrc/vk/session.hpp):
//   - Positions: any unit and frame, as long as every position of a frame (queries, training vertices)
//     and the scene box of NrcSpaceParams use the same one. With camera-relative positions (Cyveyl's
//     path hooks: centimetres relative to the camera), give the box relative to the camera too
//     (aabbMin/aabbMax minus the camera position, every frame). The cache normalizes positions with that
//     box: they are never assumed to be metres.
//   - Directions: unit vectors in the same axes as the positions; viewDir (wo) points from the surface
//     towards the previous vertex (the camera for a primary hit). No handedness or up axis is assumed.
//   - Radiance: linear HDR in the renderer's own units; maxTrainRadiance is in those units.
//   - Reflectance: diffuse / specular albedo in [0, 1] (linear), roughness in [0, 1].

module cynrc;

__exported import cynnl;

public static const uint CYNRC_INPUT_DIM  = 16u;
public static const uint CYNRC_OUTPUT_DIM = 3u;
public static const uint CYNRC_INVALID_INDEX = 0xFFFFFFFFu;
public static const float CYNRC_PI      = 3.14159265358979323846;
public static const float CYNRC_INV_PI  = 0.31830988618379067154;
public static const float CYNRC_FOUR_PI = 12.56637061435917295385;

// SpaceMappingMode values (match cynrc::SpaceMappingMode)
public static const uint CYNRC_SPACE_AABB_LINEAR           = 0u;
public static const uint CYNRC_SPACE_SPHERICAL_CONTRACTION = 1u;
public static const uint CYNRC_SPACE_LOG_CONTRACTION       = 2u;

// Bit flags (match include/cynrc/core/records.hpp)
public static const uint CYNRC_QUERY_FLAG_VALID       = 1u << 0;
public static const uint CYNRC_QUERY_FLAG_SKIP_DEMOD  = 1u << 1;

public static const uint CYNRC_VERTEX_FLAG_VALID      = 1u << 0;
public static const uint CYNRC_VERTEX_FLAG_TERMINAL   = 1u << 1;
public static const uint CYNRC_VERTEX_FLAG_SKIP_DEMOD = 1u << 2;

public static const uint CYNRC_RECORD_FLAG_HAS_BOOTSTRAP = 1u << 0;

public static const uint CYNRC_SPACE_FLAG_FACTORIZE     = 1u << 0;
public static const uint CYNRC_SPACE_FLAG_INDIRECT_ONLY = 1u << 1;

// ===========================================================================
// Shared std430 Structures (16-byte aligned, bit-exact with records.hpp)
// ===========================================================================
public struct NrcSpaceParams {
    public float3 aabbMin;
    public uint   mappingMode;

    public float3 aabbMax;
    public float  contractionRadius;

    public float  demodEpsilon;
    public float  maxTrainRadiance;
    public float  spreadTerminationC;
    public uint   radiometryFlags;
};

public struct NrcQuery {
    public float3 position;
    public float  roughness;

    public float3 viewDir;
    public uint   pixelIndex;

    public float3 normal;
    public uint   flags;

    public float3 diffuseAlbedo;
    public float  pad0;

    public float3 specularAlbedo;
    public float  pad1;

    public float3 throughput;
    public float  pad2;
};

public struct NrcTrainVertex {
    public float3 position;
    public float  roughness;

    public float3 viewDir;
    public uint   flags;

    public float3 normal;
    public float  pad0;

    public float3 diffuseAlbedo;
    public float  pad1;

    public float3 specularAlbedo;
    public float  pad2;

    public float3 directRadiance;
    public float  pad3;

    public float3 bounceThroughput;
    public float  pad4;
};

public struct NrcTrainRecord {
    public uint vertexOffset;
    public uint vertexCount;
    public uint terminalVertex;
    public uint flags;
};

// Everything a host shader needs to reach a VkNrcSession through device addresses (v0.2): created with
// VkNrcCreateInfo::deviceAddressBuffers, refreshed by VkNrcSession::recordBeginFrame and read at
// VkNrcSession::deviceDataAddress() (e.g. through Cyveyl's PathHookContext::hostData). 336 bytes, the
// same in scalar and std430 layout; mirrors cynrc::vk::NrcDeviceData.
public struct NrcDeviceData {
    public CynnlInlineEvalDesc desc;     // the cache network (EMA weights when enabled)
    public NrcSpaceParams space;         // VkNrcSession::spaceParams() at the last recordBeginFrame
    public uint maxQueries;
    public uint maxTrainRecords;
    public uint maxTrainVertices;
    public uint flags;                   // reserved (0)
    public CynnlInlineAddresses network; // network buffers for cynrcEvalInline
    public uint64_t queries;             // NrcQuery[maxQueries]
    public uint64_t queryCount;          // uint
    public uint64_t trainRecords;        // NrcTrainRecord[maxTrainRecords]
    public uint64_t trainRecordCount;    // uint
    public uint64_t trainVertices;       // NrcTrainVertex[maxTrainVertices]
    public uint64_t trainVertexCount;    // uint
    public uint64_t reserved;            // 0
};

// ===========================================================================
// 1. Space Normalization (AABB Linear / Spherical Contraction / Log Contraction)
// ===========================================================================
public float3 cynrcNormalizePosition(float3 worldPos, NrcSpaceParams space) {
    float3 extent = max(space.aabbMax - space.aabbMin, float3(1e-6, 1e-6, 1e-6));

    if (space.mappingMode == CYNRC_SPACE_AABB_LINEAR) {
        return clamp((worldPos - space.aabbMin) / extent, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }

    float3 center = 0.5 * (space.aabbMin + space.aabbMax);
    float3 halfExtent = 0.5 * extent;
    float radiusScale = max(space.contractionRadius, 1e-6);
    float3 u = (worldPos - center) / (halfExtent * radiusScale);
    float r = length(u);

    if (space.mappingMode == CYNRC_SPACE_SPHERICAL_CONTRACTION) {
        float3 contracted = u;
        if (r > 1.0) {
            contracted = u * ((2.0 - 1.0 / r) / r);
        }
        return clamp(contracted * 0.25 + float3(0.5, 0.5, 0.5), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }

    // CYNRC_SPACE_LOG_CONTRACTION
    float3 contracted = float3(0.0, 0.0, 0.0);
    if (r > 1e-8) {
        float lr = log(1.0 + r);
        float rMapped = lr / (1.0 + lr);
        contracted = u * (rMapped / r);
    }
    return clamp(contracted * 0.5 + float3(0.5, 0.5, 0.5), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}

// ===========================================================================
// 2. Area / Spread Path Termination Heuristic (Mueller et al. SIGGRAPH 2021)
// ===========================================================================
public float cynrcComputePrimarySpread(float hitDistance, float absCosTheta0) {
    float d = max(hitDistance, 0.0);
    float c = max(abs(absCosTheta0), 1e-3);
    return (d * d) / (CYNRC_FOUR_PI * c);
}

public float cynrcUpdatePathSpread(float currentSpreadSqrt, float segmentDistance, float bsdfPdf, float absCosTheta) {
    float d = max(segmentDistance, 0.0);
    float denom = max(bsdfPdf * abs(absCosTheta), 1e-8);
    return currentSpreadSqrt + sqrt((d * d) / denom);
}

public bool cynrcShouldTerminatePath(float currentSpreadSqrt, float primarySpreadA0, float terminationC) {
    return (currentSpreadSqrt * currentSpreadSqrt) > (terminationC * primarySpreadA0);
}

// ===========================================================================
// 3. Reflectance Factorization (Albedo Demodulation / Remodulation) & Clamping
// ===========================================================================
public float3 cynrcSafeNormalize(float3 v) {
    float len = length(v);
    return (len > 1e-8) ? (v / len) : float3(0.0, 1.0, 0.0);
}

public float3 cynrcComputeReflectanceFactor(float3 kd, float3 ks) {
    return max(kd, float3(0.0, 0.0, 0.0)) + max(ks, float3(0.0, 0.0, 0.0));
}

public float3 cynrcDemodulateRadiance(float3 scattered, float3 kd, float3 ks, float demodEpsilon, bool enableFactorize) {
    if (!enableFactorize) {
        return scattered;
    }
    float3 r = cynrcComputeReflectanceFactor(kd, ks);
    float eps = max(demodEpsilon, 1e-6);
    return scattered / (r + float3(eps, eps, eps));
}

// Exact inverse of cynrcDemodulateRadiance: multiplies by (r + demodEpsilon), and by 0 where r == 0.
public float3 cynrcRemodulateRadiance(float3 cached, float3 kd, float3 ks, float demodEpsilon, bool enableFactorize) {
    float3 pos = max(cached, float3(0.0, 0.0, 0.0));
    if (!enableFactorize) {
        return pos;
    }
    float3 r = cynrcComputeReflectanceFactor(kd, ks);
    float eps = max(demodEpsilon, 1e-6);
    float3 scale = select(r > float3(0.0, 0.0, 0.0), r + float3(eps, eps, eps), float3(0.0, 0.0, 0.0));
    return pos * scale;
}

public float cynrcSanitizeScalar(float v, float maxVal) {
    if (isnan(v) || isinf(v) || v < 0.0) {
        return 0.0;
    }
    return min(v, maxVal);
}

public float3 cynrcSanitizeAndClamp(float3 rad, float maxVal) {
    return float3(
        cynrcSanitizeScalar(rad.x, maxVal),
        cynrcSanitizeScalar(rad.y, maxVal),
        cynrcSanitizeScalar(rad.z, maxVal)
    );
}

public bool cynrcIsFinite3(float3 v) {
    return !(isnan(v.x) || isinf(v.x) || isnan(v.y) || isinf(v.y) || isnan(v.z) || isinf(v.z));
}

// ===========================================================================
// 4. Canonical 16-float NRC Input Packing
// ===========================================================================
public void cynrcPackInput(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    out float outVec[CYNRC_INPUT_DIM])
{
    float3 p  = cynrcNormalizePosition(position, space);
    float3 wo = cynrcSafeNormalize(viewDir);
    float3 n  = cynrcSafeNormalize(normal);
    float  r  = clamp(roughness, 0.0, 1.0);
    float3 kd = clamp(diffuseAlbedo, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 ks = clamp(specularAlbedo, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    outVec[0]  = p.x;  outVec[1]  = p.y;  outVec[2]  = p.z;
    outVec[3]  = wo.x; outVec[4]  = wo.y; outVec[5]  = wo.z;
    outVec[6]  = n.x;  outVec[7]  = n.y;  outVec[8]  = n.z;
    outVec[9]  = r;
    outVec[10] = kd.x; outVec[11] = kd.y; outVec[12] = kd.z;
    outVec[13] = ks.x; outVec[14] = ks.y; outVec[15] = ks.z;
}

public void cynrcWritePackedInput(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    RWStructuredBuffer<float> dstBuf,
    uint sampleIndex)
{
    float v[CYNRC_INPUT_DIM];
    cynrcPackInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, v);
    uint base = sampleIndex * CYNRC_INPUT_DIM;
    [unroll]
    for (uint i = 0u; i < CYNRC_INPUT_DIM; ++i) {
        dstBuf[base + i] = v[i];
    }
}

// ===========================================================================
// 5. Mode 1 Wavefront Helpers (Atomic Append to NRC Buffers)
// ===========================================================================
public uint cynrcAppendQuery(
    NrcQuery q,
    RWStructuredBuffer<NrcQuery> gQueries,
    RWStructuredBuffer<uint> gQueryCount,
    uint maxQueries)
{
    uint idx = 0u;
    InterlockedAdd(gQueryCount[0], 1u, idx);
    if (idx < maxQueries) {
        gQueries[idx] = q;
        return idx;
    }
    return CYNRC_INVALID_INDEX;
}

public uint cynrcReserveTrainVertices(
    uint count,
    RWStructuredBuffer<uint> gVertexCount,
    uint maxVertices)
{
    uint base = 0u;
    InterlockedAdd(gVertexCount[0], count, base);
    if (base + count <= maxVertices) {
        return base;
    }
    return CYNRC_INVALID_INDEX;
}

public uint cynrcAppendTrainRecord(
    NrcTrainRecord rec,
    RWStructuredBuffer<NrcTrainRecord> gRecords,
    RWStructuredBuffer<uint> gRecordCount,
    uint maxRecords)
{
    uint idx = 0u;
    InterlockedAdd(gRecordCount[0], 1u, idx);
    if (idx < maxRecords) {
        gRecords[idx] = rec;
        return idx;
    }
    return CYNRC_INVALID_INDEX;
}

// ===========================================================================
// 6. Mode 2 Inline Slang Evaluation (Universal FP16, works on any Vulkan 1.3 GPU)
//    Directly callable inside RayGen, ClosestHit, Fragment, or Compute shaders. CyNRC 0.1 interface,
//    kept: prefer cynrcEvalInline (section 7), which has a CoopVec twin with the same signature.
//
//    Built on CyNNL's inline contract (cynnl_inline_eval): `desc` is the CynnlInlineEvalDesc of
//    VkNrcSession::inlineWeights(useEma).desc and the buffers are its network bindings, in the
//    cynnl::vk::InlinePath::Fp16 order. They are the live CyNNL buffers (zero copy): every
//    VkNrcSession::recordTrain leaves them up to date; record a COMPUTE_SHADER/SHADER_STORAGE_WRITE ->
//    <your stage>/SHADER_STORAGE_READ barrier before reading them in the same queue.
//    Same arithmetic as the batched cache query (VkNetwork::recordInfer, GpuFp16 backend).
// ===========================================================================
public float3 cynrcEvalInlineFp16(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    CynnlInlineEvalDesc desc,
    StructuredBuffer<CynnlEncodingSliceDesc> gSlices,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    ByteAddressBuffer gEncParamsFp16,
    StructuredBuffer<CynnlLayerDesc> gLayers,
    ByteAddressBuffer gMlpFp16)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynrcPackInlineInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc, 0u, gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16, inVec, outVec);
    return cynrcFinishPrediction(outVec, diffuseAlbedo, specularAlbedo, space);
}

// ===========================================================================
// 7. One inline interface for both paths (v0.2)
//    cynrcEvalInline(surface..., space, desc, net) has the same signature here and in cynrc_coopvec, so
//    one host shader builds its FP16 and its CoopVec variant without changing its code. `net` is a
//    CynnlInlineBuffers (bound buffers, VkNrcSession::inlineWeights) or a CynnlInlineAddresses (device
//    addresses, NrcDeviceData::network). This module evaluates the FP16 path; cynrc_coopvec evaluates
//    the CoopVec path when the network's CoopVec buffers are ready
//    (CYNNL_INLINE_FLAG_COOPVEC_READY), the FP16 path otherwise. Returns the remodulated radiance.
// ===========================================================================
public void cynrcPackInlineInput(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    out float inVec[CYNNL_MAX_HIDDEN])
{
    float packed[CYNRC_INPUT_DIM];
    cynrcPackInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, packed);
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = (i < CYNRC_INPUT_DIM) ? packed[i] : 0.0;
    }
}

// Network output -> sanitized, clamped, remodulated radiance (the epilogue of every CyNRC query path).
public float3 cynrcFinishPrediction(float outVec[CYNNL_MAX_HIDDEN], float3 diffuseAlbedo, float3 specularAlbedo,
                                    NrcSpaceParams space)
{
    float3 pred = cynrcSanitizeAndClamp(float3(outVec[0], outVec[1], outVec[2]), space.maxTrainRadiance);
    bool factorize = (space.radiometryFlags & CYNRC_SPACE_FLAG_FACTORIZE) != 0u;
    return cynrcRemodulateRadiance(pred, diffuseAlbedo, specularAlbedo, space.demodEpsilon, factorize);
}

public float3 cynrcEvalInline<TNet : ICynnlInlineNetwork>(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    CynnlInlineEvalDesc desc,
    TNet net)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynrcPackInlineInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, 0u, net, inVec, outVec);
    return cynrcFinishPrediction(outVec, diffuseAlbedo, specularAlbedo, space);
}

// ===========================================================================
// 8. Mode 1 helpers through device addresses (v0.2): the same rules as cynrcAppendQuery,
//    cynrcReserveTrainVertices and cynrcAppendTrainRecord, on the buffers of an NrcDeviceData.
// ===========================================================================
public NrcDeviceData cynrcLoadDeviceData(uint64_t address) {
    return *((NrcDeviceData*)address);
}

public uint cynrcAppendQueryAt(NrcDeviceData d, NrcQuery q) {
    uint idx = 0u;
    InterlockedAdd(*((uint*)d.queryCount), 1u, idx);
    if (idx < d.maxQueries) {
        ((NrcQuery*)d.queries)[idx] = q;
        return idx;
    }
    return CYNRC_INVALID_INDEX;
}

public uint cynrcReserveTrainVerticesAt(NrcDeviceData d, uint count) {
    uint base = 0u;
    InterlockedAdd(*((uint*)d.trainVertexCount), count, base);
    if (base + count <= d.maxTrainVertices) {
        return base;
    }
    return CYNRC_INVALID_INDEX;
}

// Writes vertex `index` of a range returned by cynrcReserveTrainVerticesAt.
public void cynrcWriteTrainVertexAt(NrcDeviceData d, uint index, NrcTrainVertex v) {
    if (index < d.maxTrainVertices) {
        ((NrcTrainVertex*)d.trainVertices)[index] = v;
    }
}

public uint cynrcAppendTrainRecordAt(NrcDeviceData d, NrcTrainRecord rec) {
    uint idx = 0u;
    InterlockedAdd(*((uint*)d.trainRecordCount), 1u, idx);
    if (idx < d.maxTrainRecords) {
        ((NrcTrainRecord*)d.trainRecords)[idx] = rec;
        return idx;
    }
    return CYNRC_INVALID_INDEX;
}

// Deterministic integer hash (seeds the RNG of the GPU Cornell path tracer)
public uint cynrcWangHash(uint x) {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}
