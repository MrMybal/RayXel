// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Public umbrella Slang module for CyNCC (Mode 1 helpers + Mode 2 inline evaluation):
//   import cyncc;
//   #if defined(CYNCC_COOPVEC)
//   import cyncc_coopvec;   // CoopVec overload of cynccEvalInline takes precedence
//   #endif
//
// Supports both bound buffers (CynnlInlineBuffers) and Buffer Device Address (CynnlInlineAddresses /
// NccDeviceData) directly inside RayGen, ClosestHit, Fragment, or Compute shaders.
// In Path Tracing: disable redundant L -> S+ -> D caustic paths once you query cynccEvalInline
// on diffuse hits to avoid double counting!

module cyncc;

__exported import cynnl;

public static const uint CYNCC_INPUT_DIM  = 6u;
public static const uint CYNCC_OUTPUT_DIM = 3u;
public static const uint CYNCC_INVALID_INDEX = 0xFFFFFFFFu;
public static const float CYNCC_PI     = 3.14159265358979323846;
public static const float CYNCC_INV_PI = 0.31830988618379067154;
public static const float CYNCC_TWO_PI = 6.28318530717958647692;
public static const float CYNCC_FOUR_PI = 12.56637061435917295385;

// Flags (bit-exact with include/cyncc/core/records.hpp)
public static const uint CYNCC_SPACE_FLAG_DIVIDE_BY_PI = 1u << 0;
public static const uint CYNCC_QUERY_FLAG_VALID        = 1u << 0;
public static const uint CYNCC_QUERY_FLAG_SKIP_ALBEDO  = 1u << 1;
public static const uint CYNCC_PHOTON_FLAG_VALID       = 1u << 0;
public static const uint CYNCC_PHOTON_FLAG_REFRACTIVE  = 1u << 1;
public static const uint CYNCC_PHOTON_FLAG_REFLECTIVE  = 1u << 2;

// ===========================================================================
// Shared std430 / scalar Structures (bit-exact with include/cyncc/core/records.hpp)
// ===========================================================================
public struct NccSpaceParams {
    public float3 aabbMin;
    public float  maxCausticIrradiance;

    public float3 aabbMax;
    public float  irradianceFloor;

    public uint   flags;
    public float  causticScale;
    public uint   reserved0;
    public uint   reserved1;
};

public struct NccPhotonHit {
    public float3 worldPos;
    public uint   flags;

    public float3 surfaceNormal;
    public float  pad0;

    public float3 fluxRGB;
    public float  pad1;
};

public struct NccQuery {
    public float3 worldPos;
    public uint   pixelIndex;

    public float3 surfaceNormal;
    public uint   flags;

    public float3 diffuseAlbedo;
    public float  pad0;

    public float3 throughput;
    public float  pad1;
};

public struct NccNegativeSample {
    public float3 worldPos;
    public uint   flags;

    public float3 surfaceNormal;
    public float  pad0;
};

// Mirror of cyncc::vk::NccDeviceData (336 bytes, scalar & std430 identical).
public struct NccDeviceData {
    public CynnlInlineEvalDesc desc;
    public NccSpaceParams space;
    public uint maxPhotons;
    public uint maxQueries;
    public uint maxNegatives;
    public uint flags;
    public CynnlInlineAddresses network;
    public uint64_t photons;
    public uint64_t photonCount;
    public uint64_t queries;
    public uint64_t queryCount;
    public uint64_t negatives;
    public uint64_t negativeCount;
    public uint64_t reserved;
};

// ===========================================================================
// 1. Space Culling, Normalization & Radiometry Helpers
// ===========================================================================
public float3 cynccSafeNormalize(float3 v) {
    float len = length(v);
    return (len > 1e-8) ? (v / len) : float3(0.0, 1.0, 0.0);
}

public bool cynccIsFinite3(float3 v) {
    return !(isnan(v.x) || isinf(v.x) || isnan(v.y) || isinf(v.y) || isnan(v.z) || isinf(v.z));
}

public bool cynccIsInsideAabb(float3 worldPos, NccSpaceParams space) {
    return worldPos.x >= space.aabbMin.x && worldPos.x <= space.aabbMax.x &&
           worldPos.y >= space.aabbMin.y && worldPos.y <= space.aabbMax.y &&
           worldPos.z >= space.aabbMin.z && worldPos.z <= space.aabbMax.z;
}

public float3 cynccNormalizePosition(float3 worldPos, NccSpaceParams space) {
    float3 extent = max(space.aabbMax - space.aabbMin, float3(1e-6, 1e-6, 1e-6));
    return clamp((worldPos - space.aabbMin) / extent, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}

public float cynccSanitizeScalar(float v, float maxVal) {
    if (isnan(v) || isinf(v) || v < 0.0) {
        return 0.0;
    }
    return min(v, maxVal);
}

public float3 cynccSanitizeIrradiance(float3 v, float maxVal) {
    return float3(cynccSanitizeScalar(v.x, maxVal), cynccSanitizeScalar(v.y, maxVal), cynccSanitizeScalar(v.z, maxVal));
}

// What a reader of the cache applies to a prediction, once: clamp, floor, then causticScale. Never on a
// training target, or the network learns a scaled irradiance that is scaled again when it is read.
public float3 cynccFinishIrradiance(float3 rawPred, NccSpaceParams space) {
    float3 e = cynccSanitizeIrradiance(rawPred, space.maxCausticIrradiance);
    if (space.irradianceFloor > 0.0) {
        e = select(e < float3(space.irradianceFloor), float3(0.0, 0.0, 0.0), e);
    }
    return e * space.causticScale;
}

public float3 cynccRemodulateRadiance(float3 irradiance, float3 diffuseAlbedo, NccSpaceParams space, bool skipAlbedo = false) {
    if (skipAlbedo) {
        return irradiance;
    }
    float3 kd = clamp(diffuseAlbedo, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float brdfNorm = ((space.flags & CYNCC_SPACE_FLAG_DIVIDE_BY_PI) != 0u) ? CYNCC_INV_PI : 1.0;
    return kd * irradiance * brdfNorm;
}

// ===========================================================================
// 2. Canonical 6-float NCC Input Packing
// ===========================================================================
public void cynccPackInput(float3 worldPos, float3 surfaceNormal, NccSpaceParams space, out float outVec[CYNCC_INPUT_DIM]) {
    float3 p = cynccNormalizePosition(worldPos, space);
    float3 n = cynccSafeNormalize(surfaceNormal);
    outVec[0] = p.x; outVec[1] = p.y; outVec[2] = p.z;
    outVec[3] = n.x; outVec[4] = n.y; outVec[5] = n.z;
}

public void cynccPackInlineInput(float3 worldPos, float3 surfaceNormal, NccSpaceParams space, out float inVec[CYNNL_MAX_HIDDEN]) {
    float packed[CYNCC_INPUT_DIM];
    cynccPackInput(worldPos, surfaceNormal, space, packed);
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = (i < CYNCC_INPUT_DIM) ? packed[i] : 0.0;
    }
}

public void cynccWritePackedInput(float3 worldPos, float3 surfaceNormal, NccSpaceParams space,
                                  RWStructuredBuffer<float> dstBuf, uint sampleIndex) {
    float v[CYNCC_INPUT_DIM];
    cynccPackInput(worldPos, surfaceNormal, space, v);
    uint base = sampleIndex * CYNCC_INPUT_DIM;
    [unroll]
    for (uint i = 0u; i < CYNCC_INPUT_DIM; ++i) {
        dstBuf[base + i] = v[i];
    }
}

// ===========================================================================
// 3. Mode 2 Inline Slang Evaluation (Unified FP16 + CoopVec via cynnlEvalInline)
//    AABB-culled: returns 0.0 immediately outside the caustic volume without running the MLP!
// ===========================================================================
public float3 cynccEvalIrradianceInline<TNet : ICynnlInlineNetwork>(
    float3 worldPos,
    float3 surfaceNormal,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    TNet net)
{
    if (!cynccIsInsideAabb(worldPos, space)) {
        return float3(0.0, 0.0, 0.0);
    }
    float inVec[CYNNL_MAX_HIDDEN];
    cynccPackInlineInput(worldPos, surfaceNormal, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, 0u, net, inVec, outVec);
    return cynccFinishIrradiance(float3(outVec[0], outVec[1], outVec[2]), space);
}

public float3 cynccEvalInline<TNet : ICynnlInlineNetwork>(
    float3 worldPos,
    float3 surfaceNormal,
    float3 diffuseAlbedo,
    NccSpaceParams space,
    CynnlInlineEvalDesc desc,
    TNet net)
{
    float3 irr = cynccEvalIrradianceInline(worldPos, surfaceNormal, space, desc, net);
    return cynccRemodulateRadiance(irr, diffuseAlbedo, space, false);
}

// Convenience BDA entry point taking NccDeviceData directly.
public float3 cynccEvalInlineDevice(float3 worldPos, float3 surfaceNormal, float3 diffuseAlbedo, NccDeviceData d) {
    return cynccEvalInline(worldPos, surfaceNormal, diffuseAlbedo, d.space, d.desc, d.network);
}

// ===========================================================================
// 4. Mode 1 & Photon Tracer Atomic Append Helpers (Bound Buffers & BDA)
// ===========================================================================
public uint cynccAppendPhoton(NccPhotonHit hit, RWStructuredBuffer<NccPhotonHit> gPhotons,
                              RWStructuredBuffer<uint> gCount, uint maxPhotons) {
    uint idx = 0u;
    InterlockedAdd(gCount[0], 1u, idx);
    if (idx < maxPhotons) {
        gPhotons[idx] = hit;
        return idx;
    }
    return CYNCC_INVALID_INDEX;
}

public uint cynccAppendQuery(NccQuery q, RWStructuredBuffer<NccQuery> gQueries,
                             RWStructuredBuffer<uint> gCount, uint maxQueries) {
    uint idx = 0u;
    InterlockedAdd(gCount[0], 1u, idx);
    if (idx < maxQueries) {
        gQueries[idx] = q;
        return idx;
    }
    return CYNCC_INVALID_INDEX;
}

public uint cynccAppendNegative(NccNegativeSample neg, RWStructuredBuffer<NccNegativeSample> gNegs,
                                RWStructuredBuffer<uint> gCount, uint maxNegs) {
    uint idx = 0u;
    InterlockedAdd(gCount[0], 1u, idx);
    if (idx < maxNegs) {
        gNegs[idx] = neg;
        return idx;
    }
    return CYNCC_INVALID_INDEX;
}

public NccDeviceData cynccLoadDeviceData(uint64_t address) {
    return *((NccDeviceData*)address);
}

public uint cynccAppendPhotonAt(NccDeviceData d, NccPhotonHit hit) {
    uint idx = 0u;
    InterlockedAdd(*((uint*)d.photonCount), 1u, idx);
    if (idx < d.maxPhotons) {
        ((NccPhotonHit*)d.photons)[idx] = hit;
        return idx;
    }
    return CYNCC_INVALID_INDEX;
}

public uint cynccAppendQueryAt(NccDeviceData d, NccQuery q) {
    uint idx = 0u;
    InterlockedAdd(*((uint*)d.queryCount), 1u, idx);
    if (idx < d.maxQueries) {
        ((NccQuery*)d.queries)[idx] = q;
        return idx;
    }
    return CYNCC_INVALID_INDEX;
}

public uint cynccAppendNegativeAt(NccDeviceData d, NccNegativeSample neg) {
    uint idx = 0u;
    InterlockedAdd(*((uint*)d.negativeCount), 1u, idx);
    if (idx < d.maxNegatives) {
        ((NccNegativeSample*)d.negatives)[idx] = neg;
        return idx;
    }
    return CYNCC_INVALID_INDEX;
}

// ===========================================================================
// 5. Spatial Hash, Optics & PRNG Helpers (matching C++ core bit-for-bit)
// ===========================================================================
public uint cynccWangHash(uint x) {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

public float cynccRand01(inout uint state) {
    state = cynccWangHash(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

public uint cynccEncodeNormalBucket(float3 n) {
    float ax = abs(n.x);
    float ay = abs(n.y);
    float az = abs(n.z);
    if (ax >= ay && ax >= az) return (n.x >= 0.0) ? 0u : 1u;
    if (ay >= ax && ay >= az) return (n.y >= 0.0) ? 2u : 3u;
    return (n.z >= 0.0) ? 4u : 5u;
}

public float cynccVoxelSurfaceArea(float cellSize, float3 unitNormal) {
    float l1 = abs(unitNormal.x) + abs(unitNormal.y) + abs(unitNormal.z);
    return (cellSize * cellSize) / max(l1, 1.0);
}

// Fine cell of a point: gridOrigin is cyncc::densityGridOrigin() of the frame, never aabbMin itself.
public int3 cynccFineCellAt(float3 worldPos, float3 gridOrigin, float invFineCellSize) {
    return int3(floor((worldPos - gridOrigin) * invFineCellSize));
}

public uint cynccHashSpatialCell(int cx, int cy, int cz, uint normalBucket) {
    uint h = uint(cx) * 73856093u;
    h ^= uint(cy) * 19349663u;
    h ^= uint(cz) * 83492791u;
    h ^= (normalBucket + 1u) * 2654435761u;
    return cynccWangHash(h);
}

public uint cynccMakeSpatialCellTag(int cx, int cy, int cz, uint normalBucket) {
    uint t = uint(cx) * 0x9E3779B1u;
    t ^= uint(cy) * 0x85EBCA77u;
    t ^= uint(cz) * 0xC2B2AE3Du;
    t ^= (normalBucket + 17u) * 0x27D4EB2Fu;
    t = cynccWangHash(t ^ (t >> 13u));
    return (t == 0u) ? 1u : t;
}

public void cynccBuildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}
