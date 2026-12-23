// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Public reusable Slang module for Cy3DGNE (Cy 3D-Guided Neural Enhancement):
//   import cy3dgne;

module cy3dgne;

public static const uint CY3DGNE_FEATURE_DIM = 48u;
public static const uint CY3DGNE_RESIDUAL_DIM = 13u;
public static const uint CY3DGNE_MATERIAL_COUNT = 5u;

public static const uint CY3DGNE_MAT_DIELECTRIC = 0u;
public static const uint CY3DGNE_MAT_METAL      = 1u;
public static const uint CY3DGNE_MAT_SKIN       = 2u;
public static const uint CY3DGNE_MAT_FOLIAGE    = 3u;
public static const uint CY3DGNE_MAT_FABRIC     = 4u;

public struct Cy3dgnePyramidTexel {
    public float4 meanColorDepth; // .rgb = mean linear HDR * exposureScale, .w = mean depth
    public float4 sssColorWeight; // .rgb = weighted SSS sum, .w = SSS weight sum
    public float4 meanNormalGrad; // .xyz = mean normal, .w = depthGrad
};

public struct Cy3dgneResidualBounds {
    public float cAoMin;
    public float cAoMax;
    public float maxStructDelta;
    public float maxBounceDelta;
    public float maxSssDelta;
    public float gToneMin;
    public float gToneMax;
    public float pad0;
};

public struct Cy3dgneResidualPacket {
    public float4 r0; // (cAo, dStruct.r, dStruct.g, dStruct.b)
    public float4 r1; // (dBounce.r, dBounce.g, dBounce.b, gTone.r)
    public float4 r2; // (dSss.r, dSss.g, dSss.b, gTone.g)
    public float4 r3; // (gTone.b, validMask, 0, 0)
};

// The same residuals in half floats: the storage between the passes (32 bytes, see PackedResidual in
// cy3dgne/core/types.hpp). The factors are stored as their distance to 1.
public struct Cy3dgnePackedResidual {
    public uint4 w0; // (cAo - 1, dStruct.r) (dStruct.g, dStruct.b) (dBounce.r, dBounce.g) (dBounce.b, gTone.r - 1)
    public uint4 w1; // (dSss.r, dSss.g) (dSss.b, gTone.g - 1) (gTone.b - 1, validMask) (0, 0)
};

// packHalf2x16 / unpackHalf2x16ToFloat: core instructions, no 16-bit integer or float feature needed
uint packHalfPair(float lo, float hi) {
    static const float kMaxHalf = 65504.0;
    return packHalf2x16(clamp(float2(lo, hi), -kMaxHalf, kMaxHalf));
}

public Cy3dgnePackedResidual cy3dgnePackResidual(Cy3dgneResidualPacket r) {
    Cy3dgnePackedResidual p;
    p.w0 = uint4(packHalfPair(r.r0.x - 1.0, r.r0.y), packHalfPair(r.r0.z, r.r0.w),
                 packHalfPair(r.r1.x, r.r1.y), packHalfPair(r.r1.z, r.r1.w - 1.0));
    p.w1 = uint4(packHalfPair(r.r2.x, r.r2.y), packHalfPair(r.r2.z, r.r2.w - 1.0),
                 packHalfPair(r.r3.x - 1.0, r.r3.y), 0u);
    return p;
}

public Cy3dgneResidualPacket cy3dgneUnpackResidual(Cy3dgnePackedResidual p) {
    float2 ao_s0 = unpackHalf2x16ToFloat(p.w0.x);
    float2 b_g0 = unpackHalf2x16ToFloat(p.w0.w);
    float2 s_g1 = unpackHalf2x16ToFloat(p.w1.y);
    float2 g2_mask = unpackHalf2x16ToFloat(p.w1.z);
    Cy3dgneResidualPacket r;
    r.r0 = float4(1.0 + ao_s0.x, ao_s0.y, unpackHalf2x16ToFloat(p.w0.y));
    r.r1 = float4(unpackHalf2x16ToFloat(p.w0.z), b_g0.x, 1.0 + b_g0.y);
    r.r2 = float4(unpackHalf2x16ToFloat(p.w1.x), s_g1.x, 1.0 + s_g1.y);
    r.r3 = float4(1.0 + g2_mask.x, g2_mask.y, 0.0, 0.0);
    return r;
}

public bool cy3dgneIsSssMaterial(uint matId) {
    return (matId == CY3DGNE_MAT_SKIN) || (matId == CY3DGNE_MAT_FOLIAGE);
}

public float cy3dgneRgbLuma(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

// ---------------------------------------------------------------------------
// Invalid inputs (twins of src/core/residual_math.hpp): a value that is not finite, or beyond the limit,
// is replaced when it is read. Everything computed from the G-buffer is then finite, and an invalid pixel
// cannot enter the history. The tests are made on the bits: without SignedZeroInfNanPreserve a driver may
// assume that no value is NaN or Inf, and the result of clamp(NaN) is not defined.
// ---------------------------------------------------------------------------
public static const float CY3DGNE_MAX_RADIANCE = 1.0e30;      // finite after the largest gain of the composition
public static const float CY3DGNE_MAX_DEPTH_METERS = 1.0e6;   // far sky
public static const float CY3DGNE_MAX_SURFACE_VALUE = 1.0e6;  // normals, albedo, roughness, metallic

public bool cy3dgneIsFinite(float v) { return (asuint(v) & 0x7f800000u) != 0x7f800000u; }

public float cy3dgneValidOr(float v, float limit, float fallback) {
    return ((asuint(v) & 0x7fffffffu) <= asuint(limit)) ? v : fallback;
}

public float4 cy3dgneSanitizeColor(float4 c) {
    return float4(cy3dgneValidOr(c.x, CY3DGNE_MAX_RADIANCE, 0.0), cy3dgneValidOr(c.y, CY3DGNE_MAX_RADIANCE, 0.0),
                  cy3dgneValidOr(c.z, CY3DGNE_MAX_RADIANCE, 0.0), cy3dgneValidOr(c.w, CY3DGNE_MAX_RADIANCE, 0.0));
}

public float4 cy3dgneSanitizeAlbedoRoughness(float4 a) {
    return float4(cy3dgneValidOr(a.x, CY3DGNE_MAX_SURFACE_VALUE, 0.0), cy3dgneValidOr(a.y, CY3DGNE_MAX_SURFACE_VALUE, 0.0),
                  cy3dgneValidOr(a.z, CY3DGNE_MAX_SURFACE_VALUE, 0.0), cy3dgneValidOr(a.w, CY3DGNE_MAX_SURFACE_VALUE, 1.0));
}

// An invalid normal faces the camera.
public float4 cy3dgneSanitizeNormalMetallic(float4 n) {
    float m = cy3dgneValidOr(n.w, CY3DGNE_MAX_SURFACE_VALUE, 0.0);
    bool ok = all((asuint(n.xyz) & 0x7fffffffu) <= asuint(CY3DGNE_MAX_SURFACE_VALUE));
    return ok ? float4(n.xyz, m) : float4(0.0, 0.0, 1.0, m);
}

// Depth in meters. An infinite sky is a far sky.
public float cy3dgneDepthMeters(float depth, float depthToMeters) {
    return cy3dgneValidOr(depth * depthToMeters, CY3DGNE_MAX_DEPTH_METERS, CY3DGNE_MAX_DEPTH_METERS);
}

// Clamp whose result is always in [lo, hi], also for NaN.
public float cy3dgneClampOr(float v, float lo, float hi, float fallback) {
    return ((asuint(v) & 0x7fffffffu) > 0x7f800000u) ? fallback : clamp(v, lo, hi);
}
public float3 cy3dgneClampOr(float3 v, float lo, float hi, float fallback) {
    return float3(cy3dgneClampOr(v.x, lo, hi, fallback), cy3dgneClampOr(v.y, lo, hi, fallback),
                  cy3dgneClampOr(v.z, lo, hi, fallback));
}

public float cy3dgneHdrLogCompress(float x) {
    static const float kInvLog17 = 1.0 / 2.833213344;
    float v = cy3dgneIsFinite(x) ? max(x, 0.0) : 0.0;
    return log(1.0 + v) * kInvLog17;
}

public float cy3dgneSafeSigmoid(float x) {
    if (x >= 0.0) {
        float z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    float z = exp(x);
    return z / (1.0 + z);
}

public float cy3dgneComputeAoBias(Cy3dgneResidualBounds b) {
    float span = max(b.cAoMax - b.cAoMin, 1e-5);
    float p = clamp((1.0 - b.cAoMin) / span, 1e-4, 1.0 - 1e-4);
    return log(p / (1.0 - p));
}

public Cy3dgneResidualPacket cy3dgneIdentityResidual(float validMask) {
    Cy3dgneResidualPacket p;
    p.r0 = float4(1.0, 0.0, 0.0, 0.0);
    p.r1 = float4(0.0, 0.0, 0.0, 1.0);
    p.r2 = float4(0.0, 0.0, 0.0, 1.0);
    p.r3 = float4(1.0, validMask, 0.0, 0.0);
    return p;
}

public Cy3dgneResidualPacket cy3dgneDecodeBoundedResiduals(
    float rawZ[CY3DGNE_RESIDUAL_DIM],
    uint matId,
    float validMask,
    Cy3dgneResidualBounds b)
{
    if (validMask <= 0.0) {
        return cy3dgneIdentityResidual(0.0);
    }

    float z0  = cy3dgneIsFinite(rawZ[0])  ? rawZ[0]  : 0.0;
    float z1  = cy3dgneIsFinite(rawZ[1])  ? rawZ[1]  : 0.0;
    float z2  = cy3dgneIsFinite(rawZ[2])  ? rawZ[2]  : 0.0;
    float z3  = cy3dgneIsFinite(rawZ[3])  ? rawZ[3]  : 0.0;
    float z4  = cy3dgneIsFinite(rawZ[4])  ? rawZ[4]  : 0.0;
    float z5  = cy3dgneIsFinite(rawZ[5])  ? rawZ[5]  : 0.0;
    float z6  = cy3dgneIsFinite(rawZ[6])  ? rawZ[6]  : 0.0;
    float z7  = cy3dgneIsFinite(rawZ[7])  ? rawZ[7]  : 0.0;
    float z8  = cy3dgneIsFinite(rawZ[8])  ? rawZ[8]  : 0.0;
    float z9  = cy3dgneIsFinite(rawZ[9])  ? rawZ[9]  : 0.0;
    float z10 = cy3dgneIsFinite(rawZ[10]) ? rawZ[10] : 0.0;
    float z11 = cy3dgneIsFinite(rawZ[11]) ? rawZ[11] : 0.0;
    float z12 = cy3dgneIsFinite(rawZ[12]) ? rawZ[12] : 0.0;

    float aoBias = cy3dgneComputeAoBias(b);
    float cAo = b.cAoMin + (b.cAoMax - b.cAoMin) * cy3dgneSafeSigmoid(z0 + aoBias);

    float3 dS = b.maxStructDelta * tanh(float3(z1, z2, z3));
    float3 dB = b.maxBounceDelta * tanh(float3(z4, z5, z6));
    float sssScale = cy3dgneIsSssMaterial(matId) ? b.maxSssDelta : 0.0;
    float3 dSss = sssScale * tanh(float3(z7, z8, z9));

    float gMid = 0.5 * (b.gToneMin + b.gToneMax);
    float gHalf = 0.5 * (b.gToneMax - b.gToneMin);
    float3 gT = gMid + gHalf * tanh(float3(z10, z11, z12));

    Cy3dgneResidualPacket p;
    p.r0 = float4(cAo, dS.x, dS.y, dS.z);
    p.r1 = float4(dB.x, dB.y, dB.z, gT.x);
    p.r2 = float4(dSss.x, dSss.y, dSss.z, gT.y);
    p.r3 = float4(gT.z, 1.0, 0.0, 0.0);
    return p;
}

public Cy3dgneResidualPacket cy3dgneBlendResiduals(
    Cy3dgneResidualPacket a,
    Cy3dgneResidualPacket b,
    float alpha)
{
    float t = clamp(alpha, 0.0, 1.0);
    Cy3dgneResidualPacket o;
    o.r0 = lerp(a.r0, b.r0, t);
    o.r1 = lerp(a.r1, b.r1, t);
    o.r2 = lerp(a.r2, b.r2, t);
    o.r3 = lerp(a.r3, b.r3, t);
    o.r3.y = a.r3.y;
    return o;
}

// Colour at the brightness the models work at (VkGbufferViews::exposureScale). Always finite.
public float4 cy3dgneExposed(float4 colorHDR, float exposureScale) {
    return cy3dgneSanitizeColor(float4(colorHDR.rgb * exposureScale, colorHDR.w));
}

// Composition without the clamp at 0 of cy3dgneComposeEnhancedPixel. The training loss uses it: a
// clamped prediction would have no gradient left to become positive again.
public float3 cy3dgneComposeUnclamped(
    float3 baseColor,
    float3 albedo,
    Cy3dgneResidualPacket res,
    float s,
    float tau,
    float invExposure)
{
    float aoMul = 1.0 + (res.r0.x - 1.0) * s;
    float3 gTone = float3(res.r1.w, res.r2.w, res.r3.x);
    float3 gMul = 1.0 + (gTone - 1.0) * tau;
    float3 add = s * res.r0.yzw + tau * (albedo * res.r1.xyz + res.r2.xyz);
    return baseColor * aoMul * gMul + add * invExposure;
}

// Exact deterministic composition (guaranteed bit-exact passthrough at s==0 && tau==0).
// exposureScale: see VkGbufferViews::exposureScale. The additive residuals are absolute amounts at the
// brightness of the models; they can exceed the light of a dark pixel, whose colour then stops at 0.
public float4 cy3dgneComposeEnhancedPixel(
    float4 baseColorHDR,
    float4 albedoRoughness,
    Cy3dgneResidualPacket res,
    float structureIntensity,
    float toneIntensity,
    float exposureScale)
{
    if (structureIntensity == 0.0 && toneIntensity == 0.0) {
        return baseColorHDR;
    }
    float4 base = cy3dgneSanitizeColor(baseColorHDR);
    if (res.r3.y <= 0.0 || base.w <= 0.0) {
        return base;
    }

    float s = clamp(structureIntensity, 0.0, 1.0);
    float tau = clamp(toneIntensity, 0.0, 1.0);
    float3 albedo = cy3dgneSanitizeAlbedoRoughness(albedoRoughness).rgb;
    float3 outRgb = cy3dgneComposeUnclamped(base.rgb, albedo, res, s, tau, 1.0 / exposureScale);
    return float4(clamp(outRgb, 0.0, CY3DGNE_MAX_RADIANCE), base.w);
}

public float4 cy3dgneComposeEnhancedPixel(
    float4 baseColorHDR,
    float4 albedoRoughness,
    Cy3dgneResidualPacket res,
    float structureIntensity,
    float toneIntensity)
{
    return cy3dgneComposeEnhancedPixel(baseColorHDR, albedoRoughness, res, structureIntensity, toneIntensity, 1.0);
}

public Cy3dgnePyramidTexel cy3dgneSamplePyramidBilinear(
    StructuredBuffer<Cy3dgnePyramidTexel> level,
    uint w,
    uint h,
    float u,
    float v)
{
    float fx = clamp(u, 0.0, 1.0) * float(w) - 0.5;
    float fy = clamp(v, 0.0, 1.0) * float(h) - 0.5;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    uint cx0 = uint(clamp(x0, 0, int(w) - 1));
    uint cx1 = uint(clamp(x0 + 1, 0, int(w) - 1));
    uint cy0 = uint(clamp(y0, 0, int(h) - 1));
    uint cy1 = uint(clamp(y0 + 1, 0, int(h) - 1));

    Cy3dgnePyramidTexel t00 = level[cy0 * w + cx0];
    Cy3dgnePyramidTexel t10 = level[cy0 * w + cx1];
    Cy3dgnePyramidTexel t01 = level[cy1 * w + cx0];
    Cy3dgnePyramidTexel t11 = level[cy1 * w + cx1];

    Cy3dgnePyramidTexel o;
    o.meanColorDepth = lerp(lerp(t00.meanColorDepth, t10.meanColorDepth, tx),
                            lerp(t01.meanColorDepth, t11.meanColorDepth, tx), ty);
    o.sssColorWeight = lerp(lerp(t00.sssColorWeight, t10.sssColorWeight, tx),
                            lerp(t01.sssColorWeight, t11.sssColorWeight, tx), ty);
    o.meanNormalGrad = lerp(lerp(t00.meanNormalGrad, t10.meanNormalGrad, tx),
                            lerp(t01.meanNormalGrad, t11.meanNormalGrad, tx), ty);
    return o;
}

public void cy3dgnePackPyramidLevelFeatures(
    uint baseOff,
    float d,
    float denomD,
    bool isSss,
    Cy3dgnePyramidTexel t,
    Cy3dgnePyramidTexel colT,
    inout float feat[CY3DGNE_FEATURE_DIM])
{
    feat[baseOff + 0u] = cy3dgneHdrLogCompress(colT.meanColorDepth.x);
    feat[baseOff + 1u] = cy3dgneHdrLogCompress(colT.meanColorDepth.y);
    feat[baseOff + 2u] = cy3dgneHdrLogCompress(colT.meanColorDepth.z);
    feat[baseOff + 3u] = clamp(((d - t.meanColorDepth.w) / denomD) * 2.5, -1.0, 1.0);
    feat[baseOff + 4u] = t.meanNormalGrad.w;
    float nLen = length(t.meanNormalGrad.xyz);
    feat[baseOff + 5u] = clamp(1.0 - nLen, 0.0, 1.0);

    if (isSss && t.sssColorWeight.w > 1e-4) {
        float invW = 1.0 / t.sssColorWeight.w;
        feat[baseOff + 6u] = cy3dgneHdrLogCompress(t.sssColorWeight.x * invW);
        feat[baseOff + 7u] = cy3dgneHdrLogCompress(t.sssColorWeight.y * invW);
        feat[baseOff + 8u] = cy3dgneHdrLogCompress(t.sssColorWeight.z * invW);
    } else {
        feat[baseOff + 6u] = 0.0;
        feat[baseOff + 7u] = 0.0;
        feat[baseOff + 8u] = 0.0;
    }
}

// Inputs without invalid values: col = cy3dgneExposed(), albR = cy3dgneSanitizeAlbedoRoughness(),
// normM = cy3dgneSanitizeNormalMetallic(), d = cy3dgneDepthMeters().
public void cy3dgneExtractPixelFeatures(
    uint x, uint y,
    uint width, uint height,
    uint w1, uint h1,
    uint w2, uint h2,
    uint w3, uint h3,
    float4 col,
    float4 albR,
    float4 normM,
    float d,
    uint matId,
    float4 l0,
    StructuredBuffer<Cy3dgnePyramidTexel> pyr1,
    StructuredBuffer<Cy3dgnePyramidTexel> pyr2,
    StructuredBuffer<Cy3dgnePyramidTexel> pyr3,
    out float feat[CY3DGNE_FEATURE_DIM])
{
    bool isSss = cy3dgneIsSssMaterial(matId);

    feat[0] = cy3dgneHdrLogCompress(col.x);
    feat[1] = cy3dgneHdrLogCompress(col.y);
    feat[2] = cy3dgneHdrLogCompress(col.z);
    feat[3] = cy3dgneHdrLogCompress(cy3dgneRgbLuma(col.rgb));

    feat[4] = clamp(albR.x, 0.0, 1.0);
    feat[5] = clamp(albR.y, 0.0, 1.0);
    feat[6] = clamp(albR.z, 0.0, 1.0);
    feat[7] = clamp(albR.w, 0.0, 1.0);
    feat[8] = clamp(normM.w, 0.0, 1.0);

    feat[9]  = clamp(normM.x, -1.0, 1.0);
    feat[10] = clamp(normM.y, -1.0, 1.0);
    feat[11] = clamp(normM.z, -1.0, 1.0);
    feat[12] = 1.0 / (1.0 + max(d, 0.0));

    [ForceUnroll]
    for (uint m = 0u; m < CY3DGNE_MATERIAL_COUNT; ++m) {
        feat[13u + m] = (matId == m) ? 1.0 : 0.0;
    }

    feat[18] = l0.x;
    feat[19] = l0.y;
    feat[20] = l0.z;

    float u = (float(x) + 0.5) / float(width);
    float v = (float(y) + 0.5) / float(height);
    float denomD = max(d, 0.05);

    Cy3dgnePyramidTexel p1 = cy3dgneSamplePyramidBilinear(pyr1, w1, h1, u, v);
    cy3dgnePackPyramidLevelFeatures(21u, d, denomD, isSss, p1, p1, feat);

    Cy3dgnePyramidTexel p2 = cy3dgneSamplePyramidBilinear(pyr2, w2, h2, u, v);
    cy3dgnePackPyramidLevelFeatures(30u, d, denomD, isSss, p2, p2, feat);

    Cy3dgnePyramidTexel p3 = cy3dgneSamplePyramidBilinear(pyr3, w3, h3, u, v);
    float dirU = clamp(u + normM.x * (2.5 / float(w3)), 0.0, 1.0);
    float dirV = clamp(v - normM.y * (2.5 / float(h3)), 0.0, 1.0);
    Cy3dgnePyramidTexel p3Dir = cy3dgneSamplePyramidBilinear(pyr3, w3, h3, dirU, dirV);
    cy3dgnePackPyramidLevelFeatures(39u, d, denomD, isSss, p3, p3Dir, feat);
}

// Same inputs as cy3dgneExtractPixelFeatures()
public Cy3dgneResidualPacket cy3dgneComputeAnalyticalResiduals(
    float feat[CY3DGNE_FEATURE_DIM],
    float4 baseColorHDR,
    float4 albedoRoughness,
    float4 normalMetallic,
    uint matId,
    Cy3dgneResidualBounds bounds)
{
    if (baseColorHDR.w <= 0.0) {
        return cy3dgneIdentityResidual(0.0);
    }

    float cav0 = max(feat[20], 0.0);
    float cav1 = max(feat[24], 0.0);
    float cav2 = max(feat[33], 0.0);
    float nvar0 = feat[19];
    float nvar1 = feat[26];
    float nvar2 = feat[35];

    float occ = clamp(0.50 * cav0 + 0.45 * cav1 + 0.35 * cav2 +
                      0.30 * nvar0 + 0.25 * nvar1 + 0.20 * nvar2, 0.0, 0.75);
    // ClampOr: whatever the inputs of a direct caller, the residuals are finite and bounded, as the ones of
    // cy3dgneDecodeBoundedResiduals().
    float cAo = cy3dgneClampOr(1.0 - 0.65 * occ, bounds.cAoMin, bounds.cAoMax, 1.0);

    float3 dS = float3(0.0, 0.0, 0.0);
    float nz = clamp(abs(normalMetallic.z), 0.0, 1.0);
    float fresnel = (1.0 - nz) * (1.0 - nz) * (1.0 - nz);
    float lum = cy3dgneRgbLuma(baseColorHDR.rgb);

    if (matId == CY3DGNE_MAT_FABRIC) {
        float sheen = 0.14 * fresnel * (0.25 + lum);
        dS = sheen * (0.5 + 0.5 * albedoRoughness.rgb);
    } else if (matId == CY3DGNE_MAT_METAL) {
        float specBoost = 0.12 * (1.0 - albedoRoughness.w) * (0.3 * fresnel + 0.5 * nvar0);
        dS = specBoost * albedoRoughness.rgb;
    }
    dS = cy3dgneClampOr(dS, -bounds.maxStructDelta, bounds.maxStructDelta, 0.0);

    static const float kLog17 = 2.833213344;
    float3 p2 = max(exp(clamp(float3(feat[30], feat[31], feat[32]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
    float3 p3 = max(exp(clamp(float3(feat[39], feat[40], feat[41]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
    float diffuseScale = (1.0 - normalMetallic.w) * 0.20;
    float3 dB = cy3dgneClampOr((0.35 * p2 + 0.65 * p3) * diffuseScale, -bounds.maxBounceDelta, bounds.maxBounceDelta, 0.0);

    float3 dSss = float3(0.0, 0.0, 0.0);
    if (cy3dgneIsSssMaterial(matId)) {
        float3 s2 = max(exp(clamp(float3(feat[36], feat[37], feat[38]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
        float3 s3 = max(exp(clamp(float3(feat[45], feat[46], feat[47]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
        float3 sss = 0.45 * s2 + 0.55 * s3;
        float wrap = clamp(0.45 + 0.55 * (1.0 - nz), 0.0, 1.0);
        if (matId == CY3DGNE_MAT_SKIN) {
            dSss = float3(0.34, 0.14, 0.07) * wrap * max(sss - 0.35 * baseColorHDR.rgb, 0.0);
        } else {
            dSss = float3(0.18, 0.32, 0.08) * wrap * max(sss - 0.30 * baseColorHDR.rgb, 0.0);
        }
        dSss = cy3dgneClampOr(dSss, -bounds.maxSssDelta, bounds.maxSssDelta, 0.0);
    }

    float lumDelta = tanh((feat[3] - 0.35) * 1.5);
    float gTone = cy3dgneClampOr(1.0 + 0.05 * lumDelta, bounds.gToneMin, bounds.gToneMax, 1.0);

    Cy3dgneResidualPacket p;
    p.r0 = float4(cAo, dS.x, dS.y, dS.z);
    p.r1 = float4(dB.x, dB.y, dB.z, gTone);
    p.r2 = float4(dSss.x, dSss.y, dSss.z, gTone);
    p.r3 = float4(gTone, 1.0, 0.0, 0.0);
    return p;
}
