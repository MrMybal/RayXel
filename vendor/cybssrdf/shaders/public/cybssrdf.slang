// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module for CyBSSRDF (Neural Shape-Adaptive BSSRDF on CyNNL 0.4.0).
// Supports:
//   - Physical optical helpers (Chiang albedo mapping, exact dielectric Fresnel, Snell, Henyey-Greenstein)
//   - Analytical calibration geometries & exact interior ray-boundary intersection
//   - 16-float dimensionless LocalSurfaceQuery feature packing (exact parity with C++20)
//   - 2-lobe elliptic spatial mixture decoding, PDF, Box-Muller sampling (Mode 1: PathTraceSurrogate)
//   - Backlit translucency & multi-radius chromatic filter weights (Mode 2: RealTimeEval)
//   - Christensen-Burley Normalized Diffusion analytical fallback
//   - Single-call inline neural evaluation via cynnlEvalInline (BDA CynnlInlineAddresses or CynnlInlineBuffers)

module cybssrdf;

__exported import cynnl;

public static const float CYBSSRDF_PI = 3.14159265358979323846;
public static const float CYBSSRDF_TWO_PI = 6.28318530717958647692;
public static const float CYBSSRDF_INV_TWO_PI = 0.15915494309189533577;

public static const uint CYBSSRDF_FEATURE_DIM = 16u;
public static const uint CYBSSRDF_OUTPUT_DIM = 16u;
public static const uint CYBSSRDF_NUM_LOBES = 2u;

public static const uint CYBSSRDF_SHAPE_SEMI_INFINITE = 0u;
public static const uint CYBSSRDF_SHAPE_THIN_SLAB     = 1u;
public static const uint CYBSSRDF_SHAPE_SPHERE        = 2u;
public static const uint CYBSSRDF_SHAPE_THIN_WEDGE    = 3u;
public static const uint CYBSSRDF_SHAPE_CYLINDER      = 4u;

public static const uint CYBSSRDF_MAT_SKIN      = 0u;
public static const uint CYBSSRDF_MAT_WAX       = 1u;
public static const uint CYBSSRDF_MAT_MARBLE    = 2u;
public static const uint CYBSSRDF_MAT_JADE      = 3u;
public static const uint CYBSSRDF_MAT_LEAF      = 4u;
public static const uint CYBSSRDF_MAT_UNIVERSAL = 255u;

// All the lengths of a query (mean free paths, thicknesses, radii) share one unit and curvatures use its
// inverse. A unit is given as its number in one metre (see kDefaultUnitsPerMeter in optical.hpp).
public static const float CYBSSRDF_METER_UNITS      = 1.0;
public static const float CYBSSRDF_CENTIMETER_UNITS = 100.0;
public static const float CYBSSRDF_MILLIMETER_UNITS = 1000.0;
public static const float CYBSSRDF_DEFAULT_UNITS_PER_METER = CYBSSRDF_CENTIMETER_UNITS;

// Guards divisions by a zero length, in any unit (kMinLength in optical.hpp)
public static const float CYBSSRDF_MIN_LENGTH = 1e-18;
// Thickness of a surface with nothing behind it (kInfiniteThickness in geometry.hpp)
public static const float CYBSSRDF_INFINITE_THICKNESS = 1e30;

// 32-byte POD matching cybssrdf::OpticalParams
public struct CyBssrdfOpticalParams {
    public float3 diffuseAlbedo;
    public float anisotropy;
    public float3 meanFreePath;
    public float ior;
};

// 32-byte POD matching cybssrdf::GeometryParams
public struct CyBssrdfGeometryParams {
    public uint shape;
    public float radius;
    public float thickness;
    public float wedgeSlope;
    public float pad0;
    public float pad1;
    public float pad2;
    public float pad3;
};

public struct CyBssrdfLocalGeometry {
    public float kappa1;
    public float kappa2;
    public float thickness;
    public float thicknessAvg;
};

public struct CyBssrdfSurfaceQuery {
    public CyBssrdfOpticalParams optical;
    public CyBssrdfLocalGeometry geom;
    public float3 viewLocal;
};

public struct CyBssrdfDecodeConstants {
    public float piMin;
    public float sigmaMin;
    public float deltaMax;
    public float energyCap;
};

// Constants stored in the model file (VkBssrdfSession::decodeConstants). energyCap only matters for training.
public CyBssrdfDecodeConstants cybssrdfMakeDecodeConstants(float piMin, float sigmaMin, float deltaMax) {
    CyBssrdfDecodeConstants dc;
    dc.piMin = piMin;
    dc.sigmaMin = sigmaMin;
    dc.deltaMax = deltaMax;
    dc.energyCap = 0.995;
    return dc;
}

// Those of cybssrdf-bake. Only valid for models baked with them.
public CyBssrdfDecodeConstants cybssrdfDefaultDecodeConstants() {
    CyBssrdfDecodeConstants dc;
    dc.piMin = 0.05;
    dc.sigmaMin = 0.05;
    dc.deltaMax = 2.0;
    dc.energyCap = 0.995;
    return dc;
}

public struct CyBssrdfSpatialLobe {
    public float weight;
    public float sigmaX;
    public float sigmaY;
    public float deltaX;
};

public struct CyBssrdfDecodedParams {
    public CyBssrdfSpatialLobe lobe0;
    public CyBssrdfSpatialLobe lobe1;
    public float3 frontReflectance;
    public float3 backlitTransmittance;
    public float3 farLobeFraction;
};

public struct CyBssrdfPathTraceSample {
    public float2 tangentOffsetWorld;
    public float pdfWorld;
    public float3 frontTransmittance;
    public float3 backlitTransmittance;
    public float backlitSelectProb;
    public bool sampleBacklit;
};

public struct CyBssrdfRealTimeResult {
    public float3 frontReflectance;
    public float3 backlitTransmittance;
    public float3 lobe0WeightRgb;
    public float3 lobe1WeightRgb;
    public float2 lobe0RadiusWorld;
    public float2 lobe1RadiusWorld;
    public float lobe0ShiftWorld;
    public float lobe1ShiftWorld;
};

// 64-byte POD matching cybssrdf::BssrdfTrainTarget
public struct CyBssrdfTrainTarget {
    public float targetFrontR;
    public float targetFrontG;
    public float targetFrontB;
    public float entryU;
    public float targetBackR;
    public float targetBackG;
    public float targetBackB;
    public float entryV;
    public float targetFarR;
    public float targetFarG;
    public float targetFarB;
    public float entryWeight;
    public float meanRadius;
    public float survivalRate;
    public float pad0;
    public float pad1;
};

public struct CyBssrdfBoundaryHit {
    public bool hit;
    public float t;
    public float3 position;
    public float3 outwardNormal;
};

// ---------------------------------------------------------------------------
// Math & Optical helpers
// ---------------------------------------------------------------------------
public float cybssrdfSigmoid(float x) {
    if (x >= 0.0) {
        float e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    float e = exp(x);
    return e / (1.0 + e);
}

public float cybssrdfSoftplus(float x) {
    float ax = abs(x);
    return max(x, 0.0) + log(1.0 + exp(-ax));
}

public float cybssrdfLuminance(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

public float cybssrdfReferenceMfp(CyBssrdfOpticalParams opt) {
    return max(max(opt.meanFreePath.x, opt.meanFreePath.y), max(opt.meanFreePath.z, CYBSSRDF_MIN_LENGTH));
}

public void cybssrdfBuildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}

// Mean free paths in scene units: centimetres by default, otherwise pass the number of units in one metre
// (CYBSSRDF_METER_UNITS, CYBSSRDF_MILLIMETER_UNITS). Same table as getMaterialPreset in optical.cpp.
public CyBssrdfOpticalParams cybssrdfGetMaterialPreset(uint preset, float unitsPerMeter = CYBSSRDF_DEFAULT_UNITS_PER_METER) {
    CyBssrdfOpticalParams p;
    if (preset == CYBSSRDF_MAT_WAX) {
        p.diffuseAlbedo = float3(0.94, 0.87, 0.72);
        p.anisotropy = 0.65;
        p.meanFreePath = float3(1.40, 0.95, 0.52);
        p.ior = 1.44;
    } else if (preset == CYBSSRDF_MAT_MARBLE) {
        p.diffuseAlbedo = float3(0.88, 0.87, 0.85);
        p.anisotropy = 0.50;
        p.meanFreePath = float3(0.85, 0.72, 0.58);
        p.ior = 1.49;
    } else if (preset == CYBSSRDF_MAT_JADE) {
        p.diffuseAlbedo = float3(0.48, 0.78, 0.55);
        p.anisotropy = 0.60;
        p.meanFreePath = float3(0.45, 1.10, 0.55);
        p.ior = 1.61;
    } else if (preset == CYBSSRDF_MAT_LEAF) {
        p.diffuseAlbedo = float3(0.38, 0.76, 0.24);
        p.anisotropy = 0.72;
        p.meanFreePath = float3(0.18, 0.42, 0.10);
        p.ior = 1.42;
    } else {
        p.diffuseAlbedo = float3(0.83, 0.56, 0.44);
        p.anisotropy = 0.80;
        p.meanFreePath = float3(0.48, 0.17, 0.08);
        p.ior = 1.40;
    }
    p.meanFreePath *= unitsPerMeter / CYBSSRDF_CENTIMETER_UNITS;
    return p;
}

public float cybssrdfDiffuseToSingleScatterCh(float rho, float g) {
    if (rho >= 1.0) {
        return 1.0; // no absorption at all; the fit below ends at 0.9989
    }
    float r = clamp(rho, 0.001, 0.999);
    float alphaIso = clamp(1.0 - exp(-5.09406 * r + 2.61188 * r * r - 4.31805 * r * r * r), 0.001, 0.9995);
    float gc = clamp(g, -0.95, 0.95);
    float denom = max(1e-4, 1.0 - gc * (1.0 - alphaIso));
    return clamp(alphaIso / denom, 0.001, 0.9995);
}

public float3 cybssrdfDiffuseToSingleScatter(float3 rho, float g) {
    return float3(
        cybssrdfDiffuseToSingleScatterCh(rho.x, g),
        cybssrdfDiffuseToSingleScatterCh(rho.y, g),
        cybssrdfDiffuseToSingleScatterCh(rho.z, g)
    );
}

public float cybssrdfFresnelDielectric(float cosThetaI, float eta) {
    float cosI = clamp(cosThetaI, 0.0, 1.0);
    float sin2I = max(0.0, 1.0 - cosI * cosI);
    float invEta = 1.0 / max(eta, 1e-4);
    float sin2T = sin2I * invEta * invEta;
    if (sin2T >= 1.0) {
        return 1.0;
    }
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    float rParl = (eta * cosI - cosT) / max(1e-6, eta * cosI + cosT);
    float rPerp = (cosI - eta * cosT) / max(1e-6, cosI + eta * cosT);
    return clamp(0.5 * (rParl * rParl + rPerp * rPerp), 0.0, 1.0);
}

public bool cybssrdfRefract(float3 wi, float3 n, float eta, out float3 wt) {
    float cosI = dot(wi, n);
    if (cosI <= 0.0) {
        wt = float3(0.0, 0.0, -1.0);
        return false;
    }
    float invEta = 1.0 / max(eta, 1e-4);
    float sin2I = max(0.0, 1.0 - cosI * cosI);
    float sin2T = invEta * invEta * sin2I;
    if (sin2T >= 1.0) {
        wt = float3(0.0, 0.0, -1.0);
        return false;
    }
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    wt = normalize((-wi) * invEta + n * (invEta * cosI - cosT));
    return true;
}

public float3 cybssrdfSampleHG(float3 dir, float g, float u1, float u2) {
    float gc = clamp(g, -0.95, 0.95);
    float cosTheta;
    if (abs(gc) < 1e-3) {
        cosTheta = 1.0 - 2.0 * u1;
    } else {
        float sqrTerm = (1.0 - gc * gc) / max(1e-5, 1.0 + gc - 2.0 * gc * u1);
        cosTheta = clamp((1.0 + gc * gc - sqrTerm * sqrTerm) / (2.0 * gc), -1.0, 1.0);
    }
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = CYBSSRDF_TWO_PI * u2;
    float3 t, b;
    cybssrdfBuildOrthonormalBasis(dir, t, b);
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + dir * cosTheta);
}

// ---------------------------------------------------------------------------
// Analytical calibration geometries (exact match with geometry.cpp)
// ---------------------------------------------------------------------------
// Keeps the squares of the intersection code finite. The upper bound is flat for any mean free path.
float cybssrdfClampRadius(float radius) {
    return clamp(radius, CYBSSRDF_MIN_LENGTH, 1.0 / CYBSSRDF_MIN_LENGTH);
}

public CyBssrdfLocalGeometry cybssrdfDescribeGeometry(CyBssrdfGeometryParams geom) {
    CyBssrdfLocalGeometry d;
    d.kappa1 = 0.0;
    d.kappa2 = 0.0;
    d.thickness = CYBSSRDF_INFINITE_THICKNESS;
    d.thicknessAvg = CYBSSRDF_INFINITE_THICKNESS;
    if (geom.shape == CYBSSRDF_SHAPE_THIN_SLAB) {
        float h = max(geom.thickness, CYBSSRDF_MIN_LENGTH);
        d.thickness = h;
        d.thicknessAvg = 0.2 * h + 0.8 * (h / 0.8660254);
    } else if (geom.shape == CYBSSRDF_SHAPE_SPHERE) {
        float r = cybssrdfClampRadius(geom.radius);
        d.kappa1 = 1.0 / r;
        d.kappa2 = 1.0 / r;
        d.thickness = 2.0 * r;
        d.thicknessAvg = 0.2 * (2.0 * r) + 0.8 * (2.0 * r * 0.8660254);
    } else if (geom.shape == CYBSSRDF_SHAPE_THIN_WEDGE) {
        float h = max(geom.thickness, CYBSSRDF_MIN_LENGTH);
        float s = max(geom.wedgeSlope, 0.0);
        float c30 = 0.8660254;
        float s30 = 0.5;
        float tPx = (c30 - s * s30 > 1e-4) ? (h / (c30 - s * s30)) : (4.0 * h);
        float tNx = h / (c30 + s * s30);
        float tY = h / c30;
        d.thickness = h;
        d.thicknessAvg = 0.2 * (h + min(tPx, 4.0 * h) + tNx + 2.0 * tY);
    } else if (geom.shape == CYBSSRDF_SHAPE_CYLINDER) {
        float r = cybssrdfClampRadius(geom.radius);
        float c30 = 0.8660254;
        d.kappa1 = 1.0 / r;
        d.kappa2 = 0.0;
        d.thickness = 2.0 * r;
        d.thicknessAvg = 0.2 * (2.0 * r) + 0.4 * (2.0 * r * c30) + 0.4 * (2.0 * r / c30);
    }
    return d;
}

// `denom` > 0 when the ray heads out through the plane, `num` is the distance left before crossing it
void cybssrdfConsiderPlane(inout CyBssrdfBoundaryHit best, float3 origin, float3 dir,
                           float denom, float num, float3 outwardNormal) {
    if (denom > 0.0) {
        float t = max(num / denom, 0.0);
        if (t < best.t) {
            best.hit = true;
            best.t = t;
            best.position = origin + dir * t;
            best.outwardNormal = outwardNormal;
        }
    }
}

// Distance along a ray to the far side of a sphere (a = 1) or of a cylinder (see farRoot in geometry.cpp)
float cybssrdfFarRoot(float a, float b, float c) {
    float s = sqrt(max(b * b - a * c, 0.0));
    return max((b > 0.0) ? (-c / (b + s)) : ((s - b) / a), 0.0);
}

// Nearest boundary that the ray crosses outwards. There is no tolerance: when rounding left `origin` on that
// boundary or just beyond, the ray exits at t = 0.
public CyBssrdfBoundaryHit cybssrdfIntersectInterior(CyBssrdfGeometryParams geom, float3 origin, float3 dir) {
    CyBssrdfBoundaryHit best;
    best.hit = false;
    best.t = 1e30;
    best.position = float3(0.0, 0.0, 0.0);
    best.outwardNormal = float3(0.0, 0.0, 1.0);

    if (geom.shape == CYBSSRDF_SHAPE_SPHERE) {
        float r = cybssrdfClampRadius(geom.radius);
        float b = origin.x * dir.x + origin.y * dir.y + (origin.z + r) * dir.z;
        float c = origin.x * origin.x + origin.y * origin.y + origin.z * (origin.z + 2.0 * r);
        best.hit = true;
        best.t = cybssrdfFarRoot(1.0, b, c);
        best.position = origin + dir * best.t;
        best.outwardNormal = normalize(float3(best.position.x, best.position.y, best.position.z + r));
    } else if (geom.shape == CYBSSRDF_SHAPE_CYLINDER) {
        float r = cybssrdfClampRadius(geom.radius);
        float a = dir.x * dir.x + dir.z * dir.z;
        if (a > 1e-10) { // otherwise parallel to the axis
            float b = origin.x * dir.x + (origin.z + r) * dir.z;
            float c = origin.x * origin.x + origin.z * (origin.z + 2.0 * r);
            best.hit = true;
            best.t = cybssrdfFarRoot(a, b, c);
            best.position = origin + dir * best.t;
            best.outwardNormal = normalize(float3(best.position.x, 0.0, best.position.z + r));
        }
    } else {
        float h = max(geom.thickness, CYBSSRDF_MIN_LENGTH);
        cybssrdfConsiderPlane(best, origin, dir, dir.z, -origin.z, float3(0.0, 0.0, 1.0));
        if (geom.shape == CYBSSRDF_SHAPE_THIN_SLAB) {
            cybssrdfConsiderPlane(best, origin, dir, -dir.z, origin.z + h, float3(0.0, 0.0, -1.0));
        } else if (geom.shape == CYBSSRDF_SHAPE_THIN_WEDGE) {
            float s = max(geom.wedgeSlope, 0.0);
            float invNorm = 1.0 / sqrt(1.0 + s * s);
            float3 nBack = float3(-s * invNorm, 0.0, -invNorm);
            cybssrdfConsiderPlane(best, origin, dir, dot(nBack, dir), h * invNorm - dot(nBack, origin), nBack);
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// 16-float feature packing (exact match with features.cpp)
// ---------------------------------------------------------------------------
// 0 for a very thin object, 1 for one with nothing behind it. The upper bound keeps infinity / infinity out.
public float cybssrdfThicknessFeature(float thickness, float dRef) {
    float t = min(max(0.0, thickness), CYBSSRDF_INFINITE_THICKNESS);
    return t / (t + dRef);
}

public void cybssrdfPackFeatures(CyBssrdfSurfaceQuery q, out float inVec[CYNNL_MAX_HIDDEN]) {
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        inVec[i] = 0.0;
    }
    float dRef = cybssrdfReferenceMfp(q.optical);
    float invDRef = 1.0 / dRef;

    inVec[0] = clamp(q.optical.diffuseAlbedo.x, 0.0, 1.0);
    inVec[1] = clamp(q.optical.diffuseAlbedo.y, 0.0, 1.0);
    inVec[2] = clamp(q.optical.diffuseAlbedo.z, 0.0, 1.0);

    inVec[3] = clamp(q.optical.meanFreePath.x * invDRef, 0.0, 1.0);
    inVec[4] = clamp(q.optical.meanFreePath.y * invDRef, 0.0, 1.0);
    inVec[5] = clamp(q.optical.meanFreePath.z * invDRef, 0.0, 1.0);

    inVec[6] = clamp(q.optical.anisotropy, -0.95, 0.95);
    inVec[7] = clamp(q.optical.ior - 1.0, 0.0, 1.0);

    float k1d = clamp(q.geom.kappa1 * dRef, -10.0, 10.0);
    float k2d = clamp(q.geom.kappa2 * dRef, -10.0, 10.0);
    inVec[8]  = tanh(k1d);
    inVec[9]  = tanh(k2d);
    inVec[10] = tanh(0.5 * (k1d + k2d));

    inVec[11] = cybssrdfThicknessFeature(q.geom.thickness, dRef);
    inVec[12] = cybssrdfThicknessFeature(q.geom.thicknessAvg, dRef);

    float3 v = normalize(q.viewLocal);
    inVec[13] = clamp(v.z, 0.0, 1.0);
    inVec[14] = clamp(v.x, -1.0, 1.0);
    inVec[15] = clamp(v.y, -1.0, 1.0);
}

// ---------------------------------------------------------------------------
// Output decoding, Mode 1 (PathTraceSurrogate), Mode 2 (RealTimeEval), Burley
// ---------------------------------------------------------------------------
public CyBssrdfDecodedParams cybssrdfDecodeOutputs(float raw[CYNNL_MAX_HIDDEN], CyBssrdfDecodeConstants dc) {
    CyBssrdfDecodedParams p;
    float sPi = cybssrdfSigmoid(raw[0]);
    float pi0 = dc.piMin + (1.0 - 2.0 * dc.piMin) * sPi;
    float pi1 = 1.0 - pi0;

    p.lobe0.weight = pi0;
    p.lobe0.sigmaX = dc.sigmaMin + cybssrdfSoftplus(raw[1]);
    p.lobe0.sigmaY = dc.sigmaMin + cybssrdfSoftplus(raw[2]);
    p.lobe0.deltaX = dc.deltaMax * tanh(raw[3]);

    p.lobe1.weight = pi1;
    p.lobe1.sigmaX = dc.sigmaMin + cybssrdfSoftplus(raw[4]);
    p.lobe1.sigmaY = dc.sigmaMin + cybssrdfSoftplus(raw[5]);
    p.lobe1.deltaX = dc.deltaMax * tanh(raw[6]);

    float rR = cybssrdfSigmoid(raw[7]);
    float rG = cybssrdfSigmoid(raw[8]);
    float rB = cybssrdfSigmoid(raw[9]);
    p.frontReflectance = float3(rR, rG, rB);

    float tR = (1.0 - rR) * cybssrdfSigmoid(raw[10]);
    float tG = (1.0 - rG) * cybssrdfSigmoid(raw[11]);
    float tB = (1.0 - rB) * cybssrdfSigmoid(raw[12]);
    p.backlitTransmittance = float3(tR, tG, tB);

    p.farLobeFraction = float3(
        cybssrdfSigmoid(raw[13]),
        cybssrdfSigmoid(raw[14]),
        cybssrdfSigmoid(raw[15])
    );
    return p;
}

public float cybssrdfEvalLobePdfDimless(CyBssrdfSpatialLobe lobe, float2 u) {
    float sx = max(lobe.sigmaX, 1e-4);
    float sy = max(lobe.sigmaY, 1e-4);
    float dx = (u.x - lobe.deltaX) / sx;
    float dy = u.y / sy;
    return (CYBSSRDF_INV_TWO_PI / (sx * sy)) * exp(-0.5 * (dx * dx + dy * dy));
}

public float cybssrdfEvalMixturePdfDimless(CyBssrdfDecodedParams params, float2 u) {
    return params.lobe0.weight * cybssrdfEvalLobePdfDimless(params.lobe0, u)
         + params.lobe1.weight * cybssrdfEvalLobePdfDimless(params.lobe1, u);
}

public float3 cybssrdfEvalFrontProfileDimless(CyBssrdfDecodedParams params, float2 u) {
    float g0 = cybssrdfEvalLobePdfDimless(params.lobe0, u);
    float g1 = cybssrdfEvalLobePdfDimless(params.lobe1, u);
    return params.frontReflectance * ((1.0 - params.farLobeFraction) * g0 + params.farLobeFraction * g1);
}

public CyBssrdfPathTraceSample cybssrdfSamplePathTrace(
    CyBssrdfDecodedParams params,
    float referenceMfp,
    float u0, float u1, float u2, float u3)
{
    CyBssrdfPathTraceSample s;
    float d = max(referenceMfp, CYBSSRDF_MIN_LENGTH);
    CyBssrdfSpatialLobe lobe = (u0 < params.lobe0.weight) ? params.lobe0 : params.lobe1;

    float uu1 = clamp(u1, 1e-7, 1.0 - 1e-7);
    float r = sqrt(-2.0 * log(uu1));
    float phi = CYBSSRDF_TWO_PI * u2;
    float2 u = float2(lobe.deltaX + lobe.sigmaX * (r * cos(phi)),
                      lobe.sigmaY * (r * sin(phi)));

    s.tangentOffsetWorld = u * d;
    float pdfDimless = max(cybssrdfEvalMixturePdfDimless(params, u), 1e-12);
    s.pdfWorld = pdfDimless / (d * d);
    s.frontTransmittance = cybssrdfEvalFrontProfileDimless(params, u) / pdfDimless;
    s.backlitTransmittance = params.backlitTransmittance;

    float lumFront = max(cybssrdfLuminance(params.frontReflectance), 1e-5);
    float lumBack = max(cybssrdfLuminance(params.backlitTransmittance), 0.0);
    s.backlitSelectProb = clamp(lumBack / (lumFront + lumBack), 0.0, 0.95);
    s.sampleBacklit = (u3 < s.backlitSelectProb);
    return s;
}

public CyBssrdfRealTimeResult cybssrdfEvalRealTime(CyBssrdfDecodedParams params, float referenceMfp) {
    float d = max(referenceMfp, CYBSSRDF_MIN_LENGTH);
    CyBssrdfRealTimeResult r;
    r.frontReflectance = params.frontReflectance;
    r.backlitTransmittance = params.backlitTransmittance;
    r.lobe0WeightRgb = params.frontReflectance * (1.0 - params.farLobeFraction);
    r.lobe1WeightRgb = params.frontReflectance * params.farLobeFraction;
    r.lobe0RadiusWorld = float2(params.lobe0.sigmaX, params.lobe0.sigmaY) * d;
    r.lobe1RadiusWorld = float2(params.lobe1.sigmaX, params.lobe1.sigmaY) * d;
    r.lobe0ShiftWorld = params.lobe0.deltaX * d;
    r.lobe1ShiftWorld = params.lobe1.deltaX * d;
    return r;
}

// Christensen-Burley Normalized Diffusion analytical fallback (exact match with burley.cpp)
public float cybssrdfBurleyScaling(float rho) {
    float r = clamp(rho, 0.001, 0.999);
    float dm = r - 0.8;
    return max(0.05, 1.9 - r + 3.5 * dm * dm);
}

public CyBssrdfDecodedParams cybssrdfEvalBurley(CyBssrdfSurfaceQuery q) {
    float3 rho = clamp(q.optical.diffuseAlbedo, 0.001, 0.999);
    float3 bd = float3(
        max(q.optical.meanFreePath.x, CYBSSRDF_MIN_LENGTH) / cybssrdfBurleyScaling(rho.x),
        max(q.optical.meanFreePath.y, CYBSSRDF_MIN_LENGTH) / cybssrdfBurleyScaling(rho.y),
        max(q.optical.meanFreePath.z, CYBSSRDF_MIN_LENGTH) / cybssrdfBurleyScaling(rho.z)
    );
    float dRef = cybssrdfReferenceMfp(q.optical);
    float dMax = max(max(bd.x, bd.y), max(bd.z, CYBSSRDF_MIN_LENGTH));
    float dMin = min(min(bd.x, bd.y), bd.z);

    CyBssrdfDecodedParams p;
    p.lobe0.weight = 0.35;
    p.lobe0.sigmaX = max(0.05, (0.85 * dMin) / dRef);
    p.lobe0.sigmaY = p.lobe0.sigmaX;
    p.lobe0.deltaX = 0.0;

    p.lobe1.weight = 0.65;
    p.lobe1.sigmaX = max(0.10, (2.20 * dMax) / dRef);
    p.lobe1.sigmaY = p.lobe1.sigmaX;
    p.lobe1.deltaX = 0.0;

    float cosO = clamp(q.viewLocal.z, 0.0, 1.0);
    float t12 = 1.0 - cybssrdfFresnelDielectric(cosO, q.optical.ior);
    float thick = min(max(q.geom.thickness, 0.0), CYBSSRDF_INFINITE_THICKNESS);

    float3 front = clamp(rho * t12, 0.0, 0.99);
    float3 rawBack = rho * t12 * 0.20 * exp(-thick / max(q.optical.meanFreePath, float3(CYBSSRDF_MIN_LENGTH)));
    p.frontReflectance = front;
    p.backlitTransmittance = min(rawBack, float3(0.995) - front);
    p.farLobeFraction = clamp(float3(0.15) + 0.70 * clamp(bd / dMax, 0.0, 1.0), 0.05, 0.95);
    return p;
}

// Compact register-friendly FP16 MLP evaluator for CyBSSRDF's Identity(16) topology
// (inputDim=16, hiddenWidth <= 48, outputDim=16). Reads the exact same CyNNL CynnlLayerDesc
// and FP16 weight buffers as cynnlEvalInlineFp16 without 128-wide stack arrays or unused encodings.
void cybssrdfMlpFp16Compact<TLayers : ICynnlArray<CynnlLayerDesc>, TMlpFp16 : ICynnlBytes>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TLayers gLayers,
    TMlpFp16 gMlpFp16,
    float inVec[16],
    out float outVec[16])
{
    float cur[48];
    float nxt[48];
    [unroll] for (uint i = 0u; i < 16u; ++i) { cur[i] = inVec[i]; }
    uint netOff = cynnlInlineMlpParamOffset(desc, networkId);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);

    for (uint l = 0u; l < desc.numLayers; ++l) {
        CynnlLayerDesc ld = gLayers[l];
        uint wBase = netOff + ld.weightOffset;
        uint bBase = netOff + ld.biasOffset;
        uint inD = ld.inDim;
        uint outD = ld.outDim;
        for (uint o = 0u; o < outD; ++o) {
            float acc = (ld.useBias != 0u) ? cynnlLoadHalfAsFloat(gMlpFp16, bBase + o) : 0.0;
            uint rowBase = wBase + o * inD;
            for (uint i = 0u; i < inD; i += 2u) {
                float2 w2 = cynnlLoadHalf2AsFloat2(gMlpFp16, rowBase + i);
                acc += w2.x * cur[i] + w2.y * cur[i + 1u];
            }
            nxt[o] = cynnlActivateForward(ld.activation, acc, ap);
        }
        for (uint o = 0u; o < outD; ++o) {
            cur[o] = nxt[o];
        }
    }
    [unroll] for (uint o = 0u; o < 16u; ++o) { outVec[o] = cur[o]; }
}

public interface ICybssrdfInlineFp16Net {
    public void cybssrdfEvalFp16Compact(CynnlInlineEvalDesc desc, uint networkId,
                                        float in16[16], out float out16[16]);
}

public extension CynnlInlineAddresses : ICybssrdfInlineFp16Net {
    public void cybssrdfEvalFp16Compact(CynnlInlineEvalDesc desc, uint networkId,
                                        float in16[16], out float out16[16]) {
        cybssrdfMlpFp16Compact(desc, networkId,
                               CynnlArrayAt<CynnlLayerDesc>(mlpLayers),
                               CynnlBytesAt(mlpFp16),
                               in16, out16);
    }
}

public extension CynnlInlineBuffers : ICybssrdfInlineFp16Net {
    public void cybssrdfEvalFp16Compact(CynnlInlineEvalDesc desc, uint networkId,
                                        float in16[16], out float out16[16]) {
        cybssrdfMlpFp16Compact(desc, networkId, mlpLayers, mlpFp16, in16, out16);
    }
}

// Inline neural evaluation (FP16 baseline; generic so cybssrdf_coopvec non-generic overloads win).
// Uses CyBSSRDF's compact Identity(16) MLP evaluator over CyNNL 0.4.0 CynnlInlineAddresses /
// CynnlInlineBuffers (avoids 128-wide stack SROA blowups on AMD LLVM shader compilers while
// maintaining exact FP16 parity with CyNNL's GpuFp16 backend).
public void cybssrdfEvalRawInline<TNet : ICybssrdfInlineFp16Net>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TNet net,
    float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN])
{
    float in16[16];
    float out16[16];
    [unroll] for (uint i = 0u; i < 16u; ++i) { in16[i] = inVec[i]; }
    net.cybssrdfEvalFp16Compact(desc, networkId, in16, out16);
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
        outVec[i] = (i < 16u) ? out16[i] : 0.0;
    }
}

public CyBssrdfDecodedParams cybssrdfEvalInline<TNet : ICybssrdfInlineFp16Net>(
    CynnlInlineEvalDesc desc,
    uint networkId,
    TNet net,
    CyBssrdfSurfaceQuery query,
    CyBssrdfDecodeConstants dc)
{
    float inFull[CYNNL_MAX_HIDDEN];
    cybssrdfPackFeatures(query, inFull);
    float in16[16];
    float out16[16];
    [unroll] for (uint i = 0u; i < 16u; ++i) { in16[i] = inFull[i]; }
    net.cybssrdfEvalFp16Compact(desc, networkId, in16, out16);
    float outFull[CYNNL_MAX_HIDDEN];
    [unroll] for (uint i = 0u; i < 16u; ++i) { outFull[i] = out16[i]; }
    return cybssrdfDecodeOutputs(outFull, dc);
}
