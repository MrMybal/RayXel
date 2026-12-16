module RayXelScene;

import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.material.OpenPbrBsdf;

// Matches rayxel::scene::GpuCamera (128 bytes)
public struct GpuCamera {
    public float4 originAndNear;
    public float4 forwardAndFar;
    public float4 rightAndTanHalfX;
    public float4 upAndTanHalfY;
    public float4 dofParams;          // x=apertureRadius, y=focusDistance, z=exposure
    public float4 prevCameraDelta;    // prevCameraWorld - curCameraWorld
    public float4 prevForwardAndTanX;
    public float4 prevUpAndTanY;
};

// Matches rayxel::scene::GpuVertex (48 bytes)
public struct GpuVertex {
    public float3 position;
    public float u;
    public float3 normal;
    public float v;
    public float4 tangent; // w == 0 => no explicit tangent
};

// Matches rayxel::scene::GpuMesh (32 bytes)
public struct GpuMesh {
    public GpuVertex* vertices;
    public uint* indices;
    public uint* triMaterials;
    public uint vertexCount;
    public uint triangleCount;
};

// Matches rayxel::scene::GpuInstance (208 bytes)
public struct GpuInstance {
    public Mat4Col modelMatrix;
    public Mat4Col invModelMatrix;
    public Mat4Col prevModelMatrix;
    public uint meshIndex;
    public uint materialIndex;
    public uint objectId;
    public uint flags;
};

// Matches rayxel::scene::GpuLight (96 bytes)
public struct GpuLight {
    public float4 posAndType;         // xyz = cam-rel pos, w = asfloat(type)
    public float4 dirAndRadius;       // xyz = unit dir, w = radius / angularRadius
    public float4 colorAndIntensity;  // rgb = color, w = intensity
    public float4 tangentAndWidth;    // xyz = U axis, w = width
    public float4 bitangentAndHeight; // xyz = V axis, w = height
    public float4 extra;              // x = spotInnerCos, y = spotOuterCos, z = twoSided, w = lightGroup
};

public static const uint kLightDirectional = 0u;
public static const uint kLightPoint = 1u;
public static const uint kLightAreaRect = 2u;
public static const uint kLightSpot = 3u;

// Matches rayxel::scene::GpuEnvironment (64 bytes)
public struct GpuEnvironment {
    public float4 zenithAndIntensity;
    public float4 horizonAndRot;
    public float4 groundAndPad;
    public uint hdriTexIndex;
    public uint hdriSamplerIndex;
    public uint flags;
    public uint pad0;
};

public float3 evalEnvironment(GpuEnvironment env, float3 dir) {
    float3 d = normalize(dir);
    if (env.hdriTexIndex != 0xFFFFFFFFu && env.hdriSamplerIndex != 0xFFFFFFFFu) {
        float phi = atan2(d.z, d.x) + env.horizonAndRot.w;
        float u = frac(phi * (0.5 * kInvPi) + 0.5);
        float v = acos(clamp(d.y, -1.0, 1.0)) * kInvPi;
        return sampleBindless2D(env.hdriTexIndex, env.hdriSamplerIndex, float2(u, v)).rgb *
               env.zenithAndIntensity.w;
    }
    float t = clamp(d.y, -1.0, 1.0);
    float3 col = (t >= 0.0)
        ? lerp(env.horizonAndRot.xyz, env.zenithAndIntensity.xyz, pow(t, 0.6))
        : lerp(env.horizonAndRot.xyz, env.groundAndPad.xyz, pow(-t, 0.5));
    return col * env.zenithAndIntensity.w;
}

public struct LightSample {
    public float3 wi;        // unit direction from shading point to light
    public float dist;       // distance to light (shadow ray tmax)
    public float3 radiance;  // Le / pdf (already divided by solid-angle PDF and light-pick PDF)
    public float pdf;        // solid-angle PDF
    public bool valid;
};

// The wavefront integrator samples finite point lights as luminous spheres.
// A sphere at distance d covers a cone with sin(thetaMax) = r/d. Use the
// rationalized solid angle to avoid cancellation for small apparent radii.
public bool isSphereLight(GpuLight l) {
    return asuint(l.posAndType.w) == kLightPoint && l.dirAndRadius.w > 1e-4;
}

float sphereConeExtent(float radius, float dist2) {
    float sin2 = saturate(radius * radius / dist2);
    return sin2 / (1.0 + sqrt(1.0 - sin2));
}

public LightSample sampleLight(GpuLight l, float3 p, float2 u, uint lightCount, bool sphereLights = false) {
    LightSample s;
    s.wi = float3(0.0, 1.0, 0.0);
    s.dist = 0.0;
    s.radiance = float3(0.0);
    s.pdf = 0.0;
    s.valid = false;

    uint type = asuint(l.posAndType.w);
    float3 col = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
    float invPickPdf = float(max(lightCount, 1u));

    if (type == kLightDirectional) {
        float3 baseDir = normalize(-l.dirAndRadius.xyz);
        float angRad = max(l.dirAndRadius.w, 0.0);
        if (angRad > 1e-4) {
            float3 t, b;
            buildOrthonormalBasis(baseDir, t, b);
            float cosMax = cos(angRad);
            float cosT = lerp(cosMax, 1.0, u.x);
            float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            float phi = kTwoPi * u.y;
            s.wi = normalize(t * (cos(phi) * sinT) + b * (sin(phi) * sinT) + baseDir * cosT);
            s.pdf = 1.0 / max(kTwoPi * (1.0 - cosMax), 1e-7);
        } else {
            s.wi = baseDir;
            s.pdf = 1.0;
        }
        s.dist = 1e5;
        s.radiance = col * invPickPdf;
        s.valid = true;
        return s;
    }

    if (type == kLightPoint || type == kLightSpot) {
        float3 toL = l.posAndType.xyz - p;
        float dist2 = dot(toL, toL);
        if (dist2 < 1e-8) return s;
        float dist = sqrt(dist2);
        float3 dirToL = toL / dist;

        float spotAtten = 1.0;
        if (type == kLightSpot) {
            float cosA = dot(-dirToL, normalize(l.dirAndRadius.xyz));
            spotAtten = smoothstep(l.extra.y, l.extra.x, cosA);
            if (spotAtten <= 1e-5) return s;
        }

        if (sphereLights && isSphereLight(l)) {
            float radius = l.dirAndRadius.w;
            if (dist <= radius) return s; // outward-only emitter
            float extent = sphereConeExtent(radius, dist2);
            float h = u.x * extent;
            float sin2 = h * (2.0 - h);
            float phi = kTwoPi * u.y;
            float3 t, b;
            buildOrthonormalBasis(dirToL, t, b);
            s.wi = normalize(dirToL * (1.0 - h) + (t * cos(phi) + b * sin(phi)) * sqrt(sin2));
            float hit = dist * (1.0 - h) - sqrt(max(radius * radius - dist2 * sin2, 0.0));
            s.dist = max(hit - 1e-4, 1e-4);
            s.pdf = 1.0 / (kTwoPi * extent);
            // Intensity = projected area * emitted radiance.
            s.radiance = col * (invPickPdf / (kPi * radius * radius * s.pdf));
            s.valid = true;
            return s;
        }

        // Optional finite-radius jitter for soft shadows
        float rad = max(l.dirAndRadius.w, 0.0);
        float3 samplePos = l.posAndType.xyz;
        if (rad > 1e-4 && dist > rad * 1.1) {
            float3 t, b;
            buildOrthonormalBasis(dirToL, t, b);
            float r = sqrt(u.x) * rad;
            float phi = kTwoPi * u.y;
            samplePos += (t * cos(phi) + b * sin(phi)) * r;
            toL = samplePos - p;
            dist2 = dot(toL, toL);
            dist = sqrt(max(dist2, 1e-8));
            dirToL = toL / dist;
        }

        s.wi = dirToL;
        s.dist = max(dist - 1e-3, 1e-4);
        s.pdf = 1.0;
        s.radiance = (col * spotAtten / max(dist2, 1e-4)) * invPickPdf;
        s.valid = true;
        return s;
    }

    if (type == kLightAreaRect) {
        float w = max(l.tangentAndWidth.w, 1e-4);
        float h = max(l.bitangentAndHeight.w, 1e-4);
        float area = w * h;
        float3 lightPos = l.posAndType.xyz
            + l.tangentAndWidth.xyz * ((u.x - 0.5) * w)
            + l.bitangentAndHeight.xyz * ((u.y - 0.5) * h);
        float3 toL = lightPos - p;
        float dist2 = dot(toL, toL);
        if (dist2 < 1e-8) return s;
        float dist = sqrt(dist2);
        float3 wi = toL / dist;

        float3 lightN = normalize(l.dirAndRadius.xyz);
        float cosL = dot(lightN, -wi);
        if (l.extra.z > 0.5) cosL = abs(cosL);
        if (cosL <= 1e-5) return s;

        float pdfSolidAngle = dist2 / max(area * cosL, 1e-8);
        s.wi = wi;
        s.dist = max(dist - 2e-3, 1e-4);
        s.pdf = pdfSolidAngle;
        s.radiance = (col / max(pdfSolidAngle, 1e-8)) * invPickPdf;
        s.valid = true;
        return s;
    }

    return s;
}

public struct AreaLightHit {
    public bool hit;
    public float t;
    public float pdfSolidAngle;
    public float3 radiance;
};

// Analytical ray intersection against rectangle and optional sphere lights for exact two-way MIS and direct visibility.
public AreaLightHit intersectAreaLights(GpuLight* lights, uint lightCount, float3 ro, float3 rd, float tMax, bool sphereLights = false) {
    AreaLightHit best;
    best.hit = false;
    best.t = tMax;
    best.pdfSolidAngle = 0.0;
    best.radiance = float3(0.0);

    for (uint i = 0u; i < lightCount; ++i) {
        GpuLight l = lights[i];
        if (sphereLights && isSphereLight(l)) {
            float radius = l.dirAndRadius.w;
            float3 delta = l.posAndType.xyz - ro;
            float proj = dot(delta, rd);
            float3 perp = delta - proj * rd;
            float disc = radius * radius - dot(perp, perp);
            if (proj <= 0.0 || disc < 0.0) continue;
            float t = proj - sqrt(disc);
            if (t <= 1e-4 || t >= best.t) continue;
            best.hit = true;
            best.t = t;
            best.pdfSolidAngle = 1.0 / (kTwoPi * sphereConeExtent(radius, dot(delta, delta)));
            best.radiance = l.colorAndIntensity.rgb * (l.colorAndIntensity.w / (kPi * radius * radius));
            continue;
        }
        if (asuint(l.posAndType.w) != kLightAreaRect) continue;

        float3 n = normalize(l.dirAndRadius.xyz);
        float denom = dot(n, rd);
        bool twoSided = (l.extra.z > 0.5);
        // Ray traveling toward the emitting face has dot(n, rd) < 0
        if (!twoSided && denom >= -1e-6) continue;
        if (abs(denom) < 1e-6) continue;

        float t = dot(l.posAndType.xyz - ro, n) / denom;
        if (t <= 1e-4 || t >= best.t) continue;

        float3 hitP = ro + rd * t;
        float3 rel = hitP - l.posAndType.xyz;
        float w = max(l.tangentAndWidth.w, 1e-4);
        float h = max(l.bitangentAndHeight.w, 1e-4);
        float u = dot(rel, l.tangentAndWidth.xyz);
        float v = dot(rel, l.bitangentAndHeight.xyz);
        if (abs(u) > 0.5 * w || abs(v) > 0.5 * h) continue;

        float cosL = abs(denom);
        best.hit = true;
        best.t = t;
        best.pdfSolidAngle = (t * t) / max(w * h * cosL, 1e-8);
        best.radiance = l.colorAndIntensity.rgb * l.colorAndIntensity.w;
    }
    return best;
}
