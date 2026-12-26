module RayXelScene;

import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.material.OpenPbrBsdf;

// Matches rayxel::scene::GpuCamera (144 bytes)
public struct GpuCamera {
    public float4 originAndNear;
    public float4 forwardAndFar;
    public float4 rightAndTanHalfX;
    public float4 upAndTanHalfY;
    public float4 dofParams;          // x=apertureRadius, y=focusDistance, z=exposure
    public float4 prevCameraDelta;    // prevCameraWorld - curCameraWorld
    public float4 prevForwardAndTanX;
    public float4 prevUpAndTanY;
    public float4 prevOrigin;
};

// Only the hardware query uses TLAS coordinates. Keep the path, reservoirs,
// lights, lens and neural inputs camera-relative even when the BVH is reused.
public RayDesc tlasRay(RayDesc ray, float3 cameraInTlas) {
    ray.Origin += cameraInTlas;
    return ray;
}

public float3 cameraPoint(Mat4Col model, float3 localPos, float3 cameraInTlas) {
    model.c3.xyz -= cameraInTlas;
    return mulMat4Point(model, localPos);
}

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

// Matches rayxel::scene::GpuLight (112 bytes)
public struct GpuLight {
    public float4 posAndType;         // xyz = cam-rel pos, w = asfloat(type)
    public float4 dirAndRadius;       // xyz = unit dir, w = radius / angularRadius
    public float4 colorAndIntensity;  // rgb = color, w = intensity
    public float4 tangentAndWidth;    // xyz = U axis, w = width
    public float4 bitangentAndHeight; // xyz = V axis, w = height
    public float4 extra;              // x = spotInnerCos, y = spotOuterCos, z = twoSided, w = lightGroup
    public float4 transport;          // indirect scale, inverse range squared, shadows, camera visibility
};

public static const uint kLightDirectional = 0u;
public static const uint kLightPoint = 1u;
public static const uint kLightAreaRect = 2u;
public static const uint kLightSpot = 3u;

// Matches rayxel::scene::GpuSkyCell (12 bytes)
public struct GpuSkyCell {
    public float pdf;  // per steradian, the same for every direction of the cell
    public float keep; // alias table: probability to keep this cell once drawn
    public uint alias;
};

// Matches rayxel::scene::GpuEnvironment (80 bytes)
public struct GpuEnvironment {
    public float4 zenithAndIntensity;
    public float4 horizonAndRot;
    public float4 groundAndPad;
    public uint hdriTexIndex;
    public uint hdriSamplerIndex;
    public uint flags;
    public uint pad0;
    public GpuSkyCell* skyCells; // [skyColumns * skyRows], nullptr when the HDRI is not sampled
    public uint skyColumns;
    public uint skyRows;
};

float2 skyUV(float3 d, float rot) {
    return float2(frac((atan2(d.z,d.x)+rot)*(0.5*kInvPi)+0.5),acos(clamp(d.y,-1.0,1.0))*kInvPi);
}

// The sky alpha encodes estimated vertical optical depth at each location.
// Project four samples of a finite layer along the light ray and integrate
// extinction in metres. Only sunlight passing through that layer is attenuated.
public float cloudTransmission(GpuEnvironment env,float3 pos,float3 wi) {
    if ((env.flags&1u)==0u || wi.y<=0.01 || env.zenithAndIntensity.z<=0.0) return 1.0;
    float3 p=pos-env.horizonAndRot.xyz;
    float low=env.zenithAndIntensity.x;
    float height=env.zenithAndIntensity.y;
    float start=max(low,p.y);
    float span=low+height-start;
    if (span<=0.0 || low<=0.0) return 1.0;
    float tau=0.0;
    [unroll] for (int i=0;i<4;i++) {
        float h=start+span*((float(i)+0.5)*0.25);
        float3 lookup=p+wi*((h-p.y)/wi.y);
        float2 uv=skyUV(normalize(lookup),env.horizonAndRot.w);
        tau+=sampleBindless2D(env.hdriTexIndex,env.hdriSamplerIndex,uv).a;
    }
    return lerp(1.0,exp(-tau*0.25*span/(height*wi.y)),env.zenithAndIntensity.z);
}

// Height of the clouds above the point that saw a captured sky, when they are near enough for the
// picture to shift with the position p relative to that point. Zero otherwise.
float skyLayer(GpuEnvironment env, float3 p) {
    if ((env.flags&1u)==0u) return 0.0;
    float mid=env.zenithAndIntensity.x+0.5*env.zenithAndIntensity.y;
    return mid>max(p.y,0.0) ? mid : 0.0;
}

// Direction in the picture of what the unit direction d meets, and steradians of the picture per steradian of d.
float3 skyLookup(GpuEnvironment env, float3 d, float3 pos, out float density) {
    density=1.0;
    if ((env.flags&1u)==0u || d.y<=0.01) return d;
    float3 p=pos-env.horizonAndRot.xyz;
    float mid=skyLayer(env,p);
    if (mid<=0.0) return d;
    float t=(mid-p.y)/d.y;
    float3 q=p+d*t;
    float inv=rsqrt(dot(q,q));
    density=t*t*mid*inv*inv*inv/d.y;
    return q*inv;
}

// Density per steradian with which sampleSky() draws the unit direction d from pos. Zero without a table.
public float skyPdf(GpuEnvironment env, float3 d, float3 pos) {
    if (env.skyCells==nullptr) return 0.0;
    float density;
    float3 s=skyLookup(env,d,pos,density);
    // Below this height sampleSky() reads the picture without the shift.
    if (s.y<=0.01 && any(s!=d)) return 0.0;
    uint2 cell=min(uint2(skyUV(s,env.horizonAndRot.w)*float2(env.skyColumns,env.skyRows)),
                   uint2(env.skyColumns,env.skyRows)-1u);
    return env.skyCells[cell.y*env.skyColumns+cell.x].pdf*density;
}

public float3 evalEnvironment(GpuEnvironment env, float3 dir, bool cameraRay = false, float3 pos=float3(0.0)) {
    float3 d = normalize(dir);
    if (env.hdriTexIndex != 0xFFFFFFFFu && env.hdriSamplerIndex != 0xFFFFFFFFu) {
        float density;
        d=skyLookup(env,d,pos,density);
        return sampleBindless2D(env.hdriTexIndex,env.hdriSamplerIndex,skyUV(d,env.horizonAndRot.w)).rgb *
               env.zenithAndIntensity.w * (cameraRay ? float3(1.0) : env.groundAndPad.rgb);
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

// One direction towards the parts of an HDRI that stand out. The caller traces it up to dist.
public LightSample sampleSky(GpuEnvironment env, float3 pos, float2 pick, float2 u, float dist) {
    LightSample s;
    s.wi=float3(0.0,1.0,0.0);
    s.dist=dist;
    s.radiance=float3(0.0);
    s.pdf=0.0;
    s.valid=false;
    uint count=env.skyColumns*env.skyRows;
    uint index=min(uint(pick.x*float(count)),count-1u);
    GpuSkyCell cell=env.skyCells[index];
    if (pick.y>=cell.keep) {
        index=cell.alias;
        cell=env.skyCells[index];
    }
    if (cell.pdf<=0.0) return s;
    float row=float(index/env.skyColumns), rows=float(env.skyRows);
    float y=lerp(cos(kPi*row/rows),cos(kPi*(row+1.0)/rows),u.y);
    float phi=((float(index%env.skyColumns)+u.x)/float(env.skyColumns)-0.5)*kTwoPi-env.horizonAndRot.w;
    float3 d=float3(float2(cos(phi),sin(phi))*sqrt(max(0.0,1.0-y*y)),y).xzy;
    float density=1.0;
    s.wi=d;
    if ((env.flags&1u)!=0u && d.y>0.01) {
        float3 p=pos-env.horizonAndRot.xyz;
        float mid=skyLayer(env,p);
        if (mid>0.0) {
            s.wi=normalize(d*(mid/d.y)-p);
            if (s.wi.y<=0.01) return s; // seen from here, that part of the clouds is read without the shift
            skyLookup(env,s.wi,pos,density);
        }
    }
    s.pdf=cell.pdf*density;
    s.radiance=sampleBindless2D(env.hdriTexIndex,env.hdriSamplerIndex,skyUV(d,env.horizonAndRot.w)).rgb*
               env.groundAndPad.rgb*(env.zenithAndIntensity.w/s.pdf);
    s.valid=true;
    return s;
}

// The wavefront integrator samples finite point lights as luminous spheres.
// A sphere at distance d covers a cone with sin(thetaMax) = r/d. Use the
// rationalized solid angle to avoid cancellation for small apparent radii.
public bool castsShadow(GpuLight l) { return l.transport.z > 0.5; }

// UE's smooth finite influence radius is in addition to the inverse-square
// geometry term. Apply it to both the light and BSDF sampling techniques.
public float lightFalloff(GpuLight l, float3 pos, bool indirect = false) {
    float3 delta = pos - l.posAndType.xyz;
    float q = dot(delta, delta) * l.transport.y;
    float weight = saturate(1.0 - q*q);
    return weight * weight * (indirect ? l.transport.x : 1.0);
}

public bool isSphereLight(GpuLight l) {
    return asuint(l.posAndType.w) == kLightPoint && l.dirAndRadius.w > 1e-4;
}

float sphereConeExtent(float radius, float dist2) {
    float sin2 = saturate(radius * radius / dist2);
    return sin2 / (1.0 + sqrt(1.0 - sin2));
}

public LightSample sampleLight(GpuLight l, float3 p, float2 u, uint lightCount, bool sphereLights = false, bool indirect = false) {
    LightSample s;
    s.wi = float3(0.0, 1.0, 0.0);
    s.dist = 0.0;
    s.radiance = float3(0.0);
    s.pdf = 0.0;
    s.valid = false;

    uint type = asuint(l.posAndType.w);
    float3 col = l.colorAndIntensity.rgb * l.colorAndIntensity.w * lightFalloff(l, p, indirect);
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
    public bool shadows; // light sampling sees its occluders
    public uint index;
};

// Analytical ray intersection against rectangle and optional sphere lights for exact two-way MIS and direct visibility.
public AreaLightHit intersectAreaLights(GpuLight* lights, uint lightCount, float3 ro, float3 rd, float tMax, bool sphereLights = false, bool indirect = false, bool cameraRay = false) {
    AreaLightHit best;
    best.hit = false;
    best.t = tMax;
    best.pdfSolidAngle = 0.0;
    best.radiance = float3(0.0);
    best.shadows = true;
    best.index = 0u;

    for (uint i = 0u; i < lightCount; ++i) {
        GpuLight l = lights[i];
        if (cameraRay && l.transport.w < 0.5) continue;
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
            best.shadows = castsShadow(l);
            best.index = i;
            best.t = t;
            best.pdfSolidAngle = 1.0 / (kTwoPi * sphereConeExtent(radius, dot(delta, delta)));
            best.radiance = l.colorAndIntensity.rgb * (l.colorAndIntensity.w / (kPi * radius * radius)) * lightFalloff(l, ro, indirect);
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
        best.shadows = castsShadow(l);
        best.index = i;
        best.t = t;
        best.pdfSolidAngle = (t * t) / max(w * h * cosL, 1e-8);
        best.radiance = l.colorAndIntensity.rgb * l.colorAndIntensity.w * lightFalloff(l, ro, indirect);
    }
    return best;
}
