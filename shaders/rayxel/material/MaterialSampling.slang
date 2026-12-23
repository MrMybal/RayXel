module MaterialSampling;

import rayxel.common.Bindless;
import rayxel.common.Sampling;
import rayxel.common.SurfaceFrame;
import rayxel.material.OpenPbrBsdf;

// cyprisme::SurfaceFlags::AlphaMasked (GpuMaterial::surfaceFlags / GpuRtInstanceData::surfaceFlags)
public static const uint kMaterialFlagAlphaMasked = (1u << 1u);

// THE alpha-test function shared by raster (visibility buffer), RayQuery traversal (any candidate
// of a non-opaque triangle) and hardware RT any-hit shaders, so every mode cuts the same holes.
//  * not alpha-masked             -> kept
//  * alpha-masked, no albedo tex  -> kept (untextured masked surfaces are opaque)
//  * otherwise                    -> kept when albedo.a >= alphaCutoff (sampled at mip mipLod)
public bool materialAlphaTestPasses(GpuMaterial mat, float2 uv, float mipLod) {
    if ((mat.surfaceFlags & kMaterialFlagAlphaMasked) == 0u) {
        return true;
    }
    if (mat.albedoTexIndex == 0xFFFFFFFFu || mat.samplerIndex == 0xFFFFFFFFu) {
        return true;
    }
    float alpha = gSampledTextures[NonUniformResourceIndex(mat.albedoTexIndex)]
                      .SampleLevel(gSamplers[NonUniformResourceIndex(mat.samplerIndex)], uv, mipLod)
                      .a;
    return alpha >= mat.alphaCutoff;
}

public struct ResolvedSurfaceMaterial {
    public GpuMaterial mat;
    public float3 normal;
    public float3 tangent;
    public float3 bitangent;
    public float ao;
    public float alpha;
};

// Unified bindless OpenPBR texture sampling shared identically by:
// - Mode 1: Pure Raster (VisibilityResolve)
// - Mode 2: Hybrid (HybridLighting primary + bounce)
// - Mode 3: Real-Time Path Tracing (WavefrontPrimary + WavefrontTrace)
// - Mode 4: Offline Ground-Truth Path Tracing (OfflinePathTracer)
public ResolvedSurfaceMaterial resolveMaterialTextures(GpuMaterial mat, float2 uv, float3 N,
                                                       float3 T, float3 B, float mipLod) {
    ResolvedSurfaceMaterial res;
    res.mat = mat;
    res.normal = N;
    res.tangent = T;
    res.bitangent = B;
    res.ao = 1.0;
    res.alpha = 1.0;

    if (mat.samplerIndex == 0xFFFFFFFFu) {
        return res;
    }

    SamplerState samp = gSamplers[NonUniformResourceIndex(mat.samplerIndex)];

    if (mat.albedoTexIndex != 0xFFFFFFFFu) {
        Texture2D<float4> albTex = gSampledTextures[NonUniformResourceIndex(mat.albedoTexIndex)];
        if ((mat.surfaceFlags & 32u) != 0u) {
            // RXS op 24 carries an HDR color gradient and a renderer material.
            // Retain op 16's single RGBA8 texel for earlier scene snapshots.
            int2 cell=int2(floor(uv));
            uint width,height;
            albTex.GetDimensions(width,height);
            float4 particle=albTex.Load(int3(cell,0));
            float2 st=saturate((frac(uv)-0.001)/0.998);
            float2 profileUV=st;
            bool ribbon=false, additive=false;
            if (height==192u) {
                particle=lerp(particle,albTex.Load(int3(cell+int2(0,64),0)),st.x);
                float4 data=albTex.Load(int3(cell+int2(0,128),0));
                profileUV.x=lerp(data.x,data.y,st.x);
                ribbon=data.z>0.5;
                additive=data.w>0.5;
            }
            float4 profile=float4(1.0);
            if (mat.ormTexIndex!=0xFFFFFFFFu) {
                Texture2D<float4> fx=gSampledTextures[NonUniformResourceIndex(mat.ormTexIndex)];
                profile=fx.SampleLevel(samp,profileUV,0.0);
            } else if (!ribbon) {
                float2 d=st*2.0-1.0;
                float falloff=saturate(1.0-dot(d,d));
                profile.a=falloff*falloff;
            }
            res.alpha=saturate(particle.a*profile.a);
            res.mat.emissionAndFuzzRough.rgb *= particle.rgb*profile.rgb*res.alpha;
            res.mat.baseColorWeight.rgb=float3(0.0);
            res.mat.diffuseAndSubsurface.y=additive ? 1.0:1.0-res.alpha;
            return res;
        }
        float4 alb = albTex.SampleLevel(samp, uv, mipLod);
        res.mat.baseColorWeight.rgb *= alb.rgb;
        res.alpha = alb.a;
        // Only the explicit transmission map uses albedo alpha as opacity.
        if ((mat.surfaceFlags & 4u) != 0u) {
            res.mat.diffuseAndSubsurface.y = 1.0 - saturate(alb.a);
            if ((mat.surfaceFlags & 8u) == 0u) res.mat.absorptionAndThinFilm.rgb *= alb.rgb;
        }
    }

    if (mat.ormTexIndex != 0xFFFFFFFFu) {
        Texture2D<float4> ormTex = gSampledTextures[NonUniformResourceIndex(mat.ormTexIndex)];
        float4 orm = ormTex.SampleLevel(samp, uv, mipLod);
        res.ao = clamp(orm.r, 0.0, 1.0);
        res.mat.baseParams.y = clamp(mat.baseParams.y * orm.g, 0.04, 1.0);
        res.mat.baseParams.x = clamp(mat.baseParams.x * orm.b, 0.0, 1.0);
    }

    if (mat.emissiveTexIndex != 0xFFFFFFFFu) {
        Texture2D<float4> emTex = gSampledTextures[NonUniformResourceIndex(mat.emissiveTexIndex)];
        float3 em = emTex.SampleLevel(samp, uv, mipLod).rgb;
        res.mat.emissionAndFuzzRough.rgb *= em;
    }

    if (mat.normalTexIndex != 0xFFFFFFFFu) {
        Texture2D<float4> nTex = gSampledTextures[NonUniformResourceIndex(mat.normalTexIndex)];
        float4 ns = nTex.SampleLevel(samp, uv, mipLod);
        // Reconstruct Z from tangent-space XY so both RGBA8/BC7 and 2-channel BC5 normal maps work identically.
        float2 nxy = (ns.xy * 2.0 - 1.0) * mat.normalScale;
        float nz = sqrt(max(1e-4, 1.0 - saturate(dot(nxy, nxy))));
        float3 perturbed = normalize(T * nxy.x + B * nxy.y + N * nz);
        if (dot(perturbed, N) > 0.05) {
            res.normal = perturbed;
            // Keep the UV-aligned tangent (anisotropy direction) and the frame handedness:
            // Gram-Schmidt T against the perturbed normal instead of an arbitrary Duff basis.
            float3 t = T;
            float3 b = B;
            reorthonormalizeFrame(res.normal, t, b);
            res.tangent = t;
            res.bitangent = b;
        }
    }

    return res;
}

// Same, for a surface shaded from the direction V (unit, toward the viewer / the previous path
// vertex): a normal-mapped (or interpolated) normal that ends up facing away from V is bent back
// to grazing instead of being kept, which made the BSDF vanish (black texels at grazing angles).
public ResolvedSurfaceMaterial resolveMaterialTexturesForView(GpuMaterial mat, float2 uv, float3 N,
                                                              float3 T, float3 B, float mipLod,
                                                              float3 V) {
    ResolvedSurfaceMaterial res = resolveMaterialTextures(mat, uv, N, T, B, mipLod);
    ensureShadingFrameFacesView(V, res.normal, res.tangent, res.bitangent);
    return res;
}
