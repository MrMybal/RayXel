module NeuralMaterial;

import rayxel.common.RayXelScene;
import rayxel.common.Sampling;
import rayxel.material.SlabInterface;
import rayxel.material.OpenPbrBsdf;
__exported import cynm;

// CyNM materials in the surface kernel. The table is indexed by the material id
// that GpuMaterial::surfaceFlags carries, minus one. The OpenPBR parameters of
// such a material are its analytic fallback: every other pass keeps using them.

// 288 bytes, matches GpuNeuralMaterial in NeuralHub.cpp.
public struct RxNeuralMaterial {
    public CynmInlineMaterial net;
    public float4 sampling; // cynmSampleGuide: diffuse weight, roughness, coat weight, coat roughness
    public float tiling;    // pattern repeats per unit of texture coordinate
    public float pad0, pad1, pad2;
};

public struct NeuralSurface {
    public RxNeuralMaterial* material; // null: shade with OpenPBR
    public float2 uv;
    public float lod;

    // Same result as cynmEvalMaterialInline. That one also instantiates the widths no CyNM profile
    // has, and NVIDIA drivers lose the device on the resulting kernel.
    float3 evalLocal(float3 wi, float3 wo) {
        if (wi.z <= 0.0 || wo.z <= 0.0) return float3(0.0);
        // The network reads its descriptor from the record. Copy it once per call.
        CynmInlineMaterial m = material.net;
        float features[CYNNL_MAX_HIDDEN], raw[CYNNL_MAX_HIDDEN];
        cynmFeatures(m.mode, uv, lod, wi, wo, features);
        cynnlInlineEncodeFp16(m.desc, 0u, CynnlArrayAt<CynnlEncodingSliceDesc>(m.net.encodingSlices),
                              CynnlArrayAt<CynnlGridLevelDesc>(m.net.gridLevels),
                              CynnlBytesAt(m.net.encodingParamsFp16), features, raw);
        let layers = CynnlArrayAt<CynnlLayerDesc>(m.net.mlpLayers);
        let weights = CynnlBytesAt(m.net.mlpFp16);
        let act = cynnlInlineActivationParams(m.desc);
        // Tiny, Small and Medium. NeuralHub refuses any other width.
        if (m.desc.hiddenWidth == 16u) cynnlMlpEvalFp16W<16>(m.desc.numLayers, 0u, layers, weights, act, raw);
        else if (m.desc.hiddenWidth == 32u) cynnlMlpEvalFp16W<32>(m.desc.numLayers, 0u, layers, weights, act, raw);
        else cynnlMlpEvalFp16W<64>(m.desc.numLayers, 0u, layers, weights, act, raw);
        float3 f = cynmMaterialFromRaw(m.mode, m.guide, wi, wo, raw);
        return all(isfinite(f)) ? max(f, float3(0.0)) : float3(0.0);
    }

    // The network scales a fixed envelope. The cosine lobe of that envelope is the diffuse share.
    float shareLocal(float3 wi, float3 wo) {
        float4 guide = material.net.guide;
        return saturate(guide.x * kInvPi / max(cynmEnvelope(guide, wi, wo), 1e-6));
    }
    public float diffuseShare(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B) {
        return shareLocal(cynmToTangent(wiWorld, T, B, N), cynmToTangent(woWorld, T, B, N));
    }

    // Reflectance of the pattern under this pixel, for the guides of the denoisers.
    public float3 albedo(float3 woWorld, float3 N, float3 T, float3 B) {
        float3 wo = cynmToTangent(woWorld, T, B, N);
        float3 wi = float3(0.0, 0.0, 1.0);
        float envelope = cynmEnvelope(material.net.guide, wi, wo);
        return envelope > 1e-6 ? saturate(evalLocal(wi, wo) / envelope) : float3(0.0);
    }

    public BsdfEval eval(float3 woWorld, float3 wiWorld, float3 N, float3 T, float3 B) {
        BsdfEval result;
        result.f = result.fDiffuse = float3(0.0);
        result.pdf = 0.0;
        float3 wo = cynmToTangent(woWorld, T, B, N);
        float3 wi = cynmToTangent(wiWorld, T, B, N);
        if (wo.z <= 1e-5 || wi.z <= 1e-5) return result;
        result.f = evalLocal(wi, wo);
        result.pdf = cynmGuidePdf(material.sampling, wi, wo);
        result.fDiffuse = result.f * shareLocal(wi, wo);
        return result;
    }

    public BsdfSample sample(float3 woWorld, float3 N, float3 T, float3 B, float2 u, float uLobe) {
        BsdfSample s = makeInvalidBsdfSample(N);
        float3 wo = cynmToTangent(woWorld, T, B, N);
        if (wo.z <= 1e-5) return s;
        float pdf;
        float3 wi = cynmSampleGuide(material.sampling, wo, uLobe, u, pdf);
        if (wi.z <= 1e-5 || pdf <= 1e-7) return s;
        s.wi = normalize(cynmFromTangent(wi, T, B, N));
        s.pdf = pdf;
        s.weight = evalLocal(wi, wo) * (wi.z / pdf);
        return s;
    }
};

// Texel footprint of the pattern, in the 0 (sharp) to 3 range CyNM is trained on.
// Diffuse bounces see it from everywhere, so they read the filtered pattern.
public float neuralMaterialLod(GpuCamera cam, uint height, float distance, float cosine, bool sharp,
                               float3 e1, float3 e2, float2 uv0, float2 uv1, float2 uv2, float tiling) {
    if (!sharp) return 3.0;
    float2 a = uv1 - uv0, b = uv2 - uv0;
    float density = sqrt(abs(a.x * b.y - a.y * b.x) / max(length(cross(e1, e2)), 1e-12)) * tiling;
    float pixel = 2.0 * cam.upAndTanHalfY.w * distance / (float(max(height, 1u)) * sqrt(max(cosine, 0.05)));
    return clamp(log2(max(pixel * density * 512.0, 1.0)), 0.0, 3.0);
}

public NeuralSurface makeNeuralSurface(uint64_t table, uint surfaceFlags) {
    NeuralSurface s = {};
    uint id = hostMaterialFromFlags(surfaceFlags);
    if (table != 0ull && id != 0u) s.material = (RxNeuralMaterial*)table + (id - 1u);
    return s;
}
