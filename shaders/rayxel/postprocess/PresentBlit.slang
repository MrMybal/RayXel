import rayxel.common.Bindless;
import rayxel.common.ToneMapping;

struct PresentPushConstants {
    uint displayTexIndex;
    uint samplerIndex;
    uint swapchainIsSrgb;
    uint rawTexIndex;
    uint splitX;
    uint traceScale;
    uint toneMapOp;
    float exposure;
};

[[vk::push_constant]]
ConstantBuffer<PresentPushConstants> pc;

struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vsPresentBlit(uint vertexId : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    o.uv = uv;
    o.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

float3 srgbToLinear(float3 s) {
    float3 lo = s / 12.92;
    float3 hi = pow(max((s + 0.055) / 1.055, float3(0.0)), float3(2.4));
    return float3(s.r <= 0.04045 ? lo.r : hi.r,
                  s.g <= 0.04045 ? lo.g : hi.g,
                  s.b <= 0.04045 ? lo.b : hi.b);
}

[shader("fragment")]
float4 fsPresentBlit(VsOut i) : SV_Target0 {
    float3 col = gSampledTextures[NonUniformResourceIndex(pc.displayTexIndex)]
                     .SampleLevel(gSamplers[NonUniformResourceIndex(pc.samplerIndex)], i.uv, 0.0)
                     .rgb;
    if (pc.splitX != 0u) {
        uint x = uint(i.pos.x);
        if (x < pc.splitX) {
            uint w, h;
            gSampledTextures[NonUniformResourceIndex(pc.rawTexIndex)].GetDimensions(w, h);
            uint outW, outH;
            gSampledTextures[NonUniformResourceIndex(pc.displayTexIndex)].GetDimensions(outW, outH);
            uint2 pixel = uint2(saturate(i.uv) * float2(outW, outH));
            uint2 p = min(pixel / pc.traceScale, uint2(w, h) - 1u);
            float3 raw = gSampledTextures[NonUniformResourceIndex(pc.rawTexIndex)].Load(int3(p, 0)).rgb;
            col = linearToSrgb(applyToneMapOperator(max(raw * pc.exposure, float3(0.0)), pc.toneMapOp));
        } else if (x == pc.splitX) {
            col = float3(1.0);
        }
    }
    if (pc.swapchainIsSrgb != 0u) {
        col = srgbToLinear(col);
    }
    return float4(col, 1.0);
}
