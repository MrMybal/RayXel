// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Exact Deterministic Composition Kernel (bit-exact passthrough at s == 0 && tau == 0)

module composite_enhanced;

import cy3dgne;

struct CompositePC {
    uint width;
    uint height;
    float structureIntensity;
    float toneIntensity;
    float exposureScale; // host radiance -> brightness of the models
};

[[vk::push_constant]]
ConstantBuffer<CompositePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>                gBaseColorHDR;
[[vk::binding(1, 0)]] StructuredBuffer<float4>                gAlbedoRoughness;
[[vk::binding(2, 0)]] StructuredBuffer<Cy3dgnePackedResidual> gStabilizedResiduals;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4>              gOutputHDR;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainCompositeEnhanced(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    gOutputHDR[idx] = cy3dgneComposeEnhancedPixel(
        gBaseColorHDR[idx],
        gAlbedoRoughness[idx],
        cy3dgneUnpackResidual(gStabilizedResiduals[idx]),
        pc.structureIntensity,
        pc.toneIntensity,
        pc.exposureScale);
}
