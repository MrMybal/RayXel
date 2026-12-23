// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Reaction to a scene change (cynrc::NrcSceneReaction): moves the EMA weights of the cache towards the
// trained weights, before a training step. The step then updates the EMA as usual and derives the inference
// weights (FP16, CoopVec, INT8) from it. Does nothing when the frame has no training sample, like the CPU
// session, so the inference weights never lag behind the EMA.

module blend_ema;

import cynrc;

struct BlendEmaPC {
    uint  count;
    float blend; // 0 = EMA unchanged, 1 = EMA replaced
};

[[vk::push_constant]]
ConstantBuffer<BlendEmaPC> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gEma;
[[vk::binding(1, 0)]] StructuredBuffer<float>   gTrained;
[[vk::binding(2, 0)]] StructuredBuffer<uint>    gSampleCount;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainBlendEma(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u); // the groups may be folded into (x, y)
    if (i >= pc.count || gSampleCount[0] == 0u) {
        return;
    }
    gEma[i] += pc.blend * (gTrained[i] - gEma[i]);
}
