// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Mode 2 built-in inline Slang evaluation kernel.
// Compiled in 3 clean single-path variants (keeps SPIR-V & driver JIT compact):
//   - cyncc_inline_eval         : Bound buffers (CynnlInlineBuffers), FP16
//   - cyncc_inline_eval_bda     : BDA (NccDeviceData / CynnlInlineAddresses), FP16
//   - cyncc_inline_eval_coopvec : BDA (NccDeviceData / CynnlInlineAddresses), CoopVec (SPIR-V 1.6)

import cyncc;
#if defined(CYNCC_COOPVEC)
import cyncc_coopvec;
#endif

struct InlineEvalPC {
    NccSpaceParams space;
    uint sampleCount;
    uint useBda;
    uint64_t deviceDataAddr;
};

[[vk::push_constant]] ConstantBuffer<InlineEvalPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<NccQuery> gQueries;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gOutRad;
#if !defined(CYNCC_INLINE_BDA)
[[vk::binding(2, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gDesc;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(5, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(7, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(8, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(9, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(10, 0)]] ByteAddressBuffer gCoopBiases;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void mainInlineEval(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, gtid, 64u);
    if (i >= gPC.sampleCount) return;

    NccQuery q = gQueries[i];
    if ((q.flags & CYNCC_QUERY_FLAG_VALID) == 0u) {
        gOutRad[i] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    bool skipAlbedo = (q.flags & CYNCC_QUERY_FLAG_SKIP_ALBEDO) != 0u;
    float3 irr = float3(0.0, 0.0, 0.0);

#if defined(CYNCC_INLINE_BDA)
    if (gPC.deviceDataAddr != 0ull) {
        NccDeviceData d = cynccLoadDeviceData(gPC.deviceDataAddr);
        irr = cynccEvalIrradianceInline(q.worldPos, q.surfaceNormal, d.space, d.desc, d.network);
    }
#else
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
    irr = cynccEvalIrradianceInline(q.worldPos, q.surfaceNormal, gPC.space, gDesc[0], net);
#endif

    float3 rad = cynccRemodulateRadiance(irr, q.diffuseAlbedo, gPC.space, skipAlbedo) * q.throughput;
    gOutRad[i] = float4(rad, 1.0);
}
