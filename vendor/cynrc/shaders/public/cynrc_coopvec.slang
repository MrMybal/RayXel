// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// CoopVec flavour of CyNRC's inline evaluation (VK_NV_cooperative_vector; compile with the
// spvCooperativeVectorNV capability, SPIR-V 1.6):
//   import cynrc;
//   import cynrc_coopvec;
// Its cynrcEvalInline overloads have the signature of cynrc's and take precedence over it
// (non-generic), so the same host code builds the FP16 and the CoopVec variant.

module cynrc_coopvec;

__exported import cynrc;
__exported import cynnl_inline_eval_coopvec; // also re-exports cynnl_coopvec (CynnlCoopLayerMeta)

// CoopVec path when the network's CoopVec buffers are ready (CYNNL_INLINE_FLAG_COOPVEC_READY in
// desc.flags), FP16 path otherwise; see cynrcEvalInline in cynrc.slang.
public float3 cynrcEvalInline(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynrcPackInlineInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, 0u, net, inVec, outVec);
    return cynrcFinishPrediction(outVec, diffuseAlbedo, specularAlbedo, space);
}

public float3 cynrcEvalInline(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    CynnlInlineEvalDesc desc,
    CynnlInlineAddresses net)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynrcPackInlineInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, 0u, net, inVec, outVec);
    return cynrcFinishPrediction(outVec, diffuseAlbedo, specularAlbedo, space);
}

// CoopVec variant of cynrcEvalInlineFp16 (CyNRC 0.1 interface, kept): bind the network buffers of
// VkNrcSession::inlineWeights(useEma) in the cynnl::vk::InlinePath::CoopVec order. Use it only when
// VkNrcSession::supportsInlineCoopVec() is true. Prefer cynrcEvalInline, which picks the path itself.
public float3 cynrcEvalInlineCoopVec(
    float3 position,
    float3 viewDir,
    float3 normal,
    float roughness,
    float3 diffuseAlbedo,
    float3 specularAlbedo,
    NrcSpaceParams space,
    CynnlInlineEvalDesc desc,
    StructuredBuffer<CynnlEncodingSliceDesc> gSlices,
    StructuredBuffer<CynnlGridLevelDesc> gGridLevels,
    ByteAddressBuffer gEncParamsFp16,
    StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers,
    ByteAddressBuffer gCoopWeights,
    ByteAddressBuffer gCoopBiases)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynrcPackInlineInput(position, viewDir, normal, roughness, diffuseAlbedo, specularAlbedo, space, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineCoopVec(desc, 0u, gSlices, gGridLevels, gEncParamsFp16, gCoopLayers, gCoopWeights,
                           gCoopBiases, inVec, outVec);
    return cynrcFinishPrediction(outVec, diffuseAlbedo, specularAlbedo, space);
}
