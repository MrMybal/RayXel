// SPDX-License-Identifier: MIT
module cynpg;
__exported import cynpg_math;
import cynnl;

// Aabb::normalizePosition: (p - lower) / (upper - lower) clamped to [0,1]; a non-finite component maps
// to 0.5.
public float3 cynpgNormalizePosition(float3 p,float3 lower,float3 upper) {
    float3 t=(p-lower)/(upper-lower);
    return float3(isfinite(t.x)?saturate(t.x):.5,isfinite(t.y)?saturate(t.y):.5,isfinite(t.z)?saturate(t.z):.5);
}
// encodeQuery for an inline query: normalized position, then the unit normal when desc.inputDim == 6
// (Balanced/Ultra). lower/upper are InlineBindings::bounds (NpgConfig::bounds).
public void cynpgEncodeInlineInput(CynnlInlineEvalDesc desc,float3 lower,float3 upper,float3 position,float3 normal,
    out float inputVector[CYNNL_MAX_HIDDEN]) {
    for(uint j=0;j<CYNNL_MAX_HIDDEN;++j) inputVector[j]=0;
    float3 p=cynpgNormalizePosition(position,lower,upper);inputVector[0]=p.x;inputVector[1]=p.y;inputVector[2]=p.z;
    if(desc.inputDim==6){float3 n=cynpgNormalize(normal);inputVector[3]=n.x;inputVector[4]=n.y;inputVector[5]=n.z;}
}
// Network output -> mixture (raw[0, 5 * lobeCount) of the inline evaluator's output vector).
public CynpgMixture cynpgDecodeInlineOutput(float activation[CYNNL_MAX_HIDDEN],uint lobeCount,float kmax) {
    float raw[48];for(uint j=0;j<48;++j) raw[j]=j<5*lobeCount?activation[j]:0;
    return cynpgDecodeVmf(raw,lobeCount,kmax);
}

// =============================================================================================
// Inline guide queries (CyNNL 0.4: one interface for both paths)
// =============================================================================================
// cynpgQueryInline and cynpgGuideInline have the same signatures here and in cynpg_coopvec, so one
// host shader builds both variants without changing its code:
//
//   import cynnl;
//   #if defined(CYVEYL_COOPVEC)          // or any define of the host's CoopVec variant
//   import cynpg_coopvec;                // its overloads take precedence (CoopVec when ready)
//   #else
//   import cynpg;
//   #endif
//
// The network is given either as bound buffers (CynnlInlineBuffers, filled from
// VkNpgSession::inlineBindings()) or through device addresses (CynnlInlineAddresses, or the whole
// CynpgInlineGuide read from VkNpgSession::inlineGuideAddress(), for a host that only has a device
// address, e.g. Cyveyl's PathHookContext::hostData). This module evaluates the FP16 path;
// cynpg_coopvec evaluates the CoopVec path when CYNNL_INLINE_FLAG_COOPVEC_READY is set in desc.flags
// and the FP16 path otherwise.
//
// Units and frames: positions and bounds are in the host's stable world frame and units (the ones of
// NpgConfig::bounds; a host with camera-relative positions adds the camera position back), normals
// and directions are unit world vectors, radiance is linear.

// Inline query of an encoded input (cynpgEncodeInlineInput). `desc`, lobeCount and kmax come from
// InlineBindings / InlineGuide, so dimensions and activations always match the batched path.
public CynpgMixture cynpgQueryInline<TNet:ICynnlInlineNetwork>(
    CynnlInlineEvalDesc desc,uint lobeCount,float kmax,float inputVector[CYNNL_MAX_HIDDEN],TNet net) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc,0,net,inputVector,activation);
    return cynpgDecodeInlineOutput(activation,lobeCount,kmax);
}

// Everything an inline query needs, in one 256-byte block (C++: cynpg::vk::InlineGuide, the same in
// scalar and std430 layout). Written by the session; read with cynpgLoadInlineGuide(address).
public struct CynpgInlineGuide {
    public CynnlInlineEvalDesc desc;      // offset 0, 128 bytes
    public float3 boundsLower;            // 128: NpgConfig::bounds.lower
    public uint lobeCount;                // 140
    public float3 boundsUpper;            // 144: NpgConfig::bounds.upper
    public float kappaMax;                // 156
    public CynnlInlineAddresses network;  // 160, 88 bytes (VkNpgCreateInfo::deviceAddressBuffers)
    public uint reserved0;                // 248
    public uint reserved1;                // 252
};
public CynpgInlineGuide cynpgLoadInlineGuide(uint64_t address) {
    return ((CynpgInlineGuide*)address)[0];
}
// Lets cynpg_coopvec's concrete cynpgGuideInline take precedence over the generic one below.
public interface ICynpgInlineGuide {
    public CynpgInlineGuide cynpgGuide();
}
public extension CynpgInlineGuide : ICynpgInlineGuide {
    public CynpgInlineGuide cynpgGuide() { return this; }
}
// Guide mixture at a shading point: encodes (position, normal) and evaluates the network.
public CynpgMixture cynpgGuideInline<TGuide:ICynpgInlineGuide>(TGuide guide,float3 position,float3 normal) {
    CynpgInlineGuide g=guide.cynpgGuide();
    float x[CYNNL_MAX_HIDDEN];cynpgEncodeInlineInput(g.desc,g.boundsLower,g.boundsUpper,position,normal,x);
    return cynpgQueryInline(g.desc,g.lobeCount,g.kappaMax,x,g.network);
}

// CyNPG 0.1 form, kept: FP16 path on the five bound FP16 buffers of InlineBindings (all()).
public CynpgMixture cynpgQueryInlineFp16(
    CynnlInlineEvalDesc desc,uint lobeCount,float kmax,float inputVector[CYNNL_MAX_HIDDEN],
    StructuredBuffer<CynnlEncodingSliceDesc> slices,StructuredBuffer<CynnlGridLevelDesc> levels,
    ByteAddressBuffer encodingHalf,StructuredBuffer<CynnlLayerDesc> layers,ByteAddressBuffer weightsHalf) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(desc,0,slices,levels,encodingHalf,layers,weightsHalf,inputVector,activation);
    return cynpgDecodeInlineOutput(activation,lobeCount,kmax);
}
