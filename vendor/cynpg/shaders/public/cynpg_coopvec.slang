// SPDX-License-Identifier: MIT
// CoopVec variant of cynpg's inline queries (VK_NV_cooperative_vector, -capability
// spvCooperativeVectorNV). Same functions and signatures as cynpg: a host shader imports this module
// instead of cynpg in its CoopVec variant and changes nothing else. Each query takes the CoopVec path
// when CYNNL_INLINE_FLAG_COOPVEC_READY is set in desc.flags (the network's batched inference runs on
// CoopVec), the FP16 path otherwise.
module cynpg_coopvec;
__exported import cynpg;
__exported import cynnl_inline_eval_coopvec;
import cynnl;

public CynpgMixture cynpgQueryInline(
    CynnlInlineEvalDesc desc,uint lobeCount,float kmax,float inputVector[CYNNL_MAX_HIDDEN],CynnlInlineBuffers net) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc,0,net,inputVector,activation);
    return cynpgDecodeInlineOutput(activation,lobeCount,kmax);
}
public CynpgMixture cynpgQueryInline(
    CynnlInlineEvalDesc desc,uint lobeCount,float kmax,float inputVector[CYNNL_MAX_HIDDEN],CynnlInlineAddresses net) {
    float activation[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc,0,net,inputVector,activation);
    return cynpgDecodeInlineOutput(activation,lobeCount,kmax);
}
public CynpgMixture cynpgGuideInline(CynpgInlineGuide g,float3 position,float3 normal) {
    float x[CYNNL_MAX_HIDDEN];cynpgEncodeInlineInput(g.desc,g.boundsLower,g.boundsUpper,position,normal,x);
    return cynpgQueryInline(g.desc,g.lobeCount,g.kappaMax,x,g.network);
}
