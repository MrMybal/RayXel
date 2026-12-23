// SPDX-License-Identifier: MIT
module cyndl;
__exported import cynnl_common;
#ifdef CYNDL_COOP
__exported import cynnl_inline_eval_coopvec;
#else
__exported import cynnl_inline_eval;
#endif

// Packed inputs use the exact same order as cyndl::pack, including the
// optional eight illumination channels. Both outputs are demodulated.
public void cyndlEvalInline(CynnlInlineEvalDesc desc, CynnlInlineAddresses net,
    float inputs[CYNNL_MAX_HIDDEN], out float3 diffuseIncident, out float3 specularRadiance) {
    float y[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc,0u,net,inputs,y);
    diffuseIncident=float3(y[0],y[1],y[2]);
    specularRadiance=float3(y[3],y[4],y[5]);
}
