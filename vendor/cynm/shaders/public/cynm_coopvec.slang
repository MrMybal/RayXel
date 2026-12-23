// SPDX-License-Identifier: MIT
// CyNM's inline evaluation on the cooperative-vector path. Requires the spvCooperativeVectorNV
// capability and VK_NV_cooperative_vector. Import it next to cynm (see the unified interface at the
// end of cynm.slang): its non-generic overloads of cynmEvalInline, cynmEvalMaterialInline and
// cynmParametersInline take precedence over cynm's generic ones, with the same signatures.
module cynm_coopvec;
__exported import cynm;
__exported import cynnl_inline_eval_coopvec;

// Encoding + CoopVec MLP for one hidden width HidN in {16, 32, 64, 128} and at most 16 outputs (both
// CyNM modes): the same encoding, offsets and MLP calls as CyNNL's cynnlEvalInlineCoopVec, but one
// output shape per width. CyNNL's evaluator instantiates 16 shapes; its pipeline took minutes to
// compile on an RTX 3090. Storage: bound buffers or device addresses (CynnlArrayAt / CynnlBytesAt).
public void cynmEvalInlineCoopVec<int HidN, TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc, uint networkId, TSlices gSlices, TGridLevels gGridLevels, TEncParamsFp16 gEncParamsFp16,
    TCoopLayers gCoopLayers, TCoopBytes gCoopWeights, TCoopBytes gCoopBiases, float inVec[CYNNL_MAX_HIDDEN],
    out float outVec[CYNNL_MAX_HIDDEN]) {
  float enc[CYNNL_MAX_HIDDEN];
  cynnlInlineEncodeFp16(desc,networkId,gSlices,gGridLevels,gEncParamsFp16,inVec,enc);
  bool opt=desc.coopVecOptimalLayout!=0u;
  uint wStride=networkId*desc.coopVecWeightByteStride;
  CoopVec<half,16> y=cynnlMlpEvalCoopVecOut<HidN,16>(enc,desc.paddedEncodedDim,desc.numLayers,opt?0u:wStride/2u,opt?wStride:0u,networkId*desc.coopVecBiasHalfStride,opt,gCoopLayers,gCoopWeights,gCoopBiases,cynnlInlineActivationParams(desc));
  for(uint i=0;i<CYNNL_MAX_HIDDEN;++i)outVec[i]=0.0;
  for(uint i=0;i<desc.outputDim&&i<16u;++i)outVec[i]=float(y[int(i)]);
}
// Every width a CyNM profile has (Tiny 16, Small 32, Medium 64): three shapes in all. A host that
// knows its materials' width compiles only that one with -DCYNM_COOPVEC_HIDDEN_WIDTH=16, 32 or 64
// (pipeline creation of a CoopVec shape is the slow part on NVIDIA drivers).
void cynmCoopVecAnyWidth<TSlices : ICynnlArray<CynnlEncodingSliceDesc>, TGridLevels : ICynnlArray<CynnlGridLevelDesc>, TEncParamsFp16 : ICynnlBytes, TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CynnlInlineEvalDesc desc, TSlices s, TGridLevels g, TEncParamsFp16 e, TCoopLayers l, TCoopBytes w, TCoopBytes b,
    float inVec[CYNNL_MAX_HIDDEN], out float outVec[CYNNL_MAX_HIDDEN]) {
#if defined(CYNM_COOPVEC_HIDDEN_WIDTH)
  cynmEvalInlineCoopVec<CYNM_COOPVEC_HIDDEN_WIDTH>(desc,0u,s,g,e,l,w,b,inVec,outVec);
#else
  if(desc.hiddenWidth==16u)cynmEvalInlineCoopVec<16>(desc,0u,s,g,e,l,w,b,inVec,outVec);
  else if(desc.hiddenWidth==32u)cynmEvalInlineCoopVec<32>(desc,0u,s,g,e,l,w,b,inVec,outVec);
  else cynmEvalInlineCoopVec<64>(desc,0u,s,g,e,l,w,b,inVec,outVec);
#endif
}
// CoopVec path when the material's network runs it (CYNNL_INLINE_FLAG_COOPVEC_READY), FP16 otherwise.
public void cynmEvalInline(CynnlInlineEvalDesc desc,CynnlInlineBuffers net,float features[CYNNL_MAX_HIDDEN],out float raw[CYNNL_MAX_HIDDEN]){
  if(cynnlInlineCoopVecReady(desc))cynmCoopVecAnyWidth(desc,net.encodingSlices,net.gridLevels,net.encodingParamsFp16,net.coopLayers,net.coopWeights,net.coopBiases,features,raw);
  else net.cynnlEvalFp16(desc,0u,features,raw);
}
public void cynmEvalInline(CynnlInlineEvalDesc desc,CynnlInlineAddresses net,float features[CYNNL_MAX_HIDDEN],out float raw[CYNNL_MAX_HIDDEN]){
  if(cynnlInlineCoopVecReady(desc))cynmCoopVecAnyWidth(desc,CynnlArrayAt<CynnlEncodingSliceDesc>(net.encodingSlices),CynnlArrayAt<CynnlGridLevelDesc>(net.gridLevels),CynnlBytesAt(net.encodingParamsFp16),CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers),CynnlBytesAt(net.coopWeights),CynnlBytesAt(net.coopBiases),features,raw);
  else net.cynnlEvalFp16(desc,0u,features,raw);
}
public float3 cynmEvalMaterialInline(CynnlInlineEvalDesc desc,CynnlInlineBuffers net,float4 guide,uint mode,float2 uv,float lod,float3 wi,float3 wo){
  if(wi.z<=0||wo.z<=0)return float3(0);
  float f[CYNNL_MAX_HIDDEN],raw[CYNNL_MAX_HIDDEN];cynmFeatures(mode,uv,lod,wi,wo,f);cynmEvalInline(desc,net,f,raw);return cynmMaterialFromRaw(mode,guide,wi,wo,raw);
}
public float3 cynmEvalMaterialInline(CynnlInlineEvalDesc desc,CynnlInlineAddresses net,float4 guide,uint mode,float2 uv,float lod,float3 wi,float3 wo){
  if(wi.z<=0||wo.z<=0)return float3(0);
  float f[CYNNL_MAX_HIDDEN],raw[CYNNL_MAX_HIDDEN];cynmFeatures(mode,uv,lod,wi,wo,f);cynmEvalInline(desc,net,f,raw);return cynmMaterialFromRaw(mode,guide,wi,wo,raw);
}
public CynmPbrParameters cynmParametersInline(CynnlInlineEvalDesc desc,CynnlInlineBuffers net,float2 uv,float lod,float3 wo){
  float f[CYNNL_MAX_HIDDEN],raw[CYNNL_MAX_HIDDEN];cynmFeatures(1u,uv,lod,float3(0,0,1),wo,f);cynmEvalInline(desc,net,f,raw);return cynmDecodeParameters(raw);
}
public CynmPbrParameters cynmParametersInline(CynnlInlineEvalDesc desc,CynnlInlineAddresses net,float2 uv,float lod,float3 wo){
  float f[CYNNL_MAX_HIDDEN],raw[CYNNL_MAX_HIDDEN];cynmFeatures(1u,uv,lod,float3(0,0,1),wo,f);cynmEvalInline(desc,net,f,raw);return cynmDecodeParameters(raw);
}
