// SPDX-License-Identifier: MIT
import cynm;
import cynm_reference;
struct Push {uint size;uint spp;uint kind;uint path;uint mode;uint pad0;uint pad1;uint pad2;float4 guide;float4 proposal;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
// Binding 0 is VkNeuralMaterial::inlineDesc(), 1-5 inlineBindings().forPath(InlinePath::Fp16).
[[vk::binding(0,0)]] StructuredBuffer<CynnlInlineEvalDesc> desc;
[[vk::binding(1,0)]] StructuredBuffer<CynnlEncodingSliceDesc> slices;
[[vk::binding(2,0)]] StructuredBuffer<CynnlGridLevelDesc> grids;
[[vk::binding(3,0)]] ByteAddressBuffer encodingHalf;
[[vk::binding(4,0)]] StructuredBuffer<CynnlLayerDesc> layers;
[[vk::binding(5,0)]] ByteAddressBuffer weights;
[[vk::binding(6,0)]] RWStructuredBuffer<float4> pixels;
[[vk::binding(7,0)]] StructuredBuffer<float> fallback;
uint randomBits(inout uint state){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
float random(inout uint state){return float(randomBits(state)>>8)*(1.f/16777216.f);}
float3 env(float3 w){float sky=saturate(w.y*.5+.5),sun=pow(saturate(dot(w,normalize(float3(-.4,.7,1)))),128);return lerp(float3(.12,.1,.08),float3(.45,.65,1.1),sky)+float3(8,6,4)*sun;}
float3 eval(uint kind,float2 uv,float lod,CynmPbrParameters param,float3 wi,float3 wo){
  if(kind==0)return cynmReferenceBrdf(0,uv,lod,wi,wo);
  if(kind==1||kind==3)return cynmEvalPbr(param,wi,wo);
  float features[CYNNL_MAX_HIDDEN],raw[CYNNL_MAX_HIDDEN];cynmFeatures(2,uv,lod,wi,wo,features);
  cynnlEvalInlineFp16(desc[0],0,slices,grids,encodingHalf,layers,weights,features,raw);return cynmDecodeBrdf(float3(raw[0],raw[1],raw[2]),pc.guide,wi,wo);
}
[shader("compute")][numthreads(8,8,1)]void mainRender(uint3 tid:SV_DispatchThreadID){if(tid.x>=pc.size||tid.y>=pc.size)return;uint i=tid.x+tid.y*pc.size;uint x=tid.x,y=tid.y,state=i+12345;float sx=(2*(x+.5)/pc.size-1)*1.12,sy=(1-2*(y+.5)/pc.size)*1.12;float3 color=float3(.028,.035,.055);
  if(sx*sx+sy*sy<1){float3 n=float3(sx,sy,sqrt(1-sx*sx-sy*sy)),t=normalize(cross(float3(0,1,0),n)),bit=cross(n,t),wo=float3(t.z,bit.z,n.z);float2 uv=float2(.5+atan2(n.z,n.x)/(2*CYNM_PI),acos(n.y)/CYNM_PI);float lod=clamp(log2(512.f/pc.size),0.,3.);float raw[CYNNL_MAX_HIDDEN];for(uint j=0;j<14;j++)raw[j]=fallback[j];
    if(pc.kind==1){float features[CYNNL_MAX_HIDDEN];cynmFeatures(1,uv,lod,float3(0,0,1),wo,features);cynnlEvalInlineFp16(desc[0],0,slices,grids,encodingHalf,layers,weights,features,raw);}
    CynmPbrParameters p=cynmDecodeParameters(raw);float3 dirs[3]={normalize(float3(-.4,.65,1)),normalize(float3(.8,.3,.6)),normalize(float3(-.5,-.5,.5))};float3 intensities[3]={float3(2.8,2.4,1.9),float3(.4,.6,1.2),float3(.5,.25,.2)};color=float3(0);
    for(uint k=0;k<3;k++){float3 w=dirs[k],wi=float3(dot(w,t),dot(w,bit),dot(w,n));if(wi.z>0)color+=eval(pc.kind,uv,lod,p,wi,wo)*intensities[k]*wi.z;}
    for(uint k=0;k<pc.spp;k++){float3 wi;float pdf;if(pc.path!=0){float choose=random(state),u=random(state),v=random(state);wi=cynmSampleGuide(pc.proposal,wo,choose,float2(u,v),pdf);if(wi.z<=0||pdf<=0)continue;}else{float u=(k+.5)/pc.spp,phi=2*CYNM_PI*fmod(k*.61803398875,.999999),r=sqrt(u);wi=float3(r*cos(phi),r*sin(phi),sqrt(1-u));pdf=wi.z/CYNM_PI;}float3 world=t*wi.x+bit*wi.y+n*wi.z;color+=eval(pc.kind,uv,lod,p,wi,wo)*env(world)*(wi.z/(pdf*pc.spp));}
  }pixels[i]=float4(color,1);
}
