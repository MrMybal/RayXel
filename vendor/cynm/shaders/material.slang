// SPDX-License-Identifier: MIT
// CyNM material kernels: decode of VkNetwork::recordInfer outputs (parameter clamps or GGX envelope)
// and the indirect chunk-count pass. Network evaluation itself stays in CyNNL's batch kernels.
import cynm;

// count: samples of this chunk; base: first sample of the chunk (indirect clamp);
// countWord: uint index of the indirect count inside the bound count slice.
struct Push {uint count;uint mode;uint indirect;uint countWord;uint base;uint chunkCount;uint pad0;uint pad1;float4 guide;};
[[vk::push_constant]] ConstantBuffer<Push> pc;

[[vk::binding(0,0)]] StructuredBuffer<float> inputs;
[[vk::binding(1,0)]] StructuredBuffer<float> raw;
[[vk::binding(2,0)]] RWStructuredBuffer<float> outputs;
[[vk::binding(3,0)]] StructuredBuffer<uint> counts;

uint sampleCount(){
  if(pc.indirect==0)return pc.count;
  uint c=counts[pc.countWord];
  return c>pc.base?min(pc.count,c-pc.base):0u;
}
// Mode 1: packed PBR parameters. Mode 2: positive modulation times the fixed GGX envelope.
void store(uint i,float o[CYNNL_MAX_HIDDEN]){
  if(pc.mode==1){
    for(uint j=0;j<14;j++){float v=o[j];outputs[i*14+j]=(j==3||j==4)?clamp(v,.1,.9):(j==5||j==6||j==9||j==13)?clamp(v,.08,1.):saturate(v);}
    return;
  }
  uint b=i*9;float3 a=float3(inputs[b+2],inputs[b+3],inputs[b+4]);float dz=inputs[b+7],zi=a.z+dz,zo=a.z-dz;float envelope=0;
  if(zo>0&&zi>0){
    float3 h=normalize(a);float gs=0,gc=0;float2 rough=float2(pc.guide.y,pc.guide.w);
    for(uint j=0;j<2;j++){float alpha=rough[j]*rough[j],aa=alpha*alpha;float gi=2*zi/(zi+sqrt(zi*zi+aa*max(0.f,1-zi*zi))),go=2*zo/(zo+sqrt(zo*zo+aa*max(0.f,1-zo*zo)));float mf=cynmGgxD(h,float2(alpha))*gi*go/(4*zi*zo);if(j==0)gs=mf;else gc=mf;}
    envelope=pc.guide.x/CYNM_PI+(1-pc.guide.x-pc.guide.z)*gs+pc.guide.z*gc;
  }
  for(uint j=0;j<3;j++)outputs[i*3+j]=saturate(o[j])*envelope;
}

[shader("compute")][numthreads(64,1,1)]
void mainDecodeRaw(uint3 gid:SV_GroupID,uint3 lid:SV_GroupThreadID){
  uint i=cynnlLinearThreadIndex(gid,lid,64);if(i>=sampleCount())return;
  uint od=pc.mode==1?14u:3u;float o[CYNNL_MAX_HIDDEN];
  for(uint j=0;j<od;j++)o[j]=raw[i*od+j];
  store(i,o);
}
// One thread per chunk: count of chunk k = clamp(count - k * chunk, 0, chunk), one uint per chunk.
[shader("compute")][numthreads(64,1,1)]
void mainChunkCount(uint3 tid:SV_DispatchThreadID){
  uint k=tid.x;if(k>=pc.chunkCount)return;
  uint c=counts[pc.countWord],base=k*pc.count;
  outputs[k]=asfloat(c>base?min(pc.count,c-base):0u);
}
