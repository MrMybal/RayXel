struct Params {
    float4* input; float4* output;
    float* model; uint64_t samples;
    uint w,h,hidden,spp;
    float scale,invFocus,cap,rotation;
    uint blades;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
float3 ndColor(int2 q){return pc.input[q.y*pc.w+q.x].rgb;}
float ndCoc(int2 q){return pc.scale*(pc.invFocus-1/max(1e-6,pc.input[q.y*pc.w+q.x].a));}
#include "CyNDOF.slang"
[shader("compute")]
[numthreads(8,8,1)]
void csResolve(uint3 tid:SV_DispatchThreadID){
    if(tid.x>=pc.w||tid.y>=pc.h)return;
    uint i=tid.y*pc.w+tid.x;
    NdSample* s=(NdSample*)pc.samples;
    if(pc.spp>0)s=s+i*pc.spp;
    NdOutput o=ndSpatial(int2(tid.xy),int2(pc.w,pc.h)-1,clamp(ndCoc(int2(tid.xy)),-pc.cap,pc.cap),
        pc.cap,pc.blades,pc.rotation,pc.model,pc.hidden,s,pc.spp,pc.scale,pc.invFocus);
    pc.output[i]=float4(o.color,o.alpha);
}

