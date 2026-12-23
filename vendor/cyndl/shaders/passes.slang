// SPDX-License-Identifier: MIT
#include "shared.h"

struct Params {
    Bounds bounds;
    LightCond light;
    uint width,height,scale,dim;
    uint count,frame,spp,bounces;
    uint contract,split,mask,vary;
    float threshold;
    uint firstPixel;
    uint direction;
    float testRoughness,cameraX;
    uint referenceSeed;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
uint lowWidth(){return (pc.width+pc.scale-1)/pc.scale;}
uint anchor(uint i){
    uint w=lowWidth(),s=pc.scale;
    return min(pc.height-1,i/w*s+s/2)*pc.width+min(pc.width-1,i%w*s+s/2);
}
#if defined(PASS_PackGbufferInputs) || defined(PASS_BilateralUpsampleAndCompose)
[[vk::binding(0)]] StructuredBuffer<GBuffer> surfaces;
uint lowCount(){return lowWidth()*((pc.height+pc.scale-1)/pc.scale);}
// The j-th of the four low-resolution points around pixel i, and its weight.
float2 around(uint i,uint j,GBuffer g,out uint k){
    float2 xy=(float2(i%pc.width,i/pc.width)-float(pc.scale/2))/float(pc.scale);
    int2 uv=int2(floor(xy))+int2(j&1,j>>1);
    float2 area=1.f-abs(xy-float2(uv));
    int2 pos=clamp(uv,int2(0),int2(lowWidth(),(pc.height+pc.scale-1)/pc.scale)-1);
    k=uint(pos.y)*lowWidth()+uint(pos.x);
    GBuffer h=(GBuffer)0;
    uint a=anchor(k);
    h.depth=surfaces[a].depth;h.normal=surfaces[a].normal;h.roughness=surfaces[a].roughness;
    return bilateralWeights(g,h,area.x*area.y).xy;
}
#endif
#if defined(PASS_PackGbufferInputs) || defined(PASS_PrepareOnlineTrainSamples)
[[vk::binding(1)]] RWStructuredBuffer<float> inputs;
void packInputs(uint i,GBuffer g,LightCond light){
    uint j=i*pc.dim;
    float3 pos=unitBox(g.position,pc.bounds,pc.contract!=0);
    float3 direction=lightingDirection(g,pc.direction);
    [unroll] for(uint k=0;k<3;++k){
        inputs[j+k]=pos[k];inputs[j+3+k]=direction[k];inputs[j+6+k]=g.normal[k];
    }
    inputs[j+9]=saturate(g.roughness);inputs[j+10]=saturate(g.metallic);
    if(pc.dim==19){
        [unroll] for(uint k=0;k<3;++k)inputs[j+11+k]=light.sunDir[k];
        inputs[j+14]=light.timeOfDay;
        [unroll] for(uint k=0;k<4;++k)inputs[j+15+k]=light.lamps[k];
    }
}
#if defined(PASS_PackGbufferInputs)
// Until the composition writes it, the image holds for each thin pixel the place
// of its own prediction, after those of the low-resolution points.
[[vk::binding(2)]] RWStructuredBuffer<uint4> hdr;
// The number of predictions, then the groups of an indirect dispatch over them.
[[vk::binding(3)]] RWStructuredBuffer<uint> live;
[numthreads(128,1,1)]
void PackGbufferInputs(uint i:SV_DispatchThreadID){
    if(i>=pc.count)return;
    if(i<lowCount())packInputs(i,surfaces[anchor(i)],pc.light);
    if(pc.scale==1)return;
    GBuffer g=(GBuffer)0;
    g.depth=surfaces[i].depth;
    if(g.depth<=0)return;
    g.normal=surfaces[i].normal;g.roughness=surfaces[i].roughness;
    float sum=0;
    [unroll] for(uint j=0;j<4;++j){uint k;sum+=around(i,j,g,k).x;}
    if(!unanchored(sum))return;
    uint slot,values,stride;
    InterlockedAdd(live[0],1u,slot);
    inputs.GetDimensions(values,stride);
    if(slot<values/pc.dim){
        InterlockedMax(live[1],slot/128u+1u);
        packInputs(slot,surfaces[i],pc.light);
    }else slot=0xffffffffu;
    hdr[i]=uint4(0,0,0,slot);
}
#else
[[vk::binding(0)]] StructuredBuffer<Sample> samples;
[[vk::binding(2)]] RWStructuredBuffer<Lobes> targets;
[numthreads(128,1,1)]
void PrepareOnlineTrainSamples(uint i:SV_DispatchThreadID){
    if(i>=pc.count)return;
    Sample s=samples[i];
    packInputs(i,s.surface,s.light);
    targets[i]=s.target;
}
#endif
#elif defined(PASS_BilateralUpsampleAndCompose)
[[vk::binding(1)]] StructuredBuffer<Lobes> low;
[[vk::binding(2)]] RWStructuredBuffer<uint4> hdr;
[[vk::binding(3)]] RWStructuredBuffer<Lobes> splitOut;
[[vk::binding(4)]] StructuredBuffer<SunMask> masks;
[numthreads(128,1,1)]
void BilateralUpsampleAndCompose(uint i:SV_DispatchThreadID){
    if(i>=pc.width*pc.height)return;
    GBuffer g=surfaces[i];
    Lobes b={rgb(0),rgb(0)};
    if(g.depth>0){
        if(pc.scale==1)b=low[i];
        else{
            float2 sums=0;
            [unroll] for(uint j=0;j<4;++j){
                uint k;
                float2 w=around(i,j,g,k);
                b.diffuseIncident+=low[k].diffuseIncident*w.x;
                b.specularRadiance+=low[k].specularRadiance*w.y;
                sums+=w;
            }
            if(unanchored(sums.x)){
                // Black only if the thin pixels exceed the inference capacity.
                uint slot=hdr[i].w;
                b=(Lobes)0;
                if(slot!=0xffffffffu)b=low[slot];
            }else{
                b.diffuseIncident/=max(sums.x,1e-12f);
                b.specularRadiance/=max(sums.y,1e-12f);
            }
        }
        if(pc.mask!=0)b=correctSun(b,masks[i]);
    }
    if(pc.split!=0)splitOut[i]=b;
    Pixel p=shade(g,b,pc.threshold);
    hdr[i]=uint4(asuint(p.litHDR),asuint(p.mirror));
}
#elif defined(PASS_InlineFp16) || defined(PASS_InlineCoopVec)
import cyndl;
// Specialise the general CyNNL evaluator before the driver's optimisation
// passes. Otherwise it compiles every hidden width and every output tile.
[vk::constant_id(0)] const uint cyndlWidth=32u;
[vk::constant_id(1)] const uint cyndlEncoded=32u;
struct InlineData {CynnlInlineEvalDesc desc;CynnlInlineAddresses addresses;};
[[vk::binding(0)]] StructuredBuffer<float> packed;
[[vk::binding(1)]] RWStructuredBuffer<Lobes> results;
[[vk::binding(2)]] StructuredBuffer<InlineData> meta;
[numthreads(128,1,1)]
#if defined(PASS_InlineCoopVec)
void InlineCoopVec(uint i:SV_DispatchThreadID)
#else
void InlineFp16(uint i:SV_DispatchThreadID)
#endif
{
    if(i>=pc.count)return;
    float x[CYNNL_MAX_HIDDEN];
    for(uint k=0;k<pc.dim;k++)x[k]=packed[i*pc.dim+k];
    Lobes b;
    CynnlInlineEvalDesc desc=meta[0].desc;
    desc.hiddenWidth=cyndlWidth;
    desc.paddedEncodedDim=cyndlEncoded;
    desc.outputDim=6u;
    cyndlEvalInline(desc,meta[0].addresses,x,b.diffuseIncident,b.specularRadiance);
    results[i]=b;
}
#else
#include "scene.h"
[[vk::binding(0)]] RWStructuredBuffer<GBuffer> scene;
#if defined(PASS_GenerateGBuffer)
[numthreads(128,1,1)]
void GenerateGBuffer(uint i:SV_DispatchThreadID){
    if(i<pc.count)scene[i]=primary(i,pc.width,pc.height,pc.testRoughness,pc.cameraX);
}
#elif defined(PASS_TraceSamples)
[[vk::binding(1)]] RWStructuredBuffer<Sample> training;
[numthreads(128,1,1)]
void TraceSamples(uint i:SV_DispatchThreadID){
    if(i>=pc.count)return;
    uint key=scramble(i+pc.frame*pc.count);
    Sample s;
    s.surface=scene[sampleIndex(i,pc.count,pc.width*pc.height,key)];
    s.light=pc.light;
    if(pc.vary!=0)s.light=trainingLight(key);
    s.target=integrate(s.surface,s.light,key+5,pc.spp,pc.bounces,pc.testRoughness);
    training[i]=s;
}
#else
[[vk::binding(1)]] RWStructuredBuffer<Pixel> gt;
[numthreads(128,1,1)]
void GroundTruth(uint localIndex:SV_DispatchThreadID){
    if(localIndex>=pc.count)return;
    uint i=pc.firstPixel+localIndex;
    GBuffer g=scene[i];
    gt[i]=shade(g,integrate(g,pc.light,i^pc.referenceSeed,pc.spp,pc.bounces,pc.testRoughness),0.f);
}
#endif
#endif
