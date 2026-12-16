// SPDX-License-Identifier: MIT
import cynpg;
import cynpg_door;
import cynnl;
struct DoorPC {uint width;uint height;uint spp;uint seed;uint lobeCount;uint guided;uint trainCapacity;uint trainOffset;float center;float doorWidth;float alpha;uint analyticLight;float3 emission;uint previousSpp;float kmax;uint allBounces;float doorBottom;float doorTop;float3 boundsLower;uint pad4;float3 boundsUpper;uint pad5;};
[[vk::push_constant]] ConstantBuffer<DoorPC> pc;
[[vk::binding(0,0)]] RWStructuredBuffer<CynpgQuery> queries;
[[vk::binding(1,0)]] StructuredBuffer<CynpgLobe> lobes;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> image;
[[vk::binding(3,0)]] RWStructuredBuffer<CynpgTrainingSample> samples;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> count;
[[vk::binding(5,0)]] StructuredBuffer<CynnlEncodingSliceDesc> encSlices;
[[vk::binding(6,0)]] StructuredBuffer<CynnlGridLevelDesc> levels;
[[vk::binding(7,0)]] ByteAddressBuffer encHalf;
[[vk::binding(8,0)]] StructuredBuffer<CynnlLayerDesc> layers;
[[vk::binding(9,0)]] ByteAddressBuffer weights;
[[vk::binding(10,0)]] StructuredBuffer<CynnlInlineEvalDesc> inlineDesc;
CynpgDoor door(){CynpgDoor s;s.center=pc.center;s.width=pc.doorWidth;s.bottom=pc.doorBottom;s.top=pc.doorTop;s.emission=pc.emission;s.analyticLight=pc.analyticLight!=0;return s;}
[shader("compute")][numthreads(64,1,1)]
void PrepareDoor(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    uint i=cynnlLinearThreadIndex(gid,gtid,64);if(i>=pc.width*pc.height)return;
    queries[i]=cynpgDoorCamera(door(),i%pc.width,i/pc.width,pc.width,pc.height);
    if(i==0)count[0]=min(pc.trainCapacity,pc.width*pc.height);
}
[shader("compute")][numthreads(64,1,1)]
void RenderDoor(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    uint i=cynnlLinearThreadIndex(gid,gtid,64),n=pc.width*pc.height;if(i>=n)return;
    CynpgMixture m;m.count=pc.guided!=0?pc.lobeCount:0;
    if(pc.guided!=0)for(uint k=0;k<pc.lobeCount;++k)m.lobes[k]=lobes[i*pc.lobeCount+k];
    uint rng=cynpgStreamSeed(i,pc.seed);float3 sum=0;
    uint trainIndex=(i+n-(pc.trainOffset%n))%n;
    for(uint j=0;j<pc.spp;++j){
        CynpgTrainingSample t;
        if(pc.allBounces!=0){uint chooser=cynpgStreamSeed(i,cynpgPcgHash(pc.seed)^(j*0x9e3779b9u+0x7f4a7c15u));uint depth=uint(floor(log(cynpgUniform(chooser))/log(.5)));
            sum+=cynpgDoorFullPath(door(),queries[i],m,pc.guided!=0,pc.alpha,depth,inlineDesc[0],pc.lobeCount,pc.kmax,pc.boundsLower,pc.boundsUpper,encSlices,levels,encHalf,layers,weights,rng,t);
        }else sum+=cynpgDoorPrimary(door(),queries[i],m,pc.guided!=0,pc.alpha,rng,t);
        if(j==0&&trainIndex<pc.trainCapacity)samples[trainIndex]=t;
    }
    float3 previous=pc.previousSpp!=0?image[i].xyz*float(pc.previousSpp):float3(0);
    image[i]=float4((sum+previous)/float(pc.spp+pc.previousSpp),1);
}
