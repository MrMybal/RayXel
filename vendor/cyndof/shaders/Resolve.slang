struct Params {
    float4* input; float4* output;
    float* model; uint64_t samples;
    uint w,h,hidden,spp;
    float scale,invFocus,cap,rotation;
    uint blades,step;
    float4* work;
    float exact;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
// One pipeline runs every step. Without work memory only stepResolve runs and reads every neighbour up to
// the cap. With it, the work memory holds the near blur of each tile of 8 pixels (its own, then what reaches
// it) and the blocks of 2 and 4 pixels.
static const uint stepResolve=0,stepTiles=1,stepSpread=2,stepBlocks2=3,stepBlocks4=4,stepResolveTiled=5;
#define ND_BLOCKS
float3 ndColor(int2 q){return pc.input[q.y*pc.w+q.x].rgb;}
#include "CyNDOF.slang"
float ndCoc(int2 q){
    float z=pc.input[q.y*pc.w+q.x].a;
    return z>0?pc.scale*(pc.invFocus-1/z):ndNoDepth;
}
uint2 grid(uint size){return (uint2(pc.w,pc.h)+size-1)/size;}
uint cells(uint size){uint2 g=grid(size);return g.x*g.y;}
float4* blockAt(int level,uint2 q){
    return pc.work+2*(cells(8)+(level==2?cells(2):0)+q.y*grid(1u<<level).x+q.x);
}
NdBlock ndBlock(int level,int2 q){
    float4* at=blockAt(level,uint2(q));
    NdBlock b={at[0],at[1]};
    return b;
}
void tile(uint2 t){
    float3 near=0;
    const uint2 end=min(8*t+8,uint2(pc.w,pc.h));
    for(uint y=8*t.y;y<end.y;y++)
    for(uint x=8*t.x;x<end.x;x++){
        float b=-max(ndCoc(int2(x,y)),-pc.cap);
        if(b<=.5) continue;
        int k=b<=pc.exact?0:b<=2*pc.exact?1:2;
        near[k]=max(near[k],b);
    }
    pc.work[t.y*grid(8).x+t.x]=float4(near,0);
}
void spread(int2 t){
    const int2 g=int2(grid(8));
    const int r=int(ceil((pc.cap+2.5)/8));
    float3 near=0;
    for(int y=max(0,t.y-r);y<=min(g.y-1,t.y+r);y++)
    for(int x=max(0,t.x-r);x<=min(g.x-1,t.x+r);x++){
        float3 b=pc.work[y*g.x+x].xyz;
        // Shortest way between two pixels of the tiles, and half a block more on the side of the blocks.
        float d=length(float2(max(0,8*abs(int2(x,y)-t)-7)));
        near=max(near,select(d<b+float3(.5,1.5,3.5),b,float3(0)));
    }
    pc.work[cells(8)+t.y*g.x+t.x]=float4(near,0);
}
void block(int level,uint2 q){
    float4 near=0,far=0;
    float sum=0,least=pc.cap;
    const uint size=1u<<level;
    const uint2 end=min(size*(q+1),uint2(pc.w,pc.h));
    for(uint y=size*q.y;y<end.y;y++)
    for(uint x=size*q.x;x<end.x;x++){
        float b=ndCoc(int2(x,y));
        if(b>=ndNoDepth) continue;
        b=clamp(b,-pc.cap,pc.cap);
        float4 v=float4(ndColor(int2(x,y)),1);
        if(b>=-.5){far+=v;least=min(least,b);}
        else if(-b>level*pc.exact&&(level==2||-b<=2*pc.exact)){near+=v;sum-=b;}
    }
    if(near.a>0)near.a=128*near.a+sum/near.a;
    if(far.a>0)far.a=128*far.a+1+least;
    float4* at=blockAt(level,q);
    at[0]=near;at[1]=far;
}
[shader("compute")]
[numthreads(8,8,1)]
void csResolve(uint3 tid:SV_DispatchThreadID){
    const uint size=pc.step==stepBlocks2?2:pc.step==stepBlocks4?4:pc.step==stepTiles||pc.step==stepSpread?8:1;
    if(any(tid.xy>=grid(size)))return;
    if(pc.step==stepTiles){tile(tid.xy);return;}
    if(pc.step==stepSpread){spread(int2(tid.xy));return;}
    if(size>1){block(pc.step==stepBlocks2?1:2,tid.xy);return;}
    const uint i=tid.y*pc.w+tid.x;
    const int2 p=int2(tid.xy),limit=int2(pc.w,pc.h)-1;
    const float c=clamp(ndCoc(p),-pc.cap,pc.cap);
    NdOutput o;
    if(pc.step==stepResolveTiled){
        NdReach reach={pc.work[cells(8)+(tid.y/8)*grid(8).x+tid.x/8].xyz,pc.exact};
        if(all(reach.near==0)&&(abs(c)<=.5||ndCoc(p)>=ndNoDepth)){
            pc.output[i]=float4(ndColor(p),0);
            return;
        }
        o=ndGather(p,limit,c,pc.cap,pc.blades,pc.rotation,pc.model,pc.hidden,reach);
    }else{
        NdSample* s=(NdSample*)pc.samples;
        if(pc.spp>0)s=s+i*pc.spp;
        o=ndSpatial(p,limit,c,pc.cap,pc.blades,pc.rotation,pc.model,pc.hidden,s,pc.spp,pc.scale,pc.invFocus);
    }
    pc.output[i]=float4(o.color,o.alpha);
}
