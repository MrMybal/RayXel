// SPDX-License-Identifier: MIT
#include "shared.h"
#include "quality.h"
struct QualityParams {
    Bounds bounds;
    uint width,height,scale,count;
    uint frame,history,separate,logged;
    uint contract,direction,temporal,mixed;
    uint batch,cursor,available,saveCount;
    uint guided,hasGuide;
    uint reconstruct,track,reuse;
    uint screen;
    float pixelSpread,radius;
    uint rawGradient;
    uint step;
};
[[vk::push_constant]] ConstantBuffer<QualityParams> q;
// 48 bytes. The lobes are half floats in the order of Radiance, then the error.
struct History {
    float3 position;
    uint normal; // kNoSurface on the background
    uint ids,params,view;
    uint light[5];
};
static const uint kNoSurface=0xffffffffu;
float3 halves3(uint a,uint b){return float3(f16tof32(a&65535u),f16tof32(a>>16),f16tof32(b&65535u));}
float2 surfaceParams(uint v){return float2(v&65535u,v>>16)/65535.f;}
uint3 settled(float3 v,float3 last,float3 now){
    return uint3(qSettled(v.x,last.x,now.x),qSettled(v.y,last.y,now.y),qSettled(v.z,last.z,now.z));
}
// A value of the host that is not finite costs the frame it comes with. Without
// these tests it would stay in the history, the examples or the weights: every
// blend with it gives the same again, and max or min may keep either operand.
// A sum tells for all its terms, at the price of one test.
bool finite(float3 v){return isfinite(v.x+v.y+v.z);}
bool finite(Radiance r){return finite(r.diffuse+r.specular+r.transmitted);}
// What a pixel keeps of the last frame.
struct Kept {
    float3 normal,view;
    float error;
    Radiance lighting;
};
float2 directionTrust(QualitySurface a,Kept h){
    float3 oldRay=reflect(-h.view,h.normal);
    float3 newRay=reflect(-a.g.view,a.g.normal);
    float2 delta=max(0.f,1.f-float2(dot(oldRay,newRay),dot(h.view,a.g.view))-4e-6f);
    // Narrow glossy lobes are more sensitive to an angular change.
    float width=max(.02f,a.g.roughness*a.g.roughness);
    return exp2(-2.f*delta/(width*width));
}
#if !defined(PASS_QualityGradient)
[[vk::binding(0)]] StructuredBuffer<QualitySurface> surface;
// Slang does not keep a structure read from a buffer in registers: each
// function that receives `surface[i]` reads its fields from the buffer again,
// and GPU time here follows the number of values read. Copy the fields once
// into a local value, and read only what a neighbour tap compares.
QualitySurface loadSurface(uint i){
    QualitySurface s;
    s.g.position=surface[i].g.position;
    s.g.depth=surface[i].g.depth;
    s.g.normal=surface[i].g.normal;
    s.g.roughness=surface[i].g.roughness;
    s.g.view=surface[i].g.view;
    s.g.metallic=surface[i].g.metallic;
    s.g.albedo=surface[i].g.albedo;
    s.g.emissive=surface[i].g.emissive;
    s.kd=surface[i].kd;
    s.f0=surface[i].f0;
    s.kt=surface[i].kt;
    s.ior=surface[i].ior;
    s.transmission=surface[i].transmission;
    s.coat=surface[i].coat;
    s.subsurface=surface[i].subsurface;
    s.material=surface[i].material;
    s.instance=surface[i].instance;
    s.motionX=surface[i].motionX;
    s.motionY=surface[i].motionY;
    return s;
}
struct SurfaceKey {
    float3 position,normal;
    float depth,roughness,transmission;
    uint material,instance;
};
SurfaceKey surfaceKey(uint i){
    SurfaceKey k;
    k.position=surface[i].g.position;
    k.normal=surface[i].g.normal;
    k.depth=surface[i].g.depth;
    k.roughness=surface[i].g.roughness;
    k.transmission=surface[i].transmission;
    k.material=surface[i].material;
    k.instance=surface[i].instance;
    return k;
}
SurfaceKey surfaceKey(QualitySurface a){
    SurfaceKey k={a.g.position,a.g.normal,a.g.depth,a.g.roughness,a.transmission,a.material,a.instance};
    return k;
}
#endif
uint lowWidth(){return (q.width+q.scale-1)/q.scale;}
uint lowHeight(){return (q.height+q.scale-1)/q.scale;}
uint anchor(uint i){
    return min(q.height-1,i/lowWidth()*q.scale+q.scale/2)*q.width+
           min(q.width-1,i%lowWidth()*q.scale+q.scale/2);
}
uint hashPixel(uint v){
    v ^= v >> 16; v*=0x7feb352du; v ^= v >> 15; v*=0x846ca68bu;return v^(v>>16);
}
#if defined(PASS_QualitySelect)
[[vk::binding(3)]] StructuredBuffer<float3> displacement;
#elif defined(PASS_QualityPrepare)
[[vk::binding(8)]] StructuredBuffer<float3> displacement;
#elif defined(PASS_QualityResolve)
[[vk::binding(13)]] StructuredBuffer<float3> displacement;
#elif defined(PASS_QualityCollect)
[[vk::binding(9)]] StructuredBuffer<float3> displacement;
#endif
#if defined(PASS_QualitySelect) || defined(PASS_QualityPrepare) || defined(PASS_QualityResolve) || defined(PASS_QualityCollect)
// Where the surface of pixel i was in the last frame. The host may give no
// displacement: the buffer bound in its place holds no element.
float3 formerPosition(uint i,float3 position){
    uint n,stride;
    displacement.GetDimensions(n,stride);
    return i<n ? position-displacement[i] : position;
}
#endif
// `former` is the position of a in the last frame.
bool sameSurface(QualitySurface a,float3 former,History h){
    float2 params=surfaceParams(h.params);
    float tolerance=max(.001f,2.5f*a.g.depth/float(q.height));
    return h.normal!=kNoSurface && h.ids==qSurfaceIds(a.material,a.instance) &&
           qSamePlace(former-h.position,a.g.normal,a.g.view,tolerance) &&
           dot(qUnpackUnit(h.normal),a.g.normal)>.96f &&
           abs(a.g.roughness-params.x)<.05f && abs(a.transmission-params.y)<.01f;
}
#if defined(PASS_QualityGather) || defined(PASS_QualityFilter)
// Integrate a cosine-weighted horizon in each half-slice. Angles start
// at the eye vector. The solid-angle Jacobian is sin(theta).
struct ScreenLight {
    float3 bounce;
    float coverage,occlusion;
};
float horizonIntegral(float nv,float nt,float theta){
    float s=sin(theta), c=cos(theta);
    return .5f*(nv*s*s+nt*(theta-s*c));
}
bool screenReceiver(QualitySurface a){
    return a.g.depth>0 && a.transmission<.01f && a.subsurface<.01f &&
           a.g.metallic<.99f && any(a.kd>.001f) && !any(a.g.emissive>0);
}
bool screenReceiver(uint i){
    return surface[i].g.depth>0 && surface[i].transmission<.01f && surface[i].subsurface<.01f &&
           surface[i].g.metallic<.99f && any(surface[i].kd>.001f) && !any(surface[i].g.emissive>0);
}
uint gatherWidth(){return (q.width+1u)/2u;}
#endif
#if defined(PASS_QualityResolve) || defined(PASS_QualityFilter)
// Diffuse is demodulated, specular stays in History. Moments track the raw
// log luminance of the two lobes independently.
struct Statistics {
    float3 diffuse;
    float hitDistance;
    float2 means,variance;
};
// 16 bytes: the same, as half floats.
struct PackedStatistics {
    uint diffuse,blueHit,means,variance;
};
#endif
#if defined(PASS_QualityResolve)
[[vk::binding(10)]] StructuredBuffer<PackedStatistics> lastStats;
#endif
#if defined(PASS_QualitySelect) || defined(PASS_QualityResolve)
[[vk::binding(1)]] StructuredBuffer<History> past;
#elif defined(PASS_QualityPrepare)
[[vk::binding(6)]] StructuredBuffer<History> past;
#endif
#if defined(PASS_QualitySelect) || defined(PASS_QualityResolve) || defined(PASS_QualityPrepare)
History loadPast(uint i){
    History h;
    h.position=past[i].position;
    h.normal=past[i].normal;
    h.ids=past[i].ids;
    h.params=past[i].params;
    h.view=past[i].view;
    [unroll] for(uint j=0;j<5;++j)h.light[j]=past[i].light[j];
    return h;
}
Radiance lightingOf(History h){
    Radiance r;
    r.diffuse=halves3(h.light[0],h.light[1]);
    r.specular=halves3((h.light[1]>>16)|(h.light[2]<<16),h.light[2]>>16);
    r.transmitted=halves3(h.light[3],h.light[4]);
    return r;
}
bool reproject(uint i,QualitySurface a,out Kept h,out float3 diffuseHistory){
    h=(Kept)0;
    diffuseHistory=0;
    if(q.history==0 || a.g.depth<=0)return false;
    float2 m=float2(a.motionX*q.width,a.motionY*q.height);
    if(!all(isfinite(m)))return false;
    float2 xy=float2(i%q.width,i/q.width)+m;
    float2 nearest=xy+.5f;
    if(any(nearest<0.f)||any(nearest>=float2(q.width,q.height)))return false;
    uint nearestId=uint(nearest.y)*q.width+uint(nearest.x);
    History nearestPast=loadPast(nearestId);
    float3 former=formerPosition(i,a.g.position);
    // A visible neighbour cannot resurrect a hidden centre.
    if(!sameSurface(a,former,nearestPast))return false;
    h.normal=qUnpackUnit(nearestPast.normal);
    h.view=qUnpackUnit(nearestPast.view);
    h.error=f16tof32(nearestPast.light[4]>>16);
    h.lighting=lightingOf(nearestPast);
#if defined(PASS_QualityResolve) || defined(PASS_QualityPrepare)
    if(q.temporal!=0 && any(m!=0.f)){
        float2 base=floor(xy);
        Radiance sum=(Radiance)0;
        float coverage=0.f;
        [unroll] for(uint j=0;j<4;++j){
            float2 uv=base+float2(j&1,j>>1);
            if(any(uv<0.f)||any(uv>=float2(q.width,q.height)))continue;
            float2 w=1.f-abs(uv-xy);
            float area=w.x*w.y;
            if(area<=0.f)continue;
            uint id=uint(uv.y)*q.width+uint(uv.x);
            History tap=loadPast(id);
            if(!sameSurface(a,former,tap))continue;
#if defined(PASS_QualityResolve)
            if(q.reuse!=0)diffuseHistory+=halves3(lastStats[id].diffuse,lastStats[id].blueHit)*area;
#endif
            Radiance light=lightingOf(tap);
            sum.diffuse+=light.diffuse*area;
            sum.specular+=light.specular*area;
            sum.transmitted+=light.transmitted*area;
            coverage+=area;
        }
        if(coverage<.5f)return false;
        h.lighting.diffuse=sum.diffuse/coverage;
        h.lighting.specular=sum.specular/coverage;
        h.lighting.transmitted=sum.transmitted/coverage;
        diffuseHistory/=coverage;
    }
#if defined(PASS_QualityResolve)
    else if(q.reuse!=0)diffuseHistory=halves3(lastStats[nearestId].diffuse,lastStats[nearestId].blueHit);
#endif
#endif
    return true;
}
bool reproject(uint i,QualitySurface a,out Kept h){
    float3 unused;
    return reproject(i,a,h,unused);
}
#endif
#if defined(PASS_QualitySelect)
// One unique pixel per stratum. A rotating role gives every region a
// uniform baseline and a chance to receive each targeted budget.
[[vk::binding(2)]] RWStructuredBuffer<uint> indices;
[numthreads(128,1,1)]
void QualitySelect(uint i:SV_DispatchThreadID){
    if(i>=q.count)return;
    uint n=q.width*q.height,span=n/q.count,extra=n%q.count;
    uint begin=i*span+min(i,extra);
    span+=uint(i<extra);
    uint key=hashPixel(i+q.frame*0x9e3779b9u);
    uint candidate=begin+key%span;
    uint role=(i+q.frame)%10;
    if(q.mixed!=0 && role>=6){
        float best=0;
        // Permute columns only among strata of the same role. This lets
        // a wall stratum find a distant highlight without duplicate picks.
        uint blocks=q.count/10u;
        // A randomized start breaks ties. If nobody qualifies keep the uniform pick.
        for(uint j=0;j<min(span,128u);++j){
            uint offset=(key%span+j)%span;
            uint k=begin+offset;
            if(blocks>1 && i<blocks*10 && offset<n/q.count){
                uint shift=hashPixel(offset+q.frame*13u)%blocks;
                uint z=((i/10u+shift)%blocks)*10u+i%10u;
                k=z*(n/q.count)+min(z,extra)+offset;
            }
            if(j==0)candidate=k;
            QualitySurface a=loadSurface(k);
            if(a.g.depth<=0)continue;
            float score;
            if(role==6)score=float(a.transmission>.01f || (a.g.roughness<.08f && a.g.metallic<.4f));
            else if(role==7)score=float(a.g.metallic>.4f || a.g.roughness<.18f);
            else{
                Kept h;
                bool valid=reproject(k,a,h);
                score=role==8?(valid?h.error:0.f):float(!valid);
            }
            if(score>best){best=score;candidate=k;if(role!=8)break;}
        }
    }
    indices[i]=candidate;
}
#elif defined(PASS_QualityPrepare) || defined(PASS_QualityPack)
[[vk::binding(1)]] RWStructuredBuffer<float> inputs;
void packQuality(uint i,QualitySurface a){
    uint j=i*15;
    float3 p=unitBox(a.g.position,q.bounds,q.contract!=0);
    float3 d=lightingDirection(a.g,q.direction);
    float3 n=a.g.normal, m=float3(saturate(a.g.roughness),saturate(a.g.metallic),a.ior*.5f);
    float3 o=float3(a.transmission,a.coat,a.subsurface);
    if(!finite(p+d+n+m+o))p=d=n=m=o=float3(0.f);
    [unroll] for(uint k=0;k<3;++k){
        inputs[j+k]=p[k];inputs[j+3+k]=d[k];inputs[j+6+k]=n[k];inputs[j+9+k]=m[k];inputs[j+12+k]=o[k];
    }
}
#if defined(PASS_QualityPrepare)
[[vk::binding(2)]] StructuredBuffer<QualitySample> samples;
[[vk::binding(3)]] RWStructuredBuffer<float> trainA;
[[vk::binding(4)]] RWStructuredBuffer<float> trainB;
[[vk::binding(5)]] RWStructuredBuffer<float> replay;
[[vk::binding(7)]] StructuredBuffer<float3> directDiffuse;
// Offset each stratum separately. A common rotation locks the replay slots
// to either even or odd roles when the stride is even (e.g. 8192 / 512).
bool saveSlot(uint i, out uint bucket){
    uint save=max(q.saveCount,1u);
    uint rotated=q.guided!=0 ? i : (i+q.frame%q.count)%q.count;
    bucket=rotated*save/q.count;
    uint first=(bucket*q.count+save-1)/save;
    if(q.guided==0)return q.saveCount!=0 && rotated==first;
    uint span=((bucket+1)*q.count+save-1)/save-first;
    uint phase=hashPixel(bucket^((q.frame/span)*0x9e3779b9u))%span;
    return q.saveCount!=0 && i==first+(phase+q.frame%span)%span;
}
[numthreads(128,1,1)]
void QualityPrepare(uint i:SV_DispatchThreadID){
    if(i>=q.batch)return;
    Radiance t;
    // Replay only anchored direct diffuse, specular and transmission. The
    // indirect head is supervised exclusively by fresh path measurements.
    float3 indirect=rgb(-1.f);
    if(i<q.count){
        // With more samples than points, q.step of them per point, each point
        // takes one of its own, another at each frame.
        uint source=i;
        if(q.step>1)source=i*q.step+hashPixel(i^(q.frame*0x9e3779b9u))%q.step;
        QualitySample sample=samples[source];
        QualitySurface a=loadSurface(min(sample.pixel,q.width*q.height-1));
        packQuality(i,a);
        t=qLabels(a,sample.light,q.logged!=0);
        if(q.guided!=0 && a.g.depth>0)
            indirect=qSeparateDiffuse(a,sample.light.diffuse,directDiffuse[source],q.logged!=0,t);
        if(!finite(t) || !finite(indirect))
            t.diffuse=t.specular=t.transmitted=indirect=rgb(-1.f);
        uint bucket;
        if(saveSlot(i,bucket)){
            uint dst=((q.cursor+bucket)&65535u)*24u;
            Kept h;
            bool valid=reproject(min(sample.pixel,q.width*q.height-1),a,h);
            Radiance anchorLight=qLabels(a,qModulate(a,h.lighting),q.logged!=0);
            if(!valid || !finite(anchorLight))
                anchorLight.diffuse=anchorLight.specular=anchorLight.transmitted=rgb(-1.f);
            // A glint at a different view angle is not a training target.
            if(q.guided!=0 && valid){
                float2 trust=directionTrust(a,h);
                bool moving=length(float2(a.motionX*q.width,a.motionY*q.height))*(1080.f/q.height)>.5f;
                if(moving || trust.x<.9f)anchorLight.specular=rgb(-1.f);
                if(moving || trust.y<.9f)anchorLight.transmitted=rgb(-1.f);
            }
            [unroll] for(uint j=0;j<15;++j) replay[dst+j]=inputs[i*15+j];
            [unroll] for(uint j=0;j<3;++j){
                replay[dst+15+j]=anchorLight.diffuse[j];
                replay[dst+18+j]=anchorLight.specular[j];
                replay[dst+21+j]=anchorLight.transmitted[j];
            }
        }
    }else{
        uint age=hashPixel(i+q.frame*0x9e3779b9u)%max(1u,q.available);
        uint src=((q.cursor-1u-age)&65535u)*24u;
        [unroll] for(uint j=0;j<15;++j)inputs[i*15+j]=replay[src+j];
        [unroll] for(uint j=0;j<3;++j){
            t.diffuse[j]=replay[src+15+j];
            t.specular[j]=replay[src+18+j];
            t.transmitted[j]=replay[src+21+j];
        }
    }
    [unroll] for(uint k=0;k<3;++k){
        trainA[i*(q.separate!=0?(q.guided!=0?6:3):9)+k]=t.diffuse[k];
        if(q.guided!=0)trainA[i*6+3+k]=indirect[k];
        if(q.separate!=0){trainB[i*6+k]=t.specular[k];trainB[i*6+3+k]=t.transmitted[k];}
        else {trainA[i*9+3+k]=t.specular[k];trainA[i*9+6+k]=t.transmitted[k];}
    }
}
#else
[[vk::binding(2)]] RWStructuredBuffer<uint> fallback;
[[vk::binding(3)]] RWStructuredBuffer<uint> count;
#endif
#endif
#if defined(PASS_QualityGradient)
[[vk::binding(0)]] StructuredBuffer<float> trainingOutput;
[[vk::binding(1)]] StructuredBuffer<float> label;
[[vk::binding(2)]] RWStructuredBuffer<float> gradient;
[numthreads(128,1,1)]
void QualityGradient(uint i:SV_DispatchThreadID) {
    if(i<q.count) gradient[i]=qGradient(trainingOutput[i],label[i],q.logged!=0,q.rawGradient!=0)/float(q.count);
}
#endif
#if defined(PASS_QualityPack) || defined(PASS_QualityResolve)
float2 weight(uint i,uint j,SurfaceKey a,out uint k){
    float2 xy=(float2(i%q.width,i/q.width)-float(q.scale/2))/float(q.scale);
    int2 uv=int2(floor(xy))+int2(j&1,j>>1);
    float2 area=1.f-abs(xy-float2(uv));
    int2 p=clamp(uv,int2(0),int2(lowWidth(),lowHeight())-1);
    k=uint(p.y)*lowWidth()+uint(p.x);
    SurfaceKey b=surfaceKey(anchor(k));
    if(a.material!=b.material || a.instance!=b.instance ||
       abs(a.transmission-b.transmission)>.05f || abs(a.roughness-b.roughness)>.2f ||
       dot(a.normal,b.normal)<.85f || abs(a.depth-b.depth)>.06f*a.depth)return float2(0);
    GBuffer g=(GBuffer)0, h=(GBuffer)0;
    g.depth=a.depth; g.normal=a.normal; g.roughness=a.roughness;
    h.depth=b.depth; h.normal=b.normal; h.roughness=b.roughness;
    return bilateralWeights(g,h,area.x*area.y).xy;
}
#endif
#if defined(PASS_QualityResolve) || defined(PASS_QualityFilter)
float2 unpackPair(uint v){return float2(f16tof32(v&65535u),f16tof32(v>>16));}
float logLuma(float3 c){
    return log2(1.f+max(0.f,dot(c,float3(.2126f,.7152f,.0722f))));
}
float2 updateVariance(float2 value,float2 mean,float2 variance,float rate){
    float2 delta=value-mean;
    return (1.f-rate)*(variance+rate*delta*delta);
}
float trackingWeight(float currentDistance,float lastDistance,float roughness){
    if(currentDistance<=0 || lastDistance<=0)return 0.f;
    float delta=abs(currentDistance-lastDistance)/max(currentDistance,lastDistance);
    return saturate(1.f-delta/(.12f+.5f*roughness));
}
float2 spatialStrength(float2 variance){
    // Bank a small variance floor to ignore quantization at rest.
    return saturate((sqrt(max(variance,0.f))-.006f)*14.f);
}
float planeWeight(float3 displacement,float3 normal,float pixelSize){
    float deviation=abs(dot(displacement,normal))/max(pixelSize,1e-6f);
    return saturate(1.f-2.f*deviation);
}
#endif
#if defined(PASS_QualityPack)
[numthreads(128,1,1)]
void QualityPack(uint i:SV_DispatchThreadID){
    if(i>=q.width*q.height)return;
    if(i<lowWidth()*lowHeight())packQuality(i,loadSurface(anchor(i)));
    if(q.scale==1)return;
    fallback[i]=0xffffffffu;
    if(anchor((i/q.width/q.scale)*lowWidth()+i%q.width/q.scale)==i)return;
    SurfaceKey a=surfaceKey(i);
    if(a.depth<=0)return;
    float sum=0;
    [unroll] for(uint j=0;j<4;++j){uint k;sum+=weight(i,j,a,k).y;}
    if(sum>1e-8f)return;
    // Each low-res anchor already has a prediction. Only non-anchors
    // can append, so the combined list cannot exceed the full pixel count.
    // It can exceed the buffers, until the session has read the count and
    // made them larger: these pixels then blend the anchors all the same.
    uint slot,values,stride;
    InterlockedAdd(count[0],1u,slot);
    inputs.GetDimensions(values,stride);
    if(slot>=values/15u)return;
    fallback[i]=slot;
    packQuality(slot,loadSurface(i));
}
#elif defined(PASS_QualityResolve)
// Network outputs, as one vector per lobe: 1, 2 or 3 lobes per prediction.
[[vk::binding(2)]] StructuredBuffer<float3> netA;
[[vk::binding(3)]] StructuredBuffer<float3> netB;
[[vk::binding(4)]] StructuredBuffer<uint> fallback;
[[vk::binding(5)]] RWStructuredBuffer<History> current;
[[vk::binding(6)]] RWStructuredBuffer<Radiance> lobes;
[[vk::binding(7)]] RWStructuredBuffer<Pixel> hdr;
[[vk::binding(8)]] StructuredBuffer<IndirectGuide> guides;
[[vk::binding(9)]] StructuredBuffer<ReflectionGuide> reflections;
[[vk::binding(11)]] RWStructuredBuffer<PackedStatistics> nextStats;
[[vk::binding(12)]] RWStructuredBuffer<Pixel> reconstructed;
ReflectionGuide reflectionAt(uint i,QualitySurface a){
    ReflectionGuide none=(ReflectionGuide)0;
    if(q.track==0 || a.g.depth<=0 || a.transmission>.01f || a.g.roughness>=.42f)return none;
    uint2 block=uint2(i%q.width,i/q.width)/2u;
    uint index=block.y*((q.width+1u)/2u)+block.x;
    ReflectionGuide g;
    g.delta=reflections[index].delta;
    g.hitDistance=reflections[index].hitDistance;
    g.confidence=reflections[index].confidence;
    if(!all(isfinite(float4(g.delta,g.hitDistance,g.confidence))) || g.hitDistance<=0 || g.confidence<=0)return none;
    uint anchorPixel=2u*(block.y*q.width+block.x);
    if(i!=anchorPixel){
        SurfaceKey b=surfaceKey(anchorPixel);
        if(b.depth<=0 || a.material!=b.material || a.instance!=b.instance ||
           abs(a.g.roughness-b.roughness)>.035f || dot(a.g.normal,b.normal)<.998f ||
           !qSamePlace(a.g.position-b.position,a.g.normal,a.g.view,5.f*a.g.depth/float(q.height)))return none;
    }
    return g;
}
// The same reflected object can be visible at a different point on the
// reflector. Reject silhouettes, object changes and incompatible hit depths.
float virtualHistory(uint i,QualitySurface a,ReflectionGuide guide,out float3 light,out float2 moments){
    light=0; moments=0;
    float2 size=float2(q.width,q.height);
    float2 offset=guide.delta*size;
    if(guide.confidence<=0 || length(offset)<.15f)return 0.f;
    float2 xy=float2(i%q.width,i/q.width)+(float2(a.motionX,a.motionY)+guide.delta)*size;
    if(any(xy<-.5f)||any(xy>=size-.5f))return 0.f;
    float2 base=floor(xy);
    float coverage=0.f;
    float pixelSize=a.g.depth/float(q.height);
    float3 former=formerPosition(i,a.g.position);
    uint ids=qSurfaceIds(a.material,a.instance);
    [unroll] for(uint j=0;j<4;j++){
        float2 uv=base+float2(j&1,j>>1);
        if(any(uv<0.f)||any(uv>=size))continue;
        uint id=uint(uv.y)*q.width+uint(uv.x);
        if(past[id].normal==kNoSurface || past[id].ids!=ids)continue;
        float2 params=surfaceParams(past[id].params);
        if(dot(a.g.normal,qUnpackUnit(past[id].normal))<.985f || abs(params.x-a.g.roughness)>.04f ||
           params.y>.01f)continue;
        float2 w=1.f-abs(uv-xy);
        float3 delta=past[id].position-former;
        if(!qSamePlace(delta,a.g.normal,a.g.view,(4.f+5.f*length(offset))*pixelSize))continue;
        float weight=w.x*w.y*trackingWeight(guide.hitDistance,f16tof32(lastStats[id].blueHit>>16),a.g.roughness);
        weight*=planeWeight(delta,a.g.normal,pixelSize+.04f*length(delta));
        coverage+=weight;
        uint blueRed=past[id].light[1], greenBlue=past[id].light[2];
        light+=halves3((blueRed>>16)|(greenBlue<<16),greenBlue>>16)*weight;
        moments+=float2(unpackPair(lastStats[id].means).y,unpackPair(lastStats[id].variance).y)*weight;
    }
    if(coverage<.45f)return 0.f;
    light/=coverage;
    moments/=coverage;
    return coverage*saturate(guide.confidence)*saturate(length(offset)*2.f);
}
Radiance readLobes(uint k,out float3 indirect){
    Radiance r;
    indirect=rgb(0.f);
    r.diffuse=netA[k*(q.separate!=0?(q.guided!=0?2:1):3)];
    if(q.guided!=0)indirect=netA[k*2+1];
    if(q.separate!=0){r.specular=netB[k*2];r.transmitted=netB[k*2+1];}
    else{r.specular=netA[k*3+1];r.transmitted=netA[k*3+2];}
    if(q.guided!=0)indirect=qDecode(indirect,q.logged!=0);
    return qDecodeLobes(r,q.logged!=0);
}
[numthreads(128,1,1)]
void QualityResolve(uint i:SV_DispatchThreadID){
    if(i>=q.width*q.height)return;
    QualitySurface a=loadSurface(i);
    SurfaceKey key=surfaceKey(a);
    Radiance r=(Radiance)0;
    float3 indirect=rgb(0.f);
    if(a.g.depth>0){
        // The pixel's own prediction, if QualityPack found no usable anchor.
        uint own=0xffffffffu;
        if(q.scale!=1)own=fallback[i];
        if(q.scale==1)r=readLobes(i,indirect);
        else if(own!=0xffffffffu)r=readLobes(own,indirect);
        else{
            float2 sums=0;
            [unroll] for(uint j=0;j<4;++j){
                uint k;float2 w=weight(i,j,key,k);
                float3 gi;
                Radiance t=readLobes(k,gi);
                indirect+=gi*w.x;
                r.diffuse+=t.diffuse*w.x;r.specular+=t.specular*w.y;r.transmitted+=t.transmitted*w.y;sums+=w;
            }
            // Beyond the capacity of QualityPack: any surface nearby will do.
            if(sums.y<=1e-8f){
                [loop] for(uint j=0;j<4;++j){
                    uint k;weight(i,j,key,k);
                    SurfaceKey b=surfaceKey(anchor(k));
                    if(b.depth<=0)continue;
                    float w=(.01f+max(0.f,dot(key.normal,b.normal)))/(.01f+abs(key.depth-b.depth)/key.depth);
                    float3 gi;
                    Radiance t=readLobes(k,gi);
                    indirect+=gi*w;
                    r.diffuse+=t.diffuse*w;r.specular+=t.specular*w;r.transmitted+=t.transmitted*w;sums+=w;
                }
            }
            r.diffuse/=max(sums.x,1e-12f);r.specular/=max(sums.y,1e-12f);r.transmitted/=max(sums.y,1e-12f);
            indirect/=max(sums.x,1e-12f);
        }
    }
    ReflectionGuide track=reflectionAt(i,a);
    Statistics stats=(Statistics)0;
    stats.hitDistance=track.hitDistance;
    float2 measured=0;
    // One probe read, for both the statistics and the displayed diffuse.
    IndirectGuide gi=(IndirectGuide)0;
    if(q.hasGuide!=0 && a.g.depth>0){
        gi.incident=guides[i].incident;
        gi.confidence=guides[i].confidence;
        if(!all(isfinite(float4(gi.incident,gi.confidence))))gi=(IndirectGuide)0;
    }
    if(q.reconstruct!=0 && a.g.depth>0){
        QualitySurface white=a;
        white.kd=rgb(1.f);
        stats.diffuse=qGuidedDiffuse(white,r.diffuse,indirect,gi);
        measured=float2(logLuma(stats.diffuse),logLuma(r.specular));
        stats.means=measured;
    }
    Kept prev;
    float3 diffuseHistory;
    bool valid=reproject(i,a,prev,diffuseHistory);
    // What the blends below start from and go to, to round what is kept.
    Radiance now=r, before=r;
    float3 diffuseNow=stats.diffuse, diffuseBefore=stats.diffuse;
    if(q.temporal!=0 && valid){
        float speed=length(float2(a.motionX*q.width,a.motionY*q.height));
        if(q.guided!=0)speed*=1080.f/float(q.height);
        // A moving glint should not flush the diffuse history of the same
        // surface. Conversely, smooth reflections need a short memory.
        Radiance shown=qModulate(a,r), old=qModulate(a,prev.lighting);
        float dd=length(log2(1.f+shown.diffuse)-log2(1.f+old.diffuse));
        float ds=length(log2(1.f+shown.specular)-log2(1.f+old.specular));
        float dt=length(log2(1.f+shown.transmitted)-log2(1.f+old.transmitted));
        float sharp=1.f-saturate(a.g.roughness*2.f);
        float alpha=.94f*exp2(-.025f*speed-2.f*dd);
        float glossy=.94f*exp2(-(.08f+sharp)*speed-2.f*ds);
        float through=.94f*exp2(-(.24f+sharp)*speed-2.f*dt);
        if(q.guided!=0){
            // Motion follows the surface, not the reflected object. Decrease
            // trust on curved glossy silhouettes and refracting surfaces.
            float confidence=saturate(1.f-100.f*(1.f-saturate(dot(a.g.normal,prev.normal))));
            float2 trust=directionTrust(a,prev);
            glossy*=lerp(1.f,confidence,sharp)*trust.x;
            through*=confidence*trust.y*exp2(-speed*a.transmission);
            if(q.reuse!=0){
                float2 oldPixel=float2(i%q.width,i/q.width)+.5f+float2(a.motionX*q.width,a.motionY*q.height);
                uint oldId=uint(oldPixel.y)*q.width+uint(oldPixel.x);
                float2 mean=unpackPair(lastStats[oldId].means), variance=unpackPair(lastStats[oldId].variance);
                float3 reflected;
                float2 moments;
                float match=virtualHistory(i,a,track,reflected,moments);
                if(match>0.f){
                    float difference=abs(logLuma(reflected)-measured.y);
                    float keep=.94f*match*exp2(-2.5f*difference);
                    if(keep>glossy){
                        prev.lighting.specular=reflected;
                        glossy=keep;
                        mean.y=moments.x;
                        variance.y=moments.y;
                    }
                }
                // One diffuse history after GI composition. Do not feed the
                // spatial output back into the network or this accumulator.
                float3 delta=log2(1.f+stats.diffuse)-log2(1.f+diffuseHistory);
                float keep=.92f*exp2(-3.f*length(delta)-.035f*speed);
                stats.diffuse=lerp(stats.diffuse,diffuseHistory,keep);
                diffuseBefore=diffuseHistory;
                float rate=.18f;
                float2 v=updateVariance(measured,mean,variance,rate);
                // A disocclusion or a large signal change starts new moments.
                bool2 reset=abs(measured-mean)>.65f;
                if(reset.x){v.x=0;mean.x=measured.x;}
                if(reset.y || (glossy<.01f && speed>1.f)){v.y=0;mean.y=measured.y;}
                stats.means=lerp(mean,measured,rate);
                stats.variance=v;
            }
        }
        r.diffuse=lerp(r.diffuse,prev.lighting.diffuse,alpha);
        r.specular=lerp(r.specular,prev.lighting.specular,glossy);
        r.transmitted=lerp(r.transmitted,prev.lighting.transmitted,through);
        before=prev.lighting;
    }
    // The weights of the blends read the surface as well: go back to the prediction.
    if(!finite(r)){
        r=now;
        if(!finite(r))r=(Radiance)0;
    }
    if(!finite(stats.diffuse+float3(stats.means+stats.variance,0.f))){
        stats.diffuse=finite(diffuseNow)?diffuseNow:r.diffuse;
        stats.means=float2(logLuma(stats.diffuse),logLuma(r.specular));
        stats.variance=0;
    }
    History h=(History)0;
    h.normal=kNoSurface;
    if(a.g.depth>0 && finite(a.g.position+a.g.normal+a.g.view)){
        uint2 params=uint2(saturate(float2(a.g.roughness,a.transmission))*65535.f+.5f);
        h.position=a.g.position;
        h.normal=qPackUnit(a.g.normal);
        h.ids=qSurfaceIds(a.material,a.instance);
        h.params=params.x|(params.y<<16);
        h.view=qPackUnit(a.g.view);
        uint3 d=settled(r.diffuse,before.diffuse,now.diffuse);
        uint3 s=settled(r.specular,before.specular,now.specular);
        uint3 t=settled(r.transmitted,before.transmitted,now.transmitted);
        h.light[0]=d.x|(d.y<<16);
        h.light[1]=d.z|(s.x<<16);
        h.light[2]=s.y|(s.z<<16);
        h.light[3]=t.x|(t.y<<16);
        h.light[4]=t.z|(qHalf(valid?.96f*prev.error:0.f)<<16);
    }
    current[i]=h;
    if(q.reconstruct!=0){
        PackedStatistics packed;
        uint3 d=settled(stats.diffuse,diffuseBefore,diffuseNow);
        packed.diffuse=d.x|(d.y<<16);
        packed.blueHit=d.z|(qHalf(stats.hitDistance)<<16);
        packed.means=qHalves(stats.means.x,stats.means.y);
        packed.variance=qHalves(stats.variance.x,stats.variance.y);
        nextStats[i]=packed;
    }
    Radiance l=qModulate(a,r);
    if(q.guided!=0 && a.g.depth>0)l.diffuse=qGuidedDiffuse(a,r.diffuse,indirect,gi);
    lobes[i]=l;
    Pixel p={a.g.emissive+qSum(l),0.f};
    hdr[i]=p;
    if(q.reconstruct!=0){
        // The unfiltered pixel. QualityFilter rewrites it only where the
        // variance calls for spatial filtering, and skips every other read.
        float3 color=a.g.emissive;
        if(a.g.depth>0)color+=a.kd*stats.diffuse+qDivisor(qFresnel(a))*r.specular+l.transmitted;
        if(!all(isfinite(color)))color=a.g.emissive;
        Pixel direct={color,0.f};
        reconstructed[i]=direct;
    }
}
#elif defined(PASS_QualityGather)
[[vk::binding(1)]] StructuredBuffer<Radiance> sources;
[[vk::binding(2)]] RWStructuredBuffer<ScreenLight> gathered;
// March four fixed slices from near to far. Keep the newly occluded part
// of the hemisphere only, so a wall sampled repeatedly bounces light once.
ScreenLight gatherLighting(int2 pixel,QualitySurface a){
    ScreenLight result=(ScreenLight)0;
    if(!screenReceiver(a))return result;
    float pixelSize=max(1e-6f,a.g.depth*q.pixelSpread);
    float radiusPx=min(128.f,q.radius/pixelSize);
    float3 n=a.g.normal, v=a.g.view;
    float nv=saturate(dot(n,v));
    if(radiusPx<1.f || nv<.03f)return result;
    [loop] for(int side=0;side<8;++side){
        int2 axis=(side%4==0)?int2(1,0):(side%4==1)?int2(1,1):(side%4==2)?int2(0,1):int2(-1,1);
        if(side>=4)axis=-axis;
        float maxStride=radiusPx*(side%2==0?1.f:.70710678f);
        float nt=0.f, horizon=-1.f, integral=0.f;
        int last=0;
        [loop] for(int step=0;step<6;++step){
            // Quadratic spacing keeps the first tap at the contact.
            float t=float(step)*.2f;
            int stride=max(last+1,int(1.5f+(maxStride-1.f)*t*t));
            if(float(stride)>maxStride+.5f)break;
            last=stride;
            int2 uv=pixel+axis*stride;
            if(any(uv<0) || any(uv>=int2(q.width,q.height)))break;
            uint j=uint(uv.y)*q.width+uint(uv.x);
            if(surface[j].g.depth<=0 || surface[j].transmission>.05f || any(surface[j].g.emissive>0))continue;
            float3 delta=surface[j].g.position-a.g.position;
            float r2=dot(delta,delta);
            if(r2>=q.radius*q.radius || r2<=1e-12f)continue;
            float distance=sqrt(r2);
            float3 dir=delta/distance;
            float cosTheta=clamp(dot(dir,v),-1.f,1.f);
            if(horizon<0.f){
                float3 tangent=dir-cosTheta*v;
                float len=length(tangent);
                if(len<1e-5f)continue;
                nt=dot(n,tangent/len);
                horizon=clamp(1.570796327f+atan2(nt,nv),0.f,3.141592654f);
                integral=horizonIntegral(nv,nt,horizon);
            }
            // Suppress coplanar self-shadowing and depth quantization.
            if(dot(n,delta)<=.012f*distance+.04f*pixelSize)continue;
            float theta=acos(cosTheta);
            if(theta>=horizon)continue;
            float next=horizonIntegral(nv,nt,theta);
            float fade=1.f-smoothstep(.35f,1.f,distance/q.radius);
            float arc=max(0.f,integral-next)*.25f;
            // A distant surface cannot hide nearer samples. Back off the
            // horizon at the radius to keep the near-field correction local.
            horizon=theta;
            integral=next;
            float w=arc*fade;
            result.occlusion+=w;
            if((q.screen&2u)!=0u){
                // Outgoing diffuse only. No emission, glossy or feedback.
                float facing=smoothstep(.01f,.3f,dot(surface[j].g.normal,-dir));
                float3 incoming=sources[j].diffuse;
                if(facing<=0 || !all(isfinite(incoming)))continue;
                incoming=max(incoming,0.f);
                incoming*=min(1.f,8.f/max(.001f,max(incoming.x,max(incoming.y,incoming.z))));
                result.bounce+=w*facing*incoming;
                result.coverage+=w*facing;
            }
        }
    }
    float norm=1.f/max(1.f,result.occlusion);
    result.bounce*=norm;
    result.coverage*=norm;
    result.occlusion*=norm;
    return result;
}
[numthreads(128,1,1)]
void QualityGather(uint i:SV_DispatchThreadID){
    uint width=gatherWidth();
    if(i>=width*((q.height+1u)/2u))return;
    uint2 pix=uint2(i%width,i/width)*2u;
    gathered[i]=gatherLighting(int2(pix),loadSurface(pix.y*q.width+pix.x));
}
#elif defined(PASS_QualityFilter)
[[vk::binding(1)]] StructuredBuffer<History> history;
[[vk::binding(2)]] StructuredBuffer<PackedStatistics> statsIn;
[[vk::binding(3)]] StructuredBuffer<Radiance> resolved;
[[vk::binding(4)]] RWStructuredBuffer<Pixel> reconstructed;
[[vk::binding(5)]] StructuredBuffer<ScreenLight> screenData;
[[vk::binding(6)]] RWStructuredBuffer<Pixel> screenOutput;
float3 pastSpecular(uint i){
    uint blueRed=history[i].light[1], greenBlue=history[i].light[2];
    return halves3((blueRed>>16)|(greenBlue<<16),greenBlue>>16);
}
ScreenLight upsampleScreen(uint i,QualitySurface a){
    ScreenLight light=(ScreenLight)0;
    uint2 pix=uint2(i%q.width,i/q.width);
    uint2 start=pix/2u;
    float2 f=float2(pix&1u)*.5f;
    float total=0;
    [unroll] for(uint j=0;j<4;++j){
        uint2 offset=uint2(j&1u,j>>1u);
        float2 weights=lerp(1.f-f,f,float2(offset));
        float w=weights.x*weights.y;
        uint2 cell=start+offset;
        uint2 uv=2u*cell;
        if(w<=0 || any(uv>=uint2(q.width,q.height)))continue;
        uint id=uv.y*q.width+uv.x;
        if(id!=i){
            SurfaceKey b=surfaceKey(id);
            if(a.material!=b.material || a.instance!=b.instance || !screenReceiver(id))continue;
            float pixelSize=max(1e-6f,a.g.depth*q.pixelSpread);
            if(abs(a.g.depth-b.depth)>8.f*pixelSize)continue;
            w*=saturate(1.f-20.f*(1.f-dot(a.g.normal,b.normal)));
            w*=planeWeight(a.g.position-b.position,a.g.normal,pixelSize);
        }
        ScreenLight tap=screenData[cell.y*gatherWidth()+cell.x];
        light.bounce+=tap.bounce*w;
        light.coverage+=tap.coverage*w;
        light.occlusion+=tap.occlusion*w;
        total+=w;
    }
    float norm=1.f/max(.25f,total);
    light.bounce*=norm;
    light.coverage*=norm;
    light.occlusion*=norm;
    return light;
}
float3 applyScreen(uint i,QualitySurface a,float3 diffuse,float3 base){
    if(!screenReceiver(a))return base;
    ScreenLight light=upsampleScreen(i,a);
    // Estimate the indirect fraction before spatial filtering, then apply
    // it to the displayed diffuse. Direct lighting and glossy lobes survive.
    float3 raw=resolved[i].diffuse;
    float3 direct=a.kd*halves3(history[i].light[0],history[i].light[1]);
    float3 indirect=diffuse*saturate((raw-direct)/max(raw,1e-6f));
    // Replace part of the predicted irradiance rather than adding a second
    // copy of the bounce. AO acts only on the remaining occluded solid angle.
    float mixGI=(q.screen&2u)!=0u?.7f:0.f;
    float covered=mixGI*light.coverage;
    float shadow=(q.screen&1u)!=0u?.7f*max(0.f,light.occlusion-covered):0.f;
    return base-indirect*saturate(shadow+covered)+mixGI*a.kd*light.bounce;
}
[numthreads(128,1,1)]
void QualityFilter(uint i:SV_DispatchThreadID){
    if(i>=q.width*q.height)return;
    Statistics stats=(Statistics)0;
    float2 variance=0, strength=0;
    if(q.reconstruct!=0){
        stats.diffuse=halves3(statsIn[i].diffuse,statsIn[i].blueHit);
        stats.hitDistance=f16tof32(statsIn[i].blueHit>>16);
        variance=unpackPair(statsIn[i].variance);
        strength=spatialStrength(variance);
        // QualityResolve already wrote this pixel. The background has no variance.
        if(q.screen==0 && !any(strength>.01f))return;
    }
    QualitySurface a=loadSurface(i);
    if(q.reconstruct==0){
        Radiance r=resolved[i];
        float3 color=a.g.emissive+qSum(r);
        Pixel result={applyScreen(i,a,r.diffuse,color),0.f};
        screenOutput[i]=result;
        return;
    }
    float3 d=stats.diffuse, s=pastSpecular(i);
    if(a.g.depth>0 && any(strength>.01f)){
        float2 center=float2(logLuma(d),logLuma(s));
        float2 invWidth=1.f/(.016f+min(.24f,2.5f*sqrt(variance)));
        float3 diffuse=d, spec=s;
        float2 total=1.f;
        int2 pix=int2(i%q.width,i/q.width);
        float pixelSize=a.g.depth/float(q.height);
        [loop] for(int j=0;j<9;++j){
            int2 offset=int2(j%3-1,j/3-1);
            int2 uv=pix+offset;
            if(j==4 || any(uv<0) || any(uv>=int2(q.width,q.height)))continue;
            uint id=uint(uv.y)*q.width+uint(uv.x);
            // Field by field: only what the comparison needs.
            float depth=surface[id].g.depth;
            if(depth<=0 || surface[id].instance!=a.instance || surface[id].material!=a.material)continue;
            float normal=saturate(dot(a.g.normal,surface[id].g.normal));
            float geo=planeWeight(surface[id].g.position-a.g.position,a.g.normal,pixelSize);
            if(normal<.97f || geo<=0 || abs(depth-a.g.depth)>6.f*pixelSize)continue;
            uint blueHit=statsIn[id].blueHit;
            float3 sd=halves3(statsIn[id].diffuse,blueHit), ss=pastSpecular(id);
            float hit=f16tof32(blueHit>>16);
            float2 diff=abs(center-float2(logLuma(sd),logLuma(ss)));
            float2 w=exp2(-diff*diff*invWidth*invWidth)*geo*(j%2==0?.5f:1.f);
            w*=saturate(1.f-float2(32.f,160.f)*(1.f-normal));
            if(stats.hitDistance>0 || hit>0)
                w.y*=trackingWeight(stats.hitDistance,hit,a.g.roughness);
            diffuse+=sd*w.x;
            spec+=ss*w.y;
            total+=w;
        }
        d=lerp(d,diffuse/total.x,strength.x);
        s=lerp(s,spec/total.y,strength.y);
    }
    float3 color=a.g.emissive;
    if(a.g.depth>0)color+=a.kd*d+qDivisor(qFresnel(a))*s+resolved[i].transmitted;
    if(!all(isfinite(color)))color=a.g.emissive;
    Pixel result={color,0.f};
    reconstructed[i]=result;
    if(q.screen!=0){
        result.litHDR=applyScreen(i,a,a.kd*d,color);
        screenOutput[i]=result;
    }
}
#elif defined(PASS_QualityResidual)
[[vk::binding(1)]] StructuredBuffer<QualitySample> samples;
[[vk::binding(2)]] StructuredBuffer<Radiance> predicted;
[[vk::binding(3)]] RWStructuredBuffer<History> updated;
[numthreads(128,1,1)]
void QualityResidual(uint i:SV_DispatchThreadID){
    if(i>=q.count)return;
    QualitySample s=samples[i];
    if(s.pixel>=q.width*q.height)return;
    float3 e=log2(1.f+positive(qSum(s.light)))-log2(1.f+positive(qSum(predicted[s.pixel])));
    float error=length(e);
    if(isfinite(error))updated[s.pixel].light[4]=(updated[s.pixel].light[4]&65535u)|(qHalf(error)<<16);
}
#endif
#if defined(PASS_QualityMark) || defined(PASS_QualityCollect) || defined(PASS_QualitySmooth) || defined(PASS_QualityGate) || defined(PASS_QualityCorrect)
// Correction of the displayed lighting by the traced samples of the frame.
// The samples are averaged over time in square cells of pixels, in two
// independent halves, and compared there with the prediction. The fewer the
// samples, the larger the cells. Lobes are demodulated as the training targets.
// q.step holds the dilation of a filter pass in its low 16 bits and the side
// of a cell in the next 8.
uint cellSide(){return max(1u,(q.step>>16)&255u);}
// Share of the earlier samples kept this frame, less when the lighting changes.
// No pass of the correction has another use for the radius.
float keptShare(){return q.radius;}
// Margin of the comparison of the two halves, and relative correction beyond
// which the detail is dropped.
static const float kMargin=1.f, kDetail=1.f;
struct CellKey {
    float3 position;
    float depth;
    float3 normal;
    uint material;
};
struct CellMeans {
    Radiance a;
    float na;
    Radiance b;
    float nb;
};
struct CellWork {
    Radiance a;
    float wa;
    Radiance b;
    float wb;
    Radiance low;
};
// CellWork as the filter passes store it: they are bound by what they read,
// nine neighbours a pass, so the lobes are kept as half floats.
struct CellPacked {
    uint halves[14];
    float wa,wb;
};
struct CellStat {
    float3 signal;
    float weight;
    float3 noise;
};
struct CellResult {
    Radiance correction,low;
    float3 strength;
};
uint cellsX(){return (q.width+cellSide()-1)/cellSide();}
uint cellsY(){return (q.height+cellSide()-1)/cellSide();}
uint cellAnchor(uint k){
    uint c=cellSide();
    return min(q.height-1,k/cellsX()*c+c/2)*q.width+min(q.width-1,k%cellsX()*c+c/2);
}
// The weight of `b` seen from `a`: a close orientation, near the plane of `a`.
// The difference to the prediction varies less across an edge than the light
// does, so these stops are loose. Another material may have none of a lobe:
// its zeros are not a measure.
float cellWeight(CellKey a,CellKey b){
    if(b.depth<=0 || a.material!=b.material)return 0.f;
    float n=saturate(dot(a.normal,b.normal));
    n*=n;n*=n;n*=n;
    return n*exp(-abs(dot(b.position-a.position,a.normal))/(.05f*a.depth+1e-4f));
}
Radiance scaled(Radiance r,float s){
    Radiance o={r.diffuse*s,r.specular*s,r.transmitted*s};
    return o;
}
Radiance added(Radiance a,Radiance b,float s){
    Radiance o={a.diffuse+b.diffuse*s,a.specular+b.specular*s,a.transmitted+b.transmitted*s};
    return o;
}
Radiance raised(Radiance r){
    Radiance o={max(r.diffuse,0.f),max(r.specular,0.f),max(r.transmitted,0.f)};
    return o;
}
float3 lobeDot(Radiance a,Radiance b){
    return float3(dot(a.diffuse,b.diffuse),dot(a.specular,b.specular),dot(a.transmitted,b.transmitted));
}
Radiance demodulated(QualitySurface s,Radiance light){
    Radiance r={light.diffuse/qDivisor(s.kd),light.specular/qDivisor(qFresnel(s)),light.transmitted/qDivisor(s.kt)};
    return r;
}
void putHalves(inout uint h[14],uint at,float3 v){
    // The largest finite half float.
    uint3 u=f32tof16(clamp(v,-65504.f,65504.f));
    [unroll] for(uint c=0;c<3;++c){
        uint j=at+c;
        h[j>>1]|=(u[c]&0xffffu)<<((j&1u)*16u);
    }
}
float3 takeHalves(uint h[14],uint at){
    float3 v;
    [unroll] for(uint c=0;c<3;++c){
        uint j=at+c;
        v[c]=f16tof32((h[j>>1]>>((j&1u)*16u))&0xffffu);
    }
    return v;
}
CellPacked packed(CellWork w){
    CellPacked p=(CellPacked)0;
    putHalves(p.halves,0,w.a.diffuse);putHalves(p.halves,3,w.a.specular);putHalves(p.halves,6,w.a.transmitted);
    putHalves(p.halves,9,w.b.diffuse);putHalves(p.halves,12,w.b.specular);putHalves(p.halves,15,w.b.transmitted);
    putHalves(p.halves,18,w.low.diffuse);putHalves(p.halves,21,w.low.specular);putHalves(p.halves,24,w.low.transmitted);
    p.wa=w.wa;
    p.wb=w.wb;
    return p;
}
CellWork unpacked(CellPacked p){
    CellWork w;
    w.a.diffuse=takeHalves(p.halves,0);w.a.specular=takeHalves(p.halves,3);w.a.transmitted=takeHalves(p.halves,6);
    w.b.diffuse=takeHalves(p.halves,9);w.b.specular=takeHalves(p.halves,12);w.b.transmitted=takeHalves(p.halves,15);
    w.low.diffuse=takeHalves(p.halves,18);w.low.specular=takeHalves(p.halves,21);w.low.transmitted=takeHalves(p.halves,24);
    w.wa=p.wa;
    w.wb=p.wb;
    return w;
}
// Only what the demodulation of the lobes reads.
QualitySurface lobeSurface(uint i){
    QualitySurface s=(QualitySurface)0;
    s.g.depth=surface[i].g.depth;
    s.g.normal=surface[i].g.normal;
    s.g.view=surface[i].g.view;
    s.kd=surface[i].kd;
    s.f0=surface[i].f0;
    s.kt=surface[i].kt;
    return s;
}
#endif
#if defined(PASS_QualityMark)
// Each traced pixel points to its sample, for the cell that holds it.
[[vk::binding(1)]] StructuredBuffer<QualitySample> samples;
[[vk::binding(2)]] RWStructuredBuffer<uint> tags;
[numthreads(128,1,1)]
void QualityMark(uint i:SV_DispatchThreadID){
    if(i>=q.count)return;
    uint pixel=samples[i].pixel;
    if(pixel<q.width*q.height)tags[pixel]=i+1;
}
#elif defined(PASS_QualityCollect)
[[vk::binding(1)]] StructuredBuffer<History> former;
[[vk::binding(2)]] StructuredBuffer<uint> tags;
[[vk::binding(3)]] StructuredBuffer<QualitySample> samples;
[[vk::binding(4)]] StructuredBuffer<Radiance> predicted;
[[vk::binding(5)]] StructuredBuffer<CellMeans> lastMeans;
[[vk::binding(6)]] RWStructuredBuffer<CellMeans> means;
[[vk::binding(7)]] RWStructuredBuffer<CellKey> keys;
[[vk::binding(8)]] RWStructuredBuffer<CellPacked> work;
void include(inout Radiance mean,inout float n,Radiance x){
    n+=1.f;
    mean=added(mean,added(x,mean,-1.f),1.f/n);
}
[numthreads(128,1,1)]
void QualityCollect(uint k:SV_DispatchThreadID){
    uint cx=cellsX(),cy=cellsY(),side=cellSide();
    if(k>=cx*cy)return;
    uint centre=cellAnchor(k);
    CellKey key={surface[centre].g.position,surface[centre].g.depth,surface[centre].g.normal,surface[centre].material};
    keys[k]=key;
    CellMeans m=(CellMeans)0;
    CellWork w=(CellWork)0;
    if(key.depth<=0){means[k]=m;work[k]=packed(w);return;}
    float2 motion=float2(surface[centre].motionX*q.width,surface[centre].motionY*q.height);
    if(q.history!=0 && all(isfinite(motion))){
        // The means follow the surface. A cell of another surface gives nothing.
        float2 xy=(float2(centre%q.width,centre/q.width)+motion-float(side/2))/float(side);
        float2 base=floor(xy);
        CellKey moved=key;
        moved.position=formerPosition(centre,key.position);
        uint material=qSurfaceIds(key.material,0u);
        [unroll] for(uint j=0;j<4;++j){
            float2 uv=base+float2(j&1,j>>1);
            if(any(uv<0.f)||any(uv>=float2(cx,cy)))continue;
            float2 f=1.f-abs(uv-xy);
            uint id=uint(uv.y)*cx+uint(uv.x), pixel=cellAnchor(id);
            if(former[pixel].normal==kNoSurface || (former[pixel].ids&65535u)!=material)continue;
            CellKey old={former[pixel].position,1.f,qUnpackUnit(former[pixel].normal),key.material};
            float area=f.x*f.y*cellWeight(moved,old);
            if(area<=0.f)continue;
            float na=area*lastMeans[id].na, nb=area*lastMeans[id].nb;
            if(na>0.f){m.a=added(m.a,lastMeans[id].a,na);m.na+=na;}
            if(nb>0.f){m.b=added(m.b,lastMeans[id].b,nb);m.nb+=nb;}
        }
        if(m.na>0.f)m.a=scaled(m.a,1.f/m.na);
        if(m.nb>0.f)m.b=scaled(m.b,1.f/m.nb);
        if(!finite(m.a) || !finite(m.b))m=(CellMeans)0;
        m.na*=keptShare();
        m.nb*=keptShare();
    }
    // The prediction at the anchor stands for the cell. A sample traced at
    // another pixel is moved there with the difference the prediction itself
    // makes between the two, so that the detail inside a cell is not read as
    // an error. The pixels of the two halves alternate as on a checkerboard.
    Radiance cache=demodulated(lobeSurface(centre),predicted[centre]);
    bool usable=finite(cache);
    uint x0=k%cx*side, y0=k/cx*side;
    for(uint y=y0;usable && y<min(q.height,y0+side);++y)
        for(uint x=x0;x<min(q.width,x0+side);++x){
            uint pixel=y*q.width+x, tag=tags[pixel];
            if(tag==0)continue;
            CellKey other={surface[pixel].g.position,surface[pixel].g.depth,surface[pixel].g.normal,surface[pixel].material};
            if(cellWeight(key,other)<.25f)continue;
            QualitySurface s=lobeSurface(pixel);
            Radiance light=samples[tag-1].light;
            Radiance value=added(added(qTarget(s,light,false),demodulated(s,predicted[pixel]),-1.f),cache,1.f);
            if(!finite(value))continue;
            if(((x+y)&1u)!=0)include(m.a,m.na,value);
            else include(m.b,m.nb,value);
        }
    means[k]=m;
    if(!usable){work[k]=packed(w);return;}
    // A sample moved from a much brighter pixel can fall below black.
    if(m.na>0.f){w.a=added(raised(m.a),cache,-1.f);w.wa=m.na;}
    if(m.nb>0.f){w.b=added(raised(m.b),cache,-1.f);w.wb=m.nb;}
    w.low=cache;
    work[k]=packed(w);
}
#elif defined(PASS_QualitySmooth)
[[vk::binding(1)]] StructuredBuffer<CellKey> keys;
[[vk::binding(2)]] StructuredBuffer<CellPacked> source;
[[vk::binding(3)]] RWStructuredBuffer<CellPacked> target;
[numthreads(128,1,1)]
void QualitySmooth(uint k:SV_DispatchThreadID){
    int2 size=int2(cellsX(),cellsY());
    if(k>=uint(size.x*size.y))return;
    CellKey key=keys[k];
    if(key.depth<=0){target[k]=source[k];return;}
    CellWork o=unpacked(source[k]);
    int2 at=int2(k%size.x,k/size.x);
    CellWork sum=(CellWork)0;
    float norm=0.f,wl=0.f;
    [unroll] for(int j=0;j<9;++j){
        int2 d=int2(j%3,j/3)-1;
        int2 uv=at+d*int(q.step&0xffffu);
        if(any(uv<0)||any(uv>=size))continue;
        float kernel=float((2-abs(d.x))*(2-abs(d.y)))/16.f;
        norm+=kernel;
        uint id=uint(uv.y*size.x+uv.x);
        float e=kernel*cellWeight(key,keys[id]);
        if(e<=0.f)continue;
        CellWork tap=unpacked(source[id]);
        float wa=e*tap.wa, wb=e*tap.wb;
        if(wa>0.f){sum.a=added(sum.a,tap.a,wa);sum.wa+=wa;}
        if(wb>0.f){sum.b=added(sum.b,tap.b,wb);sum.wb+=wb;}
        // The prediction is averaged with the weights of the samples, so that
        // adding the correction gives their mean and never less than black. A
        // highlight would otherwise be subtracted from its dark surroundings.
        sum.low=added(sum.low,tap.low,wa+wb);
        wl+=wa+wb;
    }
    if(sum.wa>0.f){o.a=scaled(sum.a,1.f/sum.wa);o.wa=sum.wa/norm;}
    if(sum.wb>0.f){o.b=scaled(sum.b,1.f/sum.wb);o.wb=sum.wb/norm;}
    if(wl>0.f)o.low=scaled(sum.low,1.f/wl);
    target[k]=packed(o);
}
#elif defined(PASS_QualityGate)
[[vk::binding(1)]] StructuredBuffer<CellKey> keys;
[[vk::binding(2)]] StructuredBuffer<CellPacked> work;
[[vk::binding(3)]] StructuredBuffer<CellStat> source;
[[vk::binding(4)]] RWStructuredBuffer<CellStat> target;
[[vk::binding(5)]] RWStructuredBuffer<CellResult> result;
// Whether the two halves agree is decided per region, not per cell: with a few
// samples a product of two halves is itself noise, and only many of them tell.
// These passes average the products far beyond the filter, across surfaces.
// q.step also has bit 30 for the first pass, which reads the two halves, and
// bit 31 for the last, which writes the result.
[numthreads(128,1,1)]
void QualityGate(uint k:SV_DispatchThreadID){
    int2 size=int2(cellsX(),cellsY());
    if(k>=uint(size.x*size.y))return;
    CellKey key=keys[k];
    int2 at=int2(k%size.x,k/size.x);
    bool first=(q.step&0x40000000u)!=0, last=(q.step&0x80000000u)!=0;
    int step=int(q.step&0xffffu);
    CellStat sum=(CellStat)0;
    float norm=0.f;
    [unroll] for(int j=0;j<9;++j){
        int2 d=int2(j%3,j/3)-1;
        int2 uv=at+d*step;
        if(any(uv<0)||any(uv>=size))continue;
        float e=float((2-abs(d.x))*(2-abs(d.y)))/16.f;
        norm+=e;
        uint id=uint(uv.y*size.x+uv.x);
        if(first){
            if(work[id].wa<=0.f || work[id].wb<=0.f)continue;
            CellWork tap=unpacked(work[id]);
            // A cell with hardly a sample would print its noise again on
            // every cell a dilation away.
            e*=tap.wa*tap.wb/(tap.wa+tap.wb);
            Radiance a=tap.a, b=tap.b, delta=added(a,b,-1.f);
            sum.signal+=e*lobeDot(a,b);
            sum.noise+=e*.25f*lobeDot(delta,delta);
            sum.weight+=e;
        }else{
            e*=source[id].weight;
            if(e<=0.f)continue;
            sum.signal+=e*source[id].signal;
            sum.noise+=e*source[id].noise;
            sum.weight+=e;
        }
    }
    if(sum.weight>0.f){
        sum.signal/=sum.weight;
        sum.noise/=sum.weight;
        sum.weight/=norm;
    }
    if(!all(isfinite(sum.signal)) || !all(isfinite(sum.noise)))sum=(CellStat)0;
    target[k]=sum;
    if(!last)return;
    CellResult r=(CellResult)0;
    CellWork w=unpacked(work[k]);
    r.low=w.low;
    if(key.depth>0 && w.wa>0.f && w.wb>0.f && sum.weight>0.f){
        r.correction=scaled(added(scaled(w.a,w.wa),w.b,w.wb),1.f/(w.wa+w.wb));
        // Two halves that agree carry a real difference, two that do not carry
        // noise. The margin keeps a prediction that is right untouched.
        r.strength=max(sum.signal-kMargin*sum.noise,0.f)/(max(sum.signal,0.f)+sum.noise+1e-12f);
        if(!finite(r.correction) || !all(isfinite(r.strength))){r.correction=(Radiance)0;r.strength=0.f;}
    }
    result[k]=r;
}
#elif defined(PASS_QualityCorrect)
[[vk::binding(1)]] StructuredBuffer<CellKey> keys;
[[vk::binding(2)]] StructuredBuffer<CellResult> result;
[[vk::binding(3)]] StructuredBuffer<Radiance> predicted;
[[vk::binding(4)]] RWStructuredBuffer<Pixel> hdr;
[[vk::binding(5)]] RWStructuredBuffer<Pixel> reconstructed;
[[vk::binding(6)]] RWStructuredBuffer<Pixel> screen;
float3 lobeAbs(Radiance a){
    return float3(dot(abs(a.diffuse),1.f),dot(abs(a.specular),1.f),dot(abs(a.transmitted),1.f));
}
[numthreads(128,1,1)]
void QualityCorrect(uint i:SV_DispatchThreadID){
    if(i>=q.width*q.height)return;
    int2 size=int2(cellsX(),cellsY());
    float2 xy=(float2(i%q.width,i/q.width)-float(cellSide()/2))/float(cellSide());
    int2 base=int2(floor(xy));
    uint ids[4];
    float3 strengths[4];
    bool wanted=false;
    [unroll] for(uint c=0;c<4;++c){
        int2 p=clamp(base+int2(c&1,c>>1),int2(0),size-1);
        ids[c]=uint(p.y*size.x+p.x);
        strengths[c]=result[ids[c]].strength;
        wanted=wanted || any(strengths[c]>0.f);
    }
    // Most of a learned image has nothing to correct: stop before any wide read.
    if(!wanted)return;
    CellKey key={surface[i].g.position,surface[i].g.depth,surface[i].g.normal,surface[i].material};
    if(key.depth<=0)return;
    float e[4];
    float3 strength=0.f;
    float weight=0.f;
    [unroll] for(uint j=0;j<4;++j){
        float2 f=1.f-abs(xy-float2(base+int2(j&1,j>>1)));
        e[j]=f.x*f.y*cellWeight(key,keys[ids[j]]);
        if(e[j]<=0.f)continue;
        strength+=e[j]*strengths[j];
        weight+=e[j];
    }
    // Neighbours on a smooth surface do not see the same thing.
    strength.yz*=smoothstep(.1f,.3f,surface[i].g.roughness);
    if(weight<=1e-6f || !any(strength>0.f))return;
    strength/=weight;
    Radiance correction=(Radiance)0, low=(Radiance)0;
    [unroll] for(uint t=0;t<4;++t){
        if(e[t]<=0.f)continue;
        correction=added(correction,result[ids[t]].correction,e[t]/weight);
        low=added(low,result[ids[t]].low,e[t]/weight);
    }
    QualitySurface a=lobeSurface(i);
    Radiance cache=demodulated(a,predicted[i]);
    // Where the correction is large against the light, the detail of the
    // prediction is as wrong as its level: fall back on the filtered one.
    float3 relative=strength*lobeAbs(correction)/(max(lobeAbs(added(low,correction,1.f)),lobeAbs(low))+1e-3f);
    float3 keep=saturate(1.f-relative/kDetail);
    Radiance fixed={max(cache.diffuse+strength.x*correction.diffuse-(1.f-keep.x)*(cache.diffuse-low.diffuse),0.f),
                    max(cache.specular+strength.y*correction.specular-(1.f-keep.y)*(cache.specular-low.specular),0.f),
                    max(cache.transmitted+strength.z*correction.transmitted-(1.f-keep.z)*(cache.transmitted-low.transmitted),0.f)};
    float3 delta=qDivisor(a.kd)*(fixed.diffuse-cache.diffuse)+qDivisor(qFresnel(a))*(fixed.specular-cache.specular)+
                 qDivisor(a.kt)*(fixed.transmitted-cache.transmitted);
    if(!all(isfinite(delta)))return;
    // The correction was measured against the light of hdr. The reconstruction
    // averages the diffuse over time at another rate, so while the prediction
    // moves the two differ, and the same correction would overshoot one of them.
    // Start from hdr as far as the samples are trusted.
    float3 raw=hdr[i].litHDR, change=delta;
    hdr[i].litHDR=max(raw+delta,0.f);
    if(q.reconstruct!=0){
        float3 base=reconstructed[i].litHDR;
        change+=saturate(strength.x)*(raw-base);
        reconstructed[i].litHDR=max(base+change,0.f);
    }
    // The screen output adds its effects to the reconstruction if there is one.
    if(q.screen!=0)screen[i].litHDR=max(screen[i].litHDR+change,0.f);
}
#endif
