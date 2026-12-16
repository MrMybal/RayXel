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
};
[[vk::push_constant]] ConstantBuffer<QualityParams> q;
struct History {
    float3 position;
    float depth;
    float3 normal;
    uint material;
    uint instance;
    uint materialParams,viewOrTransmission;
    float error;
    Radiance lighting;
};
// Keep the 84-byte stride. The original profiles retain both floats bit for
// bit. Guided history uses UNORM16x2 for roughness/transmission and 3x10
// bits for the unit view vector, independent of screen-space displacement.
uint packMaterial(QualitySurface a) {
    if(q.guided==0)return asuint(a.g.roughness);
    uint2 v=uint2(saturate(float2(a.g.roughness,a.transmission))*65535.f+.5f);
    return v.x|(v.y<<16);
}
uint packView(QualitySurface a) {
    if(q.guided==0)return asuint(a.transmission);
    uint3 v=uint3(saturate(a.g.view*.5f+.5f)*1023.f+.5f);
    return v.x|(v.y<<10)|(v.z<<20);
}
float2 directionTrust(QualitySurface a,History h){
    uint bits=h.viewOrTransmission;
    float3 lastView=normalize(float3(uint3(bits,bits>>10,bits>>20)&1023u)*(2.f/1023.f)-1.f);
    float3 oldRay=reflect(-lastView,h.normal);
    float3 newRay=reflect(-a.g.view,a.g.normal);
    float2 delta=max(0.f,1.f-float2(dot(oldRay,newRay),dot(lastView,a.g.view))-4e-6f);
    // Narrow glossy lobes are more sensitive to an angular change.
    float width=max(.02f,a.g.roughness*a.g.roughness);
    return exp2(-2.f*delta/(width*width));
}
#if !defined(PASS_QualityGradient)
[[vk::binding(0)]] StructuredBuffer<QualitySurface> surface;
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
bool sameSurface(QualitySurface a,History h){
    float2 params=q.guided!=0 ? float2(h.materialParams&65535u,h.materialParams>>16)/65535.f
                              : float2(asfloat(h.materialParams),asfloat(h.viewOrTransmission));
    float tolerance=max(.001f,2.5f*a.g.depth/float(q.height));
    float3 d=a.g.position-h.position;
    return h.depth>0 && h.material==a.material && h.instance==a.instance &&
           dot(d,d)<tolerance*tolerance && dot(h.normal,a.g.normal)>.96f &&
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
uint gatherWidth(){return (q.width+1u)/2u;}
#endif
#if defined(PASS_QualityResolve) || defined(PASS_QualityFilter)
// 24 bytes. Diffuse is demodulated, specular stays in History. Moments
// track the raw log luminance of the two lobes independently.
struct Statistics {
    float3 diffuse;
    float hitDistance;
    uint means,variance;
};
#endif
#if defined(PASS_QualityResolve)
[[vk::binding(10)]] StructuredBuffer<Statistics> lastStats;
#endif
#if defined(PASS_QualitySelect) || defined(PASS_QualityResolve)
[[vk::binding(1)]] StructuredBuffer<History> past;
#elif defined(PASS_QualityPrepare)
[[vk::binding(6)]] StructuredBuffer<History> past;
#endif
#if defined(PASS_QualitySelect) || defined(PASS_QualityResolve) || defined(PASS_QualityPrepare)
bool reproject(uint i,QualitySurface a,out History h,out float3 diffuseHistory){
    h=(History)0;
    diffuseHistory=0;
    if(q.history==0 || a.g.depth<=0)return false;
    float2 m=float2(a.motionX*q.width,a.motionY*q.height);
    if(!all(isfinite(m)))return false;
    float2 xy=float2(i%q.width,i/q.width)+m;
    float2 nearest=xy+.5f;
    if(any(nearest<0.f)||any(nearest>=float2(q.width,q.height)))return false;
    uint nearestId=uint(nearest.y)*q.width+uint(nearest.x);
    h=past[nearestId];
    // A visible neighbour cannot resurrect a hidden centre.
    if(!sameSurface(a,h))return false;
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
            History tap=past[id];
            if(!sameSurface(a,tap))continue;
#if defined(PASS_QualityResolve)
            if(q.reuse!=0)diffuseHistory+=lastStats[id].diffuse*area;
#endif
            sum.diffuse+=tap.lighting.diffuse*area;
            sum.specular+=tap.lighting.specular*area;
            sum.transmitted+=tap.lighting.transmitted*area;
            coverage+=area;
        }
        if(coverage<.5f)return false;
        h.lighting.diffuse=sum.diffuse/coverage;
        h.lighting.specular=sum.specular/coverage;
        h.lighting.transmitted=sum.transmitted/coverage;
        diffuseHistory/=coverage;
    }
#if defined(PASS_QualityResolve)
    else if(q.reuse!=0)diffuseHistory=lastStats[nearestId].diffuse;
#endif
#endif
    return true;
}
bool reproject(uint i,QualitySurface a,out History h){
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
            QualitySurface a=surface[k];
            if(a.g.depth<=0)continue;
            float score;
            if(role==6)score=float(a.transmission>.01f || (a.g.roughness<.08f && a.g.metallic<.4f));
            else if(role==7)score=float(a.g.metallic>.4f || a.g.roughness<.18f);
            else{
                History h;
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
    [unroll] for(uint k=0;k<3;++k){inputs[j+k]=p[k];inputs[j+3+k]=d[k];inputs[j+6+k]=a.g.normal[k];}
    inputs[j+9]=saturate(a.g.roughness);inputs[j+10]=saturate(a.g.metallic);
    inputs[j+11]=a.ior*.5f;inputs[j+12]=a.transmission;inputs[j+13]=a.coat;inputs[j+14]=a.subsurface;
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
        QualitySample sample=samples[i];
        QualitySurface a=surface[min(sample.pixel,q.width*q.height-1)];
        packQuality(i,a);
        t=qLabels(a,sample.light,q.logged!=0);
        if(q.guided!=0 && a.g.depth>0)
            indirect=qSeparateDiffuse(a,sample.light.diffuse,directDiffuse[i],q.logged!=0,t);
        uint bucket;
        if(saveSlot(i,bucket)){
            uint dst=((q.cursor+bucket)&65535u)*24u;
            History h;
            bool valid=reproject(min(sample.pixel,q.width*q.height-1),a,h);
            Radiance anchorLight=qLabels(a,qModulate(a,h.lighting),q.logged!=0);
            if(!valid)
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
    if(i<q.count) gradient[i]=qGradient(trainingOutput[i],label[i],q.logged!=0)/float(q.count);
}
#endif
#if defined(PASS_QualityPack) || defined(PASS_QualityResolve)
float2 weight(uint i,uint j,QualitySurface a,out uint k){
    float2 xy=(float2(i%q.width,i/q.width)-float(q.scale/2))/float(q.scale);
    int2 uv=int2(floor(xy))+int2(j&1,j>>1);
    float2 area=1.f-abs(xy-float2(uv));
    int2 p=clamp(uv,int2(0),int2(lowWidth(),lowHeight())-1);
    k=uint(p.y)*lowWidth()+uint(p.x);
    QualitySurface b=surface[anchor(k)];
    if(a.material!=b.material || a.instance!=b.instance ||
       abs(a.transmission-b.transmission)>.05f || abs(a.g.roughness-b.g.roughness)>.2f ||
       dot(a.g.normal,b.g.normal)<.85f || abs(a.g.depth-b.g.depth)>.06f*a.g.depth)return float2(0);
    return bilateralWeights(a.g,b.g,area.x*area.y).xy;
}
#endif
#if defined(PASS_QualityResolve) || defined(PASS_QualityFilter)
float2 unpackPair(uint v){return float2(f16tof32(v&65535u),f16tof32(v>>16));}
uint packPair(float2 v){
    uint2 bits=f32tof16(clamp(v,0.f,65000.f));
    return bits.x|(bits.y<<16);
}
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
    if(i<lowWidth()*lowHeight())packQuality(i,surface[anchor(i)]);
    if(q.scale==1)return;
    QualitySurface a=surface[i];
    fallback[i]=0xffffffffu;
    if(a.g.depth<=0 || anchor((i/q.width/q.scale)*lowWidth()+i%q.width/q.scale)==i)return;
    float sum=0;
    [unroll] for(uint j=0;j<4;++j){uint k;sum+=weight(i,j,a,k).y;}
    if(sum>1e-8f)return;
    // Each low-res anchor already has a prediction. Only non-anchors
    // can append, so the combined list cannot exceed the full pixel count.
    uint slot;
    InterlockedAdd(count[0],1u,slot);
    fallback[i]=slot;
    packQuality(slot,a);
}
#elif defined(PASS_QualityResolve)
[[vk::binding(2)]] StructuredBuffer<float> netA;
[[vk::binding(3)]] StructuredBuffer<float> netB;
[[vk::binding(4)]] StructuredBuffer<uint> fallback;
[[vk::binding(5)]] RWStructuredBuffer<History> current;
[[vk::binding(6)]] RWStructuredBuffer<Radiance> lobes;
[[vk::binding(7)]] RWStructuredBuffer<Pixel> hdr;
[[vk::binding(8)]] StructuredBuffer<IndirectGuide> guides;
[[vk::binding(9)]] StructuredBuffer<ReflectionGuide> reflections;
[[vk::binding(11)]] RWStructuredBuffer<Statistics> nextStats;
ReflectionGuide reflectionAt(uint i,QualitySurface a){
    ReflectionGuide none=(ReflectionGuide)0;
    if(q.track==0 || a.g.depth<=0 || a.transmission>.01f || a.g.roughness>=.42f)return none;
    uint2 block=uint2(i%q.width,i/q.width)/2u;
    uint index=block.y*((q.width+1u)/2u)+block.x;
    ReflectionGuide g=reflections[index];
    if(!all(isfinite(float4(g.delta,g.hitDistance,g.confidence))) || g.hitDistance<=0 || g.confidence<=0)return none;
    uint anchorPixel=2u*(block.y*q.width+block.x);
    if(i!=anchorPixel){
        QualitySurface b=surface[anchorPixel];
        if(b.g.depth<=0 || a.material!=b.material || a.instance!=b.instance ||
           abs(a.g.roughness-b.g.roughness)>.035f || dot(a.g.normal,b.g.normal)<.998f ||
           length(a.g.position-b.g.position)>5.f*a.g.depth/float(q.height))return none;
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
    [unroll] for(uint j=0;j<4;j++){
        float2 uv=base+float2(j&1,j>>1);
        if(any(uv<0.f)||any(uv>=size))continue;
        uint id=uint(uv.y)*q.width+uint(uv.x);
        History tap=past[id];
        if(tap.depth<=0 || tap.material!=a.material || tap.instance!=a.instance ||
           dot(a.g.normal,tap.normal)<.985f ||
           abs(float(tap.materialParams&65535u)/65535.f-a.g.roughness)>.04f ||
           (tap.materialParams>>16)>655u)continue;
        Statistics stats=lastStats[id];
        float2 w=1.f-abs(uv-xy);
        float3 delta=tap.position-a.g.position;
        if(length(delta)>(4.f+5.f*length(offset))*pixelSize)continue;
        float weight=w.x*w.y*trackingWeight(guide.hitDistance,stats.hitDistance,a.g.roughness);
        weight*=planeWeight(delta,a.g.normal,pixelSize+.04f*length(delta));
        coverage+=weight;
        light+=tap.lighting.specular*weight;
        moments+=float2(unpackPair(stats.means).y,unpackPair(stats.variance).y)*weight;
    }
    if(coverage<.45f)return 0.f;
    light/=coverage;
    moments/=coverage;
    return coverage*saturate(guide.confidence)*saturate(length(offset)*2.f);
}
Radiance readLobes(uint k,out float3 indirect){
    Radiance r;
    indirect=rgb(0.f);
    [unroll] for(uint d=0;d<3;++d){
        r.diffuse[d]=netA[k*(q.separate!=0?(q.guided!=0?6:3):9)+d];
        if(q.guided!=0)indirect[d]=netA[k*6+3+d];
        if(q.separate!=0){r.specular[d]=netB[k*6+d];r.transmitted[d]=netB[k*6+3+d];}
        else{r.specular[d]=netA[k*9+3+d];r.transmitted[d]=netA[k*9+6+d];}
    }
    if(q.guided!=0)indirect=qDecode(indirect,q.logged!=0);
    return qDecodeLobes(r,q.logged!=0);
}
[numthreads(128,1,1)]
void QualityResolve(uint i:SV_DispatchThreadID){
    if(i>=q.width*q.height)return;
    QualitySurface a=surface[i];
    Radiance r=(Radiance)0;
    float3 indirect=rgb(0.f);
    if(a.g.depth>0){
        if(q.scale==1)r=readLobes(i,indirect);
        else if(fallback[i]!=0xffffffffu)r=readLobes(fallback[i],indirect);
        else{
            float2 sums=0;
            [unroll] for(uint j=0;j<4;++j){
                uint k;float2 w=weight(i,j,a,k);
                float3 gi;
                Radiance t=readLobes(k,gi);
                indirect+=gi*w.x;
                r.diffuse+=t.diffuse*w.x;r.specular+=t.specular*w.y;r.transmitted+=t.transmitted*w.y;sums+=w;
            }
            r.diffuse/=max(sums.x,1e-12f);r.specular/=max(sums.y,1e-12f);r.transmitted/=max(sums.y,1e-12f);
            indirect/=max(sums.x,1e-12f);
        }
    }
    ReflectionGuide track=reflectionAt(i,a);
    Statistics stats=(Statistics)0;
    stats.hitDistance=track.hitDistance;
    float2 measured=0;
    if(q.reconstruct!=0 && a.g.depth>0){
        IndirectGuide gi=(IndirectGuide)0;
        if(q.hasGuide!=0)gi=guides[i];
        if(!all(isfinite(float4(gi.incident,gi.confidence))))gi=(IndirectGuide)0;
        QualitySurface white=a;
        white.kd=rgb(1.f);
        stats.diffuse=qGuidedDiffuse(white,r.diffuse,indirect,gi);
        measured=float2(logLuma(stats.diffuse),logLuma(r.specular));
        stats.means=packPair(measured);
    }
    History prev;
    float3 diffuseHistory;
    bool valid=reproject(i,a,prev,diffuseHistory);
    if(q.temporal!=0 && valid){
        float speed=length(float2(a.motionX*q.width,a.motionY*q.height));
        if(q.guided!=0)speed*=1080.f/float(q.height);
        // A moving glint should not flush the diffuse history of the same
        // surface. Conversely, smooth reflections need a short memory.
        Radiance now=qModulate(a,r), old=qModulate(a,prev.lighting);
        float dd=length(log2(1.f+now.diffuse)-log2(1.f+old.diffuse));
        float ds=length(log2(1.f+now.specular)-log2(1.f+old.specular));
        float dt=length(log2(1.f+now.transmitted)-log2(1.f+old.transmitted));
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
                Statistics last=lastStats[uint(oldPixel.y)*q.width+uint(oldPixel.x)];
                float2 mean=unpackPair(last.means), variance=unpackPair(last.variance);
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
                float rate=.18f;
                float2 v=updateVariance(measured,mean,variance,rate);
                // A disocclusion or a large signal change starts new moments.
                bool2 reset=abs(measured-mean)>.65f;
                if(reset.x){v.x=0;mean.x=measured.x;}
                if(reset.y || (glossy<.01f && speed>1.f)){v.y=0;mean.y=measured.y;}
                stats.means=packPair(lerp(mean,measured,rate));
                stats.variance=packPair(v);
            }
        }
        r.diffuse=lerp(r.diffuse,prev.lighting.diffuse,alpha);
        r.specular=lerp(r.specular,prev.lighting.specular,glossy);
        r.transmitted=lerp(r.transmitted,prev.lighting.transmitted,through);
    }
    History h={a.g.position,a.g.depth,a.g.normal,a.material,a.instance,packMaterial(a),packView(a),valid?.96f*prev.error:0.f,r};
    current[i]=h;
    if(q.reconstruct!=0)nextStats[i]=stats;
    Radiance l=qModulate(a,r);
    if(q.guided!=0 && a.g.depth>0){
        IndirectGuide guide=(IndirectGuide)0;
        if(q.hasGuide!=0)guide=guides[i];
        if(!all(isfinite(guide.incident))||!isfinite(guide.confidence))guide=(IndirectGuide)0;
        l.diffuse=qGuidedDiffuse(a,r.diffuse,indirect,guide);
    }
    lobes[i]=l;
    Pixel p={a.g.emissive+qSum(l),0.f};
    hdr[i]=p;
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
            QualitySurface b=surface[j];
            if(b.g.depth<=0 || b.transmission>.05f || any(b.g.emissive>0))continue;
            float3 delta=b.g.position-a.g.position;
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
                float facing=smoothstep(.01f,.3f,dot(b.g.normal,-dir));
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
    gathered[i]=gatherLighting(int2(pix),surface[pix.y*q.width+pix.x]);
}
#elif defined(PASS_QualityFilter)
[[vk::binding(1)]] StructuredBuffer<History> history;
[[vk::binding(2)]] StructuredBuffer<Statistics> statsIn;
[[vk::binding(3)]] StructuredBuffer<Radiance> resolved;
[[vk::binding(4)]] RWStructuredBuffer<Pixel> reconstructed;
[[vk::binding(5)]] StructuredBuffer<ScreenLight> screenData;
[[vk::binding(6)]] RWStructuredBuffer<Pixel> screenOutput;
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
            QualitySurface b=surface[id];
            if(a.material!=b.material || a.instance!=b.instance || !screenReceiver(b))continue;
            float pixelSize=max(1e-6f,a.g.depth*q.pixelSpread);
            if(abs(a.g.depth-b.g.depth)>8.f*pixelSize)continue;
            w*=saturate(1.f-20.f*(1.f-dot(a.g.normal,b.g.normal)));
            w*=planeWeight(a.g.position-b.g.position,a.g.normal,pixelSize);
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
    float3 direct=a.kd*history[i].lighting.diffuse;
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
    QualitySurface a=surface[i];
    if(q.reconstruct==0){
        Radiance r=resolved[i];
        float3 color=a.g.emissive+qSum(r);
        Pixel result={applyScreen(i,a,r.diffuse,color),0.f};
        screenOutput[i]=result;
        return;
    }
    Statistics stats=statsIn[i];
    float3 d=stats.diffuse, s=history[i].lighting.specular;
    float2 variance=unpackPair(stats.variance);
    float2 strength=spatialStrength(variance);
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
            History b=history[id];
            if(b.depth<=0 || b.instance!=a.instance || b.material!=a.material)continue;
            float normal=saturate(dot(a.g.normal,b.normal));
            float geo=planeWeight(b.position-a.g.position,a.g.normal,pixelSize);
            if(normal<.97f || geo<=0 || abs(b.depth-a.g.depth)>6.f*pixelSize)continue;
            Statistics neighbor=statsIn[id];
            float3 sd=neighbor.diffuse, ss=b.lighting.specular;
            float2 diff=abs(center-float2(logLuma(sd),logLuma(ss)));
            float2 w=exp2(-diff*diff*invWidth*invWidth)*geo*(j%2==0?.5f:1.f);
            w*=saturate(1.f-float2(32.f,160.f)*(1.f-normal));
            if(stats.hitDistance>0 || neighbor.hitDistance>0)
                w.y*=trackingWeight(stats.hitDistance,neighbor.hitDistance,a.g.roughness);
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
    updated[s.pixel].error=length(e);
}
#endif
