import rayxel.common.Bindless;
import rayxel.common.ToneMapping;

// Filter linear HDR after reconstruction. Normal.w stores Euclidean hit distance.
// Signed circle of confusion in output pixels, negative in front of the focus plane.
struct DofPush {
    uint src, depth, dst, width;
    uint height, halfRes, history, tone;
    float tanY, invFocus, scale, exposure;
    float4* interpolated;
    float* weights;
    uint64_t samples;
    float4* previous;
    float4* current;
    uint hidden,spp,debug,motion;
    float cap,rotation;
    uint blades,temporal;
};
[[vk::push_constant]] ConstantBuffer<DofPush> pc;

float coc(int2 pixel) {
    int2 q = pixel >> pc.halfRes;
    float t = gStorageTextures[NonUniformResourceIndex(pc.depth)][q].w;
    float2 xy = (float2(pixel) * 2 + 1 - float2(pc.width,pc.height)) * (pc.tanY / pc.height);
    float invZ = (t > 1e-5) ? sqrt(1 + dot(xy,xy)) / t : 0;
    return clamp(pc.scale * (pc.invFocus - invZ), -24.0, 24.0);
}
float3 readColor(int2 pos) {
    if (pc.interpolated != nullptr) {
        float3 v = pc.interpolated[pos.y * pc.width + pos.x].rgb;
        return all(isfinite(v)) ? v : float3(0);
    }
    return gStorageTextures[NonUniformResourceIndex(pc.src)][pos].rgb;
}

float3 ndColor(int2 p){return readColor(p);}
float ndCoc(int2 p){return coc(p);}
#include "CyNDOF.slang"
float3 gatherDof(int2 p, float3 center) {
    int2 limit = int2(pc.width,pc.height) - 1;
    float c = coc(p);
    float radius = abs(c);
    // Dilate nearby foreground disks so an in-focus background can receive
    // foreground bokeh. Keep the two layers separate across occlusions.
    [unroll] for (int j=0; j<8; ++j) {
        int2 d = int2(round(float2(cos(j*.78539816),sin(j*.78539816)) * 4));
        radius = max(radius, -coc(clamp(p+d, int2(0),limit)));
        radius = max(radius, -coc(clamp(p+d*3, int2(0),limit)));
    }
    if (radius < .55) return center;
    float nearWeight=0, farWeight=0;
    float3 nearColor=0, farColor=0;
    float2 dir = float2(1,0);
    // More taps for broad disks, while common 1-4 pixel footprints stay inexpensive.
    int taps = radius < 4 ? 20 : (radius < 9 ? 36 : 64);
    [loop] for (int i=0; i<taps; ++i) {
        float r = sqrt((i+.5) / taps) * radius;
        int2 q = clamp(p + int2(round(dir*r)),int2(0),limit);
        dir = float2(-.73736888*dir.x - .67549029*dir.y, .67549029*dir.x - .73736888*dir.y);
        float s = coc(q);
        float3 rgb = readColor(q);
        // A source disk covers the destination. Weight by inverse disk area.
        float coverage = saturate(abs(s) - r + .5);
        float weight = coverage * min(12.0, radius*radius / max(1.0, s*s));
        if (s < -.5) {
            nearColor += rgb * weight;
            nearWeight += weight;
        } else {
            // Behind the silhouette, a farther layer is visible through the
            // uncovered part of the receiver disk. Closer layers contribute
            // only where their own circles reach this pixel.
            float receiver = saturate(abs(c) - r + .5);
            float w = receiver * (s >= c ? 1.0 : weight);
            farColor += rgb * w;
            farWeight += w;
        }
    }
    float3 background = (farColor + center) / (farWeight + 1);
    float3 foreground = nearColor / max(nearWeight,1e-5);
    if (c < -.5) {
        float3 mixed = (nearColor + farColor + center) / (nearWeight + farWeight + 1);
        return lerp(center, mixed, saturate(-c-.5));
    }
    return lerp(lerp(center, background, saturate(c-.5)),foreground,saturate(nearWeight / taps));
}

[shader("compute")]
[numthreads(8,8,1)]
void csDepthOfField(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    int2 p = int2(tid.xy);
    float3 rgb = readColor(p);
    if(pc.weights!=nullptr){
        float c=clamp(coc(p),-pc.cap,pc.cap);
        uint index=tid.y*pc.width+tid.x;
        NdSample* samples=(NdSample*)pc.samples;
        if(pc.spp!=0)samples=samples+index*pc.spp;
        NdOutput o=ndSpatial(p,int2(pc.width,pc.height)-1,c,pc.cap,pc.blades,pc.rotation,
            pc.weights,pc.hidden,samples,pc.spp,pc.scale,pc.invFocus);
        float history=0;
        float4 normal=gStorageTextures[NonUniformResourceIndex(pc.depth)][p>>pc.halfRes];
        if(pc.temporal!=0&&pc.previous!=nullptr){
            float2 motion=gStorageTextures[NonUniformResourceIndex(pc.motion)][p>>pc.halfRes].xy;
            int2 q=int2(floor(float2(p)+.5+motion*float2(pc.width,pc.height)));
            if(all(q>=0)&&all(q<int2(pc.width,pc.height))&&all(isfinite(motion))){
                uint j=2*(q.y*pc.width+q.x);
                float4 old=pc.previous[j],guide=pc.previous[j+1];
                float dc=abs(old.a-c),dl=abs(ndLog(old.rgb)-ndLog(o.color));
                if(dot(normal.xyz,guide.xyz)>.9&&abs(normal.w-guide.w)<.03*normal.w&&
                    c*old.a>=0&&dc<1&&dl<.16){
                    history=.8*(1-dc)*(1-dl/.16)*o.confidence;
                    float3 bound=.15*(1+abs(o.color));
                    o.color=lerp(o.color,clamp(old.rgb,o.color-bound,o.color+bound),history);
                }
            }
        }
        if(pc.current!=nullptr){
            pc.current[index*2]=float4(o.color,c);
            pc.current[index*2+1]=normal;
        }
        float3 baseline=rgb;
        if((pc.debug==1||pc.debug==6)&&pc.spp==0)baseline=gatherDof(p,rgb);
        rgb=o.color;
        if(pc.debug==1&&tid.x<pc.width/2)rgb=baseline;
        if(pc.debug==2)rgb=float3(max(-c,0),0,max(c,0))/pc.cap;
        if(pc.debug==3)rgb=float3(o.alpha,1-o.alpha,0);
        if(pc.debug==4)rgb=float3(1-history,history,0);
        if(pc.debug==5)rgb=float3(o.confidence);
        if(pc.debug==6)rgb=abs(o.color-baseline)*8;
        if(pc.debug==7)rgb=float3(pc.spp*.25);
    }else if (pc.history > 0) {
        // Integrate physical lens samples for single-frame pipelines only.
        if (pc.history > 1) {
            float3 prev = gStorageTextures[NonUniformResourceIndex(pc.dst)][p].rgb;
            rgb = lerp(prev, rgb, 1.0 / pc.history);
        }
    } else {
        rgb = gatherDof(p, rgb);
    }
    if (pc.interpolated != nullptr)
        rgb = linearToSrgb(applyToneMapOperator(max(rgb * pc.exposure, float3(0)),pc.tone));
    gStorageTextures[NonUniformResourceIndex(pc.dst)][p] = float4(rgb,1);
}
