// Scalar layout. The host provides ndColor(int2) and ndCoc(int2).
// ndCoc returns ndNoDepth where the depth is unavailable: such a pixel stays as it is and does not reach
// its neighbours, as on the CPU.
static const float ndNoDepth=1e30;
struct NdSample {
    float3 rgb; float z;
    float2 subpixel, lens;
    uint index; float weight;
};
struct NdOutput { float3 color; float alpha, confidence; };
float ndLog(float3 c) { return log(1+max(0,(c.x+c.y+c.z)/3))*.25; }
float3 ndPredict(float* w,uint n,float c,float3 base,float3 alt,float3 fg,float contrast,float a,float radius,uint spp){
    if(w==nullptr)return float3(.5);
    float x[8]={c/8,ndLog(base),ndLog(alt),ndLog(fg),contrast,a,radius,spp*.25};
    float h[32],k[32];
    [loop] for(uint j=0;j<n;j++){
        float sum=w[n*8+j];
        [unroll] for(uint i=0;i<8;i++)sum+=x[i]*w[j*8+i];
        h[j]=max(sum,0);
    }
    uint b=n*9;
    [loop] for(uint j=0;j<n;j++){
        float sum=w[b+n*n+j];
        [loop] for(uint i=0;i<n;i++)sum+=h[i]*w[b+j*n+i];
        k[j]=max(sum,0);
    }
    b+=n*(n+1);
    float3 outV;
    [unroll] for(uint j=0;j<3;j++){
        float sum=w[b+3*n+j];
        [loop] for(uint i=0;i<n;i++)sum+=k[i]*w[b+j*n+i];
        outV[j]=1/(1+exp(-clamp(sum,-30,30)));
    }
    return outV;
}
// Radius of the aperture in the direction of v, relative to its corners. In front of the focus the image of
// the aperture is turned by half a turn: pass -v for a near source.
float ndShape(float2 v,uint blades,float rotation){
    float h=3.14159265/blades;
    float theta=atan2(v.y,v.x)-rotation;
    return cos(h)/cos(theta-round(theta/(2*h))*(2*h));
}
// Near sources that can reach a pixel: largest radius among those read one by one, by blocks of 2 pixels
// and by blocks of 4 pixels, 0 for none. A radius up to `exact` is read one by one, up to 2*exact by blocks
// of 2. The far layer of the pixel follows the same rule with its own radius.
struct NdReach { float3 near; float exact; };
#if defined(ND_BLOCKS)
// A host that defines ND_BLOCKS provides NdBlock ndBlock(int level,int2 q) for the blocks of 1<<level pixels.
// rgb is a sum over the pixels of the block. a is 0 without any, otherwise 128*count+radius for the near
// sources of this level (mean radius), and 128*count+1+radius for the others (smallest signed radius).
struct NdBlock { float4 near,far; };
NdBlock ndBlock(int level,int2 q);
#endif
NdOutput ndGather(int2 p,int2 limit,float c,float cap,uint blades,float rotation,float* weights,uint width,
                  NdReach reach){
    float3 src=ndColor(p),base=src,alt=src,fg=src;
    float a=0,contrast=0;
    NdOutput o={};
    const bool known=ndCoc(p)<ndNoDepth;
    if(!known){c=0;reach.near=0;}
    float3 hard=0,soft=0,nearRgb=0;
    float hw=0,sw=0,nw=0;
    const float own=abs(c)>.5?abs(c):0;
    const bool direct=own<=reach.exact;
    const float area=blades==0?3.14159265:.5*blades*sin(6.2831853/max(1u,blades));
    const float radius=max(reach.near.x,direct?own:0);
    const int r=radius>.5?int(ceil(radius+.5)):-1;
    [loop] for(int y=max(0,p.y-r);y<=min(limit.y,p.y+r);y++)
    [loop] for(int x=max(0,p.x-r);x<=min(limit.x,p.x+r);x++){
        int2 q=int2(x,y);float d=length(float2(q-p));
        if(d>radius+.5) continue;
        float b=ndCoc(q),shape=1;
        if(b>=ndNoDepth) continue;
        b=clamp(b,-cap,cap);
        if(blades!=0&&d>0)shape=ndShape(float2(b<-.5?p-q:q-p),blades,rotation);
        if(b<-.5){
            if(-b>reach.exact) continue;
            float wt=saturate(-b*shape-d+.5)/max(1.0,area*b*b);
            nearRgb+=ndColor(q)*wt;nw+=wt;
        }else if(direct&&own>0&&b>=c-.5){
            float delta=own*shape-d,wt=saturate(delta+.5);
            float3 value=ndColor(q);
            soft+=value*wt;sw+=wt;
            if(delta>=0){hard+=value;hw++;}
        }
    }
#if defined(ND_BLOCKS)
    [loop] for(int k=1;k<3;k++){
        const bool far=!direct&&(k==1)==(own<=2*reach.exact);
        const float most=max(reach.near[k],far?own:0);
        if(most<=0) continue;
        const float size=1<<k,edge=most+.5*size;
        const int2 lo=max(0,int2(floor((float2(p)-edge)/size))),hi=min(limit>>k,int2(floor((float2(p)+edge)/size)));
        [loop] for(int y=lo.y;y<=hi.y;y++)
        [loop] for(int x=lo.x;x<=hi.x;x++){
            float2 v=float2(x,y)*size+.5*(size-1)-float2(p);float d=length(v);
            if(d>edge) continue;
            NdBlock block=ndBlock(k,int2(x,y));
            const bool shaped=blades!=0&&d>0;
            if(block.near.a>0){
                float n=floor(block.near.a/128),b=block.near.a-128*n;
                float shape=shaped?ndShape(-v,blades,rotation):1;
                float wt=saturate((b*shape-d)/size+.5)/max(1.0,area*b*b);
                nearRgb+=block.near.rgb*wt;nw+=n*wt;
            }
            if(far&&block.far.a>0){
                float n=floor(block.far.a/128),b=block.far.a-128*n-1;
                if(b>=c-.5){
                    float shape=shaped?ndShape(v,blades,rotation):1;
                    float wt=saturate((own*shape-d)/size+.5);
                    soft+=block.far.rgb*wt;sw+=n*wt;
                }
            }
        }
    }
    if(!direct){hard=soft;hw=sw;}
#endif
    if(hw>0)base=hard/hw;
    if(sw>0)alt=soft/sw;
    if(nw>0)fg=nearRgb/nw;
    a=saturate(nw);
    if(c<-.5&&sw==0){base=fg;alt=fg;a=1;}
    contrast=abs(ndLog(fg)-ndLog(alt));
    float3 nn=ndPredict(weights,width,c,base,alt,fg,contrast,a,0,1);
    o.alpha=a+a*(1-a)*(2*nn.y-1);o.confidence=nn.z;
    o.color=lerp(lerp(base,alt,nn.x),fg,o.alpha);
    return o;
}
NdOutput ndSpatial(int2 p,int2 limit,float c,float cap,uint blades,float rotation,float* weights,uint width,
                   NdSample* samples,uint spp,float scale,float invFocus){
    if(samples!=nullptr){
        float3 src=ndColor(p),alt=src,fg=src;
        float a=0,contrast=0;
        NdOutput o={};
        float3 neighbor=0;float count=0;
        for(int y=max(0,p.y-1);y<=min(limit.y,p.y+1);y++)
        for(int x=max(0,p.x-1);x<=min(limit.x,p.x+1);x++){
            float3 v=ndColor(int2(x,y));
            neighbor+=v;count++;
            contrast=max(contrast,abs(ndLog(v)-ndLog(src)));
        }
        alt=neighbor/count;
        float wt=0;
        [loop] for(uint j=0;j<spp;j++){
            NdSample s=samples[j];
            float sc=clamp(scale*(invFocus-1/max(s.z,1e-6)),-cap,cap);
            a=1-saturate(abs(sc)*2);
            float3 nn=ndPredict(weights,width,sc,s.rgb,alt,fg,contrast,a,length(s.lens),spp);
            float alpha=a+a*(1-a)*(2*nn.y-1);
            o.color+=lerp(lerp(s.rgb,alt,nn.x),fg,alpha)*s.weight;
            o.alpha+=alpha*s.weight;o.confidence+=nn.z*s.weight;wt+=s.weight;
        }
        o.color/=max(wt,1e-6);o.alpha/=max(wt,1e-6);o.confidence/=max(wt,1e-6);
        return o;
    }
    NdReach all={float3(cap,0,0),cap};
    return ndGather(p,limit,c,cap,blades,rotation,weights,width,all);
}
