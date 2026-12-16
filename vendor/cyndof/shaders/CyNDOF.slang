// Scalar layout. The host provides ndColor(int2) and ndCoc(int2).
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
NdOutput ndSpatial(int2 p,int2 limit,float c,float cap,uint blades,float rotation,float* weights,uint width,
                   NdSample* samples,uint spp,float scale,float invFocus){
    float3 src=ndColor(p),base=src,alt=src,fg=src;
    float a=0,contrast=0;
    NdOutput o={};
    if(samples!=nullptr){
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
    float3 hard=0,soft=0,nearRgb=0;
    float hw=0,sw=0,nw=0;
    int r=int(ceil(cap+.5));
    float area=blades==0?3.14159265:.5*blades*sin(6.2831853/max(1u,blades));
    [loop] for(int y=max(0,p.y-r);y<=min(limit.y,p.y+r);y++)
    [loop] for(int x=max(0,p.x-r);x<=min(limit.x,p.x+r);x++){
        int2 q=int2(x,y);float d=length(float2(q-p));
        if(d>cap+.5) continue;
        float b=clamp(ndCoc(q),-cap,cap),shape=1;
        if(blades!=0&&d>0){
            float h=3.14159265/blades;
            float theta=atan2(float(y-p.y),float(x-p.x))-rotation;
            shape=cos(h)/cos(theta-round(theta/(2*h))*(2*h));
        }
        if(b<-.5){
            float wt=saturate(-b*shape-d+.5)/max(1.0,area*b*b);
            nearRgb+=ndColor(q)*wt;nw+=wt;
        }else if(abs(c)>.5&&b>=c-.5){
            float delta=abs(c)*shape-d,wt=saturate(delta+.5);
            float3 value=ndColor(q);
            soft+=value*wt;sw+=wt;
            if(delta>=0){hard+=value;hw++;}
        }
    }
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
