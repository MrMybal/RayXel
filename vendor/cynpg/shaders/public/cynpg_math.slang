// SPDX-License-Identifier: MIT
module cynpg_math;
public static const float CYNPG_PI=3.14159265358979323846;
public static const uint CYNPG_MAX_LOBES=8;
public static const float CYNPG_UNIFORM_RAW=-9.210290371559516;
// reserved0: cached vMF normalization (cynpgVmfNormalization), written by cynpgDecodeVmf; 0 means
// "compute it from concentration" (reset it to 0 after editing concentration). reserved1..2 stay 0.
public struct CynpgLobe { public float3 direction; public float concentration; public float weight; public float reserved0; public float reserved1; public float reserved2; };
public struct CynpgMixture { public CynpgLobe lobes[8]; public uint count; };
public struct CynpgQuery { public float3 position; public float reserved0; public float3 normal; public float roughness; };
public struct CynpgTrainingSample { public CynpgQuery query; public float3 direction; public float generatingPdf; public float3 incidentRadiance; public float reserved; };
public struct CynpgDirectionSample { public float3 direction; public float pdf; public bool fromGuide; };
public uint cynpgNextU32(inout uint state) {
    state=state*747796405u+2891336453u;
    uint word=((state>>((state>>28u)+4u))^state)*277803737u;
    return (word>>22u)^word;
}
// Decorrelated initial RNG state of `stream` (pixel, sample...) for a frame seed; Rng::streamSeed.
public uint cynpgPcgHash(uint v) {uint state=v*747796405u+2891336453u;uint word=((state>>((state>>28u)+4u))^state)*277803737u;return (word>>22u)^word;}
public uint cynpgStreamSeed(uint stream,uint seed) {return cynpgPcgHash(stream^cynpgPcgHash(seed));}
public float cynpgUniform(inout uint state) {return (float(cynpgNextU32(state)>>9u)+0.5)*(1.0/8388608.0);}
public float3 cynpgNormalize(float3 v) {
    if(!all(isfinite(v)))return float3(0,0,1);
    float scale=max(abs(v.x),max(abs(v.y),abs(v.z)));
    if(scale==0)return float3(0,0,1);float3 scaled=v/scale;float len=length(scaled);
    return scale>=1e-6/len?scaled/len:float3(0,0,1);
}
public float cynpgSoftplus(float s) {return max(s,0.0)+cynpgLogOnePlus(exp(-abs(s)));}
public float cynpgSigmoid(float s) {return s>=0?1.0/(1.0+exp(-s)):exp(s)/(1.0+exp(s));}
public float cynpgLogAdd(float a,float b) {float m=max(a,b);return m+log(exp(a-m)+exp(b-m));}
// Stable counterpart of -expm1(-x), where x >= 0.
public float cynpgOneMinusExp(float x) {return x<.02?x*(1.0-x*(.5-x*(1.0/6.0-x*(1.0/24.0-x/120.0)))):1.0-exp(-x);}
public float cynpgLogOnePlus(float x) {return abs(x)<.02?x*(1.0-x*(.5-x*(1.0/3.0-x*(.25-x*(.2-x/6.0))))):log(1.0+x);}
public float cynpgLogVmfPdf(float3 mu,float k,float3 wi) {
    if(k<1e-4) return -log(4.0*CYNPG_PI);
    return log(k)-log(2.0*CYNPG_PI)-log(cynpgOneMinusExp(2.0*k))+k*(clamp(dot(mu,wi),-1.0,1.0)-1.0);
}
public float cynpgVmfNormalization(float k) {return k<1e-4?1.0/(4.0*CYNPG_PI):k/(2.0*CYNPG_PI*cynpgOneMinusExp(2.0*k));}
public float3 cynpgToWorld(float3 axis,float3 local) {
    float3 t=cynpgNormalize(cross(abs(axis.z)<.999?float3(0,0,1):float3(0,1,0),axis));
    return t*local.x+cross(axis,t)*local.y+axis*local.z;
}
public float3 cynpgSampleVmf(float3 mu,float k,float u,float v) {
    u=clamp(u,5.960464477539063e-8,1.0-5.960464477539063e-8);
    float w=k<1e-4?2.0*u-1.0:k<.1?1.0+cynpgLogOnePlus(-cynpgOneMinusExp(2*k)*(1-u))/k:1.0+cynpgLogAdd(log(u),log(1.0-u)-2.0*k)/k;
    w=clamp(w,-1.0,1.0);float r=sqrt(max(0.0,1.0-w*w)),phi=2.0*CYNPG_PI*v;
    return cynpgNormalize(cynpgToWorld(mu,float3(r*cos(phi),r*sin(phi),w)));
}
public CynpgMixture cynpgDecodeVmf(float raw[48],uint count,float kmax=500.0) {
    CynpgMixture m;m.count=count;float mz=-3.402823e38,sum=0;bool valid=true;
    for(uint k=0;k<5*count;++k) valid=valid&&isfinite(raw[k]);
    for(uint k=0;k<count;++k) mz=max(mz,raw[5*k]);
    for(uint k=0;k<count;++k) {
        CynpgLobe l;l.direction=valid?cynpgNormalize(float3(raw[5*k+1],raw[5*k+2],raw[5*k+3])):float3(0,0,1);
        l.concentration=valid&&raw[5*k+4]>=CYNPG_UNIFORM_RAW?min(max(cynpgSoftplus(raw[5*k+4]),1e-4),kmax):0;
        l.weight=valid?exp(raw[5*k]-mz):1.0;sum+=l.weight;l.reserved0=cynpgVmfNormalization(l.concentration);l.reserved1=0;l.reserved2=0;m.lobes[k]=l;
    }
    for(uint k=0;k<count;++k) m.lobes[k].weight/=sum;
    return m;
}
public float cynpgEvalVmfMixturePdf(CynpgMixture m,float3 wi) {
    float p=0;
    for(uint k=0;k<m.count;++k) {
        CynpgLobe l=m.lobes[k];
        // Cached normalization: one exp per lobe instead of three logs and an exp.
        if(l.reserved0>0) p+=l.weight*l.reserved0*(l.concentration<1e-4?1.0:exp(l.concentration*(clamp(dot(l.direction,wi),-1.0,1.0)-1.0)));
        else p+=l.weight*exp(cynpgLogVmfPdf(l.direction,l.concentration,wi));
    }
    return p;
}
public CynpgDirectionSample cynpgSampleVmfMixture(CynpgMixture m,inout uint rng) {
    float u=cynpgUniform(rng),sum=0;uint index=m.count-1;
    for(uint k=0;k<m.count;++k){sum+=m.lobes[k].weight;if(u<sum){index=k;break;}}
    float a=cynpgUniform(rng),b=cynpgUniform(rng);CynpgDirectionSample s;
    s.direction=cynpgSampleVmf(m.lobes[index].direction,m.lobes[index].concentration,a,b);
    s.pdf=cynpgEvalVmfMixturePdf(m,s.direction);s.fromGuide=true;return s;
}
public float cynpgDefensiveAlpha(float a) {return isfinite(a)?clamp(a,.25,.75):.5;}
// Use this interface to adapt an arbitrary continuous analytic BSDF proposal.
public interface ICynpgBsdf {
    CynpgDirectionSample sample(inout uint rng);
    float pdf(float3 direction);
}
public struct CynpgCosineBsdf : ICynpgBsdf {
    public float3 normal;
    public float pdf(float3 wi) {return max(0.0,dot(normal,wi))/CYNPG_PI;}
    public CynpgDirectionSample sample(inout uint rng) {
        float u=cynpgUniform(rng),v=cynpgUniform(rng),r=sqrt(u),phi=2*CYNPG_PI*v;
        CynpgDirectionSample s;s.direction=cynpgNormalize(cynpgToWorld(normal,float3(r*cos(phi),r*sin(phi),sqrt(1-u))));s.pdf=pdf(s.direction);s.fromGuide=false;return s;
    }
}
public CynpgDirectionSample cynpgSampleGuidedMis<T : ICynpgBsdf>(CynpgMixture mixture,T bsdf,float alpha,inout uint rng) {
    alpha=cynpgDefensiveAlpha(alpha);bool guide=cynpgUniform(rng)<alpha;
    // The density of the technique that drew the sample is reused: each density is evaluated once
    // (bsdf.sample(rng).pdf must equal bsdf.pdf(direction)).
    CynpgDirectionSample s;if(guide)s=cynpgSampleVmfMixture(mixture,rng);else s=bsdf.sample(rng);
    float guidePdf=guide?s.pdf:cynpgEvalVmfMixturePdf(mixture,s.direction),bsdfPdf=guide?bsdf.pdf(s.direction):s.pdf;
    s.pdf=(1-alpha)*bsdfPdf+alpha*guidePdf;s.fromGuide=guide;return s;
}
// Importance weight of an observation, luminance/pdf, in the unit of the radiance (at most 1e30);
// 0 for an invalid one.
public float cynpgImportanceWeight(float3 li,float p) {
    if(!all(isfinite(li))||!isfinite(p)||p<=0) return 0;
    return min(max(0.0,dot(li,float3(.2126,.7152,.0722)))/max(p,1e-12),1e30);
}
// Same, 0 also for a direction that is not a unit vector.
public float cynpgImportanceWeight(CynpgTrainingSample s) {
    if(!all(isfinite(s.direction))||abs(dot(s.direction,s.direction)-1)>1e-3) return 0;
    return cynpgImportanceWeight(s.incidentRadiance,s.generatingPdf);
}
// Weight of an observation in the KL loss: its importance weight relative to `mean` (the running mean
// of the weights; 1 keeps the unit of the radiance), then capped. 0 when nothing has been lit yet.
public float cynpgNormalizedWeight(float importance,float maxWeight,float mean) {return mean>0?min(importance/mean,maxWeight):0;}
public float cynpgTrainingWeight(float3 li,float p,float maxWeight,float mean=1.0) {return cynpgNormalizedWeight(cynpgImportanceWeight(li,p),maxWeight,mean);}
public float cynpgComputeKlGradient(float raw[48],uint count,float3 wi,float weight,float epsilon,float kmax,out float gradient[48]) {
    CynpgMixture m=cynpgDecodeVmf(raw,count,kmax);float terms[8],cs[8];float mz=-3.402823e38,zmax=-3.402823e38;
    for(uint j=0;j<48;++j) gradient[j]=0;
    for(uint k=0;k<count;++k) zmax=max(zmax,raw[5*k]);
    for(uint k=0;k<count;++k) {cs[k]=clamp(dot(m.lobes[k].direction,wi),-1.0,1.0);terms[k]=(raw[5*k]-zmax)+cynpgLogVmfPdf(m.lobes[k].direction,m.lobes[k].concentration,wi);mz=max(mz,terms[k]);}
    float sum=0,zsum=0;for(uint k=0;k<count;++k){sum+=exp(terms[k]-mz);zsum+=exp(raw[5*k]-zmax);}
    float logNumer=mz+log(sum),logQ=logNumer-log(zsum),logQE=cynpgLogAdd(logQ,log(epsilon)),scale=weight*exp(logQ-logQE);
    for(uint k=0;k<count;++k) {
        float r=exp(terms[k]-logNumer),kap=m.lobes[k].concentration;
        gradient[5*k]=scale*(m.lobes[k].weight-r);
        if(kap>=1e-4) {
            float norm=length(float3(raw[5*k+1],raw[5*k+2],raw[5*k+3]));
            if(norm>=1e-6) {float3 dv=-scale*r*kap*(wi-cs[k]*m.lobes[k].direction)/norm;gradient[5*k+1]=dv.x;gradient[5*k+2]=dv.y;gradient[5*k+3]=dv.z;}
            float deriv=kap<.05?cs[k]-kap/3.0+kap*kap*kap/45.0-2.0*pow(kap,5.0)/945.0:cs[k]-1.0+1.0/kap-(kap>40?0.0:2.0/(exp(2*kap)-1.0));
            gradient[5*k+4]=cynpgSoftplus(raw[5*k+4])<kmax?-scale*r*deriv*cynpgSigmoid(raw[5*k+4]):0;
        }
    }
    return -weight*logQE;
}
