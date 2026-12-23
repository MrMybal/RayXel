// SPDX-License-Identifier: MIT
module cynpg_door;
import cynpg_math;
import cynpg;
import cynnl;
// Mirrors scene::DoorScene: the opening spans |z - center| < width / 2 and bottom < y < top.
public struct CynpgDoor { public float center; public float width; public float bottom; public float top; public float3 emission; public bool analyticLight; };
public struct CynpgHit { public float3 position; public float3 normal; public float3 albedo; public float distance; public bool light; public bool found; };
void cynpgDoorPlane(CynpgDoor s,float3 o,float3 d,uint axis,float value,float3 normal,float3 color,bool partition,bool light,inout CynpgHit best) {
    float da=d[axis];if(abs(da)<1e-8)return;float t=(value-o[axis])/da;if(t<=5e-5||t>=best.distance)return;
    float3 p=o+d*t;if(any(p<float3(-2.00001,-.00001,-1.00001))||any(p>float3(2.00001,2.00001,1.00001)))return;
    if(partition&&p.y>s.bottom&&p.y<s.top&&abs(p.z-s.center)<s.width*.5)return;
    if(light&&(p.y<1.6||p.y>1.9||abs(p.z)>.5))return;
    if(partition||light)normal=da>0?float3(-1,0,0):float3(1,0,0);
    if(p.x<0||(partition&&da>0))color*=.25;
    best.position=p;best.normal=normal;best.albedo=color;best.distance=t;best.light=light;best.found=true;
}
public CynpgHit cynpgDoorIntersect(CynpgDoor s,float3 o,float3 d) {
    CynpgHit h;h.distance=1e30;h.light=false;h.found=false;h.position=0;h.normal=float3(0,1,0);h.albedo=0;
    cynpgDoorPlane(s,o,d,0,-2,float3(1,0,0),float3(.7,.25,.2),false,false,h);
    cynpgDoorPlane(s,o,d,0,2,float3(-1,0,0),float3(.72),false,false,h);
    cynpgDoorPlane(s,o,d,1,0,float3(0,1,0),float3(.65),false,false,h);
    cynpgDoorPlane(s,o,d,1,2,float3(0,-1,0),float3(.7),false,false,h);
    cynpgDoorPlane(s,o,d,2,-1,float3(0,0,1),float3(.65,.68,.75),false,false,h);
    cynpgDoorPlane(s,o,d,2,1,float3(0,0,-1),float3(.65,.68,.75),false,false,h);
    cynpgDoorPlane(s,o,d,0,0,0,float3(.7),true,false,h);
    cynpgDoorPlane(s,o,d,0,.35,0,0,false,true,h);return h;
}
public CynpgQuery cynpgDoorCamera(CynpgDoor s,uint x,uint y,uint width,uint height) {
    float3 eye=float3(-.35,1,.75),forward=cynpgNormalize(float3(-1,-.15,-.35)),right=cynpgNormalize(cross(forward,float3(0,1,0))),up=cross(right,forward);
    float sx=(2*(x+.5)/width-1)*.65*float(width)/height,sy=(1-2*(y+.5)/height)*.65;
    CynpgHit hit=cynpgDoorIntersect(s,eye,cynpgNormalize(forward+right*sx+up*sy));
    CynpgQuery q;q.position=hit.position;q.reserved0=0;q.normal=hit.normal;q.roughness=1;return q;
}
float cynpgLightPdf(float3 p,float3 wi,float distance) {return wi.x<0&&p.x>.35?distance*distance/(.3*(-wi.x)):0;}
float3 cynpgDoorDirect(CynpgDoor s,CynpgHit hit,CynpgMixture m,bool guided,float alpha,inout uint rng) {
    float u=cynpgUniform(rng),v=cynpgUniform(rng);float3 target=s.analyticLight?float3(.35,1.75,0):float3(.35,1.6+.3*u,-.5+v);float3 delta=target-hit.position;
    float dist=length(delta);float3 wi=delta/dist;float cs=max(0.0,dot(hit.normal,wi)),pl=cynpgLightPdf(hit.position,wi,dist);
    if(cs<=0||pl<=0)return 0;CynpgHit occ=cynpgDoorIntersect(s,hit.position+hit.normal*1e-4,wi);
    if(!occ.light||occ.distance<dist-2e-4)return 0;
    if(s.analyticLight)return hit.albedo*s.emission*(cs*(-wi.x)/(CYNPG_PI*dist*dist));
    // The alpha that cynpgSampleGuidedMis uses, or the two halves of the MIS disagree on the density.
    alpha=cynpgDefensiveAlpha(alpha);
    float p=cs/CYNPG_PI;if(guided)p=(1-alpha)*p+alpha*cynpgEvalVmfMixturePdf(m,wi);
    return hit.albedo*s.emission*(cs/CYNPG_PI/(pl+p));
}
float3 cynpgDoorSuffix(CynpgDoor s,float3 o,float3 d,float previousPdf,float3 previousPosition,inout uint rng) {
    float3 radiance=0,throughput=1;uint depth=1;CynpgMixture empty;empty.count=0;
    [loop] while(true) {
        CynpgHit h=cynpgDoorIntersect(s,o,d);if(!h.found)break;
        if(h.light) {
            if(d.x<0&&!s.analyticLight){float pl=cynpgLightPdf(previousPosition,d,length(h.position-previousPosition));radiance+=throughput*s.emission*(previousPdf/(previousPdf+pl));}break;
        }
        radiance+=throughput*cynpgDoorDirect(s,h,empty,false,.5,rng);
        float survival=depth>=3?.8:1;if(cynpgUniform(rng)>survival)break;
        CynpgCosineBsdf bsdf;bsdf.normal=h.normal;CynpgDirectionSample sample=bsdf.sample(rng);
        throughput*=h.albedo/survival;previousPosition=h.position;previousPdf=sample.pdf;o=h.position+h.normal*1e-4;d=sample.direction;++depth;
    }
    return radiance;
}
public float3 cynpgDoorPrimary(CynpgDoor s,CynpgQuery q,CynpgMixture m,bool guided,float alpha,inout uint rng,out CynpgTrainingSample training) {
    training.query=q;training.direction=q.normal;training.generatingPdf=1;training.incidentRadiance=0;training.reserved=0;
    CynpgHit h=cynpgDoorIntersect(s,q.position+q.normal*1e-4,-q.normal);if(!h.found||h.light)return 0;
    float3 direct=cynpgDoorDirect(s,h,m,guided,alpha,rng);
    // Keep the CPU random stream's depth-zero roulette draw.
    cynpgUniform(rng);CynpgCosineBsdf bsdf;bsdf.normal=h.normal;CynpgDirectionSample sample;
    if(guided)sample=cynpgSampleGuidedMis(m,bsdf,alpha,rng);else sample=bsdf.sample(rng);
    float cs=max(0.0,dot(h.normal,sample.direction));float3 li=0;
    if(cs>0&&sample.pdf>0) li=cynpgDoorSuffix(s,h.position+h.normal*1e-4,sample.direction,sample.pdf,h.position,rng);
    training.query.position=h.position;training.query.normal=h.normal;training.direction=sample.direction;training.generatingPdf=sample.pdf;training.incidentRadiance=li;
    return direct+h.albedo*li*(cs/(CYNPG_PI*sample.pdf));
}

// Whole-path validation mode: the first guide is batched, subsequent guides
// read the exact same live EMA buffers inline (CyNNL 0.3 inline contract). One independently selected
// vertex per path supplies an incident-radiance training observation.
public float3 cynpgDoorFullPath(CynpgDoor scene,CynpgQuery primary,CynpgMixture first,
    bool guided,float alpha,uint selectedDepth,CynnlInlineEvalDesc desc,uint lobeCount,float kmax,
    float3 boundsLower,float3 boundsUpper,
    StructuredBuffer<CynnlEncodingSliceDesc> slices,StructuredBuffer<CynnlGridLevelDesc> levels,
    ByteAddressBuffer encHalf,StructuredBuffer<CynnlLayerDesc> layers,ByteAddressBuffer weights,
    inout uint rng,out CynpgTrainingSample training) {
    training.query=primary;training.direction=primary.normal;training.generatingPdf=1;training.incidentRadiance=0;training.reserved=0;
    float3 o=primary.position+primary.normal*1e-4,d=-primary.normal,throughput=1,radiance=0,trainThroughput=1,previousPosition=0;
    float previousPdf=0;uint depth=0;bool selected=false;
    [loop] while(true) {
        CynpgHit h=cynpgDoorIntersect(scene,o,d);if(!h.found)break;
        if(h.light) {
            if(d.x<0&&!scene.analyticLight){float pl=depth>0?cynpgLightPdf(previousPosition,d,length(h.position-previousPosition)):0;float mis=depth>0?previousPdf/(previousPdf+pl):1;
                radiance+=throughput*scene.emission*mis;
                if(selected)training.incidentRadiance+=trainThroughput*scene.emission*(depth==selectedDepth+1?1.0:mis);
            }break;
        }
        CynpgMixture m=first;
        if(guided&&depth>0) {
            float inputVector[CYNNL_MAX_HIDDEN];cynpgEncodeInlineInput(desc,boundsLower,boundsUpper,h.position,h.normal,inputVector);
            m=cynpgQueryInlineFp16(desc,lobeCount,kmax,inputVector,slices,levels,encHalf,layers,weights);
        }
        float3 direct=cynpgDoorDirect(scene,h,m,guided,alpha,rng);radiance+=throughput*direct;
        if(selected)training.incidentRadiance+=trainThroughput*direct;
        float survival=depth>=3?.8:1;if(cynpgUniform(rng)>survival)break;
        CynpgCosineBsdf bsdf;bsdf.normal=h.normal;CynpgDirectionSample sample;
        if(guided)sample=cynpgSampleGuidedMis(m,bsdf,alpha,rng);else sample=bsdf.sample(rng);
        float cosine=max(0.0,dot(h.normal,sample.direction));
        if(depth==selectedDepth){training.query.position=h.position;training.query.normal=h.normal;training.direction=sample.direction;training.generatingPdf=sample.pdf;selected=true;}
        if(cosine<=0||sample.pdf<=0)break;
        float3 factor=h.albedo*(cosine/(CYNPG_PI*sample.pdf*survival));throughput*=factor;
        if(selected&&depth>selectedDepth)trainThroughput*=factor;
        previousPdf=sample.pdf;previousPosition=h.position;o=h.position+h.normal*1e-4;d=sample.direction;++depth;
    }
    return radiance;
}
