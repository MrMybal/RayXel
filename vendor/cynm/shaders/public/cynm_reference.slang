// SPDX-License-Identifier: MIT
module cynm_reference;
import cynm;
public float cynmBand(float c,float f,float lod){float footprint=exp2(clamp(lod,0.f,3.f))/512,k=2*CYNM_PI*f*footprint;return sin(2*CYNM_PI*f*c)*exp(-.5*k*k);}
public float4 cynmReferenceGuide(uint kind){if(kind==0)return float4(.2,.32,.22,.22);if(kind==1)return float4(.8,.55,.03,.4);if(kind==2)return float4(.12,.4,.08,.28);return float4(.72,.55,.03,.4);}
public CynmPbrParameters cynmReferenceParameters(uint kind,float2 uv,float lod,float3 wo){
  CynmPbrParameters p;p.albedo=float3(.5);p.normalTangent=float2(0);p.roughness=float2(.4);p.metallic=0;p.clearcoat=0;p.coatRoughness=.2;p.sheenTint=float3(0);p.sheenRoughness=.5;
  float a=cynmBand(uv.x,48,lod),b=cynmBand(uv.y,64,lod),g=pow(1-saturate(wo.z),2);
  if(kind==0){float flakes=.5+.5*a*b;p.albedo=float3(.38+.18*flakes,.035+.035*flakes,.018);p.metallic=.85;p.roughness=float2(.22+.16*(1-flakes),.34);p.clearcoat=.95;p.coatRoughness=.2;p.normalTangent=.08*float2(a,b);}
  else if(kind==1){float phase=2*CYNM_PI*(.2+.5*g)+.25*a;p.albedo=float3(.25+.18*sin(phase),.22+.16*sin(phase+2.1),.28+.2*sin(phase+4.2));p.roughness=float2(.65,.5);p.sheenTint=float3(.5+.4*g,.25,.6);p.sheenRoughness=.25;}
  else if(kind==2){float scratches=0;for(uint i=0;i<4;i++)scratches+=cynmBand(uv.y,16*exp2(float(i)),lod)*(.125/(1+i));p.albedo=float3(.65+scratches);p.metallic=1;p.roughness=float2(.22+.04*lod,.58+.02*lod);p.normalTangent=float2(0,.12*scratches);}
  else{float weave=a*b;p.albedo=lerp(float3(.12,.3,.6),float3(.65,.16,.06),.5+.5*weave);p.roughness=float2(.55+.08*a,.55+.08*b);p.normalTangent=.18*float2(a,b);p.sheenTint=float3(.12,.14,.2);}
  return p;
}
public float3 cynmReferenceBrdf(uint kind,float2 uv,float lod,float3 wi,float3 wo){float3 sum=(wi+wo)*.5,delta=abs(wi-wo)*.5,c;float a=cynmBand(uv.x,48,lod),b=cynmBand(uv.y,64,lod);
  if(kind==0){float flakes=.5+.5*a*b,sparkle=pow(saturate(sum.z),8);c=float3(.35+.38*flakes+.18*sparkle,.16+.15*flakes+.2*sparkle,.12+.1*flakes+.2*sparkle);}
  else if(kind==1){float g=pow(saturate(1-wi.z)*saturate(1-wo.z),.35),phase=2*CYNM_PI*(sum.z+.2*delta.x)+.15*a;c=float3(.4+.2*sin(phase)+.25*g,.35+.18*sin(phase+2.1)+.2*g,.4+.2*sin(phase+4.2)+.25*g);}
  else if(kind==2){float scratch=0;for(uint i=0;i<4;i++)scratch+=cynmBand(uv.y,16*exp2(float(i)),lod)*(.08/(i+1));c=float3(.65+scratch+.1*(delta.x*delta.x-delta.y*delta.y));}
  else c=lerp(float3(.18,.34,.65),float3(.65,.22,.14),.5+.5*a*b)*(.8+.15*sum.z);
  return saturate(c)*cynmEnvelope(cynmReferenceGuide(kind),wi,wo);
}
