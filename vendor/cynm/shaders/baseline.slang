// SPDX-License-Identifier: MIT
import cynm;
import cynm_reference;
struct Push {uint count;uint heavy;uint padding0;uint padding1;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0,0)]] StructuredBuffer<float> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float> outputs;
[shader("compute")][numthreads(64,1,1)]void mainBaseline(uint3 gid:SV_GroupID,uint3 lid:SV_GroupThreadID){uint i=cynnlLinearThreadIndex(gid,lid,64);if(i>=pc.count)return;uint b=i*12;float2 uv=float2(inputs[b],inputs[b+1]);float lod=inputs[b+2];float3 wi=float3(inputs[b+3],inputs[b+4],inputs[b+5]),wo=float3(inputs[b+6],inputs[b+7],inputs[b+8]);CynmPbrParameters p=cynmReferenceParameters(0,pc.heavy!=0?uv:float2(.4),pc.heavy!=0?lod:1,pc.heavy!=0?wo:float3(0,0,1));float3 c=cynmEvalPbr(p,wi,wo);if(pc.heavy!=0)c+=cynmReferenceBrdf(0,uv,lod,wi,wo);outputs[i*3]=c.x;outputs[i*3+1]=c.y;outputs[i*3+2]=c.z;}
