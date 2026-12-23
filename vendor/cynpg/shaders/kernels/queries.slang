// SPDX-License-Identifier: MIT
import cynpg;
import cynnl;
struct QueryPC {uint count;uint indirect;uint inputDim;uint outputDim;uint lobeCount;uint training;float kmax;uint pad;float3 lower;float pad1;float3 upper;float pad2;};
[[vk::push_constant]] ConstantBuffer<QueryPC> pc;
[[vk::binding(0,0)]] ByteAddressBuffer source;
[[vk::binding(1,0)]] RWStructuredBuffer<float> features;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> state;
[[vk::binding(3,0)]] StructuredBuffer<float> predictions;
[[vk::binding(4,0)]] RWStructuredBuffer<CynpgLobe> lobes;
// state[0]: the active rows. An indirect call finds them written by BuildGuideDispatch, a direct call
// writes them here. Rows past the active count are never read: CyNNL 0.3 encodes/infers/trains exactly
// state[0] rows.
[shader("compute")][numthreads(64,1,1)]
void PrepareGuideQueries(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    uint n=pc.indirect!=0?state[0]:pc.count;
    uint i=cynnlLinearThreadIndex(gid,gtid,64);if(i==0&&pc.indirect==0) state[0]=n;if(i>=n)return;
    uint base=i*pc.inputDim;
    uint off=i*(pc.training!=0?64:32);float3 p=asfloat(source.Load3(off));float3 norm=asfloat(source.Load3(off+16));
    p=cynpgNormalizePosition(p,pc.lower,pc.upper);
    features[base]=p.x;features[base+1]=p.y;features[base+2]=p.z;
    if(pc.inputDim==6){norm=cynpgNormalize(norm);features[base+3]=norm.x;features[base+4]=norm.y;features[base+5]=norm.z;}
}
[shader("compute")][numthreads(64,1,1)]
void UnpackVmfLobes(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    uint i=cynnlLinearThreadIndex(gid,gtid,64);if(i>=state[0])return;float raw[48];
    for(uint j=0;j<pc.outputDim;++j)raw[j]=predictions[i*pc.outputDim+j];
    CynpgMixture m=cynpgDecodeVmf(raw,pc.lobeCount,pc.kmax);for(uint k=0;k<pc.lobeCount;++k)lobes[i*pc.lobeCount+k]=m.lobes[k];
}
