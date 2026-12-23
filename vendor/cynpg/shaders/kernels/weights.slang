// SPDX-License-Identifier: MIT
// Running mean of the training weights (NpgConfig::normalizeTrainingWeight), so that what the guide
// learns does not depend on the unit or the exposure of the radiance. Two passes per training step,
// after the queries are prepared and before the KL pass, which divides by weightMean[2]:
//   SumTrainingWeights  one partial sum per 64 samples, over the active rows
//   UpdateWeightMean    one group: batch mean, then the bias-corrected exponential mean
// The sums run in a fixed order: the same samples always give the same mean.
import cynpg;
import cynnl;
struct WeightPC {uint count;uint indirect;float decay;uint pad;};
[[vk::push_constant]] ConstantBuffer<WeightPC> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynpgTrainingSample> samples;
[[vk::binding(1,0)]] StructuredBuffer<uint> state; // [0]: the active rows
[[vk::binding(2,0)]] RWStructuredBuffer<float> partialSums;
// [0] accumulated mean, [1] its normalization, [2] running mean = [0]/[1], [3] mean of the last batch.
// Zero before the first step (upload, reset).
[[vk::binding(3,0)]] RWStructuredBuffer<float> weightMean;
groupshared float terms[64];
[shader("compute")][numthreads(64,1,1)]
void SumTrainingWeights(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    // A direct call writes state[0] in the pass that runs next to this one: it uses the push constant.
    uint n=pc.indirect!=0?state[0]:pc.count,i=cynnlLinearThreadIndex(gid,gtid,64);
    terms[gtid.x]=i<n?cynpgImportanceWeight(samples[i]):0;
    GroupMemoryBarrierWithGroupSync();
    if(gtid.x!=0||i>=n)return;
    float sum=0;for(uint t=0;t<64;++t)sum+=terms[t];
    partialSums[i/64]=sum;
}
[shader("compute")][numthreads(64,1,1)]
void UpdateWeightMean(uint3 gtid:SV_GroupThreadID) {
    uint n=state[0],groups=n/64+(n%64!=0?1:0);
    float sum=0;for(uint g=gtid.x;g<groups;g+=64)sum+=partialSums[g];
    terms[gtid.x]=sum;
    GroupMemoryBarrierWithGroupSync();
    if(gtid.x!=0||n==0)return; // an empty step changes nothing
    float total=0;for(uint t=0;t<64;++t)total+=terms[t];
    float batch=total/float(n),accumulated=pc.decay*weightMean[0]+(1-pc.decay)*batch,norm=pc.decay*weightMean[1]+(1-pc.decay);
    weightMean[0]=accumulated;weightMean[1]=norm;weightMean[2]=accumulated/norm;weightMean[3]=batch;
}
