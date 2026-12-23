// SPDX-License-Identifier: MIT
import cynpg;
import cynnl;
struct KlPC {uint capacity;uint outputDim;uint lobeCount;uint normalizeWeights;float clip;float maxWeight;float kmax;float epsilon;};
[[vk::push_constant]] ConstantBuffer<KlPC> pc;
[[vk::binding(0,0)]] StructuredBuffer<float> outputs;   // VkNetwork::trainOutputsBuffer(), FP32 [n][outputDim]
[[vk::binding(1,0)]] StructuredBuffer<CynpgTrainingSample> samples;
[[vk::binding(2,0)]] RWStructuredBuffer<float> gradients; // dL/dOutput, FP32 [n][outputDim]
[[vk::binding(3,0)]] StructuredBuffer<uint> count;
[[vk::binding(4,0)]] StructuredBuffer<float> weightMean; // weights.slang, read when normalizeWeights
// Batch-mean KL loss: dL/dOutput = clip(dKL_i/dOutput)/n, consumed by recordTrainBackward(gradScale=1).
// A sample with a non-finite prediction or gradient contributes nothing instead of poisoning the step
// (CyNNL would otherwise skip the whole step).
[shader("compute")][numthreads(64,1,1)]
void ComputeKlOutputGradients(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID) {
    uint n=min(count[0],pc.capacity),i=cynnlLinearThreadIndex(gid,gtid,64);if(i>=n)return;
    float raw[48],gradient[48];bool finiteRaw=true;
    for(uint j=0;j<48;++j){raw[j]=j<pc.outputDim?outputs[i*pc.outputDim+j]:0;finiteRaw=finiteRaw&&isfinite(raw[j]);}
    CynpgTrainingSample s=samples[i];
    float weight=cynpgNormalizedWeight(cynpgImportanceWeight(s),pc.maxWeight,pc.normalizeWeights!=0?weightMean[2]:1.0);
    for(uint j=0;j<48;++j) gradient[j]=0;
    if(finiteRaw&&weight>0) cynpgComputeKlGradient(raw,pc.lobeCount,s.direction,weight,pc.epsilon,pc.kmax,gradient);
    bool finiteGrad=true;for(uint j=0;j<pc.outputDim;++j) finiteGrad=finiteGrad&&isfinite(gradient[j]);
    float invN=1.0/float(n);
    for(uint j=0;j<pc.outputDim;++j) gradients[i*pc.outputDim+j]=finiteGrad?clamp(gradient[j],-pc.clip,pc.clip)*invN:0;
}
