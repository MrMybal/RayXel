// SPDX-License-Identifier: MIT
// First pass of an indirect call: reads the host's GPU count once, then drives every later pass.
//   state[0]    = min(count, capacity), the rows CyNPG's and CyNNL's passes process
//   state[4..6] = VkDispatchIndirectCommand of a pass of 64 threads per group over these rows
// Group counts above maxGroupsX are folded into (x, y) like cynnl::vk::foldGroupCount(); the passes
// recover the row with cynnlLinearThreadIndex() and check it against state[0].
struct DispatchPC {uint capacity;uint maxGroupsX;uint pad0;uint pad1;};
[[vk::push_constant]] ConstantBuffer<DispatchPC> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint> hostCount;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> state;
[shader("compute")][numthreads(1,1,1)]
void BuildGuideDispatch() {
    uint n=min(hostCount[0],pc.capacity),groups=n/64+(n%64!=0?1:0),x=min(groups,max(pc.maxGroupsX,1));
    state[0]=n;
    state[4]=x;state[5]=x!=0?(groups+x-1)/x:1;state[6]=1;
}
