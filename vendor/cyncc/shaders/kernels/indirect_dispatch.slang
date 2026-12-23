// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Arguments of an indirect dispatch over min(count, maxCount) elements. More than maxGroupsX groups are
// folded into (x, y) like cynnl::vk::dispatchLinear(): kernels read cynnlLinearThreadIndex().

struct IndirectDispatchPC {
    uint maxCount;
    uint workgroupSize;
    uint maxGroupsX; // of the device
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<IndirectDispatchPC> gPC;
[[vk::binding(0, 0)]] StructuredBuffer<uint> gCount;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gIndirectCmd; // uint3(x, y, z)

[shader("compute")]
[numthreads(1, 1, 1)]
void mainBuildIndirectDispatch(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) return;
    uint count = min(gCount[0], gPC.maxCount);
    uint groups = (count == 0u) ? 0u : ((count + gPC.workgroupSize - 1u) / gPC.workgroupSize);
    uint x = min(groups, max(gPC.maxGroupsX, 1u));
    gIndirectCmd[0] = x;
    gIndirectCmd[1] = (x == 0u) ? 1u : (groups + x - 1u) / x;
    gIndirectCmd[2] = 1u;
}
