// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

struct IndirectDispatchPC {
    uint maxCount;
    uint workgroupSize;
    uint pad0;
    uint pad1;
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
    gIndirectCmd[0] = groups;
    gIndirectCmd[1] = 1u;
    gIndirectCmd[2] = 1u;
}
