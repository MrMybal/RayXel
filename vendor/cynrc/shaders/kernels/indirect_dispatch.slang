// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

module indirect_dispatch;

struct IndirectDispatchPC {
    uint maxItems;
    uint workgroupSize;
    uint countOffsetU32;
    uint dstOffsetU32;
};

[[vk::push_constant]]
ConstantBuffer<IndirectDispatchPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>   gItemCount;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gDispatchCmd;

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainBuildIndirectDispatch() {
    uint count = min(gItemCount[pc.countOffsetU32], pc.maxItems);
    uint groupsX = (count + pc.workgroupSize - 1u) / pc.workgroupSize;
    gDispatchCmd[pc.dstOffsetU32 + 0u] = groupsX;
    gDispatchCmd[pc.dstOffsetU32 + 1u] = 1u;
    gDispatchCmd[pc.dstOffsetU32 + 2u] = 1u;
}
