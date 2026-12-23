// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

//
// Builds the VkDispatchIndirectCommand of a dispatch over min(count, maxItems) items. Group counts above
// maxGroupsX are folded into (x, y) exactly like cynnl::vk::dispatchLinear(): the kernels recover the item
// with cynnlLinearThreadIndex() and reject the groups past the real count with their own bounds check.

module indirect_dispatch;

struct IndirectDispatchPC {
    uint maxItems;
    uint workgroupSize;
    uint countOffsetU32;
    uint dstOffsetU32;
    uint maxGroupsX; // device maxComputeWorkGroupCount[0]
};

[[vk::push_constant]]
ConstantBuffer<IndirectDispatchPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint>   gItemCount;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gDispatchCmd;

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainBuildIndirectDispatch() {
    uint count = min(gItemCount[pc.countOffsetU32], pc.maxItems);
    uint groups = (count + pc.workgroupSize - 1u) / pc.workgroupSize;
    uint x = min(groups, max(pc.maxGroupsX, 1u));
    uint y = (x == 0u) ? 1u : (groups + x - 1u) / x;
    gDispatchCmd[pc.dstOffsetU32 + 0u] = x;
    gDispatchCmd[pc.dstOffsetU32 + 1u] = y;
    gDispatchCmd[pc.dstOffsetU32 + 2u] = 1u;
}
