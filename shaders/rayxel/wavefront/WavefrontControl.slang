import rayxel.wavefront.WavefrontCommon;

[[vk::push_constant]]
ConstantBuffer<WavefrontPushConstants> pc;

// Prepares indirect dispatch for WavefrontIntersect and resets miss/hit/shadow/next queues.
[shader("compute")]
[numthreads(1, 1, 1)]
void csPrepIntersect(uint3 tid : SV_DispatchThreadID) {
    WavefrontCounters* c = pc.params.counters;
    uint active = c.activeRayCount;
    c.intersectCmd = wavefrontDispatch(active);
    c.missCount = 0u;
    c.surfaceHitCount = 0u;
    c.shadowRayCount = 0u;
    c.nextRayCount = 0u;
}

// Prepares indirect dispatch for ShadeBackground (missQueue) and ShadeSurface (hitQueue).
[shader("compute")]
[numthreads(1, 1, 1)]
void csPrepShade(uint3 tid : SV_DispatchThreadID) {
    WavefrontCounters* c = pc.params.counters;
    c.missCmd = wavefrontDispatch(c.missCount);
    uint hits = c.surfaceHitCount;
    c.surfaceCmd = wavefrontDispatch(hits);

    // Inference operates on slices, shading still consumes the entire compacted hit queue.
    // Write zero for empty tail batches too, or they would reuse the previous bounce's count.
    WavefrontNeuralParams* np = pc.params.neural;
    if (np == nullptr) return;
    uint size = np.queryBatchSize;
    if (size == 0u) return;
    uint batches = 1u + (pc.params.width * pc.params.height - 1u) / size;
    for (uint i = 0u; i < batches; ++i) {
        uint count = min(hits, size);
        c[i + 1u].surfaceHitCount = count;
        hits -= count;
    }
}

// Prepares indirect dispatch for WavefrontShadow and advances activeRayCount = nextRayCount.
[shader("compute")]
[numthreads(1, 1, 1)]
void csPrepShadow(uint3 tid : SV_DispatchThreadID) {
    WavefrontCounters* c = pc.params.counters;
    c.shadowCmd = wavefrontDispatch(c.shadowRayCount);
    c.activeRayCount = c.nextRayCount;
}
