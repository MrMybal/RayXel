// Shared by inline replay and neural batch replay. A source contributes
// its seed, weight and mass. Lighting always comes from the receiver.
float ptTarget(PtReservoir r) {
    // Positive support even for dark paths that can become visible on replay.
    return max(1e-5, luma3(r.directD + r.directS + r.indirectD + r.indirectS));
}

void mergeEvaluatedPt(RestirParams* p, inout PtReservoir r, PtReservoir shifted,
                      PtReservoir src, float u, float cap) {
    float m = min(src.M, cap);
    float nextM = m + r.M;
    float w = ptTarget(shifted) * src.W * m;
    if (p.ptCandidates > 1u) {
        // Keep one seed for replay, but resolve the conditional mean of all
        // evaluated lighting here. The four RGB fields already include weights.
        // On retention, compensate the old seed by (old mass / new mass)
        // divided by its probability of being selected again.
        float prior = ptTarget(r);
        float sumWeights = prior * r.M + w;
        if (u * sumWeights < w) {
            r.seed = shifted.seed;
            r.hitDist = shifted.hitDist;
            r.W = sumWeights / (ptTarget(shifted) * nextM);
        } else {
            r.W *= sumWeights / (prior * nextM);
        }
        float a = r.M / nextM;
        float b = src.W * m / nextM;
        r.directD = a * r.directD + b * shifted.directD;
        r.directS = a * r.directS + b * shifted.directS;
        r.indirectD = a * r.indirectD + b * shifted.indirectD;
        r.indirectS = a * r.indirectS + b * shifted.indirectS;
        r.M = min(nextM, 12.0);
        return;
    }
    float sum = ptTarget(r) * r.W * r.M + w;
    if (u * sum < w) r = shifted;
    r.W = sum / (ptTarget(r) * nextM);
    r.M = min(nextM, 12.0);
}
