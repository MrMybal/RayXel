// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// GPU combined loss + exact analytical gradient dL/dOutput pass for CyNNL 0.4.0 split forward/backward:
//   VkNetwork::recordTrainForward -> mainBssrdfLossGrad -> VkNetwork::recordTrainBackward
// Exact bit-for-bit algorithmic parity with src/core/loss.cpp.

import cybssrdf;

struct BssrdfLossGradPC {
    uint sampleCount;
    float wNll;
    float wFront;
    float wBack;
    float wFar;
    float wEnergy;
    float wOrder;
    float relL2Eps;
    float uvClamp;
    float piMin;
    float sigmaMin;
    float deltaMax;
    float energyCap;
    float invSampleCount;
};

[[vk::push_constant]] ConstantBuffer<BssrdfLossGradPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float>                 gRawOutputs;  // [N * 16] from recordTrainForward
[[vk::binding(1, 0)]] StructuredBuffer<CyBssrdfTrainTarget>   gTargets;     // [N]
[[vk::binding(2, 0)]] RWStructuredBuffer<float>               gOutGrads;    // [N * 16] for recordTrainBackward
[[vk::binding(3, 0)]] RWStructuredBuffer<float4>              gSampleLoss;  // [N]: (total, nll, frontRelL2, backRelL2)

// (loss, gradient) of the relative squared error of `value`. Same as relativeError in loss.cpp: its gradient cancels
// out at the mean of noisy targets.
float2 relativeError(float value, float t, float eps) {
    float root = sqrt(eps);
    float diff = value - t;
    float logTerm = log(1.0 + diff * (value + t) / (t * t + eps));
    float atanTerm = atan(root * diff / (eps + value * t));
    return float2(logTerm - (2.0 * t / root) * atanTerm, 2.0 * diff / (value * value + eps));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mainBssrdfLossGrad(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, groupThreadId, 64u); // the dispatch may be folded into rows
    if (idx >= pc.sampleCount) {
        return;
    }

    uint base = idx * CYBSSRDF_OUTPUT_DIM;
    float raw[16];
    float grad[16];
    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        raw[i] = gRawOutputs[base + i];
        grad[i] = 0.0;
    }

    CyBssrdfTrainTarget tgt = gTargets[idx];

    // 1. Decode
    float sPi = cybssrdfSigmoid(raw[0]);
    float piRange = 1.0 - 2.0 * pc.piMin;
    float pi0 = pc.piMin + piRange * sPi;
    float pi1 = 1.0 - pi0;
    float dpi0_dz0 = piRange * sPi * (1.0 - sPi);

    float sx[2];
    float sy[2];
    float dx[2];
    float dsx_dz[2];
    float dsy_dz[2];
    float ddx_dz[2];
    [unroll]
    for (uint k = 0u; k < 2u; ++k) {
        float zsx = raw[1u + 3u * k];
        float zsy = raw[2u + 3u * k];
        float zdx = raw[3u + 3u * k];
        sx[k] = pc.sigmaMin + cybssrdfSoftplus(zsx);
        sy[k] = pc.sigmaMin + cybssrdfSoftplus(zsy);
        float th = tanh(zdx);
        dx[k] = pc.deltaMax * th;
        dsx_dz[k] = cybssrdfSigmoid(zsx);
        dsy_dz[k] = cybssrdfSigmoid(zsy);
        ddx_dz[k] = pc.deltaMax * (1.0 - th * th);
    }

    float R[3];
    float sBack[3];
    float T[3];
    float wFar[3];
    [unroll]
    for (uint c = 0u; c < 3u; ++c) {
        R[c] = cybssrdfSigmoid(raw[7u + c]);
        sBack[c] = cybssrdfSigmoid(raw[10u + c]);
        T[c] = (1.0 - R[c]) * sBack[c];
        wFar[c] = cybssrdfSigmoid(raw[13u + c]);
    }

    float lossNll = 0.0;
    float lossFront = 0.0;
    float lossBack = 0.0;
    float lossFar = 0.0;
    float lossEnergy = 0.0;
    float lossOrder = 0.0;

    // 2. Spatial Mixture NLL
    float wEntry = max(tgt.entryWeight, 0.0);
    if (wEntry > 1e-7 && pc.wNll > 0.0) {
        float ux = clamp(tgt.entryU, -pc.uvClamp, pc.uvClamp);
        float uy = clamp(tgt.entryV, -pc.uvClamp, pc.uvClamp);
        float log2Pi = log(CYBSSRDF_TWO_PI);
        float piArr[2] = {pi0, pi1};

        float logComp[2];
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            float ex = (ux - dx[k]) / sx[k];
            float ey = uy / sy[k];
            logComp[k] = log(piArr[k]) - log2Pi - log(sx[k]) - log(sy[k]) - 0.5 * (ex * ex + ey * ey);
        }
        float m = max(logComp[0], logComp[1]);
        float e0 = exp(logComp[0] - m);
        float e1 = exp(logComp[1] - m);
        float sumE = e0 + e1;
        float logPdf = m + log(sumE);
        float gamma[2] = {e0 / sumE, e1 / sumE};

        lossNll = -wEntry * logPdf;
        float coeff = pc.wNll * wEntry;

        float dL_dpi0 = -coeff * (gamma[0] / pi0);
        float dL_dpi1 = -coeff * (gamma[1] / pi1);
        grad[0] += (dL_dpi0 - dL_dpi1) * dpi0_dz0;

        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            float diffX = ux - dx[k];
            float invSx = 1.0 / sx[k];
            float invSy = 1.0 / sy[k];
            float invSx2 = invSx * invSx;
            float invSy2 = invSy * invSy;

            float dL_dsx = coeff * gamma[k] * (invSx - diffX * diffX * invSx2 * invSx);
            float dL_dsy = coeff * gamma[k] * (invSy - uy * uy * invSy2 * invSy);
            float dL_ddx = -coeff * gamma[k] * (diffX * invSx2);

            grad[1u + 3u * k] += dL_dsx * dsx_dz[k];
            grad[2u + 3u * k] += dL_dsy * dsy_dz[k];
            grad[3u + 3u * k] += dL_ddx * ddx_dz[k];
        }
    }

    // 3. Chromatic relative error (front, backlit, far-lobe) + Energy Conservation Penalty
    float tFront[3] = {tgt.targetFrontR, tgt.targetFrontG, tgt.targetFrontB};
    float tBack[3]  = {tgt.targetBackR,  tgt.targetBackG,  tgt.targetBackB};
    float tFar[3]   = {tgt.targetFarR,   tgt.targetFarG,   tgt.targetFarB};
    float inv3 = 1.0 / 3.0;

    [unroll]
    for (uint c = 0u; c < 3u; ++c) {
        float dL_dR = 0.0;
        float dL_dT = 0.0;
        float dL_dw = 0.0;

        {
            float2 e = relativeError(R[c], tFront[c], pc.relL2Eps);
            lossFront += inv3 * e.x;
            dL_dR += pc.wFront * inv3 * e.y;
        }
        {
            float2 e = relativeError(T[c], tBack[c], pc.relL2Eps);
            lossBack += inv3 * e.x;
            dL_dT += pc.wBack * inv3 * e.y;
        }
        {
            float2 e = relativeError(R[c] * wFar[c], tFar[c], pc.relL2Eps);
            lossFar += inv3 * e.x;
            float dL_dPred = pc.wFar * inv3 * e.y;
            dL_dR += dL_dPred * wFar[c];
            dL_dw += dL_dPred * R[c];
        }
        {
            float excess = (R[c] + T[c]) - pc.energyCap;
            if (excess > 0.0) {
                lossEnergy += inv3 * excess * excess;
                float dE = pc.wEnergy * inv3 * 2.0 * excess;
                dL_dR += dE;
                dL_dT += dE;
            }
        }

        float dL_dR_total = dL_dR - dL_dT * sBack[c];
        grad[7u + c]  += dL_dR_total * R[c] * (1.0 - R[c]);
        grad[10u + c] += dL_dT * (1.0 - R[c]) * sBack[c] * (1.0 - sBack[c]);
        grad[13u + c] += dL_dw * wFar[c] * (1.0 - wFar[c]);
    }

    // 4. Lobe ordering penalty
    if (pc.wOrder > 0.0) {
        float ox = sx[0] - sx[1];
        if (ox > 0.0) {
            lossOrder += ox * ox;
            float g = pc.wOrder * 2.0 * ox;
            grad[1] += g * dsx_dz[0];
            grad[4] -= g * dsx_dz[1];
        }
        float oy = sy[0] - sy[1];
        if (oy > 0.0) {
            lossOrder += oy * oy;
            float g = pc.wOrder * 2.0 * oy;
            grad[2] += g * dsy_dz[0];
            grad[5] -= g * dsy_dz[1];
        }
    }

    float totalLoss = pc.wNll * lossNll
                    + pc.wFront * lossFront
                    + pc.wBack * lossBack
                    + pc.wFar * lossFar
                    + pc.wEnergy * lossEnergy
                    + pc.wOrder * lossOrder;

    [unroll]
    for (uint i = 0u; i < 16u; ++i) {
        gOutGrads[base + i] = grad[i] * pc.invSampleCount;
    }
    gSampleLoss[idx] = float4(totalLoss, lossNll, lossFront, lossBack);
}
