// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/loss.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cybssrdf {

namespace {

inline float sigmoidf(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float softplusf(float x) noexcept {
    const float ax = std::abs(x);
    return std::max(x, 0.0f) + std::log1p(std::exp(-ax));
}

// Relative squared error of `value`, close to (value - t)^2 / (t^2 + eps) near the target `t`. Dividing by a noisy
// target favours the low ones, and the network learned values 5 to 8 % under the mean of 32-walk targets. Here the
// gradient is 2 (value - t) / (value^2 + eps): it cancels out at the mean, whatever the noise. Both terms are the
// integral of that gradient from t to value, so the loss is zero on the target and positive elsewhere.
struct RelativeError {
    float loss = 0.0f;
    float grad = 0.0f;
};

inline RelativeError relativeError(float value, float t, float eps) noexcept {
    const float root = std::sqrt(eps);
    const float diff = value - t;
    const float logTerm = std::log1p(diff * (value + t) / (t * t + eps));
    const float atanTerm = std::atan(root * diff / (eps + value * t));
    return {logTerm - (2.0f * t / root) * atanTerm, 2.0f * diff / (value * value + eps)};
}

} // namespace

BssrdfLossBreakdown computeSampleLossAndGrad(std::span<const float, kOutputDim> raw,
                                             const BssrdfTrainTarget& target,
                                             std::span<float, kOutputDim> outGrad,
                                             const BssrdfLossWeights& weights,
                                             const DecodeConstants& dc) noexcept {
    for (uint32_t i = 0u; i < kOutputDim; ++i) {
        outGrad[i] = 0.0f;
    }

    // 1. Forward decode
    const float sPi = sigmoidf(raw[0]);
    const float piRange = 1.0f - 2.0f * dc.piMin;
    const float pi0 = dc.piMin + piRange * sPi;
    const float pi1 = 1.0f - pi0;
    const float dpi0_dz0 = piRange * sPi * (1.0f - sPi);

    float sx[2], sy[2], dx[2];
    float dsx_dz[2], dsy_dz[2], ddx_dz[2];
    for (uint32_t k = 0u; k < 2u; ++k) {
        const float zsx = raw[1u + 3u * k];
        const float zsy = raw[2u + 3u * k];
        const float zdx = raw[3u + 3u * k];
        sx[k] = dc.sigmaMin + softplusf(zsx);
        sy[k] = dc.sigmaMin + softplusf(zsy);
        const float th = std::tanh(zdx);
        dx[k] = dc.deltaMax * th;

        dsx_dz[k] = sigmoidf(zsx);
        dsy_dz[k] = sigmoidf(zsy);
        ddx_dz[k] = dc.deltaMax * (1.0f - th * th);
    }

    float R[3], sBack[3], T[3], wFar[3];
    for (uint32_t c = 0u; c < 3u; ++c) {
        R[c] = sigmoidf(raw[7u + c]);
        sBack[c] = sigmoidf(raw[10u + c]);
        T[c] = (1.0f - R[c]) * sBack[c];
        wFar[c] = sigmoidf(raw[13u + c]);
    }

    BssrdfLossBreakdown b{};

    // 2. Spatial Mixture NLL loss & exact gradients
    const float wEntry = std::max(target.entryWeight, 0.0f);
    if (wEntry > 1e-7f && weights.wNll > 0.0f) {
        const float ux = std::clamp(target.entryU, -weights.uvClamp, weights.uvClamp);
        const float uy = std::clamp(target.entryV, -weights.uvClamp, weights.uvClamp);
        const float log2Pi = std::log(kTwoPi);
        const float piArr[2] = {pi0, pi1};

        float logComp[2];
        for (uint32_t k = 0u; k < 2u; ++k) {
            const float ex = (ux - dx[k]) / sx[k];
            const float ey = uy / sy[k];
            logComp[k] = std::log(piArr[k]) - log2Pi - std::log(sx[k]) - std::log(sy[k])
                       - 0.5f * (ex * ex + ey * ey);
        }
        const float m = std::max(logComp[0], logComp[1]);
        const float e0 = std::exp(logComp[0] - m);
        const float e1 = std::exp(logComp[1] - m);
        const float sumE = e0 + e1;
        const float logPdf = m + std::log(sumE);
        const float gamma[2] = {e0 / sumE, e1 / sumE};

        b.nll = -wEntry * logPdf;
        const float coeff = weights.wNll * wEntry;

        // dL/dpi_k = -coeff * gamma_k / pi_k; dL/dz0 = (dL/dpi0 - dL/dpi1) * dpi0_dz0
        const float dL_dpi0 = -coeff * (gamma[0] / pi0);
        const float dL_dpi1 = -coeff * (gamma[1] / pi1);
        outGrad[0] += (dL_dpi0 - dL_dpi1) * dpi0_dz0;

        for (uint32_t k = 0u; k < 2u; ++k) {
            const float diffX = ux - dx[k];
            const float invSx = 1.0f / sx[k];
            const float invSy = 1.0f / sy[k];
            const float invSx2 = invSx * invSx;
            const float invSy2 = invSy * invSy;

            const float dL_dsx = coeff * gamma[k] * (invSx - diffX * diffX * invSx2 * invSx);
            const float dL_dsy = coeff * gamma[k] * (invSy - uy * uy * invSy2 * invSy);
            const float dL_ddx = -coeff * gamma[k] * (diffX * invSx2);

            outGrad[1u + 3u * k] += dL_dsx * dsx_dz[k];
            outGrad[2u + 3u * k] += dL_dsy * dsy_dz[k];
            outGrad[3u + 3u * k] += dL_ddx * ddx_dz[k];
        }
    }

    // 3. Relative error on Front Reflectance, Backlit Transmittance, Chromatic Far-Lobe Split, and Energy Penalty
    const float inv3 = 1.0f / 3.0f;
    for (uint32_t c = 0u; c < 3u; ++c) {
        float dL_dR = 0.0f;
        float dL_dT = 0.0f;
        float dL_dw = 0.0f;

        // Front reflectance
        {
            const RelativeError e = relativeError(R[c], target.targetFrontRgb[c], weights.relL2Eps);
            b.frontRelL2 += inv3 * e.loss;
            dL_dR += weights.wFront * inv3 * e.grad;
        }

        // Backlit transmittance
        {
            const RelativeError e = relativeError(T[c], target.targetBackRgb[c], weights.relL2Eps);
            b.backRelL2 += inv3 * e.loss;
            dL_dT += weights.wBack * inv3 * e.grad;
        }

        // Far-lobe chromatic split: pred = R_c * wFar_c
        {
            const RelativeError e = relativeError(R[c] * wFar[c], target.targetFarRgb[c], weights.relL2Eps);
            b.farRelL2 += inv3 * e.loss;
            const float dL_dPred = weights.wFar * inv3 * e.grad;
            dL_dR += dL_dPred * wFar[c];
            dL_dw += dL_dPred * R[c];
        }

        // Energy conservation penalty: max(0, (R_c + T_c) - energyCap)^2
        {
            const float albedoEff = R[c] + T[c];
            const float excess = albedoEff - dc.energyCap;
            if (excess > 0.0f) {
                b.energyPenalty += inv3 * excess * excess;
                const float dE = weights.wEnergy * inv3 * 2.0f * excess;
                dL_dR += dE;
                dL_dT += dE;
            }
        }

        // Chain rule through T_c = (1 - R_c) * sBack_c and R_c = sigmoid(z_R), sBack_c = sigmoid(z_T)
        const float dL_dR_total = dL_dR - dL_dT * sBack[c];
        outGrad[7u + c] += dL_dR_total * R[c] * (1.0f - R[c]);
        outGrad[10u + c] += dL_dT * (1.0f - R[c]) * sBack[c] * (1.0f - sBack[c]);
        outGrad[13u + c] += dL_dw * wFar[c] * (1.0f - wFar[c]);
    }

    // 4. Gentle lobe ordering penalty: encourage sigma0 <= sigma1 so lobe 0 = near, lobe 1 = far
    if (weights.wOrder > 0.0f) {
        const float ox = sx[0] - sx[1];
        if (ox > 0.0f) {
            b.orderPenalty += ox * ox;
            const float g = weights.wOrder * 2.0f * ox;
            outGrad[1] += g * dsx_dz[0];
            outGrad[4] -= g * dsx_dz[1];
        }
        const float oy = sy[0] - sy[1];
        if (oy > 0.0f) {
            b.orderPenalty += oy * oy;
            const float g = weights.wOrder * 2.0f * oy;
            outGrad[2] += g * dsy_dz[0];
            outGrad[5] -= g * dsy_dz[1];
        }
    }

    b.total = weights.wNll * b.nll
            + weights.wFront * b.frontRelL2
            + weights.wBack * b.backRelL2
            + weights.wFar * b.farRelL2
            + weights.wEnergy * b.energyPenalty
            + weights.wOrder * b.orderPenalty;
    return b;
}

BssrdfLossBreakdown computeBatchLossAndGrad(std::span<const float> rawOutputs,
                                            std::span<const BssrdfTrainTarget> targets,
                                            std::span<float> outGrads,
                                            uint32_t sampleCount,
                                            const BssrdfLossWeights& weights,
                                            const DecodeConstants& dc) {
    if (sampleCount == 0u) {
        return {};
    }
    const float invN = 1.0f / static_cast<float>(sampleCount);
    const auto sum = cynnl::parallelReduce(
        sampleCount, BssrdfLossBreakdown{},
        [&](uint32_t begin, uint32_t end) {
            BssrdfLossBreakdown acc{};
            for (uint32_t i = begin; i < end; ++i) {
                std::span<const float, kOutputDim> r(rawOutputs.data() + static_cast<size_t>(i) * kOutputDim, kOutputDim);
                std::span<float, kOutputDim> g(outGrads.data() + static_cast<size_t>(i) * kOutputDim, kOutputDim);
                const BssrdfLossBreakdown s = computeSampleLossAndGrad(r, targets[i], g, weights, dc);
                for (uint32_t d = 0u; d < kOutputDim; ++d) {
                    g[d] *= invN;
                }
                acc.total += s.total;
                acc.nll += s.nll;
                acc.frontRelL2 += s.frontRelL2;
                acc.backRelL2 += s.backRelL2;
                acc.farRelL2 += s.farRelL2;
                acc.energyPenalty += s.energyPenalty;
                acc.orderPenalty += s.orderPenalty;
            }
            return acc;
        },
        [](const BssrdfLossBreakdown& a, const BssrdfLossBreakdown& b) {
            BssrdfLossBreakdown c{};
            c.total = a.total + b.total;
            c.nll = a.nll + b.nll;
            c.frontRelL2 = a.frontRelL2 + b.frontRelL2;
            c.backRelL2 = a.backRelL2 + b.backRelL2;
            c.farRelL2 = a.farRelL2 + b.farRelL2;
            c.energyPenalty = a.energyPenalty + b.energyPenalty;
            c.orderPenalty = a.orderPenalty + b.orderPenalty;
            return c;
        });

    BssrdfLossBreakdown mean{};
    mean.total = sum.total * invN;
    mean.nll = sum.nll * invN;
    mean.frontRelL2 = sum.frontRelL2 * invN;
    mean.backRelL2 = sum.backRelL2 * invN;
    mean.farRelL2 = sum.farRelL2 * invN;
    mean.energyPenalty = sum.energyPenalty * invN;
    mean.orderPenalty = sum.orderPenalty * invN;
    return mean;
}

GradCheckResult checkLossGradFiniteDiff(std::span<const float, kOutputDim> rawOutput,
                                        const BssrdfTrainTarget& target,
                                        float eps,
                                        float maxAllowedRelErr,
                                        const BssrdfLossWeights& weights,
                                        const DecodeConstants& dc) noexcept {
    std::array<float, kOutputDim> analytic{};
    (void)computeSampleLossAndGrad(rawOutput, target, analytic, weights, dc);

    std::array<float, kOutputDim> perturbed{};
    std::array<float, kOutputDim> scratch{};
    for (uint32_t i = 0u; i < kOutputDim; ++i) {
        perturbed[i] = rawOutput[i];
    }

    GradCheckResult res{};
    res.passed = true;
    for (uint32_t i = 0u; i < kOutputDim; ++i) {
        const float orig = perturbed[i];
        perturbed[i] = orig + eps;
        const float lPlus = computeSampleLossAndGrad(perturbed, target, scratch, weights, dc).total;
        perturbed[i] = orig - eps;
        const float lMinus = computeSampleLossAndGrad(perturbed, target, scratch, weights, dc).total;
        perturbed[i] = orig;

        const float numeric = (lPlus - lMinus) / (2.0f * eps);
        const float absErr = std::abs(analytic[i] - numeric);
        const float denom = std::max({std::abs(analytic[i]), std::abs(numeric), 1e-2f});
        const float relErr = absErr / denom;

        if (absErr > res.maxAbsError) {
            res.maxAbsError = absErr;
        }
        if (relErr > res.maxRelError) {
            res.maxRelError = relErr;
            res.worstIndex = i;
        }
    }
    res.passed = (res.maxRelError <= maxAllowedRelErr);
    return res;
}

} // namespace cybssrdf
