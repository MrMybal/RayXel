// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/lobes.hpp"

#include "cybssrdf/core/optical.hpp"

#include <algorithm>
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

} // namespace

DecodedBssrdfParams decodeBssrdfOutputs(std::span<const float, kOutputDim> raw,
                                        const DecodeConstants& dc) noexcept {
    DecodedBssrdfParams p{};

    const float sPi = sigmoidf(raw[0]);
    const float pi0 = dc.piMin + (1.0f - 2.0f * dc.piMin) * sPi;
    const float pi1 = 1.0f - pi0;

    p.lobes[0].weight = pi0;
    p.lobes[0].sigmaX = dc.sigmaMin + softplusf(raw[1]);
    p.lobes[0].sigmaY = dc.sigmaMin + softplusf(raw[2]);
    p.lobes[0].deltaX = dc.deltaMax * std::tanh(raw[3]);

    p.lobes[1].weight = pi1;
    p.lobes[1].sigmaX = dc.sigmaMin + softplusf(raw[4]);
    p.lobes[1].sigmaY = dc.sigmaMin + softplusf(raw[5]);
    p.lobes[1].deltaX = dc.deltaMax * std::tanh(raw[6]);

    for (uint32_t c = 0u; c < 3u; ++c) {
        const float r = sigmoidf(raw[7u + c]);
        const float sBack = sigmoidf(raw[10u + c]);
        const float wFar = sigmoidf(raw[13u + c]);
        p.frontReflectance[c] = r;
        p.backlitTransmittance[c] = (1.0f - r) * sBack;
        p.farLobeFraction[c] = wFar;
    }

    return p;
}

float evalLobePdfDimless(const SpatialLobe& lobe, Vec2 u) noexcept {
    const float sx = std::max(lobe.sigmaX, 1e-4f);
    const float sy = std::max(lobe.sigmaY, 1e-4f);
    const float dx = (u.x - lobe.deltaX) / sx;
    const float dy = u.y / sy;
    const float expo = -0.5f * (dx * dx + dy * dy);
    return (kInvTwoPi / (sx * sy)) * std::exp(expo);
}

float evalMixturePdfDimless(const DecodedBssrdfParams& params, Vec2 u) noexcept {
    return params.lobes[0].weight * evalLobePdfDimless(params.lobes[0], u)
         + params.lobes[1].weight * evalLobePdfDimless(params.lobes[1], u);
}

float evalMixturePdfWorld(const DecodedBssrdfParams& params,
                          Vec2 tangentOffsetWorld,
                          float referenceMfp) noexcept {
    const float d = std::max(referenceMfp, kMinLength);
    const float invD = 1.0f / d;
    return evalMixturePdfDimless(params, tangentOffsetWorld * invD) * (invD * invD);
}

Vec3 evalFrontProfileDimless(const DecodedBssrdfParams& params, Vec2 u) noexcept {
    const float g0 = evalLobePdfDimless(params.lobes[0], u);
    const float g1 = evalLobePdfDimless(params.lobes[1], u);
    Vec3 out{};
    for (uint32_t c = 0u; c < 3u; ++c) {
        const float wf = params.farLobeFraction[c];
        out[c] = params.frontReflectance[c] * ((1.0f - wf) * g0 + wf * g1);
    }
    return out;
}

Vec3 evalChromaticTransmittance(const DecodedBssrdfParams& params,
                                Vec2 tangentOffsetWorld,
                                float referenceMfp,
                                bool isBacklit) noexcept {
    if (isBacklit) {
        return params.backlitTransmittance;
    }
    const float d = std::max(referenceMfp, kMinLength);
    const Vec2 u = tangentOffsetWorld * (1.0f / d);
    const float pdf = std::max(evalMixturePdfDimless(params, u), 1e-12f);
    const Vec3 prof = evalFrontProfileDimless(params, u);
    return prof / pdf;
}

PathTraceSample samplePathTraceSurrogate(const DecodedBssrdfParams& params,
                                         float referenceMfp,
                                         float u0,
                                         float u1,
                                         float u2,
                                         float u3) noexcept {
    PathTraceSample s{};
    const float d = std::max(referenceMfp, kMinLength);

    // Choose lobe k in {0, 1}
    const uint32_t k = (u0 < params.lobes[0].weight) ? 0u : 1u;
    const SpatialLobe& lobe = params.lobes[k];

    // Exact Box-Muller normal sample
    const float uu1 = std::clamp(u1, 1e-7f, 1.0f - 1e-7f);
    const float r = std::sqrt(-2.0f * std::log(uu1));
    const float phi = kTwoPi * u2;
    const Vec2 u{lobe.deltaX + lobe.sigmaX * (r * std::cos(phi)),
                 lobe.sigmaY * (r * std::sin(phi))};

    s.tangentOffsetWorld = u * d;
    const float pdfDimless = std::max(evalMixturePdfDimless(params, u), 1e-12f);
    s.pdfWorld = pdfDimless / (d * d);

    const Vec3 prof = evalFrontProfileDimless(params, u);
    s.frontTransmittance = prof / pdfDimless;
    s.backlitTransmittance = params.backlitTransmittance;

    const float lumFront = std::max(luminance(params.frontReflectance), 1e-5f);
    const float lumBack = std::max(luminance(params.backlitTransmittance), 0.0f);
    s.backlitSelectProb = std::clamp(lumBack / (lumFront + lumBack), 0.0f, 0.95f);
    s.sampleBacklit = (u3 < s.backlitSelectProb);
    return s;
}

RealTimeEvalResult evalRealTimeMode(const DecodedBssrdfParams& params,
                                    float referenceMfp) noexcept {
    const float d = std::max(referenceMfp, kMinLength);
    RealTimeEvalResult r{};
    r.frontReflectance = params.frontReflectance;
    r.backlitTransmittance = params.backlitTransmittance;
    for (uint32_t c = 0u; c < 3u; ++c) {
        const float wf = params.farLobeFraction[c];
        r.lobe0WeightRgb[c] = params.frontReflectance[c] * (1.0f - wf);
        r.lobe1WeightRgb[c] = params.frontReflectance[c] * wf;
    }
    r.lobe0RadiusWorld = {params.lobes[0].sigmaX * d, params.lobes[0].sigmaY * d};
    r.lobe1RadiusWorld = {params.lobes[1].sigmaX * d, params.lobes[1].sigmaY * d};
    r.lobe0ShiftWorld = params.lobes[0].deltaX * d;
    r.lobe1ShiftWorld = params.lobes[1].deltaX * d;
    return r;
}

} // namespace cybssrdf
