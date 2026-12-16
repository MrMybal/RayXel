// CySkalyr - simd/Estimate.h
// The reciprocal square root estimate of the CPU, refined by Newton-Raphson, for the code of
// cyskalyr::fast only (fast::normalize): the estimate instructions differ from one CPU vendor to
// the next, so their results are an accuracy, not bits. The exact code never uses them
// (simd/Float4.h: one IEEE operation per lane).
//
// - x64: RSQRTPS (relative error at most 1.5 x 2^-12) and one Newton-Raphson step.
// - ARM64: FRSQRTE (2^-8) and two FRSQRTS steps.
// - CYSKALYR_SIMD_FORCE_SCALAR and other targets: 1 / sqrt(x), two correctly rounded operations.
//
// Relative error below 4 x 2^-23 for positive normal x: about 1.7 x 2^-23 left by the Newton-
// Raphson step from the documented bound of the x64 estimate, plus the roundings of the step.
//
// Not a public interface.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/simd/Float4.h"

namespace cyskalyr::simd::hardware {

/// 1 / sqrt(x) in every lane, refined estimate.
[[nodiscard]] CY_FORCEINLINE Float4 rsqrtRefined(Float4 x) noexcept {
#if CYSKALYR_SIMD_SSE2
    const __m128 r = _mm_rsqrt_ps(x.v);
    // r (3 - x r^2) / 2
    const __m128 xrr = _mm_mul_ps(_mm_mul_ps(x.v, r), r);
    return Float4{_mm_mul_ps(_mm_mul_ps(_mm_set1_ps(0.5f), r), _mm_sub_ps(_mm_set1_ps(3.0f), xrr))};
#elif CYSKALYR_SIMD_NEON
    float32x4_t r = vrsqrteq_f32(x.v);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x.v, r), r));
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x.v, r), r));
    return Float4{r};
#else
    return splat(1.0f) / sqrt(x);
#endif
}

} // namespace cyskalyr::simd::hardware
