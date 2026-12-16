// CySkalyr - simd/SinLanes.h
// The sine of the four lanes of a Float4 whose values are at most kSinLanesLimit in magnitude,
// evaluated in f64 lanes: each lane gets the bits of cyskalyr::sin(f32) (core/Math.h) for its
// value, on every backend. Used by slerp(Quat), which needs three sines at once.
//
// First the short kernel of sin(f32) and its rounding test, lane-wise, with the same operations:
// for |x| below pi/2 its reduction leaves the argument unchanged (q = 0), so each lane holds the
// f64 value of the scalar short kernel, and when the test passes in every lane (and every lane is
// below pi/2) the four f32 roundings are the scalar results. Zeros keep their sign (the kernel
// runs on |x| and the sign is put back on the bits, as the operations are symmetric).
//
// Otherwise the earlier algorithm, with the same operations as the scalar function, without its
// branches: in this range the reduction constant k is 0 or 1, so both the sine and the cosine
// kernel are evaluated and k selects one. Below pi/4 the reduction leaves the argument unchanged
// (x - 0 * c == x), and the arguments that sin(f32) returns unchanged (|x| < 2^-12) come out of the
// sine kernel unchanged too: checked on all the f32 values of [-kSinLanesLimit, kSinLanesLimit].
//
// - x64: two f64 lanes per SSE2 register, four with AVX (__AVX__).
// - ARM64: two f64 lanes per NEON register.
// - CYSKALYR_SIMD_FORCE_SCALAR and other targets: cyskalyr::sin per lane.
//
// Not a public interface.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Math.h"
#include "cyskalyr/simd/Float4.h"

#if CYSKALYR_SIMD_SSE2 && defined(__AVX__)
#include <immintrin.h>
#endif

namespace cyskalyr::simd {

/// Largest magnitude sinLanes accepts (the reduction constant stays 0 or 1 below 3 pi / 4).
inline constexpr f32 kSinLanesLimit = 2.25f;

namespace f64lanes {

namespace tables = cyskalyr::detail::tables;

/// The short kernel's domain: the largest f32 below pi/2, where halfTurns gives q = 0.
inline constexpr f64 kShortLimit = 0x1.921fb4p+0;
/// Its rounding test as integer lane operations: (bits + offset) & mask > floor (core/Math.h,
/// roundsToF32Safely, with the margin of the scalar sin).
inline constexpr i64 kShortOffset = static_cast<i64>(cyskalyr::detail::kShortTrigMargin) - (i64{1} << 28);
inline constexpr i64 kShortMask = (i64{1} << 29) - 1;
inline constexpr i64 kShortFloor = 2 * static_cast<i64>(cyskalyr::detail::kShortTrigMargin);

#if CYSKALYR_SIMD_SSE2 && defined(__AVX__)

[[nodiscard]] CY_FORCEINLINE __m256d hornerLanes(const f64* c, int count, __m256d z) noexcept {
    __m256d result = _mm256_set1_pd(c[count - 1]);
    for (int i = count - 2; i >= 0; --i) {
        result = _mm256_add_pd(_mm256_set1_pd(c[i]), _mm256_mul_pd(z, result));
    }
    return result;
}

/// a * b + c: fused where the target has FMA (the short kernel only has to stay within its bound).
[[nodiscard]] CY_FORCEINLINE __m256d mulAdd(__m256d a, __m256d b, __m256d c) noexcept {
#if defined(__FMA__) || (defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__))
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

[[nodiscard]] CY_FORCEINLINE __m256d sinShort(__m256d r) noexcept {
    const f64* c = cyskalyr::detail::kSinShortCoefficients;
    const auto k = [c](int i) { return _mm256_set1_pd(c[i]); };
    const __m256d z = _mm256_mul_pd(r, r);
    const __m256d z2 = _mm256_mul_pd(z, z);
    const __m256d low = mulAdd(z2, mulAdd(z, k(3), k(2)), mulAdd(z, k(1), k(0)));
    const __m256d high = mulAdd(z2, k(6), mulAdd(z, k(5), k(4)));
    const __m256d p = mulAdd(_mm256_mul_pd(z2, z2), high, low);
    return mulAdd(_mm256_mul_pd(r, z), p, r);
}

/// True when the rounding test passes in every lane.
[[nodiscard]] CY_FORCEINLINE bool roundSafely(__m256d y) noexcept {
#if defined(__AVX2__)
    const __m256i low = _mm256_and_si256(_mm256_add_epi64(_mm256_castpd_si256(y), _mm256_set1_epi64x(kShortOffset)),
                                         _mm256_set1_epi64x(kShortMask));
    const __m256i fail = _mm256_cmpgt_epi64(_mm256_set1_epi64x(kShortFloor + 1), low);
    return _mm256_testz_si256(fail, fail) != 0;
#else
    const __m128i offset = _mm_set1_epi64x(kShortOffset);
    const __m128i mask = _mm_set1_epi64x(kShortMask);
    const __m128i floor = _mm_set1_epi64x(kShortFloor + 1); // the masked values fit the low 32 bits
    const __m128i lowA = _mm_and_si128(_mm_add_epi64(_mm256_castsi256_si128(_mm256_castpd_si256(y)), offset), mask);
    const __m128i lowB = _mm_and_si128(_mm_add_epi64(_mm256_extractf128_si256(_mm256_castpd_si256(y), 1), offset), mask);
    return _mm_movemask_epi8(_mm_or_si128(_mm_cmpgt_epi32(floor, lowA), _mm_cmpgt_epi32(floor, lowB))) == 0;
#endif
}

[[nodiscard]] CY_NOINLINE inline __m128 sinLanesEarlier(__m128 x) noexcept {
    const __m256d sign = _mm256_set1_pd(-0.0);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d xd = _mm256_cvtps_pd(x);
    const __m256d ax = _mm256_andnot_pd(sign, xd);
    const __m256d scaled = _mm256_add_pd(_mm256_mul_pd(ax, _mm256_set1_pd(tables::kTwoOverPiF64)), _mm256_set1_pd(0.5));
    const __m256d odd = _mm256_cmp_pd(scaled, one, _CMP_GE_OQ);
    const __m256d k = _mm256_and_pd(odd, one);
    const __m256d r = _mm256_sub_pd(_mm256_sub_pd(_mm256_sub_pd(ax, _mm256_mul_pd(k, _mm256_set1_pd(tables::kPio2_1))),
                                                  _mm256_mul_pd(k, _mm256_set1_pd(tables::kPio2_2))),
                                    _mm256_mul_pd(k, _mm256_set1_pd(tables::kPio2_3)));
    const __m256d z = _mm256_mul_pd(r, r);
    const __m256d sine = _mm256_add_pd(r, _mm256_mul_pd(_mm256_mul_pd(r, z), hornerLanes(tables::kSinCoefficients, 6, z)));
    const __m256d cosine = _mm256_add_pd(
        one, _mm256_mul_pd(z, _mm256_add_pd(_mm256_set1_pd(-0.5), _mm256_mul_pd(z, hornerLanes(tables::kCosCoefficients, 6, z)))));
    const __m256d value = _mm256_blendv_pd(sine, cosine, odd);
    return _mm256_cvtpd_ps(_mm256_xor_pd(value, _mm256_and_pd(sign, xd)));
}

[[nodiscard]] CY_FORCEINLINE __m128 sinLanes(__m128 x) noexcept {
    const __m256d sign = _mm256_set1_pd(-0.0);
    const __m256d xd = _mm256_cvtps_pd(x);
    const __m256d ax = _mm256_andnot_pd(sign, xd);
    const __m256d y = sinShort(ax);
    const bool inDomain = _mm256_movemask_pd(_mm256_cmp_pd(ax, _mm256_set1_pd(kShortLimit), _CMP_LE_OQ)) == 0xf;
    if (inDomain && roundSafely(y)) {
        return _mm256_cvtpd_ps(_mm256_xor_pd(y, _mm256_and_pd(sign, xd)));
    }
    return sinLanesEarlier(x);
}

#elif CYSKALYR_SIMD_SSE2

[[nodiscard]] CY_FORCEINLINE __m128d hornerLanes(const f64* c, int count, __m128d z) noexcept {
    __m128d result = _mm_set1_pd(c[count - 1]);
    for (int i = count - 2; i >= 0; --i) {
        result = _mm_add_pd(_mm_set1_pd(c[i]), _mm_mul_pd(z, result));
    }
    return result;
}

[[nodiscard]] CY_FORCEINLINE __m128d sinHalf(__m128d xd) noexcept {
    const __m128d sign = _mm_set1_pd(-0.0);
    const __m128d one = _mm_set1_pd(1.0);
    const __m128d ax = _mm_andnot_pd(sign, xd);
    const __m128d scaled = _mm_add_pd(_mm_mul_pd(ax, _mm_set1_pd(tables::kTwoOverPiF64)), _mm_set1_pd(0.5));
    const __m128d odd = _mm_cmpge_pd(scaled, one);
    const __m128d k = _mm_and_pd(odd, one);
    const __m128d r = _mm_sub_pd(
        _mm_sub_pd(_mm_sub_pd(ax, _mm_mul_pd(k, _mm_set1_pd(tables::kPio2_1))), _mm_mul_pd(k, _mm_set1_pd(tables::kPio2_2))),
        _mm_mul_pd(k, _mm_set1_pd(tables::kPio2_3)));
    const __m128d z = _mm_mul_pd(r, r);
    const __m128d sine = _mm_add_pd(r, _mm_mul_pd(_mm_mul_pd(r, z), hornerLanes(tables::kSinCoefficients, 6, z)));
    const __m128d cosine =
        _mm_add_pd(one, _mm_mul_pd(z, _mm_add_pd(_mm_set1_pd(-0.5), _mm_mul_pd(z, hornerLanes(tables::kCosCoefficients, 6, z)))));
    const __m128d value = _mm_or_pd(_mm_and_pd(odd, cosine), _mm_andnot_pd(odd, sine));
    return _mm_xor_pd(value, _mm_and_pd(sign, xd));
}

[[nodiscard]] CY_FORCEINLINE __m128d sinShort(__m128d r) noexcept {
    const f64* c = cyskalyr::detail::kSinShortCoefficients;
    const auto k = [c](int i) { return _mm_set1_pd(c[i]); };
    const __m128d z = _mm_mul_pd(r, r);
    const __m128d z2 = _mm_mul_pd(z, z);
    const __m128d low = _mm_add_pd(_mm_add_pd(k(0), _mm_mul_pd(z, k(1))), _mm_mul_pd(z2, _mm_add_pd(k(2), _mm_mul_pd(z, k(3)))));
    const __m128d high = _mm_add_pd(_mm_add_pd(k(4), _mm_mul_pd(z, k(5))), _mm_mul_pd(z2, k(6)));
    const __m128d p = _mm_add_pd(low, _mm_mul_pd(_mm_mul_pd(z2, z2), high));
    return _mm_add_pd(r, _mm_mul_pd(_mm_mul_pd(r, z), p));
}

/// Lanes (as 32-bit masks) where the rounding test fails or the argument is outside the domain.
[[nodiscard]] CY_FORCEINLINE __m128i shortFailures(__m128d ax, __m128d y) noexcept {
    const __m128i low = _mm_and_si128(_mm_add_epi64(_mm_castpd_si128(y), _mm_set1_epi64x(kShortOffset)), _mm_set1_epi64x(kShortMask));
    const __m128i fail = _mm_cmpgt_epi32(_mm_set1_epi64x(kShortFloor + 1), low); // the masked values fit the low 32 bits
    return _mm_or_si128(fail, _mm_castpd_si128(_mm_cmpnle_pd(ax, _mm_set1_pd(kShortLimit))));
}

[[nodiscard]] CY_NOINLINE inline __m128 sinLanesEarlier(__m128 x) noexcept {
    const __m128 low = _mm_cvtpd_ps(sinHalf(_mm_cvtps_pd(x)));
    const __m128 high = _mm_cvtpd_ps(sinHalf(_mm_cvtps_pd(_mm_movehl_ps(x, x))));
    return _mm_movelh_ps(low, high);
}

[[nodiscard]] CY_FORCEINLINE __m128 sinLanes(__m128 x) noexcept {
    const __m128d sign = _mm_set1_pd(-0.0);
    const __m128d xa = _mm_cvtps_pd(x);
    const __m128d xb = _mm_cvtps_pd(_mm_movehl_ps(x, x));
    const __m128d aa = _mm_andnot_pd(sign, xa);
    const __m128d ab = _mm_andnot_pd(sign, xb);
    const __m128d ya = sinShort(aa);
    const __m128d yb = sinShort(ab);
    if (_mm_movemask_epi8(_mm_or_si128(shortFailures(aa, ya), shortFailures(ab, yb))) == 0) {
        return _mm_movelh_ps(_mm_cvtpd_ps(_mm_xor_pd(ya, _mm_and_pd(sign, xa))), _mm_cvtpd_ps(_mm_xor_pd(yb, _mm_and_pd(sign, xb))));
    }
    return sinLanesEarlier(x);
}

#elif CYSKALYR_SIMD_NEON

[[nodiscard]] CY_FORCEINLINE float64x2_t hornerLanes(const f64* c, int count, float64x2_t z) noexcept {
    float64x2_t result = vdupq_n_f64(c[count - 1]);
    for (int i = count - 2; i >= 0; --i) {
        result = vaddq_f64(vdupq_n_f64(c[i]), vmulq_f64(z, result));
    }
    return result;
}

[[nodiscard]] CY_FORCEINLINE float64x2_t sinHalf(float64x2_t xd) noexcept {
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t ax = vabsq_f64(xd);
    const float64x2_t scaled = vaddq_f64(vmulq_f64(ax, vdupq_n_f64(tables::kTwoOverPiF64)), vdupq_n_f64(0.5));
    const uint64x2_t odd = vcgeq_f64(scaled, one);
    const float64x2_t k = vreinterpretq_f64_u64(vandq_u64(odd, vreinterpretq_u64_f64(one)));
    const float64x2_t r = vsubq_f64(
        vsubq_f64(vsubq_f64(ax, vmulq_f64(k, vdupq_n_f64(tables::kPio2_1))), vmulq_f64(k, vdupq_n_f64(tables::kPio2_2))),
        vmulq_f64(k, vdupq_n_f64(tables::kPio2_3)));
    const float64x2_t z = vmulq_f64(r, r);
    const float64x2_t sine = vaddq_f64(r, vmulq_f64(vmulq_f64(r, z), hornerLanes(tables::kSinCoefficients, 6, z)));
    const float64x2_t cosine =
        vaddq_f64(one, vmulq_f64(z, vaddq_f64(vdupq_n_f64(-0.5), vmulq_f64(z, hornerLanes(tables::kCosCoefficients, 6, z)))));
    const float64x2_t value = vbslq_f64(odd, cosine, sine);
    const uint64x2_t signBits = vandq_u64(vreinterpretq_u64_f64(xd), vdupq_n_u64(0x8000000000000000ull));
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(value), signBits));
}

[[nodiscard]] CY_FORCEINLINE float64x2_t sinShort(float64x2_t r) noexcept {
    const f64* c = cyskalyr::detail::kSinShortCoefficients;
    const auto k = [c](int i) { return vdupq_n_f64(c[i]); };
    const float64x2_t z = vmulq_f64(r, r);
    const float64x2_t z2 = vmulq_f64(z, z);
    const float64x2_t low = vaddq_f64(vaddq_f64(k(0), vmulq_f64(z, k(1))), vmulq_f64(z2, vaddq_f64(k(2), vmulq_f64(z, k(3)))));
    const float64x2_t high = vaddq_f64(vaddq_f64(k(4), vmulq_f64(z, k(5))), vmulq_f64(z2, k(6)));
    const float64x2_t p = vaddq_f64(low, vmulq_f64(vmulq_f64(z2, z2), high));
    return vaddq_f64(r, vmulq_f64(vmulq_f64(r, z), p));
}

/// Lanes (all ones) where the rounding test fails or the argument is outside the domain.
[[nodiscard]] CY_FORCEINLINE uint64x2_t shortFailures(float64x2_t ax, float64x2_t y) noexcept {
    const uint64x2_t low = vandq_u64(vaddq_u64(vreinterpretq_u64_f64(y), vdupq_n_u64(static_cast<u64>(kShortOffset))),
                                     vdupq_n_u64(static_cast<u64>(kShortMask)));
    const uint64x2_t fail = vcleq_u64(low, vdupq_n_u64(static_cast<u64>(kShortFloor)));
    const uint64x2_t inDomain = vcleq_f64(ax, vdupq_n_f64(kShortLimit)); // false for NaN
    return vorrq_u64(fail, vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(inDomain))));
}

[[nodiscard]] CY_NOINLINE inline float32x4_t sinLanesEarlier(float32x4_t x) noexcept {
    const float32x2_t low = vcvt_f32_f64(sinHalf(vcvt_f64_f32(vget_low_f32(x))));
    return vcvt_high_f32_f64(low, sinHalf(vcvt_high_f64_f32(x)));
}

[[nodiscard]] CY_FORCEINLINE float32x4_t sinLanes(float32x4_t x) noexcept {
    const float64x2_t xa = vcvt_f64_f32(vget_low_f32(x));
    const float64x2_t xb = vcvt_high_f64_f32(x);
    const float64x2_t aa = vabsq_f64(xa);
    const float64x2_t ab = vabsq_f64(xb);
    const float64x2_t ya = sinShort(aa);
    const float64x2_t yb = sinShort(ab);
    if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(shortFailures(aa, ya), shortFailures(ab, yb)))) == 0) {
        const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ull);
        const float64x2_t sa = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(ya), vandq_u64(vreinterpretq_u64_f64(xa), sign)));
        const float64x2_t sb = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(yb), vandq_u64(vreinterpretq_u64_f64(xb), sign)));
        return vcvt_high_f32_f64(vcvt_f32_f64(sa), sb);
    }
    return sinLanesEarlier(x);
}

#endif

} // namespace f64lanes

/// sin of each lane, |lane| <= kSinLanesLimit: the bits of cyskalyr::sin(f32) in every lane.
[[nodiscard]] CY_FORCEINLINE Float4 sinLanes(Float4 x) noexcept {
#if CYSKALYR_SIMD_SSE2 || CYSKALYR_SIMD_NEON
    return Float4{f64lanes::sinLanes(x.v)};
#else
    return set(cyskalyr::sin(get<0>(x)), cyskalyr::sin(get<1>(x)), cyskalyr::sin(get<2>(x)), cyskalyr::sin(get<3>(x)));
#endif
}

} // namespace cyskalyr::simd
