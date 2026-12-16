// CySkalyr - core/FastMath.h
// The elementary functions of the platform, as an explicit choice: cyskalyr::fast.
//
//   const f32 a = cyskalyr::sin(x);          // Exact: the same bits everywhere, and at compile time
//   const f32 b = cyskalyr::fast::sin(x);    // Fast: an accuracy, not bits
//
// Determinism is the default of CySkalyr, not an obligation. The functions of core/Math.h return
// the same bits on every compiler, operating system and CPU; they pay for it (1.2 to 8 times the
// C library on x86-64, 2 to 15 times on ARM64, see docs/Validation.md). The functions below are
// the other choice, made call by call, like KernelArithmetic::Fused for the batch kernels:
//
// - at run time they call the C library (std::exp ...), as fast as the platform is, except sin,
//   cos, sinCos and atan2 of an f32: a short polynomial in f64, within 0.61 ulp of the Exact
//   function, faster than most C libraries and inlined (the C library takes |x| > 2^13 and the
//   special values);
// - their result may differ in the last bits from one platform, one compiler or one version of
//   a C library to the next (usually by one unit in the last place; for the polynomials, with or
//   without a fused multiply-add), and from the Exact function;
// - at compile time there is no C library: the Exact function is evaluated, so a constant and
//   the same call at run time may differ in the last bits too.
//
// Use them for what is consumed on the machine that computed it and then forgotten: audio samples,
// what is only drawn (effects, interface, debug shapes), measurements. Keep the functions of
// core/Math.h for anything another machine or another run must reproduce: simulation,
// networking, replays, saved or cooked data, hashes. Both may be mixed freely in one program:
// what must never be mixed is their results in one reproducible computation.
//
// sqrt is not here: the square root of core/Math.h is already the hardware instruction, exact
// and as fast as it gets. The same choice exists for vectors, quaternions and matrices, next to
// the exact function: fast::normalize (linear/Vec3.h, linear/Quat.h), fast::multiply,
// fast::rotate and fast::slerp (linear/Quat.h), fast::multiply (Mat4 by Vec4) and fast::inverse
// (linear/Mat4.h).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/simd/ScalarFma.h"

#include <bit>
#include <cmath>
#include <type_traits>

namespace cyskalyr::fast {

namespace detail {

// ---------------------------------------------------------------------------------------------------
// sin and cos of an f32 by a short polynomial
// ---------------------------------------------------------------------------------------------------
// Within 0.61 ulp of the exact function for |x| <= 2^13 (measured on every f32 of that domain, with
// and without FMA); the C library takes the other arguments. The work is done in f64, which costs
// no more than f32 for one value and needs no compensated steps: x = q pi + r with pi in two pieces
// (q * piece is exact for |q| < 2^14), |r| <= pi/2, sin(x) = (-1)^q sin(r); the sign is applied on
// the bits, so no branch depends on the argument. The multiply-adds are fused where the target
// allows it (simd/ScalarFma.h).

/// sin(r) for |r| <= pi/2: r (1 + r^2 P(r^2)), P minimax for the relative error (2^-27.3). The
/// product keeps the sign of a zero r (r + r^3 P would turn -0 into +0).
[[nodiscard]] CY_FORCEINLINE f64 sinPolynomial(f64 r) noexcept {
    using simd::hardware::mulAdd;
    const f64 z = r * r;
    const f64 p = mulAdd(z * z, mulAdd(z, 0x1.5dc6bdf6ac679p-19, -0x1.9f70b43546a18p-13),
                         mulAdd(z, 0x1.110ed810594eep-7, -0x1.55554bebf6fd0p-3));
    return r * mulAdd(z, p, 1.0);
}
/// v, negated when the integer held in the low bits of `shifted` is odd, rounded to f32.
[[nodiscard]] CY_FORCEINLINE f32 negatedWhenOdd(f64 v, f64 shifted) noexcept {
#if CYSKALYR_SIMD_SSE2
    // A shift and an exclusive or in the vector registers: no round trip through an integer one.
    const __m128d sign = _mm_castsi128_pd(_mm_slli_epi64(_mm_castpd_si128(_mm_set_sd(shifted)), 63));
    return static_cast<f32>(_mm_cvtsd_f64(_mm_xor_pd(_mm_set_sd(v), sign)));
#else
    return static_cast<f32>(std::bit_cast<f64>(std::bit_cast<u64>(v) ^ (std::bit_cast<u64>(shifted) << 63)));
#endif
}
inline constexpr f64 kRoundingShift = 0x1.8p52;     ///< v + 1.5 * 2^52 rounds v to an integer (|v| < 2^51)
inline constexpr f64 kInvPi = 0x1.45f306dc9c883p-2; ///< 1 / pi
inline constexpr f64 kPi1 = 0x1.921fb54440000p+1;   ///< pi to 37 bits: q * kPi1 is exact for |q| < 2^16
inline constexpr f64 kPi2 = 0x1.68c234c4c6629p-38;  ///< pi - kPi1
[[nodiscard]] CY_FORCEINLINE bool inTrigDomain(f32 x) noexcept {
    return 0x1.0p13f >= std::fabs(x); // false for NaN
}
/// For |x| <= 2^13.
[[nodiscard]] CY_FORCEINLINE f32 sinReduced(f32 x) noexcept {
    const f64 xd = static_cast<f64>(x);
    using simd::hardware::mulAdd;
    const f64 shifted = mulAdd(xd, kInvPi, kRoundingShift);
    const f64 q = shifted - kRoundingShift;
    return negatedWhenOdd(sinPolynomial(mulAdd(-q, kPi2, mulAdd(-q, kPi1, xd))), shifted);
}
/// For |x| <= 2^13: cos(x) = sin(x + pi/2) = (-1)^q sin(r), q = round(x / pi + 1/2),
/// r = x - (q - 1/2) pi, with q - 1/2 exact and (q - 1/2) pi_1 exact (52 bits): x minus it is exact
/// when it is small.
[[nodiscard]] CY_FORCEINLINE f32 cosReduced(f32 x) noexcept {
    using simd::hardware::mulAdd;
    const f64 xd = static_cast<f64>(x);
    const f64 shifted = mulAdd(xd, kInvPi, 0.5) + kRoundingShift;
    const f64 half = (shifted - kRoundingShift) - 0.5;
    return negatedWhenOdd(sinPolynomial(mulAdd(-half, kPi2, mulAdd(-half, kPi1, xd))), shifted);
}

// ---------------------------------------------------------------------------------------------------
// atan2 of f32 values by a short polynomial
// ---------------------------------------------------------------------------------------------------
// For finite (y, x), not both zero, within 0.54 ulp of the true value (0.5383 measured on 4
// billion pairs; the same f32 as the Exact function for all but 0.17 % of them); the C library
// takes the rest. The reduction of the exact kernel (core/Math.h, atan2Short) with a
// polynomial of degree 5 in t instead of 9 (relative error 2^-28.7), rounded to f32 without a
// rounding test.

/// atan2 for a = min(|y|, |x|), b = max(|y|, |x|) (in f64) and the octant (1 if |y| > |x|, plus 2
/// if x < 0); in [0, pi].
[[nodiscard]] CY_FORCEINLINE f64 atan2Polynomial(f64 a, f64 b, int octant) noexcept {
    using simd::hardware::mulAdd;
    namespace exact = cyskalyr::detail;
    const int reduction =
        static_cast<int>(a > exact::tables::kTanPiOver16 * b) + static_cast<int>(a > exact::tables::kTan3PiOver16 * b);
    const f64 c = exact::kAtanShortC[reduction];
    const f64 t = mulAdd(-c, b, a) / mulAdd(c, a, b);
    const f64 z = t * t;
    const f64 p = mulAdd(z, mulAdd(z, -0x1.14039aaf4864ep-3, 0x1.9939d4c54b503p-3), -0x1.55550612951cfp-2);
    const f64 v = mulAdd(t * z, p, t);
    const int index = reduction + 3 * octant;
    return mulAdd(exact::kAtan2Octants.sign[index], v, exact::kAtan2Octants.offset[index]);
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Trigonometry
// ---------------------------------------------------------------------------------------------------
/// f32: a polynomial for |x| <= 2^13 (at most 0.61 ulp), the C library beyond.
template <Real T> [[nodiscard]] constexpr T sin(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::sin(x);
    }
    if constexpr (std::is_same_v<T, f32>) {
        if (detail::inTrigDomain(x)) {
            return detail::sinReduced(x);
        }
    }
    return std::sin(x);
}
/// f32: a polynomial for |x| <= 2^13 (at most 0.61 ulp), the C library beyond.
template <Real T> [[nodiscard]] constexpr T cos(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::cos(x);
    }
    if constexpr (std::is_same_v<T, f32>) {
        if (detail::inTrigDomain(x)) {
            return detail::cosReduced(x);
        }
    }
    return std::cos(x);
}
/// Both at once: sin(x) and cos(x) above (for f64, two calls to the C library: it has no portable
/// combined function).
template <Real T> [[nodiscard]] constexpr SinCos<T> sinCos(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::sinCos(x);
    }
    if constexpr (std::is_same_v<T, f32>) {
        if (detail::inTrigDomain(x)) {
            return {detail::sinReduced(x), detail::cosReduced(x)};
        }
    }
    return {std::sin(x), std::cos(x)};
}
template <Real T> [[nodiscard]] constexpr T tan(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::tan(x);
    }
    return std::tan(x);
}
template <Real T> [[nodiscard]] constexpr T asin(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::asin(x);
    }
    return std::asin(x);
}
template <Real T> [[nodiscard]] constexpr T acos(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::acos(x);
    }
    return std::acos(x);
}
template <Real T> [[nodiscard]] constexpr T atan(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::atan(x);
    }
    return std::atan(x);
}
/// f32: a polynomial for finite arguments not both zero (within 0.54 ulp), the C library otherwise.
template <Real T> [[nodiscard]] constexpr T atan2(T y, T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::atan2(y, x);
    }
    if constexpr (std::is_same_v<T, f32>) {
        // min, max and the octant on the bits of |y| and |x|; one test: max finite and not zero.
        const u32 bitsY = std::bit_cast<u32>(y) & 0x7fffffffu;
        const u32 bitsX = std::bit_cast<u32>(x) & 0x7fffffffu;
        const bool steep = bitsY > bitsX;
        const u32 high = steep ? bitsY : bitsX;
        const u32 low = steep ? bitsX : bitsY;
        if (0x7f7fffffu > high - 1u) {
            const f64 r = detail::atan2Polynomial(
                static_cast<f64>(std::bit_cast<f32>(low)), static_cast<f64>(std::bit_cast<f32>(high)),
                static_cast<int>(steep) + 2 * static_cast<int>(std::bit_cast<u32>(x) >> 31));
            // r >= 0: the sign of y is or-ed into its bits.
            return std::bit_cast<f32>(std::bit_cast<u32>(static_cast<f32>(r)) | (std::bit_cast<u32>(y) & 0x80000000u));
        }
    }
    return std::atan2(y, x);
}
template <Real T> [[nodiscard]] constexpr T tanh(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::tanh(x);
    }
    return std::tanh(x);
}

// ---------------------------------------------------------------------------------------------------
// Exponentials, logarithms, powers
// ---------------------------------------------------------------------------------------------------
template <Real T> [[nodiscard]] constexpr T exp(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::exp(x);
    }
    return std::exp(x);
}
template <Real T> [[nodiscard]] constexpr T exp2(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::exp2(x);
    }
    return std::exp2(x);
}
template <Real T> [[nodiscard]] constexpr T log(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::log(x);
    }
    return std::log(x);
}
template <Real T> [[nodiscard]] constexpr T log2(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::log2(x);
    }
    return std::log2(x);
}
template <Real T> [[nodiscard]] constexpr T log10(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::log10(x);
    }
    return std::log10(x);
}
template <Real T> [[nodiscard]] constexpr T log1p(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::log1p(x);
    }
    return std::log1p(x);
}
template <Real T> [[nodiscard]] constexpr T pow(T x, T y) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::pow(x, y);
    }
    return std::pow(x, y);
}
template <Real T> [[nodiscard]] constexpr T cbrt(T x) noexcept {
    if (std::is_constant_evaluated()) {
        return cyskalyr::cbrt(x);
    }
    return std::cbrt(x);
}

} // namespace cyskalyr::fast
