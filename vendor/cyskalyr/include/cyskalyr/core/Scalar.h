// CySkalyr - Scalar.h
// Scalar building blocks: classification, min / max / clamp, rounding, interpolation, remapping.
//
// - Everything is constexpr and gives the same bits at compile time and at run time, on every
//   compiler and CPU (only IEEE-exact operations are used; no call into the C math library except
//   std::fmod, which is exact by definition).
// - Rounding functions follow IEEE-754 / C semantics, signed zeros included.
// - NaN: min / max / clamp return their second operand when a comparison involves NaN, like the
//   SSE instructions (min(NaN, 1) == 1, min(1, NaN) is NaN). Use clampFinite() on a value that comes
//   from outside, or isNaN() to filter inputs.
// - Implementation rule for every CySkalyr header: ordered floating-point comparisons are written
//   with > and >= only (b > a rather than a < b). MSVC 19.4x evaluates < and <= to TRUE when an
//   operand is NaN during constant evaluation; > and >= are evaluated correctly everywhere. The
//   compile-time NaN checks of tests/Contracts.cpp guard this rule.
// - NaN in constant expressions: Clang refuses to constant-evaluate an arithmetic operation whose
//   result is NaN. Functions that classify or round (isNaN, trunc, floor, ceil, round, fmod, min,
//   max, clamp, the wrap* family) return NaN without computing with it and are usable with NaN at
//   compile time on every compiler; functions that are plain arithmetic (lerp, fract, remap...)
//   are not on Clang, as any `nan + 1` written by hand.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/detail/FloatBits.h"
#include "cyskalyr/simd/ScalarRounding.h"

#include "cysokl/diag/Assert.h"

#include <bit>
#include <cmath>
#include <concepts>
#include <limits>
#include <type_traits>

namespace cyskalyr {

template <typename T>
concept Arithmetic = std::is_arithmetic_v<T> && !std::same_as<T, bool>;

// ---------------------------------------------------------------------------------------------------
// Classification and sign
// ---------------------------------------------------------------------------------------------------
template <Real T> [[nodiscard]] constexpr bool isNaN(T x) noexcept {
    return x != x;
}

template <Real T> [[nodiscard]] constexpr bool isInf(T x) noexcept {
    return (detail::toBits(x) & ~detail::FloatBits<T>::kSignMask) == detail::FloatBits<T>::kExponentMask;
}

template <Real T> [[nodiscard]] constexpr bool isFinite(T x) noexcept {
    return (detail::toBits(x) & detail::FloatBits<T>::kExponentMask) != detail::FloatBits<T>::kExponentMask;
}

/// True when the sign bit is set (-0.0 and negative NaN included).
template <Real T> [[nodiscard]] constexpr bool signBit(T x) noexcept {
    return (detail::toBits(x) & detail::FloatBits<T>::kSignMask) != 0;
}

template <Real T> [[nodiscard]] constexpr T abs(T x) noexcept {
    return detail::fromBits<T>(detail::toBits(x) & ~detail::FloatBits<T>::kSignMask);
}

template <std::signed_integral T> [[nodiscard]] constexpr T abs(T x) noexcept {
    return x < 0 ? static_cast<T>(-x) : x;
}

/// Magnitude of `magnitude` with the sign of `sign`.
template <Real T> [[nodiscard]] constexpr T copySign(T magnitude, T sign) noexcept {
    using Bits = detail::FloatBits<T>;
    return detail::fromBits<T>((detail::toBits(magnitude) & ~Bits::kSignMask) |
                               (detail::toBits(sign) & Bits::kSignMask));
}

/// -1, 0 or +1 (0 for zero and for NaN).
template <Arithmetic T>
    requires std::is_signed_v<T>
[[nodiscard]] constexpr T sign(T x) noexcept {
    return static_cast<T>(static_cast<int>(x > T{}) - static_cast<int>(T{} > x));
}

// ---------------------------------------------------------------------------------------------------
// min / max / clamp. The names are parenthesised so that <windows.h>'s min / max macros cannot
// break the declarations.
// ---------------------------------------------------------------------------------------------------
template <Arithmetic T> [[nodiscard]] constexpr T(min)(T a, T b) noexcept {
    return b > a ? a : b;
}

template <Arithmetic T> [[nodiscard]] constexpr T(max)(T a, T b) noexcept {
    return a > b ? a : b;
}

template <Arithmetic T> [[nodiscard]] constexpr T(min)(T a, T b, T c) noexcept {
    return (min)((min)(a, b), c);
}

template <Arithmetic T> [[nodiscard]] constexpr T(max)(T a, T b, T c) noexcept {
    return (max)((max)(a, b), c);
}

/// `value` limited to [low, high]. Requires low <= high. clamp(NaN, low, high) is `low`.
template <Arithmetic T> [[nodiscard]] constexpr T clamp(T value, T low, T high) noexcept {
    CY_ASSERT_MSG(!(low > high), "clamp: empty range");
    return (min)((max)(value, low), high);
}

/// `value` limited to [low, high], for a value that comes from outside (a network message, a file, a
/// setting): NaN gives `fallback`, which is returned as it is, and an infinity gives the nearer
/// bound. The result is therefore finite as soon as the bounds and `fallback` are. (std::clamp lets
/// NaN through.) Requires low <= high.
template <Real T> [[nodiscard]] constexpr T clampFinite(T value, T low, T high, T fallback) noexcept {
    // NaN is recognised by its bits: a file compiled with fast math folds value != value to false.
    const bool notANumber = (detail::toBits(value) & ~detail::FloatBits<T>::kSignMask) > detail::FloatBits<T>::kExponentMask;
    return notANumber ? fallback : clamp(value, low, high);
}

/// `value` limited to [0, 1].
template <Real T> [[nodiscard]] constexpr T saturate(T value) noexcept {
    return (min)((max)(value, T(0)), T(1));
}

template <Arithmetic T> [[nodiscard]] constexpr T square(T x) noexcept {
    return x * x;
}

template <Arithmetic T> [[nodiscard]] constexpr T cube(T x) noexcept {
    return x * x * x;
}

// ---------------------------------------------------------------------------------------------------
// Rounding (IEEE-754 semantics, exact, signed zeros preserved)
// ---------------------------------------------------------------------------------------------------
/// Rounds toward zero.
template <Real T> [[nodiscard]] constexpr T trunc(T x) noexcept {
    using Bits = detail::FloatBits<T>;
    if (!(Bits::kIntegerThreshold > abs(x))) {
        return x; // already an integer, infinite or NaN
    }
    return copySign(static_cast<T>(static_cast<typename Bits::Int>(x)), x);
}

/// Largest integer <= x.
template <Real T> [[nodiscard]] constexpr T floor(T x) noexcept {
    const T t = trunc(x);
    return t > x ? t - T(1) : t;
}

/// Smallest integer >= x.
template <Real T> [[nodiscard]] constexpr T ceil(T x) noexcept {
    const T t = trunc(x);
    return x > t ? t + T(1) : t;
}

/// Nearest integer, halfway cases away from zero (like std::round).
template <Real T> [[nodiscard]] constexpr T round(T x) noexcept {
    if (!(detail::FloatBits<T>::kIntegerThreshold > abs(x))) {
        return x; // already an integer, infinite or NaN (no arithmetic on NaN: see the file header)
    }
    const T t = trunc(x);
    return abs(x - t) >= T(0.5) ? t + copySign(T(1), x) : t;
}

/// Nearest integer, halfway cases to the even integer (IEEE default, like std::nearbyint).
template <Real T> [[nodiscard]] constexpr T roundEven(T x) noexcept {
    if (!(detail::FloatBits<T>::kIntegerThreshold > abs(x))) {
        return x;
    }
    const T t = trunc(x);
    const T d = abs(x - t);
    if (T(0.5) > d) {
        return t;
    }
    if (d > T(0.5)) {
        return t + copySign(T(1), x);
    }
    const T half = t * T(0.5);
    return trunc(half) == half ? t : t + copySign(T(1), x); // tie: keep t when it is even
}

/// x - floor(x), in [0, 1). (fract(-0.25) == 0.75; a tiny negative x can round up to 1.)
template <Real T> [[nodiscard]] constexpr T fract(T x) noexcept {
    return x - floor(x);
}

// ---------------------------------------------------------------------------------------------------
// Rounding to an integer
// ---------------------------------------------------------------------------------------------------
// Each function below gives the value of its namesake above as an integer, in one conversion: it
// does not build the rounded floating-point value first (a second conversion and a sign copy that
// only matter when the result stays a float). Same values as the namesake followed by a cast.
//
// The i64 functions are defined for every input: values beyond the range of an i64 saturate at its
// ends (infinities included) and NaN gives 0, on every compiler and CPU. (The plain conversion of
// such a value is undefined in C++ and gives different results on x86 and on ARM.)
//
// They are written without a branch: the range test selects values instead of jumping, so that a
// loop over an array still vectorises where the CPU converts vectors of floats to integers
// (AVX-512). On ARM64 one instruction does the whole work, saturation and NaN included: it is
// used at run time (simd/ScalarRounding.h), and the code below is the compile-time path.
namespace detail {

/// 2^63: every T of magnitude below this value truncates to an i64.
template <Real T> inline constexpr T kI64Range = T(9223372036854775808.0);

/// What a value outside (-2^63, 2^63) becomes: an end of the range, 0 for NaN.
template <Real T> [[nodiscard]] constexpr i64 saturatedI64(T x) noexcept {
    return x >= kI64Range<T> ? (std::numeric_limits<i64>::max)()
                             : (-kI64Range<T> >= x ? (std::numeric_limits<i64>::min)() : i64{0});
}

} // namespace detail

/// trunc(x) as an i64 (toward zero). Saturates; 0 for NaN.
template <Real T> [[nodiscard]] constexpr i64 truncToI64(T x) noexcept {
#if CYSKALYR_HARDWARE_I64_ROUNDING
    if (!std::is_constant_evaluated()) {
        return simd::hardware::truncToI64(static_cast<f64>(x)); // one instruction; an f32 widens exactly
    }
#endif
    const bool fits = detail::kI64Range<T> > abs(x);
    const i64 t = static_cast<i64>(fits ? x : T(0));
    return fits ? t : detail::saturatedI64(x);
}

/// floor(x) as an i64. Saturates; 0 for NaN.
template <Real T> [[nodiscard]] constexpr i64 floorToI64(T x) noexcept {
#if CYSKALYR_HARDWARE_I64_ROUNDING
    if (!std::is_constant_evaluated()) {
        return simd::hardware::floorToI64(static_cast<f64>(x)); // one instruction; an f32 widens exactly
    }
#endif
    const bool fits = detail::kI64Range<T> > abs(x);
    const T value = fits ? x : T(0);
    const i64 t = static_cast<i64>(value);
    // t is trunc(value), which T holds: the conversion back is exact.
    const i64 floored = t - static_cast<i64>(static_cast<T>(t) > value);
    return fits ? floored : detail::saturatedI64(x);
}

/// ceil(x) as an i64. Saturates; 0 for NaN.
template <Real T> [[nodiscard]] constexpr i64 ceilToI64(T x) noexcept {
#if CYSKALYR_HARDWARE_I64_ROUNDING
    if (!std::is_constant_evaluated()) {
        return simd::hardware::ceilToI64(static_cast<f64>(x)); // one instruction; an f32 widens exactly
    }
#endif
    const bool fits = detail::kI64Range<T> > abs(x);
    const T value = fits ? x : T(0);
    const i64 t = static_cast<i64>(value);
    const i64 raised = t + static_cast<i64>(value > static_cast<T>(t));
    return fits ? raised : detail::saturatedI64(x);
}

/// round(x) as an i64 (halfway cases away from zero). Saturates; 0 for NaN.
template <Real T> [[nodiscard]] constexpr i64 roundToI64(T x) noexcept {
#if CYSKALYR_HARDWARE_I64_ROUNDING
    if (!std::is_constant_evaluated()) {
        return simd::hardware::roundToI64(static_cast<f64>(x)); // one instruction; an f32 widens exactly
    }
#endif
    const bool fits = detail::kI64Range<T> > abs(x);
    const T value = fits ? x : T(0);
    const i64 t = static_cast<i64>(value);
    const T fraction = value - static_cast<T>(t); // exact, in (-1, 1), with the sign of x
    const i64 rounded = t + static_cast<i64>(fraction >= T(0.5)) - static_cast<i64>(T(-0.5) >= fraction);
    return fits ? rounded : detail::saturatedI64(x);
}

// The i32 functions require the result to fit (asserted in debug builds), as before 0.7.0: they
// convert once, with no range test at all.

/// floor(x) as an i32. Requires the result to fit.
template <Real T> [[nodiscard]] constexpr i32 floorToInt(T x) noexcept {
    CY_ASSERT_MSG(x >= T(-2147483648.0) && T(2147483648.0) > x, "floorToInt: value out of the i32 range");
    const i32 t = static_cast<i32>(x);
    return t - static_cast<i32>(static_cast<T>(t) > x);
}

/// ceil(x) as an i32. Requires the result to fit.
template <Real T> [[nodiscard]] constexpr i32 ceilToInt(T x) noexcept {
    CY_ASSERT_MSG(x > T(-2147483649.0) && T(2147483647.0) >= x, "ceilToInt: value out of the i32 range");
    const i32 t = static_cast<i32>(x);
    return t + static_cast<i32>(x > static_cast<T>(t));
}

/// round(x) as an i32 (halfway cases away from zero). Requires the result to fit.
template <Real T> [[nodiscard]] constexpr i32 roundToInt(T x) noexcept {
    CY_ASSERT_MSG(x > T(-2147483648.5) && T(2147483647.5) > x, "roundToInt: value out of the i32 range");
    const i32 t = static_cast<i32>(x);
    const T fraction = x - static_cast<T>(t);
    return t + static_cast<i32>(fraction >= T(0.5)) - static_cast<i32>(T(-0.5) >= fraction);
}

// ---------------------------------------------------------------------------------------------------
// Remainders
// ---------------------------------------------------------------------------------------------------
namespace detail {

/// Exact IEEE remainder of the truncated division (the result has the sign of x), computed by
/// long division on the mantissas. Reference implementation of fmod(); also its compile-time path.
[[nodiscard]] constexpr f64 fmodExact(f64 x, f64 y) noexcept {
    using Bits = FloatBits<f64>;
    const u64 signX = toBits(x) & Bits::kSignMask;
    u64 ux = toBits(x) & ~Bits::kSignMask;
    u64 uy = toBits(y) & ~Bits::kSignMask;
    if (uy == 0 || ux >= Bits::kExponentMask || uy > Bits::kExponentMask) {
        return std::numeric_limits<f64>::quiet_NaN(); // y == 0, x infinite or NaN, y NaN
    }
    if (ux < uy) {
        return x; // |x| < |y| (covers y infinite)
    }
    if (ux == uy) {
        return fromBits<f64>(signX);
    }
    int ex = static_cast<int>(ux >> 52);
    int ey = static_cast<int>(uy >> 52);
    u64 mx = ux & Bits::kMantissaMask;
    u64 my = uy & Bits::kMantissaMask;
    if (ex == 0) {
        const int shift = std::countl_zero(mx) - 11;
        mx <<= shift;
        ex = 1 - shift;
    } else {
        mx |= Bits::kImplicitBit;
    }
    if (ey == 0) {
        const int shift = std::countl_zero(my) - 11;
        my <<= shift;
        ey = 1 - shift;
    } else {
        my |= Bits::kImplicitBit;
    }
    for (; ex > ey; --ex) {
        if (mx >= my) {
            mx -= my;
        }
        mx <<= 1;
    }
    if (mx >= my) {
        mx -= my;
    }
    if (mx == 0) {
        return fromBits<f64>(signX);
    }
    const int shift = std::countl_zero(mx) - 11;
    mx <<= shift;
    ex -= shift;
    const u64 bits = ex > 0 ? ((static_cast<u64>(ex) << 52) | (mx & Bits::kMantissaMask)) : (mx >> (1 - ex));
    return fromBits<f64>(bits | signX);
}

} // namespace detail

/// Exact remainder of x / y with the sign of x (like std::fmod). NaN when y == 0 or x is infinite.
[[nodiscard]] constexpr f64 fmod(f64 x, f64 y) noexcept {
    if (std::is_constant_evaluated()) {
        return detail::fmodExact(x, y);
    }
    return std::fmod(x, y);
}

[[nodiscard]] constexpr f32 fmod(f32 x, f32 y) noexcept {
    if (std::is_constant_evaluated()) {
        // Exact: the f64 remainder of two f32 values is itself an f32.
        return static_cast<f32>(detail::fmodExact(static_cast<f64>(x), static_cast<f64>(y)));
    }
    return std::fmod(x, y);
}

/// Remainder of the floored division: the result has the sign of y (mod(-1, 3) == 2).
/// Exact except for one rounding when x and y have opposite signs.
template <Real T> [[nodiscard]] constexpr T mod(T x, T y) noexcept {
    const T r = fmod(x, y);
    return (r != T(0) && signBit(r) != signBit(y)) ? r + y : r;
}

/// `x` wrapped into [low, high). Requires low < high.
template <Real T> [[nodiscard]] constexpr T wrap(T x, T low, T high) noexcept {
    CY_ASSERT_MSG(high > low, "wrap: empty range");
    const T range = high - low;
    const T r = low + mod(x - low, range);
    return r >= high ? low : r; // guards the rare rounding up to `high`; keeps NaN
}

/// Triangle wave: 0 -> length -> 0 -> ... Requires length > 0.
template <Real T> [[nodiscard]] constexpr T pingPong(T t, T length) noexcept {
    CY_ASSERT_MSG(length > T(0), "pingPong: length must be positive");
    const T m = mod(t, length + length);
    return length - abs(m - length);
}

/// `x` rounded to the nearest multiple of `step` (step != 0).
template <Real T> [[nodiscard]] constexpr T snap(T x, T step) noexcept {
    CY_ASSERT_MSG(step != T(0), "snap: step must not be zero");
    return round(x / step) * step;
}

// ---------------------------------------------------------------------------------------------------
// Interpolation and remapping
// ---------------------------------------------------------------------------------------------------
/// a + (b - a) * t. Exact at t == 0, monotonic in t; not clamped (t outside [0, 1] extrapolates).
template <Real T> [[nodiscard]] constexpr T lerp(T a, T b, T t) noexcept {
    return a + (b - a) * t;
}

/// The t such that lerp(a, b, t) == value. Requires a != b.
template <Real T> [[nodiscard]] constexpr T inverseLerp(T a, T b, T value) noexcept {
    CY_ASSERT_MSG(a != b, "inverseLerp: degenerate range");
    return (value - a) / (b - a);
}

/// Maps `value` from [inLow, inHigh] to [outLow, outHigh] (not clamped).
template <Real T> [[nodiscard]] constexpr T remap(T value, T inLow, T inHigh, T outLow, T outHigh) noexcept {
    return lerp(outLow, outHigh, inverseLerp(inLow, inHigh, value));
}

/// Same as remap(), with the result clamped to the output range.
template <Real T> [[nodiscard]] constexpr T remapClamped(T value, T inLow, T inHigh, T outLow, T outHigh) noexcept {
    return lerp(outLow, outHigh, saturate(inverseLerp(inLow, inHigh, value)));
}

/// 0 when x < edge, 1 otherwise.
template <Real T> [[nodiscard]] constexpr T step(T edge, T x) noexcept {
    return edge > x ? T(0) : T(1);
}

/// Hermite interpolation 3t^2 - 2t^3 of t = saturate((x - edge0) / (edge1 - edge0)).
template <Real T> [[nodiscard]] constexpr T smoothstep(T edge0, T edge1, T x) noexcept {
    const T t = saturate(inverseLerp(edge0, edge1, x));
    return t * t * (T(3) - T(2) * t);
}

/// Perlin's 6t^5 - 15t^4 + 10t^3 (zero first and second derivatives at both ends).
template <Real T> [[nodiscard]] constexpr T smootherstep(T edge0, T edge1, T x) noexcept {
    const T t = saturate(inverseLerp(edge0, edge1, x));
    return t * t * t * (t * (t * T(6) - T(15)) + T(10));
}

/// Moves `current` toward `target` by at most `maxDelta` (>= 0), without overshooting.
template <Real T> [[nodiscard]] constexpr T moveTowards(T current, T target, T maxDelta) noexcept {
    const T delta = target - current;
    return maxDelta >= abs(delta) ? target : current + copySign(maxDelta, delta);
}

} // namespace cyskalyr
