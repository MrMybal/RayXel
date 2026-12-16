// CySkalyr - Approx.h
// Approximate comparisons and ULP arithmetic.
//
//   nearlyEqual(a, b)                 // |a - b| <= max(absTol, relTol * max(|a|, |b|))
//   nearlyEqualUlps(a, b, 4)          // at most 4 representable values apart
//   ulpDistance(a, b)                 // how many representable values separate a and b
//
// Exact comparison (==) is the right tool when a result is specified bit for bit, which is the
// case for most of CySkalyr: use the approximate forms for values that went through different
// computations.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/core/detail/FloatBits.h"

#include <limits>

namespace cyskalyr {

/// True when |a - b| <= max(absTolerance, relTolerance * max(|a|, |b|)). False if either is NaN;
/// equal infinities compare equal.
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(T a, T b, T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    if (a == b) {
        return true; // also handles equal infinities
    }
    if (!isFinite(a) || !isFinite(b)) {
        return false;
    }
    const T difference = abs(a - b);
    return (max)(absTolerance, relTolerance * (max)(abs(a), abs(b))) >= difference;
}

template <Real T>
[[nodiscard]] constexpr bool nearlyZero(T value, T absTolerance = Constants<T>::absTolerance) noexcept {
    return absTolerance >= abs(value);
}

namespace detail {

/// Maps a float onto the integers so that consecutive representable values are consecutive
/// integers (-0 and +0 share the value 0).
template <Real T> [[nodiscard]] constexpr typename FloatBits<T>::Int orderedBits(T value) noexcept {
    using Bits = FloatBits<T>;
    const auto magnitude = static_cast<typename Bits::Int>(toBits(value) & ~Bits::kSignMask);
    return signBit(value) ? static_cast<typename Bits::Int>(-magnitude) : magnitude;
}

} // namespace detail

/// Number of representable values between a and b (0 when a == b, 1 for neighbours).
/// Returns the maximum u64 when either argument is NaN.
template <Real T> [[nodiscard]] constexpr u64 ulpDistance(T a, T b) noexcept {
    if (isNaN(a) || isNaN(b)) {
        return std::numeric_limits<u64>::max();
    }
    const auto ia = static_cast<i64>(detail::orderedBits(a));
    const auto ib = static_cast<i64>(detail::orderedBits(b));
    // The difference of two values in [-2^63 + 1, 2^63 - 1] is taken in unsigned arithmetic.
    return ia >= ib ? static_cast<u64>(ia) - static_cast<u64>(ib) : static_cast<u64>(ib) - static_cast<u64>(ia);
}

/// True when a and b are at most `maxUlps` representable values apart (never true for NaN).
template <Real T> [[nodiscard]] constexpr bool nearlyEqualUlps(T a, T b, u64 maxUlps) noexcept {
    return ulpDistance(a, b) <= maxUlps;
}

/// Next representable value toward +infinity (nextUp(max) is +infinity; NaN and +infinity are returned as is).
template <Real T> [[nodiscard]] constexpr T nextUp(T x) noexcept {
    using Bits = detail::FloatBits<T>;
    if (isNaN(x) || x == std::numeric_limits<T>::infinity()) {
        return x;
    }
    if (x == T(0)) {
        return detail::fromBits<T>(typename Bits::UInt{1}); // smallest positive subnormal
    }
    const auto bits = detail::toBits(x);
    return detail::fromBits<T>(signBit(x) ? bits - 1 : bits + 1);
}

/// Next representable value toward -infinity.
template <Real T> [[nodiscard]] constexpr T nextDown(T x) noexcept {
    return -nextUp(-x);
}

/// Size of one unit in the last place at |x|: the gap to the next representable value away from
/// zero. NaN for NaN, +infinity for infinities.
template <Real T> [[nodiscard]] constexpr T ulp(T x) noexcept {
    const T magnitude = abs(x);
    if (!isFinite(magnitude)) {
        return magnitude;
    }
    if (magnitude == std::numeric_limits<T>::max()) {
        return magnitude - detail::fromBits<T>(detail::toBits(magnitude) - 1);
    }
    return nextUp(magnitude) - magnitude;
}

/// False when this translation unit is compiled with implicit FMA contraction or value-changing
/// floating-point optimisations: CySkalyr's inline functions would then give results that differ
/// from the documented ones. The inputs are read through volatile so that the probe is evaluated
/// with the code generation actually used at run time.
[[nodiscard]] inline bool floatEnvironmentIsStrict() noexcept {
    // a * b = 1 - 2^-54 exactly, which rounds to 1.0: a * b - 1 is 0 with a separate multiply and
    // -2^-54 when the product is fused into the subtraction.
    volatile f64 a = 1.0 + 0x1.0p-27;
    volatile f64 b = 1.0 - 0x1.0p-27;
    volatile f64 c = -1.0;
    const f64 x = a;
    const f64 y = b;
    const f64 z = c;
    const f64 contracted = x * y + z;
    // (big + 1) - big is 0 under IEEE evaluation, 1 when the compiler reassociates.
    volatile f64 big = 0x1.0p60;
    volatile f64 one = 1.0;
    const f64 l = big;
    const f64 s = one;
    const f64 reassociated = (l + s) - l;
    return contracted == 0.0 && reassociated == 0.0;
}

} // namespace cyskalyr
