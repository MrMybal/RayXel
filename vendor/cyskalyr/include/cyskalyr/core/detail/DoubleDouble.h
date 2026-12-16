// CySkalyr - detail/DoubleDouble.h
// Error-free transformations and a minimal "double-double" arithmetic (a value kept as an
// unevaluated sum hi + lo of two f64), used internally by core/Math.h to keep intermediate
// results well below one ulp of the final answer.
//
// Only + - * / are used (Dekker's product, no FMA), so the results are identical everywhere as
// long as the compiler evaluates IEEE-754 strictly (no fast-math, no contraction).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

namespace cyskalyr::detail {

struct DoubleDouble {
    f64 hi = 0.0;
    f64 lo = 0.0;
};

/// a + b == hi + lo exactly (Knuth).
[[nodiscard]] constexpr DoubleDouble twoSum(f64 a, f64 b) noexcept {
    const f64 s = a + b;
    const f64 bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

/// a + b == hi + lo exactly, provided |a| >= |b| (Dekker).
[[nodiscard]] constexpr DoubleDouble quickTwoSum(f64 a, f64 b) noexcept {
    const f64 s = a + b;
    return {s, b - (s - a)};
}

/// a * b == hi + lo exactly (Dekker / Veltkamp splitting). Requires |a|, |b| < 2^996 and no
/// underflow of the product.
[[nodiscard]] constexpr DoubleDouble twoProd(f64 a, f64 b) noexcept {
    constexpr f64 kSplitter = 134217729.0; // 2^27 + 1
    const f64 p = a * b;
    const f64 ta = kSplitter * a;
    const f64 aHi = ta - (ta - a);
    const f64 aLo = a - aHi;
    const f64 tb = kSplitter * b;
    const f64 bHi = tb - (tb - b);
    const f64 bLo = b - bHi;
    return {p, ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo};
}

[[nodiscard]] constexpr DoubleDouble ddNormalize(f64 hi, f64 lo) noexcept {
    return twoSum(hi, lo);
}

[[nodiscard]] constexpr DoubleDouble ddNegate(DoubleDouble a) noexcept {
    return {-a.hi, -a.lo};
}

[[nodiscard]] constexpr DoubleDouble ddAdd(DoubleDouble a, DoubleDouble b) noexcept {
    const DoubleDouble s = twoSum(a.hi, b.hi);
    return quickTwoSum(s.hi, s.lo + (a.lo + b.lo));
}

[[nodiscard]] constexpr DoubleDouble ddSub(DoubleDouble a, DoubleDouble b) noexcept {
    return ddAdd(a, ddNegate(b));
}

[[nodiscard]] constexpr DoubleDouble ddMul(DoubleDouble a, DoubleDouble b) noexcept {
    const DoubleDouble p = twoProd(a.hi, b.hi);
    return quickTwoSum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

[[nodiscard]] constexpr DoubleDouble ddMul(DoubleDouble a, f64 b) noexcept {
    const DoubleDouble p = twoProd(a.hi, b);
    return quickTwoSum(p.hi, p.lo + a.lo * b);
}

/// a / b with a relative error of a few 2^-104.
[[nodiscard]] constexpr DoubleDouble ddDiv(DoubleDouble a, DoubleDouble b) noexcept {
    const f64 q1 = a.hi / b.hi;
    const DoubleDouble p = twoProd(q1, b.hi);
    const f64 remainder = (((a.hi - p.hi) - p.lo) + a.lo) - q1 * b.lo;
    const f64 q2 = remainder / b.hi;
    return quickTwoSum(q1, q2);
}

[[nodiscard]] constexpr f64 ddValue(DoubleDouble a) noexcept {
    return a.hi + a.lo;
}

} // namespace cyskalyr::detail
