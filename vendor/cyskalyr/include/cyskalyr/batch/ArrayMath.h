// CySkalyr - batch/ArrayMath.h
// Elementary functions over arrays: out[i] = f(in[i]) for a whole array of f32, with the widest
// instruction set of the machine (chosen once, like the other batch kernels: batch/Dispatch.h).
//
//   cyskalyr::sin(angles, sines, count);                     // the bits of cyskalyr::sin(f32)
//   cyskalyr::sinCos(angles, sines, cosines, count);         // one argument reduction for both
//   cyskalyr::exp(values, values, count);                    // in place
//
// Exact, the functions of this namespace: every element gets the SAME bits as the f32 function
// of core/Math.h applied to it (sin, cos, sinCos, exp, exp2, log, log2), on every instruction set
// and every compiler. The kernels evaluate the earlier algorithm of the scalar function in f64
// lanes (the scalar f32 functions now try a shorter kernel first and fall back to that algorithm
// whenever the rounding could differ: same bits, see core/Math.h), so the accuracy is the scalar
// one (correctly rounded on the tested range). Elements the
// kernels do not handle (|x| > 2^20 for the trigonometric functions, NaN, infinities, results that
// over- or underflow) are computed by the scalar function, with its result.
//
// Arrays: any length (0 included), any alignment, nothing is read or written past `count`
// elements. An output may be exactly the input (in-place); partially overlapping arrays are not
// supported, nor are `sines` and `cosines` the same array. Thread-safe, never allocates.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

namespace cyskalyr {

/// out[i] = sin(in[i]), bit for bit.
CYSKALYR_API void sin(const f32* in, f32* out, usize count) noexcept;
/// out[i] = cos(in[i]), bit for bit.
CYSKALYR_API void cos(const f32* in, f32* out, usize count) noexcept;
/// sines[i] = sinCos(in[i]).sin and cosines[i] = sinCos(in[i]).cos, bit for bit.
CYSKALYR_API void sinCos(const f32* in, f32* sines, f32* cosines, usize count) noexcept;
/// out[i] = exp(in[i]), bit for bit.
CYSKALYR_API void exp(const f32* in, f32* out, usize count) noexcept;
/// out[i] = exp2(in[i]), bit for bit.
CYSKALYR_API void exp2(const f32* in, f32* out, usize count) noexcept;
/// out[i] = log(in[i]), bit for bit.
CYSKALYR_API void log(const f32* in, f32* out, usize count) noexcept;
/// out[i] = log2(in[i]), bit for bit.
CYSKALYR_API void log2(const f32* in, f32* out, usize count) noexcept;

namespace fast {

// Fast, the same functions in cyskalyr::fast (core/FastMath.h): f32 lanes (4, 8 or 16 elements per
// instruction), short polynomials and a fused multiply-add where the CPU has one. The contract is
// an accuracy, not bits: see ACCURACY below. Results may differ between instruction sets and from
// the scalar cyskalyr::fast functions. Domains of the kernels: |x| <= 8192 for sin / cos / sinCos,
// |x| <= 86 for exp, |x| <= 124 for exp2, normal positive x for log / log2; the other elements
// (NaN, infinities, zeros and subnormals for the logarithms, larger arguments) get the scalar
// cyskalyr::fast function, i.e. the C library.
//
// Accuracy inside those domains, against the exact value: at most 1.5 ulp, and 2 ulp for log2 on
// a CPU without fused multiply-add (SSE2, SSE4.2). Worst cases measured on every f32 of each
// domain, without / with the fused multiply-add: sin 1.39 / 1.16, cos 1.38 / 1.15,
// exp 0.99 / 1.01, exp2 1.23 / 0.95, log 0.89 / 0.88, log2 1.94 / 1.03 ulp.

CYSKALYR_API void sin(const f32* in, f32* out, usize count) noexcept;
CYSKALYR_API void cos(const f32* in, f32* out, usize count) noexcept;
CYSKALYR_API void sinCos(const f32* in, f32* sines, f32* cosines, usize count) noexcept;
CYSKALYR_API void exp(const f32* in, f32* out, usize count) noexcept;
CYSKALYR_API void exp2(const f32* in, f32* out, usize count) noexcept;
CYSKALYR_API void log(const f32* in, f32* out, usize count) noexcept;
CYSKALYR_API void log2(const f32* in, f32* out, usize count) noexcept;

} // namespace fast

} // namespace cyskalyr
