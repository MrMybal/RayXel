// CySkalyr - simd/ScalarFma.h
// One fused multiply-add (a * b + c rounded once) where the target has the instruction: of f64
// values, and of four f32 lanes (Float4) for the vector code of cyskalyr::fast. Two users:
// - cyskalyr::fast (core/FastMath.h), whose results may change with the compile flags anyway;
// - the short kernels of the exact functions (core/Math.h, detail::shortMulAdd), whose result is
//   kept only when a rounding test proves that it rounds to the same f32 as the exact algorithm
//   with or without the fusion (the bound of the test covers both). Everything else in the exact
//   functions is written without it; CySkalyr compiles them, and asks its consumers to compile
//   them, without contraction.
//
// - x86-64: when the translation unit may use FMA (__FMA__: -mfma, -march=x86-64-v3 and above,
//   clang-cl /arch:AVX2 and above; MSVC: /arch:AVX2 and above). Otherwise a * b + c, two roundings.
// - ARM64 with GCC or Clang: always (FMADD is part of the base instruction set).
// - CYSKALYR_SIMD_FORCE_SCALAR and every other target: a * b + c.
//
// Not a public interface.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/simd/Float4.h"
#include "cyskalyr/simd/Simd.h"

#if CYSKALYR_SIMD_SSE2 && (defined(__FMA__) || (defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)))
#include <immintrin.h>
#define CYSKALYR_SCALAR_FMA 1
#elif CYSKALYR_SIMD_NEON && !defined(_MSC_VER)
#define CYSKALYR_SCALAR_FMA 1
#else
#define CYSKALYR_SCALAR_FMA 0
#endif

namespace cyskalyr::simd::hardware {

/// a * b + c, rounded once where CYSKALYR_SCALAR_FMA is 1, twice otherwise.
[[nodiscard]] CY_FORCEINLINE f64 mulAdd(f64 a, f64 b, f64 c) noexcept {
#if CYSKALYR_SCALAR_FMA && CYSKALYR_SIMD_SSE2
    return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)));
#elif CYSKALYR_SCALAR_FMA
    return __builtin_fma(a, b, c);
#else
    return a * b + c;
#endif
}

/// a * b + c in every lane, rounded once where CYSKALYR_SCALAR_FMA is 1, twice otherwise. For
/// cyskalyr::fast only.
[[nodiscard]] CY_FORCEINLINE Float4 mulAdd(Float4 a, Float4 b, Float4 c) noexcept {
#if CYSKALYR_SCALAR_FMA && CYSKALYR_SIMD_SSE2
    return Float4{_mm_fmadd_ps(a.v, b.v, c.v)};
#elif CYSKALYR_SCALAR_FMA
    return Float4{vfmaq_f32(c.v, a.v, b.v)};
#else
    return a * b + c;
#endif
}
/// c - a * b in every lane, rounded once where CYSKALYR_SCALAR_FMA is 1, twice otherwise. For
/// cyskalyr::fast only.
[[nodiscard]] CY_FORCEINLINE Float4 negMulAdd(Float4 a, Float4 b, Float4 c) noexcept {
#if CYSKALYR_SCALAR_FMA && CYSKALYR_SIMD_SSE2
    return Float4{_mm_fnmadd_ps(a.v, b.v, c.v)};
#elif CYSKALYR_SCALAR_FMA
    return Float4{vfmsq_f32(c.v, a.v, b.v)};
#else
    return c - a * b;
#endif
}

} // namespace cyskalyr::simd::hardware
