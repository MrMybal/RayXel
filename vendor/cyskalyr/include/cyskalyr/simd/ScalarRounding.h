// CySkalyr - simd/ScalarRounding.h
// Conversions of one f64 to an i64 that a single instruction performs with exactly the semantics
// of the *ToI64 functions of core/Scalar.h: the four rounding directions, saturation at the ends
// of the range, 0 for NaN.
//
// - ARM64 has them: FCVTZS (toward zero), FCVTMS (down), FCVTPS (up), FCVTAS (nearest, halfway
//   cases away from zero). They are used at run time; core/Scalar.h keeps the portable code for
//   constant evaluation, and both give the same values (tests/Contracts.cpp,
//   tests/ScalarMathRegression.cpp, run on a device).
// - x86-64 has no such instruction: CVTTSD2SI returns the same "indefinite" value for every input
//   out of range and rounds toward zero only. The portable code is used there.
// - CYSKALYR_SIMD_FORCE_SCALAR selects the portable code everywhere, like the rest of this layer.
//
// Not a public interface: include core/Scalar.h and call truncToI64, floorToI64, ceilToI64,
// roundToI64.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/simd/Simd.h"

// MSVC's arm64_neon.h does not provide the scalar forms: the portable code is used there.
#if CYSKALYR_SIMD_NEON && !defined(_MSC_VER)
#define CYSKALYR_HARDWARE_I64_ROUNDING 1
#else
#define CYSKALYR_HARDWARE_I64_ROUNDING 0
#endif

#if CYSKALYR_HARDWARE_I64_ROUNDING

namespace cyskalyr::simd::hardware {

[[nodiscard]] inline i64 truncToI64(f64 x) noexcept {
    return vcvtd_s64_f64(x);
}
[[nodiscard]] inline i64 floorToI64(f64 x) noexcept {
    return vcvtmd_s64_f64(x);
}
[[nodiscard]] inline i64 ceilToI64(f64 x) noexcept {
    return vcvtpd_s64_f64(x);
}
[[nodiscard]] inline i64 roundToI64(f64 x) noexcept {
    return vcvtad_s64_f64(x);
}

} // namespace cyskalyr::simd::hardware

#endif // CYSKALYR_HARDWARE_I64_ROUNDING
