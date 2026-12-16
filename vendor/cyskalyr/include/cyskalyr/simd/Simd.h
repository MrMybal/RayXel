// CySkalyr - simd/Simd.h
// Selection of the INLINE SIMD backend: the 128-bit instruction set that is part of the
// architecture baseline (SSE2 on x64, NEON on ARM64), or a scalar fallback everywhere else.
//
// This is the only directory of the public headers allowed to include compiler intrinsics
// (enforced by cmake/CheckHeaderHygiene.cmake and scripts/validate.py).
//
// - No runtime dispatch is involved here: SSE2 and NEON are always available on their
//   architectures. The wider instruction sets (SSE4.2, AVX2, AVX-512) live in the batch kernels
//   (src/kernels/), selected once from cysokl::activeCpuBackend().
// - Every backend gives the same bits: each operation of simd/Float4.h is one IEEE-exact
//   operation per lane, applied in the same order.
// - CYSKALYR_SIMD_FORCE_SCALAR (CMake option of the same name) selects the scalar fallback even
//   on x64 / ARM64. It must be the same in every translation unit of a program.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

#if CYSKALYR_SIMD_FORCE_SCALAR
#define CYSKALYR_SIMD_SSE2 0
#define CYSKALYR_SIMD_NEON 0
#elif CYSOKL_ARCH_X64 && CYSOKL_SIMD_SSE2
#define CYSKALYR_SIMD_SSE2 1
#define CYSKALYR_SIMD_NEON 0
#elif CYSOKL_ARCH_ARM64 && CYSOKL_SIMD_NEON
#define CYSKALYR_SIMD_SSE2 0
#define CYSKALYR_SIMD_NEON 1
#else
#define CYSKALYR_SIMD_SSE2 0
#define CYSKALYR_SIMD_NEON 0
#endif

/// 1 when simd/Float4.h is implemented with plain f32 lanes.
#if CYSKALYR_SIMD_SSE2 || CYSKALYR_SIMD_NEON
#define CYSKALYR_SIMD_SCALAR 0
#else
#define CYSKALYR_SIMD_SCALAR 1
#endif

#if CYSKALYR_SIMD_SSE2
#include <emmintrin.h>
#elif CYSKALYR_SIMD_NEON
#include <arm_neon.h>
#endif

namespace cyskalyr::simd {

enum class InlineBackend : u8 {
    Scalar = 0,
    Sse2,
    Neon,
};

#if CYSKALYR_SIMD_SSE2
inline constexpr InlineBackend kInlineBackend = InlineBackend::Sse2;
#elif CYSKALYR_SIMD_NEON
inline constexpr InlineBackend kInlineBackend = InlineBackend::Neon;
#else
inline constexpr InlineBackend kInlineBackend = InlineBackend::Scalar;
#endif

/// "scalar", "sse2" or "neon".
[[nodiscard]] constexpr const char* toString(InlineBackend backend) noexcept {
    switch (backend) {
    case InlineBackend::Scalar: return "scalar";
    case InlineBackend::Sse2: return "sse2";
    case InlineBackend::Neon: return "neon";
    }
    return "unknown";
}

} // namespace cyskalyr::simd
