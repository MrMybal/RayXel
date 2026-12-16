#pragma once

#include "cytexyr/core/Cpu.h"

#include <cstddef>
#include <cstdint>

// Internal SIMD kernel table. Each backend lives in its own translation unit compiled with the
// matching ISA flags (see cmake/SimdTargets.cmake). Kernels never use FMA contraction and follow
// the exact same per-lane operation order as the scalar reference, so every backend produces
// bit-identical results (verified by the SIMD-vs-scalar parity tests).
//
// Pixel buffers are interleaved RGBA float32 unless stated otherwise.

namespace cytexyr::simd {

/// Multiplies each RGBA pixel by `scale[4]`.
using ScaleRgbaFn = void (*)(float* rgba, std::size_t pixels, const float scale[4]) noexcept;
/// sRGB EOTF (encoded -> linear) on R, G, B; alpha untouched. Sign-mirrored for negatives.
using SrgbRgbaFn = void (*)(float* rgba, std::size_t pixels) noexcept;
/// rgb' = M * rgb (row-major 3x3), alpha untouched.
using TransformRgbFn = void (*)(float* rgba, std::size_t pixels, const float m[9]) noexcept;
/// dst[i] = src[i] / 255.
using UnpackUnorm8Fn = void (*)(const std::uint8_t* src, float* dst, std::size_t count) noexcept;
/// dst[i] = trunc(clamp(src[i], 0, 1) * 255 + 0.5).
using PackUnorm8Fn = void (*)(const float* src, std::uint8_t* dst, std::size_t count) noexcept;
/// dst[j] = sum_k weights[k] * rows[k][j]  (k ascending).
using WeightedSumRowsFn = void (*)(const float* const* rows, const float* weights,
                                   std::uint32_t rowCount, float* dst,
                                   std::size_t count) noexcept;
/// dst[i] = sum_k tapWeight[i*taps+k] * src[tapIndex[i*taps+k]]  (RGBA pixels, k ascending).
using ResampleRowRgbaFn = void (*)(const float* src, float* dst, std::size_t dstPixels,
                                   const std::uint32_t* tapIndex, const float* tapWeight,
                                   std::uint32_t taps) noexcept;

struct KernelTable {
    CpuBackend backend = CpuBackend::scalar;
    ScaleRgbaFn scaleRgba = nullptr;
    SrgbRgbaFn decodeSrgbRgba = nullptr;
    SrgbRgbaFn encodeSrgbRgba = nullptr;
    TransformRgbFn transformRgb = nullptr;
    UnpackUnorm8Fn unpackUnorm8 = nullptr;
    PackUnorm8Fn packUnorm8 = nullptr;
    WeightedSumRowsFn weightedSumRows = nullptr;
    ResampleRowRgbaFn resampleRowRgba = nullptr;
};

#define CYTEXYR_DECLARE_KERNELS(Suffix)                                                            \
    void scaleRgba##Suffix(float* rgba, std::size_t pixels, const float scale[4]) noexcept;        \
    void decodeSrgbRgba##Suffix(float* rgba, std::size_t pixels) noexcept;                         \
    void encodeSrgbRgba##Suffix(float* rgba, std::size_t pixels) noexcept;                         \
    void transformRgb##Suffix(float* rgba, std::size_t pixels, const float m[9]) noexcept;         \
    void unpackUnorm8##Suffix(const std::uint8_t* src, float* dst, std::size_t count) noexcept;    \
    void packUnorm8##Suffix(const float* src, std::uint8_t* dst, std::size_t count) noexcept;      \
    void weightedSumRows##Suffix(const float* const* rows, const float* weights,                   \
                                 std::uint32_t rowCount, float* dst, std::size_t count) noexcept;  \
    void resampleRowRgba##Suffix(const float* src, float* dst, std::size_t dstPixels,              \
                                 const std::uint32_t* tapIndex, const float* tapWeight,            \
                                 std::uint32_t taps) noexcept;

CYTEXYR_DECLARE_KERNELS(Scalar)
#if defined(CYTEXYR_HAS_SSE2) && CYTEXYR_HAS_SSE2
CYTEXYR_DECLARE_KERNELS(Sse2)
#endif
#if defined(CYTEXYR_HAS_AVX2) && CYTEXYR_HAS_AVX2
CYTEXYR_DECLARE_KERNELS(Avx2)
#endif
#if defined(CYTEXYR_HAS_AVX512) && CYTEXYR_HAS_AVX512
CYTEXYR_DECLARE_KERNELS(Avx512)
#endif
#if defined(CYTEXYR_HAS_NEON) && CYTEXYR_HAS_NEON
CYTEXYR_DECLARE_KERNELS(Neon)
#endif
#if defined(CYTEXYR_HAS_SVE) && CYTEXYR_HAS_SVE
CYTEXYR_DECLARE_KERNELS(Sve)
#endif

/// Kernel table of a concrete backend (`automatic` resolves first; unavailable -> scalar).
[[nodiscard]] const KernelTable& kernels(CpuBackend backend = CpuBackend::automatic) noexcept;

} // namespace cytexyr::simd
