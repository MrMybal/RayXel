// CySkalyr - kernels/Wide.h (internal)
// The vector types the batch kernels are written with, for the instruction set of the including
// translation unit. Exactly one of these must be defined to 1 before including this file:
//   CYSKALYR_KERNEL_ISA_SCALAR, CYSKALYR_KERNEL_ISA_SSE, CYSKALYR_KERNEL_ISA_AVX2,
//   CYSKALYR_KERNEL_ISA_AVX512, CYSKALYR_KERNEL_ISA_NEON
// together with CYSKALYR_KERNEL_NAMESPACE (scalar, sse2, sse42, avx2, avx512, neon, and the fused
// units avx2fma, avx512fma, neonfma, which also define CYSKALYR_KERNEL_FUSED to 1).
//
// Three families of operations:
//   WideF  kLanes f32 values (1, 4, 8 or 16): one value per element of a separate array.
//   WideA  kLanesA f32 values (1, 4 or 8): one value per element of an interleaved array.
//   QuadsF kQuads groups of 4 f32 (1 or 2 groups): one group per matrix row or column.
//   WideD  kLanesD f64 values (1, 2, 4 or 8), narrowed to as many f32; with MaskD, also the
//          evaluation lanes of the exact elementary functions (ArrayMath.inl).
//
// Isolation rule: a translation unit built with AVX flags must not instantiate any inline
// function that another translation unit could also emit (the linker keeps one copy, possibly
// the VEX-encoded one, and the baseline code would then run it on a CPU without AVX). Hence:
// everything here has internal linkage and is force-inlined (or, for the rare paths kept out of a
// loop, CYSKALYR_KERNEL_NOINLINE: static all the same), and nothing from the standard library or
// from the public headers is used. scripts/check_kernel_symbols.py checks the
// resulting object files.
//
// Determinism: only IEEE-754 additions, subtractions, multiplications, square roots (correctly
// rounded: sqrtps and its equivalents), comparisons and conversions, in the order written by
// KernelsImpl.inl; never an approximate reciprocal or reciprocal square root, and no
// fused multiply-add: every instruction set therefore returns the same bits.
//
// The fused units (CYSKALYR_KERNEL_FUSED) are the opt-in exception (KernelArithmetic::Fused in
// batch/Kernels.h): there mulAddF / addMulF / mulAddQ, and only they, are ONE fused instruction
// (a * b + c rounded once). The fusions are written by hand, never left to the compiler, so every
// fused unit returns the same bits as the others - but not the bits of the exact units.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include <cstddef>
#include <cstdint>

#if CYSKALYR_KERNEL_ISA_SCALAR
// The scalar unit takes its square root from the compiler, not from <cmath>: std::sqrt is an
// inline function, and an unoptimised build would emit it in this object file (the isolation rule
// above; scripts/check_kernel_symbols.py catches it). GCC and Clang have a built-in; MSVC goes
// through the one-lane form of the intrinsic of its architecture, which the baseline has.
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_ARM64)
#include <arm64_neon.h>
#else
#include <immintrin.h>
#endif
#endif
#elif CYSKALYR_KERNEL_ISA_SSE || CYSKALYR_KERNEL_ISA_AVX2 || CYSKALYR_KERNEL_ISA_AVX512
#include <immintrin.h>
#elif CYSKALYR_KERNEL_ISA_NEON
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
// MSVC before 17.0 fused a * b + c under /arch:AVX2 even with /fp:precise.
#pragma fp_contract(off)
#define CYSKALYR_KERNEL_INLINE static __forceinline
#define CYSKALYR_KERNEL_NOINLINE static __declspec(noinline)
#else
#define CYSKALYR_KERNEL_INLINE static inline __attribute__((always_inline))
#define CYSKALYR_KERNEL_NOINLINE static __attribute__((noinline))
#endif

namespace cyskalyr::kernels::CYSKALYR_KERNEL_NAMESPACE {
namespace {

/// Record `k` of an array of records `stride` bytes apart (a field of an array of structures).
CYSKALYR_KERNEL_INLINE const float* recordAt(const float* first, std::size_t stride, std::size_t k) noexcept {
    return reinterpret_cast<const float*>(reinterpret_cast<const char*>(first) + k * stride);
}

// ===================================================================================================
#if CYSKALYR_KERNEL_ISA_SCALAR
// ===================================================================================================
inline constexpr std::size_t kLanes = 1;
using WideF = float;
using MaskF = unsigned;

CYSKALYR_KERNEL_INLINE WideF loadF(const float* p) noexcept {
    return *p;
}
CYSKALYR_KERNEL_INLINE void storeF(float* p, WideF v) noexcept {
    *p = v;
}
CYSKALYR_KERNEL_INLINE WideF splatF(float v) noexcept {
    return v;
}
CYSKALYR_KERNEL_INLINE WideF addF(WideF a, WideF b) noexcept {
    return a + b;
}
CYSKALYR_KERNEL_INLINE WideF mulF(WideF a, WideF b) noexcept {
    return a * b;
}
/// Lanes where a > b (false when either is NaN).
CYSKALYR_KERNEL_INLINE MaskF cmpGtF(WideF a, WideF b) noexcept {
    return a > b ? 1u : 0u;
}
CYSKALYR_KERNEL_INLINE MaskF orM(MaskF a, MaskF b) noexcept {
    return a | b;
}
/// One bit per lane, lane 0 in bit 0.
CYSKALYR_KERNEL_INLINE unsigned bitsM(MaskF m) noexcept {
    return m;
}
CYSKALYR_KERNEL_INLINE WideF subF(WideF a, WideF b) noexcept {
    return a - b;
}
/// a > b ? a : b in every lane: `b` when either is NaN, and when both are zeros.
CYSKALYR_KERNEL_INLINE WideF maxF(WideF a, WideF b) noexcept {
    return a > b ? a : b;
}
/// b > a ? a : b in every lane: `b` when either is NaN, and when both are zeros.
CYSKALYR_KERNEL_INLINE WideF minF(WideF a, WideF b) noexcept {
    return b > a ? a : b;
}
/// Lanes where a >= b (false when either is NaN).
CYSKALYR_KERNEL_INLINE MaskF cmpGeF(WideF a, WideF b) noexcept {
    return a >= b ? 1u : 0u;
}
CYSKALYR_KERNEL_INLINE MaskF andM(MaskF a, MaskF b) noexcept {
    return a & b;
}
/// `a` in the lanes of the mask, `b` in the others.
CYSKALYR_KERNEL_INLINE WideF selectF(MaskF m, WideF a, WideF b) noexcept {
    return m != 0 ? a : b;
}
/// The first `n` lanes from memory (0 < n < kLanes) and zeros in the others; nothing is read past
/// p[n - 1]. (With one lane there is never a partial vector: these two are not reached.)
CYSKALYR_KERNEL_INLINE WideF loadPartialF(const float* p, std::size_t) noexcept {
    return *p;
}
/// The first `n` lanes to memory (0 < n < kLanes); nothing is written past p[n - 1].
CYSKALYR_KERNEL_INLINE void storePartialF(float* p, std::size_t, WideF v) noexcept {
    *p = v;
}
/// Correctly rounded square root of every lane.
CYSKALYR_KERNEL_INLINE WideF sqrtF(WideF a) noexcept {
#if !defined(_MSC_VER) || defined(__clang__)
    return __builtin_sqrtf(a);
#elif defined(_M_ARM64)
    return vgetq_lane_f32(vsqrtq_f32(vdupq_n_f32(a)), 0);
#else
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(a)));
#endif
}
/// The largest / the smallest lane. The lanes must not hold a NaN (those kept by maxF(v, m) and
/// minF(v, m) never do); when the result is a zero, its sign is not specified: the lanes are
/// folded in the order that suits each instruction set, and only the two zeros compare equal
/// with different bits.
CYSKALYR_KERNEL_INLINE float reduceMaxF(WideF a) noexcept {
    return a;
}
CYSKALYR_KERNEL_INLINE float reduceMinF(WideF a) noexcept {
    return a;
}
/// minF / maxF for the running bounds of an array. `kNumberMinSkipsEveryNaN` tells whether they skip
/// every NaN of `v` as minF and maxF do (true here: they are the same instructions).
inline constexpr bool kNumberMinSkipsEveryNaN = true;
CYSKALYR_KERNEL_INLINE WideF minNumberF(WideF v, WideF m) noexcept {
    return minF(v, m);
}
CYSKALYR_KERNEL_INLINE WideF maxNumberF(WideF v, WideF m) noexcept {
    return maxF(v, m);
}
/// kLanes records of four floats each, `stride` bytes apart, as four vectors: `a` holds the first
/// float of every record, `b` the second, `c` the third, `d` the fourth. Reads 16 bytes per record.
CYSKALYR_KERNEL_INLINE void loadRecords4(const float* first, std::size_t, WideF& a, WideF& b, WideF& c,
                                         WideF& d) noexcept {
    a = first[0];
    b = first[1];
    c = first[2];
    d = first[3];
}
inline constexpr std::size_t kLanesA = kLanes;
using WideA = WideF;
CYSKALYR_KERNEL_INLINE WideA splatA(float v) noexcept {
    return v;
}
CYSKALYR_KERNEL_INLINE void loadAos3(const float* p, WideF& x, WideF& y, WideF& z) noexcept {
    x = p[0];
    y = p[1];
    z = p[2];
}
CYSKALYR_KERNEL_INLINE void storeAos3(float* p, WideF x, WideF y, WideF z) noexcept {
    p[0] = x;
    p[1] = y;
    p[2] = z;
}
CYSKALYR_KERNEL_INLINE void storeAos4(float* p, WideF x, WideF y, WideF z, WideF w) noexcept {
    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = w;
}

inline constexpr std::size_t kQuads = 1;
inline constexpr std::size_t kMat3x4Steps = 3;
struct QuadsF {
    float v[4];
};
CYSKALYR_KERNEL_INLINE QuadsF loadQ(const float* p) noexcept {
    return {{p[0], p[1], p[2], p[3]}};
}
CYSKALYR_KERNEL_INLINE void storeQ(float* p, const QuadsF& q) noexcept {
    p[0] = q.v[0];
    p[1] = q.v[1];
    p[2] = q.v[2];
    p[3] = q.v[3];
}
CYSKALYR_KERNEL_INLINE QuadsF broadcastQ(const float* p) noexcept {
    return loadQ(p);
}
CYSKALYR_KERNEL_INLINE QuadsF loadRowsQ(const float* p, std::size_t step) noexcept {
    return loadQ(p + 4 * step);
}
CYSKALYR_KERNEL_INLINE void storeRowsQ(float* p, std::size_t step, const QuadsF& q) noexcept {
    storeQ(p + 4 * step, q);
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ0(const QuadsF& q) noexcept {
    return {{q.v[0], q.v[0], q.v[0], q.v[0]}};
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ1(const QuadsF& q) noexcept {
    return {{q.v[1], q.v[1], q.v[1], q.v[1]}};
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ2(const QuadsF& q) noexcept {
    return {{q.v[2], q.v[2], q.v[2], q.v[2]}};
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ3(const QuadsF& q) noexcept {
    return {{q.v[3], q.v[3], q.v[3], q.v[3]}};
}
CYSKALYR_KERNEL_INLINE QuadsF addQ(const QuadsF& a, const QuadsF& b) noexcept {
    return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
}
CYSKALYR_KERNEL_INLINE QuadsF mulQ(const QuadsF& a, const QuadsF& b) noexcept {
    return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}};
}
/// Elements 0, 1, 2 of every group from `a`, element 3 from `b`.
CYSKALYR_KERNEL_INLINE QuadsF blendLane3Q(const QuadsF& a, const QuadsF& b) noexcept {
    return {{a.v[0], a.v[1], a.v[2], b.v[3]}};
}

inline constexpr std::size_t kLanesD = 1;
using WideD = double;
CYSKALYR_KERNEL_INLINE WideD loadD(const double* p) noexcept {
    return *p;
}
CYSKALYR_KERNEL_INLINE WideD splatD(double v) noexcept {
    return v;
}
CYSKALYR_KERNEL_INLINE WideD subD(WideD a, WideD b) noexcept {
    return a - b;
}
/// Rounds kLanesD doubles to float (to nearest) and stores them.
CYSKALYR_KERNEL_INLINE void storeNarrowD(float* p, WideD v) noexcept {
    *p = static_cast<float>(v);
}

// f64 lanes for the elementary functions (ArrayMath): IEEE operations, comparisons, selections and
// the bit manipulations of an exponent field. MaskD is one bit per lane in bitsMD.
using MaskD = unsigned;
/// kLanesD floats, widened to f64 (exactly).
CYSKALYR_KERNEL_INLINE WideD loadWidenD(const float* p) noexcept {
    return static_cast<double>(*p);
}
CYSKALYR_KERNEL_INLINE WideD addD(WideD a, WideD b) noexcept {
    return a + b;
}
CYSKALYR_KERNEL_INLINE WideD mulD(WideD a, WideD b) noexcept {
    return a * b;
}
CYSKALYR_KERNEL_INLINE WideD divD(WideD a, WideD b) noexcept {
    return a / b;
}
CYSKALYR_KERNEL_INLINE unsigned long long bitsOfD(double v) noexcept {
    return __builtin_bit_cast(unsigned long long, v);
}
CYSKALYR_KERNEL_INLINE double fromBitsD(unsigned long long v) noexcept {
    return __builtin_bit_cast(double, v);
}
CYSKALYR_KERNEL_INLINE WideD andD(WideD a, WideD b) noexcept {
    return fromBitsD(bitsOfD(a) & bitsOfD(b));
}
CYSKALYR_KERNEL_INLINE WideD orD(WideD a, WideD b) noexcept {
    return fromBitsD(bitsOfD(a) | bitsOfD(b));
}
CYSKALYR_KERNEL_INLINE WideD xorD(WideD a, WideD b) noexcept {
    return fromBitsD(bitsOfD(a) ^ bitsOfD(b));
}
/// The 64-bit pattern shifted left / right (logically) by 52 bits.
CYSKALYR_KERNEL_INLINE WideD shiftLeft52D(WideD a) noexcept {
    return fromBitsD(bitsOfD(a) << 52);
}
CYSKALYR_KERNEL_INLINE WideD shiftRight52D(WideD a) noexcept {
    return fromBitsD(bitsOfD(a) >> 52);
}
/// Rounded toward zero, for |a| < 2^31 (the conversion to a 32-bit integer and back).
CYSKALYR_KERNEL_INLINE WideD truncD(WideD a) noexcept {
    return static_cast<double>(static_cast<int>(a));
}
/// Ordered comparisons: false when either is NaN.
CYSKALYR_KERNEL_INLINE MaskD cmpLtD(WideD a, WideD b) noexcept {
    return a < b ? 1u : 0u;
}
CYSKALYR_KERNEL_INLINE MaskD cmpLeD(WideD a, WideD b) noexcept {
    return a <= b ? 1u : 0u;
}
CYSKALYR_KERNEL_INLINE MaskD cmpEqD(WideD a, WideD b) noexcept {
    return a == b ? 1u : 0u;
}
CYSKALYR_KERNEL_INLINE MaskD andMD(MaskD a, MaskD b) noexcept {
    return a & b;
}
/// `a` in the lanes of the mask, `b` in the others.
CYSKALYR_KERNEL_INLINE WideD selectD(MaskD m, WideD a, WideD b) noexcept {
    return m != 0 ? a : b;
}
/// One bit per lane, lane 0 in bit 0.
CYSKALYR_KERNEL_INLINE unsigned bitsMD(MaskD m) noexcept {
    return m;
}

// f32 bit manipulations for the fast elementary functions (ArrayMath.inl): the exponent field of
// a float, read and written as an integer.
CYSKALYR_KERNEL_INLINE unsigned bitsOfF(float v) noexcept {
    return __builtin_bit_cast(unsigned, v);
}
CYSKALYR_KERNEL_INLINE float fromBitsF(unsigned v) noexcept {
    return __builtin_bit_cast(float, v);
}
CYSKALYR_KERNEL_INLINE WideF andF(WideF a, WideF b) noexcept {
    return fromBitsF(bitsOfF(a) & bitsOfF(b));
}
CYSKALYR_KERNEL_INLINE WideF orF(WideF a, WideF b) noexcept {
    return fromBitsF(bitsOfF(a) | bitsOfF(b));
}
CYSKALYR_KERNEL_INLINE WideF xorF(WideF a, WideF b) noexcept {
    return fromBitsF(bitsOfF(a) ^ bitsOfF(b));
}
/// The 32-bit patterns added as integers (modulo 2^32).
CYSKALYR_KERNEL_INLINE WideF addBitsF(WideF a, WideF b) noexcept {
    return fromBitsF(bitsOfF(a) + bitsOfF(b));
}
/// The 32-bit pattern shifted left / right (logically) by 23 bits.
CYSKALYR_KERNEL_INLINE WideF shiftLeft23F(WideF a) noexcept {
    return fromBitsF(bitsOfF(a) << 23);
}
/// The 32-bit pattern shifted left by 30 bits: its second bit lands in the sign bit.
CYSKALYR_KERNEL_INLINE WideF shiftLeft30F(WideF a) noexcept {
    return fromBitsF(bitsOfF(a) << 30);
}
/// The lanes whose 32-bit pattern has its lowest bit set (an odd integer).
CYSKALYR_KERNEL_INLINE MaskF oddBitsF(WideF a) noexcept {
    return bitsOfF(a) & 1u;
}
CYSKALYR_KERNEL_INLINE WideF shiftRight23F(WideF a) noexcept {
    return fromBitsF(bitsOfF(a) >> 23);
}

// ===================================================================================================
#elif CYSKALYR_KERNEL_ISA_SSE || CYSKALYR_KERNEL_ISA_AVX2 || CYSKALYR_KERNEL_ISA_AVX512
// ===================================================================================================
// The three x86 widths share their code: _mm_, _mm256_ and _mm512_ intrinsics shuffle and unpack
// inside each 128-bit lane, so every per-lane pattern below is written once.
#if CYSKALYR_KERNEL_ISA_AVX512
#define CYSKALYR_KERNEL_MM(name) _mm512_##name
inline constexpr std::size_t kLanes = 16;
inline constexpr std::size_t kLanesD = 8;
using WideF = __m512;
using WideD = __m512d;
using MaskF = __mmask16;
#elif CYSKALYR_KERNEL_ISA_AVX2
#define CYSKALYR_KERNEL_MM(name) _mm256_##name
inline constexpr std::size_t kLanes = 8;
inline constexpr std::size_t kLanesD = 4;
using WideF = __m256;
using WideD = __m256d;
using MaskF = __m256;
#else
#define CYSKALYR_KERNEL_MM(name) _mm_##name
inline constexpr std::size_t kLanes = 4;
inline constexpr std::size_t kLanesD = 2;
using WideF = __m128;
using WideD = __m128d;
using MaskF = __m128;
#endif

// Interleaved arrays (x y z x y z ...) use vectors of 256 bits at most, also in the AVX-512 unit:
// assembling 512-bit vectors from the 16-byte pieces of such an array costs more than the wider
// arithmetic saves (measured: 0.45 ns per point against 0.32).
#if CYSKALYR_KERNEL_ISA_SSE
#define CYSKALYR_KERNEL_MMA(name) _mm_##name
inline constexpr std::size_t kLanesA = 4;
using WideA = __m128;
#else
#define CYSKALYR_KERNEL_MMA(name) _mm256_##name
inline constexpr std::size_t kLanesA = 8;
using WideA = __m256;
#endif

CYSKALYR_KERNEL_INLINE WideF loadF(const float* p) noexcept {
    return CYSKALYR_KERNEL_MM(loadu_ps)(p);
}
CYSKALYR_KERNEL_INLINE void storeF(float* p, WideF v) noexcept {
    CYSKALYR_KERNEL_MM(storeu_ps)(p, v);
}
CYSKALYR_KERNEL_INLINE WideF splatF(float v) noexcept {
    return CYSKALYR_KERNEL_MM(set1_ps)(v);
}
CYSKALYR_KERNEL_INLINE WideF addF(WideF a, WideF b) noexcept {
    return CYSKALYR_KERNEL_MM(add_ps)(a, b);
}
CYSKALYR_KERNEL_INLINE WideF mulF(WideF a, WideF b) noexcept {
    return CYSKALYR_KERNEL_MM(mul_ps)(a, b);
}
CYSKALYR_KERNEL_INLINE WideA splatA(float v) noexcept {
    return CYSKALYR_KERNEL_MMA(set1_ps)(v);
}
#if CYSKALYR_KERNEL_ISA_AVX512
// WideA is a distinct type here: the same operations on 256-bit vectors.
#define CYSKALYR_KERNEL_WIDE_A_IS_DISTINCT 1
CYSKALYR_KERNEL_INLINE WideA addF(WideA a, WideA b) noexcept {
    return _mm256_add_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideA mulF(WideA a, WideA b) noexcept {
    return _mm256_mul_ps(a, b);
}
#endif

#if CYSKALYR_KERNEL_ISA_AVX512
CYSKALYR_KERNEL_INLINE MaskF cmpGtF(WideF a, WideF b) noexcept {
    return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ);
}
CYSKALYR_KERNEL_INLINE MaskF orM(MaskF a, MaskF b) noexcept {
    return static_cast<MaskF>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}
CYSKALYR_KERNEL_INLINE unsigned bitsM(MaskF m) noexcept {
    return static_cast<unsigned>(m);
}
CYSKALYR_KERNEL_INLINE WideF subF(WideF a, WideF b) noexcept {
    return _mm512_sub_ps(a, b);
}
// maxps / minps return their SECOND operand when either is NaN and when both are zeros: exactly
// "a > b ? a : b" and "b > a ? a : b".
CYSKALYR_KERNEL_INLINE WideF maxF(WideF a, WideF b) noexcept {
    return _mm512_max_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF minF(WideF a, WideF b) noexcept {
    return _mm512_min_ps(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF cmpGeF(WideF a, WideF b) noexcept {
    return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ);
}
CYSKALYR_KERNEL_INLINE MaskF andM(MaskF a, MaskF b) noexcept {
    return static_cast<MaskF>(static_cast<unsigned>(a) & static_cast<unsigned>(b));
}
CYSKALYR_KERNEL_INLINE WideF selectF(MaskF m, WideF a, WideF b) noexcept {
    return _mm512_mask_blend_ps(m, b, a);
}
// Masked loads and stores do not touch (and do not fault on) the lanes left out.
CYSKALYR_KERNEL_INLINE WideF loadPartialF(const float* p, std::size_t n) noexcept {
    return _mm512_maskz_loadu_ps(static_cast<__mmask16>((1u << n) - 1u), p);
}
CYSKALYR_KERNEL_INLINE void storePartialF(float* p, std::size_t n, WideF v) noexcept {
    _mm512_mask_storeu_ps(p, static_cast<__mmask16>((1u << n) - 1u), v);
}
CYSKALYR_KERNEL_INLINE WideF sqrtF(WideF a) noexcept {
    return _mm512_sqrt_ps(a);
}
CYSKALYR_KERNEL_INLINE float reduceMaxF(WideF a) noexcept {
    const __m256 upper = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
    const __m256 eight = _mm256_max_ps(_mm512_castps512_ps256(a), upper);
    const __m128 four = _mm_max_ps(_mm256_castps256_ps128(eight), _mm256_extractf128_ps(eight, 1));
    const __m128 two = _mm_max_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_max_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}
CYSKALYR_KERNEL_INLINE float reduceMinF(WideF a) noexcept {
    const __m256 upper = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
    const __m256 eight = _mm256_min_ps(_mm512_castps512_ps256(a), upper);
    const __m128 four = _mm_min_ps(_mm256_castps256_ps128(eight), _mm256_extractf128_ps(eight, 1));
    const __m128 two = _mm_min_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_min_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}
#elif CYSKALYR_KERNEL_ISA_AVX2
CYSKALYR_KERNEL_INLINE MaskF cmpGtF(WideF a, WideF b) noexcept {
    return _mm256_cmp_ps(a, b, _CMP_GT_OQ);
}
CYSKALYR_KERNEL_INLINE MaskF orM(MaskF a, MaskF b) noexcept {
    return _mm256_or_ps(a, b);
}
CYSKALYR_KERNEL_INLINE unsigned bitsM(MaskF m) noexcept {
    return static_cast<unsigned>(_mm256_movemask_ps(m));
}
CYSKALYR_KERNEL_INLINE WideF subF(WideF a, WideF b) noexcept {
    return _mm256_sub_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF maxF(WideF a, WideF b) noexcept {
    return _mm256_max_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF minF(WideF a, WideF b) noexcept {
    return _mm256_min_ps(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF cmpGeF(WideF a, WideF b) noexcept {
    return _mm256_cmp_ps(a, b, _CMP_GE_OQ);
}
CYSKALYR_KERNEL_INLINE MaskF andM(MaskF a, MaskF b) noexcept {
    return _mm256_and_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF selectF(MaskF m, WideF a, WideF b) noexcept {
    return _mm256_blendv_ps(b, a, m);
}
/// All ones in the first `n` 32-bit lanes.
CYSKALYR_KERNEL_INLINE __m256i firstLanes(std::size_t n) noexcept {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(n)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
CYSKALYR_KERNEL_INLINE WideF loadPartialF(const float* p, std::size_t n) noexcept {
    return _mm256_maskload_ps(p, firstLanes(n));
}
CYSKALYR_KERNEL_INLINE void storePartialF(float* p, std::size_t n, WideF v) noexcept {
    _mm256_maskstore_ps(p, firstLanes(n), v);
}
CYSKALYR_KERNEL_INLINE WideF sqrtF(WideF a) noexcept {
    return _mm256_sqrt_ps(a);
}
CYSKALYR_KERNEL_INLINE float reduceMaxF(WideF a) noexcept {
    const __m128 four = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 two = _mm_max_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_max_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}
CYSKALYR_KERNEL_INLINE float reduceMinF(WideF a) noexcept {
    const __m128 four = _mm_min_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 two = _mm_min_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_min_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}
#else
CYSKALYR_KERNEL_INLINE MaskF cmpGtF(WideF a, WideF b) noexcept {
    return _mm_cmpgt_ps(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF orM(MaskF a, MaskF b) noexcept {
    return _mm_or_ps(a, b);
}
CYSKALYR_KERNEL_INLINE unsigned bitsM(MaskF m) noexcept {
    return static_cast<unsigned>(_mm_movemask_ps(m));
}
CYSKALYR_KERNEL_INLINE WideF subF(WideF a, WideF b) noexcept {
    return _mm_sub_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF maxF(WideF a, WideF b) noexcept {
    return _mm_max_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF minF(WideF a, WideF b) noexcept {
    return _mm_min_ps(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF cmpGeF(WideF a, WideF b) noexcept {
    return _mm_cmpge_ps(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF andM(MaskF a, MaskF b) noexcept {
    return _mm_and_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF selectF(MaskF m, WideF a, WideF b) noexcept {
    return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b));
}
CYSKALYR_KERNEL_INLINE WideF loadPartialF(const float* p, std::size_t n) noexcept {
    float padded[4] = {};
    for (std::size_t k = 0; k < n; ++k) {
        padded[k] = p[k];
    }
    return _mm_loadu_ps(padded);
}
CYSKALYR_KERNEL_INLINE void storePartialF(float* p, std::size_t n, WideF v) noexcept {
    float lanes[4];
    _mm_storeu_ps(lanes, v);
    for (std::size_t k = 0; k < n; ++k) {
        p[k] = lanes[k];
    }
}
CYSKALYR_KERNEL_INLINE WideF sqrtF(WideF a) noexcept {
    return _mm_sqrt_ps(a);
}
CYSKALYR_KERNEL_INLINE float reduceMaxF(WideF a) noexcept {
    const __m128 two = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}
CYSKALYR_KERNEL_INLINE float reduceMinF(WideF a) noexcept {
    const __m128 two = _mm_min_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_min_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}
#endif

/// minF / maxF for the running bounds of an array. `kNumberMinSkipsEveryNaN` tells whether they skip
/// every NaN of `v` as minF and maxF do (true here: they are the same instructions).
inline constexpr bool kNumberMinSkipsEveryNaN = true;
CYSKALYR_KERNEL_INLINE WideF minNumberF(WideF v, WideF m) noexcept {
    return minF(v, m);
}
CYSKALYR_KERNEL_INLINE WideF maxNumberF(WideF v, WideF m) noexcept {
    return maxF(v, m);
}

/// Records k, k + 4, k + 8 ... of an array of records, one per 128-bit lane.
CYSKALYR_KERNEL_INLINE WideF recordRow(const float* first, std::size_t stride, std::size_t k) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    __m512 row = _mm512_castps128_ps512(_mm_loadu_ps(recordAt(first, stride, k)));
    row = _mm512_insertf32x4(row, _mm_loadu_ps(recordAt(first, stride, k + 4)), 1);
    row = _mm512_insertf32x4(row, _mm_loadu_ps(recordAt(first, stride, k + 8)), 2);
    return _mm512_insertf32x4(row, _mm_loadu_ps(recordAt(first, stride, k + 12)), 3);
#elif CYSKALYR_KERNEL_ISA_AVX2
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(recordAt(first, stride, k))),
                                _mm_loadu_ps(recordAt(first, stride, k + 4)), 1);
#else
    return _mm_loadu_ps(recordAt(first, stride, k));
#endif
}
/// kLanes records of four floats each, `stride` bytes apart, as four vectors: `a` holds the first
/// float of every record, `b` the second, `c` the third, `d` the fourth. Reads 16 bytes per record;
/// the four-by-four transposition is done in the registers, lane by lane.
CYSKALYR_KERNEL_INLINE void loadRecords4(const float* first, std::size_t stride, WideF& a, WideF& b, WideF& c,
                                         WideF& d) noexcept {
    const WideF r0 = recordRow(first, stride, 0);
    const WideF r1 = recordRow(first, stride, 1);
    const WideF r2 = recordRow(first, stride, 2);
    const WideF r3 = recordRow(first, stride, 3);
    const WideF t0 = CYSKALYR_KERNEL_MM(unpacklo_ps)(r0, r1); // a0 a1 b0 b1
    const WideF t1 = CYSKALYR_KERNEL_MM(unpackhi_ps)(r0, r1); // c0 c1 d0 d1
    const WideF t2 = CYSKALYR_KERNEL_MM(unpacklo_ps)(r2, r3); // a2 a3 b2 b3
    const WideF t3 = CYSKALYR_KERNEL_MM(unpackhi_ps)(r2, r3); // c2 c3 d2 d3
    a = CYSKALYR_KERNEL_MM(shuffle_ps)(t0, t2, 0x44);
    b = CYSKALYR_KERNEL_MM(shuffle_ps)(t0, t2, 0xEE);
    c = CYSKALYR_KERNEL_MM(shuffle_ps)(t1, t3, 0x44);
    d = CYSKALYR_KERNEL_MM(shuffle_ps)(t1, t3, 0xEE);
}

/// The vector whose 128-bit lane l is the four floats at p + l * stride.
#if CYSKALYR_KERNEL_ISA_SSE
CYSKALYR_KERNEL_INLINE WideA loadLanes(const float* p, std::size_t) noexcept {
    return _mm_loadu_ps(p);
}
CYSKALYR_KERNEL_INLINE void storeLanes(float* p, std::size_t, WideA v) noexcept {
    _mm_storeu_ps(p, v);
}
#else
CYSKALYR_KERNEL_INLINE WideA loadLanes(const float* p, std::size_t stride) noexcept {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)), _mm_loadu_ps(p + stride), 1);
}
CYSKALYR_KERNEL_INLINE void storeLanes(float* p, std::size_t stride, WideA v) noexcept {
    _mm_storeu_ps(p, _mm256_castps256_ps128(v));
    _mm_storeu_ps(p + stride, _mm256_extractf128_ps(v, 1));
}
#endif

/// Element indices of a per-lane shuffle: lanes (a[e0], a[e1], b[e2], b[e3]).
#define CYSKALYR_KERNEL_SHUFFLE(a, b, e0, e1, e2, e3)                                                                  \
    CYSKALYR_KERNEL_MMA(shuffle_ps)((a), (b), ((e3) << 6) | ((e2) << 4) | ((e1) << 2) | (e0))

/// kLanesA points x y z x y z ... into three vectors. Inside each 128-bit lane, four points are
///   v0 = x0 y0 z0 x1    v1 = y1 z1 x2 y2    v2 = z2 x3 y3 z3
CYSKALYR_KERNEL_INLINE void loadAos3(const float* p, WideA& x, WideA& y, WideA& z) noexcept {
    const WideA v0 = loadLanes(p, 12);
    const WideA v1 = loadLanes(p + 4, 12);
    const WideA v2 = loadLanes(p + 8, 12);
    const WideA x2y2x3y3 = CYSKALYR_KERNEL_SHUFFLE(v1, v2, 2, 3, 1, 2);
    const WideA y0z0y1z1 = CYSKALYR_KERNEL_SHUFFLE(v0, v1, 1, 2, 0, 1);
    x = CYSKALYR_KERNEL_SHUFFLE(v0, x2y2x3y3, 0, 3, 0, 2);
    y = CYSKALYR_KERNEL_SHUFFLE(y0z0y1z1, x2y2x3y3, 0, 2, 1, 3);
    z = CYSKALYR_KERNEL_SHUFFLE(y0z0y1z1, v2, 1, 3, 0, 3);
}
CYSKALYR_KERNEL_INLINE void storeAos3(float* p, WideA x, WideA y, WideA z) noexcept {
    const WideA x0x2y0y2 = CYSKALYR_KERNEL_SHUFFLE(x, y, 0, 2, 0, 2);
    const WideA z0z2x1x3 = CYSKALYR_KERNEL_SHUFFLE(z, x, 0, 2, 1, 3);
    const WideA y1y3z1z3 = CYSKALYR_KERNEL_SHUFFLE(y, z, 1, 3, 1, 3);
    storeLanes(p, 12, CYSKALYR_KERNEL_SHUFFLE(x0x2y0y2, z0z2x1x3, 0, 2, 0, 2));
    storeLanes(p + 4, 12, CYSKALYR_KERNEL_SHUFFLE(y1y3z1z3, x0x2y0y2, 0, 2, 1, 3));
    storeLanes(p + 8, 12, CYSKALYR_KERNEL_SHUFFLE(z0z2x1x3, y1y3z1z3, 1, 3, 1, 3));
}
/// kLanesA points as x y z w x y z w ...
CYSKALYR_KERNEL_INLINE void storeAos4(float* p, WideA x, WideA y, WideA z, WideA w) noexcept {
    const WideA x0y0x1y1 = CYSKALYR_KERNEL_MMA(unpacklo_ps)(x, y);
    const WideA z0w0z1w1 = CYSKALYR_KERNEL_MMA(unpacklo_ps)(z, w);
    const WideA x2y2x3y3 = CYSKALYR_KERNEL_MMA(unpackhi_ps)(x, y);
    const WideA z2w2z3w3 = CYSKALYR_KERNEL_MMA(unpackhi_ps)(z, w);
    storeLanes(p, 16, CYSKALYR_KERNEL_SHUFFLE(x0y0x1y1, z0w0z1w1, 0, 1, 0, 1));
    storeLanes(p + 4, 16, CYSKALYR_KERNEL_SHUFFLE(x0y0x1y1, z0w0z1w1, 2, 3, 2, 3));
    storeLanes(p + 8, 16, CYSKALYR_KERNEL_SHUFFLE(x2y2x3y3, z2w2z3w3, 0, 1, 0, 1));
    storeLanes(p + 12, 16, CYSKALYR_KERNEL_SHUFFLE(x2y2x3y3, z2w2z3w3, 2, 3, 2, 3));
}

// Groups of four: one 128-bit lane per matrix row or column.
//
// Matrices are read and written 16 bytes at a time, whatever the width of the arithmetic. A Mat4 /
// Mat3x4 is aligned to 16 bytes, so a 16-byte access never straddles a cache line, whereas a 32-
// or 64-byte access does for most positions of an array. That matters more than the instruction
// count: on Zen 4, a line-straddling load or store whose address matches a recent access of the
// other array in its low 16 bits (output array 64 KiB + a few bytes after the input, which is what
// two consecutive heap blocks give) costs about five times the whole matrix product.
// For the same reason the AVX-512 unit multiplies matrices with 256-bit vectors: 512-bit ones
// gain nothing on a 4x4 product and need more of those accesses.
#if CYSKALYR_KERNEL_ISA_SSE
inline constexpr std::size_t kQuads = 1;
inline constexpr std::size_t kMat3x4Steps = 3;
using QuadsF = __m128;
CYSKALYR_KERNEL_INLINE QuadsF loadQ(const float* p) noexcept {
    return _mm_loadu_ps(p);
}
CYSKALYR_KERNEL_INLINE void storeQ(float* p, QuadsF q) noexcept {
    _mm_storeu_ps(p, q);
}
/// The four floats at p, repeated in every group.
CYSKALYR_KERNEL_INLINE QuadsF broadcastQ(const float* p) noexcept {
    return _mm_loadu_ps(p);
}
/// The rows of a Mat3x4 handled by step `step`: one row per step.
CYSKALYR_KERNEL_INLINE QuadsF loadRowsQ(const float* p, std::size_t step) noexcept {
    return _mm_loadu_ps(p + 4 * step);
}
CYSKALYR_KERNEL_INLINE void storeRowsQ(float* p, std::size_t step, QuadsF q) noexcept {
    _mm_storeu_ps(p + 4 * step, q);
}
CYSKALYR_KERNEL_INLINE QuadsF addQ(QuadsF a, QuadsF b) noexcept {
    return _mm_add_ps(a, b);
}
CYSKALYR_KERNEL_INLINE QuadsF mulQ(QuadsF a, QuadsF b) noexcept {
    return _mm_mul_ps(a, b);
}
#define CYSKALYR_KERNEL_SHUFFLE_Q(a, b, e0, e1, e2, e3)                                                                \
    _mm_shuffle_ps((a), (b), ((e3) << 6) | ((e2) << 4) | ((e1) << 2) | (e0))
#else
inline constexpr std::size_t kQuads = 2;
inline constexpr std::size_t kMat3x4Steps = 2;
using QuadsF = __m256;
CYSKALYR_KERNEL_INLINE QuadsF loadQ(const float* p) noexcept {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)), _mm_loadu_ps(p + 4), 1);
}
CYSKALYR_KERNEL_INLINE void storeQ(float* p, QuadsF q) noexcept {
    _mm_storeu_ps(p, _mm256_castps256_ps128(q));
    _mm_storeu_ps(p + 4, _mm256_extractf128_ps(q, 1));
}
/// The four floats at p, repeated in every group.
CYSKALYR_KERNEL_INLINE QuadsF broadcastQ(const float* p) noexcept {
    return _mm256_broadcast_ps(reinterpret_cast<const __m128*>(p));
}
/// The rows of a Mat3x4 handled by step `step`: rows 0-1, then rows 1-2 (row 1 is computed twice,
/// with the same result; nothing is read past the matrix).
CYSKALYR_KERNEL_INLINE QuadsF loadRowsQ(const float* p, std::size_t step) noexcept {
    return loadQ(p + 4 * step);
}
CYSKALYR_KERNEL_INLINE void storeRowsQ(float* p, std::size_t step, QuadsF q) noexcept {
    storeQ(p + 4 * step, q);
}
CYSKALYR_KERNEL_INLINE QuadsF addQ(QuadsF a, QuadsF b) noexcept {
    return _mm256_add_ps(a, b);
}
CYSKALYR_KERNEL_INLINE QuadsF mulQ(QuadsF a, QuadsF b) noexcept {
    return _mm256_mul_ps(a, b);
}
#define CYSKALYR_KERNEL_SHUFFLE_Q(a, b, e0, e1, e2, e3)                                                                \
    _mm256_shuffle_ps((a), (b), ((e3) << 6) | ((e2) << 4) | ((e1) << 2) | (e0))
#endif
CYSKALYR_KERNEL_INLINE QuadsF splatQ0(QuadsF q) noexcept {
    return CYSKALYR_KERNEL_SHUFFLE_Q(q, q, 0, 0, 0, 0);
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ1(QuadsF q) noexcept {
    return CYSKALYR_KERNEL_SHUFFLE_Q(q, q, 1, 1, 1, 1);
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ2(QuadsF q) noexcept {
    return CYSKALYR_KERNEL_SHUFFLE_Q(q, q, 2, 2, 2, 2);
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ3(QuadsF q) noexcept {
    return CYSKALYR_KERNEL_SHUFFLE_Q(q, q, 3, 3, 3, 3);
}
/// Elements 0, 1, 2 of every group from `a`, element 3 from `b`.
CYSKALYR_KERNEL_INLINE QuadsF blendLane3Q(QuadsF a, QuadsF b) noexcept {
    const QuadsF a2a2b3b3 = CYSKALYR_KERNEL_SHUFFLE_Q(a, b, 2, 2, 3, 3);
    return CYSKALYR_KERNEL_SHUFFLE_Q(a, a2a2b3b3, 0, 1, 0, 2);
}

CYSKALYR_KERNEL_INLINE WideD loadD(const double* p) noexcept {
    return CYSKALYR_KERNEL_MM(loadu_pd)(p);
}
CYSKALYR_KERNEL_INLINE WideD splatD(double v) noexcept {
    return CYSKALYR_KERNEL_MM(set1_pd)(v);
}
CYSKALYR_KERNEL_INLINE WideD subD(WideD a, WideD b) noexcept {
    return CYSKALYR_KERNEL_MM(sub_pd)(a, b);
}
/// Rounds kLanesD doubles to float (to nearest) and stores them.
CYSKALYR_KERNEL_INLINE void storeNarrowD(float* p, WideD v) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    _mm256_storeu_ps(p, _mm512_cvtpd_ps(v));
#elif CYSKALYR_KERNEL_ISA_AVX2
    _mm_storeu_ps(p, _mm256_cvtpd_ps(v));
#else
    _mm_storel_pi(reinterpret_cast<__m64*>(p), _mm_cvtpd_ps(v));
#endif
}

// f64 lanes for the elementary functions (ArrayMath): IEEE operations, comparisons, selections and
// the bit manipulations of an exponent field. The bitwise operations go through the integer
// instructions (the AVX-512 f64 ones need AVX512DQ; the integer ones are AVX512F).
#if CYSKALYR_KERNEL_ISA_AVX512
using MaskD = __mmask8;
using WideDBits = __m512i;
#elif CYSKALYR_KERNEL_ISA_AVX2
using MaskD = __m256d;
using WideDBits = __m256i;
#else
using MaskD = __m128d;
using WideDBits = __m128i;
#endif
/// kLanesD floats, widened to f64 (exactly).
CYSKALYR_KERNEL_INLINE WideD loadWidenD(const float* p) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    return _mm512_cvtps_pd(_mm256_loadu_ps(p));
#elif CYSKALYR_KERNEL_ISA_AVX2
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
#else
    // _mm_loadl_epi64 takes an unaligned pointer (GCC's _mm_load_sd dereferences a double*: UBSan
    // reports two floats at an address that is not a multiple of 8).
    return _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
#endif
}
CYSKALYR_KERNEL_INLINE WideD addD(WideD a, WideD b) noexcept {
    return CYSKALYR_KERNEL_MM(add_pd)(a, b);
}
CYSKALYR_KERNEL_INLINE WideD mulD(WideD a, WideD b) noexcept {
    return CYSKALYR_KERNEL_MM(mul_pd)(a, b);
}
CYSKALYR_KERNEL_INLINE WideD divD(WideD a, WideD b) noexcept {
    return CYSKALYR_KERNEL_MM(div_pd)(a, b);
}
#if CYSKALYR_KERNEL_ISA_AVX512
CYSKALYR_KERNEL_INLINE WideDBits bitsOfD(WideD v) noexcept {
    return _mm512_castpd_si512(v);
}
CYSKALYR_KERNEL_INLINE WideD fromBitsD(WideDBits v) noexcept {
    return _mm512_castsi512_pd(v);
}
CYSKALYR_KERNEL_INLINE WideD andD(WideD a, WideD b) noexcept {
    return fromBitsD(_mm512_and_si512(bitsOfD(a), bitsOfD(b)));
}
CYSKALYR_KERNEL_INLINE WideD orD(WideD a, WideD b) noexcept {
    return fromBitsD(_mm512_or_si512(bitsOfD(a), bitsOfD(b)));
}
CYSKALYR_KERNEL_INLINE WideD xorD(WideD a, WideD b) noexcept {
    return fromBitsD(_mm512_xor_si512(bitsOfD(a), bitsOfD(b)));
}
#elif CYSKALYR_KERNEL_ISA_AVX2
CYSKALYR_KERNEL_INLINE WideDBits bitsOfD(WideD v) noexcept {
    return _mm256_castpd_si256(v);
}
CYSKALYR_KERNEL_INLINE WideD fromBitsD(WideDBits v) noexcept {
    return _mm256_castsi256_pd(v);
}
CYSKALYR_KERNEL_INLINE WideD andD(WideD a, WideD b) noexcept {
    return _mm256_and_pd(a, b);
}
CYSKALYR_KERNEL_INLINE WideD orD(WideD a, WideD b) noexcept {
    return _mm256_or_pd(a, b);
}
CYSKALYR_KERNEL_INLINE WideD xorD(WideD a, WideD b) noexcept {
    return _mm256_xor_pd(a, b);
}
#else
CYSKALYR_KERNEL_INLINE WideDBits bitsOfD(WideD v) noexcept {
    return _mm_castpd_si128(v);
}
CYSKALYR_KERNEL_INLINE WideD fromBitsD(WideDBits v) noexcept {
    return _mm_castsi128_pd(v);
}
CYSKALYR_KERNEL_INLINE WideD andD(WideD a, WideD b) noexcept {
    return _mm_and_pd(a, b);
}
CYSKALYR_KERNEL_INLINE WideD orD(WideD a, WideD b) noexcept {
    return _mm_or_pd(a, b);
}
CYSKALYR_KERNEL_INLINE WideD xorD(WideD a, WideD b) noexcept {
    return _mm_xor_pd(a, b);
}
#endif
/// The 64-bit pattern shifted left / right (logically) by 52 bits.
CYSKALYR_KERNEL_INLINE WideD shiftLeft52D(WideD a) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    return fromBitsD(_mm512_slli_epi64(bitsOfD(a), 52));
#elif CYSKALYR_KERNEL_ISA_AVX2
    return fromBitsD(_mm256_slli_epi64(bitsOfD(a), 52));
#else
    return fromBitsD(_mm_slli_epi64(bitsOfD(a), 52));
#endif
}
CYSKALYR_KERNEL_INLINE WideD shiftRight52D(WideD a) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    return fromBitsD(_mm512_srli_epi64(bitsOfD(a), 52));
#elif CYSKALYR_KERNEL_ISA_AVX2
    return fromBitsD(_mm256_srli_epi64(bitsOfD(a), 52));
#else
    return fromBitsD(_mm_srli_epi64(bitsOfD(a), 52));
#endif
}
/// Rounded toward zero, for |a| < 2^31 (what a conversion to a 32-bit integer and back gives).
CYSKALYR_KERNEL_INLINE WideD truncD(WideD a) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    // Not _mm512_roundscale_pd: unoptimised GCC expands it to a macro whose mask argument fails
    // -Wsign-conversion.
    return _mm512_cvtepi32_pd(_mm512_cvttpd_epi32(a));
#elif CYSKALYR_KERNEL_ISA_AVX2
    return _mm256_round_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
#else
    return _mm_cvtepi32_pd(_mm_cvttpd_epi32(a));
#endif
}
/// Ordered comparisons: false when either is NaN.
#if CYSKALYR_KERNEL_ISA_AVX512
CYSKALYR_KERNEL_INLINE MaskD cmpLtD(WideD a, WideD b) noexcept {
    return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ);
}
CYSKALYR_KERNEL_INLINE MaskD cmpLeD(WideD a, WideD b) noexcept {
    return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ);
}
CYSKALYR_KERNEL_INLINE MaskD cmpEqD(WideD a, WideD b) noexcept {
    return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ);
}
CYSKALYR_KERNEL_INLINE MaskD andMD(MaskD a, MaskD b) noexcept {
    return static_cast<MaskD>(static_cast<unsigned>(a) & static_cast<unsigned>(b));
}
CYSKALYR_KERNEL_INLINE WideD selectD(MaskD m, WideD a, WideD b) noexcept {
    return _mm512_mask_blend_pd(m, b, a);
}
CYSKALYR_KERNEL_INLINE unsigned bitsMD(MaskD m) noexcept {
    return static_cast<unsigned>(m);
}
#elif CYSKALYR_KERNEL_ISA_AVX2
CYSKALYR_KERNEL_INLINE MaskD cmpLtD(WideD a, WideD b) noexcept {
    return _mm256_cmp_pd(a, b, _CMP_LT_OQ);
}
CYSKALYR_KERNEL_INLINE MaskD cmpLeD(WideD a, WideD b) noexcept {
    return _mm256_cmp_pd(a, b, _CMP_LE_OQ);
}
CYSKALYR_KERNEL_INLINE MaskD cmpEqD(WideD a, WideD b) noexcept {
    return _mm256_cmp_pd(a, b, _CMP_EQ_OQ);
}
CYSKALYR_KERNEL_INLINE MaskD andMD(MaskD a, MaskD b) noexcept {
    return _mm256_and_pd(a, b);
}
CYSKALYR_KERNEL_INLINE WideD selectD(MaskD m, WideD a, WideD b) noexcept {
    return _mm256_blendv_pd(b, a, m);
}
CYSKALYR_KERNEL_INLINE unsigned bitsMD(MaskD m) noexcept {
    return static_cast<unsigned>(_mm256_movemask_pd(m));
}
#else
CYSKALYR_KERNEL_INLINE MaskD cmpLtD(WideD a, WideD b) noexcept {
    return _mm_cmplt_pd(a, b);
}
CYSKALYR_KERNEL_INLINE MaskD cmpLeD(WideD a, WideD b) noexcept {
    return _mm_cmple_pd(a, b);
}
CYSKALYR_KERNEL_INLINE MaskD cmpEqD(WideD a, WideD b) noexcept {
    return _mm_cmpeq_pd(a, b);
}
CYSKALYR_KERNEL_INLINE MaskD andMD(MaskD a, MaskD b) noexcept {
    return _mm_and_pd(a, b);
}
CYSKALYR_KERNEL_INLINE WideD selectD(MaskD m, WideD a, WideD b) noexcept {
    return _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b));
}
CYSKALYR_KERNEL_INLINE unsigned bitsMD(MaskD m) noexcept {
    return static_cast<unsigned>(_mm_movemask_pd(m));
}
#endif

// f32 bit manipulations for the fast elementary functions (ArrayMath.inl): the exponent field of
// a float, read and written as an integer (integer instructions: AVX512F has no f32 bitwise ones).
#if CYSKALYR_KERNEL_ISA_AVX512
CYSKALYR_KERNEL_INLINE __m512i bitsOfF(WideF v) noexcept {
    return _mm512_castps_si512(v);
}
CYSKALYR_KERNEL_INLINE WideF fromBitsF(__m512i v) noexcept {
    return _mm512_castsi512_ps(v);
}
CYSKALYR_KERNEL_INLINE WideF andF(WideF a, WideF b) noexcept {
    return fromBitsF(_mm512_and_si512(bitsOfF(a), bitsOfF(b)));
}
CYSKALYR_KERNEL_INLINE WideF orF(WideF a, WideF b) noexcept {
    return fromBitsF(_mm512_or_si512(bitsOfF(a), bitsOfF(b)));
}
CYSKALYR_KERNEL_INLINE WideF xorF(WideF a, WideF b) noexcept {
    return fromBitsF(_mm512_xor_si512(bitsOfF(a), bitsOfF(b)));
}
#elif CYSKALYR_KERNEL_ISA_AVX2
CYSKALYR_KERNEL_INLINE __m256i bitsOfF(WideF v) noexcept {
    return _mm256_castps_si256(v);
}
CYSKALYR_KERNEL_INLINE WideF fromBitsF(__m256i v) noexcept {
    return _mm256_castsi256_ps(v);
}
CYSKALYR_KERNEL_INLINE WideF andF(WideF a, WideF b) noexcept {
    return _mm256_and_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF orF(WideF a, WideF b) noexcept {
    return _mm256_or_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF xorF(WideF a, WideF b) noexcept {
    return _mm256_xor_ps(a, b);
}
#else
CYSKALYR_KERNEL_INLINE __m128i bitsOfF(WideF v) noexcept {
    return _mm_castps_si128(v);
}
CYSKALYR_KERNEL_INLINE WideF fromBitsF(__m128i v) noexcept {
    return _mm_castsi128_ps(v);
}
CYSKALYR_KERNEL_INLINE WideF andF(WideF a, WideF b) noexcept {
    return _mm_and_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF orF(WideF a, WideF b) noexcept {
    return _mm_or_ps(a, b);
}
CYSKALYR_KERNEL_INLINE WideF xorF(WideF a, WideF b) noexcept {
    return _mm_xor_ps(a, b);
}
#endif
/// The 32-bit patterns added as integers (modulo 2^32).
CYSKALYR_KERNEL_INLINE WideF addBitsF(WideF a, WideF b) noexcept {
    return fromBitsF(CYSKALYR_KERNEL_MM(add_epi32)(bitsOfF(a), bitsOfF(b)));
}
/// The 32-bit pattern shifted left / right (logically) by 23 bits.
CYSKALYR_KERNEL_INLINE WideF shiftLeft23F(WideF a) noexcept {
    return fromBitsF(CYSKALYR_KERNEL_MM(slli_epi32)(bitsOfF(a), 23));
}
/// The 32-bit pattern shifted left by 30 bits: its second bit lands in the sign bit.
CYSKALYR_KERNEL_INLINE WideF shiftLeft30F(WideF a) noexcept {
    return fromBitsF(CYSKALYR_KERNEL_MM(slli_epi32)(bitsOfF(a), 30));
}
/// The lanes whose 32-bit pattern has its lowest bit set (an odd integer).
CYSKALYR_KERNEL_INLINE MaskF oddBitsF(WideF a) noexcept {
#if CYSKALYR_KERNEL_ISA_AVX512
    return _mm512_test_epi32_mask(bitsOfF(a), _mm512_set1_epi32(1));
#elif CYSKALYR_KERNEL_ISA_AVX2
    const __m256i one = _mm256_set1_epi32(1);
    return fromBitsF(_mm256_cmpeq_epi32(_mm256_and_si256(bitsOfF(a), one), one));
#else
    const __m128i one = _mm_set1_epi32(1);
    return fromBitsF(_mm_cmpeq_epi32(_mm_and_si128(bitsOfF(a), one), one));
#endif
}
CYSKALYR_KERNEL_INLINE WideF shiftRight23F(WideF a) noexcept {
    return fromBitsF(CYSKALYR_KERNEL_MM(srli_epi32)(bitsOfF(a), 23));
}

// ===================================================================================================
#elif CYSKALYR_KERNEL_ISA_NEON
// ===================================================================================================
inline constexpr std::size_t kLanes = 4;
using WideF = float32x4_t;
using MaskF = uint32x4_t;

CYSKALYR_KERNEL_INLINE WideF loadF(const float* p) noexcept {
    return vld1q_f32(p);
}
CYSKALYR_KERNEL_INLINE void storeF(float* p, WideF v) noexcept {
    vst1q_f32(p, v);
}
CYSKALYR_KERNEL_INLINE WideF splatF(float v) noexcept {
    return vdupq_n_f32(v);
}
CYSKALYR_KERNEL_INLINE WideF addF(WideF a, WideF b) noexcept {
    return vaddq_f32(a, b);
}
CYSKALYR_KERNEL_INLINE WideF mulF(WideF a, WideF b) noexcept {
    return vmulq_f32(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF cmpGtF(WideF a, WideF b) noexcept {
    return vcgtq_f32(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF orM(MaskF a, MaskF b) noexcept {
    return vorrq_u32(a, b);
}
CYSKALYR_KERNEL_INLINE unsigned bitsM(MaskF m) noexcept {
    static const std::uint32_t kWeights[4] = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vandq_u32(m, vld1q_u32(kWeights)));
}
CYSKALYR_KERNEL_INLINE WideF subF(WideF a, WideF b) noexcept {
    return vsubq_f32(a, b);
}
// Written as a comparison and a selection: vmaxq_f32 / vminq_f32 treat NaN and signed zeros
// differently from "a > b ? a : b", which is the contract (and what maxps / minps do on x86).
CYSKALYR_KERNEL_INLINE WideF maxF(WideF a, WideF b) noexcept {
    return vbslq_f32(vcgtq_f32(a, b), a, b);
}
CYSKALYR_KERNEL_INLINE WideF minF(WideF a, WideF b) noexcept {
    return vbslq_f32(vcltq_f32(a, b), a, b);
}
CYSKALYR_KERNEL_INLINE MaskF cmpGeF(WideF a, WideF b) noexcept {
    return vcgeq_f32(a, b);
}
CYSKALYR_KERNEL_INLINE MaskF andM(MaskF a, MaskF b) noexcept {
    return vandq_u32(a, b);
}
CYSKALYR_KERNEL_INLINE WideF selectF(MaskF m, WideF a, WideF b) noexcept {
    return vbslq_f32(m, a, b);
}
CYSKALYR_KERNEL_INLINE WideF loadPartialF(const float* p, std::size_t n) noexcept {
    float padded[4] = {};
    for (std::size_t k = 0; k < n; ++k) {
        padded[k] = p[k];
    }
    return vld1q_f32(padded);
}
CYSKALYR_KERNEL_INLINE void storePartialF(float* p, std::size_t n, WideF v) noexcept {
    float lanes[4];
    vst1q_f32(lanes, v);
    for (std::size_t k = 0; k < n; ++k) {
        p[k] = lanes[k];
    }
}
CYSKALYR_KERNEL_INLINE WideF sqrtF(WideF a) noexcept {
    return vsqrtq_f32(a);
}
// Without a NaN in the lanes, vmaxvq_f32 / vminvq_f32 differ from the comparisons only by the
// sign of a zero result, which reduceMaxF / reduceMinF leave unspecified.
CYSKALYR_KERNEL_INLINE float reduceMaxF(WideF a) noexcept {
    return vmaxvq_f32(a);
}
CYSKALYR_KERNEL_INLINE float reduceMinF(WideF a) noexcept {
    return vminvq_f32(a);
}
/// minF / maxF for the running bounds of an array, in ONE instruction instead of a comparison and
/// a selection (FMINNM / FMAXNM: the number when the other operand is a quiet NaN). They return
/// `m` when `v` is a quiet NaN, as minF and maxF do, but a NaN when `v` is a SIGNALLING NaN: hence
/// `kNumberMinSkipsEveryNaN` is false, and the caller must make sure no value was a NaN, or start
/// again with minF / maxF. A value computed by an addition or a multiplication is never
/// signalling: for such a `v` they are exactly minF and maxF. The sign of a zero may differ.
inline constexpr bool kNumberMinSkipsEveryNaN = false;
CYSKALYR_KERNEL_INLINE WideF minNumberF(WideF v, WideF m) noexcept {
    return vminnmq_f32(v, m);
}
CYSKALYR_KERNEL_INLINE WideF maxNumberF(WideF v, WideF m) noexcept {
    return vmaxnmq_f32(v, m);
}
/// kLanes records of four floats each, `stride` bytes apart, as four vectors: `a` holds the first
/// float of every record, `b` the second, `c` the third, `d` the fourth. Reads 16 bytes per record.
CYSKALYR_KERNEL_INLINE void loadRecords4(const float* first, std::size_t stride, WideF& a, WideF& b, WideF& c,
                                         WideF& d) noexcept {
    const float32x4_t r0 = vld1q_f32(recordAt(first, stride, 0));
    const float32x4_t r1 = vld1q_f32(recordAt(first, stride, 1));
    const float32x4_t r2 = vld1q_f32(recordAt(first, stride, 2));
    const float32x4_t r3 = vld1q_f32(recordAt(first, stride, 3));
    const float32x4_t t0 = vzip1q_f32(r0, r2); // a0 a2 b0 b2
    const float32x4_t t1 = vzip2q_f32(r0, r2); // c0 c2 d0 d2
    const float32x4_t t2 = vzip1q_f32(r1, r3); // a1 a3 b1 b3
    const float32x4_t t3 = vzip2q_f32(r1, r3); // c1 c3 d1 d3
    a = vzip1q_f32(t0, t2);
    b = vzip2q_f32(t0, t2);
    c = vzip1q_f32(t1, t3);
    d = vzip2q_f32(t1, t3);
}
inline constexpr std::size_t kLanesA = kLanes;
using WideA = WideF;
CYSKALYR_KERNEL_INLINE WideA splatA(float v) noexcept {
    return vdupq_n_f32(v);
}
CYSKALYR_KERNEL_INLINE void loadAos3(const float* p, WideF& x, WideF& y, WideF& z) noexcept {
    const float32x4x3_t v = vld3q_f32(p);
    x = v.val[0];
    y = v.val[1];
    z = v.val[2];
}
CYSKALYR_KERNEL_INLINE void storeAos3(float* p, WideF x, WideF y, WideF z) noexcept {
    float32x4x3_t v;
    v.val[0] = x;
    v.val[1] = y;
    v.val[2] = z;
    vst3q_f32(p, v);
}
CYSKALYR_KERNEL_INLINE void storeAos4(float* p, WideF x, WideF y, WideF z, WideF w) noexcept {
    float32x4x4_t v;
    v.val[0] = x;
    v.val[1] = y;
    v.val[2] = z;
    v.val[3] = w;
    vst4q_f32(p, v);
}

inline constexpr std::size_t kQuads = 1;
inline constexpr std::size_t kMat3x4Steps = 3;
using QuadsF = float32x4_t;
CYSKALYR_KERNEL_INLINE QuadsF loadQ(const float* p) noexcept {
    return vld1q_f32(p);
}
CYSKALYR_KERNEL_INLINE void storeQ(float* p, QuadsF q) noexcept {
    vst1q_f32(p, q);
}
CYSKALYR_KERNEL_INLINE QuadsF broadcastQ(const float* p) noexcept {
    return vld1q_f32(p);
}
CYSKALYR_KERNEL_INLINE QuadsF loadRowsQ(const float* p, std::size_t step) noexcept {
    return vld1q_f32(p + 4 * step);
}
CYSKALYR_KERNEL_INLINE void storeRowsQ(float* p, std::size_t step, QuadsF q) noexcept {
    vst1q_f32(p + 4 * step, q);
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ0(QuadsF q) noexcept {
    return vdupq_n_f32(vgetq_lane_f32(q, 0));
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ1(QuadsF q) noexcept {
    return vdupq_n_f32(vgetq_lane_f32(q, 1));
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ2(QuadsF q) noexcept {
    return vdupq_n_f32(vgetq_lane_f32(q, 2));
}
CYSKALYR_KERNEL_INLINE QuadsF splatQ3(QuadsF q) noexcept {
    return vdupq_n_f32(vgetq_lane_f32(q, 3));
}
CYSKALYR_KERNEL_INLINE QuadsF addQ(QuadsF a, QuadsF b) noexcept {
    return vaddq_f32(a, b);
}
CYSKALYR_KERNEL_INLINE QuadsF mulQ(QuadsF a, QuadsF b) noexcept {
    return vmulq_f32(a, b);
}
CYSKALYR_KERNEL_INLINE QuadsF blendLane3Q(QuadsF a, QuadsF b) noexcept {
    return vsetq_lane_f32(vgetq_lane_f32(b, 3), a, 3);
}

inline constexpr std::size_t kLanesD = 2;
using WideD = float64x2_t;
CYSKALYR_KERNEL_INLINE WideD loadD(const double* p) noexcept {
    return vld1q_f64(p);
}
CYSKALYR_KERNEL_INLINE WideD splatD(double v) noexcept {
    return vdupq_n_f64(v);
}
CYSKALYR_KERNEL_INLINE WideD subD(WideD a, WideD b) noexcept {
    return vsubq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE void storeNarrowD(float* p, WideD v) noexcept {
    vst1_f32(p, vcvt_f32_f64(v));
}

// f64 lanes for the elementary functions (ArrayMath): IEEE operations, comparisons, selections and
// the bit manipulations of an exponent field.
using MaskD = uint64x2_t;
/// kLanesD floats, widened to f64 (exactly).
CYSKALYR_KERNEL_INLINE WideD loadWidenD(const float* p) noexcept {
    return vcvt_f64_f32(vld1_f32(p));
}
CYSKALYR_KERNEL_INLINE WideD addD(WideD a, WideD b) noexcept {
    return vaddq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE WideD mulD(WideD a, WideD b) noexcept {
    return vmulq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE WideD divD(WideD a, WideD b) noexcept {
    return vdivq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE WideD andD(WideD a, WideD b) noexcept {
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
}
CYSKALYR_KERNEL_INLINE WideD orD(WideD a, WideD b) noexcept {
    return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
}
CYSKALYR_KERNEL_INLINE WideD xorD(WideD a, WideD b) noexcept {
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
}
/// The 64-bit pattern shifted left / right (logically) by 52 bits.
CYSKALYR_KERNEL_INLINE WideD shiftLeft52D(WideD a) noexcept {
    return vreinterpretq_f64_u64(vshlq_n_u64(vreinterpretq_u64_f64(a), 52));
}
CYSKALYR_KERNEL_INLINE WideD shiftRight52D(WideD a) noexcept {
    return vreinterpretq_f64_u64(vshrq_n_u64(vreinterpretq_u64_f64(a), 52));
}
/// Rounded toward zero, for |a| < 2^31 (what a conversion to a 32-bit integer and back gives).
CYSKALYR_KERNEL_INLINE WideD truncD(WideD a) noexcept {
    return vrndq_f64(a);
}
/// Ordered comparisons: false when either is NaN.
CYSKALYR_KERNEL_INLINE MaskD cmpLtD(WideD a, WideD b) noexcept {
    return vcltq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE MaskD cmpLeD(WideD a, WideD b) noexcept {
    return vcleq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE MaskD cmpEqD(WideD a, WideD b) noexcept {
    return vceqq_f64(a, b);
}
CYSKALYR_KERNEL_INLINE MaskD andMD(MaskD a, MaskD b) noexcept {
    return vandq_u64(a, b);
}
CYSKALYR_KERNEL_INLINE WideD selectD(MaskD m, WideD a, WideD b) noexcept {
    return vbslq_f64(m, a, b);
}
CYSKALYR_KERNEL_INLINE unsigned bitsMD(MaskD m) noexcept {
    return static_cast<unsigned>(vgetq_lane_u64(m, 0) & 1u) | (static_cast<unsigned>(vgetq_lane_u64(m, 1) & 1u) << 1);
}

// f32 bit manipulations for the fast elementary functions (ArrayMath.inl): the exponent field of
// a float, read and written as an integer.
CYSKALYR_KERNEL_INLINE WideF andF(WideF a, WideF b) noexcept {
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}
CYSKALYR_KERNEL_INLINE WideF orF(WideF a, WideF b) noexcept {
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}
CYSKALYR_KERNEL_INLINE WideF xorF(WideF a, WideF b) noexcept {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}
/// The 32-bit patterns added as integers (modulo 2^32).
CYSKALYR_KERNEL_INLINE WideF addBitsF(WideF a, WideF b) noexcept {
    return vreinterpretq_f32_u32(vaddq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}
/// The 32-bit pattern shifted left / right (logically) by 23 bits.
CYSKALYR_KERNEL_INLINE WideF shiftLeft23F(WideF a) noexcept {
    return vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_f32(a), 23));
}
/// The 32-bit pattern shifted left by 30 bits: its second bit lands in the sign bit.
CYSKALYR_KERNEL_INLINE WideF shiftLeft30F(WideF a) noexcept {
    return vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_f32(a), 30));
}
/// The lanes whose 32-bit pattern has its lowest bit set (an odd integer).
CYSKALYR_KERNEL_INLINE MaskF oddBitsF(WideF a) noexcept {
    return vtstq_u32(vreinterpretq_u32_f32(a), vdupq_n_u32(1));
}
CYSKALYR_KERNEL_INLINE WideF shiftRight23F(WideF a) noexcept {
    return vreinterpretq_f32_u32(vshrq_n_u32(vreinterpretq_u32_f32(a), 23));
}

#else
#error "Wide.h: define one CYSKALYR_KERNEL_ISA_* macro to 1"
#endif

/// 1 when WideA (interleaved arrays) is another type than WideF (separate arrays).
#if !defined(CYSKALYR_KERNEL_WIDE_A_IS_DISTINCT)
#define CYSKALYR_KERNEL_WIDE_A_IS_DISTINCT 0
#endif

// ===================================================================================================
// a * b + c
// ===================================================================================================
// mulAddF(a, b, c) = a * b + c and addMulF(c, a, b) = c + a * b (two spellings so that the exact
// units keep the operand order of the scalar functions); mulAddQ is the same on QuadsF.
#if !defined(CYSKALYR_KERNEL_FUSED)
#define CYSKALYR_KERNEL_FUSED 0
#endif

#if !CYSKALYR_KERNEL_FUSED
// Exact units: a multiplication, then an addition, each rounded.
CYSKALYR_KERNEL_INLINE WideF mulAddF(WideF a, WideF b, WideF c) noexcept {
    return addF(mulF(a, b), c);
}
CYSKALYR_KERNEL_INLINE WideF addMulF(WideF c, WideF a, WideF b) noexcept {
    return addF(c, mulF(a, b));
}
#if CYSKALYR_KERNEL_WIDE_A_IS_DISTINCT
CYSKALYR_KERNEL_INLINE WideA mulAddF(WideA a, WideA b, WideA c) noexcept {
    return addF(mulF(a, b), c);
}
CYSKALYR_KERNEL_INLINE WideA addMulF(WideA c, WideA a, WideA b) noexcept {
    return addF(c, mulF(a, b));
}
#endif
CYSKALYR_KERNEL_INLINE QuadsF mulAddQ(QuadsF a, QuadsF b, QuadsF c) noexcept {
    return addQ(mulQ(a, b), c);
}

#elif CYSKALYR_KERNEL_ISA_AVX2 || CYSKALYR_KERNEL_ISA_AVX512
// Fused units, x86: FMA3 (part of cysokl's Avx2 tier, so every CPU that selects these units has it).
CYSKALYR_KERNEL_INLINE WideF mulAddF(WideF a, WideF b, WideF c) noexcept {
    return CYSKALYR_KERNEL_MM(fmadd_ps)(a, b, c);
}
CYSKALYR_KERNEL_INLINE WideF addMulF(WideF c, WideF a, WideF b) noexcept {
    return CYSKALYR_KERNEL_MM(fmadd_ps)(a, b, c);
}
#if CYSKALYR_KERNEL_WIDE_A_IS_DISTINCT
CYSKALYR_KERNEL_INLINE WideA mulAddF(WideA a, WideA b, WideA c) noexcept {
    return _mm256_fmadd_ps(a, b, c);
}
CYSKALYR_KERNEL_INLINE WideA addMulF(WideA c, WideA a, WideA b) noexcept {
    return _mm256_fmadd_ps(a, b, c);
}
#endif
CYSKALYR_KERNEL_INLINE QuadsF mulAddQ(QuadsF a, QuadsF b, QuadsF c) noexcept {
    return _mm256_fmadd_ps(a, b, c);
}

#elif CYSKALYR_KERNEL_ISA_NEON
// Fused units, ARM64: FMLA, part of the baseline.
CYSKALYR_KERNEL_INLINE WideF mulAddF(WideF a, WideF b, WideF c) noexcept {
    return vfmaq_f32(c, a, b);
}
CYSKALYR_KERNEL_INLINE WideF addMulF(WideF c, WideF a, WideF b) noexcept {
    return vfmaq_f32(c, a, b);
}
CYSKALYR_KERNEL_INLINE QuadsF mulAddQ(QuadsF a, QuadsF b, QuadsF c) noexcept {
    return vfmaq_f32(c, a, b);
}

#else
#error "Wide.h: CYSKALYR_KERNEL_FUSED needs an instruction set with a fused multiply-add"
#endif

} // namespace
} // namespace cyskalyr::kernels::CYSKALYR_KERNEL_NAMESPACE
