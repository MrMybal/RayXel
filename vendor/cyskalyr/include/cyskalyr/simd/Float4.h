// CySkalyr - simd/Float4.h
// Four f32 lanes in one register: the portable inline SIMD layer on which Vec4, Quat, Mat4,
// Mat3x4 and Transform are built. Implemented with SSE2 (x64), NEON (ARM64) or plain f32 lanes.
//
//   using namespace cyskalyr::simd;
//   Float4 a = load4(p), b = splat(2.0f);
//   Float4 c = (a + b) * a;                       // lane-wise
//   Float4 d = select(cmpGt(c, a), c, a);         // per-lane choice
//   f32 s = dot3(a, b);                           // (x*x' + y*y') + z*z'
//
// Contract: every function gives the same bits on the three backends.
// - One IEEE-exact operation per lane, never an approximation (no rsqrt / rcp instructions) and
//   never a fused multiply-add: a * b + c is a multiplication followed by an addition.
// - min(a, b) is `b > a ? a : b` and max(a, b) is `a > b ? a : b` in every lane (the SSE
//   semantics): when a lane holds NaN, or the two zeros of opposite sign, the SECOND operand is
//   returned. NEON's native min / max behave differently and are not used.
// - The horizontal sums have a fixed order: dot3 = (x + y) + z, dot4 = (x + y) + (z + w).
// - A NaN lane is a NaN on every backend; its sign and payload are unspecified.
//
// Lane 0 is x (the lowest address when loaded / stored).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/simd/Simd.h"

#include <bit>
#include <cmath>

namespace cyskalyr::simd {

// ===================================================================================================
// Types
// ===================================================================================================
/// Four f32 lanes.
struct Float4 {
#if CYSKALYR_SIMD_SSE2
    __m128 v;
#elif CYSKALYR_SIMD_NEON
    float32x4_t v;
#else
    f32 v[4];
#endif
};

/// Result of a lane-wise comparison: each lane is all ones (true) or all zeros (false).
struct Mask4 {
#if CYSKALYR_SIMD_SSE2
    __m128 v;
#elif CYSKALYR_SIMD_NEON
    uint32x4_t v;
#else
    u32 v[4];
#endif
};

// ===================================================================================================
// SSE2
// ===================================================================================================
#if CYSKALYR_SIMD_SSE2

[[nodiscard]] CY_FORCEINLINE Float4 zero() noexcept {
    return {_mm_setzero_ps()};
}
[[nodiscard]] CY_FORCEINLINE Float4 splat(f32 value) noexcept {
    return {_mm_set1_ps(value)};
}
[[nodiscard]] CY_FORCEINLINE Float4 set(f32 x, f32 y, f32 z, f32 w) noexcept {
    return {_mm_set_ps(w, z, y, x)};
}

/// Loads 4 floats from any address.
[[nodiscard]] CY_FORCEINLINE Float4 load4(const f32* p) noexcept {
    return {_mm_loadu_ps(p)};
}
/// Loads 4 floats from a 16-byte aligned address.
[[nodiscard]] CY_FORCEINLINE Float4 load4a(const f32* p) noexcept {
    return {_mm_load_ps(p)};
}
// The two-float half of load3 / load2 / store3 / store2. Under Clang it is read and written as a
// vector of two floats (movlps) rather than as a 64-bit integer (movq): the same bits, and a Vec3
// that was just computed component by component - cross(a - b, c - d) - then stays in registers.
// With the integer form Clang kept such a temporary in memory, where the 8-byte load waited for
// two 4-byte stores to retire (1.66 ns -> 1.03 ns on that expression, Clang 23). GCC and MSVC
// compile the float form as a merge into a register, which is slower for them (cross on two
// arrays 0.68 -> 0.93 ns with GCC 13, cross(a - b, c - d) 2.0 -> 12.5 ns with MSVC 19.40): they
// keep the integer form.

/// Loads exactly 2 floats; lanes z and w are +0.
[[nodiscard]] CY_FORCEINLINE Float4 load2(const f32* p) noexcept {
#if defined(__clang__)
    return {_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(p))};
#else
    return {_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)))};
#endif
}
/// Loads exactly 3 floats (no read past p[2]); lane w is +0.
[[nodiscard]] CY_FORCEINLINE Float4 load3(const f32* p) noexcept {
    return {_mm_movelh_ps(load2(p).v, _mm_load_ss(p + 2))};
}

CY_FORCEINLINE void store4(f32* p, Float4 a) noexcept {
    _mm_storeu_ps(p, a.v);
}
CY_FORCEINLINE void store4a(f32* p, Float4 a) noexcept {
    _mm_store_ps(p, a.v);
}
CY_FORCEINLINE void store2(f32* p, Float4 a) noexcept {
#if defined(__clang__)
    _mm_storel_pi(reinterpret_cast<__m64*>(p), a.v);
#else
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_castps_si128(a.v));
#endif
}
/// Stores lanes x, y, z (no write past p[2]).
CY_FORCEINLINE void store3(f32* p, Float4 a) noexcept {
    store2(p, a);
    _mm_store_ss(p + 2, _mm_movehl_ps(a.v, a.v));
}

[[nodiscard]] CY_FORCEINLINE f32 getX(Float4 a) noexcept {
    return _mm_cvtss_f32(a.v);
}
/// Lane `Lane` (0 = x ... 3 = w).
template <int Lane> [[nodiscard]] CY_FORCEINLINE f32 get(Float4 a) noexcept {
    static_assert(Lane >= 0 && Lane < 4);
    return _mm_cvtss_f32(_mm_shuffle_ps(a.v, a.v, _MM_SHUFFLE(Lane, Lane, Lane, Lane)));
}

[[nodiscard]] CY_FORCEINLINE Float4 operator+(Float4 a, Float4 b) noexcept {
    return {_mm_add_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator-(Float4 a, Float4 b) noexcept {
    return {_mm_sub_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator*(Float4 a, Float4 b) noexcept {
    return {_mm_mul_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator/(Float4 a, Float4 b) noexcept {
    return {_mm_div_ps(a.v, b.v)};
}
/// Flips the sign bit of every lane.
[[nodiscard]] CY_FORCEINLINE Float4 operator-(Float4 a) noexcept {
    return {_mm_xor_ps(a.v, _mm_set1_ps(-0.0f))};
}
/// Bitwise exclusive or of the lanes: bitXor(v, set(-0.0f, 0.0f, ...)) flips chosen sign bits.
[[nodiscard]] CY_FORCEINLINE Float4 bitXor(Float4 a, Float4 b) noexcept {
    return {_mm_xor_ps(a.v, b.v)};
}
/// Clears the sign bit of every lane.
[[nodiscard]] CY_FORCEINLINE Float4 abs(Float4 a) noexcept {
    return {_mm_andnot_ps(_mm_set1_ps(-0.0f), a.v)};
}
/// Correctly rounded square root of every lane.
[[nodiscard]] CY_FORCEINLINE Float4 sqrt(Float4 a) noexcept {
    return {_mm_sqrt_ps(a.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4(min)(Float4 a, Float4 b) noexcept {
    return {_mm_min_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4(max)(Float4 a, Float4 b) noexcept {
    return {_mm_max_ps(a.v, b.v)};
}

[[nodiscard]] CY_FORCEINLINE Mask4 cmpEq(Float4 a, Float4 b) noexcept {
    return {_mm_cmpeq_ps(a.v, b.v)};
}
/// True in a lane when the values differ or either is NaN (like !=).
[[nodiscard]] CY_FORCEINLINE Mask4 cmpNe(Float4 a, Float4 b) noexcept {
    return {_mm_cmpneq_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpGt(Float4 a, Float4 b) noexcept {
    return {_mm_cmpgt_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpGe(Float4 a, Float4 b) noexcept {
    return {_mm_cmpge_ps(a.v, b.v)};
}

[[nodiscard]] CY_FORCEINLINE Mask4 operator&(Mask4 a, Mask4 b) noexcept {
    return {_mm_and_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 operator|(Mask4 a, Mask4 b) noexcept {
    return {_mm_or_ps(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 operator~(Mask4 a) noexcept {
    return {_mm_xor_ps(a.v, _mm_castsi128_ps(_mm_set1_epi32(-1)))};
}
/// Bit i is set when lane i is true.
[[nodiscard]] CY_FORCEINLINE u32 moveMask(Mask4 m) noexcept {
    return static_cast<u32>(_mm_movemask_ps(m.v));
}
/// Lane-wise `mask ? a : b`.
[[nodiscard]] CY_FORCEINLINE Float4 select(Mask4 mask, Float4 a, Float4 b) noexcept {
    return {_mm_or_ps(_mm_and_ps(mask.v, a.v), _mm_andnot_ps(mask.v, b.v))};
}

/// (a[I0], a[I1], a[I2], a[I3]).
template <int I0, int I1, int I2, int I3> [[nodiscard]] CY_FORCEINLINE Float4 swizzle(Float4 a) noexcept {
    static_assert(I0 >= 0 && I0 < 4 && I1 >= 0 && I1 < 4 && I2 >= 0 && I2 < 4 && I3 >= 0 && I3 < 4);
    return {_mm_shuffle_ps(a.v, a.v, _MM_SHUFFLE(I3, I2, I1, I0))};
}
/// (a[A0], a[A1], b[B2], b[B3]).
template <int A0, int A1, int B2, int B3> [[nodiscard]] CY_FORCEINLINE Float4 shuffle(Float4 a, Float4 b) noexcept {
    static_assert(A0 >= 0 && A0 < 4 && A1 >= 0 && A1 < 4 && B2 >= 0 && B2 < 4 && B3 >= 0 && B3 < 4);
    return {_mm_shuffle_ps(a.v, b.v, _MM_SHUFFLE(B3, B2, A1, A0))};
}

/// (x + y) + z of the lanes.
[[nodiscard]] CY_FORCEINLINE f32 sum3(Float4 a) noexcept {
    const __m128 xy = _mm_add_ss(a.v, _mm_shuffle_ps(a.v, a.v, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(_mm_add_ss(xy, _mm_movehl_ps(a.v, a.v)));
}
/// (x + y) + (z + w) of the lanes.
[[nodiscard]] CY_FORCEINLINE f32 sum4(Float4 a) noexcept {
    const __m128 pairs = _mm_add_ps(a.v, _mm_shuffle_ps(a.v, a.v, _MM_SHUFFLE(2, 3, 0, 1))); // (x+y, ., z+w, .)
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(pairs, pairs)));
}

/// Transposes the 4 x 4 block whose rows are a, b, c, d: afterwards `a` holds the four lanes x
/// (a.x, b.x, c.x, d.x), `b` the four lanes y, `c` the lanes z and `d` the lanes w.
CY_FORCEINLINE void transpose4(Float4& a, Float4& b, Float4& c, Float4& d) noexcept {
    const __m128 lowAB = _mm_unpacklo_ps(a.v, b.v);  // a.x b.x a.y b.y
    const __m128 lowCD = _mm_unpacklo_ps(c.v, d.v);  // c.x d.x c.y d.y
    const __m128 highAB = _mm_unpackhi_ps(a.v, b.v); // a.z b.z a.w b.w
    const __m128 highCD = _mm_unpackhi_ps(c.v, d.v); // c.z d.z c.w d.w
    a.v = _mm_movelh_ps(lowAB, lowCD);
    b.v = _mm_movehl_ps(lowCD, lowAB);
    c.v = _mm_movelh_ps(highAB, highCD);
    d.v = _mm_movehl_ps(highCD, highAB);
}

// ===================================================================================================
// NEON (AArch64)
// ===================================================================================================
#elif CYSKALYR_SIMD_NEON

[[nodiscard]] CY_FORCEINLINE Float4 zero() noexcept {
    return {vdupq_n_f32(0.0f)};
}
[[nodiscard]] CY_FORCEINLINE Float4 splat(f32 value) noexcept {
    return {vdupq_n_f32(value)};
}
[[nodiscard]] CY_FORCEINLINE Float4 set(f32 x, f32 y, f32 z, f32 w) noexcept {
    const f32 lanes[4] = {x, y, z, w};
    return {vld1q_f32(lanes)};
}

[[nodiscard]] CY_FORCEINLINE Float4 load4(const f32* p) noexcept {
    return {vld1q_f32(p)};
}
[[nodiscard]] CY_FORCEINLINE Float4 load4a(const f32* p) noexcept {
    return {vld1q_f32(p)};
}
[[nodiscard]] CY_FORCEINLINE Float4 load3(const f32* p) noexcept {
    return {vcombine_f32(vld1_f32(p), vset_lane_f32(p[2], vdup_n_f32(0.0f), 0))};
}
[[nodiscard]] CY_FORCEINLINE Float4 load2(const f32* p) noexcept {
    return {vcombine_f32(vld1_f32(p), vdup_n_f32(0.0f))};
}

CY_FORCEINLINE void store4(f32* p, Float4 a) noexcept {
    vst1q_f32(p, a.v);
}
CY_FORCEINLINE void store4a(f32* p, Float4 a) noexcept {
    vst1q_f32(p, a.v);
}
CY_FORCEINLINE void store3(f32* p, Float4 a) noexcept {
    vst1_f32(p, vget_low_f32(a.v));
    p[2] = vgetq_lane_f32(a.v, 2);
}
CY_FORCEINLINE void store2(f32* p, Float4 a) noexcept {
    vst1_f32(p, vget_low_f32(a.v));
}

[[nodiscard]] CY_FORCEINLINE f32 getX(Float4 a) noexcept {
    return vgetq_lane_f32(a.v, 0);
}
template <int Lane> [[nodiscard]] CY_FORCEINLINE f32 get(Float4 a) noexcept {
    static_assert(Lane >= 0 && Lane < 4);
    return vgetq_lane_f32(a.v, Lane);
}

[[nodiscard]] CY_FORCEINLINE Float4 operator+(Float4 a, Float4 b) noexcept {
    return {vaddq_f32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator-(Float4 a, Float4 b) noexcept {
    return {vsubq_f32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator*(Float4 a, Float4 b) noexcept {
    return {vmulq_f32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator/(Float4 a, Float4 b) noexcept {
    return {vdivq_f32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator-(Float4 a) noexcept {
    return {vnegq_f32(a.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 bitXor(Float4 a, Float4 b) noexcept {
    return {vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a.v), vreinterpretq_u32_f32(b.v)))};
}
[[nodiscard]] CY_FORCEINLINE Float4 abs(Float4 a) noexcept {
    return {vabsq_f32(a.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4 sqrt(Float4 a) noexcept {
    return {vsqrtq_f32(a.v)};
}
// vminq_f32 / vmaxq_f32 return NaN when either operand is NaN: the SSE semantics is obtained
// with an explicit comparison and selection.
[[nodiscard]] CY_FORCEINLINE Float4(min)(Float4 a, Float4 b) noexcept {
    return {vbslq_f32(vcgtq_f32(b.v, a.v), a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Float4(max)(Float4 a, Float4 b) noexcept {
    return {vbslq_f32(vcgtq_f32(a.v, b.v), a.v, b.v)};
}

[[nodiscard]] CY_FORCEINLINE Mask4 cmpEq(Float4 a, Float4 b) noexcept {
    return {vceqq_f32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpNe(Float4 a, Float4 b) noexcept {
    return {vmvnq_u32(vceqq_f32(a.v, b.v))};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpGt(Float4 a, Float4 b) noexcept {
    return {vcgtq_f32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpGe(Float4 a, Float4 b) noexcept {
    return {vcgeq_f32(a.v, b.v)};
}

[[nodiscard]] CY_FORCEINLINE Mask4 operator&(Mask4 a, Mask4 b) noexcept {
    return {vandq_u32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 operator|(Mask4 a, Mask4 b) noexcept {
    return {vorrq_u32(a.v, b.v)};
}
[[nodiscard]] CY_FORCEINLINE Mask4 operator~(Mask4 a) noexcept {
    return {vmvnq_u32(a.v)};
}
[[nodiscard]] CY_FORCEINLINE u32 moveMask(Mask4 m) noexcept {
    const u32 bits[4] = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vandq_u32(m.v, vld1q_u32(bits)));
}
[[nodiscard]] CY_FORCEINLINE Float4 select(Mask4 mask, Float4 a, Float4 b) noexcept {
    return {vbslq_f32(mask.v, a.v, b.v)};
}

template <int I0, int I1, int I2, int I3> [[nodiscard]] CY_FORCEINLINE Float4 swizzle(Float4 a) noexcept {
    static_assert(I0 >= 0 && I0 < 4 && I1 >= 0 && I1 < 4 && I2 >= 0 && I2 < 4 && I3 >= 0 && I3 < 4);
    // The rotations of the lanes x, y, z (the shuffles of a cross product) have no single NEON
    // permute: the generic form below becomes three instructions, on the critical path of every
    // cross3. A table lookup is one, with a constant that a loop keeps in a register (measured on a
    // Cortex-A78 class core: rotate(Quat, Vec3) 9.7 ns -> 5.1 ns).
    if constexpr (I3 == 3 && ((I0 == 1 && I1 == 2 && I2 == 0) || (I0 == 2 && I1 == 0 && I2 == 1))) {
        // Bytes 4 i .. 4 i + 3 of the source for each lane i of the result, lowest byte first.
        constexpr u64 kLaneBytes = 0x03020100ull;
        constexpr u64 kLaneStep = 0x04040404ull;
        constexpr u64 kLow = (kLaneBytes + kLaneStep * static_cast<u64>(I0)) |
                             ((kLaneBytes + kLaneStep * static_cast<u64>(I1)) << 32);
        constexpr u64 kHigh = (kLaneBytes + kLaneStep * static_cast<u64>(I2)) |
                              ((kLaneBytes + kLaneStep * static_cast<u64>(I3)) << 32);
        const uint8x16_t table = vcombine_u8(vcreate_u8(kLow), vcreate_u8(kHigh));
        return {vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(a.v), table))};
    }
    float32x4_t r = vdupq_n_f32(vgetq_lane_f32(a.v, I0));
    r = vsetq_lane_f32(vgetq_lane_f32(a.v, I1), r, 1);
    r = vsetq_lane_f32(vgetq_lane_f32(a.v, I2), r, 2);
    r = vsetq_lane_f32(vgetq_lane_f32(a.v, I3), r, 3);
    return {r};
}
template <int A0, int A1, int B2, int B3> [[nodiscard]] CY_FORCEINLINE Float4 shuffle(Float4 a, Float4 b) noexcept {
    static_assert(A0 >= 0 && A0 < 4 && A1 >= 0 && A1 < 4 && B2 >= 0 && B2 < 4 && B3 >= 0 && B3 < 4);
    float32x4_t r = vdupq_n_f32(vgetq_lane_f32(a.v, A0));
    r = vsetq_lane_f32(vgetq_lane_f32(a.v, A1), r, 1);
    r = vsetq_lane_f32(vgetq_lane_f32(b.v, B2), r, 2);
    r = vsetq_lane_f32(vgetq_lane_f32(b.v, B3), r, 3);
    return {r};
}

[[nodiscard]] CY_FORCEINLINE f32 sum3(Float4 a) noexcept {
    return (vgetq_lane_f32(a.v, 0) + vgetq_lane_f32(a.v, 1)) + vgetq_lane_f32(a.v, 2);
}
[[nodiscard]] CY_FORCEINLINE f32 sum4(Float4 a) noexcept {
    return (vgetq_lane_f32(a.v, 0) + vgetq_lane_f32(a.v, 1)) + (vgetq_lane_f32(a.v, 2) + vgetq_lane_f32(a.v, 3));
}

CY_FORCEINLINE void transpose4(Float4& a, Float4& b, Float4& c, Float4& d) noexcept {
    const float32x4_t lowAC = vzip1q_f32(a.v, c.v);  // a.x c.x a.y c.y
    const float32x4_t lowBD = vzip1q_f32(b.v, d.v);  // b.x d.x b.y d.y
    const float32x4_t highAC = vzip2q_f32(a.v, c.v); // a.z c.z a.w c.w
    const float32x4_t highBD = vzip2q_f32(b.v, d.v); // b.z d.z b.w d.w
    a.v = vzip1q_f32(lowAC, lowBD);
    b.v = vzip2q_f32(lowAC, lowBD);
    c.v = vzip1q_f32(highAC, highBD);
    d.v = vzip2q_f32(highAC, highBD);
}

// ===================================================================================================
// Scalar fallback
// ===================================================================================================
#else

namespace fallback {

[[nodiscard]] CY_FORCEINLINE u32 maskOf(bool condition) noexcept {
    return condition ? 0xFFFFFFFFu : 0u;
}
[[nodiscard]] CY_FORCEINLINE f32 selectLane(u32 mask, f32 a, f32 b) noexcept {
    return std::bit_cast<f32>((std::bit_cast<u32>(a) & mask) | (std::bit_cast<u32>(b) & ~mask));
}

} // namespace fallback

[[nodiscard]] CY_FORCEINLINE Float4 zero() noexcept {
    return {{0.0f, 0.0f, 0.0f, 0.0f}};
}
[[nodiscard]] CY_FORCEINLINE Float4 splat(f32 value) noexcept {
    return {{value, value, value, value}};
}
[[nodiscard]] CY_FORCEINLINE Float4 set(f32 x, f32 y, f32 z, f32 w) noexcept {
    return {{x, y, z, w}};
}

[[nodiscard]] CY_FORCEINLINE Float4 load4(const f32* p) noexcept {
    return {{p[0], p[1], p[2], p[3]}};
}
[[nodiscard]] CY_FORCEINLINE Float4 load4a(const f32* p) noexcept {
    return {{p[0], p[1], p[2], p[3]}};
}
[[nodiscard]] CY_FORCEINLINE Float4 load3(const f32* p) noexcept {
    return {{p[0], p[1], p[2], 0.0f}};
}
[[nodiscard]] CY_FORCEINLINE Float4 load2(const f32* p) noexcept {
    return {{p[0], p[1], 0.0f, 0.0f}};
}

CY_FORCEINLINE void store4(f32* p, Float4 a) noexcept {
    p[0] = a.v[0];
    p[1] = a.v[1];
    p[2] = a.v[2];
    p[3] = a.v[3];
}
CY_FORCEINLINE void store4a(f32* p, Float4 a) noexcept {
    store4(p, a);
}
CY_FORCEINLINE void store3(f32* p, Float4 a) noexcept {
    p[0] = a.v[0];
    p[1] = a.v[1];
    p[2] = a.v[2];
}
CY_FORCEINLINE void store2(f32* p, Float4 a) noexcept {
    p[0] = a.v[0];
    p[1] = a.v[1];
}

[[nodiscard]] CY_FORCEINLINE f32 getX(Float4 a) noexcept {
    return a.v[0];
}
template <int Lane> [[nodiscard]] CY_FORCEINLINE f32 get(Float4 a) noexcept {
    static_assert(Lane >= 0 && Lane < 4);
    return a.v[Lane];
}

[[nodiscard]] CY_FORCEINLINE Float4 operator+(Float4 a, Float4 b) noexcept {
    return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator-(Float4 a, Float4 b) noexcept {
    return {{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator*(Float4 a, Float4 b) noexcept {
    return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator/(Float4 a, Float4 b) noexcept {
    return {{a.v[0] / b.v[0], a.v[1] / b.v[1], a.v[2] / b.v[2], a.v[3] / b.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE Float4 operator-(Float4 a) noexcept {
    Float4 r;
    for (int i = 0; i < 4; ++i) {
        r.v[i] = std::bit_cast<f32>(std::bit_cast<u32>(a.v[i]) ^ 0x80000000u);
    }
    return r;
}
[[nodiscard]] CY_FORCEINLINE Float4 bitXor(Float4 a, Float4 b) noexcept {
    Float4 r;
    for (int i = 0; i < 4; ++i) {
        r.v[i] = std::bit_cast<f32>(std::bit_cast<u32>(a.v[i]) ^ std::bit_cast<u32>(b.v[i]));
    }
    return r;
}
[[nodiscard]] CY_FORCEINLINE Float4 abs(Float4 a) noexcept {
    Float4 r;
    for (int i = 0; i < 4; ++i) {
        r.v[i] = std::bit_cast<f32>(std::bit_cast<u32>(a.v[i]) & 0x7FFFFFFFu);
    }
    return r;
}
[[nodiscard]] CY_FORCEINLINE Float4 sqrt(Float4 a) noexcept {
    return {{std::sqrt(a.v[0]), std::sqrt(a.v[1]), std::sqrt(a.v[2]), std::sqrt(a.v[3])}};
}
[[nodiscard]] CY_FORCEINLINE Float4(min)(Float4 a, Float4 b) noexcept {
    Float4 r;
    for (int i = 0; i < 4; ++i) {
        r.v[i] = b.v[i] > a.v[i] ? a.v[i] : b.v[i];
    }
    return r;
}
[[nodiscard]] CY_FORCEINLINE Float4(max)(Float4 a, Float4 b) noexcept {
    Float4 r;
    for (int i = 0; i < 4; ++i) {
        r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i];
    }
    return r;
}

[[nodiscard]] CY_FORCEINLINE Mask4 cmpEq(Float4 a, Float4 b) noexcept {
    return {{fallback::maskOf(a.v[0] == b.v[0]), fallback::maskOf(a.v[1] == b.v[1]), fallback::maskOf(a.v[2] == b.v[2]),
             fallback::maskOf(a.v[3] == b.v[3])}};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpNe(Float4 a, Float4 b) noexcept {
    return {{fallback::maskOf(a.v[0] != b.v[0]), fallback::maskOf(a.v[1] != b.v[1]), fallback::maskOf(a.v[2] != b.v[2]),
             fallback::maskOf(a.v[3] != b.v[3])}};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpGt(Float4 a, Float4 b) noexcept {
    return {{fallback::maskOf(a.v[0] > b.v[0]), fallback::maskOf(a.v[1] > b.v[1]), fallback::maskOf(a.v[2] > b.v[2]),
             fallback::maskOf(a.v[3] > b.v[3])}};
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpGe(Float4 a, Float4 b) noexcept {
    return {{fallback::maskOf(a.v[0] >= b.v[0]), fallback::maskOf(a.v[1] >= b.v[1]), fallback::maskOf(a.v[2] >= b.v[2]),
             fallback::maskOf(a.v[3] >= b.v[3])}};
}

[[nodiscard]] CY_FORCEINLINE Mask4 operator&(Mask4 a, Mask4 b) noexcept {
    return {{a.v[0] & b.v[0], a.v[1] & b.v[1], a.v[2] & b.v[2], a.v[3] & b.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE Mask4 operator|(Mask4 a, Mask4 b) noexcept {
    return {{a.v[0] | b.v[0], a.v[1] | b.v[1], a.v[2] | b.v[2], a.v[3] | b.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE Mask4 operator~(Mask4 a) noexcept {
    return {{~a.v[0], ~a.v[1], ~a.v[2], ~a.v[3]}};
}
[[nodiscard]] CY_FORCEINLINE u32 moveMask(Mask4 m) noexcept {
    return (m.v[0] >> 31) | ((m.v[1] >> 31) << 1) | ((m.v[2] >> 31) << 2) | ((m.v[3] >> 31) << 3);
}
[[nodiscard]] CY_FORCEINLINE Float4 select(Mask4 mask, Float4 a, Float4 b) noexcept {
    return {{fallback::selectLane(mask.v[0], a.v[0], b.v[0]), fallback::selectLane(mask.v[1], a.v[1], b.v[1]),
             fallback::selectLane(mask.v[2], a.v[2], b.v[2]), fallback::selectLane(mask.v[3], a.v[3], b.v[3])}};
}

template <int I0, int I1, int I2, int I3> [[nodiscard]] CY_FORCEINLINE Float4 swizzle(Float4 a) noexcept {
    static_assert(I0 >= 0 && I0 < 4 && I1 >= 0 && I1 < 4 && I2 >= 0 && I2 < 4 && I3 >= 0 && I3 < 4);
    return {{a.v[I0], a.v[I1], a.v[I2], a.v[I3]}};
}
template <int A0, int A1, int B2, int B3> [[nodiscard]] CY_FORCEINLINE Float4 shuffle(Float4 a, Float4 b) noexcept {
    static_assert(A0 >= 0 && A0 < 4 && A1 >= 0 && A1 < 4 && B2 >= 0 && B2 < 4 && B3 >= 0 && B3 < 4);
    return {{a.v[A0], a.v[A1], b.v[B2], b.v[B3]}};
}

[[nodiscard]] CY_FORCEINLINE f32 sum3(Float4 a) noexcept {
    return (a.v[0] + a.v[1]) + a.v[2];
}
[[nodiscard]] CY_FORCEINLINE f32 sum4(Float4 a) noexcept {
    return (a.v[0] + a.v[1]) + (a.v[2] + a.v[3]);
}

CY_FORCEINLINE void transpose4(Float4& a, Float4& b, Float4& c, Float4& d) noexcept {
    const Float4 rows[4] = {a, b, c, d};
    for (int lane = 0; lane < 4; ++lane) {
        a.v[lane] = rows[lane].v[0];
        b.v[lane] = rows[lane].v[1];
        c.v[lane] = rows[lane].v[2];
        d.v[lane] = rows[lane].v[3];
    }
}

#endif

// ===================================================================================================
// Backend-independent helpers
// ===================================================================================================
/// Lane-wise a < b and a <= b.
[[nodiscard]] CY_FORCEINLINE Mask4 cmpLt(Float4 a, Float4 b) noexcept {
    return cmpGt(b, a);
}
[[nodiscard]] CY_FORCEINLINE Mask4 cmpLe(Float4 a, Float4 b) noexcept {
    return cmpGe(b, a);
}

[[nodiscard]] CY_FORCEINLINE bool anyTrue(Mask4 m) noexcept {
    return moveMask(m) != 0;
}
[[nodiscard]] CY_FORCEINLINE bool allTrue(Mask4 m) noexcept {
    return moveMask(m) == 0xFu;
}
/// True when the lanes x, y, z are all true (w is ignored).
[[nodiscard]] CY_FORCEINLINE bool allTrue3(Mask4 m) noexcept {
    return (moveMask(m) & 0x7u) == 0x7u;
}

/// a * b + c as two separate, individually rounded operations (never a fused multiply-add).
[[nodiscard]] CY_FORCEINLINE Float4 mulAdd(Float4 a, Float4 b, Float4 c) noexcept {
    return a * b + c;
}

/// (ax*bx + ay*by) + az*bz. Lane w is ignored.
[[nodiscard]] CY_FORCEINLINE f32 dot3(Float4 a, Float4 b) noexcept {
    return sum3(a * b);
}
/// (ax*bx + ay*by) + (az*bz + aw*bw).
[[nodiscard]] CY_FORCEINLINE f32 dot4(Float4 a, Float4 b) noexcept {
    return sum4(a * b);
}

/// Four floats read at each of four addresses, turned by a quarter: `a` receives the first float of
/// each address (lane k from pk), `b` the second, `c` the third and `d` the fourth. The way from
/// four records of an array of structures to four lanes of a structure of arrays.
CY_FORCEINLINE void loadTransposed(const f32* p0, const f32* p1, const f32* p2, const f32* p3, Float4& a, Float4& b,
                                   Float4& c, Float4& d) noexcept {
    a = load4(p0);
    b = load4(p1);
    c = load4(p2);
    d = load4(p3);
    transpose4(a, b, c, d);
}
/// The inverse of loadTransposed: lane k of (a, b, c, d) is written as the four floats at pk.
CY_FORCEINLINE void storeTransposed(f32* p0, f32* p1, f32* p2, f32* p3, Float4 a, Float4 b, Float4 c,
                                    Float4 d) noexcept {
    transpose4(a, b, c, d);
    store4(p0, a);
    store4(p1, b);
    store4(p2, c);
    store4(p3, d);
}

/// Cross product of the x, y, z lanes: (ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx). Lane w of
/// the result is aw*bw - aw*bw (0 for finite inputs). Three shuffles: the lanes of
/// a * b.yzx - a.yzx * b are those products in the order (z, x, y), rotated once at the end.
[[nodiscard]] CY_FORCEINLINE Float4 cross3(Float4 a, Float4 b) noexcept {
    const Float4 rotated = a * swizzle<1, 2, 0, 3>(b) - swizzle<1, 2, 0, 3>(a) * b;
    return swizzle<1, 2, 0, 3>(rotated);
}

} // namespace cyskalyr::simd
