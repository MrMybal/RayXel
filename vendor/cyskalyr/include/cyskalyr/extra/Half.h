// CySkalyr - extra/Half.h
// 16-bit floating point (IEEE-754 binary16): the storage format of HDR textures, vertex
// attributes and G-buffers.
//
//   Half h(0.1f);                       // rounded to the nearest half (ties to even)
//   f32 back = h.toFloat();             // exact: every half is an f32
//   HalfVec4 packed(Vec4(r, g, b, a));  // 8 bytes
//
// A half has 1 sign bit, 5 exponent bits and 10 mantissa bits: about 3 significant decimal
// digits, largest finite value 65504, smallest positive value 2^-24 (about 6e-8), integers exact
// up to 2048. Conversions follow IEEE-754: round to nearest, ties to even; values of magnitude
// 65520 or more become infinity; NaN stays NaN (quiet, top payload bits kept).
//
// The conversions are plain integer code, constexpr, identical on every platform (the F16C /
// NEON hardware conversions give the same results but are not used: it keeps one code path).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/detail/FloatBits.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec2.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"

#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <limits>
#include <type_traits>

namespace cyskalyr {

/// The binary16 encoding of `value`, rounded to nearest (ties to even).
[[nodiscard]] constexpr u16 floatToHalfBits(f32 value) noexcept {
    const u32 bits = detail::toBits(value);
    const u32 sign = (bits >> 16) & 0x8000u;
    const u32 magnitude = bits & 0x7FFFFFFFu;
    if (magnitude >= 0x7F800000u) {
        // Infinity, or NaN: made quiet, with the top bits of its payload.
        const u32 payload = magnitude > 0x7F800000u ? (0x0200u | ((magnitude >> 13) & 0x03FFu)) : 0u;
        return static_cast<u16>(sign | 0x7C00u | payload);
    }
    if (magnitude >= 0x47800000u) { // 65536 and above
        return static_cast<u16>(sign | 0x7C00u);
    }
    if (magnitude >= 0x38800000u) { // 2^-14 and above: a normal half
        const u32 mantissa = magnitude & 0x007FFFFFu;
        u32 half = (((magnitude >> 23) - 112u) << 10) | (mantissa >> 13);
        const u32 rest = mantissa & 0x1FFFu;
        if (rest > 0x1000u || (rest == 0x1000u && (half & 1u) != 0)) {
            ++half; // may carry into the exponent, up to infinity (65520 and above)
        }
        return static_cast<u16>(sign | half);
    }
    if (magnitude > 0x33000000u) { // above 2^-25: a subnormal half (a multiple of 2^-24)
        const u32 mantissa = (magnitude & 0x007FFFFFu) | 0x00800000u;
        const u32 shift = 126u - (magnitude >> 23); // 14 .. 24
        u32 half = mantissa >> shift;
        const u32 rest = mantissa & ((1u << shift) - 1u);
        const u32 halfway = 1u << (shift - 1u);
        if (rest > halfway || (rest == halfway && (half & 1u) != 0)) {
            ++half; // may reach 0x0400, the smallest normal half
        }
        return static_cast<u16>(sign | half);
    }
    return static_cast<u16>(sign); // rounds to zero (2^-25 itself is a tie, and zero is even)
}

/// The value of a binary16 encoding. Exact.
[[nodiscard]] constexpr f32 halfBitsToFloat(u16 half) noexcept {
    const u32 sign = (static_cast<u32>(half) & 0x8000u) << 16;
    const u32 exponent = (static_cast<u32>(half) >> 10) & 0x1Fu;
    u32 mantissa = static_cast<u32>(half) & 0x03FFu;
    if (exponent == 0) {
        if (mantissa == 0) {
            return detail::fromBits<f32>(sign);
        }
        // Subnormal: mantissa * 2^-24. Normalise it.
        u32 shift = 0;
        while ((mantissa & 0x0400u) == 0) {
            mantissa <<= 1;
            ++shift;
        }
        return detail::fromBits<f32>(sign | ((113u - shift) << 23) | ((mantissa & 0x03FFu) << 13));
    }
    if (exponent == 31) {
        return detail::fromBits<f32>(sign | 0x7F800000u | (mantissa << 13));
    }
    return detail::fromBits<f32>(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

/// A 16-bit float. Arithmetic is done in f32: convert, compute, convert back.
struct Half {
    u16 bits = 0;

    constexpr Half() noexcept = default;
    constexpr explicit Half(f32 value) noexcept : bits(floatToHalfBits(value)) {}
    [[nodiscard]] static constexpr Half fromBits(u16 encoding) noexcept {
        Half half;
        half.bits = encoding;
        return half;
    }

    [[nodiscard]] constexpr f32 toFloat() const noexcept { return halfBitsToFloat(bits); }
    constexpr explicit operator f32() const noexcept { return toFloat(); }

    /// Largest finite half (65504) and smallest positive half (2^-24).
    [[nodiscard]] static constexpr Half largest() noexcept { return fromBits(0x7BFF); }
    [[nodiscard]] static constexpr Half smallest() noexcept { return fromBits(0x0001); }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(toFloat()); }

    /// Equality of the values, as for f32: +0 == -0, NaN != NaN.
    friend constexpr bool operator==(Half a, Half b) noexcept { return a.toFloat() == b.toFloat(); }
};

static_assert(sizeof(Half) == 2 && alignof(Half) == 2 && std::is_trivially_copyable_v<Half>);

/// Two, three and four halves, for vertex streams and texels.
struct HalfVec2 {
    Half x;
    Half y;

    constexpr HalfVec2() noexcept = default;
    constexpr explicit HalfVec2(const Vec2& v) noexcept : x(v.x), y(v.y) {}
    [[nodiscard]] constexpr Vec2 toVec2() const noexcept { return {x.toFloat(), y.toFloat()}; }
    friend constexpr bool operator==(const HalfVec2& a, const HalfVec2& b) noexcept = default;
};
struct HalfVec3 {
    Half x;
    Half y;
    Half z;

    constexpr HalfVec3() noexcept = default;
    constexpr explicit HalfVec3(const Vec3& v) noexcept : x(v.x), y(v.y), z(v.z) {}
    [[nodiscard]] constexpr Vec3 toVec3() const noexcept { return {x.toFloat(), y.toFloat(), z.toFloat()}; }
    friend constexpr bool operator==(const HalfVec3& a, const HalfVec3& b) noexcept = default;
};
struct HalfVec4 {
    Half x;
    Half y;
    Half z;
    Half w;

    constexpr HalfVec4() noexcept = default;
    constexpr explicit HalfVec4(const Vec4& v) noexcept : x(v.x), y(v.y), z(v.z), w(v.w) {}
    [[nodiscard]] constexpr Vec4 toVec4() const noexcept {
        return {x.toFloat(), y.toFloat(), z.toFloat(), w.toFloat()};
    }
    friend constexpr bool operator==(const HalfVec4& a, const HalfVec4& b) noexcept = default;
};

static_assert(sizeof(HalfVec2) == 4 && sizeof(HalfVec3) == 6 && sizeof(HalfVec4) == 8);

// ---------------------------------------------------------------------------------------------------
// Two halves in one word, precision of a half
// ---------------------------------------------------------------------------------------------------
/// `x` and `y` as two half floats in one u32, `x` in the low 16 bits (packHalf2x16 of GLSL).
[[nodiscard]] constexpr u32 packHalf2x16(f32 x, f32 y) noexcept {
    return static_cast<u32>(floatToHalfBits(x)) | (static_cast<u32>(floatToHalfBits(y)) << 16);
}
[[nodiscard]] constexpr u32 packHalf2x16(const Vec2& value) noexcept {
    return packHalf2x16(value.x, value.y);
}
[[nodiscard]] constexpr Vec2 unpackHalf2x16(u32 packed) noexcept {
    return {halfBitsToFloat(static_cast<u16>(packed & 0xFFFFu)), halfBitsToFloat(static_cast<u16>(packed >> 16))};
}

/// The spacing of the half floats at `value`: the distance from the half nearest to `value` to
/// the next one away from zero (to the previous one at the largest finite half). Half of it
/// bounds the error of a conversion to half. Infinity when `value` does not fit in a half, or is
/// not a number.
[[nodiscard]] constexpr f32 halfUlp(f32 value) noexcept {
    const u16 bits = static_cast<u16>(floatToHalfBits(value) & 0x7FFFu);
    if (bits >= 0x7C00u) {
        return std::numeric_limits<f32>::infinity();
    }
    if (bits >= 0x7BFFu) {
        return halfBitsToFloat(0x7BFFu) - halfBitsToFloat(0x7BFEu);
    }
    return halfBitsToFloat(static_cast<u16>(bits + 1u)) - halfBitsToFloat(bits);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Half, "CySkalyr.Half");
CY_STABLE_TYPE_NAME(cyskalyr::HalfVec2, "CySkalyr.HalfVec2");
CY_STABLE_TYPE_NAME(cyskalyr::HalfVec3, "CySkalyr.HalfVec3");
CY_STABLE_TYPE_NAME(cyskalyr::HalfVec4, "CySkalyr.HalfVec4");
