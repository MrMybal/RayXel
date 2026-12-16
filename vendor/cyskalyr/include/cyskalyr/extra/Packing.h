// CySkalyr - extra/Packing.h
// Numbers and unit vectors packed for the GPU: normalised integers, octahedral normals.
//
//   const u32 packed = packOctSnorm16(normal);              // 4 bytes instead of 12
//   const Vec3 normal = unpackOctSnorm16(packed);
//   const i16 weight = packSnorm16(0.25f);
//
// These are the conversions a GPU performs on normalised formats (SNORM, UNORM), and the
// octahedral mapping of Cigolle et al. ("A Survey of Efficient Representations for Independent
// Unit Vectors", 2014). A shader must decode exactly what the CPU encoded: the formulas are spelt
// out with each function so that they can be copied operation for operation.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec2.h"
#include "cyskalyr/linear/Vec3.h"

namespace cyskalyr {

// ---------------------------------------------------------------------------------------------------
// Normalised integers
// ---------------------------------------------------------------------------------------------------
namespace detail {

/// round(clamp(value, low, 1) * scale), halfway cases away from zero; 0 for NaN.
[[nodiscard]] constexpr i32 quantize(f32 value, f32 low, f32 scale) noexcept {
    if (isNaN(value)) {
        return 0;
    }
    return roundToInt(clamp(value, low, 1.0f) * scale);
}

} // namespace detail

/// [-1, 1] to a signed 16-bit integer: round(clamp(v, -1, 1) * 32767). NaN gives 0.
[[nodiscard]] constexpr i16 packSnorm16(f32 value) noexcept {
    return static_cast<i16>(detail::quantize(value, -1.0f, 32767.0f));
}
/// The SNORM16 conversion of a GPU: max(v / 32767, -1) (so that -32768 and -32767 both give -1).
[[nodiscard]] constexpr f32 unpackSnorm16(i16 value) noexcept {
    return (max)(static_cast<f32>(value) / 32767.0f, -1.0f);
}
/// [-1, 1] to a signed 8-bit integer: round(clamp(v, -1, 1) * 127).
[[nodiscard]] constexpr i8 packSnorm8(f32 value) noexcept {
    return static_cast<i8>(detail::quantize(value, -1.0f, 127.0f));
}
[[nodiscard]] constexpr f32 unpackSnorm8(i8 value) noexcept {
    return (max)(static_cast<f32>(value) / 127.0f, -1.0f);
}
/// [0, 1] to an unsigned 16-bit integer: round(clamp(v, 0, 1) * 65535).
[[nodiscard]] constexpr u16 packUnorm16(f32 value) noexcept {
    return static_cast<u16>(detail::quantize(value, 0.0f, 65535.0f));
}
[[nodiscard]] constexpr f32 unpackUnorm16(u16 value) noexcept {
    return static_cast<f32>(value) / 65535.0f;
}
/// [0, 1] to an unsigned 8-bit integer: round(clamp(v, 0, 1) * 255).
[[nodiscard]] constexpr u8 packUnorm8(f32 value) noexcept {
    return static_cast<u8>(detail::quantize(value, 0.0f, 255.0f));
}
[[nodiscard]] constexpr f32 unpackUnorm8(u8 value) noexcept {
    return static_cast<f32>(value) / 255.0f;
}

/// Two values of [-1, 1] as two SNORM16 in one u32, `x` in the low 16 bits.
[[nodiscard]] constexpr u32 packSnorm16x2(const Vec2& value) noexcept {
    return static_cast<u32>(static_cast<u16>(packSnorm16(value.x))) |
           (static_cast<u32>(static_cast<u16>(packSnorm16(value.y))) << 16);
}
[[nodiscard]] constexpr Vec2 unpackSnorm16x2(u32 packed) noexcept {
    return {unpackSnorm16(static_cast<i16>(static_cast<u16>(packed & 0xFFFFu))),
            unpackSnorm16(static_cast<i16>(static_cast<u16>(packed >> 16)))};
}

// ---------------------------------------------------------------------------------------------------
// Octahedral unit vectors
// ---------------------------------------------------------------------------------------------------
namespace detail {

/// 1 for a positive number or a zero of either sign, -1 for a negative number.
[[nodiscard]] constexpr f32 signNotZero(f32 value) noexcept {
    return value >= 0.0f ? 1.0f : -1.0f;
}

} // namespace detail

/// A unit vector as a point of the square [-1, 1]^2: the vector is projected onto the octahedron
/// |x| + |y| + |z| = 1, whose lower half (z < 0) is folded outward over the upper one.
///     p = v.xy / (|v.x| + |v.y| + |v.z|)
///     z >= 0:  p            z < 0:  (1 - |p.yx|) * signNotZero(p)
/// A zero vector gives (0, 0), which decodes to +Z.
[[nodiscard]] constexpr Vec2 octEncode(const Vec3& unit) noexcept {
    const f32 sum = (abs(unit.x) + abs(unit.y)) + abs(unit.z);
    if (!(sum > 0.0f)) {
        return {0.0f, 0.0f};
    }
    const f32 px = unit.x / sum;
    const f32 py = unit.y / sum;
    if (unit.z >= 0.0f) {
        return {px, py};
    }
    return {(1.0f - abs(py)) * detail::signNotZero(px), (1.0f - abs(px)) * detail::signNotZero(py)};
}
/// The inverse of octEncode, renormalised:
///     v = (e.x, e.y, 1 - |e.x| - |e.y|);  t = max(-v.z, 0)
///     v.x += v.x >= 0 ? -t : t;  v.y += v.y >= 0 ? -t : t;  normalize(v)
[[nodiscard]] constexpr Vec3 octDecode(const Vec2& encoded) noexcept {
    Vec3 v{encoded.x, encoded.y, (1.0f - abs(encoded.x)) - abs(encoded.y)};
    const f32 t = (max)(-v.z, 0.0f);
    v.x += v.x >= 0.0f ? -t : t;
    v.y += v.y >= 0.0f ? -t : t;
    return normalizeOr(v, Vec3{0.0f, 0.0f, 1.0f});
}

/// A unit vector in 32 bits: octEncode, then two SNORM16 (`x` in the low 16 bits). The angle
/// between the vector and its decoded value stays below 0.004 degree.
[[nodiscard]] constexpr u32 packOctSnorm16(const Vec3& unit) noexcept {
    return packSnorm16x2(octEncode(unit));
}
[[nodiscard]] constexpr Vec3 unpackOctSnorm16(u32 packed) noexcept {
    return octDecode(unpackSnorm16x2(packed));
}

} // namespace cyskalyr
