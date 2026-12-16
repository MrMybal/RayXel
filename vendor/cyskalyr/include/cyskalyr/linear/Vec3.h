// CySkalyr - linear/Vec3.h
// Three-component vector: Vec3 (f32), DVec3 (f64), IVec3 (i32).
//
//   constexpr Vec3 up = cross(Vec3::forward(), Vec3::right());   // Vec3::up()
//   Vec3 n = normalize(b - a);
//   f32 angle = angleBetween(u, v);                              // radians, in [0, pi]
//
// Cyngine's frame: left-handed, +X forward, +Y right, +Z up, one unit = one centimetre.
// World positions are DVec3 (f64); Vec3 (f32) holds directions and camera-relative positions.
//
// - Three components, no padding (12 bytes for Vec3, 24 for DVec3), zero by default, constexpr.
// - Every result is specified bit for bit. The order of the operations is part of the contract:
//     dot(a, b)   = (a.x*b.x + a.y*b.y) + a.z*b.z
//     cross(a, b) = (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)
//     length(v)   = sqrt(dot(v, v))    (no rescaling: the squares must not overflow)
//     normalize   = v / length(v), one correctly rounded division per component
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec2.h"
#include "cyskalyr/simd/Estimate.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <VecComponent T> struct TVec3 {
    using Component = T;

    T x{};
    T y{};
    T z{};

    constexpr TVec3() noexcept = default;
    constexpr TVec3(T xValue, T yValue, T zValue) noexcept : x(xValue), y(yValue), z(zValue) {}
    /// All components set to `scalar`.
    constexpr explicit TVec3(T scalar) noexcept : x(scalar), y(scalar), z(scalar) {}
    constexpr TVec3(const TVec2<T>& xyValue, T zValue) noexcept : x(xyValue.x), y(xyValue.y), z(zValue) {}
    /// Component-wise conversion (f32 <-> f64 <-> i32); float to integer truncates toward zero.
    template <VecComponent U>
    constexpr explicit TVec3(const TVec3<U>& other) noexcept
        : x(static_cast<T>(other.x)), y(static_cast<T>(other.y)), z(static_cast<T>(other.z)) {}

    [[nodiscard]] static constexpr TVec3 zero() noexcept { return {T(0), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec3 one() noexcept { return {T(1), T(1), T(1)}; }
    [[nodiscard]] static constexpr TVec3 unitX() noexcept { return {T(1), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec3 unitY() noexcept { return {T(0), T(1), T(0)}; }
    [[nodiscard]] static constexpr TVec3 unitZ() noexcept { return {T(0), T(0), T(1)}; }

    // Axes of Cyngine's left-handed, Z-up frame.
    [[nodiscard]] static constexpr TVec3 forward() noexcept { return {T(1), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec3 backward() noexcept { return {T(-1), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec3 right() noexcept { return {T(0), T(1), T(0)}; }
    [[nodiscard]] static constexpr TVec3 left() noexcept { return {T(0), T(-1), T(0)}; }
    [[nodiscard]] static constexpr TVec3 up() noexcept { return {T(0), T(0), T(1)}; }
    [[nodiscard]] static constexpr TVec3 down() noexcept { return {T(0), T(0), T(-1)}; }

    [[nodiscard]] constexpr TVec2<T> xy() const noexcept { return {x, y}; }

    [[nodiscard]] constexpr T& operator[](usize index) noexcept {
        CY_ASSERT_MSG(index < 3, "Vec3 index out of range");
        return index == 0 ? x : (index == 1 ? y : z);
    }
    [[nodiscard]] constexpr const T& operator[](usize index) const noexcept {
        CY_ASSERT_MSG(index < 3, "Vec3 index out of range");
        return index == 0 ? x : (index == 1 ? y : z);
    }

    /// For cysokl::hashOf / HashMap keys. Consistent with ==: +0 and -0 hash alike.
    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(x, y, z); }

    /// Exact component-wise equality (NaN != NaN, +0 == -0).
    friend constexpr bool operator==(const TVec3& a, const TVec3& b) noexcept {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    // Written by components, not as `*this = *this + other`: the values are the same, and MSVC
    // keeps an accumulator in registers in a short loop (it stored and reloaded the temporary).
    constexpr TVec3& operator+=(const TVec3& other) noexcept {
        x = static_cast<T>(x + other.x);
        y = static_cast<T>(y + other.y);
        z = static_cast<T>(z + other.z);
        return *this;
    }
    constexpr TVec3& operator-=(const TVec3& other) noexcept {
        x = static_cast<T>(x - other.x);
        y = static_cast<T>(y - other.y);
        z = static_cast<T>(z - other.z);
        return *this;
    }
    constexpr TVec3& operator*=(const TVec3& other) noexcept {
        x = static_cast<T>(x * other.x);
        y = static_cast<T>(y * other.y);
        z = static_cast<T>(z * other.z);
        return *this;
    }
    constexpr TVec3& operator/=(const TVec3& other) noexcept {
        x = static_cast<T>(x / other.x);
        y = static_cast<T>(y / other.y);
        z = static_cast<T>(z / other.z);
        return *this;
    }
    constexpr TVec3& operator*=(T scalar) noexcept {
        x = static_cast<T>(x * scalar);
        y = static_cast<T>(y * scalar);
        z = static_cast<T>(z * scalar);
        return *this;
    }
    constexpr TVec3& operator/=(T scalar) noexcept {
        x = static_cast<T>(x / scalar);
        y = static_cast<T>(y / scalar);
        z = static_cast<T>(z / scalar);
        return *this;
    }
};

static_assert(sizeof(Vec3) == 12 && alignof(Vec3) == 4 && sizeof(DVec3) == 24 && alignof(DVec3) == 8);
static_assert(sizeof(IVec3) == 12 && std::is_trivially_copyable_v<Vec3> && std::is_standard_layout_v<Vec3>);

// ---------------------------------------------------------------------------------------------------
// Arithmetic (component-wise)
// ---------------------------------------------------------------------------------------------------
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator+(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return {static_cast<T>(a.x + b.x), static_cast<T>(a.y + b.y), static_cast<T>(a.z + b.z)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator-(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return {static_cast<T>(a.x - b.x), static_cast<T>(a.y - b.y), static_cast<T>(a.z - b.z)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator*(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return {static_cast<T>(a.x * b.x), static_cast<T>(a.y * b.y), static_cast<T>(a.z * b.z)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator/(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return {static_cast<T>(a.x / b.x), static_cast<T>(a.y / b.y), static_cast<T>(a.z / b.z)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator-(const TVec3<T>& a) noexcept {
    return {static_cast<T>(-a.x), static_cast<T>(-a.y), static_cast<T>(-a.z)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator*(const TVec3<T>& a, T scalar) noexcept {
    return {static_cast<T>(a.x * scalar), static_cast<T>(a.y * scalar), static_cast<T>(a.z * scalar)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator*(T scalar, const TVec3<T>& a) noexcept {
    return {static_cast<T>(scalar * a.x), static_cast<T>(scalar * a.y), static_cast<T>(scalar * a.z)};
}
/// One division per component (not a multiplication by the reciprocal).
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> operator/(const TVec3<T>& a, T scalar) noexcept {
    return {static_cast<T>(a.x / scalar), static_cast<T>(a.y / scalar), static_cast<T>(a.z / scalar)};
}

// ---------------------------------------------------------------------------------------------------
// Products and lengths
// ---------------------------------------------------------------------------------------------------
/// (a.x*b.x + a.y*b.y) + a.z*b.z
template <VecComponent T> [[nodiscard]] constexpr T dot(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return static_cast<T>((a.x * b.x + a.y * b.y) + a.z * b.z);
}
/// (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x). In Cyngine's left-handed frame,
/// cross(forward, right) == up.
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> cross(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    // On NEON the component form below is the faster one for a 12-byte Vec3 (Quest 3: 1.1 ns
    // against 2.5 ns in a loop over two arrays, which the compiler then vectorises across
    // iterations; 12.8 against 19.5 ns when the operands were just written). The same bits either
    // way. simd::cross3 remains the form for values already in a register (rotate, Vec3A).
    if constexpr (std::is_same_v<T, f32> && !CYSKALYR_SIMD_NEON) {
        if (!std::is_constant_evaluated()) {
            TVec3<f32> result;
            simd::store3(&result.x, simd::cross3(simd::load3(&a.x), simd::load3(&b.x)));
            return result;
        }
    }
    return {static_cast<T>(a.y * b.z - a.z * b.y), static_cast<T>(a.z * b.x - a.x * b.z),
            static_cast<T>(a.x * b.y - a.y * b.x)};
}
template <VecComponent T> [[nodiscard]] constexpr T lengthSquared(const TVec3<T>& v) noexcept {
    return dot(v, v);
}
template <Real T> [[nodiscard]] constexpr T length(const TVec3<T>& v) noexcept {
    return sqrt(lengthSquared(v));
}
template <VecComponent T> [[nodiscard]] constexpr T distanceSquared(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return lengthSquared(b - a);
}
template <Real T> [[nodiscard]] constexpr T distance(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return length(b - a);
}

/// v / length(v). Requires a non-zero, finite vector (checked in debug builds).
template <Real T> [[nodiscard]] constexpr TVec3<T> normalize(const TVec3<T>& v) noexcept {
    if constexpr (std::is_same_v<T, f32>) {
        if (!std::is_constant_evaluated()) {
            // The same operations on the 128-bit layer: (x*x + y*y) + z*z and its square root in
            // every lane, then one division of the three components at once.
            using namespace simd;
            const Float4 lanes = load3(&v.x);
            const Float4 squares = lanes * lanes;
            const Float4 l = sqrt((swizzle<0, 0, 0, 0>(squares) + swizzle<1, 1, 1, 1>(squares)) +
                                  swizzle<2, 2, 2, 2>(squares));
            CY_ASSERT_MSG(getX(l) > 0.0f, "normalize: zero-length or NaN vector");
            TVec3<f32> result;
            store3(&result.x, lanes / l);
            return result;
        }
    }
    const T l = length(v);
    CY_ASSERT_MSG(l > T(0), "normalize: zero-length or NaN vector");
    return v / l;
}
/// normalize(v), or `fallback` when the squared length is zero, subnormal, infinite or NaN.
template <Real T> [[nodiscard]] constexpr TVec3<T> normalizeOr(const TVec3<T>& v, const TVec3<T>& fallback) noexcept {
    const T squared = lengthSquared(v);
    if (!(squared >= Constants<T>::minPositive) || !isFinite(squared)) {
        return fallback;
    }
    return v / sqrt(squared);
}
/// normalize(v), or `fallback` when the length of `v` is not greater than `minLength` (or is not
/// finite): the form for code that has a tolerance of its own, such as "a contact normal shorter
/// than a micron is no normal". The comparison is on the length itself, v / length as normalize.
template <Real T>
[[nodiscard]] constexpr TVec3<T> normalizeOr(const TVec3<T>& v, const TVec3<T>& fallback, T minLength) noexcept {
    const T squared = lengthSquared(v);
    if (!isFinite(squared)) {
        return fallback;
    }
    const T l = sqrt(squared);
    if (!(l > minLength)) {
        return fallback;
    }
    return v / l;
}
/// True when |v|^2 is within `tolerance` of 1.
template <Real T>
[[nodiscard]] constexpr bool isNormalized(const TVec3<T>& v, T tolerance = Constants<T>::unitTolerance) noexcept {
    return tolerance >= abs(lengthSquared(v) - T(1));
}

// ---------------------------------------------------------------------------------------------------
// Component-wise functions
// ---------------------------------------------------------------------------------------------------
template <VecComponent T> [[nodiscard]] constexpr TVec3<T>(min)(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return {(min)(a.x, b.x), (min)(a.y, b.y), (min)(a.z, b.z)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T>(max)(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return {(max)(a.x, b.x), (max)(a.y, b.y), (max)(a.z, b.z)};
}
template <VecComponent T>
[[nodiscard]] constexpr TVec3<T> clamp(const TVec3<T>& v, const TVec3<T>& low, const TVec3<T>& high) noexcept {
    return (min)((max)(v, low), high);
}
template <VecComponent T> [[nodiscard]] constexpr TVec3<T> abs(const TVec3<T>& v) noexcept {
    return {abs(v.x), abs(v.y), abs(v.z)};
}
template <VecComponent T> [[nodiscard]] constexpr T minComponent(const TVec3<T>& v) noexcept {
    return (min)((min)(v.x, v.y), v.z);
}
template <VecComponent T> [[nodiscard]] constexpr T maxComponent(const TVec3<T>& v) noexcept {
    return (max)((max)(v.x, v.y), v.z);
}
template <Real T> [[nodiscard]] constexpr TVec3<T> saturate(const TVec3<T>& v) noexcept {
    return {saturate(v.x), saturate(v.y), saturate(v.z)};
}
template <Real T> [[nodiscard]] constexpr TVec3<T> floor(const TVec3<T>& v) noexcept {
    return {floor(v.x), floor(v.y), floor(v.z)};
}
template <Real T> [[nodiscard]] constexpr TVec3<T> ceil(const TVec3<T>& v) noexcept {
    return {ceil(v.x), ceil(v.y), ceil(v.z)};
}
template <Real T> [[nodiscard]] constexpr TVec3<T> round(const TVec3<T>& v) noexcept {
    return {round(v.x), round(v.y), round(v.z)};
}
template <Real T> [[nodiscard]] constexpr TVec3<T> trunc(const TVec3<T>& v) noexcept {
    return {trunc(v.x), trunc(v.y), trunc(v.z)};
}
template <Real T> [[nodiscard]] constexpr TVec3<T> fract(const TVec3<T>& v) noexcept {
    return {fract(v.x), fract(v.y), fract(v.z)};
}
/// a + (b - a) * t, per component.
template <Real T> [[nodiscard]] constexpr TVec3<T> lerp(const TVec3<T>& a, const TVec3<T>& b, T t) noexcept {
    return {lerp(a.x, b.x, t), lerp(a.y, b.y, t), lerp(a.z, b.z, t)};
}

// ---------------------------------------------------------------------------------------------------
// Classification and comparisons
// ---------------------------------------------------------------------------------------------------
/// True when any component is NaN.
template <Real T> [[nodiscard]] constexpr bool isNaN(const TVec3<T>& v) noexcept {
    return isNaN(v.x) || isNaN(v.y) || isNaN(v.z);
}
/// True when every component is finite.
template <Real T> [[nodiscard]] constexpr bool isFinite(const TVec3<T>& v) noexcept {
    return isFinite(v.x) && isFinite(v.y) && isFinite(v.z);
}
/// nearlyEqual() of every pair of components.
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TVec3<T>& a, const TVec3<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.x, b.x, absTolerance, relTolerance) && nearlyEqual(a.y, b.y, absTolerance, relTolerance) &&
           nearlyEqual(a.z, b.z, absTolerance, relTolerance);
}
template <Real T>
[[nodiscard]] constexpr bool nearlyZero(const TVec3<T>& v, T absTolerance = Constants<T>::absTolerance) noexcept {
    return nearlyZero(v.x, absTolerance) && nearlyZero(v.y, absTolerance) && nearlyZero(v.z, absTolerance);
}

// ---------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------
/// Unsigned angle between two non-zero vectors, in [0, pi]: atan2(|a x b|, a . b). Accurate for
/// nearly parallel and nearly opposite vectors alike; the vectors need not be normalised.
template <Real T> [[nodiscard]] constexpr T angleBetween(const TVec3<T>& a, const TVec3<T>& b) noexcept {
    return atan2(length(cross(a, b)), dot(a, b));
}
/// A vector perpendicular to `v` (not normalised; zero only when `v` is zero).
template <Real T> [[nodiscard]] constexpr TVec3<T> anyPerpendicular(const TVec3<T>& v) noexcept {
    return abs(v.x) > abs(v.z) ? TVec3<T>{-v.y, v.x, T(0)} : TVec3<T>{T(0), -v.z, v.y};
}
/// Two unit vectors that complete a unit vector into an orthonormal basis.
template <Real T> struct TOrthonormalBasis {
    TVec3<T> tangent{};
    TVec3<T> bitangent{};
};
using OrthonormalBasis = TOrthonormalBasis<f32>;
using DOrthonormalBasis = TOrthonormalBasis<f64>;

/// A tangent and a bitangent for the unit vector `unitNormal`: both of unit length, perpendicular
/// to it and to each other, with cross(tangent, bitangent) == unitNormal (so tangent, bitangent,
/// normal are laid out like X, Y, Z). No square root, no division by a small number, no branch on
/// the direction (Duff et al., "Building an Orthonormal Basis, Revisited", 2017): the same bits
/// everywhere, hence the same contact tangents or the same sampling frame on every machine.
/// The basis is not continuous across unitNormal.z == 0: do not interpolate it.
template <Real T> [[nodiscard]] constexpr TOrthonormalBasis<T> orthonormalBasis(const TVec3<T>& unitNormal) noexcept {
    const T s = copySign(T(1), unitNormal.z);
    const T a = T(-1) / (s + unitNormal.z);
    const T b = (unitNormal.x * unitNormal.y) * a;
    return {{T(1) + (s * (unitNormal.x * unitNormal.x)) * a, s * b, -s * unitNormal.x},
            {b, s + (unitNormal.y * unitNormal.y) * a, -unitNormal.y}};
}
/// The same contract (unit vectors, cross(tangent, bitangent) == unitNormal up to rounding), with
/// the discontinuity moved away from the normals a world is made of. orthonormalBasis jumps across
/// unitNormal.z == 0, which in a Z-up world is every vertical wall: a contact whose normal wobbles
/// around the horizontal would see its tangents flip from one step to the next. This one jumps
/// only across |unitNormal.x| == 1 / sqrt(3), a pair of circles that passes through none of the
/// axes: floors, ceilings and the walls that face X or Y are all at least 35 degrees from it. No
/// continuous basis exists on the whole sphere; where a normal may cross the circles, keep what
/// must persist (a friction impulse) as a vector and project it again, rather than as two
/// coordinates in this basis. A square root and a division, both correctly rounded: the same bits
/// everywhere, as orthonormalBasis.
template <Real T>
[[nodiscard]] constexpr TOrthonormalBasis<T> stableOrthonormalBasis(const TVec3<T>& unitNormal) noexcept {
    // One component of a unit vector is at least 1 / sqrt(3): either branch divides by a length of
    // at least 0.577 (first) or 0.816 (second).
    const TVec3<T> raw = abs(unitNormal.x) >= T(0.57735026918962576451)
                             ? TVec3<T>{unitNormal.y, -unitNormal.x, T(0)}
                             : TVec3<T>{T(0), unitNormal.z, -unitNormal.y};
    const TVec3<T> tangent = raw / sqrt(lengthSquared(raw));
    return {tangent, cross(unitNormal, tangent)};
}
/// Reflection of `incident` on the plane of unit normal `normal`: i - 2 dot(i, n) n.
template <Real T> [[nodiscard]] constexpr TVec3<T> reflect(const TVec3<T>& incident, const TVec3<T>& normal) noexcept {
    return incident - normal * (T(2) * dot(incident, normal));
}
/// Component of `v` along `onto` (not necessarily unit; must be non-zero).
template <Real T> [[nodiscard]] constexpr TVec3<T> project(const TVec3<T>& v, const TVec3<T>& onto) noexcept {
    return onto * (dot(v, onto) / dot(onto, onto));
}
/// The part of `v` that lies in the plane of unit normal `unitNormal`: v - n * dot(v, n). The
/// same as reject(v, n) for a unit n, without its division.
template <Real T>
[[nodiscard]] constexpr TVec3<T> projectOnPlane(const TVec3<T>& v, const TVec3<T>& unitNormal) noexcept {
    return v - unitNormal * dot(v, unitNormal);
}
/// v - project(v, onto): the part of `v` perpendicular to `onto`.
template <Real T> [[nodiscard]] constexpr TVec3<T> reject(const TVec3<T>& v, const TVec3<T>& onto) noexcept {
    return v - project(v, onto);
}

namespace fast {

/// v / length(v) with the reciprocal square root estimate of the CPU, refined once
/// (simd/Estimate.h), and three multiplications: the cyskalyr::fast contract (core/FastMath.h),
/// an accuracy rather than bits. Each component within 5 x 2^-23 of normalize(v) relative
/// (2.65 x 2^-23 measured on x64), for a squared length that is a positive normal f32 (checked in
/// debug builds). f64 and constant evaluation take cyskalyr::normalize.
template <Real T> [[nodiscard]] constexpr TVec3<T> normalize(const TVec3<T>& v) noexcept {
    if constexpr (std::is_same_v<T, f32>) {
        if (!std::is_constant_evaluated()) {
            using namespace simd;
            const Float4 lanes = load3(&v.x);
            const Float4 squares = lanes * lanes;
            const Float4 sum = (swizzle<0, 0, 0, 0>(squares) + swizzle<1, 1, 1, 1>(squares)) + swizzle<2, 2, 2, 2>(squares);
            CY_ASSERT_MSG(getX(sum) >= Constants<f32>::minPositive, "fast::normalize: zero, tiny or NaN vector");
            TVec3<f32> result;
            store3(&result.x, lanes * hardware::rsqrtRefined(sum));
            return result;
        }
    }
    return cyskalyr::normalize(v);
}

} // namespace fast

// The handedness of the frame, fixed at compile time.
static_assert(cross(Vec3::forward(), Vec3::right()) == Vec3::up());
static_assert(cross(Vec3::right(), Vec3::up()) == Vec3::forward());
static_assert(cross(Vec3::up(), Vec3::forward()) == Vec3::right());

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Vec3, "CySkalyr.Vec3");
CY_STABLE_TYPE_NAME(cyskalyr::DVec3, "CySkalyr.DVec3");
CY_STABLE_TYPE_NAME(cyskalyr::IVec3, "CySkalyr.IVec3");
