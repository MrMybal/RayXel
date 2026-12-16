// CySkalyr - linear/Vec2.h
// Two-component vector: Vec2 (f32), DVec2 (f64), IVec2 (i32).
//
//   constexpr Vec2 a{3.0f, 4.0f};
//   f32 l = length(a);                    // 5
//   Vec2 n = normalize(a);                // (0.6, 0.8)
//   Vec2 r = rotate(a, radians(90.0f));
//
// - Plain aggregate-like value type: two components, no padding, zero by default, constexpr.
// - Every result is specified bit for bit. The order of the operations is part of the contract:
//   dot(a, b) = a.x*b.x + a.y*b.y; length = sqrt(dot(v, v)) (no rescaling: the squares must not
//   overflow); normalize(v) = v / length(v), one correctly rounded division per component.
// - min / max / clamp follow core/Scalar.h (the second operand wins when a comparison involves
//   NaN).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <VecComponent T> struct TVec2 {
    using Component = T;

    T x{};
    T y{};

    constexpr TVec2() noexcept = default;
    constexpr TVec2(T xValue, T yValue) noexcept : x(xValue), y(yValue) {}
    /// Both components set to `scalar`.
    constexpr explicit TVec2(T scalar) noexcept : x(scalar), y(scalar) {}
    /// Component-wise conversion (f32 <-> f64 <-> i32); float to integer truncates toward zero.
    template <VecComponent U>
    constexpr explicit TVec2(const TVec2<U>& other) noexcept : x(static_cast<T>(other.x)), y(static_cast<T>(other.y)) {}

    [[nodiscard]] static constexpr TVec2 zero() noexcept { return {T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec2 one() noexcept { return {T(1), T(1)}; }
    [[nodiscard]] static constexpr TVec2 unitX() noexcept { return {T(1), T(0)}; }
    [[nodiscard]] static constexpr TVec2 unitY() noexcept { return {T(0), T(1)}; }

    [[nodiscard]] constexpr T& operator[](usize index) noexcept {
        CY_ASSERT_MSG(index < 2, "Vec2 index out of range");
        return index == 0 ? x : y;
    }
    [[nodiscard]] constexpr const T& operator[](usize index) const noexcept {
        CY_ASSERT_MSG(index < 2, "Vec2 index out of range");
        return index == 0 ? x : y;
    }

    /// For cysokl::hashOf / HashMap keys. Consistent with ==: +0 and -0 hash alike.
    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(x, y); }

    /// Exact component-wise equality (NaN != NaN, +0 == -0).
    friend constexpr bool operator==(const TVec2& a, const TVec2& b) noexcept { return a.x == b.x && a.y == b.y; }

    // Written by components, not as `*this = *this + other`: the values are the same, and MSVC
    // keeps an accumulator in registers in a short loop (it stored and reloaded the temporary).
    constexpr TVec2& operator+=(const TVec2& other) noexcept {
        x = static_cast<T>(x + other.x);
        y = static_cast<T>(y + other.y);
        return *this;
    }
    constexpr TVec2& operator-=(const TVec2& other) noexcept {
        x = static_cast<T>(x - other.x);
        y = static_cast<T>(y - other.y);
        return *this;
    }
    constexpr TVec2& operator*=(const TVec2& other) noexcept {
        x = static_cast<T>(x * other.x);
        y = static_cast<T>(y * other.y);
        return *this;
    }
    constexpr TVec2& operator/=(const TVec2& other) noexcept {
        x = static_cast<T>(x / other.x);
        y = static_cast<T>(y / other.y);
        return *this;
    }
    constexpr TVec2& operator*=(T scalar) noexcept {
        x = static_cast<T>(x * scalar);
        y = static_cast<T>(y * scalar);
        return *this;
    }
    constexpr TVec2& operator/=(T scalar) noexcept {
        x = static_cast<T>(x / scalar);
        y = static_cast<T>(y / scalar);
        return *this;
    }
};

static_assert(sizeof(Vec2) == 8 && alignof(Vec2) == 4 && sizeof(DVec2) == 16 && alignof(DVec2) == 8);
static_assert(sizeof(IVec2) == 8 && std::is_trivially_copyable_v<Vec2> && std::is_standard_layout_v<Vec2>);

// ---------------------------------------------------------------------------------------------------
// Arithmetic (component-wise)
// ---------------------------------------------------------------------------------------------------
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator+(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return {static_cast<T>(a.x + b.x), static_cast<T>(a.y + b.y)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator-(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return {static_cast<T>(a.x - b.x), static_cast<T>(a.y - b.y)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator*(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return {static_cast<T>(a.x * b.x), static_cast<T>(a.y * b.y)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator/(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return {static_cast<T>(a.x / b.x), static_cast<T>(a.y / b.y)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator-(const TVec2<T>& a) noexcept {
    return {static_cast<T>(-a.x), static_cast<T>(-a.y)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator*(const TVec2<T>& a, T scalar) noexcept {
    return {static_cast<T>(a.x * scalar), static_cast<T>(a.y * scalar)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator*(T scalar, const TVec2<T>& a) noexcept {
    return {static_cast<T>(scalar * a.x), static_cast<T>(scalar * a.y)};
}
/// One division per component (not a multiplication by the reciprocal).
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> operator/(const TVec2<T>& a, T scalar) noexcept {
    return {static_cast<T>(a.x / scalar), static_cast<T>(a.y / scalar)};
}

// ---------------------------------------------------------------------------------------------------
// Products and lengths
// ---------------------------------------------------------------------------------------------------
/// a.x*b.x + a.y*b.y
template <VecComponent T> [[nodiscard]] constexpr T dot(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return static_cast<T>(a.x * b.x + a.y * b.y);
}
/// Z component of the 3D cross product: a.x*b.y - a.y*b.x.
template <VecComponent T> [[nodiscard]] constexpr T cross(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return static_cast<T>(a.x * b.y - a.y * b.x);
}
template <VecComponent T> [[nodiscard]] constexpr T lengthSquared(const TVec2<T>& v) noexcept {
    return dot(v, v);
}
template <Real T> [[nodiscard]] constexpr T length(const TVec2<T>& v) noexcept {
    return sqrt(lengthSquared(v));
}
template <VecComponent T> [[nodiscard]] constexpr T distanceSquared(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return lengthSquared(b - a);
}
template <Real T> [[nodiscard]] constexpr T distance(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return length(b - a);
}

/// v / length(v). Requires a non-zero, finite vector (checked in debug builds).
template <Real T> [[nodiscard]] constexpr TVec2<T> normalize(const TVec2<T>& v) noexcept {
    const T l = length(v);
    CY_ASSERT_MSG(l > T(0), "normalize: zero-length or NaN vector");
    return v / l;
}
/// normalize(v), or `fallback` when the squared length is zero, subnormal, infinite or NaN.
template <Real T> [[nodiscard]] constexpr TVec2<T> normalizeOr(const TVec2<T>& v, const TVec2<T>& fallback) noexcept {
    const T squared = lengthSquared(v);
    if (!(squared >= Constants<T>::minPositive) || !isFinite(squared)) {
        return fallback;
    }
    return v / sqrt(squared);
}
/// normalize(v), or `fallback` when the length of `v` is not greater than `minLength` (or is not
/// finite): the form for code that has a tolerance of its own. The comparison is on the length
/// itself, v / length as normalize.
template <Real T>
[[nodiscard]] constexpr TVec2<T> normalizeOr(const TVec2<T>& v, const TVec2<T>& fallback, T minLength) noexcept {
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
[[nodiscard]] constexpr bool isNormalized(const TVec2<T>& v, T tolerance = Constants<T>::unitTolerance) noexcept {
    return tolerance >= abs(lengthSquared(v) - T(1));
}

// ---------------------------------------------------------------------------------------------------
// Component-wise functions
// ---------------------------------------------------------------------------------------------------
template <VecComponent T> [[nodiscard]] constexpr TVec2<T>(min)(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return {(min)(a.x, b.x), (min)(a.y, b.y)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T>(max)(const TVec2<T>& a, const TVec2<T>& b) noexcept {
    return {(max)(a.x, b.x), (max)(a.y, b.y)};
}
template <VecComponent T>
[[nodiscard]] constexpr TVec2<T> clamp(const TVec2<T>& v, const TVec2<T>& low, const TVec2<T>& high) noexcept {
    return (min)((max)(v, low), high);
}
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> abs(const TVec2<T>& v) noexcept {
    return {abs(v.x), abs(v.y)};
}
template <VecComponent T> [[nodiscard]] constexpr T minComponent(const TVec2<T>& v) noexcept {
    return (min)(v.x, v.y);
}
template <VecComponent T> [[nodiscard]] constexpr T maxComponent(const TVec2<T>& v) noexcept {
    return (max)(v.x, v.y);
}
template <Real T> [[nodiscard]] constexpr TVec2<T> saturate(const TVec2<T>& v) noexcept {
    return {saturate(v.x), saturate(v.y)};
}
template <Real T> [[nodiscard]] constexpr TVec2<T> floor(const TVec2<T>& v) noexcept {
    return {floor(v.x), floor(v.y)};
}
template <Real T> [[nodiscard]] constexpr TVec2<T> ceil(const TVec2<T>& v) noexcept {
    return {ceil(v.x), ceil(v.y)};
}
template <Real T> [[nodiscard]] constexpr TVec2<T> round(const TVec2<T>& v) noexcept {
    return {round(v.x), round(v.y)};
}
template <Real T> [[nodiscard]] constexpr TVec2<T> trunc(const TVec2<T>& v) noexcept {
    return {trunc(v.x), trunc(v.y)};
}
template <Real T> [[nodiscard]] constexpr TVec2<T> fract(const TVec2<T>& v) noexcept {
    return {fract(v.x), fract(v.y)};
}
/// a + (b - a) * t, per component.
template <Real T> [[nodiscard]] constexpr TVec2<T> lerp(const TVec2<T>& a, const TVec2<T>& b, T t) noexcept {
    return {lerp(a.x, b.x, t), lerp(a.y, b.y, t)};
}

// ---------------------------------------------------------------------------------------------------
// Classification and comparisons
// ---------------------------------------------------------------------------------------------------
/// True when any component is NaN.
template <Real T> [[nodiscard]] constexpr bool isNaN(const TVec2<T>& v) noexcept {
    return isNaN(v.x) || isNaN(v.y);
}
/// True when every component is finite.
template <Real T> [[nodiscard]] constexpr bool isFinite(const TVec2<T>& v) noexcept {
    return isFinite(v.x) && isFinite(v.y);
}
/// nearlyEqual() of every pair of components.
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TVec2<T>& a, const TVec2<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.x, b.x, absTolerance, relTolerance) && nearlyEqual(a.y, b.y, absTolerance, relTolerance);
}
template <Real T>
[[nodiscard]] constexpr bool nearlyZero(const TVec2<T>& v, T absTolerance = Constants<T>::absTolerance) noexcept {
    return nearlyZero(v.x, absTolerance) && nearlyZero(v.y, absTolerance);
}

// ---------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------
/// v rotated by a quarter turn: (-y, x).
template <VecComponent T> [[nodiscard]] constexpr TVec2<T> perpendicular(const TVec2<T>& v) noexcept {
    return {static_cast<T>(-v.y), v.x};
}
/// Angle of the vector from +X toward +Y, in (-pi, pi]: atan2(y, x).
template <Real T> [[nodiscard]] constexpr T angle(const TVec2<T>& v) noexcept {
    return atan2(v.y, v.x);
}
/// Unit vector at `radians` from +X toward +Y: (cos, sin).
template <Real T> [[nodiscard]] constexpr TVec2<T> fromAngle(T radians) noexcept {
    const SinCos<T> sc = sinCos(radians);
    return {sc.cos, sc.sin};
}
/// v rotated by `radians` from +X toward +Y: (x cos - y sin, x sin + y cos).
template <Real T> [[nodiscard]] constexpr TVec2<T> rotate(const TVec2<T>& v, T radians) noexcept {
    const SinCos<T> sc = sinCos(radians);
    return {v.x * sc.cos - v.y * sc.sin, v.x * sc.sin + v.y * sc.cos};
}
/// Reflection of `incident` on the plane of unit normal `normal`: i - 2 dot(i, n) n.
template <Real T> [[nodiscard]] constexpr TVec2<T> reflect(const TVec2<T>& incident, const TVec2<T>& normal) noexcept {
    return incident - normal * (T(2) * dot(incident, normal));
}
/// Component of `v` along `onto` (not necessarily unit; must be non-zero).
template <Real T> [[nodiscard]] constexpr TVec2<T> project(const TVec2<T>& v, const TVec2<T>& onto) noexcept {
    return onto * (dot(v, onto) / dot(onto, onto));
}
/// v - project(v, onto): the part of `v` perpendicular to `onto`.
template <Real T> [[nodiscard]] constexpr TVec2<T> reject(const TVec2<T>& v, const TVec2<T>& onto) noexcept {
    return v - project(v, onto);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Vec2, "CySkalyr.Vec2");
CY_STABLE_TYPE_NAME(cyskalyr::DVec2, "CySkalyr.DVec2");
CY_STABLE_TYPE_NAME(cyskalyr::IVec2, "CySkalyr.IVec2");
