// CySkalyr - linear/Vec4.h
// Four-component vector: Vec4 (f32), DVec4 (f64), IVec4 (i32).
//
//   constexpr Vec4 a{1.0f, 2.0f, 3.0f, 4.0f};
//   Vec4 b = a * 2.0f + Vec4::unitW();
//   f32 d = dot(a, b);
//
// - Vec4 (f32) is 16 bytes, aligned on 16: it maps onto one SIMD register. At run time its
//   arithmetic goes through simd/Float4.h (SSE2 / NEON / scalar fallback); in constant
//   expressions the same operations are evaluated lane by lane. Both give the same bits.
// - DVec4 (32 bytes) and IVec4 (16 bytes) keep their natural alignment and are plain scalar code.
// - The order of the operations is part of the contract:
//     dot(a, b) = (a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w)
//     length(v) = sqrt(dot(v, v)); normalize(v) = v / length(v)
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <concepts>
#include <type_traits>

namespace cyskalyr {

namespace detail {

/// 16 for the f32 instantiation (one SIMD register), the natural alignment otherwise.
template <VecComponent T> inline constexpr usize kVec4Alignment = std::same_as<T, f32> ? usize{16} : alignof(T);

} // namespace detail

template <VecComponent T> struct alignas(detail::kVec4Alignment<T>) TVec4 {
    using Component = T;

    T x{};
    T y{};
    T z{};
    T w{};

    constexpr TVec4() noexcept = default;
    constexpr TVec4(T xValue, T yValue, T zValue, T wValue) noexcept : x(xValue), y(yValue), z(zValue), w(wValue) {}
    /// All components set to `scalar`.
    constexpr explicit TVec4(T scalar) noexcept : x(scalar), y(scalar), z(scalar), w(scalar) {}
    constexpr TVec4(const TVec3<T>& xyzValue, T wValue) noexcept
        : x(xyzValue.x), y(xyzValue.y), z(xyzValue.z), w(wValue) {}
    /// Component-wise conversion (f32 <-> f64 <-> i32); float to integer truncates toward zero.
    template <VecComponent U>
    constexpr explicit TVec4(const TVec4<U>& other) noexcept
        : x(static_cast<T>(other.x)), y(static_cast<T>(other.y)), z(static_cast<T>(other.z)),
          w(static_cast<T>(other.w)) {}

    [[nodiscard]] static constexpr TVec4 zero() noexcept { return {T(0), T(0), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec4 one() noexcept { return {T(1), T(1), T(1), T(1)}; }
    [[nodiscard]] static constexpr TVec4 unitX() noexcept { return {T(1), T(0), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec4 unitY() noexcept { return {T(0), T(1), T(0), T(0)}; }
    [[nodiscard]] static constexpr TVec4 unitZ() noexcept { return {T(0), T(0), T(1), T(0)}; }
    [[nodiscard]] static constexpr TVec4 unitW() noexcept { return {T(0), T(0), T(0), T(1)}; }

    [[nodiscard]] constexpr TVec3<T> xyz() const noexcept { return {x, y, z}; }
    [[nodiscard]] constexpr TVec2<T> xy() const noexcept { return {x, y}; }

    [[nodiscard]] constexpr T& operator[](usize index) noexcept {
        CY_ASSERT_MSG(index < 4, "Vec4 index out of range");
        return index == 0 ? x : (index == 1 ? y : (index == 2 ? z : w));
    }
    [[nodiscard]] constexpr const T& operator[](usize index) const noexcept {
        CY_ASSERT_MSG(index < 4, "Vec4 index out of range");
        return index == 0 ? x : (index == 1 ? y : (index == 2 ? z : w));
    }

    /// For cysokl::hashOf / HashMap keys. Consistent with ==: +0 and -0 hash alike.
    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(x, y, z, w); }

    /// Exact component-wise equality (NaN != NaN, +0 == -0).
    friend constexpr bool operator==(const TVec4& a, const TVec4& b) noexcept {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    }

    constexpr TVec4& operator+=(const TVec4& other) noexcept { return *this = *this + other; }
    constexpr TVec4& operator-=(const TVec4& other) noexcept { return *this = *this - other; }
    constexpr TVec4& operator*=(const TVec4& other) noexcept { return *this = *this * other; }
    constexpr TVec4& operator/=(const TVec4& other) noexcept { return *this = *this / other; }
    constexpr TVec4& operator*=(T scalar) noexcept { return *this = *this * scalar; }
    constexpr TVec4& operator/=(T scalar) noexcept { return *this = *this / scalar; }
};

static_assert(sizeof(Vec4) == 16 && alignof(Vec4) == 16 && sizeof(DVec4) == 32 && alignof(DVec4) == 8);
static_assert(sizeof(IVec4) == 16 && alignof(IVec4) == 4);
static_assert(std::is_trivially_copyable_v<Vec4> && std::is_standard_layout_v<Vec4>);

namespace detail {

/// The four components as one register (Vec4 is 16-byte aligned and has no padding).
[[nodiscard]] CY_FORCEINLINE simd::Float4 toFloat4(const TVec4<f32>& v) noexcept {
    return simd::load4a(reinterpret_cast<const f32*>(&v));
}
[[nodiscard]] CY_FORCEINLINE TVec4<f32> toVec4(simd::Float4 lanes) noexcept {
    TVec4<f32> result;
    simd::store4a(reinterpret_cast<f32*>(&result), lanes);
    return result;
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Arithmetic (component-wise)
// ---------------------------------------------------------------------------------------------------
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator+(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(detail::toFloat4(a) + detail::toFloat4(b));
        }
    }
    return {static_cast<T>(a.x + b.x), static_cast<T>(a.y + b.y), static_cast<T>(a.z + b.z), static_cast<T>(a.w + b.w)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator-(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(detail::toFloat4(a) - detail::toFloat4(b));
        }
    }
    return {static_cast<T>(a.x - b.x), static_cast<T>(a.y - b.y), static_cast<T>(a.z - b.z), static_cast<T>(a.w - b.w)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator*(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(detail::toFloat4(a) * detail::toFloat4(b));
        }
    }
    return {static_cast<T>(a.x * b.x), static_cast<T>(a.y * b.y), static_cast<T>(a.z * b.z), static_cast<T>(a.w * b.w)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator/(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(detail::toFloat4(a) / detail::toFloat4(b));
        }
    }
    return {static_cast<T>(a.x / b.x), static_cast<T>(a.y / b.y), static_cast<T>(a.z / b.z), static_cast<T>(a.w / b.w)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator-(const TVec4<T>& a) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(-detail::toFloat4(a));
        }
    }
    return {static_cast<T>(-a.x), static_cast<T>(-a.y), static_cast<T>(-a.z), static_cast<T>(-a.w)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator*(const TVec4<T>& a, T scalar) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(detail::toFloat4(a) * simd::splat(scalar));
        }
    }
    return {static_cast<T>(a.x * scalar), static_cast<T>(a.y * scalar), static_cast<T>(a.z * scalar),
            static_cast<T>(a.w * scalar)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator*(T scalar, const TVec4<T>& a) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(simd::splat(scalar) * detail::toFloat4(a));
        }
    }
    return {static_cast<T>(scalar * a.x), static_cast<T>(scalar * a.y), static_cast<T>(scalar * a.z),
            static_cast<T>(scalar * a.w)};
}
/// One division per component (not a multiplication by the reciprocal).
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> operator/(const TVec4<T>& a, T scalar) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(detail::toFloat4(a) / simd::splat(scalar));
        }
    }
    return {static_cast<T>(a.x / scalar), static_cast<T>(a.y / scalar), static_cast<T>(a.z / scalar),
            static_cast<T>(a.w / scalar)};
}

// ---------------------------------------------------------------------------------------------------
// Products and lengths
// ---------------------------------------------------------------------------------------------------
/// (a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w)
template <VecComponent T> [[nodiscard]] constexpr T dot(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return simd::dot4(detail::toFloat4(a), detail::toFloat4(b));
        }
    }
    return static_cast<T>((a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w));
}
template <VecComponent T> [[nodiscard]] constexpr T lengthSquared(const TVec4<T>& v) noexcept {
    return dot(v, v);
}
template <Real T> [[nodiscard]] constexpr T length(const TVec4<T>& v) noexcept {
    return sqrt(lengthSquared(v));
}
template <VecComponent T> [[nodiscard]] constexpr T distanceSquared(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    return lengthSquared(b - a);
}
template <Real T> [[nodiscard]] constexpr T distance(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    return length(b - a);
}

/// v / length(v). Requires a non-zero, finite vector (checked in debug builds).
template <Real T> [[nodiscard]] constexpr TVec4<T> normalize(const TVec4<T>& v) noexcept {
    const T l = length(v);
    CY_ASSERT_MSG(l > T(0), "normalize: zero-length or NaN vector");
    return v / l;
}
/// normalize(v), or `fallback` when the squared length is zero, subnormal, infinite or NaN.
template <Real T> [[nodiscard]] constexpr TVec4<T> normalizeOr(const TVec4<T>& v, const TVec4<T>& fallback) noexcept {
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
[[nodiscard]] constexpr TVec4<T> normalizeOr(const TVec4<T>& v, const TVec4<T>& fallback, T minLength) noexcept {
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
[[nodiscard]] constexpr bool isNormalized(const TVec4<T>& v, T tolerance = Constants<T>::unitTolerance) noexcept {
    return tolerance >= abs(lengthSquared(v) - T(1));
}

// ---------------------------------------------------------------------------------------------------
// Component-wise functions
// ---------------------------------------------------------------------------------------------------
template <VecComponent T> [[nodiscard]] constexpr TVec4<T>(min)(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4((simd::min)(detail::toFloat4(a), detail::toFloat4(b)));
        }
    }
    return {(min)(a.x, b.x), (min)(a.y, b.y), (min)(a.z, b.z), (min)(a.w, b.w)};
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T>(max)(const TVec4<T>& a, const TVec4<T>& b) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4((simd::max)(detail::toFloat4(a), detail::toFloat4(b)));
        }
    }
    return {(max)(a.x, b.x), (max)(a.y, b.y), (max)(a.z, b.z), (max)(a.w, b.w)};
}
template <VecComponent T>
[[nodiscard]] constexpr TVec4<T> clamp(const TVec4<T>& v, const TVec4<T>& low, const TVec4<T>& high) noexcept {
    return (min)((max)(v, low), high);
}
template <VecComponent T> [[nodiscard]] constexpr TVec4<T> abs(const TVec4<T>& v) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(simd::abs(detail::toFloat4(v)));
        }
    }
    return {abs(v.x), abs(v.y), abs(v.z), abs(v.w)};
}
template <VecComponent T> [[nodiscard]] constexpr T minComponent(const TVec4<T>& v) noexcept {
    return (min)((min)(v.x, v.y), (min)(v.z, v.w));
}
template <VecComponent T> [[nodiscard]] constexpr T maxComponent(const TVec4<T>& v) noexcept {
    return (max)((max)(v.x, v.y), (max)(v.z, v.w));
}
template <Real T> [[nodiscard]] constexpr TVec4<T> saturate(const TVec4<T>& v) noexcept {
    return (min)((max)(v, TVec4<T>::zero()), TVec4<T>::one());
}
template <Real T> [[nodiscard]] constexpr TVec4<T> floor(const TVec4<T>& v) noexcept {
    return {floor(v.x), floor(v.y), floor(v.z), floor(v.w)};
}
template <Real T> [[nodiscard]] constexpr TVec4<T> ceil(const TVec4<T>& v) noexcept {
    return {ceil(v.x), ceil(v.y), ceil(v.z), ceil(v.w)};
}
template <Real T> [[nodiscard]] constexpr TVec4<T> round(const TVec4<T>& v) noexcept {
    return {round(v.x), round(v.y), round(v.z), round(v.w)};
}
template <Real T> [[nodiscard]] constexpr TVec4<T> trunc(const TVec4<T>& v) noexcept {
    return {trunc(v.x), trunc(v.y), trunc(v.z), trunc(v.w)};
}
template <Real T> [[nodiscard]] constexpr TVec4<T> fract(const TVec4<T>& v) noexcept {
    return {fract(v.x), fract(v.y), fract(v.z), fract(v.w)};
}
/// a + (b - a) * t, per component.
template <Real T> [[nodiscard]] constexpr TVec4<T> lerp(const TVec4<T>& a, const TVec4<T>& b, T t) noexcept {
    return a + (b - a) * t;
}

// ---------------------------------------------------------------------------------------------------
// Classification and comparisons
// ---------------------------------------------------------------------------------------------------
/// True when any component is NaN.
template <Real T> [[nodiscard]] constexpr bool isNaN(const TVec4<T>& v) noexcept {
    return isNaN(v.x) || isNaN(v.y) || isNaN(v.z) || isNaN(v.w);
}
/// True when every component is finite.
template <Real T> [[nodiscard]] constexpr bool isFinite(const TVec4<T>& v) noexcept {
    return isFinite(v.x) && isFinite(v.y) && isFinite(v.z) && isFinite(v.w);
}
/// nearlyEqual() of every pair of components.
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TVec4<T>& a, const TVec4<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.x, b.x, absTolerance, relTolerance) && nearlyEqual(a.y, b.y, absTolerance, relTolerance) &&
           nearlyEqual(a.z, b.z, absTolerance, relTolerance) && nearlyEqual(a.w, b.w, absTolerance, relTolerance);
}
template <Real T>
[[nodiscard]] constexpr bool nearlyZero(const TVec4<T>& v, T absTolerance = Constants<T>::absTolerance) noexcept {
    return nearlyZero(v.x, absTolerance) && nearlyZero(v.y, absTolerance) && nearlyZero(v.z, absTolerance) &&
           nearlyZero(v.w, absTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Vec4, "CySkalyr.Vec4");
CY_STABLE_TYPE_NAME(cyskalyr::DVec4, "CySkalyr.DVec4");
CY_STABLE_TYPE_NAME(cyskalyr::IVec4, "CySkalyr.IVec4");
