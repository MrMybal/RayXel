// CySkalyr - linear/Vec3A.h
// Three f32 components in one SIMD register: Vec3A, 16 bytes, aligned on 16.
//
//   struct BodyVelocity { Vec3A linear; Vec3A angular; };        // 16-byte storage of a solver
//   Vec3A r{contact.armA};                                       // from a 12-byte Vec3
//   f32 vn = dot(n, (b.linear + cross(b.angular, rB)) - (a.linear + cross(a.angular, rA)));
//   a.angular -= (inverseInertia * cross(rA, impulse));          // Mat3 * Vec3A
//   Vec3 stored = v.xyz();                                       // back to 12 bytes
//
// Vec3 stays the type of the data (12 bytes, no padding, convention 4.6). Vec3A is the type of the
// COMPUTATION in a hot loop: a chain of Vec3 operations is compiled component by component,
// because a 12-byte value has no register of its own; the same chain on Vec3A is one packed
// instruction per operation. Measured on the rows of a contact solver (one row = two cross
// products, a dot product and four vector updates): 6.9 ns with Vec3, 4.3 ns with Vec3A stored as
// such (x86-64, SSE2), 24 ns against 15 to 17 ns on a Quest 3. Four independent rows at a time:
// linear/Vec3Wide.h.
//
// - THE SAME BITS AS Vec3. Every function here returns, in x, y and z, exactly what the function
//   of the same name returns for Vec3 (linear/Vec3.h, linear/Quat.h, linear/Mat3.h): the same
//   operations in the same order, at run time and in constant expressions.
// - The fourth float, `padding`, belongs to no result. It is zero in a value built by a
//   constructor, unspecified after arithmetic, never compared and never hashed: do not hash or
//   compare the 16 raw bytes of a Vec3A. No function here divides by it.
// - f32 only: f64 code keeps DVec3.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/simd/Estimate.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

struct alignas(16) Vec3A {
    using Component = f32;

    f32 x{};
    f32 y{};
    f32 z{};
    /// Not a component: see the header comment.
    f32 padding{};

    constexpr Vec3A() noexcept = default;
    constexpr Vec3A(f32 xValue, f32 yValue, f32 zValue) noexcept : x(xValue), y(yValue), z(zValue) {}
    /// All components set to `scalar`.
    constexpr explicit Vec3A(f32 scalar) noexcept : x(scalar), y(scalar), z(scalar) {}
    /// The components of a 12-byte vector.
    constexpr explicit Vec3A(const Vec3& v) noexcept : x(v.x), y(v.y), z(v.z) {
        if (!std::is_constant_evaluated()) {
            simd::store4a(reinterpret_cast<f32*>(this), simd::load3(&v.x)); // one load, not three
        }
    }

    [[nodiscard]] static constexpr Vec3A zero() noexcept { return {0.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A one() noexcept { return {1.0f, 1.0f, 1.0f}; }
    [[nodiscard]] static constexpr Vec3A unitX() noexcept { return {1.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A unitY() noexcept { return {0.0f, 1.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A unitZ() noexcept { return {0.0f, 0.0f, 1.0f}; }

    // Axes of Cyngine's left-handed, Z-up frame.
    [[nodiscard]] static constexpr Vec3A forward() noexcept { return {1.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A backward() noexcept { return {-1.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A right() noexcept { return {0.0f, 1.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A left() noexcept { return {0.0f, -1.0f, 0.0f}; }
    [[nodiscard]] static constexpr Vec3A up() noexcept { return {0.0f, 0.0f, 1.0f}; }
    [[nodiscard]] static constexpr Vec3A down() noexcept { return {0.0f, 0.0f, -1.0f}; }

    /// The three components as a 12-byte vector.
    [[nodiscard]] constexpr Vec3 xyz() const noexcept {
        if (!std::is_constant_evaluated()) {
            Vec3 result;
            simd::store3(&result.x, simd::load4a(reinterpret_cast<const f32*>(this)));
            return result;
        }
        return {x, y, z};
    }

    [[nodiscard]] constexpr f32& operator[](usize index) noexcept {
        CY_ASSERT_MSG(index < 3, "Vec3A index out of range");
        return index == 0 ? x : (index == 1 ? y : z);
    }
    [[nodiscard]] constexpr const f32& operator[](usize index) const noexcept {
        CY_ASSERT_MSG(index < 3, "Vec3A index out of range");
        return index == 0 ? x : (index == 1 ? y : z);
    }

    /// The hash of the Vec3 with the same components (the padding is not hashed).
    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(x, y, z); }

    /// Exact equality of x, y and z (NaN != NaN, +0 == -0); the padding is not compared.
    friend constexpr bool operator==(const Vec3A& a, const Vec3A& b) noexcept {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    constexpr Vec3A& operator+=(const Vec3A& other) noexcept;
    constexpr Vec3A& operator-=(const Vec3A& other) noexcept;
    constexpr Vec3A& operator*=(const Vec3A& other) noexcept;
    constexpr Vec3A& operator/=(const Vec3A& other) noexcept;
    constexpr Vec3A& operator*=(f32 scalar) noexcept;
    constexpr Vec3A& operator/=(f32 scalar) noexcept;
};

static_assert(sizeof(Vec3A) == 16 && alignof(Vec3A) == 16);
static_assert(std::is_trivially_copyable_v<Vec3A> && std::is_standard_layout_v<Vec3A>);

namespace detail {

/// The four floats of a Vec3A as one register (lane w is the padding).
[[nodiscard]] CY_FORCEINLINE simd::Float4 toFloat4(const Vec3A& v) noexcept {
    return simd::load4a(reinterpret_cast<const f32*>(&v));
}
[[nodiscard]] CY_FORCEINLINE Vec3A toVec3A(simd::Float4 lanes) noexcept {
    Vec3A result;
    simd::store4a(reinterpret_cast<f32*>(&result), lanes);
    return result;
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Arithmetic (component-wise)
// ---------------------------------------------------------------------------------------------------
[[nodiscard]] constexpr Vec3A operator+(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(detail::toFloat4(a) + detail::toFloat4(b));
    }
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[nodiscard]] constexpr Vec3A operator-(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(detail::toFloat4(a) - detail::toFloat4(b));
    }
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] constexpr Vec3A operator*(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(detail::toFloat4(a) * detail::toFloat4(b));
    }
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
[[nodiscard]] constexpr Vec3A operator/(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        // The fourth lane divides by b.z, not by the padding of `b`: a zero there would be a
        // division by zero that the caller never wrote (a floating-point flag, a compiler warning).
        return detail::toVec3A(detail::toFloat4(a) / simd::swizzle<0, 1, 2, 2>(detail::toFloat4(b)));
    }
    return {a.x / b.x, a.y / b.y, a.z / b.z};
}
[[nodiscard]] constexpr Vec3A operator-(const Vec3A& a) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(-detail::toFloat4(a));
    }
    return {-a.x, -a.y, -a.z};
}
[[nodiscard]] constexpr Vec3A operator*(const Vec3A& a, f32 scalar) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(detail::toFloat4(a) * simd::splat(scalar));
    }
    return {a.x * scalar, a.y * scalar, a.z * scalar};
}
[[nodiscard]] constexpr Vec3A operator*(f32 scalar, const Vec3A& a) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(simd::splat(scalar) * detail::toFloat4(a));
    }
    return {scalar * a.x, scalar * a.y, scalar * a.z};
}
/// One division per component (not a multiplication by the reciprocal).
[[nodiscard]] constexpr Vec3A operator/(const Vec3A& a, f32 scalar) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(detail::toFloat4(a) / simd::splat(scalar));
    }
    return {a.x / scalar, a.y / scalar, a.z / scalar};
}

constexpr Vec3A& Vec3A::operator+=(const Vec3A& other) noexcept {
    return *this = *this + other;
}
constexpr Vec3A& Vec3A::operator-=(const Vec3A& other) noexcept {
    return *this = *this - other;
}
constexpr Vec3A& Vec3A::operator*=(const Vec3A& other) noexcept {
    return *this = *this * other;
}
constexpr Vec3A& Vec3A::operator/=(const Vec3A& other) noexcept {
    return *this = *this / other;
}
constexpr Vec3A& Vec3A::operator*=(f32 scalar) noexcept {
    return *this = *this * scalar;
}
constexpr Vec3A& Vec3A::operator/=(f32 scalar) noexcept {
    return *this = *this / scalar;
}

// ---------------------------------------------------------------------------------------------------
// Products and lengths
// ---------------------------------------------------------------------------------------------------
/// (a.x*b.x + a.y*b.y) + a.z*b.z
[[nodiscard]] constexpr f32 dot(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return simd::dot3(detail::toFloat4(a), detail::toFloat4(b));
    }
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}
/// (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)
[[nodiscard]] constexpr Vec3A cross(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(simd::cross3(detail::toFloat4(a), detail::toFloat4(b)));
    }
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] constexpr f32 lengthSquared(const Vec3A& v) noexcept {
    return dot(v, v);
}
[[nodiscard]] constexpr f32 length(const Vec3A& v) noexcept {
    return sqrt(lengthSquared(v));
}
[[nodiscard]] constexpr f32 distanceSquared(const Vec3A& a, const Vec3A& b) noexcept {
    return lengthSquared(b - a);
}
[[nodiscard]] constexpr f32 distance(const Vec3A& a, const Vec3A& b) noexcept {
    return length(b - a);
}

/// v / length(v). Requires a non-zero, finite vector (checked in debug builds).
[[nodiscard]] constexpr Vec3A normalize(const Vec3A& v) noexcept {
    if (!std::is_constant_evaluated()) {
        using namespace simd;
        const Float4 lanes = detail::toFloat4(v);
        const Float4 squares = lanes * lanes;
        const Float4 l =
            sqrt((swizzle<0, 0, 0, 0>(squares) + swizzle<1, 1, 1, 1>(squares)) + swizzle<2, 2, 2, 2>(squares));
        CY_ASSERT_MSG(getX(l) > 0.0f, "normalize: zero-length or NaN vector");
        return detail::toVec3A(lanes / l);
    }
    return Vec3A(normalize(v.xyz()));
}
/// normalize(v), or `fallback` when the squared length is zero, subnormal, infinite or NaN.
[[nodiscard]] constexpr Vec3A normalizeOr(const Vec3A& v, const Vec3A& fallback) noexcept {
    const f32 squared = lengthSquared(v);
    if (!(squared >= Constants<f32>::minPositive) || !isFinite(squared)) {
        return fallback;
    }
    return v / sqrt(squared);
}
/// normalize(v), or `fallback` when the length of `v` is not greater than `minLength` (or is not
/// finite): see normalizeOr(Vec3, Vec3, f32).
[[nodiscard]] constexpr Vec3A normalizeOr(const Vec3A& v, const Vec3A& fallback, f32 minLength) noexcept {
    const f32 squared = lengthSquared(v);
    if (!isFinite(squared)) {
        return fallback;
    }
    const f32 l = sqrt(squared);
    if (!(l > minLength)) {
        return fallback;
    }
    return v / l;
}
/// True when |v|^2 is within `tolerance` of 1.
[[nodiscard]] constexpr bool isNormalized(const Vec3A& v, f32 tolerance = Constants<f32>::unitTolerance) noexcept {
    return tolerance >= abs(lengthSquared(v) - 1.0f);
}

// ---------------------------------------------------------------------------------------------------
// Component-wise functions
// ---------------------------------------------------------------------------------------------------
[[nodiscard]] constexpr Vec3A(min)(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A((simd::min)(detail::toFloat4(a), detail::toFloat4(b)));
    }
    return {(min)(a.x, b.x), (min)(a.y, b.y), (min)(a.z, b.z)};
}
[[nodiscard]] constexpr Vec3A(max)(const Vec3A& a, const Vec3A& b) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A((simd::max)(detail::toFloat4(a), detail::toFloat4(b)));
    }
    return {(max)(a.x, b.x), (max)(a.y, b.y), (max)(a.z, b.z)};
}
[[nodiscard]] constexpr Vec3A clamp(const Vec3A& v, const Vec3A& low, const Vec3A& high) noexcept {
    return (min)((max)(v, low), high);
}
[[nodiscard]] constexpr Vec3A abs(const Vec3A& v) noexcept {
    if (!std::is_constant_evaluated()) {
        return detail::toVec3A(simd::abs(detail::toFloat4(v)));
    }
    return {abs(v.x), abs(v.y), abs(v.z)};
}
[[nodiscard]] constexpr f32 minComponent(const Vec3A& v) noexcept {
    return (min)((min)(v.x, v.y), v.z);
}
[[nodiscard]] constexpr f32 maxComponent(const Vec3A& v) noexcept {
    return (max)((max)(v.x, v.y), v.z);
}
/// a + (b - a) * t, per component.
[[nodiscard]] constexpr Vec3A lerp(const Vec3A& a, const Vec3A& b, f32 t) noexcept {
    return a + (b - a) * t;
}

// ---------------------------------------------------------------------------------------------------
// Classification and comparisons
// ---------------------------------------------------------------------------------------------------
/// True when any component is NaN.
[[nodiscard]] constexpr bool isNaN(const Vec3A& v) noexcept {
    return isNaN(v.x) || isNaN(v.y) || isNaN(v.z);
}
/// True when every component is finite.
[[nodiscard]] constexpr bool isFinite(const Vec3A& v) noexcept {
    return isFinite(v.x) && isFinite(v.y) && isFinite(v.z);
}
/// nearlyEqual() of every pair of components.
[[nodiscard]] constexpr bool nearlyEqual(const Vec3A& a, const Vec3A& b,
                                         f32 absTolerance = Constants<f32>::absTolerance,
                                         f32 relTolerance = Constants<f32>::relTolerance) noexcept {
    return nearlyEqual(a.x, b.x, absTolerance, relTolerance) && nearlyEqual(a.y, b.y, absTolerance, relTolerance) &&
           nearlyEqual(a.z, b.z, absTolerance, relTolerance);
}
[[nodiscard]] constexpr bool nearlyZero(const Vec3A& v, f32 absTolerance = Constants<f32>::absTolerance) noexcept {
    return nearlyZero(v.x, absTolerance) && nearlyZero(v.y, absTolerance) && nearlyZero(v.z, absTolerance);
}

// ---------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------
/// Reflection of `incident` on the plane of unit normal `normal`: i - 2 dot(i, n) n.
[[nodiscard]] constexpr Vec3A reflect(const Vec3A& incident, const Vec3A& normal) noexcept {
    return incident - normal * (2.0f * dot(incident, normal));
}
/// The part of `v` that lies in the plane of unit normal `unitNormal`: v - n * dot(v, n).
[[nodiscard]] constexpr Vec3A projectOnPlane(const Vec3A& v, const Vec3A& unitNormal) noexcept {
    return v - unitNormal * dot(v, unitNormal);
}

// ---------------------------------------------------------------------------------------------------
// Rotations and matrices
// ---------------------------------------------------------------------------------------------------
/// The vector v rotated by the unit quaternion q: rotate(q, v.xyz()).
[[nodiscard]] constexpr Vec3A rotate(const Quat& q, const Vec3A& v) noexcept {
    if (!std::is_constant_evaluated()) {
        using namespace simd;
        const Float4 u = detail::toFloat4(q); // lane w (q.w) does not reach the x, y, z results
        const Float4 lanes = detail::toFloat4(v);
        const Float4 c = cross3(u, lanes);
        const Float4 t = c + c;
        return detail::toVec3A(lanes + (t * splat(q.w) + cross3(u, t)));
    }
    return Vec3A(rotate(q, v.xyz()));
}
/// The vector v rotated by the inverse of the unit quaternion q.
[[nodiscard]] constexpr Vec3A inverseRotate(const Quat& q, const Vec3A& v) noexcept {
    return rotate(conjugate(q), v);
}

/// (c0*v.x + c1*v.y) + c2*v.z: m * v.xyz().
///
/// The matrix is read as its floats 0..3, 4..7 and 8, the three slices Mat3::fromQuat writes: a
/// matrix at rest costs two loads and one float, and Mat3::fromQuat(q) * v never reaches memory.
/// (This form is not the one of Mat3 * Vec3, which stays component by component: on a matrix
/// that was itself just computed by a product, the mix of the two was slower, 0.7x.)
[[nodiscard]] constexpr Vec3A operator*(const Mat3& m, const Vec3A& v) noexcept {
    if (!std::is_constant_evaluated()) {
        using namespace simd;
        const f32* const floats = reinterpret_cast<const f32*>(&m);
        const Float4 head = load4(floats);     // c0.x c0.y c0.z c1.x
        const Float4 tail = load4(floats + 4); // c1.y c1.z c2.x c2.y
        const Float4 c1 = swizzle<0, 2, 3, 3>(shuffle<3, 3, 0, 1>(head, tail));
        const Float4 c2 = shuffle<2, 3, 0, 0>(tail, splat(m.c2.z));
        const Float4 lanes = detail::toFloat4(v);
        return detail::toVec3A((head * swizzle<0, 0, 0, 0>(lanes) + c1 * swizzle<1, 1, 1, 1>(lanes)) +
                               c2 * swizzle<2, 2, 2, 2>(lanes));
    }
    return Vec3A(m * v.xyz());
}

namespace fast {

/// v / length(v) with the reciprocal square root estimate of the CPU, refined once: the
/// cyskalyr::fast contract (core/FastMath.h), an accuracy rather than bits; see
/// fast::normalize(Vec3), whose accuracy and conditions are the same.
[[nodiscard]] constexpr Vec3A normalize(const Vec3A& v) noexcept {
    if (!std::is_constant_evaluated()) {
        using namespace simd;
        const Float4 lanes = cyskalyr::detail::toFloat4(v);
        const Float4 squares = lanes * lanes;
        const Float4 sum = (swizzle<0, 0, 0, 0>(squares) + swizzle<1, 1, 1, 1>(squares)) + swizzle<2, 2, 2, 2>(squares);
        CY_ASSERT_MSG(getX(sum) >= Constants<f32>::minPositive, "fast::normalize: zero, tiny or NaN vector");
        return cyskalyr::detail::toVec3A(lanes * hardware::rsqrtRefined(sum));
    }
    return cyskalyr::normalize(v);
}

} // namespace fast

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Vec3A, "CySkalyr.Vec3A");
