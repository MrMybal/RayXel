// CySkalyr - linear/Mat3.h
// 3x3 matrix: Mat3 (f32), DMat3 (f64). Rotations, scales and the linear part of the affine types.
//
//   Mat3 r = Mat3::fromQuat(q);
//   Vec3 v = r * Vec3::forward();          // column vectors: v' = M * v
//   Mat3 both = yawMatrix * pitchMatrix;   // applies pitch first, then yaw
//
// Conventions (docs/Conventions.md):
// - Column vectors, stored by columns: m[c] is column c, m.at(row, col) one element. The columns
//   of a rotation matrix are the images of the axes: m[0] is where +X (forward) goes.
// - M * N applies N first, then M. The same rule holds for quaternions and transforms.
// - The default value is the identity.
// - Operation order (part of the contract):
//     (M * v)_i     = (m_i0*v.x + m_i1*v.y) + m_i2*v.z
//     (M * N)[c]    = M * N[c]
//     determinant   = (c0.x*K0 + c0.y*K1) + c0.z*K2, K = cross(c1, c2)
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Errors.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/Status.h"
#include "cysokl/types/TypeId.h"

#include <cstring>
#include <type_traits>

namespace cyskalyr {

template <Real T> struct TMat3 {
    using Component = T;
    using Column = TVec3<T>;

    Column c0{T(1), T(0), T(0)};
    Column c1{T(0), T(1), T(0)};
    Column c2{T(0), T(0), T(1)};

    /// The identity.
    constexpr TMat3() noexcept = default;
    /// From three columns.
    constexpr TMat3(const Column& column0, const Column& column1, const Column& column2) noexcept
        : c0(column0), c1(column1), c2(column2) {}
    /// Precision conversion (f32 <-> f64).
    template <Real U>
    constexpr explicit TMat3(const TMat3<U>& other) noexcept
        : c0(Column(other.c0)), c1(Column(other.c1)), c2(Column(other.c2)) {}

    [[nodiscard]] static constexpr TMat3 identity() noexcept { return {}; }
    [[nodiscard]] static constexpr TMat3 zero() noexcept { return {Column::zero(), Column::zero(), Column::zero()}; }
    [[nodiscard]] static constexpr TMat3 fromColumns(const Column& column0, const Column& column1,
                                                     const Column& column2) noexcept {
        return {column0, column1, column2};
    }
    [[nodiscard]] static constexpr TMat3 fromRows(const TVec3<T>& row0, const TVec3<T>& row1,
                                                  const TVec3<T>& row2) noexcept {
        return {{row0.x, row1.x, row2.x}, {row0.y, row1.y, row2.y}, {row0.z, row1.z, row2.z}};
    }
    /// Scale along the three axes.
    [[nodiscard]] static constexpr TMat3 fromScale(const TVec3<T>& scale) noexcept {
        return {{scale.x, T(0), T(0)}, {T(0), scale.y, T(0)}, {T(0), T(0), scale.z}};
    }
    /// Rotation matrix of a unit quaternion.
    [[nodiscard]] static constexpr TMat3 fromQuat(const TQuat<T>& q) noexcept {
        if constexpr (std::is_same_v<T, f32>) {
            if (!std::is_constant_evaluated()) {
                return fromQuatLanes(q);
            }
        }
        const T x2 = q.x + q.x;
        const T y2 = q.y + q.y;
        const T z2 = q.z + q.z;
        const T xx = q.x * x2;
        const T xy = q.x * y2;
        const T xz = q.x * z2;
        const T yy = q.y * y2;
        const T yz = q.y * z2;
        const T zz = q.z * z2;
        const T wx = q.w * x2;
        const T wy = q.w * y2;
        const T wz = q.w * z2;
        return {{T(1) - (yy + zz), xy + wz, xz - wy},
                {xy - wz, T(1) - (xx + zz), yz + wx},
                {xz + wy, yz - wx, T(1) - (xx + yy)}};
    }
    /// fromQuat(f32) in SIMD lanes, with the same operations: the nine products in three vectors,
    /// the six sums and differences in two, the diagonal in one, then shuffled into the 36 bytes of
    /// the three columns.
    [[nodiscard]] static TMat3 fromQuatLanes(const TQuat<f32>& q) noexcept {
        using namespace simd;
        const Float4 v = load4(&q.x);
        const Float4 v2 = v + v;                                                  // x2 y2 z2 w2
        const Float4 squares = v * v2;                                            // xx yy zz
        const Float4 mixed = swizzle<0, 0, 1, 1>(v) * swizzle<1, 2, 2, 2>(v2);    // xy xz yz
        const Float4 turns = swizzle<3, 3, 3, 3>(v) * swizzle<2, 1, 0, 0>(v2);    // wz wy wx
        const Float4 sums = mixed + turns;                                        // xy+wz xz+wy yz+wx
        const Float4 differences = mixed - turns;                                 // xy-wz xz-wy yz-wx
        const Float4 diagonal = splat(1.0f) - (swizzle<1, 0, 0, 0>(squares) + swizzle<2, 2, 1, 1>(squares));
        // c0 = (d0, s0, D1), c1 = (D0, d1, s2), c2 = (s1, D2, d2), stored one after the other.
        const Float4 head = shuffle<0, 2, 1, 0>(shuffle<0, 0, 0, 0>(diagonal, sums), differences);
        const Float4 tail = shuffle<0, 2, 0, 2>(shuffle<1, 1, 2, 2>(diagonal, sums), shuffle<1, 1, 2, 2>(sums, differences));
        f32 lanes[12];
        store4(lanes, head);
        store4(lanes + 4, tail);
        lanes[8] = get<2>(diagonal);
        TMat3 result;
        std::memcpy(static_cast<void*>(&result), lanes, sizeof(TMat3));
        return result;
    }
    /// Rotation of `angle` radians about the unit vector `axis` (see Quat.h for the sign).
    [[nodiscard]] static constexpr TMat3 fromAxisAngle(const TVec3<T>& axis, T angle) noexcept {
        return fromQuat(TQuat<T>::fromAxisAngle(axis, angle));
    }
    /// Rotation about +X (forward): a positive angle takes +Y (right) toward +Z (up).
    [[nodiscard]] static constexpr TMat3 rotationX(T angle) noexcept {
        const SinCos<T> sc = sinCos(angle);
        return {{T(1), T(0), T(0)}, {T(0), sc.cos, sc.sin}, {T(0), -sc.sin, sc.cos}};
    }
    /// Rotation about +Y (right): a positive angle takes +Z (up) toward +X (forward).
    [[nodiscard]] static constexpr TMat3 rotationY(T angle) noexcept {
        const SinCos<T> sc = sinCos(angle);
        return {{sc.cos, T(0), -sc.sin}, {T(0), T(1), T(0)}, {sc.sin, T(0), sc.cos}};
    }
    /// Rotation about +Z (up): a positive angle takes +X (forward) toward +Y (right).
    [[nodiscard]] static constexpr TMat3 rotationZ(T angle) noexcept {
        const SinCos<T> sc = sinCos(angle);
        return {{sc.cos, sc.sin, T(0)}, {-sc.sin, sc.cos, T(0)}, {T(0), T(0), T(1)}};
    }

    /// Column `column`.
    [[nodiscard]] constexpr Column& operator[](usize column) noexcept {
        CY_ASSERT_MSG(column < 3, "Mat3 column out of range");
        return column == 0 ? c0 : (column == 1 ? c1 : c2);
    }
    [[nodiscard]] constexpr const Column& operator[](usize column) const noexcept {
        CY_ASSERT_MSG(column < 3, "Mat3 column out of range");
        return column == 0 ? c0 : (column == 1 ? c1 : c2);
    }
    [[nodiscard]] constexpr T& at(usize row, usize column) noexcept { return (*this)[column][row]; }
    [[nodiscard]] constexpr const T& at(usize row, usize column) const noexcept { return (*this)[column][row]; }
    [[nodiscard]] constexpr TVec3<T> row(usize index) const noexcept { return {c0[index], c1[index], c2[index]}; }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(c0, c1, c2); }

    friend constexpr bool operator==(const TMat3& a, const TMat3& b) noexcept {
        return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2;
    }

    constexpr TMat3& operator*=(const TMat3& other) noexcept { return *this = *this * other; }
};

static_assert(sizeof(TMat3<f32>) == 36 && alignof(TMat3<f32>) == 4 && sizeof(TMat3<f64>) == 72);
static_assert(std::is_trivially_copyable_v<TMat3<f32>> && std::is_standard_layout_v<TMat3<f32>>);

// ---------------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------------
/// (c0*v.x + c1*v.y) + c2*v.z
template <Real T> [[nodiscard]] constexpr TVec3<T> operator*(const TMat3<T>& m, const TVec3<T>& v) noexcept {
    return (m.c0 * v.x + m.c1 * v.y) + m.c2 * v.z;
}
/// Applies `b` first, then `a`.
template <Real T> [[nodiscard]] constexpr TMat3<T> operator*(const TMat3<T>& a, const TMat3<T>& b) noexcept {
    return {a * b.c0, a * b.c1, a * b.c2};
}
template <Real T> [[nodiscard]] constexpr TMat3<T> operator*(const TMat3<T>& m, T scalar) noexcept {
    return {m.c0 * scalar, m.c1 * scalar, m.c2 * scalar};
}
template <Real T> [[nodiscard]] constexpr TMat3<T> operator+(const TMat3<T>& a, const TMat3<T>& b) noexcept {
    return {a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2};
}
template <Real T> [[nodiscard]] constexpr TMat3<T> operator-(const TMat3<T>& a, const TMat3<T>& b) noexcept {
    return {a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2};
}

template <Real T> [[nodiscard]] constexpr TMat3<T> transpose(const TMat3<T>& m) noexcept {
    return {{m.c0.x, m.c1.x, m.c2.x}, {m.c0.y, m.c1.y, m.c2.y}, {m.c0.z, m.c1.z, m.c2.z}};
}
/// dot(c0, cross(c1, c2)): +1 for a rotation, the volume scale in general.
template <Real T> [[nodiscard]] constexpr T determinant(const TMat3<T>& m) noexcept {
    return dot(m.c0, cross(m.c1, m.c2));
}

/// Inverse by the adjugate. Requires a non-zero determinant (checked in debug builds); the result
/// holds infinities or NaN otherwise. For a rotation matrix use transpose(), which is exact.
template <Real T> [[nodiscard]] constexpr TMat3<T> inverse(const TMat3<T>& m) noexcept {
    // The rows of the inverse are the cross products of the columns, divided by the determinant.
    const TVec3<T> r0 = cross(m.c1, m.c2);
    const TVec3<T> r1 = cross(m.c2, m.c0);
    const TVec3<T> r2 = cross(m.c0, m.c1);
    const T det = dot(m.c0, r0);
    CY_ASSERT_MSG(det != T(0), "inverse: singular matrix");
    return TMat3<T>::fromRows(r0 / det, r1 / det, r2 / det);
}
/// inverse(m), or MathError::SingularMatrix when the determinant is zero or not finite.
template <Real T> [[nodiscard]] inline cysokl::Result<TMat3<T>> tryInverse(const TMat3<T>& m) noexcept {
    const T det = determinant(m);
    if (det == T(0) || !isFinite(det)) {
        return makeStatus(MathError::SingularMatrix, "Mat3 is singular");
    }
    return inverse(m);
}

// ---------------------------------------------------------------------------------------------------
// Rotations
// ---------------------------------------------------------------------------------------------------
/// Unit quaternion of a rotation matrix (orthonormal, determinant +1), with w >= 0 up to rounding
/// when the trace is positive. The largest of w, x, y, z is computed first (Shepperd's method),
/// so no branch divides by a small number.
template <Real T> [[nodiscard]] constexpr TQuat<T> toQuat(const TMat3<T>& m) noexcept {
    const T m00 = m.c0.x;
    const T m10 = m.c0.y;
    const T m20 = m.c0.z;
    const T m01 = m.c1.x;
    const T m11 = m.c1.y;
    const T m21 = m.c1.z;
    const T m02 = m.c2.x;
    const T m12 = m.c2.y;
    const T m22 = m.c2.z;
    const T trace = (m00 + m11) + m22;
    if (trace > T(0)) {
        const T s = sqrt(trace + T(1)) * T(2); // 4w
        return {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, T(0.25) * s};
    }
    if (m00 > m11 && m00 > m22) {
        const T s = sqrt(((T(1) + m00) - m11) - m22) * T(2); // 4x
        return {T(0.25) * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
    }
    if (m11 > m22) {
        const T s = sqrt(((T(1) + m11) - m00) - m22) * T(2); // 4y
        return {(m01 + m10) / s, T(0.25) * s, (m12 + m21) / s, (m02 - m20) / s};
    }
    const T s = sqrt(((T(1) + m22) - m00) - m11) * T(2); // 4z
    return {(m02 + m20) / s, (m12 + m21) / s, T(0.25) * s, (m10 - m01) / s};
}

/// True when the columns are unit length and mutually perpendicular, within `tolerance`.
template <Real T>
[[nodiscard]] constexpr bool isOrthonormal(const TMat3<T>& m, T tolerance = Constants<T>::unitTolerance) noexcept {
    return isNormalized(m.c0, tolerance) && isNormalized(m.c1, tolerance) && isNormalized(m.c2, tolerance) &&
           tolerance >= abs(dot(m.c0, m.c1)) && tolerance >= abs(dot(m.c0, m.c2)) && tolerance >= abs(dot(m.c1, m.c2));
}
/// isOrthonormal() with a positive determinant: a proper rotation (no mirror).
template <Real T>
[[nodiscard]] constexpr bool isRotation(const TMat3<T>& m, T tolerance = Constants<T>::unitTolerance) noexcept {
    return isOrthonormal(m, tolerance) && determinant(m) > T(0);
}
/// Nearest-in-spirit rotation matrix by Gram-Schmidt: keeps the direction of column 0, then the
/// plane of columns 0 and 1; column 2 is their cross product. Requires independent columns 0, 1.
template <Real T> [[nodiscard]] constexpr TMat3<T> orthonormalize(const TMat3<T>& m) noexcept {
    const TVec3<T> x = normalize(m.c0);
    const TVec3<T> y = normalize(m.c1 - x * dot(m.c1, x));
    return {x, y, cross(x, y)};
}

template <Real T> [[nodiscard]] constexpr bool isNaN(const TMat3<T>& m) noexcept {
    return isNaN(m.c0) || isNaN(m.c1) || isNaN(m.c2);
}
template <Real T> [[nodiscard]] constexpr bool isFinite(const TMat3<T>& m) noexcept {
    return isFinite(m.c0) && isFinite(m.c1) && isFinite(m.c2);
}
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TMat3<T>& a, const TMat3<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.c0, b.c0, absTolerance, relTolerance) && nearlyEqual(a.c1, b.c1, absTolerance, relTolerance) &&
           nearlyEqual(a.c2, b.c2, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Mat3, "CySkalyr.Mat3");
CY_STABLE_TYPE_NAME(cyskalyr::DMat3, "CySkalyr.DMat3");
