// CySkalyr - linear/Mat3x4.h
// Affine transform as a 3x4 matrix: Mat3x4 (f32, 48 bytes), DMat3x4 (f64, 96 bytes).
//
//   Mat3x4 world = Mat3x4::fromTRS(position, rotation, scale);
//   Vec3 p = transformPoint(world, localPoint);
//   Mat3x4 worldOfChild = world * childLocal;           // applies childLocal first
//
// It is the top three rows of the equivalent Mat4 (the fourth row, always (0, 0, 0, 1), is not
// stored): 25 % smaller, and exactly the layout GPU instance buffers, skinning palettes and
// VkTransformMatrixKHR expect.
//
// Storage: three ROWS of four components (r0, r1, r2), each (m_i0, m_i1, m_i2, translation_i).
// The mathematical convention is unchanged: column vectors, M * N applies N first; at(row, col)
// addresses the same element as in the Mat4.
//
// Results are identical to those of the equivalent Mat4 (same operations in the same order):
//     transformPoint_i  = (m_i0*p.x + m_i1*p.y) + (m_i2*p.z + t_i)
//     transformVector_i = (m_i0*v.x + m_i1*v.y) + m_i2*v.z
//     (A * B)_ij        = (a_i0*b_0j + a_i1*b_1j) + a_i2*b_2j                (j < 3)
//     (A * B)_i3        = (a_i0*b_03 + a_i1*b_13) + (a_i2*b_23 + a_i3)
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Errors.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/Status.h"
#include "cysokl/types/TypeId.h"

#include <concepts>
#include <type_traits>

namespace cyskalyr {

template <Real T> struct TMat3x4 {
    using Component = T;
    using Row = TVec4<T>;

    Row r0{T(1), T(0), T(0), T(0)};
    Row r1{T(0), T(1), T(0), T(0)};
    Row r2{T(0), T(0), T(1), T(0)};

    /// The identity.
    constexpr TMat3x4() noexcept = default;
    /// From three rows (m_i0, m_i1, m_i2, translation_i).
    constexpr TMat3x4(const Row& row0, const Row& row1, const Row& row2) noexcept : r0(row0), r1(row1), r2(row2) {}
    /// The top three rows of `m`; its last row is dropped (it must be (0, 0, 0, 1) for the result
    /// to be the same transform: checked in debug builds).
    constexpr explicit TMat3x4(const TMat4<T>& m) noexcept : r0(m.row(0)), r1(m.row(1)), r2(m.row(2)) {
        CY_ASSERT_MSG(m.isAffine(), "Mat3x4: the Mat4 is not affine");
    }
    /// Precision conversion (f32 <-> f64).
    template <Real U>
    constexpr explicit TMat3x4(const TMat3x4<U>& other) noexcept
        : r0(Row(other.r0)), r1(Row(other.r1)), r2(Row(other.r2)) {}

    [[nodiscard]] static constexpr TMat3x4 identity() noexcept { return {}; }
    [[nodiscard]] static constexpr TMat3x4 fromRows(const Row& row0, const Row& row1, const Row& row2) noexcept {
        return {row0, row1, row2};
    }
    /// From the three columns of the linear part and the translation.
    [[nodiscard]] static constexpr TMat3x4 fromColumns(const TVec3<T>& column0, const TVec3<T>& column1,
                                                       const TVec3<T>& column2, const TVec3<T>& translation) noexcept {
        return {{column0.x, column1.x, column2.x, translation.x},
                {column0.y, column1.y, column2.y, translation.y},
                {column0.z, column1.z, column2.z, translation.z}};
    }
    [[nodiscard]] static constexpr TMat3x4 fromMat3(const TMat3<T>& linear,
                                                    const TVec3<T>& translation = TVec3<T>::zero()) noexcept {
        return fromColumns(linear.c0, linear.c1, linear.c2, translation);
    }
    [[nodiscard]] static constexpr TMat3x4 fromTranslation(const TVec3<T>& translation) noexcept {
        return fromMat3(TMat3<T>::identity(), translation);
    }
    [[nodiscard]] static constexpr TMat3x4 fromScale(const TVec3<T>& scale) noexcept {
        return fromMat3(TMat3<T>::fromScale(scale));
    }
    [[nodiscard]] static constexpr TMat3x4 fromQuat(const TQuat<T>& rotation) noexcept {
        return fromMat3(TMat3<T>::fromQuat(rotation));
    }
    /// Translation * Rotation * Scale: scales first, then rotates, then translates.
    [[nodiscard]] static constexpr TMat3x4 fromTRS(const TVec3<T>& translation, const TQuat<T>& rotation,
                                                   const TVec3<T>& scale) noexcept {
        const TMat3<T> r = TMat3<T>::fromQuat(rotation);
        return fromColumns(r.c0 * scale.x, r.c1 * scale.y, r.c2 * scale.z, translation);
    }

    /// Row `index`: (m_i0, m_i1, m_i2, translation_i).
    [[nodiscard]] constexpr Row& row(usize index) noexcept {
        CY_ASSERT_MSG(index < 3, "Mat3x4 row out of range");
        return index == 0 ? r0 : (index == 1 ? r1 : r2);
    }
    [[nodiscard]] constexpr const Row& row(usize index) const noexcept {
        CY_ASSERT_MSG(index < 3, "Mat3x4 row out of range");
        return index == 0 ? r0 : (index == 1 ? r1 : r2);
    }
    [[nodiscard]] constexpr T& at(usize rowIndex, usize column) noexcept { return row(rowIndex)[column]; }
    [[nodiscard]] constexpr const T& at(usize rowIndex, usize column) const noexcept { return row(rowIndex)[column]; }
    /// Column `index` of the 3x4 matrix (index 3 is the translation).
    [[nodiscard]] constexpr TVec3<T> column(usize index) const noexcept { return {r0[index], r1[index], r2[index]}; }

    [[nodiscard]] constexpr TVec3<T> translation() const noexcept { return {r0.w, r1.w, r2.w}; }
    /// The 3x3 linear part (rotation, scale, shear).
    [[nodiscard]] constexpr TMat3<T> linear() const noexcept { return {column(0), column(1), column(2)}; }
    /// The equivalent 4x4 matrix, with the last row (0, 0, 0, 1).
    [[nodiscard]] constexpr TMat4<T> toMat4() const noexcept { return TMat4<T>::fromRows(r0, r1, r2, Row::unitW()); }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(r0, r1, r2); }

    friend constexpr bool operator==(const TMat3x4& a, const TMat3x4& b) noexcept {
        return a.r0 == b.r0 && a.r1 == b.r1 && a.r2 == b.r2;
    }

    constexpr TMat3x4& operator*=(const TMat3x4& other) noexcept { return *this = *this * other; }
};

static_assert(sizeof(TMat3x4<f32>) == 48 && alignof(TMat3x4<f32>) == 16 && sizeof(TMat3x4<f64>) == 96);
static_assert(std::is_trivially_copyable_v<TMat3x4<f32>> && std::is_standard_layout_v<TMat3x4<f32>>);

namespace detail {

template <Real T> [[nodiscard]] constexpr T affineRowPoint(const TVec4<T>& row, const TVec3<T>& p) noexcept {
    return (row.x * p.x + row.y * p.y) + (row.z * p.z + row.w);
}
template <Real T> [[nodiscard]] constexpr T affineRowVector(const TVec4<T>& row, const TVec3<T>& v) noexcept {
    return (row.x * v.x + row.y * v.y) + row.z * v.z;
}
/// Row i of A * B: lanes 0..2 are (a0*b0 + a1*b1) + a2*b2, lane 3 adds the translation of A.
template <Real T>
[[nodiscard]] constexpr TVec4<T> affineRowProduct(const TVec4<T>& a, const TVec4<T>& b0, const TVec4<T>& b1,
                                                  const TVec4<T>& b2) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            using namespace simd;
            const Float4 head = splat(a.x) * toFloat4(b0) + splat(a.y) * toFloat4(b1);
            const Float4 third = splat(a.z) * toFloat4(b2);
            // The translation a.w joins lane 3 only: the other lanes must stay `third` exactly
            // (adding +0 would turn a -0 into +0).
            // (t0, t1, t2, t3 + a.w): shuffle<2,2,3,3> gives (t2, t2, sum3, sum3), then lanes 0 and 2 of it.
            const Float4 tail = shuffle<0, 1, 0, 2>(third, shuffle<2, 2, 3, 3>(third, third + splat(a.w)));
            return toVec4(head + tail);
        }
    }
    return {(a.x * b0.x + a.y * b1.x) + a.z * b2.x, (a.x * b0.y + a.y * b1.y) + a.z * b2.y,
            (a.x * b0.z + a.y * b1.z) + a.z * b2.z, (a.x * b0.w + a.y * b1.w) + (a.z * b2.w + a.w)};
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------------
/// The point p transformed (rotation / scale, then translation).
template <Real T> [[nodiscard]] constexpr TVec3<T> transformPoint(const TMat3x4<T>& m, const TVec3<T>& p) noexcept {
    return {detail::affineRowPoint(m.r0, p), detail::affineRowPoint(m.r1, p), detail::affineRowPoint(m.r2, p)};
}
/// The direction v transformed by the linear part only (no translation). Not normalised.
template <Real T> [[nodiscard]] constexpr TVec3<T> transformVector(const TMat3x4<T>& m, const TVec3<T>& v) noexcept {
    return {detail::affineRowVector(m.r0, v), detail::affineRowVector(m.r1, v), detail::affineRowVector(m.r2, v)};
}
/// Composition: applies `b` first, then `a`.
template <Real T> [[nodiscard]] constexpr TMat3x4<T> operator*(const TMat3x4<T>& a, const TMat3x4<T>& b) noexcept {
    return {detail::affineRowProduct(a.r0, b.r0, b.r1, b.r2), detail::affineRowProduct(a.r1, b.r0, b.r1, b.r2),
            detail::affineRowProduct(a.r2, b.r0, b.r1, b.r2)};
}

/// Inverse of the affine transform: the inverse of the linear part and the matching translation.
/// Requires an invertible linear part (checked in debug builds).
template <Real T> [[nodiscard]] constexpr TMat3x4<T> inverse(const TMat3x4<T>& m) noexcept {
    const TMat3<T> inverseLinear = inverse(m.linear());
    return TMat3x4<T>::fromMat3(inverseLinear, -(inverseLinear * m.translation()));
}
/// inverse(m), or MathError::SingularMatrix when the linear part has a zero or non-finite determinant.
template <Real T> [[nodiscard]] inline cysokl::Result<TMat3x4<T>> tryInverse(const TMat3x4<T>& m) noexcept {
    const T det = determinant(m.linear());
    if (det == T(0) || !isFinite(det)) {
        return makeStatus(MathError::SingularMatrix, "Mat3x4 is singular");
    }
    return inverse(m);
}
/// Inverse of a rigid transform (rotation + translation, no scale): transpose of the rotation.
/// Exact up to the rounding of the translation; wrong if the linear part is not orthonormal.
template <Real T> [[nodiscard]] constexpr TMat3x4<T> inverseRigid(const TMat3x4<T>& m) noexcept {
    const TMat3<T> inverseRotation = transpose(m.linear());
    return TMat3x4<T>::fromMat3(inverseRotation, -(inverseRotation * m.translation()));
}

template <Real T> [[nodiscard]] constexpr bool isNaN(const TMat3x4<T>& m) noexcept {
    return isNaN(m.r0) || isNaN(m.r1) || isNaN(m.r2);
}
template <Real T> [[nodiscard]] constexpr bool isFinite(const TMat3x4<T>& m) noexcept {
    return isFinite(m.r0) && isFinite(m.r1) && isFinite(m.r2);
}
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TMat3x4<T>& a, const TMat3x4<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.r0, b.r0, absTolerance, relTolerance) && nearlyEqual(a.r1, b.r1, absTolerance, relTolerance) &&
           nearlyEqual(a.r2, b.r2, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Mat3x4, "CySkalyr.Mat3x4");
CY_STABLE_TYPE_NAME(cyskalyr::DMat3x4, "CySkalyr.DMat3x4");
