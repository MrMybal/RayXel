// CySkalyr - linear/Mat4.h
// 4x4 matrix: Mat4 (f32), DMat4 (f64). General transforms and projections.
//
//   Mat4 world = Mat4::fromTRS(position, rotation, scale);
//   Vec3 p = transformPoint(world, localPoint);          // column vectors: p' = M * (p, 1)
//   Mat4 clipFromLocal = projection * view * world;      // the rightmost matrix applies first
//
// Conventions (docs/Conventions.md):
// - Column vectors, stored by columns: m[c] is column c, m.at(row, col) one element. The
//   translation is the fourth column (floats 12, 13, 14 in memory): the same memory layout as
//   row-vector, row-major libraries (Unreal, DirectXMath).
// - M * N applies N first, then M.
// - The default value is the identity.
// - Mat4 (f32) is 64 bytes aligned on 16 and goes through simd/Float4.h at run time; constant
//   expressions evaluate the same operations in the same order:
//     (M * v)        = (c0*v.x + c1*v.y) + (c2*v.z + c3*v.w)
//     transformPoint = (c0*p.x + c1*p.y) + (c2*p.z + c3)        (w = 1; the last row is ignored)
//     transformVector= (c0*v.x + c1*v.y) + c2*v.z               (w = 0)
//     (M * N)[c]     = M * N[c]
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
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"
#include "cyskalyr/simd/Float4.h"
#include "cyskalyr/simd/ScalarFma.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/Status.h"
#include "cysokl/types/TypeId.h"

#include <concepts>
#include <type_traits>

namespace cyskalyr {

template <Real T> struct TMat4 {
    using Component = T;
    using Column = TVec4<T>;

    Column c0{T(1), T(0), T(0), T(0)};
    Column c1{T(0), T(1), T(0), T(0)};
    Column c2{T(0), T(0), T(1), T(0)};
    Column c3{T(0), T(0), T(0), T(1)};

    /// The identity.
    constexpr TMat4() noexcept = default;
    /// From four columns.
    constexpr TMat4(const Column& column0, const Column& column1, const Column& column2, const Column& column3) noexcept
        : c0(column0), c1(column1), c2(column2), c3(column3) {}
    /// Precision conversion (f32 <-> f64).
    template <Real U>
    constexpr explicit TMat4(const TMat4<U>& other) noexcept
        : c0(Column(other.c0)), c1(Column(other.c1)), c2(Column(other.c2)), c3(Column(other.c3)) {}

    [[nodiscard]] static constexpr TMat4 identity() noexcept { return {}; }
    [[nodiscard]] static constexpr TMat4 zero() noexcept {
        return {Column::zero(), Column::zero(), Column::zero(), Column::zero()};
    }
    [[nodiscard]] static constexpr TMat4 fromColumns(const Column& column0, const Column& column1,
                                                     const Column& column2, const Column& column3) noexcept {
        return {column0, column1, column2, column3};
    }
    [[nodiscard]] static constexpr TMat4 fromRows(const TVec4<T>& row0, const TVec4<T>& row1, const TVec4<T>& row2,
                                                  const TVec4<T>& row3) noexcept {
        return {{row0.x, row1.x, row2.x, row3.x},
                {row0.y, row1.y, row2.y, row3.y},
                {row0.z, row1.z, row2.z, row3.z},
                {row0.w, row1.w, row2.w, row3.w}};
    }
    /// Linear part `linear`, translation `translation`, last row (0, 0, 0, 1).
    [[nodiscard]] static constexpr TMat4 fromMat3(const TMat3<T>& linear,
                                                  const TVec3<T>& translation = TVec3<T>::zero()) noexcept {
        return {{linear.c0, T(0)}, {linear.c1, T(0)}, {linear.c2, T(0)}, {translation, T(1)}};
    }
    [[nodiscard]] static constexpr TMat4 fromTranslation(const TVec3<T>& translation) noexcept {
        return {Column::unitX(), Column::unitY(), Column::unitZ(), {translation, T(1)}};
    }
    [[nodiscard]] static constexpr TMat4 fromScale(const TVec3<T>& scale) noexcept {
        return {{scale.x, T(0), T(0), T(0)}, {T(0), scale.y, T(0), T(0)}, {T(0), T(0), scale.z, T(0)}, Column::unitW()};
    }
    /// Rotation of a unit quaternion.
    [[nodiscard]] static constexpr TMat4 fromQuat(const TQuat<T>& rotation) noexcept {
        return fromMat3(TMat3<T>::fromQuat(rotation));
    }
    /// Translation * Rotation * Scale: scales first, then rotates, then translates.
    [[nodiscard]] static constexpr TMat4 fromTRS(const TVec3<T>& translation, const TQuat<T>& rotation,
                                                 const TVec3<T>& scale) noexcept {
        const TMat3<T> r = TMat3<T>::fromQuat(rotation);
        return {{r.c0 * scale.x, T(0)}, {r.c1 * scale.y, T(0)}, {r.c2 * scale.z, T(0)}, {translation, T(1)}};
    }

    /// Column `column`.
    [[nodiscard]] constexpr Column& operator[](usize column) noexcept {
        CY_ASSERT_MSG(column < 4, "Mat4 column out of range");
        return column == 0 ? c0 : (column == 1 ? c1 : (column == 2 ? c2 : c3));
    }
    [[nodiscard]] constexpr const Column& operator[](usize column) const noexcept {
        CY_ASSERT_MSG(column < 4, "Mat4 column out of range");
        return column == 0 ? c0 : (column == 1 ? c1 : (column == 2 ? c2 : c3));
    }
    [[nodiscard]] constexpr T& at(usize row, usize column) noexcept { return (*this)[column][row]; }
    [[nodiscard]] constexpr const T& at(usize row, usize column) const noexcept { return (*this)[column][row]; }
    [[nodiscard]] constexpr TVec4<T> row(usize index) const noexcept {
        return {c0[index], c1[index], c2[index], c3[index]};
    }

    /// The translation (fourth column).
    [[nodiscard]] constexpr TVec3<T> translation() const noexcept { return c3.xyz(); }
    /// The upper-left 3x3 block (rotation, scale, shear).
    [[nodiscard]] constexpr TMat3<T> linear() const noexcept { return {c0.xyz(), c1.xyz(), c2.xyz()}; }
    /// True when the last row is exactly (0, 0, 0, 1): the matrix maps points to points without a
    /// perspective divide.
    [[nodiscard]] constexpr bool isAffine() const noexcept {
        return c0.w == T(0) && c1.w == T(0) && c2.w == T(0) && c3.w == T(1);
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(c0, c1, c2, c3); }

    friend constexpr bool operator==(const TMat4& a, const TMat4& b) noexcept {
        return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2 && a.c3 == b.c3;
    }

    constexpr TMat4& operator*=(const TMat4& other) noexcept { return *this = *this * other; }
};

static_assert(sizeof(TMat4<f32>) == 64 && alignof(TMat4<f32>) == 16 && sizeof(TMat4<f64>) == 128 &&
              alignof(TMat4<f64>) == 8);
static_assert(std::is_trivially_copyable_v<TMat4<f32>> && std::is_standard_layout_v<TMat4<f32>>);

namespace detail {

/// (c0*x + c1*y) + (c2*z + c3*w) with the columns in registers.
[[nodiscard]] CY_FORCEINLINE simd::Float4 combineColumns(const TMat4<f32>& m, simd::Float4 x, simd::Float4 y,
                                                         simd::Float4 z, simd::Float4 w) noexcept {
    return (toFloat4(m.c0) * x + toFloat4(m.c1) * y) + (toFloat4(m.c2) * z + toFloat4(m.c3) * w);
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------------------------------
/// (c0*v.x + c1*v.y) + (c2*v.z + c3*v.w)
template <Real T> [[nodiscard]] constexpr TVec4<T> operator*(const TMat4<T>& m, const TVec4<T>& v) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::toVec4(
                detail::combineColumns(m, simd::splat(v.x), simd::splat(v.y), simd::splat(v.z), simd::splat(v.w)));
        }
    }
    return (m.c0 * v.x + m.c1 * v.y) + (m.c2 * v.z + m.c3 * v.w);
}
/// Applies `b` first, then `a`.
template <Real T> [[nodiscard]] constexpr TMat4<T> operator*(const TMat4<T>& a, const TMat4<T>& b) noexcept {
    return {a * b.c0, a * b.c1, a * b.c2, a * b.c3};
}
template <Real T> [[nodiscard]] constexpr TMat4<T> operator*(const TMat4<T>& m, T scalar) noexcept {
    return {m.c0 * scalar, m.c1 * scalar, m.c2 * scalar, m.c3 * scalar};
}
template <Real T> [[nodiscard]] constexpr TMat4<T> operator+(const TMat4<T>& a, const TMat4<T>& b) noexcept {
    return {a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3};
}
template <Real T> [[nodiscard]] constexpr TMat4<T> operator-(const TMat4<T>& a, const TMat4<T>& b) noexcept {
    return {a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3};
}

/// The point p (w = 1) transformed by an affine matrix: (c0*p.x + c1*p.y) + (c2*p.z + c3). The
/// last row of `m` is ignored; use projectPoint() for projective matrices.
template <Real T> [[nodiscard]] constexpr TVec3<T> transformPoint(const TMat4<T>& m, const TVec3<T>& p) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            using namespace simd;
            const Float4 r = (detail::toFloat4(m.c0) * splat(p.x) + detail::toFloat4(m.c1) * splat(p.y)) +
                             (detail::toFloat4(m.c2) * splat(p.z) + detail::toFloat4(m.c3));
            TVec3<f32> result;
            store3(&result.x, r);
            return result;
        }
    }
    return (m.c0.xyz() * p.x + m.c1.xyz() * p.y) + (m.c2.xyz() * p.z + m.c3.xyz());
}
/// The direction v (w = 0) transformed by the linear part: (c0*v.x + c1*v.y) + c2*v.z. Not
/// normalised; for normals under non-uniform scale use the inverse transpose.
template <Real T> [[nodiscard]] constexpr TVec3<T> transformVector(const TMat4<T>& m, const TVec3<T>& v) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            using namespace simd;
            const Float4 r = (detail::toFloat4(m.c0) * splat(v.x) + detail::toFloat4(m.c1) * splat(v.y)) +
                             detail::toFloat4(m.c2) * splat(v.z);
            TVec3<f32> result;
            store3(&result.x, r);
            return result;
        }
    }
    return (m.c0.xyz() * v.x + m.c1.xyz() * v.y) + m.c2.xyz() * v.z;
}
/// The point p through a projective matrix, with the perspective divide: (M * (p, 1)).xyz / w.
template <Real T> [[nodiscard]] constexpr TVec3<T> projectPoint(const TMat4<T>& m, const TVec3<T>& p) noexcept {
    const TVec4<T> clip = m * TVec4<T>{p, T(1)};
    return clip.xyz() / clip.w;
}

template <Real T> [[nodiscard]] constexpr TMat4<T> transpose(const TMat4<T>& m) noexcept {
    return TMat4<T>::fromRows(m.c0, m.c1, m.c2, m.c3);
}

namespace detail {

/// The twelve 2x2 minors shared by the determinant and the inverse (rows 0-1 and rows 2-3).
template <Real T> struct Mat4Minors {
    T s0, s1, s2, s3, s4, s5; ///< from rows 0 and 1
    T k0, k1, k2, k3, k4, k5; ///< from rows 2 and 3
};

template <Real T> [[nodiscard]] constexpr Mat4Minors<T> minorsOf(const TMat4<T>& m) noexcept {
    // a_rc = element at row r, column c.
    const T a00 = m.c0.x, a10 = m.c0.y, a20 = m.c0.z, a30 = m.c0.w;
    const T a01 = m.c1.x, a11 = m.c1.y, a21 = m.c1.z, a31 = m.c1.w;
    const T a02 = m.c2.x, a12 = m.c2.y, a22 = m.c2.z, a32 = m.c2.w;
    const T a03 = m.c3.x, a13 = m.c3.y, a23 = m.c3.z, a33 = m.c3.w;
    return {a00 * a11 - a10 * a01, a00 * a12 - a10 * a02, a00 * a13 - a10 * a03, a01 * a12 - a11 * a02,
            a01 * a13 - a11 * a03, a02 * a13 - a12 * a03, a20 * a31 - a30 * a21, a20 * a32 - a30 * a22,
            a20 * a33 - a30 * a23, a21 * a32 - a31 * a22, a21 * a33 - a31 * a23, a22 * a33 - a32 * a23};
}

template <Real T> [[nodiscard]] constexpr T determinantOf(const Mat4Minors<T>& n) noexcept {
    return ((n.s0 * n.k5 - n.s1 * n.k4) + (n.s2 * n.k3 + n.s3 * n.k2)) + (n.s5 * n.k0 - n.s4 * n.k1);
}

/// Minors a_r,i * a_s,j - a_s,i * a_r,j of two rows r and s, for the four column pairs (I, J);
/// one rounding fewer with `Fast` where the target fuses (simd/ScalarFma.h).
template <int I0, int I1, int I2, int I3, int J0, int J1, int J2, int J3, bool Fast = false>
[[nodiscard]] CY_FORCEINLINE simd::Float4 minorLanes(simd::Float4 r, simd::Float4 s) noexcept {
    using namespace simd;
    if constexpr (Fast) {
        return hardware::negMulAdd(swizzle<I0, I1, I2, I3>(s), swizzle<J0, J1, J2, J3>(r),
                                   swizzle<I0, I1, I2, I3>(r) * swizzle<J0, J1, J2, J3>(s));
    } else {
        return swizzle<I0, I1, I2, I3>(r) * swizzle<J0, J1, J2, J3>(s) -
               swizzle<I0, I1, I2, I3>(s) * swizzle<J0, J1, J2, J3>(r);
    }
}

/// One column of the adjugate, the three products of inverse() per element: (row[1201] * m1 -
/// row[2010] * m2) + row[3332] * m3 (the first two swizzles exchanged when `Swapped`), the last
/// product subtracted where `sign` holds -0. `Fast`: the same terms by fused multiply-adds where
/// the target has them.
template <bool Swapped, bool Fast = false>
[[nodiscard]] CY_FORCEINLINE simd::Float4 adjugateColumn(simd::Float4 row, simd::Float4 m1, simd::Float4 m2,
                                                         simd::Float4 m3, simd::Float4 sign) noexcept {
    using namespace simd;
    const Float4 a = swizzle<1, 2, 0, 1>(row);
    const Float4 b = swizzle<2, 0, 1, 0>(row);
    const Float4 first = Swapped ? b : a;
    const Float4 second = Swapped ? a : b;
    if constexpr (Fast) {
        return hardware::mulAdd(bitXor(swizzle<3, 3, 3, 2>(row), sign), m3,
                                hardware::negMulAdd(second, m2, first * m1));
    } else {
        return (first * m1 - second * m2) + bitXor(swizzle<3, 3, 3, 2>(row) * m3, sign);
    }
}

/// inverse(Mat4) on the 128-bit layer: every element is the same expression as in the scalar code,
/// evaluated four at a time (x - y and x + (-y) are the same IEEE operation), and the sixteen
/// divisions by the determinant are four divisions of four lanes. Fast: one division (1 / det)
/// and sixteen multiplications instead (fast::inverse).
template <bool Fast = false> [[nodiscard]] CY_FORCEINLINE TMat4<f32> inverseLanes(const TMat4<f32>& m) noexcept {
    using namespace simd;
    const Float4 c0 = toFloat4(m.c0), c1 = toFloat4(m.c1), c2 = toFloat4(m.c2), c3 = toFloat4(m.c3);
    const Float4 t0 = shuffle<0, 1, 0, 1>(c0, c1), t1 = shuffle<2, 3, 2, 3>(c0, c1);
    const Float4 t2 = shuffle<0, 1, 0, 1>(c2, c3), t3 = shuffle<2, 3, 2, 3>(c2, c3);
    const Float4 r0 = shuffle<0, 2, 0, 2>(t0, t2); // (a00, a01, a02, a03)
    const Float4 r1 = shuffle<1, 3, 1, 3>(t0, t2);
    const Float4 r2 = shuffle<0, 2, 0, 2>(t1, t3);
    const Float4 r3 = shuffle<1, 3, 1, 3>(t1, t3);
    // The minors of Mat4Minors, in the orders the adjugate reads them.
    const Float4 k1 = minorLanes<2, 0, 1, 0, 3, 3, 3, 2, Fast>(r2, r3); // (k5, k2, k4, k1)
    const Float4 k2 = minorLanes<1, 2, 0, 1, 3, 3, 3, 2, Fast>(r2, r3); // (k4, k5, k2, k3)
    const Float4 k3 = minorLanes<1, 0, 0, 0, 2, 2, 1, 1, Fast>(r2, r3); // (k3, k1, k0, k0)
    const Float4 s1 = minorLanes<2, 0, 1, 0, 3, 3, 3, 2, Fast>(r0, r1); // (s5, s2, s4, s1)
    const Float4 s2 = minorLanes<1, 2, 0, 1, 3, 3, 3, 2, Fast>(r0, r1); // (s4, s5, s2, s3)
    const Float4 s3 = minorLanes<1, 0, 0, 0, 2, 2, 1, 1, Fast>(r0, r1); // (s3, s1, s0, s0)
    // determinantOf: lanes 0, 2, 3 hold (s0*k5 - s1*k4, s2*k3 + s3*k2, s5*k0 - s4*k1).
    Float4 terms;
    if constexpr (Fast) {
        terms =
            hardware::mulAdd(bitXor(shuffle<1, 1, 3, 0>(s3, s2), set(-0.0f, 0.0f, 0.0f, -0.0f)),
                             shuffle<0, 0, 1, 3>(k2, k1), shuffle<2, 2, 1, 0>(s3, s1) * shuffle<0, 0, 0, 2>(k1, k3));
    } else {
        terms = shuffle<2, 2, 1, 0>(s3, s1) * shuffle<0, 0, 0, 2>(k1, k3) +
                bitXor(shuffle<1, 1, 3, 0>(s3, s2) * shuffle<0, 0, 1, 3>(k2, k1), set(-0.0f, 0.0f, 0.0f, -0.0f));
    }
    const Float4 d = (swizzle<0, 0, 0, 0>(terms) + swizzle<2, 2, 2, 2>(terms)) + swizzle<3, 3, 3, 3>(terms);
    CY_ASSERT_MSG(getX(d) != 0.0f, "inverse: singular matrix");
    const Float4 plusMinus = set(0.0f, -0.0f, 0.0f, -0.0f);
    const Float4 minusPlus = set(-0.0f, 0.0f, -0.0f, 0.0f);
    if constexpr (Fast) {
        const Float4 scale = splat(1.0f) / d;
        return {toVec4(adjugateColumn<false, true>(r1, k1, k2, k3, plusMinus) * scale),
                toVec4(adjugateColumn<true, true>(r0, k2, k1, k3, minusPlus) * scale),
                toVec4(adjugateColumn<false, true>(r3, s1, s2, s3, plusMinus) * scale),
                toVec4(adjugateColumn<true, true>(r2, s2, s1, s3, minusPlus) * scale)};
    } else {
        return {toVec4(adjugateColumn<false>(r1, k1, k2, k3, plusMinus) / d),
                toVec4(adjugateColumn<true>(r0, k2, k1, k3, minusPlus) / d),
                toVec4(adjugateColumn<false>(r3, s1, s2, s3, plusMinus) / d),
                toVec4(adjugateColumn<true>(r2, s2, s1, s3, minusPlus) / d)};
    }
}

} // namespace detail

/// Determinant, by 2x2 minors of the row pairs (0, 1) and (2, 3).
template <Real T> [[nodiscard]] constexpr T determinant(const TMat4<T>& m) noexcept {
    return detail::determinantOf(detail::minorsOf(m));
}

/// General inverse (adjugate divided by the determinant). Requires a non-zero determinant
/// (checked in debug builds); the result holds infinities or NaN otherwise.
template <Real T> [[nodiscard]] constexpr TMat4<T> inverse(const TMat4<T>& m) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return detail::inverseLanes<false>(m);
        }
    }
    const T a00 = m.c0.x, a10 = m.c0.y, a20 = m.c0.z, a30 = m.c0.w;
    const T a01 = m.c1.x, a11 = m.c1.y, a21 = m.c1.z, a31 = m.c1.w;
    const T a02 = m.c2.x, a12 = m.c2.y, a22 = m.c2.z, a32 = m.c2.w;
    const T a03 = m.c3.x, a13 = m.c3.y, a23 = m.c3.z, a33 = m.c3.w;
    const detail::Mat4Minors<T> n = detail::minorsOf(m);
    const T det = detail::determinantOf(n);
    CY_ASSERT_MSG(det != T(0), "inverse: singular matrix");
    // b_rc = element of the adjugate at row r, column c.
    const T b00 = (a11 * n.k5 - a12 * n.k4) + a13 * n.k3;
    const T b01 = (a02 * n.k4 - a01 * n.k5) - a03 * n.k3;
    const T b02 = (a31 * n.s5 - a32 * n.s4) + a33 * n.s3;
    const T b03 = (a22 * n.s4 - a21 * n.s5) - a23 * n.s3;
    const T b10 = (a12 * n.k2 - a10 * n.k5) - a13 * n.k1;
    const T b11 = (a00 * n.k5 - a02 * n.k2) + a03 * n.k1;
    const T b12 = (a32 * n.s2 - a30 * n.s5) - a33 * n.s1;
    const T b13 = (a20 * n.s5 - a22 * n.s2) + a23 * n.s1;
    const T b20 = (a10 * n.k4 - a11 * n.k2) + a13 * n.k0;
    const T b21 = (a01 * n.k2 - a00 * n.k4) - a03 * n.k0;
    const T b22 = (a30 * n.s4 - a31 * n.s2) + a33 * n.s0;
    const T b23 = (a21 * n.s2 - a20 * n.s4) - a23 * n.s0;
    const T b30 = (a11 * n.k1 - a10 * n.k3) - a12 * n.k0;
    const T b31 = (a00 * n.k3 - a01 * n.k1) + a02 * n.k0;
    const T b32 = (a31 * n.s1 - a30 * n.s3) - a32 * n.s0;
    const T b33 = (a20 * n.s3 - a21 * n.s1) + a22 * n.s0;
    return {{b00 / det, b10 / det, b20 / det, b30 / det},
            {b01 / det, b11 / det, b21 / det, b31 / det},
            {b02 / det, b12 / det, b22 / det, b32 / det},
            {b03 / det, b13 / det, b23 / det, b33 / det}};
}
/// inverse(m), or MathError::SingularMatrix when the determinant is zero or not finite.
template <Real T> [[nodiscard]] inline cysokl::Result<TMat4<T>> tryInverse(const TMat4<T>& m) noexcept {
    const T det = determinant(m);
    if (det == T(0) || !isFinite(det)) {
        return makeStatus(MathError::SingularMatrix, "Mat4 is singular");
    }
    return inverse(m);
}
/// Inverse of an affine matrix (last row (0, 0, 0, 1), which is assumed, not read): the inverse
/// of the 3x3 linear part and the matching translation. Cheaper and more accurate than inverse().
template <Real T> [[nodiscard]] constexpr TMat4<T> inverseAffine(const TMat4<T>& m) noexcept {
    const TMat3<T> inverseLinear = inverse(m.linear());
    return TMat4<T>::fromMat3(inverseLinear, -(inverseLinear * m.translation()));
}

template <Real T> [[nodiscard]] constexpr bool isNaN(const TMat4<T>& m) noexcept {
    return isNaN(m.c0) || isNaN(m.c1) || isNaN(m.c2) || isNaN(m.c3);
}
template <Real T> [[nodiscard]] constexpr bool isFinite(const TMat4<T>& m) noexcept {
    return isFinite(m.c0) && isFinite(m.c1) && isFinite(m.c2) && isFinite(m.c3);
}
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TMat4<T>& a, const TMat4<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.c0, b.c0, absTolerance, relTolerance) && nearlyEqual(a.c1, b.c1, absTolerance, relTolerance) &&
           nearlyEqual(a.c2, b.c2, absTolerance, relTolerance) && nearlyEqual(a.c3, b.c3, absTolerance, relTolerance);
}

namespace fast {

/// m * v with fused multiply-adds where the target has them (simd/ScalarFma.h): the
/// cyskalyr::fast contract (core/FastMath.h), an accuracy rather than bits. Each component within
/// 6 x 2^-24 (|c0 v.x| + |c1 v.y| + |c2 v.z| + |c3 v.w|) of m * v (3.9 measured). f64 and constant
/// evaluation take operator*.
template <Real T> [[nodiscard]] constexpr TVec4<T> multiply(const TMat4<T>& m, const TVec4<T>& v) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            using namespace simd;
            using cyskalyr::detail::toFloat4;
            Float4 r = toFloat4(m.c0) * splat(v.x);
            r = hardware::mulAdd(toFloat4(m.c1), splat(v.y), r);
            r = hardware::mulAdd(toFloat4(m.c2), splat(v.z), r);
            r = hardware::mulAdd(toFloat4(m.c3), splat(v.w), r);
            return cyskalyr::detail::toVec4(r);
        }
    }
    return m * v;
}

/// inverse(m) with fused multiply-adds where the target has them (simd/ScalarFma.h), and one
/// division (1 / det) and sixteen multiplications instead of sixteen divisions: the cyskalyr::fast
/// contract (core/FastMath.h), an accuracy rather than bits. Error at most 8 x 2^-24 k(m)
/// max|inverse(m)|, k the condition number in the infinity norm (2.7 measured on a million
/// matrices, 4.3 for inverse(m) itself); where the target does not fuse, each element within 2
/// units in the last place of inverse(m). f64 and constant evaluation take cyskalyr::inverse.
template <Real T> [[nodiscard]] constexpr TMat4<T> inverse(const TMat4<T>& m) noexcept {
    if constexpr (std::same_as<T, f32>) {
        if (!std::is_constant_evaluated()) {
            return cyskalyr::detail::inverseLanes<true>(m);
        }
    }
    return cyskalyr::inverse(m);
}

} // namespace fast

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Mat4, "CySkalyr.Mat4");
CY_STABLE_TYPE_NAME(cyskalyr::DMat4, "CySkalyr.DMat4");
