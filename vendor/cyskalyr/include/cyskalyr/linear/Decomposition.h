// CySkalyr - linear/Decomposition.h
// From a matrix back to translation, rotation and scale.
//
//   const Decomposition d = decompose(importedMatrix);         // Mat3x4, affine Mat4 or Mat3
//   Transform local = d.transform;                             // T * R * S
//   if (d.shear > 1.0e-3f) { /* the matrix was not a pure T * R * S: `local` is the closest one */ }
//
//   cysokl::Result<Transform> strict = tryDecompose(importedMatrix);   // fails on shear or NaN
//
// What comes back, for a matrix M = T * R * S (linear/Transform.h):
// - translation: the last column of M;
// - scale: the lengths of the three columns of its linear part;
// - rotation: the unit quaternion of those columns once normalised.
// decompose(t.toMat3x4()).transform.toMat3x4() gives back the matrix of `t` up to rounding. The
// Transform itself may differ from `t` where several transforms have the same matrix: a mirror is
// always reported as a NEGATIVE SCALE ON X (scale (1, -1, 1) comes back as (-1, 1, 1) with another
// rotation), and two negative scales come back as a rotation of half a turn.
//
// A matrix with shear (a rotated child under a non-uniformly scaled parent, see Transform.h) has no
// exact Transform. decompose() then keeps the direction of the X axis, then the XY plane, as
// orthonormalize() does, and reports how far the axes were from perpendicular in `shear`.
//
// decompose() is a total function: any finite matrix gives a finite Transform with a unit
// rotation, including a zero scale on one, two or three axes (the lost axes are rebuilt from the
// remaining ones). Matrix magnitudes must stay within the square root of the floating-point range.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Errors.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/types/Status.h"

namespace cyskalyr {

/// Result of decompose().
template <Real T> struct TDecomposition {
    TTransform<T> transform{}; ///< the T * R * S transform of the matrix (the closest one if it has shear)
    T shear{};                 ///< largest |cosine| between two axes of the matrix: 0 without shear
    bool mirrored = false;     ///< negative determinant: transform.scale.x is negative
};

using Decomposition = TDecomposition<f32>;
using DDecomposition = TDecomposition<f64>;

namespace detail {

/// v / len, or zero for a zero vector.
template <Real T> [[nodiscard]] constexpr TVec3<T> unitOrZero(const TVec3<T>& v, T len) noexcept {
    return len > T(0) ? v / len : TVec3<T>::zero();
}

template <Real T>
[[nodiscard]] constexpr TDecomposition<T> decomposeColumns(TVec3<T> c0, const TVec3<T>& c1, const TVec3<T>& c2,
                                                           const TVec3<T>& translation) noexcept {
    const T length0 = length(c0);
    const T length1 = length(c1);
    const T length2 = length(c2);
    TVec3<T> u0 = unitOrZero(c0, length0);
    const TVec3<T> u1 = unitOrZero(c1, length1);
    const TVec3<T> u2 = unitOrZero(c2, length2);
    // A mirror cannot be a rotation: it goes into the sign of the X scale. Looked for on the unit
    // axes: the determinant of the matrix is a product of three lengths, which may leave the range.
    const bool mirrored = T(0) > dot(u0, cross(u1, u2));
    if (mirrored) {
        u0 = -u0;
    }
    const T shear = (max)((max)(abs(dot(u0, u1)), abs(dot(u0, u2))), abs(dot(u1, u2)));

    // Below this sine, two unit vectors are treated as parallel.
    const T parallel = T(64) * Constants<T>::epsilon;
    const T parallelSquared = parallel * parallel;

    // X axis: the first column, or what the others leave when its scale is zero.
    TVec3<T> x = u0;
    if (!(length0 > T(0))) {
        const TVec3<T> normal = cross(u1, u2);
        if (lengthSquared(normal) > parallelSquared) {
            x = normalize(normal);
        } else if (length1 > T(0)) {
            x = normalize(anyPerpendicular(u1));
        } else if (length2 > T(0)) {
            x = normalize(anyPerpendicular(u2));
        } else {
            x = TVec3<T>{T(1), T(0), T(0)};
        }
    }
    // Y axis: the second column made perpendicular to X, else rebuilt from the third one.
    TVec3<T> y = u1 - x * dot(u1, x);
    if (lengthSquared(y) > parallelSquared) {
        y = normalize(y);
    } else {
        const TVec3<T> z = u2 - x * dot(u2, x);
        y = lengthSquared(z) > parallelSquared ? cross(normalize(z), x) : normalize(anyPerpendicular(x));
    }
    const TMat3<T> axes{x, y, cross(x, y)};
    return {TTransform<T>{translation, normalize(toQuat(axes)), {mirrored ? -length0 : length0, length1, length2}},
            shear, mirrored};
}

} // namespace detail

/// Translation, rotation and scale of an affine matrix (see the file header).
template <Real T> [[nodiscard]] constexpr TDecomposition<T> decompose(const TMat3x4<T>& m) noexcept {
    return detail::decomposeColumns(m.column(0), m.column(1), m.column(2), m.translation());
}
/// Same for an affine Mat4 (last row (0, 0, 0, 1), checked in debug builds).
template <Real T> [[nodiscard]] constexpr TDecomposition<T> decompose(const TMat4<T>& m) noexcept {
    CY_ASSERT_MSG(m.isAffine(), "decompose: the Mat4 is not affine");
    return detail::decomposeColumns(m.c0.xyz(), m.c1.xyz(), m.c2.xyz(), m.c3.xyz());
}
/// Rotation and scale of a 3x3 matrix (the translation of the result is zero).
template <Real T> [[nodiscard]] constexpr TDecomposition<T> decompose(const TMat3<T>& m) noexcept {
    return detail::decomposeColumns(m.c0, m.c1, m.c2, TVec3<T>::zero());
}

/// decompose(m).transform when `m` really is a translation-rotation-scale matrix. Fails with
/// MathError::NonFiniteInput when `m` holds NaN or infinity, and with MathError::DegenerateInput
/// when two of its axes are further from perpendicular than `shearTolerance` (a cosine).
template <Real T>
[[nodiscard]] inline cysokl::Result<TTransform<T>> tryDecompose(const TMat3x4<T>& m,
                                                                T shearTolerance = Constants<T>::unitTolerance) noexcept {
    if (!isFinite(m)) {
        return makeStatus(MathError::NonFiniteInput, "decompose: the matrix is not finite");
    }
    const TDecomposition<T> result = decompose(m);
    if (!(shearTolerance >= result.shear)) {
        return makeStatus(MathError::DegenerateInput, "decompose: the matrix has shear");
    }
    return result.transform;
}
/// Same for a Mat4; also fails with MathError::DegenerateInput when the matrix is not affine.
template <Real T>
[[nodiscard]] inline cysokl::Result<TTransform<T>> tryDecompose(const TMat4<T>& m,
                                                                T shearTolerance = Constants<T>::unitTolerance) noexcept {
    if (!isFinite(m)) {
        return makeStatus(MathError::NonFiniteInput, "decompose: the matrix is not finite");
    }
    if (!m.isAffine()) {
        return makeStatus(MathError::DegenerateInput, "decompose: the matrix is not affine");
    }
    return tryDecompose(TMat3x4<T>(m), shearTolerance);
}

} // namespace cyskalyr
