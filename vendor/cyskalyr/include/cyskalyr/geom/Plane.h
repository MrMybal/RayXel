// CySkalyr - geom/Plane.h
// Plane: Plane (f32), DPlane (f64).
//
//   Plane ground = Plane::fromPointNormal(Vec3::zero(), Vec3::up());
//   f32 height = signedDistance(ground, point);      // > 0 above, < 0 below
//   Plane face = Plane::fromPoints(a, b, c);         // faces the viewer who sees a, b, c clockwise
//
// The plane is the set of points p with dot(normal, p) + d == 0. `normal` is a unit vector and
// points to the POSITIVE side: signedDistance() is positive there. The default is the ground
// plane z = 0 facing up.
//
// Winding: fromPoints(a, b, c) uses cross(b - a, c - a). In Cyngine's left-handed frame the normal
// points toward the viewer who sees a, b, c in CLOCKWISE order (the front-face convention of
// Direct3D). The same rule gives the normal of a Triangle.
//
// Evaluation order (shared with the frustum-culling kernels):
//     signedDistance(plane, p) = ((n.x*p.x + n.y*p.y) + n.z*p.z) + d
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TPlane {
    using Component = T;

    TVec3<T> normal{T(0), T(0), T(1)};
    T d{};

    /// The plane z = 0, facing up.
    constexpr TPlane() noexcept = default;
    /// From a unit normal and the offset d (dot(normal, p) + d == 0 on the plane).
    constexpr TPlane(const TVec3<T>& unitNormal, T offset) noexcept : normal(unitNormal), d(offset) {}
    template <Real U>
    constexpr explicit TPlane(const TPlane<U>& other) noexcept
        : normal(TVec3<T>(other.normal)), d(static_cast<T>(other.d)) {}

    /// The plane through `point` with the unit normal `unitNormal`.
    [[nodiscard]] static constexpr TPlane fromPointNormal(const TVec3<T>& point, const TVec3<T>& unitNormal) noexcept {
        return {unitNormal, -dot(unitNormal, point)};
    }
    /// The plane through three points that are not aligned (see the winding rule above).
    [[nodiscard]] static constexpr TPlane fromPoints(const TVec3<T>& a, const TVec3<T>& b, const TVec3<T>& c) noexcept {
        return fromPointNormal(a, normalize(cross(b - a, c - a)));
    }
    /// From the coefficients (a, b, c, d) of a x + b y + c z + d = 0, with any non-zero (a, b, c):
    /// the four are divided by the length of (a, b, c).
    [[nodiscard]] static constexpr TPlane fromCoefficients(const TVec4<T>& coefficients) noexcept {
        const T l = length(coefficients.xyz());
        CY_ASSERT_MSG(l > T(0), "Plane: the normal must not be zero");
        return {coefficients.xyz() / l, coefficients.w / l};
    }

    /// (normal, d) as one vector, the layout the batch kernels read.
    [[nodiscard]] constexpr TVec4<T> coefficients() const noexcept { return {normal, d}; }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(normal, d); }

    friend constexpr bool operator==(const TPlane& a, const TPlane& b) noexcept {
        return a.normal == b.normal && a.d == b.d;
    }
};

static_assert(sizeof(TPlane<f32>) == 16 && sizeof(TPlane<f64>) == 32 && std::is_trivially_copyable_v<TPlane<f32>>);

/// Distance from `point` to the plane, positive on the side the normal points to.
template <Real T> [[nodiscard]] constexpr T signedDistance(const TPlane<T>& plane, const TVec3<T>& point) noexcept {
    return dot(plane.normal, point) + plane.d;
}
/// The orthogonal projection of `point` onto the plane.
template <Real T>
[[nodiscard]] constexpr TVec3<T> closestPoint(const TPlane<T>& plane, const TVec3<T>& point) noexcept {
    return point - plane.normal * signedDistance(plane, point);
}
/// The same plane facing the other way.
template <Real T> [[nodiscard]] constexpr TPlane<T> flipped(const TPlane<T>& plane) noexcept {
    return {-plane.normal, -plane.d};
}
/// The plane moved by a RIGID transform (rotation and translation, no scale).
template <Real T>
[[nodiscard]] constexpr TPlane<T> transformedRigid(const TMat3x4<T>& rigid, const TPlane<T>& plane) noexcept {
    const TVec3<T> n = transformVector(rigid, plane.normal);
    return {n, plane.d - dot(n, rigid.translation())};
}
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TPlane<T>& a, const TPlane<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.normal, b.normal, absTolerance, relTolerance) &&
           nearlyEqual(a.d, b.d, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Plane, "CySkalyr.Plane");
CY_STABLE_TYPE_NAME(cyskalyr::DPlane, "CySkalyr.DPlane");
