// CySkalyr - geom/Sphere.h
// Sphere: Sphere (f32), DSphere (f64, world space).
//
//   Sphere bounds = Sphere::fromAabb(box);
//   Sphere both = merged(a, b);                     // smallest sphere containing two spheres
//   if (overlaps(a, b)) { ... }
//
// A sphere is a CLOSED ball: its surface belongs to it (touching spheres overlap; a radius of 0 is
// a point). The radius is never negative.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TSphere {
    using Component = T;

    TVec3<T> center{};
    T radius{};

    /// The point at the origin.
    constexpr TSphere() noexcept = default;
    constexpr TSphere(const TVec3<T>& centerPoint, T radiusValue) noexcept : center(centerPoint), radius(radiusValue) {}
    /// Precision conversion. Narrowing f64 -> f32 rounds to nearest: use lwc/WorldCoords.h for a
    /// conservative conversion.
    template <Real U>
    constexpr explicit TSphere(const TSphere<U>& other) noexcept
        : center(TVec3<T>(other.center)), radius(static_cast<T>(other.radius)) {}

    /// The sphere through the corners of a non-empty box: contains() is true for every point of it.
    [[nodiscard]] static constexpr TSphere fromAabb(const TAabb<T>& box) noexcept {
        TSphere sphere{box.center(), length(box.extents())};
        // Rounding may leave a corner a few ulps outside: see fromPoints.
        const TVec3<T> corner = (max)(box.upper - sphere.center, sphere.center - box.lower);
        const T farthestSquared = lengthSquared(corner);
        if (farthestSquared > sphere.radius * sphere.radius) {
            sphere.radius = sqrt(farthestSquared);
            if (farthestSquared > sphere.radius * sphere.radius) {
                sphere.radius = nextUp(sphere.radius); // sqrt rounded down
            }
        }
        return sphere;
    }
    /// A sphere containing `count` points (Ritter's algorithm: within about 5 % of the smallest).
    [[nodiscard]] static constexpr TSphere fromPoints(const TVec3<T>* points, usize count) noexcept {
        if (count == 0) {
            return {};
        }
        // The point farthest from points[0], then the point farthest from that one.
        usize first = 0;
        for (usize i = 1; i < count; ++i) {
            if (distanceSquared(points[0], points[i]) > distanceSquared(points[0], points[first])) {
                first = i;
            }
        }
        usize second = first;
        for (usize i = 0; i < count; ++i) {
            if (distanceSquared(points[first], points[i]) > distanceSquared(points[first], points[second])) {
                second = i;
            }
        }
        TSphere sphere{(points[first] + points[second]) * T(0.5), distance(points[first], points[second]) * T(0.5)};
        // Grow to include every point left outside.
        for (usize i = 0; i < count; ++i) {
            const T d = distance(sphere.center, points[i]);
            if (d > sphere.radius) {
                const T newRadius = (sphere.radius + d) * T(0.5);
                sphere.center = sphere.center + (points[i] - sphere.center) * ((newRadius - sphere.radius) / d);
                sphere.radius = newRadius;
            }
        }
        // Rounding may leave a point a few ulps outside: make contains() true for every point,
        // with the very comparison contains() uses (radius^2 >= squared distance).
        T farthestSquared = T(0);
        for (usize i = 0; i < count; ++i) {
            farthestSquared = (max)(farthestSquared, distanceSquared(sphere.center, points[i]));
        }
        sphere.radius = (max)(sphere.radius, sqrt(farthestSquared));
        if (farthestSquared > sphere.radius * sphere.radius) {
            sphere.radius = nextUp(sphere.radius); // sqrt rounded down
        }
        return sphere;
    }

    /// The axis-aligned box around the sphere.
    [[nodiscard]] constexpr TAabb<T> toAabb() const noexcept {
        return TAabb<T>::fromCenterExtents(center, TVec3<T>(radius));
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(center, radius); }

    friend constexpr bool operator==(const TSphere& a, const TSphere& b) noexcept {
        return a.center == b.center && a.radius == b.radius;
    }
};

static_assert(sizeof(TSphere<f32>) == 16 && sizeof(TSphere<f64>) == 32 && std::is_trivially_copyable_v<TSphere<f32>>);

/// True when `point` is inside the sphere or on its surface.
template <Real T> [[nodiscard]] constexpr bool contains(const TSphere<T>& sphere, const TVec3<T>& point) noexcept {
    return sphere.radius * sphere.radius >= distanceSquared(sphere.center, point);
}
/// True when `inner` is entirely inside `outer`.
template <Real T> [[nodiscard]] constexpr bool contains(const TSphere<T>& outer, const TSphere<T>& inner) noexcept {
    const T slack = outer.radius - inner.radius;
    return slack >= T(0) && slack * slack >= distanceSquared(outer.center, inner.center);
}
/// True when the two spheres share at least one point.
template <Real T> [[nodiscard]] constexpr bool overlaps(const TSphere<T>& a, const TSphere<T>& b) noexcept {
    const T reach = a.radius + b.radius;
    return reach * reach >= distanceSquared(a.center, b.center);
}
/// True when the sphere and the box share at least one point.
template <Real T> [[nodiscard]] constexpr bool overlaps(const TSphere<T>& sphere, const TAabb<T>& box) noexcept {
    return !box.isEmpty() && sphere.radius * sphere.radius >= distanceSquared(box, sphere.center);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TAabb<T>& box, const TSphere<T>& sphere) noexcept {
    return overlaps(sphere, box);
}

/// The smallest sphere containing both.
template <Real T> [[nodiscard]] constexpr TSphere<T> merged(const TSphere<T>& a, const TSphere<T>& b) noexcept {
    if (contains(a, b)) {
        return a;
    }
    if (contains(b, a)) {
        return b;
    }
    const T d = distance(a.center, b.center);
    const T radius = ((d + a.radius) + b.radius) * T(0.5);
    // The centre is on the line of centres, at (radius - a.radius) from a's centre.
    return {a.center + (b.center - a.center) * ((radius - a.radius) / d), radius};
}

/// The point of the ball nearest to `point` (`point` itself when it is inside).
template <Real T>
[[nodiscard]] constexpr TVec3<T> closestPoint(const TSphere<T>& sphere, const TVec3<T>& point) noexcept {
    const TVec3<T> offset = point - sphere.center;
    const T squared = lengthSquared(offset);
    if (sphere.radius * sphere.radius >= squared) {
        return point;
    }
    return sphere.center + offset * (sphere.radius / sqrt(squared));
}

/// The sphere moved by a transform; the radius is multiplied by the largest scale component, so
/// the result contains the transformed sphere (it is exact for a uniform scale).
template <Real T>
[[nodiscard]] constexpr TSphere<T> transformed(const TTransform<T>& t, const TSphere<T>& sphere) noexcept {
    return {transformPoint(t, sphere.center), sphere.radius * maxComponent(abs(t.scale))};
}
/// The sphere moved by a rigid transform: the centre moves, the radius is unchanged.
template <Real T>
[[nodiscard]] constexpr TSphere<T> transformed(const TRigidTransform<T>& t, const TSphere<T>& sphere) noexcept {
    return {transformPoint(t, sphere.center), sphere.radius};
}

template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TSphere<T>& a, const TSphere<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.center, b.center, absTolerance, relTolerance) &&
           nearlyEqual(a.radius, b.radius, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Sphere, "CySkalyr.Sphere");
CY_STABLE_TYPE_NAME(cyskalyr::DSphere, "CySkalyr.DSphere");
