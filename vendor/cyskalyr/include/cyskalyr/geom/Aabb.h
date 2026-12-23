// CySkalyr - geom/Aabb.h
// Axis-aligned bounding box: Aabb (f32), DAabb (f64, world space).
//
//   Aabb box = Aabb::fromCenterExtents(center, Vec3{50.0f, 50.0f, 100.0f});
//   box.expand(point);                              // grow to include a point
//   Aabb world = transformed(localToWorld, box);    // bounds of the transformed box
//   if (overlaps(a, b)) { ... }
//
// - `lower` and `upper` are the corners with the smallest and largest coordinates. A box is a
//   CLOSED set: its faces belong to it, so two boxes sharing a face overlap and a box reduced to
//   a point is valid.
// - The default value is the EMPTY box (lower = +infinity, upper = -infinity): the neutral
//   element of expand() / merged(). An empty box contains nothing and overlaps nothing.
// - NaN coordinates are not supported.
// - Bounds are computed like any other value, rounded to nearest: after transformed(), toAabb() or
//   fromCenterExtents(), a point of the shape that lies on its border may be a few ulps out of the
//   box. Where that would lose an object (the boxes of a tree, a culling test), use
//   transformedBounds(), which contains every transformed point, or inflated().
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/RigidTransform.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TAabb {
    using Component = T;

    TVec3<T> lower{Constants<T>::infinity, Constants<T>::infinity, Constants<T>::infinity};
    TVec3<T> upper{-Constants<T>::infinity, -Constants<T>::infinity, -Constants<T>::infinity};

    /// The empty box.
    constexpr TAabb() noexcept = default;
    /// From its two extreme corners (lowerCorner <= upperCorner on every axis for a non-empty box).
    constexpr TAabb(const TVec3<T>& lowerCorner, const TVec3<T>& upperCorner) noexcept
        : lower(lowerCorner), upper(upperCorner) {}
    /// Precision conversion. Narrowing f64 -> f32 rounds to nearest and may shrink the box by half
    /// an ulp: use lwc/WorldCoords.h for a conservative conversion.
    template <Real U>
    constexpr explicit TAabb(const TAabb<U>& other) noexcept
        : lower(TVec3<T>(other.lower)), upper(TVec3<T>(other.upper)) {}

    [[nodiscard]] static constexpr TAabb empty() noexcept { return {}; }
    [[nodiscard]] static constexpr TAabb fromCenterExtents(const TVec3<T>& center,
                                                           const TVec3<T>& halfExtents) noexcept {
        return {center - halfExtents, center + halfExtents};
    }
    /// The box reduced to one point.
    [[nodiscard]] static constexpr TAabb fromPoint(const TVec3<T>& point) noexcept { return {point, point}; }
    /// Smallest box containing `count` points (the empty box for count == 0).
    [[nodiscard]] static constexpr TAabb fromPoints(const TVec3<T>* points, usize count) noexcept {
        TAabb box;
        for (usize i = 0; i < count; ++i) {
            box.expand(points[i]);
        }
        return box;
    }

    /// True when the box contains no point (lower > upper on some axis).
    [[nodiscard]] constexpr bool isEmpty() const noexcept {
        return lower.x > upper.x || lower.y > upper.y || lower.z > upper.z;
    }
    /// (lower + upper) / 2. Meaningless for an empty box.
    [[nodiscard]] constexpr TVec3<T> center() const noexcept { return (lower + upper) * T(0.5); }
    /// Half of the size along each axis.
    [[nodiscard]] constexpr TVec3<T> extents() const noexcept { return (upper - lower) * T(0.5); }
    /// upper - lower.
    [[nodiscard]] constexpr TVec3<T> size() const noexcept { return upper - lower; }
    /// Corner `index` (0..7): bit 0 selects upper.x, bit 1 upper.y, bit 2 upper.z.
    [[nodiscard]] constexpr TVec3<T> corner(usize index) const noexcept {
        CY_ASSERT_MSG(index < 8, "Aabb corner out of range");
        return {(index & 1u) != 0 ? upper.x : lower.x, (index & 2u) != 0 ? upper.y : lower.y,
                (index & 4u) != 0 ? upper.z : lower.z};
    }
    /// 0 for an empty box.
    [[nodiscard]] constexpr T volume() const noexcept {
        if (isEmpty()) {
            return T(0);
        }
        const TVec3<T> s = size();
        return (s.x * s.y) * s.z;
    }
    /// 0 for an empty box.
    [[nodiscard]] constexpr T surfaceArea() const noexcept {
        if (isEmpty()) {
            return T(0);
        }
        const TVec3<T> s = size();
        return T(2) * ((s.x * s.y + s.y * s.z) + s.z * s.x);
    }

    /// Grows the box to include `point`.
    constexpr TAabb& expand(const TVec3<T>& point) noexcept {
        lower = (cyskalyr::min)(lower, point);
        upper = (cyskalyr::max)(upper, point);
        return *this;
    }
    /// Grows the box to include `other` (an empty `other` changes nothing).
    constexpr TAabb& expand(const TAabb& other) noexcept {
        lower = (cyskalyr::min)(lower, other.lower);
        upper = (cyskalyr::max)(upper, other.upper);
        return *this;
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(lower, upper); }

    friend constexpr bool operator==(const TAabb& a, const TAabb& b) noexcept {
        return a.lower == b.lower && a.upper == b.upper;
    }
};

static_assert(sizeof(TAabb<f32>) == 24 && sizeof(TAabb<f64>) == 48 && std::is_trivially_copyable_v<TAabb<f32>>);

/// Smallest box containing both.
template <Real T> [[nodiscard]] constexpr TAabb<T> merged(const TAabb<T>& a, const TAabb<T>& b) noexcept {
    return {(min)(a.lower, b.lower), (max)(a.upper, b.upper)};
}
/// The common part of two boxes (empty when they do not overlap).
template <Real T> [[nodiscard]] constexpr TAabb<T> intersection(const TAabb<T>& a, const TAabb<T>& b) noexcept {
    return {(max)(a.lower, b.lower), (min)(a.upper, b.upper)};
}
/// The box grown by `margin` on every side (shrunk for a negative margin).
template <Real T> [[nodiscard]] constexpr TAabb<T> inflated(const TAabb<T>& box, T margin) noexcept {
    return {box.lower - TVec3<T>(margin), box.upper + TVec3<T>(margin)};
}
template <Real T> [[nodiscard]] constexpr TAabb<T> translated(const TAabb<T>& box, const TVec3<T>& offset) noexcept {
    return {box.lower + offset, box.upper + offset};
}

/// True when `point` is inside the box or on its boundary.
template <Real T> [[nodiscard]] constexpr bool contains(const TAabb<T>& box, const TVec3<T>& point) noexcept {
    return point.x >= box.lower.x && box.upper.x >= point.x && point.y >= box.lower.y && box.upper.y >= point.y &&
           point.z >= box.lower.z && box.upper.z >= point.z;
}
/// True when `inner` is entirely inside `outer` (an empty `inner` is inside anything non-empty).
template <Real T> [[nodiscard]] constexpr bool contains(const TAabb<T>& outer, const TAabb<T>& inner) noexcept {
    if (inner.isEmpty()) {
        return !outer.isEmpty();
    }
    return inner.lower.x >= outer.lower.x && outer.upper.x >= inner.upper.x && inner.lower.y >= outer.lower.y &&
           outer.upper.y >= inner.upper.y && inner.lower.z >= outer.lower.z && outer.upper.z >= inner.upper.z;
}
/// True when the two boxes share at least one point (touching boxes overlap).
template <Real T> [[nodiscard]] constexpr bool overlaps(const TAabb<T>& a, const TAabb<T>& b) noexcept {
    if constexpr (std::is_same_v<T, f32>) {
        if (!std::is_constant_evaluated()) {
            // The twelve comparisons below, three lanes at a time and without a branch: the answer
            // of a box tree is not predictable, and each wrong guess costs more than the test.
            using namespace simd;
            const Float4 aLower = load3(&a.lower.x);
            const Float4 aUpper = load3(&a.upper.x);
            const Float4 bLower = load3(&b.lower.x);
            const Float4 bUpper = load3(&b.upper.x);
            const Mask4 reached = cmpGe(aUpper, bLower) & cmpGe(bUpper, aLower);
            const Mask4 empty = cmpGt(aLower, aUpper) | cmpGt(bLower, bUpper);
            return allTrue3(reached & ~empty);
        }
    }
    return a.upper.x >= b.lower.x && b.upper.x >= a.lower.x && a.upper.y >= b.lower.y && b.upper.y >= a.lower.y &&
           a.upper.z >= b.lower.z && b.upper.z >= a.lower.z && !a.isEmpty() && !b.isEmpty();
}

/// True when `point` is in [lower, upper) on every axis: the lower faces belong to the box, the
/// upper ones do not. Boxes that tile space share their faces, and a point on a shared face then
/// belongs to exactly one of them (contains() would give it to both).
template <Real T>
[[nodiscard]] constexpr bool containsHalfOpen(const TAabb<T>& box, const TVec3<T>& point) noexcept {
    return point.x >= box.lower.x && box.upper.x > point.x && point.y >= box.lower.y && box.upper.y > point.y &&
           point.z >= box.lower.z && box.upper.z > point.z;
}
/// The strict form of overlaps(): true when a.upper > b.lower and b.upper > a.lower on every
/// axis. Boxes that only touch (a common face, edge or corner) do not overlap here: the test for
/// "these two zones of a partition claim the same volume".
template <Real T> [[nodiscard]] constexpr bool overlapsInterior(const TAabb<T>& a, const TAabb<T>& b) noexcept {
    if constexpr (std::is_same_v<T, f32>) {
        if (!std::is_constant_evaluated()) {
            using namespace simd; // as overlaps(), with strict comparisons
            const Float4 aLower = load3(&a.lower.x);
            const Float4 aUpper = load3(&a.upper.x);
            const Float4 bLower = load3(&b.lower.x);
            const Float4 bUpper = load3(&b.upper.x);
            const Mask4 crossed = cmpGt(aUpper, bLower) & cmpGt(bUpper, aLower);
            const Mask4 empty = cmpGt(aLower, aUpper) | cmpGt(bLower, bUpper);
            return allTrue3(crossed & ~empty);
        }
    }
    return a.upper.x > b.lower.x && b.upper.x > a.lower.x && a.upper.y > b.lower.y && b.upper.y > a.lower.y &&
           a.upper.z > b.lower.z && b.upper.z > a.lower.z && !a.isEmpty() && !b.isEmpty();
}
/// Squared distance between two non-empty boxes: 0 when they overlap or touch, otherwise the
/// squared length of the gap, (gx*gx + gy*gy) + gz*gz.
template <Real T> [[nodiscard]] constexpr T distanceSquared(const TAabb<T>& a, const TAabb<T>& b) noexcept {
    const T gapX = (max)(T(0), b.lower.x - a.upper.x, a.lower.x - b.upper.x);
    const T gapY = (max)(T(0), b.lower.y - a.upper.y, a.lower.y - b.upper.y);
    const T gapZ = (max)(T(0), b.lower.z - a.upper.z, a.lower.z - b.upper.z);
    return (gapX * gapX + gapY * gapY) + gapZ * gapZ;
}
/// How deep `point` is inside the box: its distance to the nearest face, positive inside, zero on
/// a face. Outside it is negative: minus the largest overshoot along an axis (not the Euclidean
/// distance, which is distanceSquared). A margin compared with it gives a hysteresis: leave a zone
/// only when depthInside falls below -margin.
template <Real T> [[nodiscard]] constexpr T depthInside(const TAabb<T>& box, const TVec3<T>& point) noexcept {
    const T depthX = (min)(point.x - box.lower.x, box.upper.x - point.x);
    const T depthY = (min)(point.y - box.lower.y, box.upper.y - point.y);
    const T depthZ = (min)(point.z - box.lower.z, box.upper.z - point.z);
    return (min)(depthX, depthY, depthZ);
}

/// The point of the box nearest to `point` (`point` itself when it is inside).
template <Real T> [[nodiscard]] constexpr TVec3<T> closestPoint(const TAabb<T>& box, const TVec3<T>& point) noexcept {
    return (min)((max)(point, box.lower), box.upper);
}
/// Squared distance from `point` to the box (0 inside).
template <Real T> [[nodiscard]] constexpr T distanceSquared(const TAabb<T>& box, const TVec3<T>& point) noexcept {
    return distanceSquared(closestPoint(box, point), point);
}

namespace detail {

/// Bounds of a box under the linear map with columns c0, c1, c2 and the translation t (Arvo):
/// the transformed centre, and extents through the absolute value of the matrix.
/// Always inlined: called out of line, the box comes back through memory, written float by float
/// and read back two floats at a time by a caller that widens it to f64. On ARM64 that read waits
/// for the writes (measured on such a caller: 36 ns out of line, 27 inlined).
template <Real T>
[[nodiscard]] CY_FORCEINLINE constexpr TAabb<T> transformAabb(const TVec3<T>& c0, const TVec3<T>& c1, const TVec3<T>& c2,
                                               const TVec3<T>& t, const TAabb<T>& box) noexcept {
    if (box.isEmpty()) {
        return box;
    }
    const TVec3<T> center = box.center();
    const TVec3<T> extents = box.extents();
    const TVec3<T> newCenter = ((c0 * center.x + c1 * center.y) + c2 * center.z) + t;
    const TVec3<T> newExtents = (abs(c0) * extents.x + abs(c1) * extents.y) + abs(c2) * extents.z;
    return {newCenter - newExtents, newCenter + newExtents};
}

} // namespace detail

/// Axis-aligned bounds of the box transformed by an affine matrix (tight for a box, rounded to
/// nearest: see transformedBounds() below for bounds that contain every transformed point).
template <Real T> [[nodiscard]] constexpr TAabb<T> transformed(const TMat3x4<T>& m, const TAabb<T>& box) noexcept {
    return detail::transformAabb(m.column(0), m.column(1), m.column(2), m.translation(), box);
}
/// Same for an affine Mat4 (the last row is ignored).
template <Real T> [[nodiscard]] constexpr TAabb<T> transformed(const TMat4<T>& m, const TAabb<T>& box) noexcept {
    return detail::transformAabb(m.c0.xyz(), m.c1.xyz(), m.c2.xyz(), m.translation(), box);
}
/// Same for a Transform (scale, rotation, translation).
template <Real T> [[nodiscard]] constexpr TAabb<T> transformed(const TTransform<T>& t, const TAabb<T>& box) noexcept {
    const TMat3<T> r = TMat3<T>::fromQuat(t.rotation);
    return detail::transformAabb(r.c0 * t.scale.x, r.c1 * t.scale.y, r.c2 * t.scale.z, t.translation, box);
}
/// Same for a rigid transform (rotation, translation). For a world pose, see
/// lwc/WorldRigidTransform.h: its bounds are in f64 and contain every transformed point.
template <Real T>
[[nodiscard]] constexpr TAabb<T> transformed(const TRigidTransform<T>& t, const TAabb<T>& box) noexcept {
    const TMat3<T> r = TMat3<T>::fromQuat(t.rotation);
    return detail::transformAabb(r.c0, r.c1, r.c2, t.translation, box);
}

namespace detail {

/// transformAabb grown by the rounding of the box and of the points: 8 epsilons of the reach of the
/// turned box (summed over the axes: a rotation computed from the quaternion mixes them) and 2 of
/// the distance to the origin along each axis.
template <Real T>
[[nodiscard]] constexpr TAabb<T> transformAabbOutward(const TVec3<T>& c0, const TVec3<T>& c1, const TVec3<T>& c2,
                                                      const TVec3<T>& t, const TAabb<T>& box) noexcept {
    if (box.isEmpty()) {
        return box;
    }
    const TVec3<T> center = box.center();
    const TVec3<T> extents = box.extents();
    const TVec3<T> farthest = (max)(abs(box.lower), abs(box.upper));
    const TVec3<T> reach = (abs(c0) * farthest.x + abs(c1) * farthest.y) + abs(c2) * farthest.z;
    const T turned = (reach.x + reach.y) + reach.z;
    const TVec3<T> padding = TVec3<T>(T(8) * Constants<T>::epsilon * turned) +
                             (abs(t) + TVec3<T>(turned)) * (T(2) * Constants<T>::epsilon);
    const TVec3<T> newCenter = ((c0 * center.x + c1 * center.y) + c2 * center.z) + t;
    const TVec3<T> newExtents = ((abs(c0) * extents.x + abs(c1) * extents.y) + abs(c2) * extents.z) + padding;
    return {newCenter - newExtents, newCenter + newExtents};
}

} // namespace detail

/// Bounds that CONTAIN transformPoint(m, p) for every point p of the box, as contains() tells: the
/// box of transformed(), grown by the rounding of both (in f32, 0.0004 cm for a box of 2 m near the
/// origin and 0.02 cm when it is 1 km away). For the boxes of a tree or a culling test, which must not
/// lose an object that only just touches. An empty box stays empty.
template <Real T>
[[nodiscard]] constexpr TAabb<T> transformedBounds(const TMat3x4<T>& m, const TAabb<T>& box) noexcept {
    return detail::transformAabbOutward(m.column(0), m.column(1), m.column(2), m.translation(), box);
}
/// Same for an affine Mat4 (the last row is ignored).
template <Real T>
[[nodiscard]] constexpr TAabb<T> transformedBounds(const TMat4<T>& m, const TAabb<T>& box) noexcept {
    return detail::transformAabbOutward(m.c0.xyz(), m.c1.xyz(), m.c2.xyz(), m.translation(), box);
}
/// Same for a Transform, whether the points are moved by it or by its matrix.
template <Real T>
[[nodiscard]] constexpr TAabb<T> transformedBounds(const TTransform<T>& t, const TAabb<T>& box) noexcept {
    const TMat3<T> r = TMat3<T>::fromQuat(t.rotation);
    return detail::transformAabbOutward(r.c0 * t.scale.x, r.c1 * t.scale.y, r.c2 * t.scale.z, t.translation, box);
}
/// Same for a rigid transform. For a world pose, transformed(WorldRigidTransform, Aabb) does it.
template <Real T>
[[nodiscard]] constexpr TAabb<T> transformedBounds(const TRigidTransform<T>& t, const TAabb<T>& box) noexcept {
    const TMat3<T> r = TMat3<T>::fromQuat(t.rotation);
    return detail::transformAabbOutward(r.c0, r.c1, r.c2, t.translation, box);
}

template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TAabb<T>& a, const TAabb<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.lower, b.lower, absTolerance, relTolerance) &&
           nearlyEqual(a.upper, b.upper, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Aabb, "CySkalyr.Aabb");
CY_STABLE_TYPE_NAME(cyskalyr::DAabb, "CySkalyr.DAabb");
