// CySkalyr - geom/Intersections.h
// Ray casts and plane classification.
//
//   if (const RayHit hit = intersect(ray, ground)) { Vec3 p = ray.pointAt(hit.distance); }
//   const RayInterval span = intersect(ray, box);            // where the ray is inside the box
//   const TriangleHit hit = intersect(ray, triangle);        // distance + barycentric coordinates
//   const RaySlabs slabs = raySlabs(ray);                    // once per ray, then for every node:
//   if (const RayInterval span = intersect(slabs, nodeBounds, nearestSoFar)) { ... }
//
// Every distance is measured along the ray from its origin, in world units, and is >= 0: a ray
// does not see what is behind its origin. Shapes are closed sets (a ray grazing a face hits).
//
// Round shapes and distance: whether a ray meets a sphere or a capsule is decided on the distance
// between the line and the centre (or the axis), never on the difference of two squared distances
// to the origin of the ray, which f32 cannot hold beyond a few tens of metres. In f32 a target
// 1 km away is hit or missed as in f64, to a few tenths of a millimetre on its radius.
//
// The boolean overlap tests between shapes live with the shapes (overlaps() in Aabb.h, Sphere.h,
// Obb.h, Triangle.h, Frustum.h).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Obb.h"
#include "cyskalyr/geom/Plane.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/geom/Triangle.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"

#include <type_traits>

namespace cyskalyr {

/// Result of a ray cast against a surface.
template <Real T> struct TRayHit {
    bool hit = false;
    T distance{}; ///< along the ray, >= 0; meaningful only when `hit`

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return hit; }
};

/// Result of a ray cast against a convex volume: the part of the ray inside it.
template <Real T> struct TRayInterval {
    bool hit = false;
    T entry{}; ///< where the ray enters, 0 when the origin is inside
    T exit{};  ///< where the ray leaves (>= entry); +infinity is possible for unbounded volumes

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return hit; }
};

/// Result of a ray cast against a triangle.
template <Real T> struct TTriangleHit {
    bool hit = false;
    T distance{};
    T u{};                  ///< barycentric weight of vertex b
    T v{};                  ///< barycentric weight of vertex c (vertex a weighs 1 - u - v)
    bool frontFace = false; ///< the ray hit the side the normal points to

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return hit; }
};

using RayHit = TRayHit<f32>;
using RayInterval = TRayInterval<f32>;
using TriangleHit = TTriangleHit<f32>;
using DRayHit = TRayHit<f64>;
using DRayInterval = TRayInterval<f64>;
using DTriangleHit = TTriangleHit<f64>;

/// Which side of a plane a shape is on.
enum class PlaneSide : u8 {
    Back = 0,         ///< entirely on the negative side
    Intersecting = 1, ///< crosses or touches the plane
    Front = 2,        ///< entirely on the positive side (the side of the normal)
};

// ---------------------------------------------------------------------------------------------------
// Ray casts
// ---------------------------------------------------------------------------------------------------
/// The point where the ray crosses the plane, from either side. No hit when the ray is parallel
/// to the plane (even if it lies in it) or points away from it.
template <Real T> [[nodiscard]] constexpr TRayHit<T> intersect(const TRay<T>& ray, const TPlane<T>& plane) noexcept {
    const T approach = dot(plane.normal, ray.direction);
    if (approach == T(0)) {
        return {};
    }
    const T distance = -signedDistance(plane, ray.origin) / approach;
    if (!(distance >= T(0))) {
        return {};
    }
    return {true, distance};
}

/// The part of the ray inside the sphere.
template <Real T>
[[nodiscard]] constexpr TRayInterval<T> intersect(const TRay<T>& ray, const TSphere<T>& sphere) noexcept {
    const TVec3<T> offset = ray.origin - sphere.center;
    const T b = dot(offset, ray.direction);
    const T radiusSquared = sphere.radius * sphere.radius;
    const T c = lengthSquared(offset) - radiusSquared;
    if (c > T(0)) {
        if (b > T(0)) {
            return {}; // the origin is outside and the ray points away
        }
        // Half the chord, from the point of the line nearest to the centre. The textbook b * b - c
        // is the same number, but the difference of two squared distances: from far away its
        // rounding error exceeds the squared radius.
        const T halfChordSquared = radiusSquared - lengthSquared(offset - ray.direction * b);
        if (!(halfChordSquared >= T(0))) {
            return {};
        }
        const T root = sqrt(halfChordSquared);
        return {true, (max)(-b - root, T(0)), -b + root};
    }
    // The origin is inside: b * b and -c are both positive and at most the squared radius.
    const T discriminant = b * b - c;
    if (!(discriminant >= T(0))) {
        return {}; // NaN
    }
    return {true, T(0), -b + sqrt(discriminant)};
}

namespace detail {

/// Slab test of the ray origin + t * direction against the box [lower, upper], t >= 0.
template <Real T>
[[nodiscard]] constexpr TRayInterval<T> intersectSlabs(const TVec3<T>& origin, const TVec3<T>& direction,
                                                       const TVec3<T>& lower, const TVec3<T>& upper) noexcept {
    T entry = T(0);
    T exit = Constants<T>::infinity;
    for (usize axis = 0; axis < 3; ++axis) {
        const T o = origin[axis];
        const T inverse = inverseOrInfinity(direction[axis]);
        if (isInf(inverse)) {
            // Parallel to this pair of faces, or so nearly that the ray never crosses the slab (and
            // 0 * infinity is NaN for an origin on a face): inside or never.
            if (!(o >= lower[axis] && upper[axis] >= o)) {
                return {};
            }
            continue;
        }
        T nearer = (lower[axis] - o) * inverse;
        T farther = (upper[axis] - o) * inverse;
        if (nearer > farther) {
            const T swap = nearer;
            nearer = farther;
            farther = swap;
        }
        entry = (max)(entry, nearer);
        exit = (min)(exit, farther);
        if (entry > exit) {
            return {};
        }
    }
    return {true, entry, exit};
}

} // namespace detail

/// The part of the ray inside the box. An empty box is never hit.
template <Real T> [[nodiscard]] constexpr TRayInterval<T> intersect(const TRay<T>& ray, const TAabb<T>& box) noexcept {
    if (box.isEmpty()) {
        return {};
    }
    return detail::intersectSlabs(ray.origin, ray.direction, box.lower, box.upper);
}
/// The part of the segment inside the box, as PARAMETERS of the segment: `entry` and `exit` are in
/// [0, 1], 0 at `a` and 1 at `b` (they are not lengths). A segment reduced to a point hits when
/// the point is in the box. An empty box is never hit.
template <Real T>
[[nodiscard]] constexpr TRayInterval<T> intersect(const TSegment<T>& segment, const TAabb<T>& box) noexcept {
    if (box.isEmpty()) {
        return {};
    }
    const TRayInterval<T> span = detail::intersectSlabs(segment.a, segment.b - segment.a, box.lower, box.upper);
    if (!span.hit || span.entry > T(1)) {
        return {};
    }
    return {true, span.entry, span.exit > T(1) ? T(1) : span.exit};
}

/// Where the segment crosses the triangle (Moeller-Trumbore), from either side. `distance` is the
/// PARAMETER of the crossing point along the segment, in [0, 1] (0 at `a`, 1 at `b`), not a
/// length; `u` and `v` are the barycentric weights of vertices b and c. No hit when the segment
/// is parallel to the triangle (even lying in it), when either is degenerate, or when the
/// crossing lies beyond an end of the segment.
template <Real T>
[[nodiscard]] constexpr TTriangleHit<T> intersect(const TSegment<T>& segment, const TTriangle<T>& triangle) noexcept {
    const TVec3<T> direction = segment.b - segment.a;
    const TVec3<T> edge1 = triangle.b - triangle.a;
    const TVec3<T> edge2 = triangle.c - triangle.a;
    const TVec3<T> p = cross(direction, edge2);
    const T determinant = dot(edge1, p);
    if (determinant == T(0) || isNaN(determinant)) {
        return {};
    }
    const T inverse = T(1) / determinant;
    const TVec3<T> s = segment.a - triangle.a;
    const T u = dot(s, p) * inverse;
    if (!(u >= T(0) && T(1) >= u)) {
        return {};
    }
    const TVec3<T> q = cross(s, edge1);
    const T v = dot(direction, q) * inverse;
    if (!(v >= T(0) && T(1) >= u + v)) {
        return {};
    }
    const T t = dot(edge2, q) * inverse;
    if (!(t >= T(0) && T(1) >= t)) {
        return {};
    }
    // The front face is the one the normal cross(edge1, edge2) points to: the segment comes from
    // that side when it travels against the normal.
    return {true, t, u, v, T(0) > dot(direction, cross(edge1, edge2))};
}

namespace detail {

/// One axis of the prepared-ray test: narrows [entry, exit] to the part of the ray between the
/// two faces of that axis.
template <Real T>
constexpr void clipToSlab(T origin, T inverse, T lower, T upper, T& entry, T& exit) noexcept {
    const bool backwards = T(0) > inverse;
    const T toFirst = (backwards ? upper : lower) - origin;
    const T toLast = (backwards ? lower : upper) - origin;
    if (std::is_constant_evaluated()) {
        // A constant expression may not produce a NaN (compilers reject it, or evaluate the
        // comparison that follows wrongly). 0 * infinity is skipped instead, which is what the
        // NaN does at run time: it leaves entry and exit unchanged.
        if (!(toFirst == T(0) && isInf(inverse))) {
            const T nearer = toFirst * inverse;
            entry = nearer > entry ? nearer : entry;
        }
        if (!(toLast == T(0) && isInf(inverse))) {
            const T farther = toLast * inverse;
            exit = exit > farther ? farther : exit;
        }
        return;
    }
    const T nearer = toFirst * inverse;
    const T farther = toLast * inverse;
    // Written out: the operand kept when a product is NaN is part of the contract.
    entry = nearer > entry ? nearer : entry;
    exit = exit > farther ? farther : exit;
}

} // namespace detail

/// The part of the prepared ray inside the box, no farther than `maxDistance`: the test of a
/// bounding-volume traversal, where `maxDistance` is the nearest hit found so far. No division.
///
/// On each axis the ray meets one face of the box first and the opposite one last (the upper face
/// first when it travels backwards, 0 > inverseDirection):
///     entry = max over the axes of (first - origin) * inverseDirection, and 0
///     exit  = min over the axes of (last - origin) * inverseDirection, and maxDistance
/// and the box is hit when exit >= entry. The result is the same bits everywhere, and the same as
/// the batch kernel intersectAabbs. It may differ in the last bit from intersect(Ray, Aabb),
/// which divides where this one multiplies by a rounded inverse.
///
/// Like every shape the box is a closed set: a ray parallel to a face and lying in it hits (the
/// product 0 * infinity is NaN there, and a NaN leaves entry and exit unchanged). An empty box is
/// never hit. A negative or NaN `maxDistance` gives no hit.
template <Real T>
[[nodiscard]] constexpr TRayInterval<T> intersect(const TRaySlabs<T>& slabs, const TAabb<T>& box,
                                                  T maxDistance = Constants<T>::infinity) noexcept {
    T entry = T(0);
    T exit = maxDistance;
    detail::clipToSlab(slabs.origin.x, slabs.inverseDirection.x, box.lower.x, box.upper.x, entry, exit);
    detail::clipToSlab(slabs.origin.y, slabs.inverseDirection.y, box.lower.y, box.upper.y, entry, exit);
    detail::clipToSlab(slabs.origin.z, slabs.inverseDirection.z, box.lower.z, box.upper.z, entry, exit);
    if (!(exit >= entry)) {
        return {};
    }
    return {true, entry, exit};
}

/// The part of the ray inside the oriented box (the ray is brought into the box's frame).
template <Real T> [[nodiscard]] constexpr TRayInterval<T> intersect(const TRay<T>& ray, const TObb<T>& box) noexcept {
    return detail::intersectSlabs(toLocal(box, ray.origin), inverseRotate(box.rotation, ray.direction),
                                  -box.halfExtents, box.halfExtents);
}

/// Ray against triangle (Moeller-Trumbore), both faces. No hit when the ray is parallel to the
/// triangle or the triangle is degenerate.
template <Real T>
[[nodiscard]] constexpr TTriangleHit<T> intersect(const TRay<T>& ray, const TTriangle<T>& triangle) noexcept {
    const TVec3<T> edge1 = triangle.b - triangle.a;
    const TVec3<T> edge2 = triangle.c - triangle.a;
    const TVec3<T> p = cross(ray.direction, edge2);
    const T determinant = dot(edge1, p);
    // |determinant| = |edge1| |edge2| sin(triangle angle) |cos(incidence)|: reject grazing rays
    // and degenerate triangles relative to the size of the triangle.
    const T tolerance = T(64) * Constants<T>::epsilon;
    if (!(determinant * determinant > (tolerance * tolerance) * (lengthSquared(edge1) * lengthSquared(edge2)))) {
        return {};
    }
    const T inverse = T(1) / determinant;
    const TVec3<T> s = ray.origin - triangle.a;
    const T u = dot(s, p) * inverse;
    if (!(u >= T(0) && T(1) >= u)) {
        return {};
    }
    const TVec3<T> q = cross(s, edge1);
    const T v = dot(ray.direction, q) * inverse;
    if (!(v >= T(0) && T(1) >= u + v)) {
        return {};
    }
    const T distance = dot(edge2, q) * inverse;
    if (!(distance >= T(0))) {
        return {};
    }
    // determinant == -dot(direction, cross(edge1, edge2)): positive when the ray faces the normal.
    return {true, distance, u, v, determinant > T(0)};
}

namespace detail {

// The functions below follow a point that starts at `origin` and moves by `motion` per unit of
// time (`motion` need not be a unit vector, and may be zero). They return the first time t >= 0
// at which the point is inside the shape, 0 when it starts inside, or -1 when it never enters.

/// The earlier of two times, where a negative value means "never".
template <Real T> [[nodiscard]] constexpr T earliest(T a, T b) noexcept {
    return T(0) > a ? b : (T(0) > b ? a : (min)(a, b));
}

/// lengthSquared(cross(a, b)), the same bits either way. Clang keeps both vectors in registers;
/// GCC and MSVC would write them to memory for the register form of cross() and wait for them.
template <Real T> [[nodiscard]] constexpr T crossLengthSquared(const TVec3<T>& a, const TVec3<T>& b) noexcept {
#if defined(__clang__)
    return lengthSquared(cross(a, b));
#else
    const T x = a.y * b.z - a.z * b.y;
    const T y = a.z * b.x - a.x * b.z;
    const T z = a.x * b.y - a.y * b.x;
    return (x * x + y * y) + z * z;
#endif
}

/// Into the ball of radius `radius` centred on the origin, for a point starting at `offset`.
/// Also the entry into a disc when `offset` and `motion` are the parts perpendicular to an axis.
template <Real T>
[[nodiscard]] constexpr T entryIntoBall(const TVec3<T>& offset, const TVec3<T>& motion, T radius) noexcept {
    const T radiusSquared = radius * radius;
    const T c = lengthSquared(offset) - radiusSquared;
    if (T(0) >= c) {
        return T(0);
    }
    const T b = dot(offset, motion);
    if (!(T(0) > b)) {
        return T(-1); // moving away, or not moving
    }
    // The length of the cross product is the distance between the path and the centre, times the
    // length of the motion. The textbook b * b - a * c is the same number, but lost to rounding when
    // the path is long (see the file header).
    const T discriminant = lengthSquared(motion) * radiusSquared - crossLengthSquared(offset, motion);
    if (!(discriminant >= T(0))) {
        return T(-1);
    }
    // The smaller root (-b - root) / a, written without the cancellation of -b - root.
    return c / (sqrt(discriminant) - b);
}

/// Through the side of the cylinder of axis [start, end] and radius `radius`, without its two
/// end discs: -1 when the point enters elsewhere, or when the axis has no length.
template <Real T>
[[nodiscard]] constexpr T entryIntoCylinder(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& start,
                                            const TVec3<T>& end, T radius) noexcept {
    const TVec3<T> axis = end - start;
    const T axisSquared = lengthSquared(axis);
    if (!(axisSquared > T(0))) {
        return T(-1);
    }
    // The same question as for a ball, in the plane perpendicular to the axis, kept only when the
    // entry point is between the two ends.
    const TVec3<T> offset = origin - start;
    const T offsetAlong = dot(offset, axis) / axisSquared;
    const T motionAlong = dot(motion, axis) / axisSquared;
    const T side = entryIntoBall(offset - axis * offsetAlong, motion - axis * motionAlong, radius);
    if (side >= T(0)) {
        const T along = offsetAlong + side * motionAlong;
        if (along >= T(0) && T(1) >= along) {
            return side;
        }
    }
    return T(-1);
}

/// Into the capsule of axis [start, end] and radius `radius`: a ball at each end and the cylinder
/// between them.
template <Real T>
[[nodiscard]] constexpr T entryIntoCapsule(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& start,
                                           const TVec3<T>& end, T radius) noexcept {
    const T ends = earliest(entryIntoBall(origin - start, motion, radius), entryIntoBall(origin - end, motion, radius));
    return earliest(ends, entryIntoCylinder(origin, motion, start, end, radius));
}

} // namespace detail

/// The first point of the ray inside the capsule: distance 0 when the origin is inside.
template <Real T> [[nodiscard]] constexpr TRayHit<T> intersect(const TRay<T>& ray, const TCapsule<T>& capsule) noexcept {
    const T distance = detail::entryIntoCapsule(ray.origin, ray.direction, capsule.a, capsule.b, capsule.radius);
    if (!(distance >= T(0))) {
        return {};
    }
    return {true, distance};
}

// ---------------------------------------------------------------------------------------------------
// Plane classification
// ---------------------------------------------------------------------------------------------------
template <Real T>
[[nodiscard]] constexpr PlaneSide classify(const TPlane<T>& plane, const TSphere<T>& sphere) noexcept {
    const T distance = signedDistance(plane, sphere.center);
    if (distance > sphere.radius) {
        return PlaneSide::Front;
    }
    return -sphere.radius > distance ? PlaneSide::Back : PlaneSide::Intersecting;
}
/// A non-empty box against a plane.
template <Real T> [[nodiscard]] constexpr PlaneSide classify(const TPlane<T>& plane, const TAabb<T>& box) noexcept {
    const TVec3<T> extents = box.extents();
    const T reach =
        (abs(plane.normal.x) * extents.x + abs(plane.normal.y) * extents.y) + abs(plane.normal.z) * extents.z;
    const T distance = signedDistance(plane, box.center());
    if (distance > reach) {
        return PlaneSide::Front;
    }
    return -reach > distance ? PlaneSide::Back : PlaneSide::Intersecting;
}

} // namespace cyskalyr
