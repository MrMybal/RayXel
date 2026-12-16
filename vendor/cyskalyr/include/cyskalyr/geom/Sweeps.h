// CySkalyr - geom/Sweeps.h
// Swept tests: a sphere, a capsule or a box moved along a straight line, and the first moment it
// touches a fixed obstacle. This is what a character controller, a camera boom or a projectile
// with a thickness asks before moving.
//
//   const Capsule body{feet, head, 35.0f};
//   const SweepHit hit = sweep(body, wantedMove, wallTriangle);
//   const Vec3 allowed = wantedMove * (hit ? hit.time : 1.0f);
//   if (hit) { slideAlong(hit.normal); }
//
// The moving shape is translated by `displacement` (no rotation); `time` is the fraction of that
// displacement at the first contact, in [0, 1]. A shape that already overlaps the obstacle hits at
// time 0. No hit is reported beyond the end of the displacement.
//
// Moving shape \ obstacle   Plane  Sphere  Capsule  Aabb  Triangle
//   Sphere                    x      x        x       x      x
//   Capsule                   x      x        x       x      x
//   Aabb                                              x
//
// Method: the moving shape is shrunk to a point (a sphere) or to its axis (a capsule) while the
// obstacle grows by the same amount; the grown obstacle is then a union of simple pieces (boxes,
// flat faces pushed outward, capsules around the edges) and the answer is the earliest entry of
// the point into one of them. Closed form, no iteration: the result does not depend on a step
// count or on a convergence threshold.
//
// Contact: `point` is on the obstacle, `normal` is the unit vector from the obstacle toward the
// moving shape at the contact (the direction to slide along is perpendicular to it). When the
// shapes already overlap so deeply that their cores intersect, there is no such direction: the
// normal is then the opposite of the motion (zero without motion). The normal is derived from the
// closest points at the time of contact, so it needs a combined radius well above the rounding
// error of the coordinates; to sweep a point, cast a ray instead (geom/Intersections.h).
//
// Cost: a path that does not come near the obstacle is rejected by one bounding-box test. Otherwise
// a sphere against a triangle is about eight elementary tests, a capsule against a triangle about
// twenty-five, a sphere against a box about twenty and a capsule against a box about eighty
// (measured figures in docs/Validation.md). Find the candidates with a broad phase first.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Intersections.h"
#include "cyskalyr/geom/Plane.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/geom/Triangle.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"

namespace cyskalyr {

/// Result of a swept test.
template <Real T> struct TSweepHit {
    bool hit = false;
    T time{};          ///< fraction of the displacement at the first contact, in [0, 1]; 0 when already overlapping
    TVec3<T> point{};  ///< contact point, on the obstacle
    TVec3<T> normal{}; ///< unit vector from the obstacle toward the moving shape (see the file header)

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return hit; }
};

using SweepHit = TSweepHit<f32>;
using DSweepHit = TSweepHit<f64>;

namespace detail {

/// Entry of a moving point into the flat face corner + u * edge1 + v * edge2, with u, v in [0, 1]
/// and, for a triangle, u + v <= 1. Either side. -1 when the motion is parallel to the face.
template <Real T>
[[nodiscard]] constexpr T entryIntoFace(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& corner,
                                        const TVec3<T>& edge1, const TVec3<T>& edge2, bool triangle) noexcept {
    const TVec3<T> p = cross(motion, edge2);
    const T determinant = dot(edge1, p);
    const T tolerance = T(64) * Constants<T>::epsilon;
    if (!(determinant * determinant >
          (tolerance * tolerance) * ((lengthSquared(edge1) * lengthSquared(edge2)) * lengthSquared(motion)))) {
        return T(-1);
    }
    const T inverse = T(1) / determinant;
    const TVec3<T> s = origin - corner;
    const T u = dot(s, p) * inverse;
    if (!(u >= T(0) && T(1) >= u)) {
        return T(-1);
    }
    const TVec3<T> q = cross(s, edge1);
    const T v = dot(motion, q) * inverse;
    if (!(v >= T(0) && T(1) >= (triangle ? u + v : v))) {
        return T(-1);
    }
    const T time = dot(edge2, q) * inverse;
    return time >= T(0) ? time : T(-1);
}

/// Entry into the face pushed by `radius` along its normal, on both sides (the two flat parts of
/// the surface at distance `radius` from the face). -1 for a degenerate face.
template <Real T>
[[nodiscard]] constexpr T entryIntoOffsetFaces(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& corner,
                                               const TVec3<T>& edge1, const TVec3<T>& edge2, bool triangle,
                                               T radius) noexcept {
    const TVec3<T> normal = cross(edge1, edge2);
    const T normalSquared = lengthSquared(normal);
    if (!(normalSquared > T(0))) {
        return T(-1);
    }
    const TVec3<T> offset = normal * (radius / sqrt(normalSquared));
    return earliest(entryIntoFace(origin, motion, corner + offset, edge1, edge2, triangle),
                    entryIntoFace(origin, motion, corner - offset, edge1, edge2, triangle));
}

/// Entry into the box [lower, upper].
template <Real T>
[[nodiscard]] constexpr T entryIntoBox(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& lower,
                                       const TVec3<T>& upper) noexcept {
    const TRayInterval<T> interval = intersectSlabs(origin, motion, lower, upper);
    return interval.hit ? interval.entry : T(-1);
}

/// Corner `index` (0 to 7) of the box [lower, upper]: bit k of the index picks the upper end of
/// axis k.
template <Real T>
[[nodiscard]] constexpr TVec3<T> boxCorner(const TVec3<T>& lower, const TVec3<T>& upper, usize index) noexcept {
    return {(index & 1u) != 0 ? upper.x : lower.x, (index & 2u) != 0 ? upper.y : lower.y,
            (index & 4u) != 0 ? upper.z : lower.z};
}

/// Entry into all the points within `radius` of the box: three boxes, each grown along one axis,
/// a cylinder around each edge and a ball on each corner.
template <Real T>
[[nodiscard]] constexpr T entryIntoRoundedBox(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& lower,
                                              const TVec3<T>& upper, T radius) noexcept {
    if (!(radius > T(0))) {
        return entryIntoBox(origin, motion, lower, upper);
    }
    T best = T(-1);
    for (usize axis = 0; axis < 3; ++axis) {
        TVec3<T> grownLower = lower;
        TVec3<T> grownUpper = upper;
        grownLower[axis] -= radius;
        grownUpper[axis] += radius;
        best = earliest(best, entryIntoBox(origin, motion, grownLower, grownUpper));
    }
    for (usize edge = 0; edge < 12; ++edge) {
        const TSegment<T> axis = boxEdge(lower, upper, edge);
        best = earliest(best, entryIntoCylinder(origin, motion, axis.a, axis.b, radius));
    }
    for (usize corner = 0; corner < 8; ++corner) {
        best = earliest(best, entryIntoBall(origin - boxCorner(lower, upper, corner), motion, radius));
    }
    return best;
}

/// Entry into all the points within `radius` of the triangle: its face pushed out on both sides,
/// a cylinder around each edge and a ball on each vertex.
template <Real T>
[[nodiscard]] constexpr T entryIntoRoundedTriangle(const TVec3<T>& origin, const TVec3<T>& motion, const TVec3<T>& a,
                                                   const TVec3<T>& b, const TVec3<T>& c, T radius) noexcept {
    T best = entryIntoOffsetFaces(origin, motion, a, b - a, c - a, true, radius);
    best = earliest(best, entryIntoCylinder(origin, motion, a, b, radius));
    best = earliest(best, entryIntoCylinder(origin, motion, b, c, radius));
    best = earliest(best, entryIntoCylinder(origin, motion, c, a, radius));
    best = earliest(best, entryIntoBall(origin - a, motion, radius));
    best = earliest(best, entryIntoBall(origin - b, motion, radius));
    return earliest(best, entryIntoBall(origin - c, motion, radius));
}

/// False when the box `start`, moved along `displacement`, never meets `bounds`: the shapes they
/// enclose cannot touch, and the detailed test is skipped.
template <Real T>
[[nodiscard]] constexpr bool pathMayReach(const TAabb<T>& start, const TVec3<T>& displacement,
                                          const TAabb<T>& bounds) noexcept {
    return overlaps(merged(start, translated(start, displacement)), bounds);
}

/// The unit vector from `onObstacle` toward `onMoving`, or the opposite of the motion when the two
/// points coincide (zero without motion).
template <Real T>
[[nodiscard]] constexpr TVec3<T> contactNormal(const TVec3<T>& onMoving, const TVec3<T>& onObstacle,
                                               const TVec3<T>& displacement) noexcept {
    const TVec3<T> separation = onMoving - onObstacle;
    const T separationSquared = lengthSquared(separation);
    if (separationSquared > T(0)) {
        return separation / sqrt(separationSquared);
    }
    const T displacementSquared = lengthSquared(displacement);
    return displacementSquared > T(0) ? displacement / -sqrt(displacementSquared) : TVec3<T>::zero();
}

/// True for a time inside the displacement.
template <Real T> [[nodiscard]] constexpr bool withinSweep(T time) noexcept {
    return time >= T(0) && T(1) >= time;
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Moving sphere
// ---------------------------------------------------------------------------------------------------
/// A sphere against a plane, from either side (the plane is a surface, not a half-space).
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TSphere<T>& moving, const TVec3<T>& displacement,
                                           const TPlane<T>& obstacle) noexcept {
    const T start = signedDistance(obstacle, moving.center);
    const bool front = start >= T(0);
    const TVec3<T> normal = front ? obstacle.normal : -obstacle.normal;
    const T gap = (front ? start : -start) - moving.radius;
    T time = T(0);
    if (gap > T(0)) {
        const T approach = -dot(normal, displacement);
        if (!(approach > T(0))) {
            return {};
        }
        time = gap / approach;
        if (!detail::withinSweep(time)) {
            return {};
        }
    }
    const TVec3<T> center = moving.center + displacement * time;
    return {true, time, center - normal * (dot(normal, center) + (front ? obstacle.d : -obstacle.d)), normal};
}

template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TSphere<T>& moving, const TVec3<T>& displacement,
                                           const TSphere<T>& obstacle) noexcept {
    const T time = detail::entryIntoBall(moving.center - obstacle.center, displacement, moving.radius + obstacle.radius);
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> center = moving.center + displacement * time;
    const TVec3<T> normal = detail::contactNormal(center, obstacle.center, displacement);
    return {true, time, obstacle.center + normal * obstacle.radius, normal};
}

template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TSphere<T>& moving, const TVec3<T>& displacement,
                                           const TCapsule<T>& obstacle) noexcept {
    const T time = detail::entryIntoCapsule(moving.center, displacement, obstacle.a, obstacle.b,
                                            moving.radius + obstacle.radius);
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> center = moving.center + displacement * time;
    const TVec3<T> onAxis = closestPoint(obstacle.axis(), center);
    const TVec3<T> normal = detail::contactNormal(center, onAxis, displacement);
    return {true, time, onAxis + normal * obstacle.radius, normal};
}

/// A sphere against a non-empty box.
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TSphere<T>& moving, const TVec3<T>& displacement,
                                           const TAabb<T>& obstacle) noexcept {
    if (!detail::pathMayReach(moving.toAabb(), displacement, obstacle)) {
        return {};
    }
    const T time = moving.radius * moving.radius >= distanceSquared(obstacle, moving.center)
                       ? T(0)
                       : detail::entryIntoRoundedBox(moving.center, displacement, obstacle.lower, obstacle.upper,
                                                     moving.radius);
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> center = moving.center + displacement * time;
    const TVec3<T> onBox = closestPoint(obstacle, center);
    return {true, time, onBox, detail::contactNormal(center, onBox, displacement)};
}

/// A sphere against a triangle, from either side.
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TSphere<T>& moving, const TVec3<T>& displacement,
                                           const TTriangle<T>& obstacle) noexcept {
    if (!detail::pathMayReach(moving.toAabb(), displacement, obstacle.toAabb())) {
        return {};
    }
    const T time = moving.radius * moving.radius >= distanceSquared(obstacle, moving.center)
                       ? T(0)
                       : detail::entryIntoRoundedTriangle(moving.center, displacement, obstacle.a, obstacle.b,
                                                          obstacle.c, moving.radius);
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> center = moving.center + displacement * time;
    const TVec3<T> onTriangle = closestPoint(obstacle, center);
    return {true, time, onTriangle, detail::contactNormal(center, onTriangle, displacement)};
}

// ---------------------------------------------------------------------------------------------------
// Moving capsule
// ---------------------------------------------------------------------------------------------------
/// A capsule against a plane, from either side. When the whole axis touches at once (capsule
/// parallel to the plane) the contact point is under the middle of the axis.
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TCapsule<T>& moving, const TVec3<T>& displacement,
                                           const TPlane<T>& obstacle) noexcept {
    const T startA = signedDistance(obstacle, moving.a);
    const T startB = signedDistance(obstacle, moving.b);
    if (!(startA * startB > T(0))) {
        // The axis crosses the plane (or touches it): already overlapping.
        const T span = startA - startB;
        const TVec3<T> crossing = span != T(0) ? moving.a + (moving.b - moving.a) * (startA / span) : moving.a;
        return {true, T(0), crossing, detail::contactNormal(crossing, crossing, displacement)};
    }
    const TSweepHit<T> hitA = sweep(TSphere<T>{moving.a, moving.radius}, displacement, obstacle);
    const TSweepHit<T> hitB = sweep(TSphere<T>{moving.b, moving.radius}, displacement, obstacle);
    if (!hitA.hit || !hitB.hit) {
        return hitA.hit ? hitA : hitB;
    }
    if (hitA.time == hitB.time) {
        return {true, hitA.time, (hitA.point + hitB.point) * T(0.5), hitA.normal};
    }
    return hitB.time > hitA.time ? hitA : hitB;
}

template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TCapsule<T>& moving, const TVec3<T>& displacement,
                                           const TSphere<T>& obstacle) noexcept {
    // Seen from the capsule, the sphere moves the other way.
    const T time = detail::entryIntoCapsule(obstacle.center, -displacement, moving.a, moving.b,
                                            moving.radius + obstacle.radius);
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> shift = displacement * time;
    const TVec3<T> onAxis = closestPoint(TSegment<T>{moving.a + shift, moving.b + shift}, obstacle.center);
    const TVec3<T> normal = detail::contactNormal(onAxis, obstacle.center, displacement);
    return {true, time, obstacle.center + normal * obstacle.radius, normal};
}

template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TCapsule<T>& moving, const TVec3<T>& displacement,
                                           const TCapsule<T>& obstacle) noexcept {
    const T radius = moving.radius + obstacle.radius;
    T time = T(0);
    if (!(radius * radius >= distanceSquared(moving.axis(), obstacle.axis()))) {
        // The point moving.a against the obstacle's axis dragged along the reversed moving axis: a
        // flat parallelogram, grown by the sum of the radii.
        const TVec3<T> drag = moving.a - moving.b;
        const TVec3<T> edge = obstacle.b - obstacle.a;
        time = detail::entryIntoOffsetFaces(moving.a, displacement, obstacle.a, edge, drag, false, radius);
        time = detail::earliest(time, detail::entryIntoCapsule(moving.a, displacement, obstacle.a, obstacle.b, radius));
        time = detail::earliest(
            time, detail::entryIntoCapsule(moving.a, displacement, obstacle.a + drag, obstacle.b + drag, radius));
        time = detail::earliest(
            time, detail::entryIntoCylinder(moving.a, displacement, obstacle.a, obstacle.a + drag, radius));
        time = detail::earliest(
            time, detail::entryIntoCylinder(moving.a, displacement, obstacle.b, obstacle.b + drag, radius));
    }
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> shift = displacement * time;
    const SegmentPair<T> pair = closestPoints(TSegment<T>{moving.a + shift, moving.b + shift}, obstacle.axis());
    const TVec3<T> normal = detail::contactNormal(pair.pointOnFirst, pair.pointOnSecond, displacement);
    return {true, time, pair.pointOnSecond + normal * obstacle.radius, normal};
}

/// A capsule against a non-empty box.
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TCapsule<T>& moving, const TVec3<T>& displacement,
                                           const TAabb<T>& obstacle) noexcept {
    const T radius = moving.radius;
    const TAabb<T> start = moving.toAabb();
    if (!detail::pathMayReach(start, displacement, obstacle)) {
        return {};
    }
    T time = T(0);
    if (!(overlaps(start, obstacle) && radius * radius >= distanceSquared(moving.axis(), obstacle))) {
        // The point moving.a against the box dragged along the reversed axis: the box at both ends
        // of the drag, the faces swept by its twelve edges, the cylinders swept by its corners.
        const TVec3<T> drag = moving.a - moving.b;
        time = detail::entryIntoRoundedBox(moving.a, displacement, obstacle.lower, obstacle.upper, radius);
        time = detail::earliest(time, detail::entryIntoRoundedBox(moving.a, displacement, obstacle.lower + drag,
                                                                  obstacle.upper + drag, radius));
        for (usize edge = 0; edge < 12; ++edge) {
            const TSegment<T> side = detail::boxEdge(obstacle.lower, obstacle.upper, edge);
            time = detail::earliest(time, detail::entryIntoOffsetFaces(moving.a, displacement, side.a, side.b - side.a,
                                                                       drag, false, radius));
        }
        for (usize corner = 0; corner < 8; ++corner) {
            const TVec3<T> vertex = detail::boxCorner(obstacle.lower, obstacle.upper, corner);
            time =
                detail::earliest(time, detail::entryIntoCylinder(moving.a, displacement, vertex, vertex + drag, radius));
        }
    }
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> shift = displacement * time;
    const TPointPair<T> pair = closestPoints(TSegment<T>{moving.a + shift, moving.b + shift}, obstacle);
    return {true, time, pair.onSecond, detail::contactNormal(pair.onFirst, pair.onSecond, displacement)};
}

/// A capsule against a triangle, from either side.
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TCapsule<T>& moving, const TVec3<T>& displacement,
                                           const TTriangle<T>& obstacle) noexcept {
    const T radius = moving.radius;
    const TAabb<T> start = moving.toAabb();
    const TAabb<T> bounds = obstacle.toAabb();
    if (!detail::pathMayReach(start, displacement, bounds)) {
        return {};
    }
    T time = T(0);
    if (!(overlaps(start, bounds) && radius * radius >= distanceSquared(moving.axis(), obstacle))) {
        // The point moving.a against the triangle dragged along the reversed axis: the triangle at
        // both ends of the drag, the faces swept by its edges, the cylinders swept by its vertices.
        const TVec3<T> drag = moving.a - moving.b;
        const TVec3<T> vertices[3] = {obstacle.a, obstacle.b, obstacle.c};
        time = detail::entryIntoRoundedTriangle(moving.a, displacement, obstacle.a, obstacle.b, obstacle.c, radius);
        time = detail::earliest(time, detail::entryIntoRoundedTriangle(moving.a, displacement, obstacle.a + drag,
                                                                       obstacle.b + drag, obstacle.c + drag, radius));
        for (usize i = 0; i < 3; ++i) {
            const TVec3<T> vertex = vertices[i];
            const TVec3<T> edge = vertices[(i + 1) % 3] - vertex;
            time = detail::earliest(
                time, detail::entryIntoOffsetFaces(moving.a, displacement, vertex, edge, drag, false, radius));
            time =
                detail::earliest(time, detail::entryIntoCylinder(moving.a, displacement, vertex, vertex + drag, radius));
        }
    }
    if (!detail::withinSweep(time)) {
        return {};
    }
    const TVec3<T> shift = displacement * time;
    const TPointPair<T> pair = closestPoints(TSegment<T>{moving.a + shift, moving.b + shift}, obstacle);
    return {true, time, pair.onSecond, detail::contactNormal(pair.onFirst, pair.onSecond, displacement)};
}

// ---------------------------------------------------------------------------------------------------
// Moving box
// ---------------------------------------------------------------------------------------------------
/// A box against a box (both non-empty). The normal is the axis of the face that touches first;
/// the contact point is the point of the obstacle nearest to the centre of the moving box.
template <Real T>
[[nodiscard]] constexpr TSweepHit<T> sweep(const TAabb<T>& moving, const TVec3<T>& displacement,
                                           const TAabb<T>& obstacle) noexcept {
    // The origin against the obstacle grown by the moving box.
    const TVec3<T> lower = obstacle.lower - moving.upper;
    const TVec3<T> upper = obstacle.upper - moving.lower;
    T entry = T(0);
    T exit = T(1);
    usize entryAxis = 3;
    for (usize axis = 0; axis < 3; ++axis) {
        const T d = displacement[axis];
        if (d == T(0)) {
            if (!(T(0) >= lower[axis] && upper[axis] >= T(0))) {
                return {};
            }
            continue;
        }
        const T first = lower[axis] / d;
        const T second = upper[axis] / d;
        const T nearer = (min)(first, second);
        if (nearer > entry) {
            entry = nearer;
            entryAxis = axis;
        }
        exit = (min)(exit, (max)(first, second));
        if (!(exit >= entry)) {
            return {};
        }
    }
    TVec3<T> normal = detail::contactNormal(TVec3<T>::zero(), TVec3<T>::zero(), displacement);
    if (entryAxis != 3) {
        normal = TVec3<T>::zero();
        normal[entryAxis] = displacement[entryAxis] > T(0) ? T(-1) : T(1);
    }
    return {true, entry, closestPoint(obstacle, moving.center() + displacement * entry), normal};
}

} // namespace cyskalyr
