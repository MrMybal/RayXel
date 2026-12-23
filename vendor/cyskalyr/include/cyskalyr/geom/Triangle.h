// CySkalyr - geom/Triangle.h
// Triangle and capsule: Triangle / DTriangle, Capsule / DCapsule.
//
//   Triangle tri{a, b, c};
//   Vec3 n = tri.normal();                           // toward the viewer who sees a, b, c clockwise
//   Vec3 nearest = closestPoint(tri, point);
//   Capsule body{feet, head, 35.0f};                 // a segment and a radius
//
// Winding: the normal is normalize(cross(b - a, c - a)); in Cyngine's left-handed frame it points
// toward the viewer who sees the vertices in CLOCKWISE order (see geom/Plane.h).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Plane.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TTriangle {
    using Component = T;

    TVec3<T> a{};
    TVec3<T> b{};
    TVec3<T> c{};

    constexpr TTriangle() noexcept = default;
    constexpr TTriangle(const TVec3<T>& vertexA, const TVec3<T>& vertexB, const TVec3<T>& vertexC) noexcept
        : a(vertexA), b(vertexB), c(vertexC) {}
    template <Real U>
    constexpr explicit TTriangle(const TTriangle<U>& other) noexcept
        : a(TVec3<T>(other.a)), b(TVec3<T>(other.b)), c(TVec3<T>(other.c)) {}

    /// cross(b - a, c - a): twice the area, along the normal. Zero for a degenerate triangle.
    [[nodiscard]] constexpr TVec3<T> scaledNormal() const noexcept { return cross(b - a, c - a); }
    /// Unit normal. Requires a non-degenerate triangle.
    [[nodiscard]] constexpr TVec3<T> normal() const noexcept { return normalize(scaledNormal()); }
    [[nodiscard]] constexpr T area() const noexcept { return length(scaledNormal()) * T(0.5); }
    [[nodiscard]] constexpr TVec3<T> centroid() const noexcept { return ((a + b) + c) / T(3); }
    /// The plane of the triangle, facing like normal().
    [[nodiscard]] constexpr TPlane<T> plane() const noexcept { return TPlane<T>::fromPoints(a, b, c); }
    [[nodiscard]] constexpr TAabb<T> toAabb() const noexcept { return {(min)((min)(a, b), c), (max)((max)(a, b), c)}; }
    /// a + (b - a) * u + (c - a) * v: the point of barycentric coordinates (1 - u - v, u, v).
    [[nodiscard]] constexpr TVec3<T> pointAt(T u, T v) const noexcept { return (a + (b - a) * u) + (c - a) * v; }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(a, b, c); }

    friend constexpr bool operator==(const TTriangle& p, const TTriangle& q) noexcept {
        return p.a == q.a && p.b == q.b && p.c == q.c;
    }
};

template <Real T> struct TCapsule {
    using Component = T;

    TVec3<T> a{};
    TVec3<T> b{};
    T radius{};

    constexpr TCapsule() noexcept = default;
    /// All the points within `radiusValue` of the segment [start, end].
    constexpr TCapsule(const TVec3<T>& start, const TVec3<T>& end, T radiusValue) noexcept
        : a(start), b(end), radius(radiusValue) {}
    template <Real U>
    constexpr explicit TCapsule(const TCapsule<U>& other) noexcept
        : a(TVec3<T>(other.a)), b(TVec3<T>(other.b)), radius(static_cast<T>(other.radius)) {}

    [[nodiscard]] constexpr TSegment<T> axis() const noexcept { return {a, b}; }
    [[nodiscard]] constexpr TAabb<T> toAabb() const noexcept {
        return inflated(TAabb<T>{(min)(a, b), (max)(a, b)}, radius);
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(a, b, radius); }

    friend constexpr bool operator==(const TCapsule& p, const TCapsule& q) noexcept {
        return p.a == q.a && p.b == q.b && p.radius == q.radius;
    }
};

static_assert(sizeof(TTriangle<f32>) == 36 && sizeof(TCapsule<f32>) == 28 &&
              std::is_trivially_copyable_v<TTriangle<f32>>);

namespace detail {

/// closestPoint for a triangle without a reliable normal (its vertices are aligned, or nearly so):
/// the best of its edges and of the foot of `point` on its face, whose weights are positive. All of
/// them are points of the triangle, so rounding cannot send the answer away from it.
template <Real T>
[[nodiscard]] constexpr TVec3<T> closestPointOnThin(const TTriangle<T>& triangle, const TVec3<T>& point,
                                                    const TVec3<T>& normal) noexcept {
    TVec3<T> best = closestPoint(TSegment<T>{triangle.a, triangle.b}, point);
    T bestSquared = distanceSquared(best, point);
    const auto consider = [&](const TVec3<T>& candidate) constexpr noexcept {
        const T squared = distanceSquared(candidate, point);
        if (bestSquared > squared) {
            best = candidate;
            bestSquared = squared;
        }
    };
    consider(closestPoint(TSegment<T>{triangle.b, triangle.c}, point));
    consider(closestPoint(TSegment<T>{triangle.a, triangle.c}, point));
    const TVec3<T> toA = triangle.a - point;
    const TVec3<T> toB = triangle.b - point;
    const TVec3<T> toC = triangle.c - point;
    const T weightA = dot(normal, cross(toB, toC));
    const T weightB = dot(normal, cross(toC, toA));
    const T weightC = dot(normal, cross(toA, toB));
    if (weightA > T(0) && weightB > T(0) && weightC > T(0)) {
        const T sum = (weightA + weightB) + weightC;
        consider(triangle.pointAt(weightB / sum, weightC / sum));
    }
    return best;
}

} // namespace detail

/// The point of the triangle (edges and vertices included) nearest to `point`, by classifying
/// `point` against the Voronoi regions of the vertices, the edges and the face. A triangle reduced
/// to a segment or a point is one: the answer is on it.
template <Real T>
[[nodiscard]] constexpr TVec3<T> closestPoint(const TTriangle<T>& triangle, const TVec3<T>& point) noexcept {
    const TVec3<T> ab = triangle.b - triangle.a;
    const TVec3<T> ac = triangle.c - triangle.a;
    const TVec3<T> ap = point - triangle.a;
    const T d1 = dot(ab, ap);
    const T d2 = dot(ac, ap);
    if (T(0) >= d1 && T(0) >= d2) {
        return triangle.a; // vertex region A
    }
    const TVec3<T> bp = point - triangle.b;
    const T d3 = dot(ab, bp);
    const T d4 = dot(ac, bp);
    if (d3 >= T(0) && d3 >= d4) {
        return triangle.b; // vertex region B
    }
    const T vc = d1 * d4 - d3 * d2;
    if (T(0) >= vc && d1 >= T(0) && T(0) >= d3 && d1 > d3) {
        return triangle.a + ab * (d1 / (d1 - d3)); // edge AB, unless a == b
    }
    const TVec3<T> cp = point - triangle.c;
    const T d5 = dot(ab, cp);
    const T d6 = dot(ac, cp);
    if (d6 >= T(0) && d6 >= d5) {
        return triangle.c; // vertex region C
    }
    const T vb = d5 * d2 - d1 * d6;
    if (T(0) >= vb && d2 >= T(0) && T(0) >= d6) {
        return triangle.a + ac * (d2 / (d2 - d6)); // edge AC
    }
    const T va = d3 * d6 - d5 * d4;
    if (T(0) >= va && (d4 - d3) >= T(0) && (d5 - d6) >= T(0)) {
        return triangle.b + (triangle.c - triangle.b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))); // edge BC
    }
    // Above the face: straight down along the normal. The barycentric form a + ab * v + ac * w rounds
    // at the scale of the triangle, which tilts the direction from the point to a large face.
    const TVec3<T> normal = cross(ab, ac);
    const T normalSquared = lengthSquared(normal);
    if (!(normalSquared > T(64) * Constants<T>::epsilon * (lengthSquared(ab) * lengthSquared(ac)))) {
        return detail::closestPointOnThin(triangle, point, normal); // the regions above were noise
    }
    return point - normal * (dot(ap, normal) / normalSquared);
}
template <Real T>
[[nodiscard]] constexpr T distanceSquared(const TTriangle<T>& triangle, const TVec3<T>& point) noexcept {
    return distanceSquared(closestPoint(triangle, point), point);
}

namespace detail {

/// Parameter in [0, 1] of the point of the line r + s * d1 nearest to the line t * d2 (0 when they
/// are parallel): dot(n, cross(d2, r)) / lengthSquared(n) with n = cross(d1, d2). The textbook
/// (b * f - c * e) / (a * e - b * b) is the same ratio, but for nearly parallel lines its
/// cancellations leave only noise. Here the points it gives are then as close as rounding allows.
template <Real T>
[[nodiscard]] constexpr T nearestOnFirstLine(const TVec3<T>& d1, const TVec3<T>& d2, const TVec3<T>& r) noexcept {
#if defined(__clang__)
    const TVec3<T> n = cross(d1, d2);
    const T numerator = dot(n, cross(d2, r));
    const T denominator = lengthSquared(n);
#else
    // The same operations by components: GCC and MSVC would write the vectors to memory for the
    // register form of cross() and wait for them.
    const T x = d1.y * d2.z - d1.z * d2.y;
    const T y = d1.z * d2.x - d1.x * d2.z;
    const T z = d1.x * d2.y - d1.y * d2.x;
    const T numerator = (x * (d2.y * r.z - d2.z * r.y) + y * (d2.z * r.x - d2.x * r.z)) + z * (d2.x * r.y - d2.y * r.x);
    const T denominator = (x * x + y * y) + z * z;
#endif
    return denominator > T(0) ? saturate(numerator / denominator) : T(0);
}

} // namespace detail

/// The closest points of two segments, and their parameters in [0, 1].
template <Real T> struct SegmentPair {
    TVec3<T> pointOnFirst{};
    TVec3<T> pointOnSecond{};
    T parameterOnFirst{};
    T parameterOnSecond{};
};

template <Real T>
[[nodiscard]] constexpr SegmentPair<T> closestPoints(const TSegment<T>& first, const TSegment<T>& second) noexcept {
    const TVec3<T> d1 = first.b - first.a;
    const TVec3<T> d2 = second.b - second.a;
    const TVec3<T> r = first.a - second.a;
    const T a = dot(d1, d1);
    const T e = dot(d2, d2);
    const T f = dot(d2, r);
    T s = T(0);
    T t = T(0);
    if (!(a > T(0)) && !(e > T(0))) {
        // Both segments are points.
    } else if (!(a > T(0))) {
        t = saturate(f / e);
    } else {
        const T c = dot(d1, r);
        if (!(e > T(0))) {
            s = saturate(-c / a);
        } else {
            const T b = dot(d1, d2);
            s = detail::nearestOnFirstLine(d1, d2, r);
            t = (b * s + f) / e;
            if (T(0) > t) {
                t = T(0);
                s = saturate(-c / a);
            } else if (t > T(1)) {
                t = T(1);
                s = saturate((b - c) / a);
            }
        }
    }
    return {first.a + d1 * s, second.a + d2 * t, s, t};
}
template <Real T>
[[nodiscard]] constexpr T distanceSquared(const TSegment<T>& first, const TSegment<T>& second) noexcept {
    const SegmentPair<T> pair = closestPoints(first, second);
    return distanceSquared(pair.pointOnFirst, pair.pointOnSecond);
}

// ---------------------------------------------------------------------------------------------------
// Capsule queries
// ---------------------------------------------------------------------------------------------------
template <Real T> [[nodiscard]] constexpr bool contains(const TCapsule<T>& capsule, const TVec3<T>& point) noexcept {
    return capsule.radius * capsule.radius >= distanceSquared(capsule.axis(), point);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TCapsule<T>& capsule, const TSphere<T>& sphere) noexcept {
    const T reach = capsule.radius + sphere.radius;
    return reach * reach >= distanceSquared(capsule.axis(), sphere.center);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TSphere<T>& sphere, const TCapsule<T>& capsule) noexcept {
    return overlaps(capsule, sphere);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TCapsule<T>& first, const TCapsule<T>& second) noexcept {
    const T reach = first.radius + second.radius;
    return reach * reach >= distanceSquared(first.axis(), second.axis());
}

// ---------------------------------------------------------------------------------------------------
// A segment against a triangle or a box
// ---------------------------------------------------------------------------------------------------
/// A pair of closest points between two shapes. When the shapes intersect, both are the same point
/// of the intersection.
template <Real T> struct TPointPair {
    TVec3<T> onFirst{};
    TVec3<T> onSecond{};

    [[nodiscard]] constexpr T distanceSquared() const noexcept { return cyskalyr::distanceSquared(onFirst, onSecond); }
};

using PointPair = TPointPair<f32>;
using DPointPair = TPointPair<f64>;

namespace detail {

/// Keeps in `best` the pair (onFirst, onSecond) when it is closer than the current one.
template <Real T>
constexpr void keepCloser(TPointPair<T>& best, T& bestSquared, const TVec3<T>& onFirst,
                          const TVec3<T>& onSecond) noexcept {
    const T squared = distanceSquared(onFirst, onSecond);
    if (bestSquared > squared) {
        bestSquared = squared;
        best = {onFirst, onSecond};
    }
}

/// Edge `index` (0 to 11) of the box [lower, upper]: four edges along each axis, from the lower
/// to the upper end of that axis.
template <Real T>
[[nodiscard]] constexpr TSegment<T> boxEdge(const TVec3<T>& lower, const TVec3<T>& upper, usize index) noexcept {
    const usize axis = index / 4;
    const usize u = (axis + 1) % 3;
    const usize v = (axis + 2) % 3;
    TVec3<T> start = lower;
    if ((index & 1u) != 0) {
        start[u] = upper[u];
    }
    if ((index & 2u) != 0) {
        start[v] = upper[v];
    }
    TVec3<T> end = start;
    end[axis] = upper[axis];
    return {start, end};
}

/// True when the three projections p0, p1, p2 of a triangle lie entirely on one side of the
/// interval [-reach, reach] of a box: the axis separates them.
template <Real T> [[nodiscard]] constexpr bool separatedOn(T p0, T p1, T p2, T reach) noexcept {
    return (min)(p0, p1, p2) > reach || -reach > (max)(p0, p1, p2);
}

/// Where the segment crosses the triangle: its parameter in [0, 1], or -1 when it does not (a
/// segment lying in the plane of the triangle does not cross it).
template <Real T>
[[nodiscard]] constexpr T crossingParameter(const TSegment<T>& segment, const TTriangle<T>& triangle) noexcept {
    const TVec3<T> direction = segment.b - segment.a;
    const TVec3<T> edge1 = triangle.b - triangle.a;
    const TVec3<T> edge2 = triangle.c - triangle.a;
    const TVec3<T> p = cross(direction, edge2);
    const T determinant = dot(edge1, p);
    const T tolerance = T(64) * Constants<T>::epsilon;
    if (!(determinant * determinant >
          (tolerance * tolerance) * ((lengthSquared(edge1) * lengthSquared(edge2)) * lengthSquared(direction)))) {
        return T(-1);
    }
    const T inverse = T(1) / determinant;
    const TVec3<T> s = segment.a - triangle.a;
    const T u = dot(s, p) * inverse;
    if (!(u >= T(0) && T(1) >= u)) {
        return T(-1);
    }
    const TVec3<T> q = cross(s, edge1);
    const T v = dot(direction, q) * inverse;
    if (!(v >= T(0) && T(1) >= u + v)) {
        return T(-1);
    }
    const T t = dot(edge2, q) * inverse;
    return t >= T(0) && T(1) >= t ? t : T(-1);
}

} // namespace detail

/// The closest points of a segment (first) and a triangle (second).
template <Real T>
[[nodiscard]] constexpr TPointPair<T> closestPoints(const TSegment<T>& segment, const TTriangle<T>& triangle) noexcept {
    const T crossing = detail::crossingParameter(segment, triangle);
    if (crossing >= T(0)) {
        const TVec3<T> point = segment.pointAt(crossing);
        return {point, point};
    }
    // Disjoint convex shapes: the minimum is reached at an end of the segment, or on an edge of
    // the triangle.
    TPointPair<T> best{segment.a, closestPoint(triangle, segment.a)};
    T bestSquared = best.distanceSquared();
    detail::keepCloser(best, bestSquared, segment.b, closestPoint(triangle, segment.b));
    const TVec3<T> vertices[3] = {triangle.a, triangle.b, triangle.c};
    for (usize i = 0; i < 3; ++i) {
        const SegmentPair<T> pair = closestPoints(segment, TSegment<T>{vertices[i], vertices[(i + 1) % 3]});
        detail::keepCloser(best, bestSquared, pair.pointOnFirst, pair.pointOnSecond);
    }
    return best;
}
template <Real T>
[[nodiscard]] constexpr T distanceSquared(const TSegment<T>& segment, const TTriangle<T>& triangle) noexcept {
    return closestPoints(segment, triangle).distanceSquared();
}

/// The closest points of a segment (first) and a non-empty box (second).
template <Real T>
[[nodiscard]] constexpr TPointPair<T> closestPoints(const TSegment<T>& segment, const TAabb<T>& box) noexcept {
    // Does the segment enter the box? Clip its parameter range against the three slabs.
    const TVec3<T> direction = segment.b - segment.a;
    T entry = T(0);
    T exit = T(1);
    bool crosses = true;
    for (usize axis = 0; axis < 3 && crosses; ++axis) {
        const T o = segment.a[axis];
        const T d = direction[axis];
        if (d == T(0)) {
            crosses = o >= box.lower[axis] && box.upper[axis] >= o;
            continue;
        }
        const T first = (box.lower[axis] - o) / d;
        const T second = (box.upper[axis] - o) / d;
        entry = (max)(entry, (min)(first, second));
        exit = (min)(exit, (max)(first, second));
        crosses = exit >= entry;
    }
    if (crosses) {
        const TVec3<T> point = clamp(segment.pointAt(entry), box.lower, box.upper);
        return {point, point};
    }
    // Disjoint: the minimum is reached at an end of the segment, or on one of the twelve edges.
    TPointPair<T> best{segment.a, closestPoint(box, segment.a)};
    T bestSquared = best.distanceSquared();
    detail::keepCloser(best, bestSquared, segment.b, closestPoint(box, segment.b));
    for (usize edge = 0; edge < 12; ++edge) {
        const SegmentPair<T> pair = closestPoints(segment, detail::boxEdge(box.lower, box.upper, edge));
        detail::keepCloser(best, bestSquared, pair.pointOnFirst, pair.pointOnSecond);
    }
    return best;
}
template <Real T>
[[nodiscard]] constexpr T distanceSquared(const TSegment<T>& segment, const TAabb<T>& box) noexcept {
    return closestPoints(segment, box).distanceSquared();
}

template <Real T>
[[nodiscard]] constexpr bool overlaps(const TCapsule<T>& capsule, const TTriangle<T>& triangle) noexcept {
    return capsule.radius * capsule.radius >= distanceSquared(capsule.axis(), triangle);
}
template <Real T>
[[nodiscard]] constexpr bool overlaps(const TTriangle<T>& triangle, const TCapsule<T>& capsule) noexcept {
    return overlaps(capsule, triangle);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TCapsule<T>& capsule, const TAabb<T>& box) noexcept {
    return capsule.radius * capsule.radius >= distanceSquared(capsule.axis(), box);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TAabb<T>& box, const TCapsule<T>& capsule) noexcept {
    return overlaps(capsule, box);
}
/// A sphere against a triangle (the sphere against a box is in Sphere.h).
template <Real T> [[nodiscard]] constexpr bool overlaps(const TSphere<T>& sphere, const TTriangle<T>& triangle) noexcept {
    return sphere.radius * sphere.radius >= distanceSquared(triangle, sphere.center);
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TTriangle<T>& triangle, const TSphere<T>& sphere) noexcept {
    return overlaps(sphere, triangle);
}

// ---------------------------------------------------------------------------------------------------
// Triangle against box
// ---------------------------------------------------------------------------------------------------
/// True when the triangle and the box share at least one point (touching counts): the test of a
/// voxeliser or of a hierarchy of triangles. Separating axes (Akenine-Moeller): the three axes of
/// the box, the normal of the triangle, and the nine cross products of an edge and an axis; the
/// box is taken by its centre and half extents, as in the frustum tests. A degenerate triangle (a
/// segment, a point) is tested as what it is. An empty box overlaps nothing.
template <Real T> [[nodiscard]] constexpr bool overlaps(const TTriangle<T>& triangle, const TAabb<T>& box) noexcept {
    if (box.isEmpty()) {
        return false;
    }
    const TVec3<T> center = box.center();
    const TVec3<T> h = box.extents();
    const TVec3<T> v0 = triangle.a - center;
    const TVec3<T> v1 = triangle.b - center;
    const TVec3<T> v2 = triangle.c - center;
    // The axes of the box.
    if (detail::separatedOn(v0.x, v1.x, v2.x, h.x) || detail::separatedOn(v0.y, v1.y, v2.y, h.y) ||
        detail::separatedOn(v0.z, v1.z, v2.z, h.z)) {
        return false;
    }
    // The plane of the triangle.
    const TVec3<T> edges[3] = {v1 - v0, v2 - v1, v0 - v2};
    const TVec3<T> normal = cross(edges[0], edges[1]);
    const T planeReach = (h.x * abs(normal.x) + h.y * abs(normal.y)) + h.z * abs(normal.z);
    if (abs(dot(normal, v0)) > planeReach) {
        return false;
    }
    // An edge of the triangle crossed with an axis of the box.
    for (usize i = 0; i < 3; ++i) {
        const TVec3<T>& e = edges[i];
        // X x e = (0, -e.z, e.y)
        if (detail::separatedOn(v0.z * e.y - v0.y * e.z, v1.z * e.y - v1.y * e.z, v2.z * e.y - v2.y * e.z,
                                h.y * abs(e.z) + h.z * abs(e.y))) {
            return false;
        }
        // Y x e = (e.z, 0, -e.x)
        if (detail::separatedOn(v0.x * e.z - v0.z * e.x, v1.x * e.z - v1.z * e.x, v2.x * e.z - v2.z * e.x,
                                h.x * abs(e.z) + h.z * abs(e.x))) {
            return false;
        }
        // Z x e = (-e.y, e.x, 0)
        if (detail::separatedOn(v0.y * e.x - v0.x * e.y, v1.y * e.x - v1.x * e.y, v2.y * e.x - v2.x * e.y,
                                h.x * abs(e.y) + h.y * abs(e.x))) {
            return false;
        }
    }
    return true;
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TAabb<T>& box, const TTriangle<T>& triangle) noexcept {
    return overlaps(triangle, box);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Triangle, "CySkalyr.Triangle");
CY_STABLE_TYPE_NAME(cyskalyr::DTriangle, "CySkalyr.DTriangle");
CY_STABLE_TYPE_NAME(cyskalyr::Capsule, "CySkalyr.Capsule");
CY_STABLE_TYPE_NAME(cyskalyr::DCapsule, "CySkalyr.DCapsule");
