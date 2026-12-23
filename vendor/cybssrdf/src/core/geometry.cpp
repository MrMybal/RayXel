// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/geometry.hpp"

#include "cybssrdf/core/optical.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cybssrdf {

namespace {

// Keeps the squares of the intersection code finite. The upper bound is flat for any mean free path.
float clampRadius(float radius) noexcept {
    return std::clamp(radius, kMinLength, 1.0f / kMinLength);
}

// Distance along a ray to the far side of a sphere (a = 1) or of a cylinder, where a t^2 + 2 b t + c = 0 and c is
// the signed distance to the surface times about 2 r. The two forms of the root avoid cancellation; the result is
// 0 for a point that rounding left outside and that heads out.
float farRoot(float a, float b, float c) noexcept {
    const float s = std::sqrt(std::max(b * b - a * c, 0.0f));
    return std::max((b > 0.0f) ? (-c / (b + s)) : ((s - b) / a), 0.0f);
}

} // namespace

LocalGeometryDescriptor describeGeometry(const GeometryParams& geom) noexcept {
    LocalGeometryDescriptor d{};
    const auto shape = static_cast<GeometryShape>(geom.shape);
    switch (shape) {
    case GeometryShape::SemiInfiniteSlab:
        d.kappa1 = 0.0f;
        d.kappa2 = 0.0f;
        d.thickness = kInfiniteThickness;
        d.thicknessAvg = kInfiniteThickness;
        break;
    case GeometryShape::ThinSlab: {
        const float h = std::max(geom.thickness, kMinLength);
        d.kappa1 = 0.0f;
        d.kappa2 = 0.0f;
        d.thickness = h;
        // Average over 4 oblique rays at 30 deg around -n_o: h / cos(30 deg)
        d.thicknessAvg = 0.2f * h + 0.8f * (h / 0.8660254f);
        break;
    }
    case GeometryShape::Sphere: {
        const float r = clampRadius(geom.radius);
        d.kappa1 = 1.0f / r;
        d.kappa2 = 1.0f / r;
        d.thickness = 2.0f * r;
        // Chord length at angle theta from -n_o is 2*R*cos(theta); average over 0 deg and four 30 deg probes
        d.thicknessAvg = 0.2f * (2.0f * r) + 0.8f * (2.0f * r * 0.8660254f);
        break;
    }
    case GeometryShape::ThinWedge: {
        const float h = std::max(geom.thickness, kMinLength);
        const float s = std::max(geom.wedgeSlope, 0.0f);
        d.kappa1 = 0.0f;
        d.kappa2 = 0.0f;
        d.thickness = h;
        // Analytical average over 5 cone probes around -n_o: (0,0,-1) and (+/-sin30, 0, -cos30), (0, +/-sin30, -cos30)
        const float c30 = 0.8660254f;
        const float s30 = 0.5f;
        const float t0 = h;
        const float tPx = (c30 - s * s30 > 1e-4f) ? (h / (c30 - s * s30)) : (4.0f * h);
        const float tNx = h / (c30 + s * s30);
        const float tY = h / c30;
        d.thicknessAvg = 0.2f * (t0 + std::min(tPx, 4.0f * h) + tNx + 2.0f * tY);
        break;
    }
    case GeometryShape::Cylinder: {
        const float r = clampRadius(geom.radius);
        d.kappa1 = 1.0f / r;
        d.kappa2 = 0.0f;
        d.thickness = 2.0f * r;
        // Along Y (axis) chord is 2*R/cos30, along X (curved) chord is 2*R*cos30
        const float c30 = 0.8660254f;
        d.thicknessAvg = 0.2f * (2.0f * r) + 0.4f * (2.0f * r * c30) + 0.4f * (2.0f * r / c30);
        break;
    }
    }
    return d;
}

BoundaryHit intersectInteriorBoundary(const GeometryParams& geom,
                                      const Vec3& origin,
                                      const Vec3& dir) noexcept {
    BoundaryHit best{};
    best.t = std::numeric_limits<float>::infinity();

    const auto shape = static_cast<GeometryShape>(geom.shape);
    // `denom` > 0 when the ray heads out through the plane, `num` is the distance left before crossing it
    auto considerPlane = [&](float denom, float num, const Vec3& outwardN) {
        if (denom > 0.0f) {
            const float t = std::max(num / denom, 0.0f);
            if (t < best.t) {
                best.hit = true;
                best.t = t;
                best.position = origin + dir * t;
                best.outwardNormal = outwardN;
            }
        }
    };

    switch (shape) {
    case GeometryShape::SemiInfiniteSlab:
        // Plane z = 0, outward normal (0, 0, +1): (origin.z + t * dir.z) = 0 -> t = -origin.z / dir.z
        considerPlane(dir.z, -origin.z, {0.0f, 0.0f, 1.0f});
        break;

    case GeometryShape::ThinSlab: {
        const float h = std::max(geom.thickness, kMinLength);
        // Top plane z = 0, outward (0, 0, 1)
        considerPlane(dir.z, -origin.z, {0.0f, 0.0f, 1.0f});
        // Bottom plane z = -h, outward (0, 0, -1): (-origin.z - h) + t*(-dir.z) = 0 -> t = (origin.z + h)/(-dir.z)
        considerPlane(-dir.z, origin.z + h, {0.0f, 0.0f, -1.0f});
        break;
    }

    case GeometryShape::ThinWedge: {
        const float h = std::max(geom.thickness, kMinLength);
        const float s = std::max(geom.wedgeSlope, 0.0f);
        // Top plane z = 0, outward (0, 0, 1)
        considerPlane(dir.z, -origin.z, {0.0f, 0.0f, 1.0f});
        // Back plane: s * x + z + h = 0 (interior satisfies s*x + z + h >= 0)
        // Outward normal points toward negative (s*x + z + h): (-s, 0, -1) / sqrt(1 + s^2)
        const float invNorm = 1.0f / std::sqrt(1.0f + s * s);
        const Vec3 nBack{-s * invNorm, 0.0f, -invNorm};
        // Distance to plane: dot(nBack, origin) + (-h * invNorm) = 0 => dot(nBack, origin + t*dir) = h*invNorm
        // Wait: at origin=(0,0,-h), dot(nBack, origin) = +h * invNorm!
        // Inside: dot(nBack, p) <= h * invNorm; exiting means dot(nBack, dir) > 0.
        const float signedDistToBack = h * invNorm - dot(nBack, origin);
        considerPlane(dot(nBack, dir), signedDistToBack, nBack);
        break;
    }

    case GeometryShape::Sphere: {
        // Sphere centered at C = (0, 0, -R), radius R
        const float r = clampRadius(geom.radius);
        const float b = origin.x * dir.x + origin.y * dir.y + (origin.z + r) * dir.z;
        const float c = origin.x * origin.x + origin.y * origin.y + origin.z * (origin.z + 2.0f * r);
        best.hit = true;
        best.t = farRoot(1.0f, b, c);
        best.position = origin + dir * best.t;
        best.outwardNormal = normalize(Vec3{best.position.x, best.position.y, best.position.z + r});
        break;
    }

    case GeometryShape::Cylinder: {
        // Infinite cylinder along Y centered at (0, *, -R), radius R
        const float r = clampRadius(geom.radius);
        const float a = dir.x * dir.x + dir.z * dir.z;
        if (a > 1e-10f) { // otherwise parallel to the axis
            const float b = origin.x * dir.x + (origin.z + r) * dir.z;
            const float c = origin.x * origin.x + origin.z * (origin.z + 2.0f * r);
            best.hit = true;
            best.t = farRoot(a, b, c);
            best.position = origin + dir * best.t;
            best.outwardNormal = normalize(Vec3{best.position.x, 0.0f, best.position.z + r});
        }
        break;
    }
    }

    return best;
}

bool isInsideGeometry(const GeometryParams& geom, const Vec3& p) noexcept {
    const float tol = 1e-5f;
    const float h = std::max(geom.thickness, kMinLength);
    const float r = clampRadius(geom.radius);
    switch (static_cast<GeometryShape>(geom.shape)) {
    case GeometryShape::SemiInfiniteSlab:
        return p.z <= tol * std::max(std::abs(p.x), std::abs(p.y));
    case GeometryShape::ThinSlab:
        return p.z <= tol * h && p.z >= -h * (1.0f + tol);
    case GeometryShape::ThinWedge:
        return p.z <= tol * h && geom.wedgeSlope * p.x + p.z + h >= -tol * h;
    case GeometryShape::Sphere:
        return p.x * p.x + p.y * p.y + p.z * (p.z + 2.0f * r) <= 2.0f * tol * r * r;
    case GeometryShape::Cylinder:
        return p.x * p.x + p.z * (p.z + 2.0f * r) <= 2.0f * tol * r * r;
    }
    return false;
}

} // namespace cybssrdf
