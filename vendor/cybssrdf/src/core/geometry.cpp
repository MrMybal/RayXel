// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cybssrdf {

namespace {

constexpr float kHitEps = 1e-6f;
constexpr float kInfDist = 1e6f;

} // namespace

LocalGeometryDescriptor describeGeometry(const GeometryParams& geom) noexcept {
    LocalGeometryDescriptor d{};
    const auto shape = static_cast<GeometryShape>(geom.shape);
    switch (shape) {
    case GeometryShape::SemiInfiniteSlab:
        d.kappa1 = 0.0f;
        d.kappa2 = 0.0f;
        d.thickness = kInfDist;
        d.thicknessAvg = kInfDist;
        break;
    case GeometryShape::ThinSlab: {
        const float h = std::max(geom.thickness, 1e-5f);
        d.kappa1 = 0.0f;
        d.kappa2 = 0.0f;
        d.thickness = h;
        // Average over 4 oblique rays at 30 deg around -n_o: h / cos(30 deg)
        d.thicknessAvg = 0.2f * h + 0.8f * (h / 0.8660254f);
        break;
    }
    case GeometryShape::Sphere: {
        const float r = std::max(geom.radius, 1e-5f);
        d.kappa1 = 1.0f / r;
        d.kappa2 = 1.0f / r;
        d.thickness = 2.0f * r;
        // Chord length at angle theta from -n_o is 2*R*cos(theta); average over 0 deg and four 30 deg probes
        d.thicknessAvg = 0.2f * (2.0f * r) + 0.8f * (2.0f * r * 0.8660254f);
        break;
    }
    case GeometryShape::ThinWedge: {
        const float h = std::max(geom.thickness, 1e-5f);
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
        const float r = std::max(geom.radius, 1e-5f);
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
    auto considerPlane = [&](float denom, float num, const Vec3& outwardN) {
        if (denom > 1e-7f) {
            const float t = num / denom;
            if (t > kHitEps && t < best.t) {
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
        const float h = std::max(geom.thickness, 1e-5f);
        // Top plane z = 0, outward (0, 0, 1)
        considerPlane(dir.z, -origin.z, {0.0f, 0.0f, 1.0f});
        // Bottom plane z = -h, outward (0, 0, -1): (-origin.z - h) + t*(-dir.z) = 0 -> t = (origin.z + h)/(-dir.z)
        considerPlane(-dir.z, origin.z + h, {0.0f, 0.0f, -1.0f});
        break;
    }

    case GeometryShape::ThinWedge: {
        const float h = std::max(geom.thickness, 1e-5f);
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
        const float r = std::max(geom.radius, 1e-5f);
        const Vec3 oc{origin.x, origin.y, origin.z + r};
        const float b = dot(oc, dir);
        const float c = dot(oc, oc) - r * r;
        const float disc = b * b - c;
        if (disc >= 0.0f) {
            const float sqrtDisc = std::sqrt(disc);
            const float t = -b + sqrtDisc; // Farther root = exit point from inside
            if (t > kHitEps) {
                best.hit = true;
                best.t = t;
                best.position = origin + dir * t;
                best.outwardNormal = normalize(Vec3{best.position.x, best.position.y, best.position.z + r});
            }
        }
        break;
    }

    case GeometryShape::Cylinder: {
        // Infinite cylinder along Y centered at (0, *, -R), radius R
        const float r = std::max(geom.radius, 1e-5f);
        const float ocx = origin.x;
        const float ocz = origin.z + r;
        const float a = dir.x * dir.x + dir.z * dir.z;
        if (a > 1e-10f) {
            const float b = ocx * dir.x + ocz * dir.z;
            const float c = ocx * ocx + ocz * ocz - r * r;
            const float disc = b * b - a * c;
            if (disc >= 0.0f) {
                const float t = (-b + std::sqrt(disc)) / a;
                if (t > kHitEps) {
                    best.hit = true;
                    best.t = t;
                    best.position = origin + dir * t;
                    best.outwardNormal = normalize(Vec3{best.position.x, 0.0f, best.position.z + r});
                }
            }
        }
        break;
    }
    }

    return best;
}

bool isInsideGeometry(const GeometryParams& geom, const Vec3& p) noexcept {
    const auto shape = static_cast<GeometryShape>(geom.shape);
    switch (shape) {
    case GeometryShape::SemiInfiniteSlab:
        return p.z <= 1e-5f;
    case GeometryShape::ThinSlab:
        return p.z <= 1e-5f && p.z >= -geom.thickness - 1e-5f;
    case GeometryShape::ThinWedge:
        return p.z <= 1e-5f && (geom.wedgeSlope * p.x + p.z + geom.thickness) >= -1e-5f;
    case GeometryShape::Sphere: {
        const float r = std::max(geom.radius, 1e-5f);
        const Vec3 oc{p.x, p.y, p.z + r};
        return dot(oc, oc) <= (r + 1e-5f) * (r + 1e-5f);
    }
    case GeometryShape::Cylinder: {
        const float r = std::max(geom.radius, 1e-5f);
        const float dx = p.x;
        const float dz = p.z + r;
        return (dx * dx + dz * dz) <= (r + 1e-5f) * (r + 1e-5f);
    }
    }
    return false;
}

} // namespace cybssrdf
