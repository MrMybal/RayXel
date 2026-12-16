// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/types.hpp"

#include <cstdint>

namespace cybssrdf {

// Calibrated analytical geometry primitives used by both the CPU and GPU Random-Walk simulators.
// All geometries are parameterized in the exit point's local tangent frame:
//   x_o = (0, 0, 0), outward normal n_o = (0, 0, 1), tangent t_o = (1, 0, 0), bitangent b_o = (0, 1, 0).
enum class GeometryShape : uint32_t {
    SemiInfiniteSlab = 0, // z <= 0 (flat half-space, k1 = k2 = 0, thickness = inf)
    ThinSlab = 1,         // -thickness <= z <= 0 (flat thin slab / leaf / ear center)
    Sphere = 2,           // sphere of radius R centered at (0, 0, -R), k1 = k2 = 1/R, thickness = 2R
    ThinWedge = 3,        // front z <= 0, sloped back z >= -(thickness + x * tan(wedgeAngle))
    Cylinder = 4          // cylinder along Y of radius R centered at (0, 0, -R), k1 = 1/R, k2 = 0
};

// 32-byte POD matching Slang CyBssrdfGeometryParams
struct GeometryParams {
    uint32_t shape = static_cast<uint32_t>(GeometryShape::SemiInfiniteSlab);
    float radius = 1.0f;       // Sphere / Cylinder radius (in scene units)
    float thickness = 1.0f;    // ThinSlab / ThinWedge thickness along -n_o at x_o
    float wedgeSlope = 0.25f;  // ThinWedge tan(alpha) >= 0 (back plane slopes thicker toward +x, thinner toward -x)
    float pad[4] = {};
};
static_assert(sizeof(GeometryParams) == 32, "GeometryParams must be 32 bytes");

struct BoundaryHit {
    bool hit = false;
    float t = 0.0f;
    Vec3 position{};
    Vec3 outwardNormal{0.0f, 0.0f, 1.0f};
};

// Local geometric descriptor extracted analytically from a GeometryParams at x_o = (0, 0, 0).
struct LocalGeometryDescriptor {
    float kappa1 = 0.0f;       // Principal curvature along t_o (x)
    float kappa2 = 0.0f;       // Principal curvature along b_o (y)
    float thickness = 1e6f;    // Distance to opposite boundary along -n_o
    float thicknessAvg = 1e6f; // Average distance over a small cone around -n_o
};

[[nodiscard]] LocalGeometryDescriptor describeGeometry(const GeometryParams& geom) noexcept;

// Exact ray-boundary intersection from an interior point `origin` along unit direction `dir`.
// Returns the nearest exit hit with t > 1e-6f and unit outward normal.
[[nodiscard]] BoundaryHit intersectInteriorBoundary(const GeometryParams& geom,
                                                    const Vec3& origin,
                                                    const Vec3& dir) noexcept;

// Returns true if `p` is strictly inside or on the boundary of `geom`.
[[nodiscard]] bool isInsideGeometry(const GeometryParams& geom, const Vec3& p) noexcept;

} // namespace cybssrdf
