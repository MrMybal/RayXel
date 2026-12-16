// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/geometry.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/types.hpp"

#include <array>
#include <span>

namespace cybssrdf {

// Complete local physical + geometric query at an exit surface point x_o.
struct LocalSurfaceQuery {
    OpticalParams optical{};
    LocalGeometryDescriptor geom{};
    Vec3 viewLocal{0.0f, 0.0f, 1.0f}; // Unit outgoing view direction in local frame (t_o, b_o, n_o)
};

// Encodes a LocalSurfaceQuery into the 16-float dimensionless, bounded [-1, 1] feature vector
// expected by CyBSSRDF neural models (exact match with shaders/public/cybssrdf.slang).
void packFeatures(const LocalSurfaceQuery& query, std::span<float, kFeatureDim> outFeatures) noexcept;

[[nodiscard]] std::array<float, kFeatureDim> packFeatures(const LocalSurfaceQuery& query) noexcept;

// Helper to build a LocalSurfaceQuery from world-space surface vectors.
[[nodiscard]] LocalSurfaceQuery makeSurfaceQuery(const OpticalParams& optical,
                                                 const Vec3& normalWorld,
                                                 const Vec3& tangentWorld,
                                                 const Vec3& bitangentWorld,
                                                 const Vec3& viewDirWorld,
                                                 float kappa1,
                                                 float kappa2,
                                                 float thickness,
                                                 float thicknessAvg) noexcept;

} // namespace cybssrdf
