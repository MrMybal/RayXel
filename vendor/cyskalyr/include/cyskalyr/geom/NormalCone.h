// CySkalyr - geom/NormalCone.h
// Cone of normals of a cluster of triangles (a meshlet): the test that discards a cluster whose
// every triangle faces away from the camera.
//
//   const NormalCone cone{meshlet.coneAxis, meshlet.coneCutoff};
//   if (facesAway(cone, meshlet.bounds, cameraPosition)) { skip the meshlet }
//
// The batch form, together with frustum culling, is cullSpheresAndCones in batch/Kernels.h.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"

#include <type_traits>

namespace cyskalyr {

/// The directions the triangles of a cluster face: within a cone about `axis`.
template <Real T> struct TNormalCone {
    using Component = T;

    /// Unit vector: the middle of the directions the triangles face.
    TVec3<T> axis{T(1), T(0), T(0)};
    /// The threshold of facesAway(): the cosine of the angle between `axis` and the directions
    /// from which no triangle is seen any more (the convention of meshoptimizer's meshlet bounds).
    /// 1 (the default) for a cluster that can be seen from almost everywhere.
    T cutoff{T(1)};

    friend constexpr bool operator==(const TNormalCone& a, const TNormalCone& b) noexcept {
        return a.axis == b.axis && a.cutoff == b.cutoff;
    }
};

using NormalCone = TNormalCone<f32>;
using DNormalCone = TNormalCone<f64>;

static_assert(sizeof(TNormalCone<f32>) == 16 && std::is_trivially_copyable_v<TNormalCone<f32>>);

/// True when every triangle of the cluster bounded by `bounds` faces away from `viewpoint`:
///     dot(d, axis) >= cutoff * |d| + radius,   d = bounds.center - viewpoint
/// with dot = (x*x' + y*y') + z*z' and |d| = sqrt((x*x + y*y) + z*z). False when a value is NaN
/// (the cluster is kept). The same bits everywhere, and the same as cullSpheresAndCones.
template <Real T>
[[nodiscard]] constexpr bool facesAway(const TNormalCone<T>& cone, const TSphere<T>& bounds,
                                       const TVec3<T>& viewpoint) noexcept {
    const TVec3<T> d = bounds.center - viewpoint;
    const T along = (d.x * cone.axis.x + d.y * cone.axis.y) + d.z * cone.axis.z;
    const T distance = sqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
    return along >= cone.cutoff * distance + bounds.radius;
}

} // namespace cyskalyr
