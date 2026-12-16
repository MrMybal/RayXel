// CySkalyr - geom/Frustum.h
// View frustum as six planes: Frustum / DFrustum.
//
//   Frustum frustum = Frustum::fromViewProjection(projection * view);
//   if (overlaps(frustum, bounds)) { draw(); }       // conservative: never culls a visible box
//
// The six planes face INWARD: a point is inside when its signed distance to every plane is >= 0.
// fromViewProjection() extracts them from a matrix that maps to Cyngine's clip space (reversed
// depth in [0, 1], see conventions/Projection.h); the space the frustum lives in is the space the
// matrix maps FROM (world space for projection * view, camera-relative space with LWC).
//
// An infinite projection has no far plane: its Far entry is the degenerate plane (0, 0, 0 | d > 0),
// which every point satisfies, so the same six tests work for every projection (and for the
// batch kernels, which always read six planes).
//
// The box test is the usual conservative one: a box is rejected only when it lies entirely behind
// one plane. A box near a corner of the frustum can be reported as overlapping although it is
// just outside; a visible box is never rejected. Its evaluation order is the contract the batch
// culling kernels reproduce:
//     s = ((n.x*c.x + n.y*c.y) + n.z*c.z) + d             (centre against the plane)
//     r = (|n.x|*e.x + |n.y|*e.y) + |n.z|*e.z             (reach of the box along the normal)
//     rejected by this plane  <=>  0 > s + r
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Plane.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

/// Index of each plane in TFrustum::planes.
enum class FrustumPlane : u8 {
    Left = 0,
    Right = 1,
    Bottom = 2,
    Top = 3,
    Near = 4,
    Far = 5,
};

inline constexpr usize kFrustumPlaneCount = 6;

template <Real T> struct TFrustum {
    using Component = T;

    /// Inward-facing planes, indexed by FrustumPlane. The default frustum contains everything.
    TPlane<T> planes[kFrustumPlaneCount] = {{TVec3<T>::zero(), T(1)}, {TVec3<T>::zero(), T(1)},
                                            {TVec3<T>::zero(), T(1)}, {TVec3<T>::zero(), T(1)},
                                            {TVec3<T>::zero(), T(1)}, {TVec3<T>::zero(), T(1)}};

    constexpr TFrustum() noexcept = default;

    /// The frustum of a matrix that maps to clip space with -w <= x <= w, -w <= y <= w,
    /// 0 <= z <= w (reversed or not: the two depth planes are told apart by the caller's matrix,
    /// reversed depth putting the near plane at z == w).
    [[nodiscard]] static constexpr TFrustum fromViewProjection(const TMat4<T>& clipFromSpace) noexcept {
        const TVec4<T> x = clipFromSpace.row(0);
        const TVec4<T> y = clipFromSpace.row(1);
        const TVec4<T> z = clipFromSpace.row(2);
        const TVec4<T> w = clipFromSpace.row(3);
        TFrustum frustum;
        frustum.planes[static_cast<usize>(FrustumPlane::Left)] = planeOf(w + x);   // x >= -w
        frustum.planes[static_cast<usize>(FrustumPlane::Right)] = planeOf(w - x);  // x <= w
        frustum.planes[static_cast<usize>(FrustumPlane::Bottom)] = planeOf(w + y); // y >= -w
        frustum.planes[static_cast<usize>(FrustumPlane::Top)] = planeOf(w - y);    // y <= w
        frustum.planes[static_cast<usize>(FrustumPlane::Near)] = planeOf(w - z);   // z <= w (reversed depth: near)
        frustum.planes[static_cast<usize>(FrustumPlane::Far)] = planeOf(z);        // z >= 0 (reversed depth: far)
        return frustum;
    }

    [[nodiscard]] constexpr const TPlane<T>& plane(FrustumPlane which) const noexcept {
        return planes[static_cast<usize>(which)];
    }

    [[nodiscard]] constexpr u64 hash() const noexcept {
        return cysokl::hashOfAll(planes[0], planes[1], planes[2], planes[3], planes[4], planes[5]);
    }

    friend constexpr bool operator==(const TFrustum& a, const TFrustum& b) noexcept {
        return a.planes[0] == b.planes[0] && a.planes[1] == b.planes[1] && a.planes[2] == b.planes[2] &&
               a.planes[3] == b.planes[3] && a.planes[4] == b.planes[4] && a.planes[5] == b.planes[5];
    }

  private:
    /// Normalised plane of the coefficients (a, b, c, d); a zero normal (no such plane: the far
    /// plane of an infinite projection) is kept as it is.
    [[nodiscard]] static constexpr TPlane<T> planeOf(const TVec4<T>& coefficients) noexcept {
        const T squared = lengthSquared(coefficients.xyz());
        if (!(squared > T(0))) {
            return {TVec3<T>::zero(), coefficients.w};
        }
        const T l = sqrt(squared);
        return {coefficients.xyz() / l, coefficients.w / l};
    }
};

static_assert(sizeof(TFrustum<f32>) == 96 && sizeof(TFrustum<f64>) == 192 &&
              std::is_trivially_copyable_v<TFrustum<f32>>);

/// True when `point` is inside the frustum or on its boundary. Exact.
template <Real T> [[nodiscard]] constexpr bool contains(const TFrustum<T>& frustum, const TVec3<T>& point) noexcept {
    for (const TPlane<T>& plane : frustum.planes) {
        if (T(0) > signedDistance(plane, point)) {
            return false;
        }
    }
    return true;
}
/// False only when the sphere lies entirely behind one plane (conservative near the corners).
template <Real T> [[nodiscard]] constexpr bool overlaps(const TFrustum<T>& frustum, const TSphere<T>& sphere) noexcept {
    for (const TPlane<T>& plane : frustum.planes) {
        if (T(0) > signedDistance(plane, sphere.center) + sphere.radius) {
            return false;
        }
    }
    return true;
}
/// The box given by its centre and half extents: false only when it lies entirely behind one
/// plane (see the file header for the exact formula).
template <Real T>
[[nodiscard]] constexpr bool overlapsBox(const TFrustum<T>& frustum, const TVec3<T>& center,
                                         const TVec3<T>& extents) noexcept {
    for (const TPlane<T>& plane : frustum.planes) {
        const T s = signedDistance(plane, center);
        const T r =
            (abs(plane.normal.x) * extents.x + abs(plane.normal.y) * extents.y) + abs(plane.normal.z) * extents.z;
        if (T(0) > s + r) {
            return false;
        }
    }
    return true;
}
/// overlapsBox() of the centre and extents of a non-empty box; an empty box overlaps nothing.
template <Real T> [[nodiscard]] constexpr bool overlaps(const TFrustum<T>& frustum, const TAabb<T>& box) noexcept {
    return !box.isEmpty() && overlapsBox(frustum, box.center(), box.extents());
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Frustum, "CySkalyr.Frustum");
CY_STABLE_TYPE_NAME(cyskalyr::DFrustum, "CySkalyr.DFrustum");
