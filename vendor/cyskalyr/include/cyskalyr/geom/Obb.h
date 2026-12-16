// CySkalyr - geom/Obb.h
// Oriented bounding box: Obb / DObb.
//
//   Obb box{center, halfExtents, rotation};
//   Obb world = Obb::fromAabb(localBounds, entityTransform);   // exact, unlike an Aabb of the result
//   if (overlaps(a, b)) { ... }                                 // separating-axis test
//
// A box of half sizes `halfExtents` along its own axes, turned by the unit quaternion `rotation`
// and centred on `center`. Like Aabb it is a closed set.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TObb {
    using Component = T;

    TQuat<T> rotation{};
    TVec3<T> center{};
    TVec3<T> halfExtents{};

    /// The point at the origin.
    constexpr TObb() noexcept = default;
    constexpr TObb(const TVec3<T>& centerPoint, const TVec3<T>& halfSizes,
                   const TQuat<T>& unitRotation = TQuat<T>::identity()) noexcept
        : rotation(unitRotation), center(centerPoint), halfExtents(halfSizes) {}
    template <Real U>
    constexpr explicit TObb(const TObb<U>& other) noexcept
        : rotation(TQuat<T>(other.rotation)), center(TVec3<T>(other.center)), halfExtents(TVec3<T>(other.halfExtents)) {
    }

    /// The non-empty axis-aligned box `box`, as an oriented box.
    [[nodiscard]] static constexpr TObb fromAabb(const TAabb<T>& box) noexcept { return {box.center(), box.extents()}; }
    /// The local box `box` moved by `transform`: exactly the transformed box (scale included).
    [[nodiscard]] static constexpr TObb fromAabb(const TAabb<T>& box, const TTransform<T>& transform) noexcept {
        return {transformPoint(transform, box.center()), box.extents() * abs(transform.scale), transform.rotation};
    }
    /// The local box `box` moved by a rigid transform: exactly the transformed box.
    [[nodiscard]] static constexpr TObb fromAabb(const TAabb<T>& box, const TRigidTransform<T>& transform) noexcept {
        return {transformPoint(transform, box.center()), box.extents(), transform.rotation};
    }

    /// The three unit axes of the box as the columns of a matrix.
    [[nodiscard]] constexpr TMat3<T> axes() const noexcept { return TMat3<T>::fromQuat(rotation); }
    /// Corner `index` (0..7): bit 0 selects +X of the box, bit 1 +Y, bit 2 +Z.
    [[nodiscard]] constexpr TVec3<T> corner(usize index) const noexcept {
        CY_ASSERT_MSG(index < 8, "Obb corner out of range");
        const TVec3<T> local{(index & 1u) != 0 ? halfExtents.x : -halfExtents.x,
                             (index & 2u) != 0 ? halfExtents.y : -halfExtents.y,
                             (index & 4u) != 0 ? halfExtents.z : -halfExtents.z};
        return center + rotate(rotation, local);
    }
    /// The axis-aligned box around this box (tight).
    [[nodiscard]] constexpr TAabb<T> toAabb() const noexcept {
        const TMat3<T> r = axes();
        const TVec3<T> reach = (abs(r.c0) * halfExtents.x + abs(r.c1) * halfExtents.y) + abs(r.c2) * halfExtents.z;
        return {center - reach, center + reach};
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(rotation, center, halfExtents); }

    friend constexpr bool operator==(const TObb& a, const TObb& b) noexcept {
        return a.rotation == b.rotation && a.center == b.center && a.halfExtents == b.halfExtents;
    }
};

static_assert(sizeof(TObb<f32>) == 48 && alignof(TObb<f32>) == 16 && sizeof(TObb<f64>) == 80 &&
              std::is_trivially_copyable_v<TObb<f32>>);

/// `point` in the frame of the box (centre at the origin, axes aligned).
template <Real T> [[nodiscard]] constexpr TVec3<T> toLocal(const TObb<T>& box, const TVec3<T>& point) noexcept {
    return inverseRotate(box.rotation, point - box.center);
}
/// True when `point` is inside the box or on its boundary.
template <Real T> [[nodiscard]] constexpr bool contains(const TObb<T>& box, const TVec3<T>& point) noexcept {
    const TVec3<T> local = abs(toLocal(box, point));
    return box.halfExtents.x >= local.x && box.halfExtents.y >= local.y && box.halfExtents.z >= local.z;
}
/// The point of the box nearest to `point`.
template <Real T> [[nodiscard]] constexpr TVec3<T> closestPoint(const TObb<T>& box, const TVec3<T>& point) noexcept {
    const TVec3<T> local = toLocal(box, point);
    return box.center + rotate(box.rotation, (min)((max)(local, -box.halfExtents), box.halfExtents));
}
template <Real T> [[nodiscard]] constexpr T distanceSquared(const TObb<T>& box, const TVec3<T>& point) noexcept {
    return distanceSquared(closestPoint(box, point), point);
}

/// True when the two boxes share at least one point: separating-axis test on the 15 candidate
/// axes (3 + 3 face normals, 9 edge cross products). A tolerance of a few ulps makes the test
/// CONSERVATIVE: boxes that are separated by less than that are reported as overlapping, never
/// the reverse.
template <Real T> [[nodiscard]] constexpr bool overlaps(const TObb<T>& a, const TObb<T>& b) noexcept {
    const TMat3<T> axesA = a.axes();
    const TMat3<T> axesB = b.axes();
    const T extentA[3] = {a.halfExtents.x, a.halfExtents.y, a.halfExtents.z};
    const T extentB[3] = {b.halfExtents.x, b.halfExtents.y, b.halfExtents.z};
    // b's axes and centre expressed in a's frame.
    T r[3][3] = {};
    T absR[3][3] = {};
    const T epsilon = T(16) * Constants<T>::epsilon;
    for (usize i = 0; i < 3; ++i) {
        for (usize j = 0; j < 3; ++j) {
            r[i][j] = dot(axesA[i], axesB[j]);
            absR[i][j] = abs(r[i][j]) + epsilon; // also covers nearly parallel edges, whose cross product vanishes
        }
    }
    const TVec3<T> offset = b.center - a.center;
    const T t[3] = {dot(offset, axesA.c0), dot(offset, axesA.c1), dot(offset, axesA.c2)};
    for (usize i = 0; i < 3; ++i) { // face normals of a
        const T reachB = (extentB[0] * absR[i][0] + extentB[1] * absR[i][1]) + extentB[2] * absR[i][2];
        if (abs(t[i]) > extentA[i] + reachB) {
            return false;
        }
    }
    for (usize j = 0; j < 3; ++j) { // face normals of b
        const T reachA = (extentA[0] * absR[0][j] + extentA[1] * absR[1][j]) + extentA[2] * absR[2][j];
        if (abs((t[0] * r[0][j] + t[1] * r[1][j]) + t[2] * r[2][j]) > reachA + extentB[j]) {
            return false;
        }
    }
    for (usize i = 0; i < 3; ++i) { // cross products of an edge of a and an edge of b
        const usize i1 = (i + 1) % 3;
        const usize i2 = (i + 2) % 3;
        for (usize j = 0; j < 3; ++j) {
            const usize j1 = (j + 1) % 3;
            const usize j2 = (j + 2) % 3;
            const T reachA = extentA[i1] * absR[i2][j] + extentA[i2] * absR[i1][j];
            const T reachB = extentB[j1] * absR[i][j2] + extentB[j2] * absR[i][j1];
            if (abs(t[i2] * r[i1][j] - t[i1] * r[i2][j]) > reachA + reachB) {
                return false;
            }
        }
    }
    return true;
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TObb<T>& box, const TAabb<T>& aligned) noexcept {
    return !aligned.isEmpty() && overlaps(box, TObb<T>::fromAabb(aligned));
}
template <Real T> [[nodiscard]] constexpr bool overlaps(const TAabb<T>& aligned, const TObb<T>& box) noexcept {
    return overlaps(box, aligned);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Obb, "CySkalyr.Obb");
CY_STABLE_TYPE_NAME(cyskalyr::DObb, "CySkalyr.DObb");
