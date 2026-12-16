// CySkalyr - linear/DualQuat.h
// Dual quaternion: a rotation and a translation in eight numbers, that blend without losing
// volume. DualQuat (f32), DDualQuat (f64).
//
//   DualQuat bone = DualQuat::fromRotationTranslation(rotation, translation);
//   DualQuat sum = accumulate(accumulate(DualQuat::zero(), a, 0.3f, a), b, 0.7f, a);
//   DualQuat blended = normalize(sum);
//   Vec3 skinned = transformPoint(blended, vertex);
//
// `real` is the rotation; `dual` is half the translation times the rotation:
//     dual = 0.5 * (t, 0) * real        t = 2 * (dual * conjugate(real)).xyz
// The product a * b applies b first, then a, like quaternions, matrices and transforms. A unit
// dual quaternion has |real| == 1 and dot(real, dual) == 0. The reason to use one instead of a
// matrix is the blend: a weighted sum of unit dual quaternions, renormalised, is a rigid motion
// (skinning without the "candy wrapper" collapse of linear blending), provided they are summed
// in the same hemisphere, which accumulate() does.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TDualQuat {
    using Component = T;

    TQuat<T> real{};                        ///< the rotation
    TQuat<T> dual{T(0), T(0), T(0), T(0)};  ///< half the translation times the rotation

    /// The identity: no rotation, no translation.
    constexpr TDualQuat() noexcept = default;
    constexpr TDualQuat(const TQuat<T>& realPart, const TQuat<T>& dualPart) noexcept : real(realPart), dual(dualPart) {}

    [[nodiscard]] static constexpr TDualQuat identity() noexcept { return {}; }
    /// The all-zero value: where a weighted sum starts (see accumulate()).
    [[nodiscard]] static constexpr TDualQuat zero() noexcept {
        return {TQuat<T>{T(0), T(0), T(0), T(0)}, TQuat<T>{T(0), T(0), T(0), T(0)}};
    }
    /// The rigid motion "rotate by the unit quaternion `rotation`, then translate".
    [[nodiscard]] static constexpr TDualQuat fromRotationTranslation(const TQuat<T>& rotation,
                                                                     const TVec3<T>& translation) noexcept {
        const TQuat<T> t{translation.x, translation.y, translation.z, T(0)};
        return {rotation, (t * rotation) * T(0.5)};
    }

    /// The rotation of a unit dual quaternion.
    [[nodiscard]] constexpr TQuat<T> rotation() const noexcept { return real; }
    /// The translation of a unit dual quaternion: 2 * (dual * conjugate(real)).xyz.
    [[nodiscard]] constexpr TVec3<T> translation() const noexcept {
        const TQuat<T> t = dual * conjugate(real);
        return {t.x + t.x, t.y + t.y, t.z + t.z};
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(real, dual); }

    friend constexpr bool operator==(const TDualQuat& a, const TDualQuat& b) noexcept {
        return a.real == b.real && a.dual == b.dual;
    }
};

using DualQuat = TDualQuat<f32>;
using DDualQuat = TDualQuat<f64>;

static_assert(sizeof(TDualQuat<f32>) == 32 && alignof(TDualQuat<f32>) == 16 && sizeof(TDualQuat<f64>) == 64);
static_assert(std::is_trivially_copyable_v<TDualQuat<f32>>);

/// The motion b followed by the motion a: (a.real * b.real, a.real * b.dual + a.dual * b.real).
template <Real T>
[[nodiscard]] constexpr TDualQuat<T> operator*(const TDualQuat<T>& a, const TDualQuat<T>& b) noexcept {
    return {a.real * b.real, (a.real * b.dual) + (a.dual * b.real)};
}
/// The inverse motion of a unit dual quaternion: both parts conjugated.
template <Real T> [[nodiscard]] constexpr TDualQuat<T> conjugate(const TDualQuat<T>& q) noexcept {
    return {conjugate(q.real), conjugate(q.dual)};
}

/// A unit dual quaternion from any non-degenerate one: both parts divided by |real|, then the
/// dual part made orthogonal to the real one (dual -= real * dot(real, dual)), which is what a
/// weighted sum loses. The identity when the real part is zero or not finite.
template <Real T> [[nodiscard]] constexpr TDualQuat<T> normalize(const TDualQuat<T>& q) noexcept {
    const T squared = lengthSquared(q.real);
    if (!(squared >= Constants<T>::minPositive) || !isFinite(squared)) {
        return {};
    }
    const T l = sqrt(squared);
    const TQuat<T> real{q.real.x / l, q.real.y / l, q.real.z / l, q.real.w / l};
    const TQuat<T> dual{q.dual.x / l, q.dual.y / l, q.dual.z / l, q.dual.w / l};
    const T along = dot(real, dual);
    return {real, {dual.x - real.x * along, dual.y - real.y * along, dual.z - real.z * along,
                   dual.w - real.w * along}};
}

/// `sum` plus `weight` times `q`, with `q` flipped into the hemisphere of `reference` first (q
/// and -q are the same motion, but they cancel in a sum). Start from TDualQuat::zero(), add every
/// influence with the same `reference` (the first influence does), then normalize().
template <Real T>
[[nodiscard]] constexpr TDualQuat<T> accumulate(const TDualQuat<T>& sum, const TDualQuat<T>& q, T weight,
                                                const TDualQuat<T>& reference) noexcept {
    const T signedWeight = T(0) > dot(q.real, reference.real) ? -weight : weight;
    return {sum.real + q.real * signedWeight, sum.dual + q.dual * signedWeight};
}

/// The point `p` moved by the unit dual quaternion: rotate(real, p) + translation().
template <Real T> [[nodiscard]] constexpr TVec3<T> transformPoint(const TDualQuat<T>& q, const TVec3<T>& p) noexcept {
    return rotate(q.real, p) + q.translation();
}
/// The direction `v` rotated by the unit dual quaternion (no translation).
template <Real T> [[nodiscard]] constexpr TVec3<T> transformVector(const TDualQuat<T>& q, const TVec3<T>& v) noexcept {
    return rotate(q.real, v);
}

template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TDualQuat<T>& a, const TDualQuat<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.real, b.real, absTolerance, relTolerance) &&
           nearlyEqual(a.dual, b.dual, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::DualQuat, "CySkalyr.DualQuat");
CY_STABLE_TYPE_NAME(cyskalyr::DDualQuat, "CySkalyr.DDualQuat");
