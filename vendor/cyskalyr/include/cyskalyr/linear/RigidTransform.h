// CySkalyr - linear/RigidTransform.h
// Rotation + translation, no scale: RigidTransform (f32, 32 bytes), DRigidTransform (f64, 56 bytes).
//
//   RigidTransform jointFrame{Vec3{0.0f, 0.0f, 40.0f}, Quat::fromAxisAngle(Vec3::up(), 0.5f)};
//   RigidTransform jointInWorld = bodyPose * jointFrame;          // parent * local
//   Vec3 anchor = transformPoint(jointInWorld, Vec3::zero());
//   RigidTransform back = relativeTo(jointInWorld, bodyPose);     // jointFrame again
//
// The pose of something that does not stretch: a rigid body, a joint frame, the offset of a shape
// in a compound, a tracked device, a moving platform. Without a scale the algebra is closed and
// exact in form: `parent * local` is the true product, inverse() is the true inverse, and a pose
// costs 32 bytes where a Transform costs 48.
//
// Semantics: a point is rotated, then translated:
//     transformPoint(t, p) = rotate(t.rotation, p) + t.translation
// which is the matrix T * R (Mat3x4::fromMat3(Mat3::fromQuat(rotation), translation)).
//
// The rotation is expected to be a unit quaternion and no function here renormalises it: a
// product of rotations drifts from unit length by one rounding at a time, and the caller that
// chains thousands of them (an integrator) calls normalized() where it chooses to pay for it.
//
// World space: a body whose position is in f64 and whose rotation is in f32 is a
// WorldRigidTransform (lwc/WorldRigidTransform.h); DRigidTransform keeps both in f64, for frames
// whose lever arm is large (a platform the size of a planet).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TRigidTransform {
    using Component = T;

    TQuat<T> rotation{};
    TVec3<T> translation{};

    /// The identity.
    constexpr TRigidTransform() noexcept = default;
    constexpr TRigidTransform(const TVec3<T>& translationValue, const TQuat<T>& rotationValue) noexcept
        : rotation(rotationValue), translation(translationValue) {}
    /// Precision conversion (f32 <-> f64). The rotation is converted component by component and
    /// not renormalised. Narrowing a world pose loses the large coordinates: see
    /// lwc/WorldRigidTransform.h for a world position with an f32 rotation.
    template <Real U>
    constexpr explicit TRigidTransform(const TRigidTransform<U>& other) noexcept
        : rotation(TQuat<T>(other.rotation)), translation(TVec3<T>(other.translation)) {}

    [[nodiscard]] static constexpr TRigidTransform identity() noexcept { return {}; }
    [[nodiscard]] static constexpr TRigidTransform fromTranslation(const TVec3<T>& translationValue) noexcept {
        return {translationValue, TQuat<T>::identity()};
    }
    [[nodiscard]] static constexpr TRigidTransform fromRotation(const TQuat<T>& rotationValue) noexcept {
        return {TVec3<T>::zero(), rotationValue};
    }

    /// The same placement with a scale of one.
    [[nodiscard]] constexpr TTransform<T> toTransform() const noexcept { return {translation, rotation}; }
    /// T * R as a 4x4 matrix.
    [[nodiscard]] constexpr TMat4<T> toMat4() const noexcept {
        return TMat4<T>::fromMat3(TMat3<T>::fromQuat(rotation), translation);
    }
    /// T * R as a 3x4 affine matrix.
    [[nodiscard]] constexpr TMat3x4<T> toMat3x4() const noexcept {
        return TMat3x4<T>::fromMat3(TMat3<T>::fromQuat(rotation), translation);
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(rotation, translation); }

    friend constexpr bool operator==(const TRigidTransform& a, const TRigidTransform& b) noexcept {
        return a.rotation == b.rotation && a.translation == b.translation;
    }

    constexpr TRigidTransform& operator*=(const TRigidTransform& local) noexcept { return *this = *this * local; }
};

static_assert(sizeof(TRigidTransform<f32>) == 32 && alignof(TRigidTransform<f32>) == 16);
static_assert(sizeof(TRigidTransform<f64>) == 56 && alignof(TRigidTransform<f64>) == 8);
static_assert(std::is_trivially_copyable_v<TRigidTransform<f32>> && std::is_standard_layout_v<TRigidTransform<f32>>);

// ---------------------------------------------------------------------------------------------------
// Applying a rigid transform
// ---------------------------------------------------------------------------------------------------
/// The point p: rotated, then translated.
template <Real T>
[[nodiscard]] constexpr TVec3<T> transformPoint(const TRigidTransform<T>& t, const TVec3<T>& p) noexcept {
    return rotate(t.rotation, p) + t.translation;
}
/// The direction or vector d: rotated only. Its length is kept.
template <Real T>
[[nodiscard]] constexpr TVec3<T> transformDirection(const TRigidTransform<T>& t, const TVec3<T>& d) noexcept {
    return rotate(t.rotation, d);
}
/// The inverse of transformPoint: un-translate, then un-rotate.
template <Real T>
[[nodiscard]] constexpr TVec3<T> inverseTransformPoint(const TRigidTransform<T>& t, const TVec3<T>& p) noexcept {
    return inverseRotate(t.rotation, p - t.translation);
}
/// The inverse of transformDirection.
template <Real T>
[[nodiscard]] constexpr TVec3<T> inverseTransformDirection(const TRigidTransform<T>& t, const TVec3<T>& d) noexcept {
    return inverseRotate(t.rotation, d);
}

// ---------------------------------------------------------------------------------------------------
// Composition
// ---------------------------------------------------------------------------------------------------
/// parent * local: the transform that applies `local` first, then `parent`. The rotation is the
/// plain product of the two quaternions (not renormalised).
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> operator*(const TRigidTransform<T>& parent,
                                                     const TRigidTransform<T>& local) noexcept {
    return {transformPoint(parent, local.translation), parent.rotation * local.rotation};
}
/// The transform u such that u * t == t * u == identity (up to rounding): the conjugate rotation,
/// and the translation taken back through it.
template <Real T> [[nodiscard]] constexpr TRigidTransform<T> inverse(const TRigidTransform<T>& t) noexcept {
    const TQuat<T> inverseRotation = conjugate(t.rotation);
    return {-rotate(inverseRotation, t.translation), inverseRotation};
}
/// `world` expressed relative to `parent`: the local transform such that parent * local == world.
/// The two translations are subtracted first, so two poses that are close to each other and far
/// from the origin keep the precision of their difference (inverse(parent) * world would not).
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> relativeTo(const TRigidTransform<T>& world,
                                                      const TRigidTransform<T>& parent) noexcept {
    return {inverseTransformPoint(parent, world.translation), conjugate(parent.rotation) * world.rotation};
}
/// The same transform with its rotation brought back to unit length (requires a non-zero, finite
/// rotation): what an integrator calls after its products.
template <Real T> [[nodiscard]] constexpr TRigidTransform<T> normalized(const TRigidTransform<T>& t) noexcept {
    return {t.translation, normalize(t.rotation)};
}
/// normalized(t), with `fallback` as the rotation when the rotation of `t` has no direction (zero,
/// subnormal, infinite or NaN): for poses that come from data.
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> normalizedOr(const TRigidTransform<T>& t,
                                                        const TQuat<T>& fallback = TQuat<T>::identity()) noexcept {
    return {t.translation, normalizeOr(t.rotation, fallback)};
}
/// The same with a tolerance: `fallback` when the length of the rotation is not greater than
/// `minLength`.
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> normalizedOr(const TRigidTransform<T>& t, const TQuat<T>& fallback,
                                                        T minLength) noexcept {
    return {t.translation, normalizeOr(t.rotation, fallback, minLength)};
}

/// The translation and rotation of a transform, its scale dropped: what a rigid body keeps of the
/// placement of an entity. The points of the two only agree where the scale was one.
template <Real T> [[nodiscard]] constexpr TRigidTransform<T> rigidPart(const TTransform<T>& t) noexcept {
    return {t.translation, t.rotation};
}

/// Linear interpolation of the translation, normalised linear interpolation of the rotation along
/// the shortest arc.
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> lerp(const TRigidTransform<T>& a, const TRigidTransform<T>& b, T t) noexcept {
    return {lerp(a.translation, b.translation, t), nlerp(a.rotation, b.rotation, t)};
}

template <Real T> [[nodiscard]] constexpr bool isNaN(const TRigidTransform<T>& t) noexcept {
    return isNaN(t.rotation) || isNaN(t.translation);
}
template <Real T> [[nodiscard]] constexpr bool isFinite(const TRigidTransform<T>& t) noexcept {
    return isFinite(t.rotation) && isFinite(t.translation);
}
/// Component-wise comparison (rotations q and -q are not nearly equal: compare with sameRotation
/// when the sign is irrelevant).
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TRigidTransform<T>& a, const TRigidTransform<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.rotation, b.rotation, absTolerance, relTolerance) &&
           nearlyEqual(a.translation, b.translation, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::RigidTransform, "CySkalyr.RigidTransform");
CY_STABLE_TYPE_NAME(cyskalyr::DRigidTransform, "CySkalyr.DRigidTransform");
