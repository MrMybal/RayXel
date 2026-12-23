// CySkalyr - linear/Transform.h
// Translation + rotation + scale: Transform (f32, 48 bytes), DTransform (f64, 80 bytes).
//
//   DTransform world{position, rotation, DVec3::one()};      // world space is f64 (LWC)
//   DTransform childWorld = world * DTransform(childLocal);  // parent * local
//   DVec3 p = transformPoint(world, DVec3(localPoint));
//
// Large world coordinates: the world transform of an entity is a DTransform (f64 translation AND
// rotation: an f32 quaternion has an angular error of about 6e-8 rad, i.e. 40 cm at the end of a
// planet-sized lever arm). Transform (f32) is for local space, bones, particles and everything
// expressed relative to the camera. lwc/WorldCoords.h converts between the two.
//
// Semantics: a point is scaled, then rotated, then translated:
//     transformPoint(t, p) = rotate(t.rotation, p * t.scale) + t.translation
// which is the matrix T * R * S (Mat4::fromTRS).
//
// Composition `parent * local` applies `local` first:
//     rotation    = parent.rotation * local.rotation
//     scale       = parent.scale * local.scale
//     translation = transformPoint(parent, local.translation)
// It equals the matrix product exactly when the parent's scale is uniform (or its rotation leaves
// the scaled axes aligned). With a non-uniform parent scale and a rotated child the true product
// has shear, which a Transform cannot hold: use Mat3x4 for such hierarchies.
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
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

template <Real T> struct TTransform {
    using Component = T;

    TQuat<T> rotation{};
    TVec3<T> translation{};
    TVec3<T> scale{T(1), T(1), T(1)};

    /// The identity.
    constexpr TTransform() noexcept = default;
    constexpr TTransform(const TVec3<T>& translationValue, const TQuat<T>& rotationValue,
                         const TVec3<T>& scaleValue = TVec3<T>::one()) noexcept
        : rotation(rotationValue), translation(translationValue), scale(scaleValue) {}
    /// Precision conversion (f32 <-> f64). Narrowing a world transform loses the large
    /// coordinates: use lwc/WorldCoords.h to go to camera-relative f32 instead.
    template <Real U>
    constexpr explicit TTransform(const TTransform<U>& other) noexcept
        : rotation(TQuat<T>(other.rotation)), translation(TVec3<T>(other.translation)), scale(TVec3<T>(other.scale)) {}

    [[nodiscard]] static constexpr TTransform identity() noexcept { return {}; }
    [[nodiscard]] static constexpr TTransform fromTranslation(const TVec3<T>& translationValue) noexcept {
        return {translationValue, TQuat<T>::identity()};
    }
    [[nodiscard]] static constexpr TTransform fromRotation(const TQuat<T>& rotationValue) noexcept {
        return {TVec3<T>::zero(), rotationValue};
    }
    [[nodiscard]] static constexpr TTransform fromScale(const TVec3<T>& scaleValue) noexcept {
        return {TVec3<T>::zero(), TQuat<T>::identity(), scaleValue};
    }

    /// T * R * S as a 4x4 matrix.
    [[nodiscard]] constexpr TMat4<T> toMat4() const noexcept { return TMat4<T>::fromTRS(translation, rotation, scale); }
    /// T * R * S as a 3x4 affine matrix.
    [[nodiscard]] constexpr TMat3x4<T> toMat3x4() const noexcept {
        return TMat3x4<T>::fromTRS(translation, rotation, scale);
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(rotation, translation, scale); }

    friend constexpr bool operator==(const TTransform& a, const TTransform& b) noexcept {
        return a.rotation == b.rotation && a.translation == b.translation && a.scale == b.scale;
    }

    constexpr TTransform& operator*=(const TTransform& local) noexcept { return *this = *this * local; }
};

static_assert(sizeof(TTransform<f32>) == 48 && alignof(TTransform<f32>) == 16);
static_assert(sizeof(TTransform<f64>) == 80 && alignof(TTransform<f64>) == 8);
static_assert(std::is_trivially_copyable_v<TTransform<f32>> && std::is_standard_layout_v<TTransform<f32>>);

// ---------------------------------------------------------------------------------------------------
// Applying a transform
// ---------------------------------------------------------------------------------------------------
/// The point p: scaled, rotated, then translated.
template <Real T> [[nodiscard]] constexpr TVec3<T> transformPoint(const TTransform<T>& t, const TVec3<T>& p) noexcept {
    return rotate(t.rotation, p * t.scale) + t.translation;
}
/// The vector v: scaled and rotated (no translation). Not normalised.
template <Real T> [[nodiscard]] constexpr TVec3<T> transformVector(const TTransform<T>& t, const TVec3<T>& v) noexcept {
    return rotate(t.rotation, v * t.scale);
}
/// The direction d: rotated only (scale and translation ignored). A unit vector stays unit.
template <Real T>
[[nodiscard]] constexpr TVec3<T> transformDirection(const TTransform<T>& t, const TVec3<T>& d) noexcept {
    return rotate(t.rotation, d);
}
/// The exact inverse of transformPoint, for any non-zero scale: un-translate, un-rotate, un-scale.
template <Real T>
[[nodiscard]] constexpr TVec3<T> inverseTransformPoint(const TTransform<T>& t, const TVec3<T>& p) noexcept {
    return inverseRotate(t.rotation, p - t.translation) / t.scale;
}
/// The exact inverse of transformVector.
template <Real T>
[[nodiscard]] constexpr TVec3<T> inverseTransformVector(const TTransform<T>& t, const TVec3<T>& v) noexcept {
    return inverseRotate(t.rotation, v) / t.scale;
}
/// The exact inverse of transformDirection.
template <Real T>
[[nodiscard]] constexpr TVec3<T> inverseTransformDirection(const TTransform<T>& t, const TVec3<T>& d) noexcept {
    return inverseRotate(t.rotation, d);
}

// ---------------------------------------------------------------------------------------------------
// Composition
// ---------------------------------------------------------------------------------------------------
/// parent * local: the transform that applies `local` first, then `parent` (see the file header
/// for the non-uniform scale caveat).
template <Real T>
[[nodiscard]] constexpr TTransform<T> operator*(const TTransform<T>& parent, const TTransform<T>& local) noexcept {
    return {transformPoint(parent, local.translation), parent.rotation * local.rotation, parent.scale * local.scale};
}
/// The transform u such that u * t == t * u == identity, when the scale is uniform. With a
/// non-uniform scale the true inverse is not a translation-rotation-scale transform: use
/// inverseTransformPoint() (always exact) or invert the matrix.
template <Real T> [[nodiscard]] constexpr TTransform<T> inverse(const TTransform<T>& t) noexcept {
    const TQuat<T> inverseRotation = conjugate(t.rotation);
    const TVec3<T> inverseScale = TVec3<T>::one() / t.scale;
    return {-(rotate(inverseRotation, t.translation) * inverseScale), inverseRotation, inverseScale};
}
/// `world` expressed relative to `parent`: the local transform such that parent * local == world, for
/// any non-zero parent scale (operator* and its caveat on non-uniform scales). The translations are
/// subtracted first: prefer it to inverse(parent) * world, which in f32 loses the digits of a pair
/// far from the origin and is wrong for a non-uniform parent scale.
template <Real T>
[[nodiscard]] constexpr TTransform<T> relativeTo(const TTransform<T>& world, const TTransform<T>& parent) noexcept {
    return {inverseTransformPoint(parent, world.translation), conjugate(parent.rotation) * world.rotation,
            world.scale / parent.scale};
}

/// Linear interpolation of translation and scale, normalised linear interpolation of the rotation
/// along the shortest arc.
template <Real T>
[[nodiscard]] constexpr TTransform<T> lerp(const TTransform<T>& a, const TTransform<T>& b, T t) noexcept {
    return {lerp(a.translation, b.translation, t), nlerp(a.rotation, b.rotation, t), lerp(a.scale, b.scale, t)};
}

template <Real T> [[nodiscard]] constexpr bool isNaN(const TTransform<T>& t) noexcept {
    return isNaN(t.rotation) || isNaN(t.translation) || isNaN(t.scale);
}
template <Real T> [[nodiscard]] constexpr bool isFinite(const TTransform<T>& t) noexcept {
    return isFinite(t.rotation) && isFinite(t.translation) && isFinite(t.scale);
}
/// Component-wise comparison (rotations q and -q are not nearly equal: compare with sameRotation
/// when the sign is irrelevant).
template <Real T>
[[nodiscard]] constexpr bool nearlyEqual(const TTransform<T>& a, const TTransform<T>& b,
                                         T absTolerance = Constants<T>::absTolerance,
                                         T relTolerance = Constants<T>::relTolerance) noexcept {
    return nearlyEqual(a.rotation, b.rotation, absTolerance, relTolerance) &&
           nearlyEqual(a.translation, b.translation, absTolerance, relTolerance) &&
           nearlyEqual(a.scale, b.scale, absTolerance, relTolerance);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Transform, "CySkalyr.Transform");
CY_STABLE_TYPE_NAME(cyskalyr::DTransform, "CySkalyr.DTransform");
