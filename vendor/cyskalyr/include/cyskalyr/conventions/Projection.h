// CySkalyr - conventions/Projection.h
// Camera orientation, view matrices and projections.
//
//   Quat cameraRotation = lookRotation(target - eye);
//   Mat4 view = viewMatrix(eye, cameraRotation);                 // world -> view
//   Mat4 proj = perspectiveReversedZ(radians(60.0f), 16.0f / 9.0f, 10.0f, ClipSpaceY::Up);
//   Vec3 ndc = projectPoint(proj * view, worldPoint);            // x, y in [-1, 1], depth in [0, 1]
//
// Conventions (docs/Conventions.md):
// - VIEW SPACE IS THE CAMERA'S OWN FRAME IN CYNGINE'S AXES: the camera looks along +X, +Y is to
//   its right, +Z is up. The view matrix is the plain rigid inverse of the camera transform: no
//   axis permutation is hidden in it. The projection does the permutation:
//       clip.x <- view.Y (right)      clip.y <- view.Z (up, or down)      clip.w <- view.X (depth)
// - REVERSED Z, depth range [0, 1]: the near plane maps to depth 1, infinity (or the far plane)
//   to depth 0. With a 32-bit float depth buffer this spreads the precision almost uniformly over
//   the distance, which large worlds need. Use a GREATER (or GREATER_EQUAL) depth test and clear
//   the depth buffer to 0.
// - The Y axis of clip space is an explicit argument, never a default: ClipSpaceY::Up for
//   Direct3D, Metal, WebGPU and Vulkan with a flipped (negative-height) viewport, ClipSpaceY::Down
//   for Vulkan's native clip space.
// - Field of view angles are in radians, distances in world units (centimetres).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"

#include "cysokl/diag/Assert.h"

namespace cyskalyr {

/// Direction of the +Y axis of clip space / normalised device coordinates.
enum class ClipSpaceY : u8 {
    Up = 0,   ///< +Y is the top of the screen: Direct3D, Metal, WebGPU, Vulkan with a flipped viewport
    Down = 1, ///< +Y is the bottom of the screen: Vulkan's native clip space
};

// ---------------------------------------------------------------------------------------------------
// Camera orientation
// ---------------------------------------------------------------------------------------------------
/// Rotation matrix whose columns are (forward, right, up): it takes +X onto `forward` and keeps
/// +Z as close to `up` as possible. `forward` need not be normalised but must be non-zero; when it
/// is parallel to `up`, an arbitrary perpendicular is used as the right vector.
template <Real T>
[[nodiscard]] constexpr TMat3<T> lookBasis(const TVec3<T>& forward, const TVec3<T>& up = TVec3<T>::up()) noexcept {
    const TVec3<T> f = normalize(forward);
    // Left-handed frame: right = up x forward, then up = forward x right.
    const TVec3<T> side = cross(up, f);
    // |up x f|^2 = |up|^2 sin^2(angle): degenerate when `forward` is (nearly) parallel to `up`.
    const bool degenerate = !(lengthSquared(side) > T(1.0e-12) * lengthSquared(up));
    const TVec3<T> r = normalize(degenerate ? anyPerpendicular(f) : side);
    return {f, r, cross(f, r)};
}
/// lookBasis() as a unit quaternion.
template <Real T>
[[nodiscard]] constexpr TQuat<T> lookRotation(const TVec3<T>& forward, const TVec3<T>& up = TVec3<T>::up()) noexcept {
    return normalize(toQuat(lookBasis(forward, up)));
}

// ---------------------------------------------------------------------------------------------------
// View matrices (world -> view; view space = the camera's frame, see the file header)
// ---------------------------------------------------------------------------------------------------
/// View matrix of a camera at `eye` with the unit rotation `rotation`: the inverse of the camera's
/// rigid world matrix. With camera-relative rendering (lwc/WorldCoords.h) pass a zero `eye`: the
/// view matrix is then a pure rotation.
template <Real T> [[nodiscard]] constexpr TMat4<T> viewMatrix(const TVec3<T>& eye, const TQuat<T>& rotation) noexcept {
    const TMat3<T> inverseRotation = transpose(TMat3<T>::fromQuat(rotation));
    return TMat4<T>::fromMat3(inverseRotation, -(inverseRotation * eye));
}
/// View matrix of a camera at `eye` looking at `target`.
template <Real T>
[[nodiscard]] constexpr TMat4<T> lookAt(const TVec3<T>& eye, const TVec3<T>& target,
                                        const TVec3<T>& up = TVec3<T>::up()) noexcept {
    const TMat3<T> inverseRotation = transpose(lookBasis(target - eye, up));
    return TMat4<T>::fromMat3(inverseRotation, -(inverseRotation * eye));
}

// ---------------------------------------------------------------------------------------------------
// Projections (view -> clip)
// ---------------------------------------------------------------------------------------------------
/// Vertical field of view of a frustum whose horizontal field of view is `horizontalFov`, for an
/// aspect ratio width / height.
template <Real T> [[nodiscard]] constexpr T verticalFovFromHorizontal(T horizontalFov, T aspect) noexcept {
    return T(2) * atan(tan(horizontalFov * T(0.5)) / aspect);
}
template <Real T> [[nodiscard]] constexpr T horizontalFovFromVertical(T verticalFov, T aspect) noexcept {
    return T(2) * atan(tan(verticalFov * T(0.5)) * aspect);
}

/// Perspective projection with reversed depth and NO far plane: depth is nearPlane / distance
/// (1 on the near plane, tending to 0 at infinity). `verticalFov` in radians, `aspect` = width /
/// height, `nearPlane` > 0 in world units.
template <Real T>
[[nodiscard]] constexpr TMat4<T> perspectiveReversedZ(T verticalFov, T aspect, T nearPlane, ClipSpaceY clipY) noexcept {
    CY_ASSERT_MSG(verticalFov > T(0) && Constants<T>::pi > verticalFov,
                  "perspective: the field of view must be in (0, pi)");
    CY_ASSERT_MSG(aspect > T(0) && nearPlane > T(0), "perspective: aspect and near plane must be positive");
    const T scaleY = T(1) / tan(verticalFov * T(0.5));
    const T scaleX = scaleY / aspect;
    const T signedScaleY = clipY == ClipSpaceY::Up ? scaleY : -scaleY;
    return TMat4<T>::fromRows({T(0), scaleX, T(0), T(0)}, {T(0), T(0), signedScaleY, T(0)},
                              {T(0), T(0), T(0), nearPlane}, {T(1), T(0), T(0), T(0)});
}
/// Perspective projection with reversed depth and a far plane: depth 1 on the near plane, 0 on
/// the far plane. Prefer the infinite version unless something needs the far clip.
template <Real T>
[[nodiscard]] constexpr TMat4<T> perspectiveReversedZ(T verticalFov, T aspect, T nearPlane, T farPlane,
                                                      ClipSpaceY clipY) noexcept {
    CY_ASSERT_MSG(verticalFov > T(0) && Constants<T>::pi > verticalFov,
                  "perspective: the field of view must be in (0, pi)");
    CY_ASSERT_MSG(aspect > T(0) && nearPlane > T(0) && farPlane > nearPlane,
                  "perspective: need 0 < near < far and aspect > 0");
    const T scaleY = T(1) / tan(verticalFov * T(0.5));
    const T scaleX = scaleY / aspect;
    const T signedScaleY = clipY == ClipSpaceY::Up ? scaleY : -scaleY;
    const T range = farPlane - nearPlane;
    return TMat4<T>::fromRows({T(0), scaleX, T(0), T(0)}, {T(0), T(0), signedScaleY, T(0)},
                              {-nearPlane / range, T(0), T(0), (nearPlane * farPlane) / range},
                              {T(1), T(0), T(0), T(0)});
}
/// Orthographic projection of a `width` x `height` box centred on the view axis, with reversed
/// depth: 1 on the near plane, 0 on the far plane.
template <Real T>
[[nodiscard]] constexpr TMat4<T> orthographicReversedZ(T width, T height, T nearPlane, T farPlane,
                                                       ClipSpaceY clipY) noexcept {
    CY_ASSERT_MSG(width > T(0) && height > T(0) && farPlane > nearPlane,
                  "orthographic: need positive sizes and near < far");
    const T scaleX = T(2) / width;
    const T scaleY = T(2) / height;
    const T signedScaleY = clipY == ClipSpaceY::Up ? scaleY : -scaleY;
    const T range = farPlane - nearPlane;
    return TMat4<T>::fromRows({T(0), scaleX, T(0), T(0)}, {T(0), T(0), signedScaleY, T(0)},
                              {T(-1) / range, T(0), T(0), farPlane / range}, {T(0), T(0), T(0), T(1)});
}

/// Distance along the view axis of a depth value written by the infinite perspectiveReversedZ:
/// nearPlane / depth (infinite for depth 0).
template <Real T> [[nodiscard]] constexpr T viewDistanceFromReversedDepth(T depth, T nearPlane) noexcept {
    return nearPlane / depth;
}
/// Same for the projection with a far plane: near * far / (near + depth * (far - near)).
template <Real T> [[nodiscard]] constexpr T viewDistanceFromReversedDepth(T depth, T nearPlane, T farPlane) noexcept {
    return (nearPlane * farPlane) / (nearPlane + depth * (farPlane - nearPlane));
}

} // namespace cyskalyr
