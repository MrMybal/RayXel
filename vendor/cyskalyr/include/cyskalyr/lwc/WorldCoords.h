// CySkalyr - lwc/WorldCoords.h
// Large world coordinates: world space in f64, rendering in f32 relative to the camera.
//
//   const DVec3 origin = cameraWorldPosition;                       // or a snapped origin, see below
//   Mat3x4 model = cameraRelativeMatrix(entityWorldTransform, origin);
//   Mat4 view = viewMatrix(Vec3::zero(), Quat(cameraRotation));     // no translation left
//   Aabb bounds = toCameraRelativeBounds(entityWorldBounds, origin); // conservative
//
// Why: with 1 unit = 1 cm, a 32-bit float resolves 1 cm only up to 168 km from the origin, and
// 0.1 mm only up to 1.3 km. An f64 resolves 0.1 mm up to 4.5e13 cm, about 3 astronomical units. So the
// simulation keeps positions in f64, and what reaches the GPU is the DIFFERENCE with an origin
// near the camera: the subtraction is made in f64, where it is exact or nearly so, and only the
// small result is rounded to f32.
//
// Two ways to choose the origin:
// - the camera position itself, every frame (simplest; the view matrix has no translation);
// - a floating origin snapped to a grid (snapOrigin): relative positions then stay valid across
//   frames and are moved by rebase() only when the camera leaves the cell. With a power-of-two
//   cell size the shifts are exactly representable: the only rounding of a rebase is that of
//   its result.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/core/detail/FloatBits.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"

namespace cyskalyr {

namespace detail {

/// The largest f32 that is <= value, and the smallest f32 that is >= value (finite `value` within
/// the f32 range).
[[nodiscard]] constexpr f32 narrowDown(f64 value) noexcept {
    const f32 nearest = narrowToF32(value);
    return static_cast<f64>(nearest) > value ? nextDown(nearest) : nearest;
}
[[nodiscard]] constexpr f32 narrowUp(f64 value) noexcept {
    const f32 nearest = narrowToF32(value);
    return value > static_cast<f64>(nearest) ? nextUp(nearest) : nearest;
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// World (f64) <-> camera-relative (f32)
// ---------------------------------------------------------------------------------------------------
/// world - origin, computed in f64 and rounded once to f32.
[[nodiscard]] constexpr Vec3 toCameraRelative(const DVec3& world, const DVec3& origin) noexcept {
    return Vec3(world - origin);
}
/// The inverse: origin + relative, in f64 (exact up to the rounding of the f64 sum).
[[nodiscard]] constexpr DVec3 toWorld(const Vec3& relative, const DVec3& origin) noexcept {
    return origin + DVec3(relative);
}

/// The world matrix with its translation made relative to `origin`: the model matrix to render
/// with. The linear part is rounded to f32, the translation is subtracted in f64 first.
[[nodiscard]] constexpr Mat3x4 toCameraRelative(const DMat3x4& world, const DVec3& origin) noexcept {
    return Mat3x4::fromMat3(Mat3(world.linear()), toCameraRelative(world.translation(), origin));
}
/// Same for an affine DMat4.
[[nodiscard]] constexpr Mat4 toCameraRelative(const DMat4& world, const DVec3& origin) noexcept {
    CY_ASSERT_MSG(world.isAffine(), "toCameraRelative: affine matrix required");
    return Mat4::fromMat3(Mat3(world.linear()), toCameraRelative(world.translation(), origin));
}
/// The world transform relative to `origin`, as an f32 transform (the rotation is renormalised
/// after narrowing).
[[nodiscard]] constexpr Transform toCameraRelative(const DTransform& world, const DVec3& origin) noexcept {
    return {toCameraRelative(world.translation, origin), normalize(Quat(world.rotation)), Vec3(world.scale)};
}
/// The model matrix of a world transform: its T * R * S matrix is built in f64, then made
/// relative and rounded (more accurate than building it from the narrowed transform).
[[nodiscard]] constexpr Mat3x4 cameraRelativeMatrix(const DTransform& world, const DVec3& origin) noexcept {
    return toCameraRelative(world.toMat3x4(), origin);
}

/// World-space bounds relative to `origin`, rounded OUTWARD: the f32 box contains every point of
/// the f64 box (a culling test on it never rejects something visible).
[[nodiscard]] constexpr Aabb toCameraRelativeBounds(const DAabb& world, const DVec3& origin) noexcept {
    if (world.isEmpty()) {
        return {};
    }
    const DVec3 lower = world.lower - origin;
    const DVec3 upper = world.upper - origin;
    return {{detail::narrowDown(lower.x), detail::narrowDown(lower.y), detail::narrowDown(lower.z)},
            {detail::narrowUp(upper.x), detail::narrowUp(upper.y), detail::narrowUp(upper.z)}};
}
/// A world-space sphere relative to `origin`: the radius is grown by the rounding of the centre
/// and rounded up, so the f32 sphere contains the f64 one.
[[nodiscard]] constexpr Sphere toCameraRelativeBounds(const DSphere& world, const DVec3& origin) noexcept {
    const DVec3 exact = world.center - origin;
    const Vec3 center(exact);
    return {center, detail::narrowUp(world.radius + distance(DVec3(center), exact))};
}
/// A world-space ray relative to `origin` (the direction is renormalised after narrowing).
[[nodiscard]] constexpr Ray toCameraRelative(const DRay& world, const DVec3& origin) noexcept {
    return {toCameraRelative(world.origin, origin), normalize(Vec3(world.direction))};
}
/// A camera-relative ray (a picking ray from screenRay(), for example) back in world space. The
/// direction is renormalised in f64.
[[nodiscard]] constexpr DRay toWorld(const Ray& relative, const DVec3& origin) noexcept {
    return {toWorld(relative.origin, origin), normalize(DVec3(relative.direction))};
}

// ---------------------------------------------------------------------------------------------------
// Floating origin
// ---------------------------------------------------------------------------------------------------
/// 2^16 cm = 655.36 m: an f32 position that far from the origin still resolves 0.08 mm.
inline constexpr f64 kDefaultOriginCell = 65536.0;

/// The grid point nearest to `position`, on a grid of step `cellSize` (> 0). With a power-of-two
/// cell size every grid point within 2^53 cells of the world origin is exactly representable.
[[nodiscard]] constexpr DVec3 snapOrigin(const DVec3& position, f64 cellSize = kDefaultOriginCell) noexcept {
    CY_ASSERT_MSG(cellSize > 0.0, "snapOrigin: the cell size must be positive");
    return {round(position.x / cellSize) * cellSize, round(position.y / cellSize) * cellSize,
            round(position.z / cellSize) * cellSize};
}
/// True when `position` is farther than `threshold` from `origin` along some axis: time to move
/// the origin.
[[nodiscard]] constexpr bool needsRebase(const DVec3& position, const DVec3& origin,
                                         f64 threshold = kDefaultOriginCell) noexcept {
    return maxComponent(abs(position - origin)) > threshold;
}
/// What to add to every f32 position relative to `oldOrigin` to make it relative to `newOrigin`:
/// oldOrigin - newOrigin, rounded to f32 (exact for snapped origins a few cells apart).
[[nodiscard]] constexpr Vec3 originShift(const DVec3& oldOrigin, const DVec3& newOrigin) noexcept {
    return Vec3(oldOrigin - newOrigin);
}
/// A position relative to `oldOrigin`, made relative to `newOrigin`. The sum is formed in f64 and
/// rounded once, so it is as accurate as converting the world position again.
[[nodiscard]] constexpr Vec3 rebase(const Vec3& relative, const DVec3& oldOrigin, const DVec3& newOrigin) noexcept {
    return Vec3(DVec3(relative) + (oldOrigin - newOrigin));
}

// ---------------------------------------------------------------------------------------------------
// Precision
// ---------------------------------------------------------------------------------------------------
/// Spacing, in world units (centimetres), of the f64 positions at `distance` from the world origin.
[[nodiscard]] constexpr f64 worldResolution(f64 distance) noexcept {
    return ulp(distance);
}
/// Spacing, in world units, of the f32 positions at `distance` from the rendering origin.
[[nodiscard]] constexpr f32 relativeResolution(f32 distance) noexcept {
    return ulp(distance);
}
/// Largest distance from the origin at which positions are still resolved to `resolution` world
/// units or better, in f64 (maxWorldDistance(0.01) is about 4.5e13 cm = 3 astronomical units)
/// and in f32.
[[nodiscard]] constexpr f64 maxWorldDistance(f64 resolution) noexcept {
    return resolution * 0x1.0p52;
}
[[nodiscard]] constexpr f32 maxRelativeDistance(f32 resolution) noexcept {
    return resolution * 0x1.0p23f;
}

} // namespace cyskalyr
