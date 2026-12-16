// CySkalyr - conventions/Screen.h
// Between the 3D scene and the pixels of a viewport: where a point lands on screen, and which
// ray a pixel sees (picking).
//
//   const Viewport viewport{0.0f, 0.0f, 1920.0f, 1080.0f};
//   const Mat4 viewProjection = projection * view;
//   const ScreenPoint p = worldToScreen(viewProjection, viewport, ClipSpaceY::Up, worldPoint);
//   if (p.inFront) { drawLabelAt(p.pixel); }
//
//   const Ray ray = screenRay(inverse(viewProjection), viewport, ClipSpaceY::Up, mousePixel);
//   const RayInterval hit = intersect(ray, box);                 // geom/Intersections.h
//
// Conventions:
// - PIXEL COORDINATES have their origin at the TOP-LEFT corner of the window, +x to the right, +y
//   DOWNWARD, as window systems, Direct3D, Vulkan and Metal report them. They are continuous: the
//   centre of the pixel of integer coordinates (i, j) is (i + 0.5, j + 0.5).
// - `clipY` is the ClipSpaceY the projection matrix was built with (conventions/Projection.h).
// - Depth is the reversed depth of the projections of this library: 1 on the near plane, 0 at
//   infinity or on the far plane.
// - With camera-relative rendering (lwc/WorldCoords.h) the matrices are relative to the camera:
//   the points given to worldToScreen() and the ray returned by screenRay() are camera-relative
//   too. toWorld(ray, cameraOrigin) brings the ray back to f64 world space.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/conventions/Projection.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Vec2.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"

namespace cyskalyr {

/// A rectangle of pixels: (x, y) is its top-left corner in window coordinates.
template <Real T> struct TViewport {
    using Component = T;

    T x{};
    T y{};
    T width{};
    T height{};

    constexpr TViewport() noexcept = default;
    constexpr TViewport(T left, T top, T widthValue, T heightValue) noexcept
        : x(left), y(top), width(widthValue), height(heightValue) {}

    /// width / height, the `aspect` argument of the projections.
    [[nodiscard]] constexpr T aspect() const noexcept { return width / height; }
    [[nodiscard]] constexpr TVec2<T> center() const noexcept {
        return {x + width * T(0.5), y + height * T(0.5)};
    }
    /// True for a pixel position inside the rectangle (left and top edges included).
    [[nodiscard]] constexpr bool contains(const TVec2<T>& pixel) const noexcept {
        return pixel.x >= x && pixel.y >= y && x + width > pixel.x && y + height > pixel.y;
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(x, y, width, height); }

    friend constexpr bool operator==(const TViewport& a, const TViewport& b) noexcept {
        return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height;
    }
};

using Viewport = TViewport<f32>;
using DViewport = TViewport<f64>;

/// Where a point of the scene lands on screen.
template <Real T> struct TScreenPoint {
    TVec2<T> pixel{};     ///< window coordinates; meaningful only when `inFront`
    T depth{};            ///< reversed depth: 1 on the near plane, 0 at infinity / on the far plane
    bool inFront = false; ///< false for a point behind the camera (or on its plane): nothing to draw

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return inFront; }
};

using ScreenPoint = TScreenPoint<f32>;
using DScreenPoint = TScreenPoint<f64>;

// ---------------------------------------------------------------------------------------------------
// Pixels <-> normalised device coordinates
// ---------------------------------------------------------------------------------------------------
/// The normalised device coordinates (x and y in [-1, 1] inside the viewport) of a pixel position.
template <Real T>
[[nodiscard]] constexpr TVec2<T> pixelToNdc(const TViewport<T>& viewport, ClipSpaceY clipY,
                                            const TVec2<T>& pixel) noexcept {
    CY_ASSERT_MSG(viewport.width > T(0) && viewport.height > T(0), "Viewport: the size must be positive");
    const T u = (pixel.x - viewport.x) / viewport.width;
    const T v = (pixel.y - viewport.y) / viewport.height;
    // Pixels grow downward: with +Y up in clip space the top row is y = +1.
    return {u * T(2) - T(1), clipY == ClipSpaceY::Up ? T(1) - v * T(2) : v * T(2) - T(1)};
}
/// The inverse of pixelToNdc().
template <Real T>
[[nodiscard]] constexpr TVec2<T> ndcToPixel(const TViewport<T>& viewport, ClipSpaceY clipY,
                                            const TVec2<T>& ndc) noexcept {
    const T u = (ndc.x + T(1)) * T(0.5);
    const T v = (clipY == ClipSpaceY::Up ? T(1) - ndc.y : ndc.y + T(1)) * T(0.5);
    return {viewport.x + u * viewport.width, viewport.y + v * viewport.height};
}

// ---------------------------------------------------------------------------------------------------
// Scene -> screen
// ---------------------------------------------------------------------------------------------------
/// The pixel and the depth of `point` seen through `viewProjection` (projection * view). The point
/// may land outside the viewport: test viewport.contains(result.pixel) if that matters.
template <Real T>
[[nodiscard]] constexpr TScreenPoint<T> worldToScreen(const TMat4<T>& viewProjection, const TViewport<T>& viewport,
                                                      ClipSpaceY clipY, const TVec3<T>& point) noexcept {
    const TVec4<T> clip = viewProjection * TVec4<T>{point, T(1)};
    if (!(clip.w > T(0))) {
        return {};
    }
    const TVec2<T> ndc{clip.x / clip.w, clip.y / clip.w};
    return {ndcToPixel(viewport, clipY, ndc), clip.z / clip.w, true};
}

// ---------------------------------------------------------------------------------------------------
// Screen -> scene
// ---------------------------------------------------------------------------------------------------
/// The point of the scene seen at `pixel` with the reversed depth `depth` (a value read back from
/// the depth buffer, for example). `depth` must be > 0 with the infinite projection (depth 0 is at
/// infinity: use screenRay() for a direction).
template <Real T>
[[nodiscard]] constexpr TVec3<T> screenToWorld(const TMat4<T>& inverseViewProjection, const TViewport<T>& viewport,
                                               ClipSpaceY clipY, const TVec2<T>& pixel, T depth) noexcept {
    const TVec2<T> ndc = pixelToNdc(viewport, clipY, pixel);
    const TVec4<T> h = inverseViewProjection * TVec4<T>{ndc.x, ndc.y, depth, T(1)};
    return h.xyz() / h.w;
}

/// The ray seen through `pixel`: it starts ON THE NEAR PLANE and goes away from the camera.
/// `inverseViewProjection` is inverse(projection * view). Works with every projection of
/// conventions/Projection.h: infinite far plane (the far end of the ray is a point at infinity),
/// finite far plane, and orthographic (all the rays are then parallel).
template <Real T>
[[nodiscard]] constexpr TRay<T> screenRay(const TMat4<T>& inverseViewProjection, const TViewport<T>& viewport,
                                          ClipSpaceY clipY, const TVec2<T>& pixel) noexcept {
    const TVec2<T> ndc = pixelToNdc(viewport, clipY, pixel);
    // Homogeneous points of the pixel on the near plane (depth 1) and at the far end (depth 0).
    const TVec4<T> nearPoint = inverseViewProjection * TVec4<T>{ndc.x, ndc.y, T(1), T(1)};
    const TVec4<T> farPoint = inverseViewProjection * TVec4<T>{ndc.x, ndc.y, T(0), T(1)};
    CY_ASSERT_MSG(nearPoint.w > T(0) && farPoint.w >= T(0), "screenRay: not the inverse of a view-projection matrix");
    // far / far.w - near / near.w, times near.w * far.w (> 0): stays finite when far.w is 0, which
    // is what the infinite projection gives.
    const TVec3<T> toward = farPoint.xyz() * nearPoint.w - nearPoint.xyz() * farPoint.w;
    return {nearPoint.xyz() / nearPoint.w, normalize(toward)};
}

} // namespace cyskalyr
