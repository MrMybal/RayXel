// CySkalyr - extra/Curves.h
// Stateless curves: easing functions for animation and UI, and Bezier / Hermite / Catmull-Rom
// splines for paths.
//
//   f32 k = easeOutCubic(t);                              // t in [0, 1] -> [0, 1], fast then slow
//   Vec3 p = bezierCubic(p0, p1, p2, p3, t);              // t in [0, 1]
//   Vec3 q = catmullRom(previous, from, to, next, t);     // passes through `from` and `to`
//   Vec3 v = bezierCubicDerivative(p0, p1, p2, p3, t);    // velocity (per unit of t)
//
// Easing: every function maps 0 to 0 and 1 to 1 exactly and expects t in [0, 1] (clamp first if
// needed: saturate(t)). "In" starts slowly, "Out" ends slowly, "InOut" does both; for every family
//   easeOutX(t)   = 1 - easeInX(1 - t)
//   easeInOutX(t) = easeInX(2t) / 2 for t < 1/2, then 1 - easeInX(2 - 2t) / 2
// Back and Elastic overshoot outside [0, 1] by design.
//
// Splines work on any type with +, - and multiplication by a scalar: f32, f64, Vec2, Vec3, Vec4.
// Deterministic like the rest of the library (CySkalyr's own sin / cos / pow / sqrt).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"

namespace cyskalyr {

namespace detail {

/// easeOut and easeInOut of a family, from its easeIn.
template <Real T, typename EaseIn> [[nodiscard]] constexpr T easeOutOf(EaseIn in, T t) noexcept {
    return T(1) - in(T(1) - t);
}
template <Real T, typename EaseIn> [[nodiscard]] constexpr T easeInOutOf(EaseIn in, T t) noexcept {
    return T(0.5) > t ? in(T(2) * t) * T(0.5) : T(1) - in(T(2) - T(2) * t) * T(0.5);
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Easing: polynomial families (t^2, t^3, t^4, t^5)
// ---------------------------------------------------------------------------------------------------
template <Real T> [[nodiscard]] constexpr T easeInQuad(T t) noexcept {
    return t * t;
}
template <Real T> [[nodiscard]] constexpr T easeOutQuad(T t) noexcept {
    return detail::easeOutOf(easeInQuad<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutQuad(T t) noexcept {
    return detail::easeInOutOf(easeInQuad<T>, t);
}

template <Real T> [[nodiscard]] constexpr T easeInCubic(T t) noexcept {
    return t * t * t;
}
template <Real T> [[nodiscard]] constexpr T easeOutCubic(T t) noexcept {
    return detail::easeOutOf(easeInCubic<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutCubic(T t) noexcept {
    return detail::easeInOutOf(easeInCubic<T>, t);
}

template <Real T> [[nodiscard]] constexpr T easeInQuart(T t) noexcept {
    return (t * t) * (t * t);
}
template <Real T> [[nodiscard]] constexpr T easeOutQuart(T t) noexcept {
    return detail::easeOutOf(easeInQuart<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutQuart(T t) noexcept {
    return detail::easeInOutOf(easeInQuart<T>, t);
}

template <Real T> [[nodiscard]] constexpr T easeInQuint(T t) noexcept {
    return (t * t) * (t * t) * t;
}
template <Real T> [[nodiscard]] constexpr T easeOutQuint(T t) noexcept {
    return detail::easeOutOf(easeInQuint<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutQuint(T t) noexcept {
    return detail::easeInOutOf(easeInQuint<T>, t);
}

// ---------------------------------------------------------------------------------------------------
// Easing: sine, exponential, circular
// ---------------------------------------------------------------------------------------------------
/// 1 - cos(t * pi / 2), written 2 * sin^2(t * pi / 4) so that it is exactly 1 at t = 1.
template <Real T> [[nodiscard]] constexpr T easeInSine(T t) noexcept {
    if (t == T(1)) {
        return T(1);
    }
    const T s = sin(t * Constants<T>::quarterPi);
    return T(2) * s * s;
}
template <Real T> [[nodiscard]] constexpr T easeOutSine(T t) noexcept {
    return detail::easeOutOf(easeInSine<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutSine(T t) noexcept {
    return detail::easeInOutOf(easeInSine<T>, t);
}

/// 2^(10 (t - 1)), shifted and scaled so that it is exactly 0 at t = 0 and 1 at t = 1.
template <Real T> [[nodiscard]] constexpr T easeInExpo(T t) noexcept {
    if (t == T(0)) {
        return T(0);
    }
    const T start = T(1) / T(1024); // 2^-10, the raw value at t = 0
    return (exp(T(10) * (t - T(1)) * Constants<T>::ln2) - start) / (T(1) - start);
}
template <Real T> [[nodiscard]] constexpr T easeOutExpo(T t) noexcept {
    return detail::easeOutOf(easeInExpo<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutExpo(T t) noexcept {
    return detail::easeInOutOf(easeInExpo<T>, t);
}

/// 1 - sqrt(1 - t^2): a quarter of a circle.
template <Real T> [[nodiscard]] constexpr T easeInCirc(T t) noexcept {
    return T(1) - sqrt((max)(T(0), T(1) - t * t));
}
template <Real T> [[nodiscard]] constexpr T easeOutCirc(T t) noexcept {
    return detail::easeOutOf(easeInCirc<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutCirc(T t) noexcept {
    return detail::easeInOutOf(easeInCirc<T>, t);
}

// ---------------------------------------------------------------------------------------------------
// Easing: back (overshoot), elastic (oscillation), bounce
// ---------------------------------------------------------------------------------------------------
/// Pulls back below 0 before going forward: t^2 ((s + 1) t - s) with s = 1.70158 (10 % overshoot),
/// written t^2 (t + s (t - 1)) so that it is exactly 1 at t = 1.
template <Real T> [[nodiscard]] constexpr T easeInBack(T t) noexcept {
    const T s = T(1.70158);
    return t * t * (t + s * (t - T(1)));
}
template <Real T> [[nodiscard]] constexpr T easeOutBack(T t) noexcept {
    return detail::easeOutOf(easeInBack<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutBack(T t) noexcept {
    return detail::easeInOutOf(easeInBack<T>, t);
}

/// A sine of growing amplitude: -2^(10 (t - 1)) sin((t - 1.075) 2 pi / 0.3), exact at both ends.
template <Real T> [[nodiscard]] constexpr T easeInElastic(T t) noexcept {
    if (t == T(0) || t == T(1)) {
        return t;
    }
    const T period = T(0.3);
    return -exp(T(10) * (t - T(1)) * Constants<T>::ln2) *
           sin((t - T(1) - period / T(4)) * Constants<T>::twoPi / period);
}
template <Real T> [[nodiscard]] constexpr T easeOutElastic(T t) noexcept {
    return detail::easeOutOf(easeInElastic<T>, t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutElastic(T t) noexcept {
    return detail::easeInOutOf(easeInElastic<T>, t);
}

/// A ball dropped on the floor: four parabolic arcs of decreasing height.
template <Real T> [[nodiscard]] constexpr T easeOutBounce(T t) noexcept {
    const T n = T(7.5625);
    const T d = T(2.75);
    if (t == T(1)) {
        return T(1);
    }
    if (T(1) / d > t) {
        return n * t * t;
    }
    if (T(2) / d > t) {
        const T u = t - T(1.5) / d;
        return n * u * u + T(0.75);
    }
    if (T(2.5) / d > t) {
        const T u = t - T(2.25) / d;
        return n * u * u + T(0.9375);
    }
    const T u = t - T(2.625) / d;
    return n * u * u + T(0.984375);
}
template <Real T> [[nodiscard]] constexpr T easeInBounce(T t) noexcept {
    return T(1) - easeOutBounce(T(1) - t);
}
template <Real T> [[nodiscard]] constexpr T easeInOutBounce(T t) noexcept {
    return detail::easeInOutOf(easeInBounce<T>, t);
}

// ---------------------------------------------------------------------------------------------------
// Bezier curves (control points p0 .. pn; the curve starts at p0 and ends at pn)
// ---------------------------------------------------------------------------------------------------
/// Quadratic Bezier: (1-t)^2 p0 + 2 (1-t) t p1 + t^2 p2.
template <typename V, Real T>
[[nodiscard]] constexpr V bezierQuadratic(const V& p0, const V& p1, const V& p2, T t) noexcept {
    const T s = T(1) - t;
    return p0 * (s * s) + p1 * (T(2) * s * t) + p2 * (t * t);
}
/// Its derivative with respect to t: 2 (1-t) (p1 - p0) + 2 t (p2 - p1).
template <typename V, Real T>
[[nodiscard]] constexpr V bezierQuadraticDerivative(const V& p0, const V& p1, const V& p2, T t) noexcept {
    return (p1 - p0) * (T(2) * (T(1) - t)) + (p2 - p1) * (T(2) * t);
}
/// Cubic Bezier: (1-t)^3 p0 + 3 (1-t)^2 t p1 + 3 (1-t) t^2 p2 + t^3 p3.
template <typename V, Real T>
[[nodiscard]] constexpr V bezierCubic(const V& p0, const V& p1, const V& p2, const V& p3, T t) noexcept {
    const T s = T(1) - t;
    return (p0 * (s * s * s) + p1 * (T(3) * s * s * t)) + (p2 * (T(3) * s * t * t) + p3 * (t * t * t));
}
/// Its derivative: 3 (1-t)^2 (p1 - p0) + 6 (1-t) t (p2 - p1) + 3 t^2 (p3 - p2).
template <typename V, Real T>
[[nodiscard]] constexpr V bezierCubicDerivative(const V& p0, const V& p1, const V& p2, const V& p3, T t) noexcept {
    const T s = T(1) - t;
    return (p1 - p0) * (T(3) * s * s) + (p2 - p1) * (T(6) * s * t) + (p3 - p2) * (T(3) * t * t);
}

// ---------------------------------------------------------------------------------------------------
// Hermite and Catmull-Rom splines
// ---------------------------------------------------------------------------------------------------
/// Cubic Hermite: from p0 with derivative m0 (at t = 0) to p1 with derivative m1 (at t = 1).
template <typename V, Real T>
[[nodiscard]] constexpr V hermite(const V& p0, const V& m0, const V& p1, const V& m1, T t) noexcept {
    const T t2 = t * t;
    const T t3 = t2 * t;
    return (p0 * ((T(2) * t3 - T(3) * t2) + T(1)) + m0 * ((t3 - T(2) * t2) + t)) +
           (p1 * (T(3) * t2 - T(2) * t3) + m1 * (t3 - t2));
}
/// Its derivative with respect to t.
template <typename V, Real T>
[[nodiscard]] constexpr V hermiteDerivative(const V& p0, const V& m0, const V& p1, const V& m1, T t) noexcept {
    const T t2 = t * t;
    return (p0 * (T(6) * t2 - T(6) * t) + m0 * ((T(3) * t2 - T(4) * t) + T(1))) +
           (p1 * (T(6) * t - T(6) * t2) + m1 * (T(3) * t2 - T(2) * t));
}
/// Uniform Catmull-Rom: the curve from p1 (t = 0) to p2 (t = 1) of the spline through
/// p0, p1, p2, p3. Its derivative is (p2 - p0) / 2 at p1 and (p3 - p1) / 2 at p2, so consecutive
/// segments join smoothly.
template <typename V, Real T>
[[nodiscard]] constexpr V catmullRom(const V& p0, const V& p1, const V& p2, const V& p3, T t) noexcept {
    return hermite(p1, (p2 - p0) * T(0.5), p2, (p3 - p1) * T(0.5), t);
}
/// Its derivative with respect to t.
template <typename V, Real T>
[[nodiscard]] constexpr V catmullRomDerivative(const V& p0, const V& p1, const V& p2, const V& p3, T t) noexcept {
    return hermiteDerivative(p1, (p2 - p0) * T(0.5), p2, (p3 - p1) * T(0.5), t);
}

} // namespace cyskalyr
