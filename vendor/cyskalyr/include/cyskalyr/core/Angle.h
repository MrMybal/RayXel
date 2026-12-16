// CySkalyr - Angle.h
// Angle helpers. Convention: every angle taken or returned as f32 / f64 by CySkalyr is in RADIANS.
// Degrees appear only in this header's conversions and in Rotator.
//
//   using namespace cyskalyr::literals;
//   f32 quarterTurn = 90.0_deg;                 // radians
//   f32 a = radians(45.0f);  f32 d = degrees(a);
//   f32 shortest = deltaAngle(from, to);        // in (-pi, pi]
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Scalar.h"

namespace cyskalyr {

/// Degrees to radians.
template <Real T> [[nodiscard]] constexpr T radians(T angleInDegrees) noexcept {
    return angleInDegrees * Constants<T>::degToRad;
}

/// Radians to degrees.
template <Real T> [[nodiscard]] constexpr T degrees(T angleInRadians) noexcept {
    return angleInRadians * Constants<T>::radToDeg;
}

/// `angle` (radians) wrapped into (-pi, pi].
template <Real T> [[nodiscard]] constexpr T wrapAngle(T angle) noexcept {
    const T pi = Constants<T>::pi;
    const T twoPi = Constants<T>::twoPi;
    if (angle > -pi && pi >= angle) {
        return angle; // exact for values already in range
    }
    T wrapped = fmod(angle, twoPi); // exact, in (-2pi, 2pi)
    if (wrapped > pi) {
        wrapped -= twoPi;
    } else if (-pi >= wrapped) {
        wrapped += twoPi;
    }
    return wrapped;
}

/// `angle` (radians) wrapped into [0, 2pi).
template <Real T> [[nodiscard]] constexpr T wrapAnglePositive(T angle) noexcept {
    const T twoPi = Constants<T>::twoPi;
    if (angle >= T(0) && twoPi > angle) {
        return angle;
    }
    T wrapped = fmod(angle, twoPi);
    if (T(0) > wrapped) {
        wrapped += twoPi;
    }
    return wrapped >= twoPi ? T(0) : wrapped; // guards a rounding up to 2 pi; keeps NaN
}

/// Shortest signed rotation from `from` to `to` (radians), in (-pi, pi].
template <Real T> [[nodiscard]] constexpr T deltaAngle(T from, T to) noexcept {
    return wrapAngle(to - from);
}

/// Interpolates from `from` to `to` along the shortest arc. The result is not wrapped.
template <Real T> [[nodiscard]] constexpr T lerpAngle(T from, T to, T t) noexcept {
    return from + deltaAngle(from, to) * t;
}

/// An angle in degrees wrapped into (-180, 180]. Exact: no rounding is involved.
template <Real T> [[nodiscard]] constexpr T wrapDegrees(T angle) noexcept {
    if (angle > T(-180) && T(180) >= angle) {
        return angle;
    }
    T wrapped = fmod(angle, T(360));
    if (wrapped > T(180)) {
        wrapped -= T(360);
    } else if (T(-180) >= wrapped) {
        wrapped += T(360);
    }
    return wrapped;
}

/// An angle in degrees wrapped into [0, 360). Exact.
template <Real T> [[nodiscard]] constexpr T wrapDegreesPositive(T angle) noexcept {
    if (angle >= T(0) && T(360) > angle) {
        return angle;
    }
    T wrapped = fmod(angle, T(360));
    if (T(0) > wrapped) {
        wrapped += T(360);
    }
    return wrapped >= T(360) ? T(0) : wrapped;
}

inline namespace literals {

/// 90.0_deg: an angle written in degrees, as f32 radians. The conversion is done in f64.
[[nodiscard]] constexpr f32 operator""_deg(long double value) noexcept {
    return static_cast<f32>(static_cast<f64>(value) * Constants<f64>::degToRad);
}
[[nodiscard]] constexpr f32 operator""_deg(unsigned long long value) noexcept {
    return static_cast<f32>(static_cast<f64>(value) * Constants<f64>::degToRad);
}

/// 1.5_rad: documents that a literal is an angle in radians (f32).
[[nodiscard]] constexpr f32 operator""_rad(long double value) noexcept {
    return static_cast<f32>(static_cast<f64>(value));
}
[[nodiscard]] constexpr f32 operator""_rad(unsigned long long value) noexcept {
    return static_cast<f32>(value);
}

} // namespace literals

} // namespace cyskalyr
