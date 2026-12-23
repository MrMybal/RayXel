// CySkalyr - linear/Rotator.h
// Pitch / yaw / roll in DEGREES: the human-facing rotation type (editing, display, serialisation).
//
//   Rotator r = Rotator::fromDegrees(10.0f, 90.0f, 0.0f);   // pitch, yaw, roll
//   Quat q = toQuat(r);                                      // compute with quaternions
//   Rotator back = toRotator(q);
//
// Rotator is the ONLY type of CySkalyr that stores degrees: everywhere else an angle is in
// radians. It is built through named factories (fromDegrees / fromRadians) so that the unit is
// visible at every call site. Degrees keep human values exact (90 stays 90) and keep the winding
// (720 is not 0) until normalized() is called.
//
// Meaning, in Cyngine's frame (+X forward, +Y right, +Z up), identical to Unreal's FRotator:
//   yaw   > 0  turns right   (rotation about +Z, forward goes toward +Y)
//   pitch > 0  raises the nose (rotation about +Y, forward goes toward +Z)
//   roll  > 0  rolls clockwise seen from behind (rotation about +X, the right side goes down)
// Order: roll first, then pitch, then yaw:
//   R = Rz(yaw) * Ry(-pitch) * Rx(-roll)      (Rx, Ry, Rz as in Mat3.h)
// The forward vector is (cos(yaw) cos(pitch), sin(yaw) cos(pitch), sin(pitch)).
//
// Conversions are exact for the cardinal angles: the sines and cosines are taken in degrees
// (sinCosDegrees), so a yaw of 180 degrees gives the quaternion (0, 0, 1, 0) exactly.
// At pitch = +-90 degrees yaw and roll turn about the same axis (gimbal lock): toRotator() then
// returns roll = 0 and puts the whole turn in yaw.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Angle.h"
#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

struct Rotator {
    f32 pitch = 0.0f; ///< degrees; positive raises the nose
    f32 yaw = 0.0f;   ///< degrees; positive turns right
    f32 roll = 0.0f;  ///< degrees; positive rolls clockwise seen from behind

    /// No rotation.
    constexpr Rotator() noexcept = default;

    [[nodiscard]] static constexpr Rotator zero() noexcept { return {}; }
    [[nodiscard]] static constexpr Rotator fromDegrees(f32 pitchDegrees, f32 yawDegrees, f32 rollDegrees) noexcept {
        return Rotator(pitchDegrees, yawDegrees, rollDegrees);
    }
    [[nodiscard]] static constexpr Rotator fromRadians(f32 pitchRadians, f32 yawRadians, f32 rollRadians) noexcept {
        return Rotator(cyskalyr::degrees(pitchRadians), cyskalyr::degrees(yawRadians), cyskalyr::degrees(rollRadians));
    }

    [[nodiscard]] constexpr f32 pitchRadians() const noexcept { return cyskalyr::radians(pitch); }
    [[nodiscard]] constexpr f32 yawRadians() const noexcept { return cyskalyr::radians(yaw); }
    [[nodiscard]] constexpr f32 rollRadians() const noexcept { return cyskalyr::radians(roll); }

    /// Every angle wrapped into (-180, 180]. Exact.
    [[nodiscard]] constexpr Rotator normalized() const noexcept {
        return Rotator(wrapDegrees(pitch), wrapDegrees(yaw), wrapDegrees(roll));
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(pitch, yaw, roll); }

    /// Exact comparison of the three angles: 0 and 360 degrees are different Rotators (compare
    /// normalized() values, or the quaternions, to compare rotations).
    friend constexpr bool operator==(const Rotator& a, const Rotator& b) noexcept {
        return a.pitch == b.pitch && a.yaw == b.yaw && a.roll == b.roll;
    }

    friend constexpr Rotator operator+(const Rotator& a, const Rotator& b) noexcept {
        return Rotator(a.pitch + b.pitch, a.yaw + b.yaw, a.roll + b.roll);
    }
    friend constexpr Rotator operator-(const Rotator& a, const Rotator& b) noexcept {
        return Rotator(a.pitch - b.pitch, a.yaw - b.yaw, a.roll - b.roll);
    }
    friend constexpr Rotator operator-(const Rotator& a) noexcept { return Rotator(-a.pitch, -a.yaw, -a.roll); }
    friend constexpr Rotator operator*(const Rotator& a, f32 scalar) noexcept {
        return Rotator(a.pitch * scalar, a.yaw * scalar, a.roll * scalar);
    }
    constexpr Rotator& operator+=(const Rotator& other) noexcept { return *this = *this + other; }
    constexpr Rotator& operator-=(const Rotator& other) noexcept { return *this = *this - other; }

  private:
    constexpr Rotator(f32 pitchDegrees, f32 yawDegrees, f32 rollDegrees) noexcept
        : pitch(pitchDegrees), yaw(yawDegrees), roll(rollDegrees) {}
};

static_assert(sizeof(Rotator) == 12 && alignof(Rotator) == 4);
static_assert(std::is_trivially_copyable_v<Rotator> && std::is_standard_layout_v<Rotator>);

namespace detail {

/// The quaternion Rz(yaw) * Ry(-pitch) * Rx(-roll) from the sines and cosines of the half angles.
template <Real T>
[[nodiscard]] constexpr TQuat<T> quatFromHalfAngles(const SinCos<T>& pitch, const SinCos<T>& yaw,
                                                    const SinCos<T>& roll) noexcept {
    return {(roll.cos * pitch.sin) * yaw.sin - (roll.sin * pitch.cos) * yaw.cos,
            -((roll.cos * pitch.sin) * yaw.cos) - (roll.sin * pitch.cos) * yaw.sin,
            (roll.cos * pitch.cos) * yaw.sin - (roll.sin * pitch.sin) * yaw.cos,
            (roll.cos * pitch.cos) * yaw.cos + (roll.sin * pitch.sin) * yaw.sin};
}

} // namespace detail

/// The rotation as a unit quaternion (f32 arithmetic).
[[nodiscard]] constexpr Quat toQuat(const Rotator& r) noexcept {
    return detail::quatFromHalfAngles(sinCosDegrees(r.pitch * 0.5f), sinCosDegrees(r.yaw * 0.5f),
                                      sinCosDegrees(r.roll * 0.5f));
}
/// The rotation as a unit f64 quaternion (the angles are widened before any computation).
[[nodiscard]] constexpr DQuat toDQuat(const Rotator& r) noexcept {
    return detail::quatFromHalfAngles(sinCosDegrees(static_cast<f64>(r.pitch) * 0.5),
                                      sinCosDegrees(static_cast<f64>(r.yaw) * 0.5),
                                      sinCosDegrees(static_cast<f64>(r.roll) * 0.5));
}
/// The rotation matrix Rz(yaw) * Ry(-pitch) * Rx(-roll).
[[nodiscard]] constexpr Mat3 toMat3(const Rotator& r) noexcept {
    return Mat3::fromQuat(toQuat(r));
}
/// Where the rotation takes +X: (cos(yaw) cos(pitch), sin(yaw) cos(pitch), sin(pitch)). The roll
/// does not move the forward vector.
[[nodiscard]] constexpr Vec3 forwardVector(const Rotator& r) noexcept {
    const SinCos<f32> pitch = sinCosDegrees(r.pitch);
    const SinCos<f32> yaw = sinCosDegrees(r.yaw);
    return {yaw.cos * pitch.cos, yaw.sin * pitch.cos, pitch.sin};
}

namespace detail {

/// Radians in [-pi, pi] to f32 degrees in (-180, 180]: atan2(-0, x < 0) is -pi, the same half turn.
[[nodiscard]] constexpr f32 rotatorDegrees(f64 radiansValue) noexcept {
    const f32 value = static_cast<f32>(degrees(radiansValue));
    return -180.0f >= value ? 180.0f : value;
}

} // namespace detail

/// Pitch / yaw / roll of a unit quaternion: pitch in [-90, 90], yaw and roll in (-180, 180].
/// toQuat(toRotator(q)) is the rotation q (possibly as -q), to the rounding of the three angles up
/// to the poles. Within 6e-6 degree of a pole for f64 and 6e-5 for f32, where the quaternion itself
/// no longer tells yaw from roll, the pitch is +-90, the roll 0 and the yaw takes the whole turn.
/// Computed in f64.
template <Real T> [[nodiscard]] constexpr Rotator toRotator(const TQuat<T>& q) noexcept {
    const f64 x = static_cast<f64>(q.x);
    const f64 y = static_cast<f64>(q.y);
    const f64 z = static_cast<f64>(q.z);
    const f64 w = static_cast<f64>(q.w);
    // Elements of the rotation matrix (row, column), all times the squared length of q: every angle
    // is that of a ratio, so the rounding of an f32 quaternion's length does not bend it.
    const f64 m00 = (w * w + x * x) - (y * y + z * z);
    const f64 m10 = 2.0 * (x * y + w * z);
    const f64 m20 = 2.0 * (x * z - w * y); // the sine of the pitch
    const f64 cosPitch = sqrt(m00 * m00 + m10 * m10);
    constexpr f64 kSingular = std::is_same_v<T, f32> ? 1.0e-6 : 1.0e-7;
    if (kSingular * ((x * x + y * y) + (z * z + w * w)) > cosPitch) {
        // Gimbal lock: only yaw -+ roll is defined. Roll is set to 0.
        const f64 m01 = 2.0 * (x * y - w * z);
        const f64 m11 = (w * w + y * y) - (x * x + z * z);
        return Rotator::fromDegrees(signBit(m20) ? -90.0f : 90.0f, detail::rotatorDegrees(atan2(-m01, m11)), 0.0f);
    }
    const f64 m21 = 2.0 * (y * z + w * x);
    const f64 m22 = (w * w + z * z) - (x * x + y * y);
    // The arc tangent keeps its precision near the poles, where the arc sine loses half its digits.
    return Rotator::fromDegrees(static_cast<f32>(degrees(atan2(m20, cosPitch))), detail::rotatorDegrees(atan2(m10, m00)),
                                detail::rotatorDegrees(atan2(-m21, m22)));
}

/// Component-wise comparison of the angles in degrees (0 and 360 are not nearly equal).
[[nodiscard]] constexpr bool nearlyEqual(const Rotator& a, const Rotator& b,
                                         f32 absToleranceDegrees = 1.0e-3f) noexcept {
    return absToleranceDegrees >= abs(a.pitch - b.pitch) && absToleranceDegrees >= abs(a.yaw - b.yaw) &&
           absToleranceDegrees >= abs(a.roll - b.roll);
}
[[nodiscard]] constexpr bool isNaN(const Rotator& r) noexcept {
    return isNaN(r.pitch) || isNaN(r.yaw) || isNaN(r.roll);
}
[[nodiscard]] constexpr bool isFinite(const Rotator& r) noexcept {
    return isFinite(r.pitch) && isFinite(r.yaw) && isFinite(r.roll);
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Rotator, "CySkalyr.Rotator");
