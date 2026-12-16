// CySkalyr - conventions/CoordinateSystems.h
// Conversions between Cyngine's frame and the frames of other tools and file formats.
//
//   Vec3 gltfPosition = pointToFrame(kGltfFrame, cynginePosition);               // cm -> m, axes remapped
//   Quat rotation = rotationFromFrame(kGltfFrame, gltfRotation);
//   Mat4 world = matrixFromFrame(kUnityFrame, unityLocalToWorld);
//
// Cyngine: left-handed, +X forward, +Y right, +Z up, 1 unit = 1 cm (the same as Unreal Engine).
//
//   Frame            Handedness   Right   Up    Forward   Unit
//   kCyngineFrame    left         +Y      +Z    +X        cm
//   kUnrealFrame     left         +Y      +Z    +X        cm      (identical)
//   kUnityFrame      left         +X      +Y    +Z        m
//   kGltfFrame       right        -X      +Y    +Z        m       (glTF 2.0: +Y up, +Z front)
//   kBlenderFrame    right        +X      +Z    +Y        m       (+Y is away from the front view)
//   kOpenXrFrame     right        +X      +Y    -Z        m       (headset and controller poses)
//
// What is exact: the axis permutation and the sign changes. The change of unit is ONE correctly
// rounded operation per component (a division by 100 toward metres, a multiplication by 100
// toward centimetres): a round trip gives the original value back whenever value * 100 is exactly
// representable, and is within one ulp otherwise (0.01 has no exact binary representation).
//
// Rotations follow each frame's own convention: converting between frames of opposite handedness
// flips the direction of the rotation axis, so that a converted rotation, applied with the
// destination frame's usual formulas, moves the converted points to the converted results.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/RigidTransform.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"

namespace cyskalyr {

/// A foreign frame described relative to Cyngine's: component i of a foreign vector is
/// sign[i] * (Cyngine component source[i]), in units of `centimetersPerUnit` centimetres.
struct FrameConvention {
    u8 source[3];           ///< which Cyngine axis (0 = X forward, 1 = Y right, 2 = Z up) feeds each foreign axis
    i8 sign[3];             ///< +1 or -1
    f64 centimetersPerUnit; ///< 1 for centimetres, 100 for metres

    /// +1 when the frame has Cyngine's handedness (left), -1 when it is mirrored (right-handed).
    [[nodiscard]] constexpr int handedness() const noexcept {
        // Parity of the permutation times the product of the signs.
        const bool evenPermutation = (source[0] == 0 && source[1] == 1) || (source[0] == 1 && source[1] == 2) ||
                                     (source[0] == 2 && source[1] == 0);
        const int signs = static_cast<int>(sign[0]) * static_cast<int>(sign[1]) * static_cast<int>(sign[2]);
        return evenPermutation ? signs : -signs;
    }
    /// True when source is a permutation of {0, 1, 2} and the signs are +-1.
    [[nodiscard]] constexpr bool isValid() const noexcept {
        const bool permutation = source[0] < 3 && source[1] < 3 && source[2] < 3 && source[0] != source[1] &&
                                 source[0] != source[2] && source[1] != source[2];
        const bool signs =
            (sign[0] == 1 || sign[0] == -1) && (sign[1] == 1 || sign[1] == -1) && (sign[2] == 1 || sign[2] == -1);
        return permutation && signs && centimetersPerUnit > 0.0;
    }
};

inline constexpr FrameConvention kCyngineFrame{{0, 1, 2}, {1, 1, 1}, 1.0};
inline constexpr FrameConvention kUnrealFrame{{0, 1, 2}, {1, 1, 1}, 1.0};
/// Unity: x = right, y = up, z = forward; metres; left-handed.
inline constexpr FrameConvention kUnityFrame{{1, 2, 0}, {1, 1, 1}, 100.0};
/// glTF 2.0: x = left (-right), y = up, z = forward; metres; right-handed.
inline constexpr FrameConvention kGltfFrame{{1, 2, 0}, {-1, 1, 1}, 100.0};
/// Blender: x = right, y = forward (away from the front view), z = up; metres; right-handed.
inline constexpr FrameConvention kBlenderFrame{{1, 0, 2}, {1, 1, 1}, 100.0};

/// OpenXR (reference spaces, poses of the headset and of the controllers): x = right, y = up,
/// z = backward (the user looks along -z); metres; right-handed.
inline constexpr FrameConvention kOpenXrFrame{{1, 2, 0}, {1, 1, -1}, 100.0};

static_assert(kCyngineFrame.isValid() && kUnityFrame.isValid() && kGltfFrame.isValid() && kBlenderFrame.isValid());
static_assert(kOpenXrFrame.isValid() && kOpenXrFrame.handedness() == -1);
static_assert(kCyngineFrame.handedness() == 1 && kUnityFrame.handedness() == 1);
static_assert(kGltfFrame.handedness() == -1 && kBlenderFrame.handedness() == -1);

namespace detail {

/// Axes only: foreign[i] = sign[i] * v[source[i]] (exact).
template <Real T>
[[nodiscard]] constexpr TVec3<T> axesToFrame(const FrameConvention& frame, const TVec3<T>& v) noexcept {
    return {static_cast<T>(frame.sign[0]) * v[frame.source[0]], static_cast<T>(frame.sign[1]) * v[frame.source[1]],
            static_cast<T>(frame.sign[2]) * v[frame.source[2]]};
}
/// The inverse permutation: cyngine[source[i]] = sign[i] * v[i] (exact).
template <Real T>
[[nodiscard]] constexpr TVec3<T> axesFromFrame(const FrameConvention& frame, const TVec3<T>& v) noexcept {
    TVec3<T> result;
    result[frame.source[0]] = static_cast<T>(frame.sign[0]) * v.x;
    result[frame.source[1]] = static_cast<T>(frame.sign[1]) * v.y;
    result[frame.source[2]] = static_cast<T>(frame.sign[2]) * v.z;
    return result;
}

} // namespace detail

// ---------------------------------------------------------------------------------------------------
// Cyngine -> foreign frame
// ---------------------------------------------------------------------------------------------------
/// A position: axes remapped, centimetres converted to the frame's unit (one division).
template <Real T>
[[nodiscard]] constexpr TVec3<T> pointToFrame(const FrameConvention& frame, const TVec3<T>& p) noexcept {
    return detail::axesToFrame(frame, p) / static_cast<T>(frame.centimetersPerUnit);
}
/// A direction or any unit-less vector (normal, axis): axes remapped only. Exact.
template <Real T>
[[nodiscard]] constexpr TVec3<T> directionToFrame(const FrameConvention& frame, const TVec3<T>& d) noexcept {
    return detail::axesToFrame(frame, d);
}
/// An angular velocity (radians per second about its direction, each frame with its own rule for
/// the sense of rotation), and any rotation vector: axes remapped, then negated when the frame has
/// the other handedness, exactly as the axis of rotationToFrame; no unit to convert. Exact. A
/// linear velocity is a direction times a length: pointToFrame without an origin, that is
/// directionToFrame(v) / centimetersPerUnit.
template <Real T>
[[nodiscard]] constexpr TVec3<T> angularVelocityToFrame(const FrameConvention& frame, const TVec3<T>& w) noexcept {
    const TVec3<T> axis = detail::axesToFrame(frame, w);
    return frame.handedness() > 0 ? axis : -axis;
}
/// A scale factor per axis: components permuted, signs and unit unchanged. Exact.
template <Real T>
[[nodiscard]] constexpr TVec3<T> scaleToFrame(const FrameConvention& frame, const TVec3<T>& s) noexcept {
    return {s[frame.source[0]], s[frame.source[1]], s[frame.source[2]]};
}
/// A rotation. Exact.
template <Real T>
[[nodiscard]] constexpr TQuat<T> rotationToFrame(const FrameConvention& frame, const TQuat<T>& q) noexcept {
    const TVec3<T> axis = detail::axesToFrame(frame, q.xyz());
    return frame.handedness() > 0 ? TQuat<T>{axis, q.w} : TQuat<T>{-axis, q.w};
}
template <Real T>
[[nodiscard]] constexpr TTransform<T> transformToFrame(const FrameConvention& frame, const TTransform<T>& t) noexcept {
    return {pointToFrame(frame, t.translation), rotationToFrame(frame, t.rotation), scaleToFrame(frame, t.scale)};
}
/// A rigid transform (the pose of a tracked device, of a body): its point and its rotation.
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> transformToFrame(const FrameConvention& frame,
                                                            const TRigidTransform<T>& t) noexcept {
    return {pointToFrame(frame, t.translation), rotationToFrame(frame, t.rotation)};
}
/// An affine matrix (last row (0, 0, 0, 1)): C * M * C^-1, C being the change of frame.
template <Real T>
[[nodiscard]] constexpr TMat4<T> matrixToFrame(const FrameConvention& frame, const TMat4<T>& m) noexcept {
    CY_ASSERT_MSG(m.isAffine(), "matrixToFrame: affine matrix required");
    TMat4<T> result;
    for (usize row = 0; row < 3; ++row) {
        for (usize column = 0; column < 3; ++column) {
            result.at(row, column) =
                static_cast<T>(frame.sign[row] * frame.sign[column]) * m.at(frame.source[row], frame.source[column]);
        }
    }
    result.c3 = TVec4<T>{pointToFrame(frame, m.translation()), T(1)};
    return result;
}

// ---------------------------------------------------------------------------------------------------
// Foreign frame -> Cyngine
// ---------------------------------------------------------------------------------------------------
/// A position: axes remapped, the frame's unit converted to centimetres (one multiplication).
template <Real T>
[[nodiscard]] constexpr TVec3<T> pointFromFrame(const FrameConvention& frame, const TVec3<T>& p) noexcept {
    return detail::axesFromFrame(frame, p) * static_cast<T>(frame.centimetersPerUnit);
}
template <Real T>
[[nodiscard]] constexpr TVec3<T> directionFromFrame(const FrameConvention& frame, const TVec3<T>& d) noexcept {
    return detail::axesFromFrame(frame, d);
}
/// The inverse of angularVelocityToFrame: what a tracker, a headset or a physics capture reports
/// in its own frame, as an angular velocity of Cyngine. Exact.
template <Real T>
[[nodiscard]] constexpr TVec3<T> angularVelocityFromFrame(const FrameConvention& frame, const TVec3<T>& w) noexcept {
    const TVec3<T> axis = detail::axesFromFrame(frame, w);
    return frame.handedness() > 0 ? axis : -axis;
}
template <Real T>
[[nodiscard]] constexpr TVec3<T> scaleFromFrame(const FrameConvention& frame, const TVec3<T>& s) noexcept {
    TVec3<T> result;
    result[frame.source[0]] = s.x;
    result[frame.source[1]] = s.y;
    result[frame.source[2]] = s.z;
    return result;
}
template <Real T>
[[nodiscard]] constexpr TQuat<T> rotationFromFrame(const FrameConvention& frame, const TQuat<T>& q) noexcept {
    const TVec3<T> axis = detail::axesFromFrame(frame, q.xyz());
    return frame.handedness() > 0 ? TQuat<T>{axis, q.w} : TQuat<T>{-axis, q.w};
}
template <Real T>
[[nodiscard]] constexpr TTransform<T> transformFromFrame(const FrameConvention& frame,
                                                         const TTransform<T>& t) noexcept {
    return {pointFromFrame(frame, t.translation), rotationFromFrame(frame, t.rotation), scaleFromFrame(frame, t.scale)};
}
template <Real T>
[[nodiscard]] constexpr TRigidTransform<T> transformFromFrame(const FrameConvention& frame,
                                                              const TRigidTransform<T>& t) noexcept {
    return {pointFromFrame(frame, t.translation), rotationFromFrame(frame, t.rotation)};
}
template <Real T>
[[nodiscard]] constexpr TMat4<T> matrixFromFrame(const FrameConvention& frame, const TMat4<T>& m) noexcept {
    CY_ASSERT_MSG(m.isAffine(), "matrixFromFrame: affine matrix required");
    TMat4<T> result;
    for (usize row = 0; row < 3; ++row) {
        for (usize column = 0; column < 3; ++column) {
            result.at(frame.source[row], frame.source[column]) =
                static_cast<T>(frame.sign[row] * frame.sign[column]) * m.at(row, column);
        }
    }
    result.c3 = TVec4<T>{pointFromFrame(frame, m.translation()), T(1)};
    return result;
}

} // namespace cyskalyr
