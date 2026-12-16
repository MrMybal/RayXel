// CySkalyr - Constants.h
// Mathematical constants, tolerances and the unit convention of Cyngine (1.0 = 1 cm).
//
//   f32 half = cyskalyr::kHalfPi;                       // f32 shorthand
//   f64 tau  = cyskalyr::Constants<f64>::twoPi;         // generic code: Constants<T>::...
//
// Every value is the nearest representable number to the exact constant, written as a hexadecimal
// literal in core/detail/MathTables.h: all compilers see the same bits.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/detail/MathTables.h"

#include <limits>

namespace cyskalyr {

template <Real T> struct Constants;

template <> struct Constants<f32> {
    static constexpr f32 pi = detail::tables::kPiF32;
    static constexpr f32 twoPi = detail::tables::kTwoPiF32;
    static constexpr f32 halfPi = detail::tables::kHalfPiF32;
    static constexpr f32 quarterPi = detail::tables::kQuarterPiF32;
    static constexpr f32 invPi = detail::tables::kInvPiF32;
    static constexpr f32 invTwoPi = detail::tables::kInvTwoPiF32;
    static constexpr f32 twoOverPi = detail::tables::kTwoOverPiF32;
    static constexpr f32 degToRad = detail::tables::kDegToRadF32;
    static constexpr f32 radToDeg = detail::tables::kRadToDegF32;
    static constexpr f32 sqrt2 = detail::tables::kSqrt2F32;
    static constexpr f32 invSqrt2 = detail::tables::kInvSqrt2F32;
    static constexpr f32 sqrt3 = detail::tables::kSqrt3F32;
    static constexpr f32 e = detail::tables::kEF32;
    static constexpr f32 ln2 = detail::tables::kLn2F32;
    static constexpr f32 ln10 = detail::tables::kLn10F32;
    static constexpr f32 invLn2 = detail::tables::kInvLn2F32;
    static constexpr f32 goldenRatio = detail::tables::kGoldenRatioF32;

    /// Distance from 1.0 to the next representable value (2^-23).
    static constexpr f32 epsilon = std::numeric_limits<f32>::epsilon();
    static constexpr f32 infinity = std::numeric_limits<f32>::infinity();
    static constexpr f32 nan = std::numeric_limits<f32>::quiet_NaN();
    static constexpr f32 max = std::numeric_limits<f32>::max();
    static constexpr f32 minPositive = std::numeric_limits<f32>::min(); ///< Smallest normal value.

    /// Default tolerances of the approximate comparisons (core/Approx.h).
    static constexpr f32 absTolerance = 1.0e-6f;
    static constexpr f32 relTolerance = 1.0e-5f;
    /// Default tolerance on |v|^2 - 1 for "is this vector / quaternion of unit length?".
    static constexpr f32 unitTolerance = 1.0e-4f;
};

template <> struct Constants<f64> {
    static constexpr f64 pi = detail::tables::kPiF64;
    static constexpr f64 twoPi = detail::tables::kTwoPiF64;
    static constexpr f64 halfPi = detail::tables::kHalfPiF64;
    static constexpr f64 quarterPi = detail::tables::kQuarterPiF64;
    static constexpr f64 invPi = detail::tables::kInvPiF64;
    static constexpr f64 invTwoPi = detail::tables::kInvTwoPiF64;
    static constexpr f64 twoOverPi = detail::tables::kTwoOverPiF64;
    static constexpr f64 degToRad = detail::tables::kDegToRadF64;
    static constexpr f64 radToDeg = detail::tables::kRadToDegF64;
    static constexpr f64 sqrt2 = detail::tables::kSqrt2F64;
    static constexpr f64 invSqrt2 = detail::tables::kInvSqrt2F64;
    static constexpr f64 sqrt3 = detail::tables::kSqrt3F64;
    static constexpr f64 e = detail::tables::kEF64;
    static constexpr f64 ln2 = detail::tables::kLn2F64;
    static constexpr f64 ln10 = detail::tables::kLn10F64;
    static constexpr f64 invLn2 = detail::tables::kInvLn2F64;
    static constexpr f64 goldenRatio = detail::tables::kGoldenRatioF64;

    /// Distance from 1.0 to the next representable value (2^-52).
    static constexpr f64 epsilon = std::numeric_limits<f64>::epsilon();
    static constexpr f64 infinity = std::numeric_limits<f64>::infinity();
    static constexpr f64 nan = std::numeric_limits<f64>::quiet_NaN();
    static constexpr f64 max = std::numeric_limits<f64>::max();
    static constexpr f64 minPositive = std::numeric_limits<f64>::min();

    static constexpr f64 absTolerance = 1.0e-12;
    static constexpr f64 relTolerance = 1.0e-12;
    static constexpr f64 unitTolerance = 1.0e-10;
};

// f32 shorthands (the common case). Use Constants<f64>::... or Constants<T>::... otherwise.
inline constexpr f32 kPi = Constants<f32>::pi;
inline constexpr f32 kTwoPi = Constants<f32>::twoPi;
inline constexpr f32 kHalfPi = Constants<f32>::halfPi;
inline constexpr f32 kQuarterPi = Constants<f32>::quarterPi;
inline constexpr f32 kInvPi = Constants<f32>::invPi;
inline constexpr f32 kInvTwoPi = Constants<f32>::invTwoPi;
inline constexpr f32 kDegToRad = Constants<f32>::degToRad;
inline constexpr f32 kRadToDeg = Constants<f32>::radToDeg;
inline constexpr f32 kSqrt2 = Constants<f32>::sqrt2;
inline constexpr f32 kInvSqrt2 = Constants<f32>::invSqrt2;
inline constexpr f32 kEpsilon = Constants<f32>::epsilon;
inline constexpr f32 kInfinity = Constants<f32>::infinity;

// ---------------------------------------------------------------------------------------------------
// Units: one world unit is one centimetre.
// ---------------------------------------------------------------------------------------------------
inline constexpr f64 kCmPerMeter = 100.0;
inline constexpr f64 kMetersPerCm = 0.01;
inline constexpr f64 kCmPerKm = 100000.0;
inline constexpr f64 kKmPerCm = 0.00001;

/// Metres to world units (centimetres). The f64 overload is exact for every value below 2^53 / 100.
template <Real T> [[nodiscard]] constexpr T metersToCm(T meters) noexcept {
    return meters * static_cast<T>(kCmPerMeter);
}

/// World units (centimetres) to metres. Divides by 100 (correctly rounded) rather than multiplying
/// by 0.01, which is not representable: cmToMeters(metersToCm(x)) == x whenever x * 100 is exact.
template <Real T> [[nodiscard]] constexpr T cmToMeters(T centimeters) noexcept {
    return centimeters / static_cast<T>(kCmPerMeter);
}

} // namespace cyskalyr
