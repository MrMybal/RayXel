// CySkalyr - detail/FloatBits.h
// Bit-level view of IEEE-754 binary32 / binary64 values (internal helpers, all constexpr).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

#include <bit>
#include <limits>

namespace cyskalyr::detail {

template <Real T> struct FloatBits;

template <> struct FloatBits<f32> {
    using UInt = u32;
    using Int = i32;
    static constexpr int kMantissaBits = 23;
    static constexpr int kExponentBias = 127;
    static constexpr int kExponentMax = 0xFF;
    static constexpr UInt kSignMask = 0x80000000u;
    static constexpr UInt kExponentMask = 0x7F800000u;
    static constexpr UInt kMantissaMask = 0x007FFFFFu;
    static constexpr UInt kImplicitBit = 0x00800000u;
    /// 2^23: every f32 of magnitude >= this value is an integer.
    static constexpr f32 kIntegerThreshold = 8388608.0f;
};

template <> struct FloatBits<f64> {
    using UInt = u64;
    using Int = i64;
    static constexpr int kMantissaBits = 52;
    static constexpr int kExponentBias = 1023;
    static constexpr int kExponentMax = 0x7FF;
    static constexpr UInt kSignMask = 0x8000000000000000ull;
    static constexpr UInt kExponentMask = 0x7FF0000000000000ull;
    static constexpr UInt kMantissaMask = 0x000FFFFFFFFFFFFFull;
    static constexpr UInt kImplicitBit = 0x0010000000000000ull;
    /// 2^52: every f64 of magnitude >= this value is an integer.
    static constexpr f64 kIntegerThreshold = 4503599627370496.0;
};

template <Real T> [[nodiscard]] constexpr typename FloatBits<T>::UInt toBits(T value) noexcept {
    return std::bit_cast<typename FloatBits<T>::UInt>(value);
}

template <Real T> [[nodiscard]] constexpr T fromBits(typename FloatBits<T>::UInt bits) noexcept {
    return std::bit_cast<T>(bits);
}

/// 2^exponent as an f64, for exponents in the normal range [-1022, 1023].
[[nodiscard]] constexpr f64 pow2(int exponent) noexcept {
    return std::bit_cast<f64>(static_cast<u64>(exponent + 1023) << 52);
}

/// f64 -> f32 with IEEE round-to-nearest-even, defined for every input (a plain cast is undefined
/// behaviour, hence not a constant expression, when the value is out of the f32 range).
[[nodiscard]] constexpr f32 narrowToF32(f64 value) noexcept {
    constexpr f64 kMax = 0x1.fffffep+127;              // FLT_MAX
    constexpr f64 kRoundsToInfinity = 0x1.ffffffp+127; // FLT_MAX + half an ulp
    if (value != value) {
        return std::numeric_limits<f32>::quiet_NaN();
    }
    if (value > kMax) {
        return value >= kRoundsToInfinity ? std::numeric_limits<f32>::infinity() : std::numeric_limits<f32>::max();
    }
    if (-kMax > value) {
        return -kRoundsToInfinity >= value ? -std::numeric_limits<f32>::infinity() : -std::numeric_limits<f32>::max();
    }
    return static_cast<f32>(value);
}

} // namespace cyskalyr::detail
