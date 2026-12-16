#pragma once

#include <bit>
#include <cstdint>

namespace cytexyr {

/// IEEE 754 binary32 -> binary16 with round-to-nearest-even, overflow to +/-inf,
/// subnormal support and NaN preservation (quiet).
[[nodiscard]] constexpr std::uint16_t floatToHalf(float value) noexcept {
    const std::uint32_t f = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (f >> 16u) & 0x8000u;
    const std::uint32_t absF = f & 0x7FFFFFFFu;
    if (absF >= 0x7F800000u) { // Inf / NaN
        const std::uint32_t mant = absF & 0x007FFFFFu;
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant != 0u ? (0x200u | (mant >> 13u)) : 0u));
    }
    if (absF >= 0x477FF000u) { // >= 65520 rounds to inf
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (absF < 0x38800000u) { // below smallest normal half (2^-14): subnormal or zero
        if (absF < 0x33000000u) { // < 2^-25: rounds to zero
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t exp = absF >> 23u;
        const std::uint32_t mant = (absF & 0x007FFFFFu) | 0x00800000u;
        const std::uint32_t shift = 126u - exp; // 14..24 + 1
        std::uint32_t half = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0u)) {
            ++half;
        }
        return static_cast<std::uint16_t>(sign | half);
    }
    std::uint32_t half = ((absF - 0x38000000u) >> 13u); // rebias exponent (127 -> 15)
    const std::uint32_t rem = absF & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0u)) {
        ++half;
    }
    return static_cast<std::uint16_t>(sign | half);
}

[[nodiscard]] constexpr float halfToFloat(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16u;
    const std::uint32_t exp = (h >> 10u) & 0x1Fu;
    std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else { // subnormal: normalize
            std::uint32_t e = 113u; // 127 - 15 + 1
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (e << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return std::bit_cast<float>(bits);
}

} // namespace cytexyr
