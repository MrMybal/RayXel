#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace cytexyr::detail {

/// Largest finite half float: what a saturated radiance is stored as.
inline constexpr float kMaxHalf = 65504.0f;

/// Magnitude above which a sum or a square may overflow; anything larger is not a measurement.
inline constexpr float kLargestSummable = 1e18f;

/// True when makeFinite() would leave every value untouched.
[[nodiscard]] inline bool allSummable(const float* values, std::size_t count) noexcept {
    constexpr std::uint32_t kLargest = std::bit_cast<std::uint32_t>(kLargestSummable);
    std::uint32_t outliers = 0;
    for (std::size_t i = 0; i < count; ++i) {
        outliers |= (std::bit_cast<std::uint32_t>(values[i]) & 0x7fffffffu) > kLargest ? 1u : 0u;
    }
    return outliers == 0;
}

/// Replaces the values that a weighted sum cannot digest. An infinite texel times a negative or
/// zero filter weight gives NaN (inf - inf, inf * 0), and one NaN erases every texel of the
/// following mips that its footprint reaches. NaN becomes 0; infinities, and the finite values so
/// large that their sums or squares overflow (a sun written as FLT_MAX), become +-65504, which is
/// what an inf of a half-float source stood for. Every other value is untouched.
inline void makeFinite(float* values, std::size_t count) noexcept {
    constexpr std::uint32_t kInfinity = 0x7f800000u;
    constexpr std::uint32_t kLargest = std::bit_cast<std::uint32_t>(kLargestSummable);
    for (std::size_t i = 0; i < count; ++i) {
        const auto bits = std::bit_cast<std::uint32_t>(values[i]);
        const std::uint32_t magnitude = bits & 0x7fffffffu;
        if (magnitude > kLargest) {
            values[i] = magnitude > kInfinity ? 0.0f : ((bits >> 31u) != 0 ? -kMaxHalf : kMaxHalf);
        }
    }
}

} // namespace cytexyr::detail
