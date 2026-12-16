// CySokl - BitFlags.h
// Type-safe bit flags for scoped enums + constexpr bit manipulation helpers.
//
//   enum class LoadFlags : u32 { None = 0, Async = 1u << 0, Cached = 1u << 1 };
//   CY_ENABLE_BITFLAGS(LoadFlags)            // at namespace scope, in the enum's namespace
//   LoadFlags f = LoadFlags::Async | LoadFlags::Cached;
//   if (cysokl::hasAny(f, LoadFlags::Cached)) { ... }
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <bit>
#include <concepts>
#include <type_traits>

namespace cysokl {

// ---------------------------------------------------------------------------------------------------
// Enum helpers
// ---------------------------------------------------------------------------------------------------
template <typename E>
concept ScopedEnum = std::is_enum_v<E> && !std::is_convertible_v<E, std::underlying_type_t<E>>;

template <typename E>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr std::underlying_type_t<E> toUnderlying(E e) noexcept {
    return static_cast<std::underlying_type_t<E>>(e);
}

template <typename E>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr bool hasAny(E flags, E mask) noexcept {
    return (toUnderlying(flags) & toUnderlying(mask)) != 0;
}

template <typename E>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr bool hasAll(E flags, E mask) noexcept {
    return (toUnderlying(flags) & toUnderlying(mask)) == toUnderlying(mask);
}

template <typename E>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr bool hasNone(E flags, E mask) noexcept {
    return (toUnderlying(flags) & toUnderlying(mask)) == 0;
}

template <typename E>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr bool isEmpty(E flags) noexcept {
    return toUnderlying(flags) == 0;
}

template <typename E>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr E withFlags(E flags, E mask, bool enabled) noexcept {
    using U = std::underlying_type_t<E>;
    return enabled ? static_cast<E>(static_cast<U>(toUnderlying(flags) | toUnderlying(mask)))
                   : static_cast<E>(static_cast<U>(toUnderlying(flags) & static_cast<U>(~toUnderlying(mask))));
}

} // namespace cysokl

/// Defines |, &, ^, ~ and the compound assignments for a scoped enum. Use at namespace scope, in
/// the namespace of the enum (operators are then found by ADL from anywhere).
#define CY_ENABLE_BITFLAGS(Enum)                                                                   \
    [[nodiscard]] constexpr Enum operator|(Enum a, Enum b) noexcept {                              \
        using CyU = std::underlying_type_t<Enum>;                                                  \
        return static_cast<Enum>(static_cast<CyU>(static_cast<CyU>(a) | static_cast<CyU>(b)));     \
    }                                                                                              \
    [[nodiscard]] constexpr Enum operator&(Enum a, Enum b) noexcept {                              \
        using CyU = std::underlying_type_t<Enum>;                                                  \
        return static_cast<Enum>(static_cast<CyU>(static_cast<CyU>(a) & static_cast<CyU>(b)));     \
    }                                                                                              \
    [[nodiscard]] constexpr Enum operator^(Enum a, Enum b) noexcept {                              \
        using CyU = std::underlying_type_t<Enum>;                                                  \
        return static_cast<Enum>(static_cast<CyU>(static_cast<CyU>(a) ^ static_cast<CyU>(b)));     \
    }                                                                                              \
    [[nodiscard]] constexpr Enum operator~(Enum a) noexcept {                                      \
        using CyU = std::underlying_type_t<Enum>;                                                  \
        return static_cast<Enum>(static_cast<CyU>(~static_cast<CyU>(a)));                          \
    }                                                                                              \
    constexpr Enum& operator|=(Enum& a, Enum b) noexcept { return a = a | b; }                     \
    constexpr Enum& operator&=(Enum& a, Enum b) noexcept { return a = a & b; }                     \
    constexpr Enum& operator^=(Enum& a, Enum b) noexcept { return a = a ^ b; }                     \
    static_assert(std::is_enum_v<Enum>, "CY_ENABLE_BITFLAGS requires an enum type")

namespace cysokl {

// ---------------------------------------------------------------------------------------------------
// Bit manipulation (constexpr, single instruction on every supported target)
// ---------------------------------------------------------------------------------------------------
template <typename T>
concept UnsignedInteger = std::unsigned_integral<T> && !std::same_as<T, bool>;

/// Number of set bits.
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr u32 popcount(T v) noexcept {
    return static_cast<u32>(std::popcount(v));
}

/// Leading zero count; returns the bit width of T for 0.
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr u32 countLeadingZeros(T v) noexcept {
    return static_cast<u32>(std::countl_zero(v));
}

/// Trailing zero count; returns the bit width of T for 0.
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr u32 countTrailingZeros(T v) noexcept {
    return static_cast<u32>(std::countr_zero(v));
}

template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr bool isPow2(T v) noexcept {
    return std::has_single_bit(v);
}

/// Smallest power of two >= v (1 for 0). Undefined if the result does not fit in T.
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr T nextPow2(T v) noexcept {
    return std::bit_ceil(v);
}

/// floor(log2(v)); v must be non-zero.
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr u32 log2Floor(T v) noexcept {
    return static_cast<u32>(std::bit_width(v)) - 1u;
}

/// ceil(log2(v)); v must be non-zero.
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr u32 log2Ceil(T v) noexcept {
    return v <= 1 ? 0u : static_cast<u32>(std::bit_width(static_cast<T>(v - 1)));
}

template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr T rotateLeft(T v, int s) noexcept {
    return std::rotl(v, s);
}

template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr T rotateRight(T v, int s) noexcept {
    return std::rotr(v, s);
}

/// Mask with the `count` lowest bits set (count may equal the bit width of T).
template <UnsignedInteger T>
[[nodiscard]] CY_FORCEINLINE constexpr T lowBitsMask(u32 count) noexcept {
    return count >= sizeof(T) * 8 ? static_cast<T>(~T{0}) : static_cast<T>((T{1} << count) - 1u);
}

/// Rounds `v` up to a multiple of `align` (power of two).
template <std::integral T>
[[nodiscard]] CY_FORCEINLINE constexpr T alignUp(T v, std::type_identity_t<T> align) noexcept {
    return static_cast<T>((v + (align - 1)) & ~(align - 1));
}

/// Rounds `v` down to a multiple of `align` (power of two).
template <std::integral T>
[[nodiscard]] CY_FORCEINLINE constexpr T alignDown(T v, std::type_identity_t<T> align) noexcept {
    return static_cast<T>(v & ~(align - 1));
}

template <std::integral T>
[[nodiscard]] CY_FORCEINLINE constexpr bool isAligned(T v, std::type_identity_t<T> align) noexcept {
    return (v & (align - 1)) == 0;
}

template <typename T>
[[nodiscard]] CY_FORCEINLINE T* alignPtrUp(T* p, usize align) noexcept {
    return reinterpret_cast<T*>(alignUp(reinterpret_cast<uptr>(p), align));
}

template <typename T>
[[nodiscard]] CY_FORCEINLINE T* alignPtrDown(T* p, usize align) noexcept {
    return reinterpret_cast<T*>(alignDown(reinterpret_cast<uptr>(p), align));
}

[[nodiscard]] CY_FORCEINLINE bool isPtrAligned(const void* p, usize align) noexcept {
    return (reinterpret_cast<uptr>(p) & (align - 1)) == 0;
}

} // namespace cysokl
