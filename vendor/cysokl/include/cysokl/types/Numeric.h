// CySokl - Numeric.h
// Safe numeric conversions and overflow-checked integer arithmetic.
//
//   u32 count  = narrowCast<u32>(vector.size());        // debug-checked, free in release
//   u16 index  = checkedCast<u16>(value);                // checked in every build (panics)
//   u8  level  = saturateCast<u8>(requested);            // clamps to [0, 255]
//   if (!tryCast(fileSize, bytes)) return Status(ErrorCode::Overflow, "file too large");
//
//   usize total;
//   if (mulOverflow(count, sizeof(Vertex), total)) return Status(ErrorCode::Overflow, "...");
//
// Everything is constexpr; the overflow helpers compile to the CPU overflow flag on GCC / Clang.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <concepts>
#include <limits>
#include <type_traits>

namespace cysokl {

/// Integer types the helpers below accept (bool excluded: it is not a number).
template <typename T>
concept Integer = std::integral<T> && !std::same_as<std::remove_cv_t<T>, bool>;

template <typename T>
concept Arithmetic = Integer<T> || std::floating_point<T>;

// ---------------------------------------------------------------------------------------------------
// Range checks and conversions
// ---------------------------------------------------------------------------------------------------

/// true when the integer `value` is representable by `To` (no -Wsign-compare pitfalls).
template <Integer To, Integer From>
[[nodiscard]] constexpr bool fitsIn(From value) noexcept {
    using Limits = std::numeric_limits<To>;
    if constexpr (std::is_signed_v<From> && std::is_signed_v<To>) {
        return static_cast<i64>(value) >= static_cast<i64>(Limits::min()) &&
               static_cast<i64>(value) <= static_cast<i64>(Limits::max());
    } else if constexpr (std::is_signed_v<From>) { // signed -> unsigned
        return value >= 0 && static_cast<u64>(value) <= static_cast<u64>(Limits::max());
    } else { // unsigned -> signed or unsigned
        return static_cast<u64>(value) <= static_cast<u64>(Limits::max());
    }
}

/// true when converting `value` to `To` and back gives `value` again (any arithmetic types; NaN
/// never round-trips).
template <Arithmetic To, Arithmetic From>
[[nodiscard]] constexpr bool roundTrips(From value) noexcept {
    if constexpr (Integer<To> && Integer<From>) {
        return fitsIn<To>(value);
    } else if constexpr (Integer<To>) { // floating -> integer: reject out-of-range before casting (UB)
        // 2^(digits) is exactly representable in every binary floating type; comparing against it
        // avoids the rounding of max() itself.
        const From upper = static_cast<From>(std::numeric_limits<To>::max() / 2 + 1) * From{2};
        const From lower = std::is_signed_v<To> ? -upper : From{0};
        if (!(value >= lower && value < upper)) {
            return false;
        }
        return static_cast<From>(static_cast<To>(value)) == value;
    } else if constexpr (Integer<From>) { // integer -> floating
        const To converted = static_cast<To>(value);
        const To upper = static_cast<To>(std::numeric_limits<From>::max() / 2 + 1) * To{2};
        // The converted value must lie in the integer's range before it is cast back (UB otherwise).
        return converted < upper && static_cast<From>(converted) == value;
    } else { // floating -> floating
        return static_cast<From>(static_cast<To>(value)) == value;
    }
}

/// Converts when the value is preserved; false (and `out` untouched) otherwise.
template <Arithmetic To, Arithmetic From>
[[nodiscard]] constexpr bool tryCast(From value, To& out) noexcept {
    if (!roundTrips<To>(value)) {
        return false;
    }
    out = static_cast<To>(value);
    return true;
}

/// static_cast that asserts (debug builds) the value is preserved. Documents an intentional
/// narrowing whose range was established elsewhere.
template <Arithmetic To, Arithmetic From>
[[nodiscard]] constexpr To narrowCast(From value) noexcept {
    CY_ASSERT_MSG(roundTrips<To>(value), "narrowCast: the value does not fit in the destination type");
    return static_cast<To>(value);
}

/// static_cast that checks, in every build, that the value is preserved (CY_PANIC otherwise).
/// For sizes and indices coming from files or the network.
template <Arithmetic To, Arithmetic From>
[[nodiscard]] constexpr To checkedCast(From value) noexcept {
    if (CY_UNLIKELY(!roundTrips<To>(value))) {
        CY_PANIC("checkedCast: the value does not fit in the destination type");
    }
    return static_cast<To>(value);
}

/// Integer conversion clamped to the range of `To`.
template <Integer To, Integer From>
[[nodiscard]] constexpr To saturateCast(From value) noexcept {
    if (fitsIn<To>(value)) {
        return static_cast<To>(value);
    }
    if constexpr (std::is_signed_v<From>) {
        return value < 0 ? std::numeric_limits<To>::min() : std::numeric_limits<To>::max();
    } else {
        return std::numeric_limits<To>::max();
    }
}

// ---------------------------------------------------------------------------------------------------
// Overflow-checked arithmetic: return true on overflow; `out` then holds the wrapped result.
// The operand type is the type of `out` (literals convert to it).
// ---------------------------------------------------------------------------------------------------
namespace detail {

template <Integer T>
[[nodiscard]] constexpr T wrapToType(u64 bits) noexcept {
    return static_cast<T>(bits); // modular conversion (two's complement), well defined in C++20
}

} // namespace detail

template <Integer T>
[[nodiscard]] constexpr bool addOverflow(std::type_identity_t<T> a, std::type_identity_t<T> b, T& out) noexcept {
#if CYSOKL_COMPILER_GNU_LIKE
    return __builtin_add_overflow(a, b, &out);
#else
    out = detail::wrapToType<T>(static_cast<u64>(a) + static_cast<u64>(b));
    if constexpr (std::is_signed_v<T>) {
        // Overflow iff both operands have the same sign and the result has the other one.
        return (a < 0) == (b < 0) && (out < 0) != (a < 0);
    } else {
        return out < a;
    }
#endif
}

template <Integer T>
[[nodiscard]] constexpr bool subOverflow(std::type_identity_t<T> a, std::type_identity_t<T> b, T& out) noexcept {
#if CYSOKL_COMPILER_GNU_LIKE
    return __builtin_sub_overflow(a, b, &out);
#else
    out = detail::wrapToType<T>(static_cast<u64>(a) - static_cast<u64>(b));
    if constexpr (std::is_signed_v<T>) {
        // Overflow iff the operands have different signs and the result has the sign of b.
        return (a < 0) != (b < 0) && (out < 0) == (b < 0);
    } else {
        return a < b;
    }
#endif
}

template <Integer T>
[[nodiscard]] constexpr bool mulOverflow(std::type_identity_t<T> a, std::type_identity_t<T> b, T& out) noexcept {
#if CYSOKL_COMPILER_GNU_LIKE
    return __builtin_mul_overflow(a, b, &out);
#else
    using Limits = std::numeric_limits<T>;
    out = detail::wrapToType<T>(static_cast<u64>(a) * static_cast<u64>(b));
    if (a == 0 || b == 0) {
        return false;
    }
    if constexpr (std::is_signed_v<T>) {
        if (a > 0) {
            return b > 0 ? a > Limits::max() / b : b < Limits::min() / a;
        }
        return b > 0 ? a < Limits::min() / b : b < Limits::max() / a;
    } else {
        return a > Limits::max() / b;
    }
#endif
}

/// a + b clamped to the range of T.
template <Integer T>
[[nodiscard]] constexpr T saturatingAdd(T a, std::type_identity_t<T> b) noexcept {
    T result{};
    if (!addOverflow(a, b, result)) {
        return result;
    }
    if constexpr (std::is_signed_v<T>) {
        return a < 0 ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max();
    } else {
        return std::numeric_limits<T>::max();
    }
}

/// a - b clamped to the range of T.
template <Integer T>
[[nodiscard]] constexpr T saturatingSub(T a, std::type_identity_t<T> b) noexcept {
    T result{};
    if (!subOverflow(a, b, result)) {
        return result;
    }
    if constexpr (std::is_signed_v<T>) {
        return a < 0 ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max();
    } else {
        return T{0};
    }
}

/// a * b clamped to the range of T.
template <Integer T>
[[nodiscard]] constexpr T saturatingMul(T a, std::type_identity_t<T> b) noexcept {
    T result{};
    if (!mulOverflow(a, b, result)) {
        return result;
    }
    if constexpr (std::is_signed_v<T>) {
        return (a < 0) != (b < 0) ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max();
    } else {
        return std::numeric_limits<T>::max();
    }
}

} // namespace cysokl
