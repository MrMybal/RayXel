// CySokl - Endian.h
// Byte swapping and strict little/big-endian loads & stores (unaligned-safe, no aliasing UB).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <bit>
#include <cstring>
#include <type_traits>

#if CYSOKL_COMPILER_MSVC
#include <stdlib.h> // _byteswap_ushort / _byteswap_ulong / _byteswap_uint64 (CRT, not an OS header)
#endif

namespace cysokl {

inline constexpr bool kLittleEndian = std::endian::native == std::endian::little;
inline constexpr bool kBigEndian = std::endian::native == std::endian::big;
static_assert(kLittleEndian || kBigEndian, "CySokl does not support mixed-endian targets");

// ---------------------------------------------------------------------------------------------------
// Byte swaps (constexpr; compile to a single bswap/rev instruction at runtime)
// ---------------------------------------------------------------------------------------------------
[[nodiscard]] CY_FORCEINLINE constexpr u16 bswap16(u16 v) noexcept {
#if CYSOKL_COMPILER_GNU_LIKE
    return __builtin_bswap16(v);
#else
    if (!std::is_constant_evaluated()) {
        return _byteswap_ushort(v);
    }
    return static_cast<u16>((v >> 8) | (v << 8));
#endif
}

[[nodiscard]] CY_FORCEINLINE constexpr u32 bswap32(u32 v) noexcept {
#if CYSOKL_COMPILER_GNU_LIKE
    return __builtin_bswap32(v);
#else
    if (!std::is_constant_evaluated()) {
        return _byteswap_ulong(v);
    }
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) | ((v & 0x00FF0000u) >> 8) |
           ((v & 0xFF000000u) >> 24);
#endif
}

[[nodiscard]] CY_FORCEINLINE constexpr u64 bswap64(u64 v) noexcept {
#if CYSOKL_COMPILER_GNU_LIKE
    return __builtin_bswap64(v);
#else
    if (!std::is_constant_evaluated()) {
        return _byteswap_uint64(v);
    }
    return (static_cast<u64>(bswap32(static_cast<u32>(v))) << 32) | bswap32(static_cast<u32>(v >> 32));
#endif
}

/// Generic byte swap for any integral or floating-point type of size 1, 2, 4 or 8.
template <typename T>
    requires(std::is_arithmetic_v<T> || std::is_enum_v<T>)
[[nodiscard]] CY_FORCEINLINE constexpr T byteSwap(T v) noexcept {
    if constexpr (sizeof(T) == 1) {
        return v;
    } else if constexpr (sizeof(T) == 2) {
        return std::bit_cast<T>(bswap16(std::bit_cast<u16>(v)));
    } else if constexpr (sizeof(T) == 4) {
        return std::bit_cast<T>(bswap32(std::bit_cast<u32>(v)));
    } else {
        static_assert(sizeof(T) == 8, "byteSwap supports 1, 2, 4 and 8-byte types");
        return std::bit_cast<T>(bswap64(std::bit_cast<u64>(v)));
    }
}

/// Native <-> little-endian / big-endian conversions (identity when already in that order).
template <typename T>
[[nodiscard]] CY_FORCEINLINE constexpr T toLittleEndian(T v) noexcept {
    if constexpr (kLittleEndian) {
        return v;
    } else {
        return byteSwap(v);
    }
}
template <typename T>
[[nodiscard]] CY_FORCEINLINE constexpr T toBigEndian(T v) noexcept {
    if constexpr (kBigEndian) {
        return v;
    } else {
        return byteSwap(v);
    }
}
template <typename T>
[[nodiscard]] CY_FORCEINLINE constexpr T fromLittleEndian(T v) noexcept {
    return toLittleEndian(v);
}
template <typename T>
[[nodiscard]] CY_FORCEINLINE constexpr T fromBigEndian(T v) noexcept {
    return toBigEndian(v);
}

// ---------------------------------------------------------------------------------------------------
// Unaligned loads / stores in an explicit byte order. `p` may have any alignment.
// ---------------------------------------------------------------------------------------------------
template <typename T>
    requires(std::is_arithmetic_v<T> || std::is_enum_v<T>)
[[nodiscard]] CY_FORCEINLINE T loadNative(const void* p) noexcept {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}
template <typename T>
    requires(std::is_arithmetic_v<T> || std::is_enum_v<T>)
CY_FORCEINLINE void storeNative(void* p, T v) noexcept {
    std::memcpy(p, &v, sizeof(T));
}

template <typename T>
[[nodiscard]] CY_FORCEINLINE T loadLE(const void* p) noexcept {
    return fromLittleEndian(loadNative<T>(p));
}
template <typename T>
[[nodiscard]] CY_FORCEINLINE T loadBE(const void* p) noexcept {
    return fromBigEndian(loadNative<T>(p));
}
template <typename T>
CY_FORCEINLINE void storeLE(void* p, T v) noexcept {
    storeNative(p, toLittleEndian(v));
}
template <typename T>
CY_FORCEINLINE void storeBE(void* p, T v) noexcept {
    storeNative(p, toBigEndian(v));
}

[[nodiscard]] CY_FORCEINLINE u16 loadLE16(const void* p) noexcept { return loadLE<u16>(p); }
[[nodiscard]] CY_FORCEINLINE u32 loadLE32(const void* p) noexcept { return loadLE<u32>(p); }
[[nodiscard]] CY_FORCEINLINE u64 loadLE64(const void* p) noexcept { return loadLE<u64>(p); }
[[nodiscard]] CY_FORCEINLINE u16 loadBE16(const void* p) noexcept { return loadBE<u16>(p); }
[[nodiscard]] CY_FORCEINLINE u32 loadBE32(const void* p) noexcept { return loadBE<u32>(p); }
[[nodiscard]] CY_FORCEINLINE u64 loadBE64(const void* p) noexcept { return loadBE<u64>(p); }
CY_FORCEINLINE void storeLE16(void* p, u16 v) noexcept { storeLE<u16>(p, v); }
CY_FORCEINLINE void storeLE32(void* p, u32 v) noexcept { storeLE<u32>(p, v); }
CY_FORCEINLINE void storeLE64(void* p, u64 v) noexcept { storeLE<u64>(p, v); }
CY_FORCEINLINE void storeBE16(void* p, u16 v) noexcept { storeBE<u16>(p, v); }
CY_FORCEINLINE void storeBE32(void* p, u32 v) noexcept { storeBE<u32>(p, v); }
CY_FORCEINLINE void storeBE64(void* p, u64 v) noexcept { storeBE<u64>(p, v); }

} // namespace cysokl
