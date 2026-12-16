// CySokl - Hash.h
// Non-cryptographic hashing: XXH64 (bit-exact with the reference implementation, one-shot and
// streaming, constexpr for strings), FNV-1a 32/64 (constexpr), integer mixers and hashCombine.
//
//   constexpr u64 id = "PlayerController"_hash64;        // FNV-1a 64, evaluated at compile time
//   constexpr u64 xx = cysokl::xxh64("asset/path");      // XXH64, compile time too
//   u64 h = cysokl::xxh64(buffer.data(), buffer.size()); // runtime, ~GB/s
//
// Hash values are stable across platforms, compilers and CySokl versions (safe to persist).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <bit>
#include <string_view>
#include <type_traits>

namespace cysokl {

// ---------------------------------------------------------------------------------------------------
// FNV-1a (tiny, constexpr; good for short identifiers, switch-on-string, compile-time IDs)
// ---------------------------------------------------------------------------------------------------
inline constexpr u32 kFnv1a32Offset = 0x811C9DC5u;
inline constexpr u32 kFnv1a32Prime = 0x01000193u;
inline constexpr u64 kFnv1a64Offset = 0xCBF29CE484222325ull;
inline constexpr u64 kFnv1a64Prime = 0x00000100000001B3ull;

[[nodiscard]] constexpr u32 fnv1a32(std::string_view text, u32 basis = kFnv1a32Offset) noexcept {
    u32 h = basis;
    for (const char c : text) {
        h = (h ^ static_cast<u8>(c)) * kFnv1a32Prime;
    }
    return h;
}

[[nodiscard]] constexpr u64 fnv1a64(std::string_view text, u64 basis = kFnv1a64Offset) noexcept {
    u64 h = basis;
    for (const char c : text) {
        h = (h ^ static_cast<u8>(c)) * kFnv1a64Prime;
    }
    return h;
}

[[nodiscard]] inline u32 fnv1a32(const void* data, usize size, u32 basis = kFnv1a32Offset) noexcept {
    const auto* p = static_cast<const u8*>(data);
    u32 h = basis;
    for (usize i = 0; i < size; ++i) {
        h = (h ^ p[i]) * kFnv1a32Prime;
    }
    return h;
}

[[nodiscard]] inline u64 fnv1a64(const void* data, usize size, u64 basis = kFnv1a64Offset) noexcept {
    const auto* p = static_cast<const u8*>(data);
    u64 h = basis;
    for (usize i = 0; i < size; ++i) {
        h = (h ^ p[i]) * kFnv1a64Prime;
    }
    return h;
}

// Guards against the classic footgun fnv1a64("text", 4) silently picking the byte overload with a
// size argument: string literals must go through the string_view overloads.
template <usize N>
u32 fnv1a32(const char (&)[N], usize) = delete;
template <usize N>
u64 fnv1a64(const char (&)[N], usize) = delete;

// ---------------------------------------------------------------------------------------------------
// XXH64
// ---------------------------------------------------------------------------------------------------
namespace detail::xxh {
inline constexpr u64 kPrime1 = 0x9E3779B185EBCA87ull;
inline constexpr u64 kPrime2 = 0xC2B2AE3D27D4EB4Full;
inline constexpr u64 kPrime3 = 0x165667B19E3779F9ull;
inline constexpr u64 kPrime4 = 0x85EBCA77C2B2AE63ull;
inline constexpr u64 kPrime5 = 0x27D4EB2F165667C5ull;

[[nodiscard]] CY_FORCEINLINE constexpr u64 round(u64 acc, u64 input) noexcept {
    acc += input * kPrime2;
    acc = std::rotl(acc, 31);
    return acc * kPrime1;
}

[[nodiscard]] CY_FORCEINLINE constexpr u64 mergeRound(u64 acc, u64 value) noexcept {
    acc ^= round(0, value);
    return acc * kPrime1 + kPrime4;
}

[[nodiscard]] CY_FORCEINLINE constexpr u64 avalanche(u64 h) noexcept {
    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

/// Little-endian reads from a char sequence, usable in constant expressions.
struct ConstexprReader {
    const char* p;
    [[nodiscard]] constexpr u8 byte(usize i) const noexcept { return static_cast<u8>(p[i]); }
    [[nodiscard]] constexpr u32 read32(usize i) const noexcept {
        return static_cast<u32>(byte(i)) | (static_cast<u32>(byte(i + 1)) << 8) | (static_cast<u32>(byte(i + 2)) << 16) |
               (static_cast<u32>(byte(i + 3)) << 24);
    }
    [[nodiscard]] constexpr u64 read64(usize i) const noexcept {
        return static_cast<u64>(read32(i)) | (static_cast<u64>(read32(i + 4)) << 32);
    }
};

/// Tail processing shared by the one-shot and streaming variants (`len` < 32 remaining bytes).
template <typename Reader>
[[nodiscard]] constexpr u64 finalize(u64 h, const Reader& r, usize offset, usize len) noexcept {
    while (len >= 8) {
        h ^= round(0, r.read64(offset));
        h = std::rotl(h, 27) * kPrime1 + kPrime4;
        offset += 8;
        len -= 8;
    }
    if (len >= 4) {
        h ^= static_cast<u64>(r.read32(offset)) * kPrime1;
        h = std::rotl(h, 23) * kPrime2 + kPrime3;
        offset += 4;
        len -= 4;
    }
    while (len > 0) {
        h ^= static_cast<u64>(r.byte(offset)) * kPrime5;
        h = std::rotl(h, 11) * kPrime1;
        ++offset;
        --len;
    }
    return avalanche(h);
}

template <typename Reader>
[[nodiscard]] constexpr u64 hash(const Reader& r, usize len, u64 seed) noexcept {
    usize offset = 0;
    u64 h = 0;
    if (len >= 32) {
        u64 v1 = seed + kPrime1 + kPrime2;
        u64 v2 = seed + kPrime2;
        u64 v3 = seed;
        u64 v4 = seed - kPrime1;
        const usize limit = len - 32;
        do {
            v1 = round(v1, r.read64(offset));
            v2 = round(v2, r.read64(offset + 8));
            v3 = round(v3, r.read64(offset + 16));
            v4 = round(v4, r.read64(offset + 24));
            offset += 32;
        } while (offset <= limit);
        h = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
        h = mergeRound(h, v1);
        h = mergeRound(h, v2);
        h = mergeRound(h, v3);
        h = mergeRound(h, v4);
    } else {
        h = seed + kPrime5;
    }
    h += static_cast<u64>(len);
    return finalize(h, r, offset, len - offset);
}
} // namespace detail::xxh

/// XXH64 of `size` bytes (runtime, optimised; `data` may be unaligned; nullptr allowed if size 0).
[[nodiscard]] CYSOKL_API u64 xxh64(const void* data, usize size, u64 seed = 0) noexcept;

/// XXH64 of a string; evaluated at compile time in constant expressions.
[[nodiscard]] constexpr u64 xxh64(std::string_view text, u64 seed = 0) noexcept {
    if (std::is_constant_evaluated()) {
        return detail::xxh::hash(detail::xxh::ConstexprReader{text.data()}, text.size(), seed);
    }
    return xxh64(static_cast<const void*>(text.data()), text.size(), seed);
}

template <usize N>
u64 xxh64(const char (&)[N], usize) = delete; // see fnv1a64: use std::string_view for literals

/// Incremental XXH64: update() any number of times, digest() at any point (non-destructive).
/// Produces exactly xxh64(all bytes, seed).
class CYSOKL_API Xxh64Stream {
public:
    explicit Xxh64Stream(u64 seed = 0) noexcept { reset(seed); }
    void reset(u64 seed = 0) noexcept;
    void update(const void* data, usize size) noexcept;
    void update(std::string_view text) noexcept { update(text.data(), text.size()); }
    [[nodiscard]] u64 digest() const noexcept;

private:
    u64 acc_[4] = {};
    u64 seed_ = 0;
    u64 totalLength_ = 0;
    unsigned char buffer_[32] = {};
    u32 bufferedBytes_ = 0;
};

// ---------------------------------------------------------------------------------------------------
// Integer mixing / combining
// ---------------------------------------------------------------------------------------------------

/// Bijective 64-bit finaliser (SplitMix64 / Stafford variant 13): full avalanche.
[[nodiscard]] CY_FORCEINLINE constexpr u64 hashMix64(u64 x) noexcept {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

/// Bijective 32-bit finaliser (lowbias32).
[[nodiscard]] CY_FORCEINLINE constexpr u32 hashMix32(u32 x) noexcept {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

/// Order-dependent combination: hashCombine(hashCombine(seed, a), b).
[[nodiscard]] CY_FORCEINLINE constexpr u64 hashCombine(u64 seed, u64 value) noexcept {
    return hashMix64(seed ^ (hashMix64(value) + 0x9E3779B97F4A7C15ull + (seed << 6) + (seed >> 2)));
}

inline namespace literals {
/// Compile-time FNV-1a: switch (fnv1a64(str)) { case "jump"_hash64: ... }
consteval u64 operator""_hash64(const char* text, usize size) noexcept {
    return fnv1a64(std::string_view(text, size));
}
consteval u32 operator""_hash32(const char* text, usize size) noexcept {
    return fnv1a32(std::string_view(text, size));
}
/// Compile-time XXH64 (same value as xxh64(std::string_view) at runtime).
consteval u64 operator""_xxh64(const char* text, usize size) noexcept { return xxh64(std::string_view(text, size)); }
} // namespace literals

} // namespace cysokl
