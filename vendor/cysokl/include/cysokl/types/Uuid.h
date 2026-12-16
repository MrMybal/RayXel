// CySokl - Uuid.h
// 128-bit universally unique identifiers (RFC 9562 / RFC 4122 layout, big-endian byte order).
//
//   Uuid a = Uuid::generateV4();                               // random (OS CSPRNG)
//   Uuid b = Uuid::generateV5(Uuid::kNamespaceUrl, "cy://mesh/rock_01"); // deterministic (SHA-1)
//   constexpr Uuid c = Uuid::fromString("6ba7b810-9dad-11d1-80b4-00c04fd430c8");
//   std::string s = a.toString();                              // lowercase canonical form
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"
#include "cysokl/types/Status.h"

#include <array>
#include <compare>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace cysokl {

/// Canonical text form: 36 characters + NUL.
struct UuidString {
    char chars[37] = {};
    [[nodiscard]] const char* c_str() const noexcept { return chars; }
    [[nodiscard]] constexpr std::string_view view() const noexcept { return std::string_view(chars, 36); }
};

struct Uuid {
    std::array<u8, 16> bytes{};

    // --- standard namespaces (RFC 4122 appendix C) --------------------------------------------
    static const Uuid kNamespaceDns;
    static const Uuid kNamespaceUrl;
    static const Uuid kNamespaceOid;
    static const Uuid kNamespaceX500;

    // --- creation ------------------------------------------------------------------------------
    [[nodiscard]] static constexpr Uuid nil() noexcept { return Uuid{}; }

    /// Version 4 (122 random bits) from the operating system CSPRNG
    /// (BCrypt/RtlGenRandom via rand_s, getrandom, arc4random_buf).
    [[nodiscard]] CYSOKL_API static Uuid generateV4() noexcept;

    /// Version 5: SHA-1(namespace || name), deterministic across machines and runs.
    [[nodiscard]] CYSOKL_API static Uuid generateV5(const Uuid& nameSpace, std::string_view name) noexcept;

    /// Big-endian (network order) composition from two 64-bit halves.
    [[nodiscard]] static constexpr Uuid fromU64(u64 high, u64 low) noexcept {
        Uuid u;
        for (usize i = 0; i < 8; ++i) {
            u.bytes[i] = static_cast<u8>(high >> (56 - 8 * i));
            u.bytes[8 + i] = static_cast<u8>(low >> (56 - 8 * i));
        }
        return u;
    }

    // --- text ----------------------------------------------------------------------------------
    /// Accepts "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" (any case), optionally wrapped in {} and/or
    /// prefixed by "urn:uuid:", and the 32-digit form without dashes.
    [[nodiscard]] static constexpr std::optional<Uuid> tryParse(std::string_view text) noexcept {
        if (text.size() >= 9 && isUrnPrefix(text.substr(0, 9))) {
            text.remove_prefix(9);
        }
        if (text.size() >= 2 && text.front() == '{' && text.back() == '}') {
            text = text.substr(1, text.size() - 2);
        }
        const bool dashed = text.size() == 36;
        if (!dashed && text.size() != 32) {
            return std::nullopt;
        }
        Uuid u;
        usize pos = 0;
        for (usize i = 0; i < 16; ++i) {
            if (dashed && (pos == 8 || pos == 13 || pos == 18 || pos == 23)) {
                if (text[pos] != '-') {
                    return std::nullopt;
                }
                ++pos;
            }
            const int hi = hexValue(text[pos]);
            const int lo = hexValue(text[pos + 1]);
            if (hi < 0 || lo < 0) {
                return std::nullopt;
            }
            u.bytes[i] = static_cast<u8>((hi << 4) | lo);
            pos += 2;
        }
        return u;
    }

    /// tryParse() with an error Status (ErrorCode::InvalidArgument) on malformed input.
    [[nodiscard]] static Result<Uuid> parse(std::string_view text) noexcept {
        if (const std::optional<Uuid> u = tryParse(text)) {
            return *u;
        }
        return Status(ErrorCode::InvalidArgument, "malformed UUID string");
    }

    /// Compile-time literal; a malformed string is a compile error in constant evaluation.
    [[nodiscard]] static constexpr Uuid fromString(std::string_view text) noexcept {
        const std::optional<Uuid> u = tryParse(text);
        if (!u) {
            CY_PANIC("Uuid::fromString: malformed UUID literal");
        }
        return *u;
    }

    /// Writes the 36-character lowercase canonical form (no NUL) into `out`.
    constexpr void format(char* out) const noexcept {
        constexpr char kHex[] = "0123456789abcdef";
        usize pos = 0;
        for (usize i = 0; i < 16; ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10) {
                out[pos++] = '-';
            }
            out[pos++] = kHex[bytes[i] >> 4];
            out[pos++] = kHex[bytes[i] & 0x0F];
        }
    }

    [[nodiscard]] constexpr UuidString toChars() const noexcept {
        UuidString s;
        format(s.chars);
        s.chars[36] = '\0';
        return s;
    }

    [[nodiscard]] std::string toString() const { return std::string(toChars().view()); }

    // --- inspection ----------------------------------------------------------------------------
    [[nodiscard]] constexpr bool isNil() const noexcept {
        for (const u8 b : bytes) {
            if (b != 0) {
                return false;
            }
        }
        return true;
    }
    /// 4 for random, 5 for name-based SHA-1, ... (0 for nil).
    [[nodiscard]] constexpr u32 version() const noexcept { return static_cast<u32>(bytes[6] >> 4); }
    /// True for the RFC 4122 / 9562 variant (bits 10xx).
    [[nodiscard]] constexpr bool isRfcVariant() const noexcept { return (bytes[8] & 0xC0u) == 0x80u; }

    [[nodiscard]] constexpr u64 high() const noexcept {
        u64 v = 0;
        for (usize i = 0; i < 8; ++i) {
            v = (v << 8) | bytes[i];
        }
        return v;
    }
    [[nodiscard]] constexpr u64 low() const noexcept {
        u64 v = 0;
        for (usize i = 8; i < 16; ++i) {
            v = (v << 8) | bytes[i];
        }
        return v;
    }

    /// Well-mixed 64-bit hash (v4 bits are already random; v5 bits are SHA-1 output).
    [[nodiscard]] constexpr u64 hash() const noexcept {
        const u64 h = high() ^ (low() * 0x9E3779B97F4A7C15ull);
        return h ^ (h >> 29);
    }

    friend constexpr bool operator==(const Uuid&, const Uuid&) noexcept = default;
    friend constexpr std::strong_ordering operator<=>(const Uuid& a, const Uuid& b) noexcept {
        return a.bytes <=> b.bytes; // lexicographic on the big-endian bytes = textual order
    }

private:
    [[nodiscard]] static constexpr int hexValue(char c) noexcept {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f') {
            return c - 'a' + 10;
        }
        if (c >= 'A' && c <= 'F') {
            return c - 'A' + 10;
        }
        return -1;
    }
    [[nodiscard]] static constexpr bool isUrnPrefix(std::string_view p) noexcept {
        constexpr std::string_view kUrn = "urn:uuid:";
        for (usize i = 0; i < kUrn.size(); ++i) {
            char c = p[i];
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            }
            if (c != kUrn[i]) {
                return false;
            }
        }
        return true;
    }
};

static_assert(sizeof(Uuid) == 16 && alignof(Uuid) == 1);

inline constexpr Uuid Uuid::kNamespaceDns = Uuid::fromU64(0x6ba7b8109dad11d1ull, 0x80b400c04fd430c8ull);
inline constexpr Uuid Uuid::kNamespaceUrl = Uuid::fromU64(0x6ba7b8119dad11d1ull, 0x80b400c04fd430c8ull);
inline constexpr Uuid Uuid::kNamespaceOid = Uuid::fromU64(0x6ba7b8129dad11d1ull, 0x80b400c04fd430c8ull);
inline constexpr Uuid Uuid::kNamespaceX500 = Uuid::fromU64(0x6ba7b8149dad11d1ull, 0x80b400c04fd430c8ull);

/// Fills `out` with `size` bytes from the operating system CSPRNG. Returns false on failure.
[[nodiscard]] CYSOKL_API bool secureRandomBytes(void* out, usize size) noexcept;

} // namespace cysokl

template <>
struct std::hash<cysokl::Uuid> {
    std::size_t operator()(const cysokl::Uuid& u) const noexcept { return static_cast<std::size_t>(u.hash()); }
};
