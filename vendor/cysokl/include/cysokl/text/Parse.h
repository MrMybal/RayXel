// CySokl - Parse.h
// Reading values out of text, and the small ASCII helpers that go with it. Allocation-free, never
// throws, independent of the C locale.
//
//   const Result<i64> frames = parseInteger("1000");
//   const Result<f64> scale = parseNumber(" 0.5 ");       // surrounding blanks are ignored
//   const Result<bool> enabled = parseBool("On");         // true/false, yes/no, on/off, 1/0
//   if (equalsIgnoreCase(key, "TickRate")) { ... }
//
// Rules shared by the parse functions
// - The whole text must be the value: "12x" is an error, not 12.
// - Blanks around the value are ignored; an empty text is an error.
// - Errors: InvalidData when the text is not a value of that kind, OutOfRange when it is one but
//   does not fit.
// - Case folding is ASCII only (A-Z): what configuration keys and command names are made of.
//   Text shown to players is not compared with these.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"
#include "cysokl/types/Status.h"

#include <string_view>
#include <version>

// 1 when the standard library has std::to_chars and std::from_chars for float and double.
// libc++ has them from LLVM 20 (to_chars from LLVM 14) but does not define __cpp_lib_to_chars,
// which also asks for long double: the Android NDK took the slower fallbacks, which print 0.1f as
// 0.100000001 and refuse subnormal numbers (strtod reports ERANGE for them). Apple's libc++ is
// left out: availability there follows the deployment target.
#if (defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L) || \
    (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION >= 200000 && !defined(__APPLE__))
#define CYSOKL_HAS_FLOAT_CHARCONV 1
#else
#define CYSOKL_HAS_FLOAT_CHARCONV 0
#endif

namespace cysokl {

[[nodiscard]] constexpr char toLowerAscii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}
[[nodiscard]] constexpr char toUpperAscii(char c) noexcept {
    return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
}
/// Space, tab, carriage return, line feed, vertical tab, form feed.
[[nodiscard]] constexpr bool isBlankAscii(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}
[[nodiscard]] constexpr bool isDigitAscii(char c) noexcept { return c >= '0' && c <= '9'; }

[[nodiscard]] constexpr std::string_view trimLeft(std::string_view text) noexcept {
    while (!text.empty() && isBlankAscii(text.front())) {
        text.remove_prefix(1);
    }
    return text;
}
[[nodiscard]] constexpr std::string_view trimRight(std::string_view text) noexcept {
    while (!text.empty() && isBlankAscii(text.back())) {
        text.remove_suffix(1);
    }
    return text;
}
/// `text` without the blanks at both ends. A view into `text`.
[[nodiscard]] constexpr std::string_view trim(std::string_view text) noexcept { return trimRight(trimLeft(text)); }

[[nodiscard]] constexpr bool equalsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (usize i = 0; i < a.size(); ++i) {
        if (toLowerAscii(a[i]) != toLowerAscii(b[i])) {
            return false;
        }
    }
    return true;
}

/// Negative, zero or positive, like strcmp, letters compared without case.
[[nodiscard]] constexpr int compareIgnoreCase(std::string_view a, std::string_view b) noexcept {
    const usize common = a.size() < b.size() ? a.size() : b.size();
    for (usize i = 0; i < common; ++i) {
        const auto x = static_cast<unsigned char>(toLowerAscii(a[i]));
        const auto y = static_cast<unsigned char>(toLowerAscii(b[i]));
        if (x != y) {
            return x < y ? -1 : 1;
        }
    }
    return a.size() == b.size() ? 0 : (a.size() < b.size() ? -1 : 1);
}

[[nodiscard]] constexpr bool startsWithIgnoreCase(std::string_view text, std::string_view prefix) noexcept {
    return text.size() >= prefix.size() && equalsIgnoreCase(text.substr(0, prefix.size()), prefix);
}

/// Position of `needle` in `text`, letters compared without case; npos when absent.
[[nodiscard]] constexpr usize findIgnoreCase(std::string_view text, std::string_view needle) noexcept {
    if (needle.size() > text.size()) {
        return std::string_view::npos;
    }
    for (usize i = 0; i + needle.size() <= text.size(); ++i) {
        if (equalsIgnoreCase(text.substr(i, needle.size()), needle)) {
            return i;
        }
    }
    return std::string_view::npos;
}

/// A whole number: optional sign, then decimal digits, or 0x / 0X and hexadecimal digits.
[[nodiscard]] CYSOKL_API Result<i64> parseInteger(std::string_view text) noexcept;

/// Like parseInteger for values that are never negative: a sign is an error.
[[nodiscard]] CYSOKL_API Result<u64> parseUnsigned(std::string_view text) noexcept;

/// A real number in decimal notation, with an optional exponent: "-1.5", ".25", "3", "1e-3".
/// Always with a point, whatever the locale. Infinities and NaN are not numbers here.
[[nodiscard]] CYSOKL_API Result<f64> parseNumber(std::string_view text) noexcept;

/// true/false, yes/no, on/off, 1/0, without case.
[[nodiscard]] CYSOKL_API Result<bool> parseBool(std::string_view text) noexcept;

} // namespace cysokl
