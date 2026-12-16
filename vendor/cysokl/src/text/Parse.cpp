// CySokl - Parse.cpp
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/text/Parse.h"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <version>

namespace cysokl {

namespace {

[[nodiscard]] constexpr int hexDigit(char c) noexcept {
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

struct Magnitude {
    u64 value = 0;
    ErrorCode error = ErrorCode::Ok;
};

/// Digits only, no sign: decimal, or hexadecimal after 0x.
[[nodiscard]] Magnitude parseMagnitude(std::string_view digits) noexcept {
    Magnitude result;
    if (digits.empty()) {
        result.error = ErrorCode::InvalidData;
        return result;
    }
    constexpr u64 kMost = std::numeric_limits<u64>::max();
    if (digits.size() > 2 && digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X')) {
        for (const char c : digits.substr(2)) {
            const int digit = hexDigit(c);
            if (digit < 0) {
                result.error = ErrorCode::InvalidData;
                return result;
            }
            if (result.value > (kMost >> 4)) {
                result.error = ErrorCode::OutOfRange; // keep reading: a bad digit further on is InvalidData
                continue;
            }
            result.value = (result.value << 4) | static_cast<u64>(digit);
        }
        return result;
    }
    for (const char c : digits) {
        if (!isDigitAscii(c)) {
            result.error = ErrorCode::InvalidData;
            return result;
        }
        const u64 digit = static_cast<u64>(c - '0');
        if (result.error == ErrorCode::OutOfRange || result.value > (kMost - digit) / 10) {
            result.error = ErrorCode::OutOfRange;
            continue;
        }
        result.value = result.value * 10 + digit;
    }
    return result;
}

} // namespace

Result<i64> parseInteger(std::string_view text) noexcept {
    text = trim(text);
    bool negative = false;
    if (!text.empty() && (text.front() == '-' || text.front() == '+')) {
        negative = text.front() == '-';
        text.remove_prefix(1);
    }
    const Magnitude magnitude = parseMagnitude(text);
    if (magnitude.error == ErrorCode::InvalidData) {
        return Status(ErrorCode::InvalidData, "not an integer");
    }
    constexpr u64 kMostPositive = static_cast<u64>(std::numeric_limits<i64>::max());
    if (magnitude.error == ErrorCode::OutOfRange || magnitude.value > kMostPositive + (negative ? 1 : 0)) {
        return Status(ErrorCode::OutOfRange, "integer out of range");
    }
    if (negative) {
        // Written this way, the most negative value does not overflow on the way.
        return static_cast<i64>(~magnitude.value + 1);
    }
    return static_cast<i64>(magnitude.value);
}

Result<u64> parseUnsigned(std::string_view text) noexcept {
    text = trim(text);
    const Magnitude magnitude = parseMagnitude(text);
    if (magnitude.error == ErrorCode::InvalidData) {
        return Status(ErrorCode::InvalidData, "not an unsigned integer");
    }
    if (magnitude.error == ErrorCode::OutOfRange) {
        return Status(ErrorCode::OutOfRange, "integer out of range");
    }
    return magnitude.value;
}

Result<f64> parseNumber(std::string_view text) noexcept {
    text = trim(text);
    // The shape is checked here, so that every platform accepts exactly the same texts:
    //   [+-] digits [. digits] [(e|E) [+-] digits]     with at least one digit before the exponent
    usize i = 0;
    const usize size = text.size();
    if (i < size && (text[i] == '+' || text[i] == '-')) {
        ++i;
    }
    usize mantissaDigits = 0;
    while (i < size && isDigitAscii(text[i])) {
        ++i;
        ++mantissaDigits;
    }
    if (i < size && text[i] == '.') {
        ++i;
        while (i < size && isDigitAscii(text[i])) {
            ++i;
            ++mantissaDigits;
        }
    }
    if (mantissaDigits == 0) {
        return Status(ErrorCode::InvalidData, "not a number");
    }
    if (i < size && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        if (i < size && (text[i] == '+' || text[i] == '-')) {
            ++i;
        }
        usize exponentDigits = 0;
        while (i < size && isDigitAscii(text[i])) {
            ++i;
            ++exponentDigits;
        }
        if (exponentDigits == 0) {
            return Status(ErrorCode::InvalidData, "not a number");
        }
    }
    if (i != size) {
        return Status(ErrorCode::InvalidData, "not a number");
    }

    // The conversion itself is left to the library: rounding a decimal text to the nearest
    // double correctly is not something to rewrite.
    const bool plus = text.front() == '+'; // from_chars takes '-' but not '+'
    const std::string_view digits = plus ? text.substr(1) : text;
    f64 value = 0.0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    const std::from_chars_result result = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (result.ec == std::errc::result_out_of_range) {
        return Status(ErrorCode::OutOfRange, "number out of range");
    }
    if (result.ec != std::errc()) {
        return Status(ErrorCode::InvalidData, "not a number");
    }
#else
    // Standard libraries without floating-point from_chars: strtod, on a terminated copy. The
    // shape check above already refused anything a locale could read differently, except the
    // decimal point itself; the engine never changes the C locale.
    char buffer[512];
    if (digits.size() >= sizeof(buffer)) {
        return Status(ErrorCode::OutOfRange, "number too long");
    }
    std::memcpy(buffer, digits.data(), digits.size());
    buffer[digits.size()] = '\0';
    char* end = nullptr;
    errno = 0;
    value = std::strtod(buffer, &end);
    if (end != buffer + digits.size()) {
        return Status(ErrorCode::InvalidData, "not a number");
    }
    if (errno == ERANGE) {
        return Status(ErrorCode::OutOfRange, "number out of range");
    }
#endif
    if (!std::isfinite(value)) {
        return Status(ErrorCode::OutOfRange, "number out of range");
    }
    return value;
}

Result<bool> parseBool(std::string_view text) noexcept {
    text = trim(text);
    if (equalsIgnoreCase(text, "true") || equalsIgnoreCase(text, "yes") || equalsIgnoreCase(text, "on") ||
        text == "1") {
        return true;
    }
    if (equalsIgnoreCase(text, "false") || equalsIgnoreCase(text, "no") || equalsIgnoreCase(text, "off") ||
        text == "0") {
        return false;
    }
    return Status(ErrorCode::InvalidData, "not a boolean");
}

} // namespace cysokl
