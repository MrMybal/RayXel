// CySokl - Utf.h
// Unicode transcoding between UTF-8, UTF-16, UTF-32 and wchar_t. Allocation-free and constexpr:
// the caller provides the output buffer.
//
//   wchar_t wide[260];
//   const TranscodeResult r = utf8ToWide(path, wide, CY_ARRAY_COUNT(wide) - 1);
//   wide[r.written] = L'\0';
//   if (!r.complete()) { /* r.required code units were needed */ }
//
// Conventions
// - Text inside Cyngine is UTF-8 (char). UTF-16 / wchar_t only exist at OS boundaries (Windows).
// - Conversions write at most `capacity` code units, never half a code point, and append no
//   terminator. They report both what was written and what the complete output requires (like
//   snprintf): pass (nullptr, 0) to measure.
// - Decoding is strict: overlong forms, surrogate code points, values above U+10FFFF and
//   truncated sequences are invalid. An invalid sequence decodes as U+FFFD and consumes one
//   code unit, so conversions always make progress and never fail.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <string_view>

namespace cysokl {

/// U+FFFD REPLACEMENT CHARACTER, produced for every invalid sequence.
inline constexpr char32_t kReplacementCodePoint = 0xFFFD;
inline constexpr char32_t kMaxCodePoint = 0x10FFFF;

/// A Unicode scalar value: in range and not a surrogate.
[[nodiscard]] constexpr bool isValidCodePoint(char32_t cp) noexcept {
    return cp <= kMaxCodePoint && (cp < 0xD800 || cp > 0xDFFF);
}

/// Result of decoding one code point from the front of a string.
struct DecodedCodePoint {
    char32_t codePoint = 0; ///< kReplacementCodePoint when `valid` is false.
    u32 length = 0;         ///< Code units consumed (0 only for an empty input).
    bool valid = false;
};

// ---------------------------------------------------------------------------------------------------
// One code point at a time
// ---------------------------------------------------------------------------------------------------
[[nodiscard]] constexpr DecodedCodePoint decodeUtf8(std::string_view text) noexcept {
    if (text.empty()) {
        return {};
    }
    const auto lead = static_cast<u8>(text[0]);
    if (lead < 0x80) {
        return {lead, 1, true};
    }
    u32 extra = 0;
    char32_t cp = 0;
    char32_t minimum = 0;
    if ((lead & 0xE0) == 0xC0) {
        extra = 1;
        cp = lead & 0x1Fu;
        minimum = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
        extra = 2;
        cp = lead & 0x0Fu;
        minimum = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
        extra = 3;
        cp = lead & 0x07u;
        minimum = 0x10000;
    } else {
        return {kReplacementCodePoint, 1, false}; // stray continuation byte or 0xF8..0xFF
    }
    if (text.size() <= extra) {
        return {kReplacementCodePoint, 1, false}; // truncated
    }
    for (u32 i = 1; i <= extra; ++i) {
        const auto unit = static_cast<u8>(text[i]);
        if ((unit & 0xC0) != 0x80) {
            return {kReplacementCodePoint, 1, false};
        }
        cp = (cp << 6) | (unit & 0x3Fu);
    }
    if (cp < minimum || !isValidCodePoint(cp)) {
        return {kReplacementCodePoint, 1, false}; // overlong, surrogate or out of range
    }
    return {cp, extra + 1, true};
}

[[nodiscard]] constexpr DecodedCodePoint decodeUtf16(std::u16string_view text) noexcept {
    if (text.empty()) {
        return {};
    }
    const char32_t first = text[0];
    if (first < 0xD800 || first > 0xDFFF) {
        return {first, 1, true};
    }
    if (first <= 0xDBFF && text.size() >= 2) {
        const char32_t second = text[1];
        if (second >= 0xDC00 && second <= 0xDFFF) {
            return {0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00), 2, true};
        }
    }
    return {kReplacementCodePoint, 1, false}; // unpaired surrogate
}

/// Number of UTF-8 code units of `cp` (1..4); an invalid code point counts as U+FFFD (3).
[[nodiscard]] constexpr u32 utf8Length(char32_t cp) noexcept {
    if (!isValidCodePoint(cp)) {
        return 3;
    }
    return cp < 0x80 ? 1u : cp < 0x800 ? 2u : cp < 0x10000 ? 3u : 4u;
}

/// Number of UTF-16 code units of `cp` (1 or 2); an invalid code point counts as U+FFFD (1).
[[nodiscard]] constexpr u32 utf16Length(char32_t cp) noexcept {
    return isValidCodePoint(cp) && cp >= 0x10000 ? 2u : 1u;
}

/// Writes `cp` as UTF-8 into `out` (room for utf8Length(cp), at most 4 units). Returns the length.
constexpr u32 encodeUtf8(char32_t cp, char* out) noexcept {
    if (!isValidCodePoint(cp)) {
        cp = kReplacementCodePoint;
    }
    if (cp < 0x80) {
        out[0] = static_cast<char>(cp);
        return 1;
    }
    if (cp < 0x800) {
        out[0] = static_cast<char>(0xC0 | (cp >> 6));
        out[1] = static_cast<char>(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = static_cast<char>(0xE0 | (cp >> 12));
        out[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out[2] = static_cast<char>(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = static_cast<char>(0xF0 | (cp >> 18));
    out[1] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out[2] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[3] = static_cast<char>(0x80 | (cp & 0x3F));
    return 4;
}

/// Writes `cp` as UTF-16 into `out` (room for utf16Length(cp), at most 2 units). Returns the length.
constexpr u32 encodeUtf16(char32_t cp, char16_t* out) noexcept {
    if (!isValidCodePoint(cp)) {
        cp = kReplacementCodePoint;
    }
    if (cp < 0x10000) {
        out[0] = static_cast<char16_t>(cp);
        return 1;
    }
    cp -= 0x10000;
    out[0] = static_cast<char16_t>(0xD800 + (cp >> 10));
    out[1] = static_cast<char16_t>(0xDC00 + (cp & 0x3FF));
    return 2;
}

// ---------------------------------------------------------------------------------------------------
// Inspection
// ---------------------------------------------------------------------------------------------------
[[nodiscard]] constexpr bool isValidUtf8(std::string_view text) noexcept {
    while (!text.empty()) {
        const DecodedCodePoint d = decodeUtf8(text);
        if (!d.valid) {
            return false;
        }
        text.remove_prefix(d.length);
    }
    return true;
}

/// Number of code points (an invalid byte counts as one U+FFFD).
[[nodiscard]] constexpr usize utf8CodePointCount(std::string_view text) noexcept {
    usize count = 0;
    while (!text.empty()) {
        text.remove_prefix(decodeUtf8(text).length);
        ++count;
    }
    return count;
}

/// Largest length <= maxBytes at which `text` can be cut without splitting a code point.
[[nodiscard]] constexpr usize utf8TruncatedLength(std::string_view text, usize maxBytes) noexcept {
    if (maxBytes >= text.size()) {
        return text.size();
    }
    usize length = maxBytes;
    // Step back over continuation bytes (at most 3) to the start of the code point being cut.
    for (u32 i = 0; i < 3 && length > 0 && (static_cast<u8>(text[length]) & 0xC0) == 0x80; ++i) {
        --length;
    }
    return length;
}

// ---------------------------------------------------------------------------------------------------
// Whole-string conversions (see the conventions at the top of the file)
// ---------------------------------------------------------------------------------------------------
struct TranscodeResult {
    usize written = 0;  ///< Code units stored in the output buffer (<= capacity).
    usize required = 0; ///< Code units the complete conversion needs.

    /// true when the whole input was converted into the buffer.
    [[nodiscard]] constexpr bool complete() const noexcept { return written == required; }
};

namespace detail {
/// Bookkeeping shared by the conversions: once a code point does not fit, nothing more is written.
struct TranscodeCursor {
    TranscodeResult result;
    bool room = true;

    [[nodiscard]] constexpr bool fits(u32 units, usize capacity) noexcept {
        result.required += units;
        if (room && result.written + units <= capacity) {
            return true;
        }
        room = false;
        return false;
    }
};
} // namespace detail

constexpr TranscodeResult utf8ToUtf16(std::string_view in, char16_t* out, usize capacity) noexcept {
    detail::TranscodeCursor cursor;
    while (!in.empty()) {
        const DecodedCodePoint d = decodeUtf8(in);
        in.remove_prefix(d.length);
        if (cursor.fits(utf16Length(d.codePoint), capacity)) {
            cursor.result.written += encodeUtf16(d.codePoint, out + cursor.result.written);
        }
    }
    return cursor.result;
}

constexpr TranscodeResult utf16ToUtf8(std::u16string_view in, char* out, usize capacity) noexcept {
    detail::TranscodeCursor cursor;
    while (!in.empty()) {
        const DecodedCodePoint d = decodeUtf16(in);
        in.remove_prefix(d.length);
        if (cursor.fits(utf8Length(d.codePoint), capacity)) {
            cursor.result.written += encodeUtf8(d.codePoint, out + cursor.result.written);
        }
    }
    return cursor.result;
}

constexpr TranscodeResult utf8ToUtf32(std::string_view in, char32_t* out, usize capacity) noexcept {
    detail::TranscodeCursor cursor;
    while (!in.empty()) {
        const DecodedCodePoint d = decodeUtf8(in);
        in.remove_prefix(d.length);
        if (cursor.fits(1, capacity)) {
            out[cursor.result.written++] = d.codePoint;
        }
    }
    return cursor.result;
}

constexpr TranscodeResult utf32ToUtf8(std::u32string_view in, char* out, usize capacity) noexcept {
    detail::TranscodeCursor cursor;
    for (const char32_t cp : in) {
        if (cursor.fits(utf8Length(cp), capacity)) {
            cursor.result.written += encodeUtf8(cp, out + cursor.result.written);
        }
    }
    return cursor.result;
}

// ---------------------------------------------------------------------------------------------------
// wchar_t bridge: UTF-16 on Windows, UTF-32 elsewhere (the encoding the OS APIs expect)
// ---------------------------------------------------------------------------------------------------
inline constexpr bool kWideIsUtf16 = sizeof(wchar_t) == 2;

constexpr TranscodeResult utf8ToWide(std::string_view in, wchar_t* out, usize capacity) noexcept {
    detail::TranscodeCursor cursor;
    while (!in.empty()) {
        const DecodedCodePoint d = decodeUtf8(in);
        in.remove_prefix(d.length);
        char16_t pair[2] = {};
        const u32 units = kWideIsUtf16 ? encodeUtf16(d.codePoint, pair) : 1u;
        if (cursor.fits(units, capacity)) {
            if (kWideIsUtf16) {
                for (u32 i = 0; i < units; ++i) {
                    out[cursor.result.written++] = static_cast<wchar_t>(pair[i]);
                }
            } else {
                out[cursor.result.written++] = static_cast<wchar_t>(d.codePoint);
            }
        }
    }
    return cursor.result;
}

constexpr TranscodeResult wideToUtf8(std::wstring_view in, char* out, usize capacity) noexcept {
    detail::TranscodeCursor cursor;
    while (!in.empty()) {
        char32_t cp = 0;
        if (kWideIsUtf16) {
            const bool hasNext = in.size() > 1;
            const char16_t pair[2] = {static_cast<char16_t>(in[0]),
                                      hasNext ? static_cast<char16_t>(in[1]) : char16_t{0}};
            const DecodedCodePoint d = decodeUtf16(std::u16string_view(pair, hasNext ? 2 : 1));
            cp = d.codePoint;
            in.remove_prefix(d.length);
        } else {
            cp = static_cast<char32_t>(in[0]);
            in.remove_prefix(1);
        }
        if (cursor.fits(utf8Length(cp), capacity)) {
            cursor.result.written += encodeUtf8(cp, out + cursor.result.written);
        }
    }
    return cursor.result;
}

} // namespace cysokl
