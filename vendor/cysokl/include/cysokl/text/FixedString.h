// CySokl - FixedString.h
// FixedString<N>: a string of at most N bytes stored inline. Never allocates, always
// NUL-terminated, trivially copyable.
//
//   FixedString<63> label("Draw ");
//   label.appendFormat("%u meshes", count);
//   FixedString<255> path = FixedString<255>::format("%s/%s.cyasset", dir, name.c_str());
//   log(label.c_str());                     // or label.view() / implicit std::string_view
//
// - Text that does not fit is TRUNCATED, on a UTF-8 code point boundary (never half a
//   character). assign / append / appendFormat return false when that happened, so callers that
//   care can check; those that only build a debug label can ignore it.
// - Use it for transient text: log lines, debug names, paths, formatted messages. Identifiers
//   that are compared or stored a lot belong in Name (hash/Name.h).
// - Hashes like any string (hashOf(FixedString) == hashOf(std::string_view)), so a
//   HashMap<FixedString<31>, V> accepts string_view lookups.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/text/Utf.h"
#include "cysokl/types/Primitives.h"

#include <compare>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace cysokl {

template <usize N>
class FixedString {
    static_assert(N >= 1, "FixedString needs room for at least one character");
    static_assert(N <= 0xFFFFFFFFull, "FixedString capacity is limited to 4 GiB");

    using SizeType = std::conditional_t<(N <= 0xFF), u8, std::conditional_t<(N <= 0xFFFF), u16, u32>>;

public:
    using value_type = char;
    using iterator = char*;
    using const_iterator = const char*;

    constexpr FixedString() noexcept = default;
    constexpr FixedString(std::string_view text) noexcept { assign(text); } // implicit: FixedString<31> s = "x";
    constexpr FixedString(const char* text) noexcept {
        assign(text != nullptr ? std::string_view(text) : std::string_view());
    }
    template <usize M>
    constexpr explicit FixedString(const FixedString<M>& other) noexcept {
        assign(other.view());
    }

    /// printf-style construction (truncates like appendFormat).
    [[nodiscard]] CY_PRINTF_FORMAT(1, 2) static FixedString format(const char* fmt, ...) {
        FixedString result;
        std::va_list args;
        va_start(args, fmt);
        result.appendFormatV(fmt, args);
        va_end(args);
        return result;
    }

    // --- capacity --------------------------------------------------------------------------
    [[nodiscard]] constexpr usize size() const noexcept { return size_; }
    [[nodiscard]] constexpr usize length() const noexcept { return size_; }
    [[nodiscard]] static constexpr usize capacity() noexcept { return N; }
    [[nodiscard]] constexpr usize remaining() const noexcept { return N - size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] constexpr bool full() const noexcept { return size_ == N; }

    // --- access ----------------------------------------------------------------------------
    [[nodiscard]] constexpr const char* c_str() const noexcept { return data_; }
    [[nodiscard]] constexpr const char* data() const noexcept { return data_; }
    [[nodiscard]] constexpr char* data() noexcept { return data_; }
    [[nodiscard]] constexpr std::string_view view() const noexcept { return std::string_view(data_, size_); }
    constexpr operator std::string_view() const noexcept { return view(); } // implicit by design

    [[nodiscard]] constexpr char operator[](usize i) const noexcept {
        CY_ASSERT_MSG(i < size_, "FixedString index %zu out of range (size %zu)", i, static_cast<usize>(size_));
        return data_[i];
    }
    [[nodiscard]] constexpr char& operator[](usize i) noexcept {
        CY_ASSERT_MSG(i < size_, "FixedString index %zu out of range (size %zu)", i, static_cast<usize>(size_));
        return data_[i];
    }
    [[nodiscard]] constexpr char front() const noexcept { return (*this)[0]; }
    [[nodiscard]] constexpr char back() const noexcept { return (*this)[size_ - 1u]; }

    [[nodiscard]] constexpr iterator begin() noexcept { return data_; }
    [[nodiscard]] constexpr iterator end() noexcept { return data_ + size_; }
    [[nodiscard]] constexpr const_iterator begin() const noexcept { return data_; }
    [[nodiscard]] constexpr const_iterator end() const noexcept { return data_ + size_; }

    // --- modifiers (return false when the text had to be truncated) -------------------------
    constexpr void clear() noexcept {
        size_ = 0;
        data_[0] = '\0';
    }

    constexpr bool assign(std::string_view text) noexcept {
        size_ = 0;
        return append(text);
    }

    constexpr bool append(std::string_view text) noexcept {
        const usize room = N - size_;
        const usize count = utf8TruncatedLength(text, room);
        for (usize i = 0; i < count; ++i) {
            data_[size_ + i] = text[i];
        }
        setSize(size_ + count);
        return count == text.size();
    }

    constexpr bool append(char c) noexcept {
        if (size_ == N) {
            return false;
        }
        data_[size_] = c;
        setSize(size_ + 1u);
        return true;
    }

    /// Appends a code point encoded as UTF-8 (all of it or nothing).
    constexpr bool appendCodePoint(char32_t cp) noexcept {
        char units[4] = {};
        return appendWhole(std::string_view(units, encodeUtf8(cp, units)));
    }

    /// Appends `text` only if it fits entirely.
    constexpr bool appendWhole(std::string_view text) noexcept {
        if (text.size() > N - size_) {
            return false;
        }
        return append(text);
    }

    CY_PRINTF_FORMAT(2, 3) bool appendFormat(const char* fmt, ...) {
        std::va_list args;
        va_start(args, fmt);
        const bool complete = appendFormatV(fmt, args);
        va_end(args);
        return complete;
    }

    CY_PRINTF_FORMAT(2, 0) bool appendFormatV(const char* fmt, std::va_list args) {
        const usize room = N - size_;
        // An argument may point into this very string ("%s" of its own c_str()), whose terminator
        // the first byte written would replace: the output is produced apart, then copied. vsnprintf
        // writes at most room + 1 bytes (terminator included) and returns the length the complete
        // output needs.
        char output[N + 1];
        const int needed = std::vsnprintf(output, room + 1, fmt, args);
        if (needed < 0) {
            return false; // encoding error: the text is unchanged
        }
        const auto wanted = static_cast<usize>(needed);
        const bool complete = wanted <= room;
        // Truncated by vsnprintf at a byte boundary: back off to a code point boundary.
        const usize count = complete ? wanted : utf8TruncatedTail(std::string_view(output, room));
        std::memcpy(data_ + size_, output, count);
        setSize(size_ + count);
        return complete;
    }

    FixedString& operator+=(std::string_view text) noexcept {
        append(text);
        return *this;
    }
    FixedString& operator+=(char c) noexcept {
        append(c);
        return *this;
    }

    /// Shrinks to `count` bytes (no-op when already shorter). Does not check UTF-8 boundaries.
    constexpr void truncate(usize count) noexcept {
        if (count < size_) {
            setSize(count);
        }
    }

    constexpr void popBack() noexcept {
        CY_ASSERT_MSG(size_ > 0, "FixedString::popBack on an empty string");
        setSize(size_ - 1u);
    }

    /// After writing through data(): sets the length (count <= capacity()) and terminates.
    constexpr void setLength(usize count) noexcept {
        CY_ASSERT_MSG(count <= N, "FixedString::setLength %zu exceeds the capacity %zu", count, N);
        setSize(count < N ? count : N);
    }

    // --- comparison ------------------------------------------------------------------------
    [[nodiscard]] constexpr bool startsWith(std::string_view prefix) const noexcept {
        return view().starts_with(prefix);
    }
    [[nodiscard]] constexpr bool endsWith(std::string_view suffix) const noexcept { return view().ends_with(suffix); }
    [[nodiscard]] constexpr usize find(std::string_view needle, usize from = 0) const noexcept {
        return view().find(needle, from); // std::string_view::npos == kNpos when absent
    }
    [[nodiscard]] constexpr bool contains(std::string_view needle) const noexcept {
        return view().find(needle) != std::string_view::npos;
    }

    friend constexpr bool operator==(const FixedString& a, const FixedString& b) noexcept {
        return a.view() == b.view();
    }
    template <usize M>
    friend constexpr bool operator==(const FixedString& a, const FixedString<M>& b) noexcept {
        return a.view() == b.view();
    }
    friend constexpr bool operator==(const FixedString& a, std::string_view b) noexcept { return a.view() == b; }
    friend constexpr bool operator==(const FixedString& a, const char* b) noexcept {
        return a.view() == std::string_view(b);
    }
    friend constexpr std::strong_ordering operator<=>(const FixedString& a, const FixedString& b) noexcept {
        return a.view() <=> b.view();
    }

private:
    constexpr void setSize(usize count) noexcept {
        size_ = static_cast<SizeType>(count);
        data_[count] = '\0';
    }

    /// Length of the longest prefix of `text` that does not end inside a code point.
    [[nodiscard]] static constexpr usize utf8TruncatedTail(std::string_view text) noexcept {
        usize length = text.size();
        // Find the lead byte of the last (possibly cut) sequence, at most 3 bytes back.
        usize back = 0;
        while (back < 4 && back < length && (static_cast<u8>(text[length - 1 - back]) & 0xC0) == 0x80) {
            ++back;
        }
        if (back < length) {
            const auto lead = static_cast<u8>(text[length - 1 - back]);
            const usize expected = lead < 0x80 ? 1u : (lead & 0xE0) == 0xC0 ? 2u : (lead & 0xF0) == 0xE0 ? 3u : 4u;
            if (expected > back + 1) {
                length -= back + 1; // the last sequence is incomplete: drop it
            }
        }
        return length;
    }

    char data_[N + 1] = {};
    SizeType size_ = 0;
};

static_assert(std::is_trivially_copyable_v<FixedString<15>>);
static_assert(sizeof(FixedString<15>) == 17);

} // namespace cysokl
