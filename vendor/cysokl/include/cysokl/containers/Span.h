// CySokl - Span.h
// Non-owning views: Span<T> (std::span), ByteSpan, StrView, plus bounds-safe helpers.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <cstddef>
#include <span>
#include <string_view>
#include <type_traits>

namespace cysokl {

template <typename T, usize Extent = std::dynamic_extent>
using Span = std::span<T, Extent>;

using ByteSpan = std::span<const std::byte>;
using MutableByteSpan = std::span<std::byte>;
using StrView = std::string_view;

inline constexpr usize kNpos = ~usize{0};

/// Raw bytes of a trivially copyable object (serialisation, hashing).
template <typename T>
    requires std::is_trivially_copyable_v<T>
[[nodiscard]] ByteSpan objectBytes(const T& object) noexcept {
    return ByteSpan(reinterpret_cast<const std::byte*>(&object), sizeof(T));
}

template <typename T>
    requires(std::is_trivially_copyable_v<T> && !std::is_const_v<T>)
[[nodiscard]] MutableByteSpan objectBytesMutable(T& object) noexcept {
    return MutableByteSpan(reinterpret_cast<std::byte*>(&object), sizeof(T));
}

[[nodiscard]] inline ByteSpan toBytes(std::string_view text) noexcept {
    return ByteSpan(reinterpret_cast<const std::byte*>(text.data()), text.size());
}

[[nodiscard]] inline std::string_view toStringView(ByteSpan bytes) noexcept {
    return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

/// Sub-view that never goes out of bounds: offset and count are clamped to the source.
template <typename T, usize E>
[[nodiscard]] constexpr Span<T> subspanClamped(Span<T, E> source, usize offset, usize count = kNpos) noexcept {
    if (offset >= source.size()) {
        return Span<T>();
    }
    const usize available = source.size() - offset;
    return Span<T>(source.data() + offset, count < available ? count : available);
}

/// true if `inner` lies entirely within `outer` (pointer-range check).
template <typename T, typename U>
[[nodiscard]] bool spanContains(Span<T> outer, Span<U> inner) noexcept {
    const auto* ob = reinterpret_cast<const std::byte*>(outer.data());
    const auto* ib = reinterpret_cast<const std::byte*>(inner.data());
    const uptr o = reinterpret_cast<uptr>(ob);
    const uptr i = reinterpret_cast<uptr>(ib);
    return i >= o && i + inner.size_bytes() <= o + outer.size_bytes();
}

} // namespace cysokl
