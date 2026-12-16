// CySokl - Hasher.h
// Default hashing of keys for HashMap / HashSet, usable on its own:
//
//   u64 h = hashOf(entity);                       // one value
//   u64 k = hashOfAll(meshId, materialId, lod);   // composite key
//
// hashOf(v) picks, in this order:
//   1. v.hash()                          Name, Uuid, GenHandle, TypeId, IntrusivePtr, your own types
//   2. XXH64 of the characters           anything convertible to std::string_view (std::string,
//                                        FixedString, const char*, literals): "abc", std::string("abc")
//                                        and std::string_view("abc") hash alike (heterogeneous lookup).
//                                        EqualTo compares such keys by content too, so a
//                                        HashMap<const char*, V> is keyed by text (the strings must
//                                        outlive the map).
//   3. the value itself                  integers, enums, bool, pointers (address), f32 / f64
//   4. std::hash<T>                      everything else that enables it
//
// The result may be weak (identity for integers): the containers always pass it through
// hashMix64 before use. Values are process-independent only when the source hash is (never
// persist a hash that came from Name::hash() or from a pointer).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/hash/Hash.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <bit>
#include <concepts>
#include <string_view>
#include <type_traits>

namespace cysokl {

namespace detail {

template <typename T>
concept HasHashMember = requires(const T& v) {
    { v.hash() } -> std::convertible_to<u64>;
};

template <typename T>
concept StringViewLike = std::is_convertible_v<const T&, std::string_view>;

template <typename T>
concept StdHashable = requires(const T& v) {
    { std::hash<T>{}(v) } -> std::convertible_to<usize>;
};

template <std::floating_point F>
[[nodiscard]] constexpr u64 hashFloat(F v) noexcept {
    static_assert(sizeof(F) == 4 || sizeof(F) == 8, "hashOf supports f32 and f64 only");
    if (v == F{0}) {
        return 0; // +0.0 and -0.0 compare equal: they must hash alike
    }
    if constexpr (sizeof(F) == 4) {
        return std::bit_cast<u32>(v);
    } else {
        return std::bit_cast<u64>(v);
    }
}

template <typename P>
[[nodiscard]] inline u64 hashPointer(P pointer) noexcept {
    return static_cast<u64>(reinterpret_cast<uptr>(pointer));
}

} // namespace detail

template <typename T>
[[nodiscard]] constexpr u64 hashOf(const T& value) noexcept {
    if constexpr (detail::HasHashMember<T>) {
        return static_cast<u64>(value.hash());
    } else if constexpr (detail::StringViewLike<T>) {
        return xxh64(std::string_view(value));
    } else if constexpr (std::is_enum_v<T>) {
        return static_cast<u64>(static_cast<std::underlying_type_t<T>>(value));
    } else if constexpr (std::is_integral_v<T>) {
        return static_cast<u64>(value);
    } else if constexpr (std::is_floating_point_v<T>) {
        return detail::hashFloat(value);
    } else if constexpr (std::is_pointer_v<T>) {
        return detail::hashPointer(value);
    } else {
        static_assert(detail::StdHashable<T>,
                      "cysokl::hashOf<T>: give T a `u64 hash() const` member, specialise std::hash<T>, or pass "
                      "your own hasher to the container");
        return static_cast<u64>(std::hash<T>{}(value));
    }
}

/// Order-dependent hash of several values (composite keys).
template <typename... Ts>
[[nodiscard]] constexpr u64 hashOfAll(const Ts&... values) noexcept {
    u64 h = 0x9E3779B97F4A7C15ull;
    ((h = hashCombine(h, hashOf(values))), ...);
    return h;
}

/// Types hashOf() accepts.
template <typename T>
concept Hashable = detail::HasHashMember<T> || detail::StringViewLike<T> || std::is_enum_v<T> ||
                   std::is_integral_v<T> || std::is_floating_point_v<T> || std::is_pointer_v<T> ||
                   detail::StdHashable<T>;

/// Default hasher of the CySokl hash containers (transparent: accepts any hashable type).
struct Hasher {
    template <Hashable T>
    [[nodiscard]] constexpr u64 operator()(const T& value) const noexcept {
        return hashOf(value);
    }
};

/// Default key equality of the CySokl hash containers (transparent: a == b for any pair of types).
/// Two string-like operands compare by content, exactly as they hash: C strings (`const char*`)
/// are therefore keys by text, not by address.
struct EqualTo {
    template <typename L, typename R>
    [[nodiscard]] constexpr bool operator()(const L& a, const R& b) const {
        if constexpr (detail::StringViewLike<L> && detail::StringViewLike<R>) {
            return std::string_view(a) == std::string_view(b);
        } else {
            return a == b;
        }
    }
};

} // namespace cysokl
