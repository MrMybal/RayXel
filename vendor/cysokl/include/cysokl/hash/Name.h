// CySokl - Name.h
// Interned strings (similar in spirit to Unreal's FName): every distinct string is stored once in
// a global, thread-safe, append-only table, and a Name is just its 32-bit id.
//
//   Name bone("spine_03");                 // interns (or finds) the string: hash + table probe
//   if (bone == otherBone) { ... }         // 1 integer comparison
//   std::string_view s = bone.view();      // stable for the whole process lifetime
//
// - sizeof(Name) == 4, trivially copyable, zero-initialised Name == None ("").
// - Strings are never moved nor freed: view() / c_str() stay valid until process exit (including
//   during static destruction), from any thread.
// - Case-insensitive mode (NameCase::Insensitive) returns the CANONICAL id of the string: the
//   first spelling ever registered for that ASCII-case-folded string. Name("Foo", Insensitive) ==
//   Name("FOO", Insensitive). Sensitive Names keep their exact spelling; canonical() and
//   equalsIgnoreCase() bridge both worlds in O(1).
// - operator< orders by id (registration order) for fast ordered containers; use
//   Name::compareLexical() for alphabetical sorting.
// - Capacity: 16.7 million distinct strings per process.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <compare>
#include <cstddef>
#include <functional>
#include <string_view>

namespace cysokl {

enum class NameCase : u8 {
    Sensitive,   ///< "Foo" and "foo" are different Names.
    Insensitive, ///< ASCII case-folded: "Foo" and "FOO" yield the same (canonical) Name.
};

class CYSOKL_API Name {
public:
    /// The None name (id 0, empty string).
    constexpr Name() noexcept = default;

    /// Interns `text` (thread-safe). The empty string yields None.
    explicit Name(std::string_view text, NameCase mode = NameCase::Sensitive);
    explicit Name(const char* text, NameCase mode = NameCase::Sensitive);

    /// Looks `text` up WITHOUT interning it; None when absent.
    [[nodiscard]] static Name find(std::string_view text, NameCase mode = NameCase::Sensitive) noexcept;

    /// Rebuilds a Name from id(). The id must come from a Name of this process.
    [[nodiscard]] static constexpr Name fromId(u32 id) noexcept {
        Name n;
        n.id_ = id;
        return n;
    }

    [[nodiscard]] constexpr u32 id() const noexcept { return id_; }
    [[nodiscard]] constexpr bool isNone() const noexcept { return id_ == 0; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return id_ != 0; }

    [[nodiscard]] std::string_view view() const noexcept;
    /// NUL-terminated, never null ("" for None).
    [[nodiscard]] const char* c_str() const noexcept;
    [[nodiscard]] usize size() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return id_ == 0; }

    /// Canonical case-insensitive representative (itself if it was the first spelling).
    [[nodiscard]] Name canonical() const noexcept;
    [[nodiscard]] bool equalsIgnoreCase(Name other) const noexcept;

    /// <0, 0, >0 like strcmp, on the string contents.
    [[nodiscard]] static int compareLexical(Name a, Name b) noexcept;

    /// Cheap, well-distributed hash of the id (NOT a hash of the string contents: it differs
    /// between processes; never persist it).
    [[nodiscard]] constexpr u64 hash() const noexcept {
        u64 x = static_cast<u64>(id_) * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 32);
    }

    friend constexpr bool operator==(Name, Name) noexcept = default;
    friend constexpr std::strong_ordering operator<=>(Name a, Name b) noexcept { return a.id_ <=> b.id_; }

private:
    u32 id_ = 0;
};

static_assert(sizeof(Name) == 4);

struct NameTableStats {
    usize nameCount = 0;     ///< Distinct strings registered (None excluded).
    usize stringBytes = 0;   ///< Characters stored (without terminators).
    usize reservedBytes = 0; ///< Memory reserved by the table (pages, index, id blocks).
};

[[nodiscard]] CYSOKL_API NameTableStats nameTableStats() noexcept;

inline namespace literals {
/// "spine_03"_name: interns at run time (the first evaluation only costs a lookup afterwards).
[[nodiscard]] inline Name operator""_name(const char* text, usize size) { return Name(std::string_view(text, size)); }
} // namespace literals

} // namespace cysokl

template <>
struct std::hash<cysokl::Name> {
    std::size_t operator()(cysokl::Name n) const noexcept { return static_cast<std::size_t>(n.hash()); }
};
