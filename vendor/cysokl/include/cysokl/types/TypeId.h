// CySokl - TypeId.h
// Compile-time type identity without RTTI (works with -fno-rtti / /GR-).
//
//   constexpr TypeId id = typeId<Transform>();      // 8 bytes, comparable, hashable
//   std::string_view n  = typeName<Transform>();    // "game::Transform"
//   TypeInfo info       = typeInfo<Transform>();    // id + name + size + alignment
//
// The id is the XXH64 of the type name, so it does NOT depend on the address of a static object:
// the executable, Cyngine Core and every plugin compute the same id for the same type.
//
// Stability
// - By default the name comes from the compiler (__FUNCSIG__ / __PRETTY_FUNCTION__). It is the
//   same in every module built with the same compiler, but spellings differ between compilers
//   (template arguments, anonymous namespaces...): such ids must not be persisted or sent over
//   the network.
// - CY_STABLE_TYPE_NAME(Type, "Game.Transform") pins the name: the id is then identical on every
//   compiler and platform, and safe to persist. Use it for anything serialised or replicated.
// - cv-qualifiers and references are ignored: typeId<const T&>() == typeId<T>().
// - Two different names colliding on 64 bits is astronomically unlikely but not impossible: a
//   registry that needs certainty should compare TypeInfo::name when ids match.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/hash/Hash.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <compare>
#include <cstddef>
#include <initializer_list>
#include <string_view>
#include <type_traits>

namespace cysokl {

/// Specialise through CY_STABLE_TYPE_NAME to give a type a portable, persistable name.
template <typename T>
struct StableTypeName {
    static constexpr std::string_view value{};
};

namespace detail {

/// Full signature of this very function, which contains the spelling of T.
template <typename T>
[[nodiscard]] constexpr std::string_view rawTypeSignature() noexcept {
    return CY_FUNCTION_NAME;
}

/// The signature is "<prefix>T<suffix>": measure both parts once with a type of known spelling.
struct TypeNameAffixes {
    usize prefix;
    usize suffix;
};
[[nodiscard]] constexpr TypeNameAffixes typeNameAffixes() noexcept {
    constexpr std::string_view probe = "double";
    const std::string_view signature = rawTypeSignature<double>();
    const usize start = signature.find(probe);
    return TypeNameAffixes{start, signature.size() - start - probe.size()};
}

template <typename T>
[[nodiscard]] constexpr std::string_view compilerTypeName() noexcept {
    constexpr TypeNameAffixes affixes = typeNameAffixes();
    std::string_view name = rawTypeSignature<T>();
    name.remove_prefix(affixes.prefix);
    name.remove_suffix(affixes.suffix);
    // MSVC prefixes user types with their class-key: drop it so that "struct Foo" reads "Foo".
    for (const std::string_view key : {std::string_view("class "), std::string_view("struct "),
                                       std::string_view("enum "), std::string_view("union ")}) {
        if (name.starts_with(key)) {
            name.remove_prefix(key.size());
            break;
        }
    }
    return name;
}

} // namespace detail

/// Name of T (cv-qualifiers and references removed): the pinned name when CY_STABLE_TYPE_NAME was
/// used, otherwise the compiler's spelling. Valid for the whole program; NOT NUL-terminated.
template <typename T>
[[nodiscard]] constexpr std::string_view typeName() noexcept {
    using Bare = std::remove_cvref_t<T>;
    if constexpr (!StableTypeName<Bare>::value.empty()) {
        return StableTypeName<Bare>::value;
    } else {
        return detail::compilerTypeName<Bare>();
    }
}

/// Identity of a type: a 64-bit hash of its name. Zero-initialised TypeId is invalid.
class TypeId {
public:
    constexpr TypeId() noexcept = default;

    template <typename T>
    [[nodiscard]] static constexpr TypeId of() noexcept {
        return fromName(typeName<T>());
    }

    /// Id of the type whose (stable) name is `name`; lets tools and loaders rebuild an id from text.
    [[nodiscard]] static constexpr TypeId fromName(std::string_view name) noexcept {
        const u64 hash = xxh64(name);
        return TypeId(hash != 0 ? hash : 1); // 0 is reserved for the invalid id
    }

    [[nodiscard]] static constexpr TypeId fromValue(u64 value) noexcept { return TypeId(value); }

    [[nodiscard]] constexpr u64 value() const noexcept { return value_; }
    [[nodiscard]] constexpr u64 hash() const noexcept { return value_; }
    [[nodiscard]] constexpr bool isValid() const noexcept { return value_ != 0; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return value_ != 0; }

    friend constexpr bool operator==(TypeId, TypeId) noexcept = default;
    friend constexpr std::strong_ordering operator<=>(TypeId a, TypeId b) noexcept { return a.value_ <=> b.value_; }

private:
    constexpr explicit TypeId(u64 value) noexcept : value_(value) {}
    u64 value_ = 0;
};

static_assert(sizeof(TypeId) == 8 && std::is_trivially_copyable_v<TypeId>);

template <typename T>
[[nodiscard]] constexpr TypeId typeId() noexcept {
    return TypeId::of<T>();
}

/// Run-time description of a type, enough to store values of unknown types (ECS, variants).
struct TypeInfo {
    TypeId id;
    std::string_view name;
    usize size = 0;      ///< sizeof(T); 0 for void and incomplete-by-design tags.
    usize alignment = 0; ///< alignof(T); 0 for void.
    bool trivialCopy = false;    ///< memcpy is a valid copy / relocation.
    bool trivialDestroy = false; ///< no destructor call needed.

    friend constexpr bool operator==(const TypeInfo& a, const TypeInfo& b) noexcept { return a.id == b.id; }
};

template <typename T>
[[nodiscard]] constexpr TypeInfo typeInfo() noexcept {
    using Bare = std::remove_cvref_t<T>;
    if constexpr (std::is_void_v<Bare>) {
        return TypeInfo{typeId<Bare>(), typeName<Bare>(), 0, 0, false, false};
    } else {
        return TypeInfo{typeId<Bare>(),
                        typeName<Bare>(),
                        sizeof(Bare),
                        alignof(Bare),
                        std::is_trivially_copyable_v<Bare>,
                        std::is_trivially_destructible_v<Bare>};
    }
}

} // namespace cysokl

/// Pins the name (and therefore the TypeId) of `Type` on every compiler and platform.
/// Use at global namespace scope, once, in a header seen by every user of the type:
///     CY_STABLE_TYPE_NAME(game::Transform, "Game.Transform");
#define CY_STABLE_TYPE_NAME(Type, name)                                                            \
    template <>                                                                                    \
    struct cysokl::StableTypeName<Type> {                                                          \
        static constexpr ::std::string_view value{name};                                           \
    }
