// CySokl - Version.h
// Library version (single source of truth: CMakeLists.txt parses the three macros below) and a
// small semantic Version value type reusable by modules and plugins.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <compare>

#define CYSOKL_VERSION_MAJOR 0
#define CYSOKL_VERSION_MINOR 3
#define CYSOKL_VERSION_PATCH 1

/// Encoded as M*1000000 + m*10000 + p (e.g. 0.3.1 -> 30001) for `#if CYSOKL_VERSION >= ...` checks.
#define CYSOKL_VERSION (CYSOKL_VERSION_MAJOR * 1000000 + CYSOKL_VERSION_MINOR * 10000 + CYSOKL_VERSION_PATCH)
#define CYSOKL_VERSION_STRING                                                                      \
    CY_STRINGIFY(CYSOKL_VERSION_MAJOR) "." CY_STRINGIFY(CYSOKL_VERSION_MINOR) "." CY_STRINGIFY(CYSOKL_VERSION_PATCH)

namespace cysokl {

/// Semantic version (major.minor.patch). Packs losslessly into a u64 for storage / ABI checks.
struct Version {
    u16 major = 0;
    u16 minor = 0;
    u32 patch = 0;

    [[nodiscard]] constexpr u64 packed() const noexcept {
        return (static_cast<u64>(major) << 48) | (static_cast<u64>(minor) << 32) | patch;
    }
    [[nodiscard]] static constexpr Version fromPacked(u64 v) noexcept {
        return Version{static_cast<u16>(v >> 48), static_cast<u16>(v >> 32), static_cast<u32>(v)};
    }

    /// Same major version and at least the requested minor/patch (SemVer compatibility rule).
    [[nodiscard]] constexpr bool isCompatibleWith(const Version& required) const noexcept {
        return major == required.major && packed() >= required.packed();
    }

    friend constexpr bool operator==(const Version&, const Version&) noexcept = default;
    friend constexpr auto operator<=>(const Version& a, const Version& b) noexcept {
        return a.packed() <=> b.packed();
    }
};

/// Version of the CySokl headers being compiled against.
inline constexpr Version kCySoklVersion{CYSOKL_VERSION_MAJOR, CYSOKL_VERSION_MINOR, CYSOKL_VERSION_PATCH};

/// Version of the compiled CySokl library actually linked (detects header/library mismatches).
[[nodiscard]] CYSOKL_API Version linkedVersion() noexcept;

/// "0.3.1"
[[nodiscard]] CYSOKL_API const char* versionString() noexcept;

} // namespace cysokl
