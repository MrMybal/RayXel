// CySkalyr - Version.h
// Library version (single source of truth: CMakeLists.txt parses the three macros below).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

#define CYSKALYR_VERSION_MAJOR 0
#define CYSKALYR_VERSION_MINOR 12
#define CYSKALYR_VERSION_PATCH 0

/// Encoded as M*1000000 + m*10000 + p (e.g. 0.11.0 -> 110000) for `#if CYSKALYR_VERSION >= ...` checks.
#define CYSKALYR_VERSION (CYSKALYR_VERSION_MAJOR * 1000000 + CYSKALYR_VERSION_MINOR * 10000 + CYSKALYR_VERSION_PATCH)
#define CYSKALYR_VERSION_STRING                                                                                        \
    CY_STRINGIFY(CYSKALYR_VERSION_MAJOR)                                                                               \
    "." CY_STRINGIFY(CYSKALYR_VERSION_MINOR) "." CY_STRINGIFY(CYSKALYR_VERSION_PATCH)

namespace cyskalyr {

/// Version of the CySkalyr headers being compiled against.
inline constexpr cysokl::Version kCySkalyrVersion{CYSKALYR_VERSION_MAJOR, CYSKALYR_VERSION_MINOR,
                                                  CYSKALYR_VERSION_PATCH};

/// Version of the compiled CySkalyr library actually linked (detects header/library mismatches).
[[nodiscard]] CYSKALYR_API cysokl::Version linkedVersion() noexcept;

/// "0.12.0"
[[nodiscard]] CYSKALYR_API const char* versionString() noexcept;

/// Version of the CySokl headers CySkalyr itself was compiled against. It must equal
/// cysokl::linkedVersion() in a correctly assembled process (one CySokl copy per process).
[[nodiscard]] CYSKALYR_API cysokl::Version builtAgainstCySoklVersion() noexcept;

/// False when the library was compiled with implicit FMA contraction or value-changing
/// optimisations (fast-math): results would then differ between machines. Evaluated inside the
/// library; consumers can run the same probe on their own flags with floatEnvironmentIsStrict()
/// from core/Approx.h.
[[nodiscard]] CYSKALYR_API bool libraryFloatEnvironmentIsStrict() noexcept;

} // namespace cyskalyr
