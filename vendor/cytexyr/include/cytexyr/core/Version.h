#pragma once

#include <cstdint>

#define CYTEXYR_VERSION_MAJOR 0
#define CYTEXYR_VERSION_MINOR 1
#define CYTEXYR_VERSION_PATCH 2

/// `.cytex` container format version written by this library.
#define CYTEXYR_FORMAT_VERSION_MAJOR 1
#define CYTEXYR_FORMAT_VERSION_MINOR 0

namespace cytexyr {

struct LibraryVersion {
    std::uint32_t major = CYTEXYR_VERSION_MAJOR;
    std::uint32_t minor = CYTEXYR_VERSION_MINOR;
    std::uint32_t patch = CYTEXYR_VERSION_PATCH;
    std::uint32_t formatMajor = CYTEXYR_FORMAT_VERSION_MAJOR;
    std::uint32_t formatMinor = CYTEXYR_FORMAT_VERSION_MINOR;
};

[[nodiscard]] LibraryVersion libraryVersion() noexcept;

/// "MAJOR.MINOR.PATCH".
[[nodiscard]] const char* versionString() noexcept;

} // namespace cytexyr
