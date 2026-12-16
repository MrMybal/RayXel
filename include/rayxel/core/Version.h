#pragma once

#include <cstdint>

#define RAYXEL_VERSION_MAJOR 0
#define RAYXEL_VERSION_MINOR 1
#define RAYXEL_VERSION_PATCH 0

namespace rayxel {

struct VersionInfo {
    std::uint32_t major = RAYXEL_VERSION_MAJOR;
    std::uint32_t minor = RAYXEL_VERSION_MINOR;
    std::uint32_t patch = RAYXEL_VERSION_PATCH;
};

[[nodiscard]] constexpr VersionInfo libraryVersion() noexcept {
    return VersionInfo{};
}

[[nodiscard]] constexpr const char* versionString() noexcept {
    return "0.1.0";
}

} // namespace rayxel
