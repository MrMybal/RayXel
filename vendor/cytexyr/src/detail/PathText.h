#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace cytexyr::detail {

/// `path` as UTF-8, for messages. On Windows path.string() throws when the code page lacks a
/// character, and path.u8string() on names that are not valid UTF-16, which NTFS accepts.
[[nodiscard]] inline std::string pathText(const std::filesystem::path& path) {
#if defined(_WIN32)
    const std::wstring& name = path.native();
    std::string text;
    text.reserve(name.size());
    for (std::size_t i = 0; i < name.size(); ++i) {
        std::uint32_t c = name[i];
        if (c >= 0xD800u && c < 0xE000u) { // surrogates: a pair, or a stray one
            const std::uint32_t low = c < 0xDC00u && i + 1 < name.size() ? name[i + 1] : 0u;
            if (low >= 0xDC00u && low < 0xE000u) {
                c = 0x10000u + ((c - 0xD800u) << 10u) + (low - 0xDC00u);
                ++i;
            } else {
                c = 0xFFFDu;
            }
        }
        if (c < 0x80u) {
            text.push_back(static_cast<char>(c));
            continue;
        }
        if (c < 0x800u) {
            text.push_back(static_cast<char>(0xC0u | (c >> 6u)));
        } else {
            if (c < 0x10000u) {
                text.push_back(static_cast<char>(0xE0u | (c >> 12u)));
            } else {
                text.push_back(static_cast<char>(0xF0u | (c >> 18u)));
                text.push_back(static_cast<char>(0x80u | ((c >> 12u) & 0x3Fu)));
            }
            text.push_back(static_cast<char>(0x80u | ((c >> 6u) & 0x3Fu)));
        }
        text.push_back(static_cast<char>(0x80u | (c & 0x3Fu)));
    }
    return text;
#else
    return path.native();
#endif
}

} // namespace cytexyr::detail
