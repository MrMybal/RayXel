// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <system_error>
namespace cyndl::detail {
// Write beside the target, then rename. A crash or a full disk cannot leave a
// truncated file under the final name, and an earlier snapshot stays intact.
inline bool writeAtomic(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
    auto part = path;
    part += ".part";
    std::error_code ec;
    {
        std::ofstream out(part, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        out.close();
        if (out)
            std::filesystem::rename(part, path, ec);
        else
            ec = std::make_error_code(std::errc::io_error);
    }
    if (!ec)
        return true;
    // An error of its own: a removal that succeeds must not clear the one of the failed write.
    std::error_code ignored;
    std::filesystem::remove(part, ignored);
    return false;
}
} // namespace cyndl::detail
