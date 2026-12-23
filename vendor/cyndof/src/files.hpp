#pragma once
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
namespace cyndof::detail {
// Writes beside the target, then renames: the previous file stays whole until the new one is complete.
template <class F> void replaceFile(const std::filesystem::path &path, const char *what, F write) {
    auto part = path;
    part += ".part";
    std::error_code failed, ignored;
    {
        std::ofstream out(part, std::ios::binary);
        if (!out)
            throw std::runtime_error(std::string(what) + " write");
        write(out);
        out.close();
        if (out)
            std::filesystem::rename(part, path, failed);
        else
            failed = std::make_error_code(std::errc::io_error);
    }
    if (failed) {
        std::filesystem::remove(part, ignored);
        throw std::runtime_error(std::string(what) + " write");
    }
}
} // namespace cyndof::detail
