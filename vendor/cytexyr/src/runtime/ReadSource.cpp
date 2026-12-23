#include "cytexyr/runtime/ReadSource.h"
#include "detail/PathText.h"
#include "detail/Trace.h"

#include <cstdio>
#include <cstring>
#include <mutex>

namespace cytexyr {

Status MemoryReadSource::read(std::uint64_t offset, void* dst, std::uint64_t bytes) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MemoryReadSource::read");
    if (offset > m_size || bytes > m_size - offset) {
        return Status(StatusCode::outOfRange, "read past end of memory source");
    }
    if (bytes > 0) {
        std::memcpy(dst, static_cast<const std::uint8_t*>(m_data) + offset,
                    static_cast<std::size_t>(bytes));
    }
    CYTEXYR_TRACE_ADD(readBytes, bytes);
    return Status::success();
}

struct FileReadSource::Impl {
    std::FILE* file = nullptr;
    std::uint64_t size = 0;
    std::mutex mutex;
};

namespace {

int seek64(std::FILE* f, std::uint64_t offset) noexcept {
#if defined(_WIN32)
    return _fseeki64(f, static_cast<__int64>(offset), SEEK_SET);
#else
    return fseeko(f, static_cast<off_t>(offset), SEEK_SET);
#endif
}

std::uint64_t tell64(std::FILE* f) noexcept {
#if defined(_WIN32)
    return static_cast<std::uint64_t>(_ftelli64(f));
#else
    return static_cast<std::uint64_t>(ftello(f));
#endif
}

} // namespace

FileReadSource::~FileReadSource() {
    if (m_impl && m_impl->file != nullptr) {
        std::fclose(m_impl->file);
    }
}

Status FileReadSource::open(const std::filesystem::path& path,
                            std::unique_ptr<FileReadSource>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::FileReadSource::open");
    std::FILE* f = nullptr;
#if defined(_WIN32)
    if (_wfopen_s(&f, path.c_str(), L"rb") != 0) {
        f = nullptr;
    }
#else
    f = std::fopen(path.c_str(), "rb");
#endif
    if (f == nullptr) {
        return Status(StatusCode::notFound, "cannot open file: " + detail::pathText(path));
    }
    std::unique_ptr<FileReadSource> src(new FileReadSource());
    src->m_impl = std::make_unique<Impl>();
    src->m_impl->file = f;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        return Status(StatusCode::ioError, "cannot seek file: " + detail::pathText(path));
    }
    src->m_impl->size = tell64(f);
    out = std::move(src);
    return Status::success();
}

std::uint64_t FileReadSource::size() const noexcept {
    return m_impl->size;
}

Status FileReadSource::read(std::uint64_t offset, void* dst, std::uint64_t bytes) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::FileReadSource::read");
    if (offset > m_impl->size || bytes > m_impl->size - offset) {
        return Status(StatusCode::outOfRange, "read past end of file");
    }
    if (bytes == 0) {
        return Status::success();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    if (seek64(m_impl->file, offset) != 0) {
        return Status(StatusCode::ioError, "file seek failed");
    }
    if (std::fread(dst, 1, static_cast<std::size_t>(bytes), m_impl->file) !=
        static_cast<std::size_t>(bytes)) {
        return Status(StatusCode::ioError, "short file read");
    }
    CYTEXYR_TRACE_ADD(readBytes, bytes);
    return Status::success();
}

Status CountingReadSource::read(std::uint64_t offset, void* dst, std::uint64_t bytes) {
    ++m_calls;
    m_bytes += bytes;
    if (offset + bytes > m_highWater) {
        m_highWater = offset + bytes;
    }
    return m_inner.read(offset, dst, bytes);
}

} // namespace cytexyr
