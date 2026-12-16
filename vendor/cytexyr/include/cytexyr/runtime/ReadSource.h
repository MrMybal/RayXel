#pragma once

#include "cytexyr/core/Status.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace cytexyr {

/// Random-access byte source. CyTexyr readers only ever issue exact byte-range reads through this
/// interface, so it maps 1:1 onto `CyPakyr::ReadRange` (pak entries, mmap, async I/O...).
/// Implementations must be safe to call from several threads concurrently.
class IReadSource {
public:
    virtual ~IReadSource() = default;

    [[nodiscard]] virtual std::uint64_t size() const noexcept = 0;

    /// Reads exactly `bytes` bytes at `offset` into `dst`. Fails with outOfRange when the range
    /// exceeds `size()`.
    [[nodiscard]] virtual Status read(std::uint64_t offset, void* dst, std::uint64_t bytes) = 0;
};

/// Non-owning view over memory.
class MemoryReadSource final : public IReadSource {
public:
    MemoryReadSource(const void* data, std::uint64_t size) noexcept : m_data(data), m_size(size) {}

    [[nodiscard]] std::uint64_t size() const noexcept override {
        return m_size;
    }
    [[nodiscard]] Status read(std::uint64_t offset, void* dst, std::uint64_t bytes) override;

private:
    const void* m_data = nullptr;
    std::uint64_t m_size = 0;
};

/// Buffered-free file source (one seek + one read per request, internally serialized).
class FileReadSource final : public IReadSource {
public:
    ~FileReadSource() override;
    FileReadSource(const FileReadSource&) = delete;
    FileReadSource& operator=(const FileReadSource&) = delete;

    [[nodiscard]] static Status open(const std::filesystem::path& path,
                                     std::unique_ptr<FileReadSource>& out);

    [[nodiscard]] std::uint64_t size() const noexcept override;
    [[nodiscard]] Status read(std::uint64_t offset, void* dst, std::uint64_t bytes) override;

private:
    FileReadSource() = default;
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Decorator counting requests and bytes (used to prove range-exact streaming in tests/tools).
class CountingReadSource final : public IReadSource {
public:
    explicit CountingReadSource(IReadSource& inner) noexcept : m_inner(inner) {}

    [[nodiscard]] std::uint64_t size() const noexcept override {
        return m_inner.size();
    }
    [[nodiscard]] Status read(std::uint64_t offset, void* dst, std::uint64_t bytes) override;

    [[nodiscard]] std::uint64_t readCalls() const noexcept {
        return m_calls;
    }
    [[nodiscard]] std::uint64_t bytesRead() const noexcept {
        return m_bytes;
    }
    /// Highest byte offset (exclusive) touched so far.
    [[nodiscard]] std::uint64_t highWaterMark() const noexcept {
        return m_highWater;
    }
    void resetCounters() noexcept {
        m_calls = 0;
        m_bytes = 0;
        m_highWater = 0;
    }

private:
    IReadSource& m_inner;
    std::uint64_t m_calls = 0;
    std::uint64_t m_bytes = 0;
    std::uint64_t m_highWater = 0;
};

} // namespace cytexyr
