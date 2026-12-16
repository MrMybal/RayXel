#pragma once

#include <cstddef>
#include <cstdint>

namespace cytexyr {

/// One-shot XXH64 (bit-exact with the reference xxHash implementation, little-endian input).
[[nodiscard]] std::uint64_t xxh64(const void* data, std::size_t size,
                                  std::uint64_t seed = 0) noexcept;

/// Streaming XXH64. `update` may be called any number of times with any chunk sizes:
/// the digest only depends on the concatenated input (deterministic, thread-count independent).
class Xxh64State {
public:
    explicit Xxh64State(std::uint64_t seed = 0) noexcept;

    void reset(std::uint64_t seed = 0) noexcept;
    void update(const void* data, std::size_t size) noexcept;
    [[nodiscard]] std::uint64_t digest() const noexcept;

private:
    std::uint64_t m_totalLength = 0;
    std::uint64_t m_v[4]{};
    std::uint64_t m_seed = 0;
    unsigned char m_buffer[32]{};
    std::uint32_t m_bufferSize = 0;
};

} // namespace cytexyr
