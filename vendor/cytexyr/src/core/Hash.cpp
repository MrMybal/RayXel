#include "cytexyr/core/Hash.h"

#include <cstring>

namespace cytexyr {
namespace {

constexpr std::uint64_t kPrime1 = 0x9E3779B185EBCA87ull;
constexpr std::uint64_t kPrime2 = 0xC2B2AE3D27D4EB4Full;
constexpr std::uint64_t kPrime3 = 0x165667B19E3779F9ull;
constexpr std::uint64_t kPrime4 = 0x85EBCA77C2B2AE63ull;
constexpr std::uint64_t kPrime5 = 0x27D4EB2F165667C5ull;

inline std::uint64_t rotl(std::uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline std::uint64_t read64(const unsigned char* p) noexcept {
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8u) | p[i];
    }
    return v;
}

inline std::uint32_t read32(const unsigned char* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) | (static_cast<std::uint32_t>(p[3]) << 24u);
}

inline std::uint64_t round(std::uint64_t acc, std::uint64_t input) noexcept {
    acc += input * kPrime2;
    acc = rotl(acc, 31);
    return acc * kPrime1;
}

inline std::uint64_t mergeRound(std::uint64_t acc, std::uint64_t val) noexcept {
    acc ^= round(0, val);
    return acc * kPrime1 + kPrime4;
}

inline std::uint64_t avalanche(std::uint64_t h) noexcept {
    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

std::uint64_t finalize(std::uint64_t h, const unsigned char* p, std::size_t len) noexcept {
    while (len >= 8) {
        h ^= round(0, read64(p));
        h = rotl(h, 27) * kPrime1 + kPrime4;
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        h ^= static_cast<std::uint64_t>(read32(p)) * kPrime1;
        h = rotl(h, 23) * kPrime2 + kPrime3;
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        h ^= static_cast<std::uint64_t>(*p) * kPrime5;
        h = rotl(h, 11) * kPrime1;
        ++p;
        --len;
    }
    return avalanche(h);
}

std::uint64_t mergeAccumulators(const std::uint64_t v[4]) noexcept {
    std::uint64_t h = rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18);
    h = mergeRound(h, v[0]);
    h = mergeRound(h, v[1]);
    h = mergeRound(h, v[2]);
    h = mergeRound(h, v[3]);
    return h;
}

} // namespace

std::uint64_t xxh64(const void* data, std::size_t size, std::uint64_t seed) noexcept {
    Xxh64State state(seed);
    state.update(data, size);
    return state.digest();
}

Xxh64State::Xxh64State(std::uint64_t seed) noexcept {
    reset(seed);
}

void Xxh64State::reset(std::uint64_t seed) noexcept {
    m_seed = seed;
    m_totalLength = 0;
    m_bufferSize = 0;
    m_v[0] = seed + kPrime1 + kPrime2;
    m_v[1] = seed + kPrime2;
    m_v[2] = seed;
    m_v[3] = seed - kPrime1;
}

void Xxh64State::update(const void* data, std::size_t size) noexcept {
    if (size == 0 || data == nullptr) {
        return;
    }
    const auto* p = static_cast<const unsigned char*>(data);
    m_totalLength += size;
    if (m_bufferSize + size < 32) {
        std::memcpy(m_buffer + m_bufferSize, p, size);
        m_bufferSize += static_cast<std::uint32_t>(size);
        return;
    }
    if (m_bufferSize > 0) {
        const std::size_t fill = 32 - m_bufferSize;
        std::memcpy(m_buffer + m_bufferSize, p, fill);
        m_v[0] = round(m_v[0], read64(m_buffer));
        m_v[1] = round(m_v[1], read64(m_buffer + 8));
        m_v[2] = round(m_v[2], read64(m_buffer + 16));
        m_v[3] = round(m_v[3], read64(m_buffer + 24));
        p += fill;
        size -= fill;
        m_bufferSize = 0;
    }
    while (size >= 32) {
        m_v[0] = round(m_v[0], read64(p));
        m_v[1] = round(m_v[1], read64(p + 8));
        m_v[2] = round(m_v[2], read64(p + 16));
        m_v[3] = round(m_v[3], read64(p + 24));
        p += 32;
        size -= 32;
    }
    if (size > 0) {
        std::memcpy(m_buffer, p, size);
        m_bufferSize = static_cast<std::uint32_t>(size);
    }
}

std::uint64_t Xxh64State::digest() const noexcept {
    std::uint64_t h = 0;
    if (m_totalLength >= 32) {
        h = mergeAccumulators(m_v);
    } else {
        h = m_seed + kPrime5;
    }
    h += m_totalLength;
    return finalize(h, m_buffer, m_bufferSize);
}

} // namespace cytexyr
