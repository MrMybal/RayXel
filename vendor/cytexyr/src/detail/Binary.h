#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace cytexyr::detail {

[[nodiscard]] inline std::uint16_t loadU16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8u));
}
[[nodiscard]] inline std::uint32_t loadU32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) | (static_cast<std::uint32_t>(p[3]) << 24u);
}
[[nodiscard]] inline std::uint64_t loadU64(const std::uint8_t* p) noexcept {
    return static_cast<std::uint64_t>(loadU32(p)) |
           (static_cast<std::uint64_t>(loadU32(p + 4)) << 32u);
}
inline void storeU16(std::uint8_t* p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8u);
}
inline void storeU32(std::uint8_t* p, std::uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<std::uint8_t>(v >> (8u * static_cast<unsigned>(i)));
    }
}
inline void storeU64(std::uint8_t* p, std::uint64_t v) noexcept {
    storeU32(p, static_cast<std::uint32_t>(v));
    storeU32(p + 4, static_cast<std::uint32_t>(v >> 32u));
}

/// Little-endian byte writer used by the deterministic serializers.
class ByteWriter {
public:
    std::vector<std::uint8_t> bytes;

    [[nodiscard]] std::uint64_t size() const noexcept {
        return bytes.size();
    }
    void u8(std::uint8_t v) {
        bytes.push_back(v);
    }
    void u16(std::uint16_t v) {
        const std::size_t at = grow(2);
        storeU16(bytes.data() + at, v);
    }
    void u32(std::uint32_t v) {
        const std::size_t at = grow(4);
        storeU32(bytes.data() + at, v);
    }
    void u64(std::uint64_t v) {
        const std::size_t at = grow(8);
        storeU64(bytes.data() + at, v);
    }
    void raw(const void* data, std::size_t size) {
        if (size == 0) {
            return;
        }
        const std::size_t at = grow(size);
        std::memcpy(bytes.data() + at, data, size);
    }
    void zeros(std::size_t count) {
        bytes.insert(bytes.end(), count, std::uint8_t{0});
    }
    void alignTo(std::uint64_t alignment) {
        while (bytes.size() % alignment != 0) {
            bytes.push_back(0);
        }
    }
    void patchU32(std::size_t at, std::uint32_t v) noexcept {
        storeU32(bytes.data() + at, v);
    }
    void patchU64(std::size_t at, std::uint64_t v) noexcept {
        storeU64(bytes.data() + at, v);
    }

private:
    std::size_t grow(std::size_t n) {
        const std::size_t at = bytes.size();
        bytes.resize(at + n);
        return at;
    }
};

[[nodiscard]] constexpr std::uint64_t alignUp(std::uint64_t v, std::uint64_t a) noexcept {
    return a == 0 ? v : (v + a - 1) / a * a;
}

/// a * b, false on 64-bit overflow.
[[nodiscard]] inline bool checkedMul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) {
        return false;
    }
    out = a * b;
    return true;
}

} // namespace cytexyr::detail
