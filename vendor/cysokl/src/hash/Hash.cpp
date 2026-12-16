// CySokl - Hash.cpp
// Runtime XXH64 (one-shot + streaming). Algorithm by Yann Collet (BSD-2), reimplemented from the
// public specification: https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/hash/Hash.h"

#include "cysokl/platform/Endian.h"

#include <cstring>

// Like the reference implementation's XXH_COMPILER_GUARD: GCC's SLP vectoriser otherwise packs the
// four lanes into SSE2 registers, which lack a 64-bit multiply, and runs ~25% slower.
#if CYSOKL_COMPILER_GNU_LIKE
#define CYSOKL_XXH_GUARD(v) __asm__("" : "+r"(v))
#else
#define CYSOKL_XXH_GUARD(v) static_cast<void>(0)
#endif

namespace cysokl {
namespace {

/// Unaligned little-endian reads through memcpy (one mov on x64/ARM64).
struct MemoryReader {
    const unsigned char* p;
    [[nodiscard]] CY_FORCEINLINE u8 byte(usize i) const noexcept { return p[i]; }
    [[nodiscard]] CY_FORCEINLINE u32 read32(usize i) const noexcept { return loadLE32(p + i); }
    [[nodiscard]] CY_FORCEINLINE u64 read64(usize i) const noexcept { return loadLE64(p + i); }
};

} // namespace

u64 xxh64(const void* data, usize size, u64 seed) noexcept {
    using namespace detail::xxh;
    if (data == nullptr) {
        size = 0;
    }
    const auto* p = static_cast<const unsigned char*>(data);
    const unsigned char* const end = p + size;
    u64 h = 0;
    if (size >= 32) {
        // Pointer-based stripe loop (same algorithm as detail::xxh::hash): lets every compiler
        // keep the four accumulators in registers.
        u64 v1 = seed + kPrime1 + kPrime2;
        u64 v2 = seed + kPrime2;
        u64 v3 = seed;
        u64 v4 = seed - kPrime1;
        const unsigned char* const limit = end - 32;
        do {
            v1 = round(v1, loadLE64(p));
            CYSOKL_XXH_GUARD(v1);
            v2 = round(v2, loadLE64(p + 8));
            CYSOKL_XXH_GUARD(v2);
            v3 = round(v3, loadLE64(p + 16));
            CYSOKL_XXH_GUARD(v3);
            v4 = round(v4, loadLE64(p + 24));
            CYSOKL_XXH_GUARD(v4);
            p += 32;
        } while (p <= limit);
        h = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
        h = mergeRound(h, v1);
        h = mergeRound(h, v2);
        h = mergeRound(h, v3);
        h = mergeRound(h, v4);
    } else {
        h = seed + kPrime5;
    }
    h += static_cast<u64>(size);
    return finalize(h, MemoryReader{p}, 0, static_cast<usize>(end - p));
}

void Xxh64Stream::reset(u64 seed) noexcept {
    seed_ = seed;
    acc_[0] = seed + detail::xxh::kPrime1 + detail::xxh::kPrime2;
    acc_[1] = seed + detail::xxh::kPrime2;
    acc_[2] = seed;
    acc_[3] = seed - detail::xxh::kPrime1;
    totalLength_ = 0;
    bufferedBytes_ = 0;
}

void Xxh64Stream::update(const void* data, usize size) noexcept {
    using detail::xxh::round;
    if (data == nullptr || size == 0) {
        return;
    }
    const auto* p = static_cast<const unsigned char*>(data);
    totalLength_ += size;

    // Complete a partially filled stripe first.
    if (bufferedBytes_ + size < 32) {
        std::memcpy(buffer_ + bufferedBytes_, p, size);
        bufferedBytes_ += static_cast<u32>(size);
        return;
    }
    if (bufferedBytes_ > 0) {
        const usize fill = 32 - bufferedBytes_;
        std::memcpy(buffer_ + bufferedBytes_, p, fill);
        acc_[0] = round(acc_[0], loadLE64(buffer_ + 0));
        acc_[1] = round(acc_[1], loadLE64(buffer_ + 8));
        acc_[2] = round(acc_[2], loadLE64(buffer_ + 16));
        acc_[3] = round(acc_[3], loadLE64(buffer_ + 24));
        p += fill;
        size -= fill;
        bufferedBytes_ = 0;
    }
    // Whole stripes straight from the input.
    while (size >= 32) {
        acc_[0] = round(acc_[0], loadLE64(p + 0));
        acc_[1] = round(acc_[1], loadLE64(p + 8));
        acc_[2] = round(acc_[2], loadLE64(p + 16));
        acc_[3] = round(acc_[3], loadLE64(p + 24));
        p += 32;
        size -= 32;
    }
    if (size > 0) {
        std::memcpy(buffer_, p, size);
        bufferedBytes_ = static_cast<u32>(size);
    }
}

u64 Xxh64Stream::digest() const noexcept {
    using namespace detail::xxh;
    u64 h = 0;
    if (totalLength_ >= 32) {
        h = std::rotl(acc_[0], 1) + std::rotl(acc_[1], 7) + std::rotl(acc_[2], 12) + std::rotl(acc_[3], 18);
        h = mergeRound(h, acc_[0]);
        h = mergeRound(h, acc_[1]);
        h = mergeRound(h, acc_[2]);
        h = mergeRound(h, acc_[3]);
    } else {
        h = seed_ + kPrime5;
    }
    h += totalLength_;
    return finalize(h, MemoryReader{buffer_}, 0, bufferedBytes_);
}

} // namespace cysokl
