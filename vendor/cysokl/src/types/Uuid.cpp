// CySokl - Uuid.cpp
// UUID v4 (OS CSPRNG) and v5 (SHA-1, FIPS 180-4) generation.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

// Must precede every CRT include in this translation unit (enables rand_s on Windows).
#if defined(_WIN32) && !defined(_CRT_RAND_S)
#define _CRT_RAND_S
#endif
#include <stdlib.h>

#include "cysokl/diag/Trace.h"
#include "cysokl/types/Uuid.h"

#include "cysokl/platform/Endian.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

#if CYSOKL_OS_LINUX
#include <sys/random.h>
#endif

#if CYSOKL_OS_WINDOWS && defined(_MSC_VER)
// When this file is compiled together with others (unity build), <stdlib.h> may already have
// been included without _CRT_RAND_S. Repeating the UCRT's own declaration is valid either way.
extern "C" _ACRTIMP errno_t __cdecl rand_s(unsigned int* randomValue);
#endif

namespace cysokl {
namespace {

// ---------------------------------------------------------------------------------------------------
// SHA-1 (only used for name-based UUIDs; not a security primitive here)
// ---------------------------------------------------------------------------------------------------
class Sha1 {
  public:
    void update(const void* data, usize size) noexcept {
        const auto* p = static_cast<const unsigned char*>(data);
        totalBytes_ += size;
        while (size > 0) {
            const usize take = (64 - buffered_) < size ? (64 - buffered_) : size;
            std::memcpy(block_ + buffered_, p, take);
            buffered_ += take;
            p += take;
            size -= take;
            if (buffered_ == 64) {
                compress(block_);
                buffered_ = 0;
            }
        }
    }

    void finish(unsigned char out[20]) noexcept {
        const u64 bitLength = totalBytes_ * 8u;
        const unsigned char pad80 = 0x80;
        update(&pad80, 1);
        const unsigned char zero = 0;
        while (buffered_ != 56) {
            update(&zero, 1);
        }
        unsigned char length[8];
        storeBE64(length, bitLength);
        update(length, 8);
        for (usize i = 0; i < 5; ++i) {
            storeBE32(out + 4 * i, h_[i]);
        }
    }

  private:
    void compress(const unsigned char* block) noexcept {
        u32 w[80];
        for (usize i = 0; i < 16; ++i) {
            w[i] = loadBE32(block + 4 * i);
        }
        for (usize i = 16; i < 80; ++i) {
            w[i] = std::rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        u32 a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4];
        for (usize i = 0; i < 80; ++i) {
            u32 f = 0;
            u32 k = 0;
            if (i < 20) {
                f = (b & c) | (~b & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const u32 t = std::rotl(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = std::rotl(b, 30);
            b = a;
            a = t;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
    }

    u32 h_[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    unsigned char block_[64] = {};
    usize buffered_ = 0;
    u64 totalBytes_ = 0;
};

void stampVersionAndVariant(Uuid& u, u8 version) noexcept {
    u.bytes[6] = static_cast<u8>((u.bytes[6] & 0x0Fu) | static_cast<u8>(version << 4));
    u.bytes[8] = static_cast<u8>((u.bytes[8] & 0x3Fu) | 0x80u);
}

} // namespace

bool secureRandomBytes(void* out, usize size) noexcept {
    auto* p = static_cast<unsigned char*>(out);
#if CYSOKL_OS_WINDOWS
    while (size > 0) {
        unsigned int value = 0;
        if (rand_s(&value) != 0) {
            return false;
        }
        const usize take = size < sizeof(value) ? size : sizeof(value);
        std::memcpy(p, &value, take);
        p += take;
        size -= take;
    }
    return true;
#elif CYSOKL_OS_APPLE || CYSOKL_OS_ANDROID || CYSOKL_OS_FREEBSD
    arc4random_buf(p, size);
    return true;
#elif CYSOKL_OS_LINUX
    while (size > 0) {
        const ssize_t n = getrandom(p, size, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break; // ENOSYS on ancient kernels: fall back to /dev/urandom
        }
        p += n;
        size -= static_cast<usize>(n);
    }
    if (size == 0) {
        return true;
    }
    FILE* file = std::fopen("/dev/urandom", "rb");
    if (file == nullptr) {
        return false;
    }
    const usize got = std::fread(p, 1, size, file);
    std::fclose(file);
    return got == size;
#else
    CY_UNUSED(p);
    CY_UNUSED(size);
    return false;
#endif
}

Uuid Uuid::generateV4() noexcept {
    CYSOKL_TRACE_SCOPE("CySokl/Uuid/GenerateV4");
    Uuid u;
    if (!secureRandomBytes(u.bytes.data(), u.bytes.size())) {
        CY_PANIC("Uuid::generateV4: the operating system random generator failed");
    }
    stampVersionAndVariant(u, 4);
    return u;
}

Uuid Uuid::generateV5(const Uuid& nameSpace, std::string_view name) noexcept {
    CYSOKL_TRACE_SCOPE("CySokl/Uuid/GenerateV5");
    Sha1 sha;
    sha.update(nameSpace.bytes.data(), nameSpace.bytes.size());
    sha.update(name.data(), name.size());
    unsigned char digest[20];
    sha.finish(digest);
    Uuid u;
    std::memcpy(u.bytes.data(), digest, 16);
    stampVersionAndVariant(u, 5);
    return u;
}

} // namespace cysokl
