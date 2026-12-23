#pragma once

// ISA-independent kernel algorithms written once against a small "vector ops" policy `V`.
// Every backend instantiates them with its own `V`; tails and the scalar backend use
// `ScalarV4`, a 4-lane struct with the very same IEEE operations. Because no FMA is used and
// the per-lane operation sequence is identical, all backends produce bit-identical results.
//
// Required policy members (F = float vector, I = int32 vector, M = lane mask):
//   lanes(), load, store, set1, add, sub, mul, div, cmpgt, cmple, select(M, a, b),
//   abs, copySign(mag, sgn), castFI, castIF, set1i, addI, subI, andI, orI, srli23, slli23,
//   cvttF2I, cvtI2F, alphaMask()  (lanes with index % 4 == 3).

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cytexyr::simd {
// Everything below is local to the file that includes this header. Each backend is compiled with
// its own instruction set (/arch:AVX512, /arch:AVX2, -msse2, none...) and instantiates the kernels
// with ScalarV4 for the tail of a row. With external linkage those instances had one name in every
// backend object and the linker kept one of them for all: the copy built with AVX-512 could be the
// one the scalar, SSE2 and AVX2 backends call, on a processor that has no AVX-512. Checked by the
// cytexyr_simd_linkage test.
namespace {

struct ScalarV4 {
    struct F {
        float v[4];
    };
    struct I {
        std::int32_t v[4];
    };
    struct M {
        bool v[4];
    };

    static constexpr std::size_t lanes() noexcept {
        return 4;
    }
    static F load(const float* p) noexcept {
        F r;
        std::memcpy(r.v, p, sizeof(r.v));
        return r;
    }
    static void store(float* p, const F& a) noexcept {
        std::memcpy(p, a.v, sizeof(a.v));
    }
    static F set1(float x) noexcept {
        return F{{x, x, x, x}};
    }
    static I set1i(std::int32_t x) noexcept {
        return I{{x, x, x, x}};
    }

#define CYTEXYR_SV4_BINOP(name, expr)                                                              \
    static F name(const F& a, const F& b) noexcept {                                               \
        F r;                                                                                       \
        for (int i = 0; i < 4; ++i) {                                                              \
            const float x = a.v[i];                                                                \
            const float y = b.v[i];                                                                \
            r.v[i] = (expr);                                                                       \
        }                                                                                          \
        return r;                                                                                  \
    }
    CYTEXYR_SV4_BINOP(add, x + y)
    CYTEXYR_SV4_BINOP(sub, x - y)
    CYTEXYR_SV4_BINOP(mul, x * y)
    CYTEXYR_SV4_BINOP(div, x / y)
#undef CYTEXYR_SV4_BINOP

    static M cmpgt(const F& a, const F& b) noexcept {
        M m;
        for (int i = 0; i < 4; ++i) {
            m.v[i] = a.v[i] > b.v[i];
        }
        return m;
    }
    static M cmple(const F& a, const F& b) noexcept {
        M m;
        for (int i = 0; i < 4; ++i) {
            m.v[i] = a.v[i] <= b.v[i];
        }
        return m;
    }
    static F select(const M& m, const F& a, const F& b) noexcept {
        F r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = m.v[i] ? a.v[i] : b.v[i];
        }
        return r;
    }
    static F abs(const F& a) noexcept {
        F r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(a.v[i]) & 0x7FFFFFFFu);
        }
        return r;
    }
    static F copySign(const F& mag, const F& sgn) noexcept {
        F r;
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t m = std::bit_cast<std::uint32_t>(mag.v[i]) & 0x7FFFFFFFu;
            const std::uint32_t s = std::bit_cast<std::uint32_t>(sgn.v[i]) & 0x80000000u;
            r.v[i] = std::bit_cast<float>(m | s);
        }
        return r;
    }
    static I castFI(const F& a) noexcept {
        I r;
        std::memcpy(r.v, a.v, sizeof(r.v));
        return r;
    }
    static F castIF(const I& a) noexcept {
        F r;
        std::memcpy(r.v, a.v, sizeof(r.v));
        return r;
    }
#define CYTEXYR_SV4_IOP(name, expr)                                                                \
    static I name(const I& a, const I& b) noexcept {                                               \
        I r;                                                                                       \
        for (int i = 0; i < 4; ++i) {                                                              \
            const std::uint32_t x = static_cast<std::uint32_t>(a.v[i]);                            \
            const std::uint32_t y = static_cast<std::uint32_t>(b.v[i]);                            \
            r.v[i] = static_cast<std::int32_t>(expr);                                              \
        }                                                                                          \
        return r;                                                                                  \
    }
    CYTEXYR_SV4_IOP(addI, x + y)
    CYTEXYR_SV4_IOP(subI, x - y)
    CYTEXYR_SV4_IOP(andI, x & y)
    CYTEXYR_SV4_IOP(orI, x | y)
#undef CYTEXYR_SV4_IOP
    static I srli23(const I& a) noexcept {
        I r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(a.v[i]) >> 23u);
        }
        return r;
    }
    static I slli23(const I& a) noexcept {
        I r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(a.v[i]) << 23u);
        }
        return r;
    }
    static I cvttF2I(const F& a) noexcept {
        I r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = static_cast<std::int32_t>(a.v[i]);
        }
        return r;
    }
    static F cvtI2F(const I& a) noexcept {
        F r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = static_cast<float>(a.v[i]);
        }
        return r;
    }
    static M alphaMask() noexcept {
        return M{{false, false, false, true}};
    }
};

// --- Elementary functions (positive normal inputs for log2) ------------------------------------

/// log2(t) for t > 0 normal: exponent extraction + atanh series on m in [sqrt(1/2), sqrt(2)].
template <class V>
inline typename V::F log2Positive(typename V::F t) noexcept {
    using F = typename V::F;
    using I = typename V::I;
    const I bits = V::castFI(t);
    const I eI = V::subI(V::srli23(bits), V::set1i(127));
    F m = V::castIF(V::orI(V::andI(bits, V::set1i(0x007FFFFF)), V::set1i(0x3F800000)));
    const auto big = V::cmpgt(m, V::set1(1.41421356f));
    m = V::select(big, V::mul(m, V::set1(0.5f)), m);
    const F e = V::add(V::cvtI2F(eI), V::select(big, V::set1(1.0f), V::set1(0.0f)));
    const F s = V::div(V::sub(m, V::set1(1.0f)), V::add(m, V::set1(1.0f)));
    const F s2 = V::mul(s, s);
    F q = V::set1(1.0f / 9.0f);
    q = V::add(V::set1(1.0f / 7.0f), V::mul(s2, q));
    q = V::add(V::set1(1.0f / 5.0f), V::mul(s2, q));
    q = V::add(V::set1(1.0f / 3.0f), V::mul(s2, q));
    q = V::add(V::set1(1.0f), V::mul(s2, q));
    const F ln = V::mul(V::mul(V::set1(2.0f), s), q);
    return V::add(e, V::mul(ln, V::set1(1.44269504f)));
}

/// 2^y with y clamped to [-126, 127]: round-to-nearest split + degree-7 Taylor polynomial.
template <class V>
inline typename V::F exp2Clamped(typename V::F y) noexcept {
    using F = typename V::F;
    y = V::select(V::cmpgt(y, V::set1(127.0f)), V::set1(127.0f), y);
    y = V::select(V::cmpgt(V::set1(-126.0f), y), V::set1(-126.0f), y);
    const F magic = V::set1(12582912.0f); // 1.5 * 2^23: (y + magic) - magic == rint(y)
    const F nF = V::sub(V::add(y, magic), magic);
    const F z = V::mul(V::sub(y, nF), V::set1(0.693147181f));
    F p = V::set1(1.0f / 5040.0f);
    p = V::add(V::set1(1.0f / 720.0f), V::mul(z, p));
    p = V::add(V::set1(1.0f / 120.0f), V::mul(z, p));
    p = V::add(V::set1(1.0f / 24.0f), V::mul(z, p));
    p = V::add(V::set1(1.0f / 6.0f), V::mul(z, p));
    p = V::add(V::set1(0.5f), V::mul(z, p));
    p = V::add(V::set1(1.0f), V::mul(z, p));
    p = V::add(V::set1(1.0f), V::mul(z, p));
    const auto scale = V::castIF(V::slli23(V::addI(V::cvttF2I(nF), V::set1i(127))));
    return V::mul(p, scale);
}

template <class V>
inline typename V::F srgbDecodeLanes(typename V::F x) noexcept {
    using F = typename V::F;
    const F a = V::abs(x);
    const F lin = V::div(a, V::set1(12.92f));
    const F t = V::div(V::add(a, V::set1(0.055f)), V::set1(1.055f));
    const F p = exp2Clamped<V>(V::mul(V::set1(2.4f), log2Positive<V>(t)));
    return V::copySign(V::select(V::cmple(a, V::set1(0.04045f)), lin, p), x);
}

template <class V>
inline typename V::F srgbEncodeLanes(typename V::F x) noexcept {
    using F = typename V::F;
    const F a = V::abs(x);
    const F lin = V::mul(a, V::set1(12.92f));
    const F threshold = V::set1(0.0031308f);
    const F t = V::select(V::cmpgt(a, threshold), a, threshold);
    const F e = exp2Clamped<V>(V::mul(log2Positive<V>(t), V::set1(1.0f / 2.4f)));
    const F p = V::sub(V::mul(V::set1(1.055f), e), V::set1(0.055f));
    return V::copySign(V::select(V::cmple(a, threshold), lin, p), x);
}

// --- Loops -------------------------------------------------------------------------------------

template <class V, bool kEncode>
inline void srgbRgbaLoopT(float* rgba, std::size_t pixels) noexcept {
    const std::size_t total = pixels * 4;
    const std::size_t lanes = V::lanes();
    std::size_t i = 0;
    for (; i + lanes <= total; i += lanes) {
        const typename V::F x = V::load(rgba + i);
        const typename V::F y = kEncode ? srgbEncodeLanes<V>(x) : srgbDecodeLanes<V>(x);
        V::store(rgba + i, V::select(V::alphaMask(), x, y));
    }
    for (; i < total; i += 4) {
        const ScalarV4::F x = ScalarV4::load(rgba + i);
        const ScalarV4::F y = kEncode ? srgbEncodeLanes<ScalarV4>(x) : srgbDecodeLanes<ScalarV4>(x);
        ScalarV4::store(rgba + i, ScalarV4::select(ScalarV4::alphaMask(), x, y));
    }
}

template <class V>
inline void weightedSumRowsT(const float* const* rows, const float* weights,
                             std::uint32_t rowCount, float* dst, std::size_t count) noexcept {
    const std::size_t lanes = V::lanes();
    std::size_t j = 0;
    for (; j + lanes <= count; j += lanes) {
        typename V::F acc = V::set1(0.0f);
        for (std::uint32_t k = 0; k < rowCount; ++k) {
            acc = V::add(acc, V::mul(V::set1(weights[k]), V::load(rows[k] + j)));
        }
        V::store(dst + j, acc);
    }
    for (; j < count; ++j) {
        float acc = 0.0f;
        for (std::uint32_t k = 0; k < rowCount; ++k) {
            acc = acc + weights[k] * rows[k][j];
        }
        dst[j] = acc;
    }
}

} // namespace
} // namespace cytexyr::simd
