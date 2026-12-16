#include "simd/KernelsGeneric.h"
#include "simd/SimdDispatch.h"

#include <emmintrin.h>

namespace cytexyr::simd {
namespace {

struct Sse2V {
    using F = __m128;
    using I = __m128i;
    using M = __m128;
    static constexpr std::size_t lanes() noexcept {
        return 4;
    }
    static F load(const float* p) noexcept {
        return _mm_loadu_ps(p);
    }
    static void store(float* p, F a) noexcept {
        _mm_storeu_ps(p, a);
    }
    static F set1(float x) noexcept {
        return _mm_set1_ps(x);
    }
    static I set1i(std::int32_t x) noexcept {
        return _mm_set1_epi32(x);
    }
    static F add(F a, F b) noexcept {
        return _mm_add_ps(a, b);
    }
    static F sub(F a, F b) noexcept {
        return _mm_sub_ps(a, b);
    }
    static F mul(F a, F b) noexcept {
        return _mm_mul_ps(a, b);
    }
    static F div(F a, F b) noexcept {
        return _mm_div_ps(a, b);
    }
    static M cmpgt(F a, F b) noexcept {
        return _mm_cmpgt_ps(a, b);
    }
    static M cmple(F a, F b) noexcept {
        return _mm_cmple_ps(a, b);
    }
    static F select(M m, F a, F b) noexcept {
        return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b));
    }
    static F abs(F a) noexcept {
        return _mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF)));
    }
    static F copySign(F mag, F sgn) noexcept {
        const F signMask = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int>(0x80000000u)));
        return _mm_or_ps(_mm_andnot_ps(signMask, mag), _mm_and_ps(signMask, sgn));
    }
    static I castFI(F a) noexcept {
        return _mm_castps_si128(a);
    }
    static F castIF(I a) noexcept {
        return _mm_castsi128_ps(a);
    }
    static I addI(I a, I b) noexcept {
        return _mm_add_epi32(a, b);
    }
    static I subI(I a, I b) noexcept {
        return _mm_sub_epi32(a, b);
    }
    static I andI(I a, I b) noexcept {
        return _mm_and_si128(a, b);
    }
    static I orI(I a, I b) noexcept {
        return _mm_or_si128(a, b);
    }
    static I srli23(I a) noexcept {
        return _mm_srli_epi32(a, 23);
    }
    static I slli23(I a) noexcept {
        return _mm_slli_epi32(a, 23);
    }
    static I cvttF2I(F a) noexcept {
        return _mm_cvttps_epi32(a);
    }
    static F cvtI2F(I a) noexcept {
        return _mm_cvtepi32_ps(a);
    }
    static M alphaMask() noexcept {
        return _mm_castsi128_ps(_mm_set_epi32(-1, 0, 0, 0));
    }
};

} // namespace

void scaleRgbaSse2(float* rgba, std::size_t pixels, const float scale[4]) noexcept {
    const __m128 s = _mm_loadu_ps(scale);
    for (std::size_t i = 0; i < pixels; ++i) {
        _mm_storeu_ps(rgba + i * 4, _mm_mul_ps(_mm_loadu_ps(rgba + i * 4), s));
    }
}

void decodeSrgbRgbaSse2(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<Sse2V, false>(rgba, pixels);
}

void encodeSrgbRgbaSse2(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<Sse2V, true>(rgba, pixels);
}

void transformRgbSse2(float* rgba, std::size_t pixels, const float m[9]) noexcept {
    const __m128 c0 = _mm_setr_ps(m[0], m[3], m[6], 0.0f);
    const __m128 c1 = _mm_setr_ps(m[1], m[4], m[7], 0.0f);
    const __m128 c2 = _mm_setr_ps(m[2], m[5], m[8], 0.0f);
    const __m128 alpha = Sse2V::alphaMask();
    for (std::size_t i = 0; i < pixels; ++i) {
        const __m128 p = _mm_loadu_ps(rgba + i * 4);
        const __m128 r = _mm_shuffle_ps(p, p, _MM_SHUFFLE(0, 0, 0, 0));
        const __m128 g = _mm_shuffle_ps(p, p, _MM_SHUFFLE(1, 1, 1, 1));
        const __m128 b = _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 2, 2, 2));
        const __m128 res = _mm_add_ps(_mm_add_ps(_mm_mul_ps(c0, r), _mm_mul_ps(c1, g)),
                                      _mm_mul_ps(c2, b));
        _mm_storeu_ps(rgba + i * 4, Sse2V::select(alpha, p, res));
    }
}

void unpackUnorm8Sse2(const std::uint8_t* src, float* dst, std::size_t count) noexcept {
    const __m128i zero = _mm_setzero_si128();
    const __m128 inv = _mm_set1_ps(255.0f);
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i lo = _mm_unpacklo_epi8(v, zero);
        const __m128i hi = _mm_unpackhi_epi8(v, zero);
        _mm_storeu_ps(dst + i + 0, _mm_div_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(lo, zero)), inv));
        _mm_storeu_ps(dst + i + 4, _mm_div_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(lo, zero)), inv));
        _mm_storeu_ps(dst + i + 8, _mm_div_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(hi, zero)), inv));
        _mm_storeu_ps(dst + i + 12, _mm_div_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(hi, zero)), inv));
    }
    unpackUnorm8Scalar(src + i, dst + i, count - i);
}

void packUnorm8Sse2(const float* src, std::uint8_t* dst, std::size_t count) noexcept {
    const __m128 zero = _mm_setzero_ps();
    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 k255 = _mm_set1_ps(255.0f);
    const __m128 half = _mm_set1_ps(0.5f);
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m128i q[4];
        for (int k = 0; k < 4; ++k) {
            __m128 v = _mm_max_ps(_mm_loadu_ps(src + i + 4 * k), zero); // NaN -> 0
            v = _mm_min_ps(v, one);
            q[k] = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(v, k255), half));
        }
        const __m128i w0 = _mm_packs_epi32(q[0], q[1]);
        const __m128i w1 = _mm_packs_epi32(q[2], q[3]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi16(w0, w1));
    }
    packUnorm8Scalar(src + i, dst + i, count - i);
}

void weightedSumRowsSse2(const float* const* rows, const float* weights, std::uint32_t rowCount,
                         float* dst, std::size_t count) noexcept {
    weightedSumRowsT<Sse2V>(rows, weights, rowCount, dst, count);
}

void resampleRowRgbaSse2(const float* src, float* dst, std::size_t dstPixels,
                         const std::uint32_t* tapIndex, const float* tapWeight,
                         std::uint32_t taps) noexcept {
    for (std::size_t i = 0; i < dstPixels; ++i) {
        __m128 acc = _mm_setzero_ps();
        const std::uint32_t* idx = tapIndex + i * taps;
        const float* w = tapWeight + i * taps;
        for (std::uint32_t k = 0; k < taps; ++k) {
            const __m128 s = _mm_loadu_ps(src + static_cast<std::size_t>(idx[k]) * 4);
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(w[k]), s));
        }
        _mm_storeu_ps(dst + i * 4, acc);
    }
}

} // namespace cytexyr::simd
