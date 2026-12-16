#include "simd/KernelsGeneric.h"
#include "simd/SimdDispatch.h"

#include <immintrin.h>

namespace cytexyr::simd {
namespace {

struct Avx512V {
    using F = __m512;
    using I = __m512i;
    using M = __mmask16;
    static constexpr std::size_t lanes() noexcept {
        return 16;
    }
    static F load(const float* p) noexcept {
        return _mm512_loadu_ps(p);
    }
    static void store(float* p, F a) noexcept {
        _mm512_storeu_ps(p, a);
    }
    static F set1(float x) noexcept {
        return _mm512_set1_ps(x);
    }
    static I set1i(std::int32_t x) noexcept {
        return _mm512_set1_epi32(x);
    }
    static F add(F a, F b) noexcept {
        return _mm512_add_ps(a, b);
    }
    static F sub(F a, F b) noexcept {
        return _mm512_sub_ps(a, b);
    }
    static F mul(F a, F b) noexcept {
        return _mm512_mul_ps(a, b);
    }
    static F div(F a, F b) noexcept {
        return _mm512_div_ps(a, b);
    }
    static M cmpgt(F a, F b) noexcept {
        return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ);
    }
    static M cmple(F a, F b) noexcept {
        return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ);
    }
    static F select(M m, F a, F b) noexcept {
        return _mm512_mask_blend_ps(m, b, a);
    }
    static F abs(F a) noexcept {
        return _mm512_castsi512_ps(
            _mm512_and_si512(_mm512_castps_si512(a), _mm512_set1_epi32(0x7FFFFFFF)));
    }
    static F copySign(F mag, F sgn) noexcept {
        const I signMask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
        return _mm512_castsi512_ps(
            _mm512_or_si512(_mm512_andnot_si512(signMask, _mm512_castps_si512(mag)),
                            _mm512_and_si512(signMask, _mm512_castps_si512(sgn))));
    }
    static I castFI(F a) noexcept {
        return _mm512_castps_si512(a);
    }
    static F castIF(I a) noexcept {
        return _mm512_castsi512_ps(a);
    }
    static I addI(I a, I b) noexcept {
        return _mm512_add_epi32(a, b);
    }
    static I subI(I a, I b) noexcept {
        return _mm512_sub_epi32(a, b);
    }
    static I andI(I a, I b) noexcept {
        return _mm512_and_si512(a, b);
    }
    static I orI(I a, I b) noexcept {
        return _mm512_or_si512(a, b);
    }
    static I srli23(I a) noexcept {
        return _mm512_srli_epi32(a, 23);
    }
    static I slli23(I a) noexcept {
        return _mm512_slli_epi32(a, 23);
    }
    static I cvttF2I(F a) noexcept {
        return _mm512_cvttps_epi32(a);
    }
    static F cvtI2F(I a) noexcept {
        return _mm512_cvtepi32_ps(a);
    }
    static M alphaMask() noexcept {
        return static_cast<__mmask16>(0x8888u);
    }
};

} // namespace

void scaleRgbaAvx512(float* rgba, std::size_t pixels, const float scale[4]) noexcept {
    const __m512 s = _mm512_broadcast_f32x4(_mm_loadu_ps(scale));
    std::size_t i = 0;
    for (; i + 4 <= pixels; i += 4) {
        _mm512_storeu_ps(rgba + i * 4, _mm512_mul_ps(_mm512_loadu_ps(rgba + i * 4), s));
    }
    scaleRgbaScalar(rgba + i * 4, pixels - i, scale);
}

void decodeSrgbRgbaAvx512(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<Avx512V, false>(rgba, pixels);
}

void encodeSrgbRgbaAvx512(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<Avx512V, true>(rgba, pixels);
}

void transformRgbAvx512(float* rgba, std::size_t pixels, const float m[9]) noexcept {
    const __m512 c0 = _mm512_broadcast_f32x4(_mm_setr_ps(m[0], m[3], m[6], 0.0f));
    const __m512 c1 = _mm512_broadcast_f32x4(_mm_setr_ps(m[1], m[4], m[7], 0.0f));
    const __m512 c2 = _mm512_broadcast_f32x4(_mm_setr_ps(m[2], m[5], m[8], 0.0f));
    std::size_t i = 0;
    for (; i + 4 <= pixels; i += 4) {
        const __m512 p = _mm512_loadu_ps(rgba + i * 4);
        const __m512 r = _mm512_permute_ps(p, _MM_SHUFFLE(0, 0, 0, 0));
        const __m512 g = _mm512_permute_ps(p, _MM_SHUFFLE(1, 1, 1, 1));
        const __m512 b = _mm512_permute_ps(p, _MM_SHUFFLE(2, 2, 2, 2));
        const __m512 res = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(c0, r), _mm512_mul_ps(c1, g)), _mm512_mul_ps(c2, b));
        _mm512_storeu_ps(rgba + i * 4, Avx512V::select(Avx512V::alphaMask(), p, res));
    }
    transformRgbScalar(rgba + i * 4, pixels - i, m);
}

void unpackUnorm8Avx512(const std::uint8_t* src, float* dst, std::size_t count) noexcept {
    const __m512 k255 = _mm512_set1_ps(255.0f);
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm512_storeu_ps(dst + i, _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v)), k255));
    }
    unpackUnorm8Scalar(src + i, dst + i, count - i);
}

void packUnorm8Avx512(const float* src, std::uint8_t* dst, std::size_t count) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 k255 = _mm512_set1_ps(255.0f);
    const __m512 half = _mm512_set1_ps(0.5f);
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m512 x = _mm512_loadu_ps(src + i);
        // Explicit compare/select keeps the scalar NaN semantics (x > 0 ? x : 0).
        __m512 v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ), zero, x);
        v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, one, _CMP_LT_OQ), one, v);
        const __m512i q = _mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(v, k255), half));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm512_cvtepi32_epi8(q));
    }
    packUnorm8Scalar(src + i, dst + i, count - i);
}

void weightedSumRowsAvx512(const float* const* rows, const float* weights, std::uint32_t rowCount,
                           float* dst, std::size_t count) noexcept {
    weightedSumRowsT<Avx512V>(rows, weights, rowCount, dst, count);
}

void resampleRowRgbaAvx512(const float* src, float* dst, std::size_t dstPixels,
                           const std::uint32_t* tapIndex, const float* tapWeight,
                           std::uint32_t taps) noexcept {
    // One RGBA pixel per 128-bit register: gathering several source pixels into wider registers
    // costs more than it saves for these short, irregular tap lists.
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
