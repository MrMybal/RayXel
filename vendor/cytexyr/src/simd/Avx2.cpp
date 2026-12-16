#include "simd/KernelsGeneric.h"
#include "simd/SimdDispatch.h"

#include <immintrin.h>

namespace cytexyr::simd {
namespace {

struct Avx2V {
    using F = __m256;
    using I = __m256i;
    using M = __m256;
    static constexpr std::size_t lanes() noexcept {
        return 8;
    }
    static F load(const float* p) noexcept {
        return _mm256_loadu_ps(p);
    }
    static void store(float* p, F a) noexcept {
        _mm256_storeu_ps(p, a);
    }
    static F set1(float x) noexcept {
        return _mm256_set1_ps(x);
    }
    static I set1i(std::int32_t x) noexcept {
        return _mm256_set1_epi32(x);
    }
    static F add(F a, F b) noexcept {
        return _mm256_add_ps(a, b);
    }
    static F sub(F a, F b) noexcept {
        return _mm256_sub_ps(a, b);
    }
    static F mul(F a, F b) noexcept {
        return _mm256_mul_ps(a, b);
    }
    static F div(F a, F b) noexcept {
        return _mm256_div_ps(a, b);
    }
    static M cmpgt(F a, F b) noexcept {
        return _mm256_cmp_ps(a, b, _CMP_GT_OQ);
    }
    static M cmple(F a, F b) noexcept {
        return _mm256_cmp_ps(a, b, _CMP_LE_OQ);
    }
    static F select(M m, F a, F b) noexcept {
        return _mm256_blendv_ps(b, a, m);
    }
    static F abs(F a) noexcept {
        return _mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
    }
    static F copySign(F mag, F sgn) noexcept {
        const F signMask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
        return _mm256_or_ps(_mm256_andnot_ps(signMask, mag), _mm256_and_ps(signMask, sgn));
    }
    static I castFI(F a) noexcept {
        return _mm256_castps_si256(a);
    }
    static F castIF(I a) noexcept {
        return _mm256_castsi256_ps(a);
    }
    static I addI(I a, I b) noexcept {
        return _mm256_add_epi32(a, b);
    }
    static I subI(I a, I b) noexcept {
        return _mm256_sub_epi32(a, b);
    }
    static I andI(I a, I b) noexcept {
        return _mm256_and_si256(a, b);
    }
    static I orI(I a, I b) noexcept {
        return _mm256_or_si256(a, b);
    }
    static I srli23(I a) noexcept {
        return _mm256_srli_epi32(a, 23);
    }
    static I slli23(I a) noexcept {
        return _mm256_slli_epi32(a, 23);
    }
    static I cvttF2I(F a) noexcept {
        return _mm256_cvttps_epi32(a);
    }
    static F cvtI2F(I a) noexcept {
        return _mm256_cvtepi32_ps(a);
    }
    static M alphaMask() noexcept {
        return _mm256_castsi256_ps(_mm256_set_epi32(-1, 0, 0, 0, -1, 0, 0, 0));
    }
};

} // namespace

void scaleRgbaAvx2(float* rgba, std::size_t pixels, const float scale[4]) noexcept {
    const __m128 s4 = _mm_loadu_ps(scale);
    const __m256 s = _mm256_set_m128(s4, s4);
    std::size_t i = 0;
    for (; i + 2 <= pixels; i += 2) {
        _mm256_storeu_ps(rgba + i * 4, _mm256_mul_ps(_mm256_loadu_ps(rgba + i * 4), s));
    }
    scaleRgbaScalar(rgba + i * 4, pixels - i, scale);
}

void decodeSrgbRgbaAvx2(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<Avx2V, false>(rgba, pixels);
}

void encodeSrgbRgbaAvx2(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<Avx2V, true>(rgba, pixels);
}

void transformRgbAvx2(float* rgba, std::size_t pixels, const float m[9]) noexcept {
    const __m256 c0 = _mm256_setr_ps(m[0], m[3], m[6], 0.0f, m[0], m[3], m[6], 0.0f);
    const __m256 c1 = _mm256_setr_ps(m[1], m[4], m[7], 0.0f, m[1], m[4], m[7], 0.0f);
    const __m256 c2 = _mm256_setr_ps(m[2], m[5], m[8], 0.0f, m[2], m[5], m[8], 0.0f);
    const __m256 alpha = Avx2V::alphaMask();
    std::size_t i = 0;
    for (; i + 2 <= pixels; i += 2) {
        const __m256 p = _mm256_loadu_ps(rgba + i * 4);
        const __m256 r = _mm256_permute_ps(p, _MM_SHUFFLE(0, 0, 0, 0));
        const __m256 g = _mm256_permute_ps(p, _MM_SHUFFLE(1, 1, 1, 1));
        const __m256 b = _mm256_permute_ps(p, _MM_SHUFFLE(2, 2, 2, 2));
        const __m256 res = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(c0, r), _mm256_mul_ps(c1, g)), _mm256_mul_ps(c2, b));
        _mm256_storeu_ps(rgba + i * 4, Avx2V::select(alpha, p, res));
    }
    transformRgbScalar(rgba + i * 4, pixels - i, m);
}

void unpackUnorm8Avx2(const std::uint8_t* src, float* dst, std::size_t count) noexcept {
    const __m256 k255 = _mm256_set1_ps(255.0f);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)), k255));
    }
    unpackUnorm8Scalar(src + i, dst + i, count - i);
}

void packUnorm8Avx2(const float* src, std::uint8_t* dst, std::size_t count) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 k255 = _mm256_set1_ps(255.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_max_ps(_mm256_loadu_ps(src + i), zero); // NaN -> 0
        v = _mm256_min_ps(v, one);
        const __m256i q = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(v, k255), half));
        alignas(32) std::int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), q);
        for (int k = 0; k < 8; ++k) {
            dst[i + k] = static_cast<std::uint8_t>(tmp[k]);
        }
    }
    packUnorm8Scalar(src + i, dst + i, count - i);
}

void weightedSumRowsAvx2(const float* const* rows, const float* weights, std::uint32_t rowCount,
                         float* dst, std::size_t count) noexcept {
    weightedSumRowsT<Avx2V>(rows, weights, rowCount, dst, count);
}

void resampleRowRgbaAvx2(const float* src, float* dst, std::size_t dstPixels,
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
