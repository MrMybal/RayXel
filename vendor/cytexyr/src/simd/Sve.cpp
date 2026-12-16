#include "simd/KernelsGeneric.h"
#include "simd/SimdDispatch.h"

#include <arm_sve.h>

// ARM SVE backend (vector-length agnostic). Full vectors run through the generic algorithms;
// remainders use the 4-lane scalar policy, which executes the identical IEEE operations.

namespace cytexyr::simd {
namespace {

struct SveV {
    using F = svfloat32_t;
    using I = svint32_t;
    using M = svbool_t;
    static std::size_t lanes() noexcept {
        return static_cast<std::size_t>(svcntw());
    }
    static svbool_t all() noexcept {
        return svptrue_b32();
    }
    static F load(const float* p) noexcept {
        return svld1_f32(all(), p);
    }
    static void store(float* p, F a) noexcept {
        svst1_f32(all(), p, a);
    }
    static F set1(float x) noexcept {
        return svdup_n_f32(x);
    }
    static I set1i(std::int32_t x) noexcept {
        return svdup_n_s32(x);
    }
    static F add(F a, F b) noexcept {
        return svadd_f32_x(all(), a, b);
    }
    static F sub(F a, F b) noexcept {
        return svsub_f32_x(all(), a, b);
    }
    static F mul(F a, F b) noexcept {
        return svmul_f32_x(all(), a, b);
    }
    static F div(F a, F b) noexcept {
        return svdiv_f32_x(all(), a, b);
    }
    static M cmpgt(F a, F b) noexcept {
        return svcmpgt_f32(all(), a, b);
    }
    static M cmple(F a, F b) noexcept {
        return svcmple_f32(all(), a, b);
    }
    static F select(M m, F a, F b) noexcept {
        return svsel_f32(m, a, b);
    }
    static F abs(F a) noexcept {
        return svabs_f32_x(all(), a);
    }
    static F copySign(F mag, F sgn) noexcept {
        const svuint32_t m = svand_n_u32_x(all(), svreinterpret_u32_f32(mag), 0x7FFFFFFFu);
        const svuint32_t s = svand_n_u32_x(all(), svreinterpret_u32_f32(sgn), 0x80000000u);
        return svreinterpret_f32_u32(svorr_u32_x(all(), m, s));
    }
    static I castFI(F a) noexcept {
        return svreinterpret_s32_f32(a);
    }
    static F castIF(I a) noexcept {
        return svreinterpret_f32_s32(a);
    }
    static I addI(I a, I b) noexcept {
        return svadd_s32_x(all(), a, b);
    }
    static I subI(I a, I b) noexcept {
        return svsub_s32_x(all(), a, b);
    }
    static I andI(I a, I b) noexcept {
        return svand_s32_x(all(), a, b);
    }
    static I orI(I a, I b) noexcept {
        return svorr_s32_x(all(), a, b);
    }
    static I srli23(I a) noexcept {
        return svreinterpret_s32_u32(svlsr_n_u32_x(all(), svreinterpret_u32_s32(a), 23));
    }
    static I slli23(I a) noexcept {
        return svlsl_n_s32_x(all(), a, 23);
    }
    static I cvttF2I(F a) noexcept {
        return svcvt_s32_f32_x(all(), a);
    }
    static F cvtI2F(I a) noexcept {
        return svcvt_f32_s32_x(all(), a);
    }
    static M alphaMask() noexcept {
        const svuint32_t lane = svindex_u32(0, 1);
        return svcmpeq_n_u32(all(), svand_n_u32_x(all(), lane, 3u), 3u);
    }
};

} // namespace

void scaleRgbaSve(float* rgba, std::size_t pixels, const float scale[4]) noexcept {
    const std::size_t total = pixels * 4;
    const svuint32_t channel = svand_n_u32_x(svptrue_b32(), svindex_u32(0, 1), 3u);
    const svfloat32_t s = svld1_gather_u32index_f32(svptrue_b32(), scale, channel);
    for (std::size_t i = 0; i < total; i += svcntw()) {
        const svbool_t pg = svwhilelt_b32_u64(i, total);
        svst1_f32(pg, rgba + i, svmul_f32_x(pg, svld1_f32(pg, rgba + i), s));
    }
}

void decodeSrgbRgbaSve(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<SveV, false>(rgba, pixels);
}

void encodeSrgbRgbaSve(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<SveV, true>(rgba, pixels);
}

void transformRgbSve(float* rgba, std::size_t pixels, const float m[9]) noexcept {
    std::size_t i = 0;
    const std::size_t step = svcntw();
    for (; i + step <= pixels; i += step) {
        const svbool_t pg = svptrue_b32();
        const svfloat32x4_t px = svld4_f32(pg, rgba + i * 4);
        const svfloat32_t r = svget4_f32(px, 0);
        const svfloat32_t g = svget4_f32(px, 1);
        const svfloat32_t b = svget4_f32(px, 2);
        const svfloat32_t a = svget4_f32(px, 3);
        const svfloat32_t r2 = svadd_f32_x(
            pg, svadd_f32_x(pg, svmul_n_f32_x(pg, r, m[0]), svmul_n_f32_x(pg, g, m[1])),
            svmul_n_f32_x(pg, b, m[2]));
        const svfloat32_t g2 = svadd_f32_x(
            pg, svadd_f32_x(pg, svmul_n_f32_x(pg, r, m[3]), svmul_n_f32_x(pg, g, m[4])),
            svmul_n_f32_x(pg, b, m[5]));
        const svfloat32_t b2 = svadd_f32_x(
            pg, svadd_f32_x(pg, svmul_n_f32_x(pg, r, m[6]), svmul_n_f32_x(pg, g, m[7])),
            svmul_n_f32_x(pg, b, m[8]));
        svst4_f32(pg, rgba + i * 4, svcreate4_f32(r2, g2, b2, a));
    }
    transformRgbScalar(rgba + i * 4, pixels - i, m);
}

void unpackUnorm8Sve(const std::uint8_t* src, float* dst, std::size_t count) noexcept {
    const svfloat32_t k255 = svdup_n_f32(255.0f);
    for (std::size_t i = 0; i < count; i += svcntw()) {
        const svbool_t pg = svwhilelt_b32_u64(i, count);
        const svuint32_t v = svld1ub_u32(pg, src + i);
        svst1_f32(pg, dst + i, svdiv_f32_x(pg, svcvt_f32_u32_x(pg, v), k255));
    }
}

void packUnorm8Sve(const float* src, std::uint8_t* dst, std::size_t count) noexcept {
    const svfloat32_t zero = svdup_n_f32(0.0f);
    const svfloat32_t one = svdup_n_f32(1.0f);
    for (std::size_t i = 0; i < count; i += svcntw()) {
        const svbool_t pg = svwhilelt_b32_u64(i, count);
        const svfloat32_t x = svld1_f32(pg, src + i);
        svfloat32_t v = svsel_f32(svcmpgt_f32(pg, x, zero), x, zero);
        v = svsel_f32(svcmplt_f32(pg, v, one), v, one);
        v = svadd_n_f32_x(pg, svmul_n_f32_x(pg, v, 255.0f), 0.5f);
        svst1b_u32(pg, dst + i, svreinterpret_u32_s32(svcvt_s32_f32_x(pg, v)));
    }
}

void weightedSumRowsSve(const float* const* rows, const float* weights, std::uint32_t rowCount,
                        float* dst, std::size_t count) noexcept {
    weightedSumRowsT<SveV>(rows, weights, rowCount, dst, count);
}

void resampleRowRgbaSve(const float* src, float* dst, std::size_t dstPixels,
                        const std::uint32_t* tapIndex, const float* tapWeight,
                        std::uint32_t taps) noexcept {
    // Gathers would not beat the 128-bit-per-pixel layout here; keep the reference loop.
    resampleRowRgbaScalar(src, dst, dstPixels, tapIndex, tapWeight, taps);
}

} // namespace cytexyr::simd
