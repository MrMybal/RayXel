#include "simd/KernelsGeneric.h"
#include "simd/SimdDispatch.h"

#include <arm_neon.h>

// AArch64 NEON backend. Min/max are expressed as compare + select so NaN handling matches the
// scalar reference (vmaxq_f32 would propagate NaN).

namespace cytexyr::simd {
namespace {

struct NeonV {
    using F = float32x4_t;
    using I = int32x4_t;
    using M = uint32x4_t;
    static constexpr std::size_t lanes() noexcept {
        return 4;
    }
    static F load(const float* p) noexcept {
        return vld1q_f32(p);
    }
    static void store(float* p, F a) noexcept {
        vst1q_f32(p, a);
    }
    static F set1(float x) noexcept {
        return vdupq_n_f32(x);
    }
    static I set1i(std::int32_t x) noexcept {
        return vdupq_n_s32(x);
    }
    static F add(F a, F b) noexcept {
        return vaddq_f32(a, b);
    }
    static F sub(F a, F b) noexcept {
        return vsubq_f32(a, b);
    }
    static F mul(F a, F b) noexcept {
        return vmulq_f32(a, b);
    }
    static F div(F a, F b) noexcept {
        return vdivq_f32(a, b);
    }
    static M cmpgt(F a, F b) noexcept {
        return vcgtq_f32(a, b);
    }
    static M cmple(F a, F b) noexcept {
        return vcleq_f32(a, b);
    }
    static F select(M m, F a, F b) noexcept {
        return vbslq_f32(m, a, b);
    }
    static F abs(F a) noexcept {
        return vabsq_f32(a);
    }
    static F copySign(F mag, F sgn) noexcept {
        const uint32x4_t signMask = vdupq_n_u32(0x80000000u);
        return vbslq_f32(signMask, sgn, mag);
    }
    static I castFI(F a) noexcept {
        return vreinterpretq_s32_f32(a);
    }
    static F castIF(I a) noexcept {
        return vreinterpretq_f32_s32(a);
    }
    static I addI(I a, I b) noexcept {
        return vaddq_s32(a, b);
    }
    static I subI(I a, I b) noexcept {
        return vsubq_s32(a, b);
    }
    static I andI(I a, I b) noexcept {
        return vandq_s32(a, b);
    }
    static I orI(I a, I b) noexcept {
        return vorrq_s32(a, b);
    }
    static I srli23(I a) noexcept {
        return vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(a), 23));
    }
    static I slli23(I a) noexcept {
        return vshlq_n_s32(a, 23);
    }
    static I cvttF2I(F a) noexcept {
        return vcvtq_s32_f32(a);
    }
    static F cvtI2F(I a) noexcept {
        return vcvtq_f32_s32(a);
    }
    static M alphaMask() noexcept {
        static const std::uint32_t kMask[4] = {0u, 0u, 0u, 0xFFFFFFFFu};
        return vld1q_u32(kMask);
    }
};

} // namespace

void scaleRgbaNeon(float* rgba, std::size_t pixels, const float scale[4]) noexcept {
    const float32x4_t s = vld1q_f32(scale);
    for (std::size_t i = 0; i < pixels; ++i) {
        vst1q_f32(rgba + i * 4, vmulq_f32(vld1q_f32(rgba + i * 4), s));
    }
}

void decodeSrgbRgbaNeon(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<NeonV, false>(rgba, pixels);
}

void encodeSrgbRgbaNeon(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<NeonV, true>(rgba, pixels);
}

void transformRgbNeon(float* rgba, std::size_t pixels, const float m[9]) noexcept {
    const float c0a[4] = {m[0], m[3], m[6], 0.0f};
    const float c1a[4] = {m[1], m[4], m[7], 0.0f};
    const float c2a[4] = {m[2], m[5], m[8], 0.0f};
    const float32x4_t c0 = vld1q_f32(c0a);
    const float32x4_t c1 = vld1q_f32(c1a);
    const float32x4_t c2 = vld1q_f32(c2a);
    const uint32x4_t alpha = NeonV::alphaMask();
    for (std::size_t i = 0; i < pixels; ++i) {
        const float32x4_t p = vld1q_f32(rgba + i * 4);
        const float32x4_t r = vdupq_laneq_f32(p, 0);
        const float32x4_t g = vdupq_laneq_f32(p, 1);
        const float32x4_t b = vdupq_laneq_f32(p, 2);
        const float32x4_t res = vaddq_f32(vaddq_f32(vmulq_f32(c0, r), vmulq_f32(c1, g)),
                                          vmulq_f32(c2, b));
        vst1q_f32(rgba + i * 4, vbslq_f32(alpha, p, res));
    }
}

void unpackUnorm8Neon(const std::uint8_t* src, float* dst, std::size_t count) noexcept {
    const float32x4_t k255 = vdupq_n_f32(255.0f);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const uint16x8_t w = vmovl_u8(vld1_u8(src + i));
        vst1q_f32(dst + i, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), k255));
        vst1q_f32(dst + i + 4, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(w))), k255));
    }
    unpackUnorm8Scalar(src + i, dst + i, count - i);
}

void packUnorm8Neon(const float* src, std::uint8_t* dst, std::size_t count) noexcept {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t k255 = vdupq_n_f32(255.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        uint32x4_t q[2];
        for (int k = 0; k < 2; ++k) {
            const float32x4_t x = vld1q_f32(src + i + 4 * k);
            float32x4_t v = vbslq_f32(vcgtq_f32(x, zero), x, zero);
            v = vbslq_f32(vcltq_f32(v, one), v, one);
            q[k] = vreinterpretq_u32_s32(vcvtq_s32_f32(vaddq_f32(vmulq_f32(v, k255), half)));
        }
        const uint16x8_t w = vcombine_u16(vmovn_u32(q[0]), vmovn_u32(q[1]));
        vst1_u8(dst + i, vmovn_u16(w));
    }
    packUnorm8Scalar(src + i, dst + i, count - i);
}

void weightedSumRowsNeon(const float* const* rows, const float* weights, std::uint32_t rowCount,
                         float* dst, std::size_t count) noexcept {
    weightedSumRowsT<NeonV>(rows, weights, rowCount, dst, count);
}

void resampleRowRgbaNeon(const float* src, float* dst, std::size_t dstPixels,
                         const std::uint32_t* tapIndex, const float* tapWeight,
                         std::uint32_t taps) noexcept {
    for (std::size_t i = 0; i < dstPixels; ++i) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const std::uint32_t* idx = tapIndex + i * taps;
        const float* w = tapWeight + i * taps;
        for (std::uint32_t k = 0; k < taps; ++k) {
            const float32x4_t s = vld1q_f32(src + static_cast<std::size_t>(idx[k]) * 4);
            acc = vaddq_f32(acc, vmulq_f32(vdupq_n_f32(w[k]), s));
        }
        vst1q_f32(dst + i * 4, acc);
    }
}

} // namespace cytexyr::simd
