#include "simd/KernelsGeneric.h"
#include "simd/SimdDispatch.h"

// Scalar reference backend. Every other backend must match these results bit for bit.

namespace cytexyr::simd {

void scaleRgbaScalar(float* rgba, std::size_t pixels, const float scale[4]) noexcept {
    for (std::size_t i = 0; i < pixels; ++i) {
        float* p = rgba + i * 4;
        p[0] = p[0] * scale[0];
        p[1] = p[1] * scale[1];
        p[2] = p[2] * scale[2];
        p[3] = p[3] * scale[3];
    }
}

void decodeSrgbRgbaScalar(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<ScalarV4, false>(rgba, pixels);
}

void encodeSrgbRgbaScalar(float* rgba, std::size_t pixels) noexcept {
    srgbRgbaLoopT<ScalarV4, true>(rgba, pixels);
}

void transformRgbScalar(float* rgba, std::size_t pixels, const float m[9]) noexcept {
    for (std::size_t i = 0; i < pixels; ++i) {
        float* p = rgba + i * 4;
        const float r = p[0];
        const float g = p[1];
        const float b = p[2];
        p[0] = (m[0] * r + m[1] * g) + m[2] * b;
        p[1] = (m[3] * r + m[4] * g) + m[5] * b;
        p[2] = (m[6] * r + m[7] * g) + m[8] * b;
    }
}

void unpackUnorm8Scalar(const std::uint8_t* src, float* dst, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]) / 255.0f;
    }
}

void packUnorm8Scalar(const float* src, std::uint8_t* dst, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        float v = src[i] > 0.0f ? src[i] : 0.0f; // NaN -> 0, like maxps(x, 0)
        v = v < 1.0f ? v : 1.0f;
        dst[i] = static_cast<std::uint8_t>(static_cast<std::int32_t>(v * 255.0f + 0.5f));
    }
}

void weightedSumRowsScalar(const float* const* rows, const float* weights, std::uint32_t rowCount,
                           float* dst, std::size_t count) noexcept {
    weightedSumRowsT<ScalarV4>(rows, weights, rowCount, dst, count);
}

void resampleRowRgbaScalar(const float* src, float* dst, std::size_t dstPixels,
                           const std::uint32_t* tapIndex, const float* tapWeight,
                           std::uint32_t taps) noexcept {
    for (std::size_t i = 0; i < dstPixels; ++i) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const std::uint32_t* idx = tapIndex + i * taps;
        const float* w = tapWeight + i * taps;
        for (std::uint32_t k = 0; k < taps; ++k) {
            const float* s = src + static_cast<std::size_t>(idx[k]) * 4;
            acc[0] = acc[0] + w[k] * s[0];
            acc[1] = acc[1] + w[k] * s[1];
            acc[2] = acc[2] + w[k] * s[2];
            acc[3] = acc[3] + w[k] * s[3];
        }
        float* d = dst + i * 4;
        d[0] = acc[0];
        d[1] = acc[1];
        d[2] = acc[2];
        d[3] = acc[3];
    }
}

} // namespace cytexyr::simd
