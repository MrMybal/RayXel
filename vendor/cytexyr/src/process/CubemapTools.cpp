#include "cytexyr/process/CubemapTools.h"
#include "detail/FiniteValues.h"
#include "detail/Trace.h"
#include "simd/SimdDispatch.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace cytexyr {

Direction cubeFaceToDirection(CubeFace face, float s, float t) noexcept {
    const float a = 2.0f * s - 1.0f;
    const float b = 2.0f * t - 1.0f;
    switch (face) {
    case CubeFace::positiveX:
        return {1.0f, -b, -a};
    case CubeFace::negativeX:
        return {-1.0f, -b, a};
    case CubeFace::positiveY:
        return {a, 1.0f, b};
    case CubeFace::negativeY:
        return {a, -1.0f, -b};
    case CubeFace::positiveZ:
        return {a, -b, 1.0f};
    case CubeFace::negativeZ:
    default:
        return {-a, -b, -1.0f};
    }
}

void directionToCubeFace(Direction d, CubeFace& face, float& s, float& t) noexcept {
    const float ax = std::fabs(d.x);
    const float ay = std::fabs(d.y);
    const float az = std::fabs(d.z);
    float sc = 0.0f;
    float tc = 0.0f;
    float ma = 1.0f;
    if (ax >= ay && ax >= az) {
        ma = ax;
        if (d.x >= 0.0f) {
            face = CubeFace::positiveX;
            sc = -d.z;
            tc = -d.y;
        } else {
            face = CubeFace::negativeX;
            sc = d.z;
            tc = -d.y;
        }
    } else if (ay >= az) {
        ma = ay;
        if (d.y >= 0.0f) {
            face = CubeFace::positiveY;
            sc = d.x;
            tc = d.z;
        } else {
            face = CubeFace::negativeY;
            sc = d.x;
            tc = -d.z;
        }
    } else {
        ma = az;
        if (d.z >= 0.0f) {
            face = CubeFace::positiveZ;
            sc = d.x;
            tc = -d.y;
        } else {
            face = CubeFace::negativeZ;
            sc = -d.x;
            tc = -d.y;
        }
    }
    s = 0.5f * (sc / ma + 1.0f);
    t = 0.5f * (tc / ma + 1.0f);
}

void directionToEquirect(Direction d, float& u, float& v) noexcept {
    const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    const float y = std::clamp(d.y / len, -1.0f, 1.0f);
    u = 0.5f + std::atan2(d.x, -d.z) / (2.0f * std::numbers::pi_v<float>);
    v = std::acos(y) / std::numbers::pi_v<float>;
}

Direction equirectToDirection(float u, float v) noexcept {
    const float phi = (u - 0.5f) * 2.0f * std::numbers::pi_v<float>;
    const float theta = v * std::numbers::pi_v<float>;
    const float st = std::sin(theta);
    return {st * std::sin(phi), std::cos(theta), -st * std::cos(phi)};
}

namespace {

void sampleEquirect(const float* px, std::uint32_t w, std::uint32_t h, float u, float v,
                    float out[4]) noexcept {
    const float fx = u * static_cast<float>(w) - 0.5f;
    const float fy = std::clamp(v * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1));
    const float x0f = std::floor(fx);
    const float y0f = std::floor(fy);
    const float tx = fx - x0f;
    const float ty = fy - y0f;
    const auto wrap = [w](long long x) {
        const long long m = static_cast<long long>(w);
        return static_cast<std::uint32_t>(((x % m) + m) % m);
    };
    const std::uint32_t x0 = wrap(static_cast<long long>(x0f));
    const std::uint32_t x1 = wrap(static_cast<long long>(x0f) + 1);
    const std::uint32_t y0 = static_cast<std::uint32_t>(y0f);
    const std::uint32_t y1 = std::min(y0 + 1, h - 1);
    const float* p00 = px + (static_cast<std::size_t>(y0) * w + x0) * 4;
    const float* p10 = px + (static_cast<std::size_t>(y0) * w + x1) * 4;
    const float* p01 = px + (static_cast<std::size_t>(y1) * w + x0) * 4;
    const float* p11 = px + (static_cast<std::size_t>(y1) * w + x1) * 4;
    for (int c = 0; c < 4; ++c) {
        const float top = p00[c] + (p10[c] - p00[c]) * tx;
        const float bottom = p01[c] + (p11[c] - p01[c]) * tx;
        out[c] = top + (bottom - top) * ty;
    }
}

void sampleCubeFace(const float* face, std::uint32_t n, float s, float t, float out[4]) noexcept {
    const float maxc = static_cast<float>(n - 1);
    const float fx = std::clamp(s * static_cast<float>(n) - 0.5f, 0.0f, maxc);
    const float fy = std::clamp(t * static_cast<float>(n) - 0.5f, 0.0f, maxc);
    const auto x0 = static_cast<std::uint32_t>(fx);
    const auto y0 = static_cast<std::uint32_t>(fy);
    const std::uint32_t x1 = std::min(x0 + 1, n - 1);
    const std::uint32_t y1 = std::min(y0 + 1, n - 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float* p00 = face + (static_cast<std::size_t>(y0) * n + x0) * 4;
    const float* p10 = face + (static_cast<std::size_t>(y0) * n + x1) * 4;
    const float* p01 = face + (static_cast<std::size_t>(y1) * n + x0) * 4;
    const float* p11 = face + (static_cast<std::size_t>(y1) * n + x1) * 4;
    for (int c = 0; c < 4; ++c) {
        const float top = p00[c] + (p10[c] - p00[c]) * tx;
        const float bottom = p01[c] + (p11[c] - p01[c]) * tx;
        out[c] = top + (bottom - top) * ty;
    }
}

/// True when the values carry the sRGB curve: averages are taken on decoded ones, as for mips.
bool srgbEncoded(const Image& image) noexcept {
    return image.usage() != TextureUsage::normalMap && image.colorSpace() != ColorSpace::data &&
           transferFunctionOf(image.colorSpace()) == TransferFunction::srgb;
}

/// Mip 0 of `source` as rgba32Float values that can be interpolated: `source` itself when it
/// already is, `storage` (converted, linear, without NaN nor infinity) otherwise.
Status filterableSource(const Image& source, Image& storage, const Image*& out) {
    out = &source;
    if (source.format() != PixelFormat::rgba32Float) {
        CYTEXYR_RETURN_IF_ERROR(toRgba32f(source, storage));
        out = &storage;
    }
    const bool decode = srgbEncoded(source);
    const simd::KernelTable& k = simd::kernels(CpuBackend::automatic);
    for (std::uint32_t layer = 0; layer < out->layers(); ++layer) {
        const std::size_t floats = out->data(layer, 0).size() / 4;
        if (!decode && detail::allSummable(out->pixelsF(layer), floats)) {
            continue;
        }
        if (out != &storage) {
            storage = source;
            out = &storage;
        }
        detail::makeFinite(storage.pixelsF(layer), floats);
        if (decode) {
            k.decodeSrgbRgba(storage.pixelsF(layer), floats / 4);
            detail::makeFinite(storage.pixelsF(layer), floats); // the curve raises large values further
        }
    }
    return Status::success();
}

bool isCube(const Image& image) noexcept {
    return image.dimension() == TextureDimension::textureCube ||
           image.dimension() == TextureDimension::textureCubeArray;
}

} // namespace

Status equirectToCubemap(const Image& equirect, std::uint32_t faceSize, Image& cube,
                         const CubemapConversionOptions& options) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::equirectToCubemap");
    if (faceSize == 0 || equirect.empty() || isCompressedFormat(equirect.format())) {
        return Status(StatusCode::invalidArgument, "invalid equirect source or face size");
    }
    Image src;
    const Image* srcPtr = nullptr;
    CYTEXYR_RETURN_IF_ERROR(filterableSource(equirect, src, srcPtr));
    ImageDesc d;
    d.dimension = TextureDimension::textureCube;
    d.format = PixelFormat::rgba32Float;
    d.width = faceSize;
    d.height = faceSize;
    d.layers = 6;
    d.colorSpace = equirect.colorSpace();
    d.usage = TextureUsage::hdrEnvironment;
    Image result;
    CYTEXYR_RETURN_IF_ERROR(Image::create(d, result));
    const float* px = srcPtr->pixelsF();
    const std::uint32_t w = srcPtr->width();
    const std::uint32_t h = srcPtr->height();
    const std::uint32_t n = std::max(1u, options.samplesPerAxis);
    const float invSamples = 1.0f / static_cast<float>(n * n);
    const bool encode = srgbEncoded(equirect);
    const simd::KernelTable& k = simd::kernels(CpuBackend::automatic);
    parallelForRange(options.jobs, 6 * faceSize, 1, [&](std::uint32_t begin, std::uint32_t end) {
        for (std::uint32_t row = begin; row < end; ++row) {
            const std::uint32_t f = row / faceSize;
            const std::uint32_t y = row % faceSize;
            float* dst = result.pixelsF(f) + static_cast<std::size_t>(y) * faceSize * 4;
            for (std::uint32_t x = 0; x < faceSize; ++x) {
                float acc[4] = {0, 0, 0, 0};
                for (std::uint32_t j = 0; j < n; ++j) {
                    for (std::uint32_t i = 0; i < n; ++i) {
                        const float s = (static_cast<float>(x) + (static_cast<float>(i) + 0.5f) / static_cast<float>(n)) /
                                        static_cast<float>(faceSize);
                        const float t = (static_cast<float>(y) + (static_cast<float>(j) + 0.5f) / static_cast<float>(n)) /
                                        static_cast<float>(faceSize);
                        float u = 0.0f;
                        float v = 0.0f;
                        directionToEquirect(cubeFaceToDirection(static_cast<CubeFace>(f), s, t), u, v);
                        float sample[4];
                        sampleEquirect(px, w, h, u, v, sample);
                        for (int c = 0; c < 4; ++c) {
                            acc[c] += sample[c];
                        }
                    }
                }
                for (int c = 0; c < 4; ++c) {
                    dst[x * 4 + static_cast<std::uint32_t>(c)] = acc[c] * invSamples;
                }
            }
            if (encode) {
                k.encodeSrgbRgba(dst, faceSize);
            }
        }
    });
    cube = std::move(result);
    return Status::success();
}

Status cubemapToEquirect(const Image& cube, std::uint32_t width, std::uint32_t height,
                         Image& equirect, const CubemapConversionOptions& options) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::cubemapToEquirect");
    if (!isCube(cube) || width == 0 || height == 0 || isCompressedFormat(cube.format())) {
        return Status(StatusCode::invalidArgument, "cubemapToEquirect needs an uncompressed cubemap");
    }
    Image src;
    const Image* c = nullptr;
    CYTEXYR_RETURN_IF_ERROR(filterableSource(cube, src, c));
    ImageDesc d;
    d.format = PixelFormat::rgba32Float;
    d.width = width;
    d.height = height;
    d.colorSpace = cube.colorSpace();
    d.usage = TextureUsage::hdrEnvironment;
    Image result;
    CYTEXYR_RETURN_IF_ERROR(Image::create(d, result));
    const std::uint32_t n = c->width();
    const std::uint32_t ss = std::max(1u, options.samplesPerAxis);
    const float invSamples = 1.0f / static_cast<float>(ss * ss);
    const bool encode = srgbEncoded(cube);
    const simd::KernelTable& kernels = simd::kernels(CpuBackend::automatic);
    parallelForRange(options.jobs, height, 1, [&](std::uint32_t begin, std::uint32_t end) {
        for (std::uint32_t y = begin; y < end; ++y) {
            float* dst = result.pixelsF() + static_cast<std::size_t>(y) * width * 4;
            for (std::uint32_t x = 0; x < width; ++x) {
                float acc[4] = {0, 0, 0, 0};
                for (std::uint32_t j = 0; j < ss; ++j) {
                    for (std::uint32_t i = 0; i < ss; ++i) {
                        const float u = (static_cast<float>(x) + (static_cast<float>(i) + 0.5f) / static_cast<float>(ss)) /
                                        static_cast<float>(width);
                        const float v = (static_cast<float>(y) + (static_cast<float>(j) + 0.5f) / static_cast<float>(ss)) /
                                        static_cast<float>(height);
                        CubeFace face{};
                        float s = 0.0f;
                        float t = 0.0f;
                        directionToCubeFace(equirectToDirection(u, v), face, s, t);
                        float sample[4];
                        sampleCubeFace(c->pixelsF(static_cast<std::uint32_t>(face)), n, s, t, sample);
                        for (int k = 0; k < 4; ++k) {
                            acc[k] += sample[k];
                        }
                    }
                }
                for (int k = 0; k < 4; ++k) {
                    dst[x * 4 + static_cast<std::uint32_t>(k)] = acc[k] * invSamples;
                }
            }
            if (encode) {
                kernels.encodeSrgbRgba(dst, width);
            }
        }
    });
    equirect = std::move(result);
    return Status::success();
}

Status fixCubemapEdges(Image& cube, std::uint32_t mip) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::fixCubemapEdges");
    if (!isCube(cube) || cube.format() != PixelFormat::rgba32Float || mip >= cube.mipLevels()) {
        return Status(StatusCode::invalidArgument, "fixCubemapEdges needs an rgba32Float cubemap");
    }
    const std::uint32_t n = cube.mipExtent(mip).width;
    const std::size_t faceFloats = static_cast<std::size_t>(n) * n * 4;
    struct Texel {
        std::uint32_t face, x, y;
        bool operator<(const Texel& o) const noexcept {
            return face != o.face ? face < o.face : (y != o.y ? y < o.y : x < o.x);
        }
        bool operator==(const Texel& o) const noexcept {
            return face == o.face && x == o.x && y == o.y;
        }
    };
    const float fn = static_cast<float>(n);
    const auto neighbor = [&](std::uint32_t f, float s, float t) {
        CubeFace face{};
        float s2 = 0.0f;
        float t2 = 0.0f;
        directionToCubeFace(cubeFaceToDirection(static_cast<CubeFace>(f), s, t), face, s2, t2);
        const auto clampI = [&](float v) {
            return static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::floor(v * fn)), 0, static_cast<int>(n) - 1));
        };
        return Texel{static_cast<std::uint32_t>(face), clampI(s2), clampI(t2)};
    };
    const float eps = 0.25f / fn;
    const bool srgb = srgbEncoded(cube);
    const simd::KernelTable& k = simd::kernels(CpuBackend::automatic);
    for (std::uint32_t base = 0; base + 6 <= cube.layers(); base += 6) {
        std::vector<float> orig(6 * faceFloats);
        for (std::uint32_t f = 0; f < 6; ++f) {
            std::copy_n(cube.pixelsF(base + f, mip), faceFloats, orig.data() + f * faceFloats);
        }
        if (srgb) {
            detail::makeFinite(orig.data(), orig.size());
            k.decodeSrgbRgba(orig.data(), orig.size() / 4);
        }
        const auto at = [&](const Texel& t) {
            return orig.data() + t.face * faceFloats + (static_cast<std::size_t>(t.y) * n + t.x) * 4;
        };
        if (n == 1) {
            float avg[4] = {0, 0, 0, 0};
            for (std::uint32_t f = 0; f < 6; ++f) {
                for (int c = 0; c < 4; ++c) {
                    avg[c] += orig[f * 4 + static_cast<std::size_t>(c)];
                }
            }
            for (std::uint32_t f = 0; f < 6; ++f) {
                float* p = cube.pixelsF(base + f, mip);
                for (int c = 0; c < 4; ++c) {
                    p[c] = avg[c] / 6.0f;
                }
                if (srgb) {
                    k.encodeSrgbRgba(p, 1);
                }
            }
            continue;
        }
        for (std::uint32_t f = 0; f < 6; ++f) {
            float* dstFace = cube.pixelsF(base + f, mip);
            for (std::uint32_t y = 0; y < n; ++y) {
                for (std::uint32_t x = 0; x < n; ++x) {
                    if (x != 0 && y != 0 && x != n - 1 && y != n - 1) {
                        continue;
                    }
                    Texel set[3] = {Texel{f, x, y}, {}, {}};
                    std::uint32_t count = 1;
                    const float sc = (static_cast<float>(x) + 0.5f) / fn;
                    const float tc = (static_cast<float>(y) + 0.5f) / fn;
                    const auto add = [&](Texel t) {
                        for (std::uint32_t i = 0; i < count; ++i) {
                            if (set[i] == t) {
                                return;
                            }
                        }
                        if (count < 3) {
                            set[count++] = t;
                        }
                    };
                    if (x == 0) {
                        add(neighbor(f, -eps, tc));
                    }
                    if (x == n - 1) {
                        add(neighbor(f, 1.0f + eps, tc));
                    }
                    if (y == 0) {
                        add(neighbor(f, sc, -eps));
                    }
                    if (y == n - 1) {
                        add(neighbor(f, sc, 1.0f + eps));
                    }
                    std::sort(set, set + count);
                    float avg[4] = {0, 0, 0, 0};
                    for (std::uint32_t i = 0; i < count; ++i) {
                        const float* p = at(set[i]);
                        for (int c = 0; c < 4; ++c) {
                            avg[c] += p[c];
                        }
                    }
                    float* d = dstFace + (static_cast<std::size_t>(y) * n + x) * 4;
                    for (int c = 0; c < 4; ++c) {
                        d[c] = avg[c] / static_cast<float>(count);
                    }
                    if (srgb) {
                        k.encodeSrgbRgba(d, 1);
                    }
                }
            }
        }
    }
    return Status::success();
}

Status fixCubemapEdges(Image& cube) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::fixCubemapEdges");
    for (std::uint32_t mip = 0; mip < cube.mipLevels(); ++mip) {
        CYTEXYR_RETURN_IF_ERROR(fixCubemapEdges(cube, mip));
    }
    return Status::success();
}

} // namespace cytexyr
