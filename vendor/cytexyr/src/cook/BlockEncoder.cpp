#include "cytexyr/cook/BlockEncoder.h"
#include "detail/Trace.h"

#include "cytexyr/core/Half.h"
#include "simd/SimdDispatch.h"

#include "bc7enc.h"
#include "bcdec.h"
#include "rgbcx.h"

#if defined(CYTEXYR_HAS_ASTC) && CYTEXYR_HAS_ASTC
#include "astcenc.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>

namespace cytexyr {

namespace {

void initEncoders() {
    static std::once_flag once;
    std::call_once(once, [] {
        rgbcx::init(rgbcx::bc1_approx_mode::cBC1Ideal);
        bc7enc_compress_block_init();
    });
}

/// Gathers a 4x4 block with edge replication from a u8 RGBA surface.
void gatherBlockU8(const std::uint8_t* src, std::uint32_t w, std::uint32_t h, std::uint32_t bx,
                   std::uint32_t by, std::uint8_t out[64]) noexcept {
    for (std::uint32_t j = 0; j < 4; ++j) {
        const std::uint32_t y = std::min(by * 4 + j, h - 1);
        for (std::uint32_t i = 0; i < 4; ++i) {
            const std::uint32_t x = std::min(bx * 4 + i, w - 1);
            std::memcpy(out + (j * 4 + i) * 4, src + (static_cast<std::size_t>(y) * w + x) * 4, 4);
        }
    }
}

void gatherBlockRgbF(const float* src, std::uint32_t w, std::uint32_t h, std::uint32_t bx,
                     std::uint32_t by, float out[48]) noexcept {
    for (std::uint32_t j = 0; j < 4; ++j) {
        const std::uint32_t y = std::min(by * 4 + j, h - 1);
        for (std::uint32_t i = 0; i < 4; ++i) {
            const std::uint32_t x = std::min(bx * 4 + i, w - 1);
            const float* p = src + (static_cast<std::size_t>(y) * w + x) * 4;
            out[(j * 4 + i) * 3 + 0] = p[0];
            out[(j * 4 + i) * 3 + 1] = p[1];
            out[(j * 4 + i) * 3 + 2] = p[2];
        }
    }
}

bool resolvePerceptual(const BlockEncodeSettings& s, PixelFormat f) noexcept {
    return s.perceptualAuto ? isSrgbFormat(f) : s.perceptual;
}

#if defined(CYTEXYR_HAS_ASTC) && CYTEXYR_HAS_ASTC
float astcEffort(EncodeQuality q) noexcept {
    switch (q) {
    case EncodeQuality::fast:
        return ASTCENC_PRE_FAST;
    case EncodeQuality::high:
        return ASTCENC_PRE_THOROUGH;
    default:
        return ASTCENC_PRE_MEDIUM;
    }
}

Status astcStatus(astcenc_error e, const char* what) {
    if (e == ASTCENC_SUCCESS) {
        return Status::success();
    }
    return Status(StatusCode::internalError, std::string(what) + ": " + astcenc_get_error_string(e));
}

astcenc_profile astcProfile(PixelFormat f) noexcept {
    const PixelFormatInfo& info = pixelFormatInfo(f);
    if (info.floatingPoint) {
        return ASTCENC_PRF_HDR_RGB_LDR_A;
    }
    return info.srgb ? ASTCENC_PRF_LDR_SRGB : ASTCENC_PRF_LDR;
}

Status encodeAstc(const float* rgba, std::uint32_t w, std::uint32_t h, PixelFormat f,
                  const BlockEncodeSettings& s, std::vector<std::uint8_t>& out) {
    const PixelFormatInfo& info = pixelFormatInfo(f);
    astcenc_config config{};
    unsigned int flags = 0;
    if (resolvePerceptual(s, f)) {
        flags |= ASTCENC_FLG_USE_PERCEPTUAL;
    }
    CYTEXYR_RETURN_IF_ERROR(astcStatus(astcenc_config_init(astcProfile(f), info.blockWidth, info.blockHeight, 1,
                                                           astcEffort(s.quality), flags, &config),
                                       "astcenc_config_init"));
    IJobSystem& js = s.jobs != nullptr ? *s.jobs : serialJobSystem();
    const unsigned int threads = std::max(1u, js.concurrency());
    astcenc_context* ctx = nullptr;
    CYTEXYR_RETURN_IF_ERROR(astcStatus(astcenc_context_alloc(&config, threads, &ctx), "astcenc_context_alloc"));
    astcenc_image img{};
    img.dim_x = w;
    img.dim_y = h;
    img.dim_z = 1;
    img.data_type = ASTCENC_TYPE_F32;
    void* slices[1] = {const_cast<float*>(rgba)};
    img.data = slices;
    const astcenc_swizzle swz{ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B, ASTCENC_SWZ_A};
    out.assign(static_cast<std::size_t>(surfaceByteSize(f, w, h)), 0);
    std::vector<astcenc_error> errors(threads, ASTCENC_SUCCESS);
    js.parallelFor(threads, [&](std::uint32_t t) {
        errors[t] = astcenc_compress_image(ctx, &img, &swz, out.data(), out.size(), t);
    });
    astcenc_context_free(ctx);
    for (astcenc_error e : errors) {
        CYTEXYR_RETURN_IF_ERROR(astcStatus(e, "astcenc_compress_image"));
    }
    return Status::success();
}

Status decodeAstc(const std::uint8_t* blocks, std::size_t bytes, std::uint32_t w, std::uint32_t h,
                  PixelFormat f, std::vector<float>& rgba) {
    const PixelFormatInfo& info = pixelFormatInfo(f);
    astcenc_config config{};
    CYTEXYR_RETURN_IF_ERROR(astcStatus(astcenc_config_init(astcProfile(f), info.blockWidth, info.blockHeight, 1,
                                                           ASTCENC_PRE_FASTEST, ASTCENC_FLG_DECOMPRESS_ONLY, &config),
                                       "astcenc_config_init"));
    astcenc_context* ctx = nullptr;
    CYTEXYR_RETURN_IF_ERROR(astcStatus(astcenc_context_alloc(&config, 1, &ctx), "astcenc_context_alloc"));
    rgba.assign(static_cast<std::size_t>(w) * h * 4, 0.0f);
    astcenc_image img{};
    img.dim_x = w;
    img.dim_y = h;
    img.dim_z = 1;
    img.data_type = ASTCENC_TYPE_F32;
    void* slices[1] = {rgba.data()};
    img.data = slices;
    const astcenc_swizzle swz{ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B, ASTCENC_SWZ_A};
    const astcenc_error e = astcenc_decompress_image(ctx, blocks, bytes, &img, &swz, 0);
    astcenc_context_free(ctx);
    return astcStatus(e, "astcenc_decompress_image");
}
#endif

} // namespace

bool isAstcEncoderAvailable() noexcept {
#if defined(CYTEXYR_HAS_ASTC) && CYTEXYR_HAS_ASTC
    return true;
#else
    return false;
#endif
}

bool canEncodeFormat(PixelFormat format) noexcept {
    const PixelFormatInfo& info = pixelFormatInfo(format);
    switch (info.family) {
    case BlockFamily::bc1:
    case BlockFamily::bc3:
    case BlockFamily::bc6h:
    case BlockFamily::bc7:
        return true;
    case BlockFamily::bc4:
    case BlockFamily::bc5:
        return !info.signedValues;
    case BlockFamily::astc:
        return isAstcEncoderAvailable();
    default:
        return false;
    }
}

Status encodeSurface(const float* rgba, std::uint32_t width, std::uint32_t height, PixelFormat format,
                     const BlockEncodeSettings& settings, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::encodeSurface");
    if (rgba == nullptr || width == 0 || height == 0) {
        return Status(StatusCode::invalidArgument, "empty surface");
    }
    if (!canEncodeFormat(format)) {
        return Status(StatusCode::unsupported,
                      std::string("no encoder for ") + pixelFormatName(format) + " in this build");
    }
    const PixelFormatInfo& info = pixelFormatInfo(format);
#if defined(CYTEXYR_HAS_ASTC) && CYTEXYR_HAS_ASTC
    if (info.family == BlockFamily::astc) {
        return encodeAstc(rgba, width, height, format, settings, out);
    }
#endif
    initEncoders();
    const std::uint32_t bw = blockCount(width, 4);
    const std::uint32_t bh = blockCount(height, 4);
    out.assign(static_cast<std::size_t>(bw) * bh * info.bytesPerBlock, 0);
    const std::size_t texels = static_cast<std::size_t>(width) * height;
    std::vector<std::uint8_t> u8;
    if (info.family != BlockFamily::bc6h) {
        u8.resize(texels * 4);
        simd::kernels().packUnorm8(rgba, u8.data(), texels * 4);
    }
    bc7enc_compress_block_params bc7{};
    if (info.family == BlockFamily::bc7) {
        bc7enc_compress_block_params_init(&bc7);
        if (resolvePerceptual(settings, format)) {
            bc7enc_compress_block_params_init_perceptual_weights(&bc7);
        } else {
            bc7enc_compress_block_params_init_linear_weights(&bc7);
        }
        bc7.m_uber_level = settings.quality == EncodeQuality::fast ? 0u : (settings.quality == EncodeQuality::normal ? 1u : 4u);
        bc7.m_max_partitions = settings.quality == EncodeQuality::fast ? 16u : 64u;
    }
    const std::uint32_t rgbcxLevel =
        settings.quality == EncodeQuality::fast ? 4u : (settings.quality == EncodeQuality::normal ? 10u : 18u);
    const bool hq = settings.quality != EncodeQuality::fast;
    parallelForRange(settings.jobs, bh, 1, [&](std::uint32_t rowBegin, std::uint32_t rowEnd) {
        std::uint8_t px[64];
        float rgbF[48];
        for (std::uint32_t by = rowBegin; by < rowEnd; ++by) {
            for (std::uint32_t bx = 0; bx < bw; ++bx) {
                std::uint8_t* dst = out.data() + (static_cast<std::size_t>(by) * bw + bx) * info.bytesPerBlock;
                switch (info.family) {
                case BlockFamily::bc1:
                    gatherBlockU8(u8.data(), width, height, bx, by, px);
                    rgbcx::encode_bc1(rgbcxLevel, dst, px, true, false);
                    break;
                case BlockFamily::bc3:
                    gatherBlockU8(u8.data(), width, height, bx, by, px);
                    if (hq) {
                        rgbcx::encode_bc3_hq(rgbcxLevel, dst, px);
                    } else {
                        rgbcx::encode_bc3(rgbcxLevel, dst, px);
                    }
                    break;
                case BlockFamily::bc4:
                    gatherBlockU8(u8.data(), width, height, bx, by, px);
                    if (hq) {
                        rgbcx::encode_bc4_hq(dst, px, 4);
                    } else {
                        rgbcx::encode_bc4(dst, px, 4);
                    }
                    break;
                case BlockFamily::bc5:
                    gatherBlockU8(u8.data(), width, height, bx, by, px);
                    if (hq) {
                        rgbcx::encode_bc5_hq(dst, px, 0, 1, 4);
                    } else {
                        rgbcx::encode_bc5(dst, px, 0, 1, 4);
                    }
                    break;
                case BlockFamily::bc7:
                    gatherBlockU8(u8.data(), width, height, bx, by, px);
                    bc7enc_compress_block(dst, px, &bc7);
                    break;
                case BlockFamily::bc6h:
                    gatherBlockRgbF(rgba, width, height, bx, by, rgbF);
                    encodeBc6hBlock(rgbF, info.signedValues, settings.quality, dst);
                    break;
                default:
                    break;
                }
            }
        }
    });
    return Status::success();
}

Status decodeSurface(const std::uint8_t* blocks, std::size_t blockBytes, std::uint32_t width,
                     std::uint32_t height, PixelFormat format, std::vector<float>& rgbaOut) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::decodeSurface");
    const PixelFormatInfo& info = pixelFormatInfo(format);
    if (!info.compressed) {
        return Status(StatusCode::invalidArgument, "decodeSurface expects a block format");
    }
    if (blockBytes < surfaceByteSize(format, width, height)) {
        return Status(StatusCode::invalidArgument, "block data too small for surface");
    }
#if defined(CYTEXYR_HAS_ASTC) && CYTEXYR_HAS_ASTC
    if (info.family == BlockFamily::astc) {
        return decodeAstc(blocks, blockBytes, width, height, format, rgbaOut);
    }
#endif
    if (info.family == BlockFamily::astc) {
        return Status(StatusCode::unsupported, "ASTC decoding requires CYTEXYR_ENABLE_ASTC");
    }
    if ((info.family == BlockFamily::bc4 || info.family == BlockFamily::bc5) && info.signedValues) {
        return Status(StatusCode::unsupported, "signed BC4/BC5 decoding is not supported");
    }
    const std::uint32_t bw = blockCount(width, 4);
    const std::uint32_t bh = blockCount(height, 4);
    rgbaOut.assign(static_cast<std::size_t>(width) * height * 4, 0.0f);
    for (std::uint32_t by = 0; by < bh; ++by) {
        for (std::uint32_t bx = 0; bx < bw; ++bx) {
            const std::uint8_t* block = blocks + (static_cast<std::size_t>(by) * bw + bx) * info.bytesPerBlock;
            float texel[16][4];
            std::uint8_t u8[64];
            float f3[48];
            switch (info.family) {
            case BlockFamily::bc1:
            case BlockFamily::bc3:
            case BlockFamily::bc7:
                if (info.family == BlockFamily::bc1) {
                    bcdec_bc1(block, u8, 16);
                } else if (info.family == BlockFamily::bc3) {
                    bcdec_bc3(block, u8, 16);
                } else {
                    bcdec_bc7(block, u8, 16);
                }
                for (int i = 0; i < 16; ++i) {
                    for (int c = 0; c < 4; ++c) {
                        texel[i][c] = static_cast<float>(u8[i * 4 + c]) / 255.0f;
                    }
                }
                break;
            case BlockFamily::bc4:
                bcdec_bc4(block, u8, 4);
                for (int i = 0; i < 16; ++i) {
                    texel[i][0] = static_cast<float>(u8[i]) / 255.0f;
                    texel[i][1] = 0.0f;
                    texel[i][2] = 0.0f;
                    texel[i][3] = 1.0f;
                }
                break;
            case BlockFamily::bc5:
                bcdec_bc5(block, u8, 8);
                for (int i = 0; i < 16; ++i) {
                    texel[i][0] = static_cast<float>(u8[i * 2 + 0]) / 255.0f;
                    texel[i][1] = static_cast<float>(u8[i * 2 + 1]) / 255.0f;
                    texel[i][2] = 0.0f;
                    texel[i][3] = 1.0f;
                }
                break;
            case BlockFamily::bc6h:
                bcdec_bc6h_float(block, f3, 12, info.signedValues ? 1 : 0);
                for (int i = 0; i < 16; ++i) {
                    texel[i][0] = f3[i * 3 + 0];
                    texel[i][1] = f3[i * 3 + 1];
                    texel[i][2] = f3[i * 3 + 2];
                    texel[i][3] = 1.0f;
                }
                break;
            default:
                return Status(StatusCode::unsupported, "unsupported block format");
            }
            for (std::uint32_t j = 0; j < 4; ++j) {
                const std::uint32_t y = by * 4 + j;
                if (y >= height) {
                    break;
                }
                for (std::uint32_t i = 0; i < 4; ++i) {
                    const std::uint32_t x = bx * 4 + i;
                    if (x >= width) {
                        break;
                    }
                    std::memcpy(rgbaOut.data() + (static_cast<std::size_t>(y) * width + x) * 4, texel[j * 4 + i], 16);
                }
            }
        }
    }
    return Status::success();
}

Status encodeImage(const Image& source, PixelFormat format, const BlockEncodeSettings& settings, Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::encodeImage");
    if (source.format() != PixelFormat::rgba32Float) {
        return Status(StatusCode::invalidArgument, "encodeImage expects an rgba32Float source");
    }
    ImageDesc d = source.desc();
    d.format = format;
    Image result;
    CYTEXYR_RETURN_IF_ERROR(Image::create(d, result));
    std::vector<std::uint8_t> blocks;
    for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < d.mipLevels; ++mip) {
            const Extent3D e = source.mipExtent(mip);
            if (isCompressedFormat(format)) {
                CYTEXYR_RETURN_IF_ERROR(encodeSurface(source.pixelsF(layer, mip), e.width, e.height, format, settings, blocks));
                CYTEXYR_RETURN_IF_ERROR(result.setData(layer, mip, blocks));
            }
        }
    }
    if (!isCompressedFormat(format)) {
        return convertImageFormat(source, format, out);
    }
    out = std::move(result);
    return Status::success();
}

Status decodeImage(const Image& source, Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::decodeImage");
    if (!isCompressedFormat(source.format())) {
        return toRgba32f(source, out);
    }
    ImageDesc d = source.desc();
    d.format = PixelFormat::rgba32Float;
    Image result;
    CYTEXYR_RETURN_IF_ERROR(Image::create(d, result));
    std::vector<float> rgba;
    for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < d.mipLevels; ++mip) {
            const Extent3D e = source.mipExtent(mip);
            const auto blocks = source.data(layer, mip);
            CYTEXYR_RETURN_IF_ERROR(decodeSurface(blocks.data(), blocks.size(), e.width, e.height, source.format(), rgba));
            std::memcpy(result.pixelsF(layer, mip), rgba.data(), rgba.size() * sizeof(float));
        }
    }
    out = std::move(result);
    return Status::success();
}

ErrorMetrics computeErrorMetrics(const Image& reference, const Image& test, std::uint32_t channelMask, double peak) {
    ErrorMetrics m;
    if (reference.format() != PixelFormat::rgba32Float || test.format() != PixelFormat::rgba32Float ||
        reference.width() != test.width() || reference.height() != test.height()) {
        m.psnr = 0.0;
        m.mse = m.rmse = m.maxAbs = 1e30;
        return m;
    }
    const float* a = reference.pixelsF();
    const float* b = test.pixelsF();
    const std::size_t texels = static_cast<std::size_t>(reference.width()) * reference.height();
    double se = 0.0;
    for (std::size_t i = 0; i < texels; ++i) {
        for (std::uint32_t c = 0; c < 4; ++c) {
            if ((channelMask & (1u << c)) == 0u) {
                continue;
            }
            const double d = static_cast<double>(a[4 * i + c]) - static_cast<double>(b[4 * i + c]);
            se += d * d;
            m.maxAbs = std::max(m.maxAbs, std::fabs(d));
            ++m.samples;
        }
    }
    m.mse = m.samples > 0 ? se / static_cast<double>(m.samples) : 0.0;
    m.rmse = std::sqrt(m.mse);
    m.psnr = m.mse <= 0.0 ? 99.0 : 10.0 * std::log10(peak * peak / m.mse);
    return m;
}

} // namespace cytexyr
