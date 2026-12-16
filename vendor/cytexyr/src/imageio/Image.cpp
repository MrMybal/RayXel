#include "cytexyr/imageio/Image.h"
#include "detail/Trace.h"

#include "cytexyr/core/Half.h"
#include "detail/ContainerFormats.h"
#include "simd/SimdDispatch.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace cytexyr {

Status validateImageDesc(const ImageDesc& d) {
    if (!isKnownPixelFormat(d.format)) {
        return Status(StatusCode::invalidArgument, "unknown pixel format");
    }
    if (d.width == 0 || d.height == 0 || d.depth == 0 || d.layers == 0 || d.mipLevels == 0) {
        return Status(StatusCode::invalidArgument, "image extents, layers and mips must be >= 1");
    }
    if (d.width > detail::kMaxDimension || d.height > detail::kMaxDimension ||
        d.depth > detail::kMaxDimension || d.layers > detail::kMaxLayers) {
        return Status(StatusCode::invalidArgument, "image too large");
    }
    if (d.mipLevels > fullMipCount(d.width, d.height, d.depth)) {
        return Status(StatusCode::invalidArgument, "too many mip levels for image size");
    }
    switch (d.dimension) {
    case TextureDimension::texture2D:
        if (d.layers != 1 || d.depth != 1) {
            return Status(StatusCode::invalidArgument, "2D image must have 1 layer and depth 1");
        }
        break;
    case TextureDimension::texture2DArray:
        if (d.depth != 1) {
            return Status(StatusCode::invalidArgument, "2D array must have depth 1");
        }
        break;
    case TextureDimension::textureCube:
    case TextureDimension::textureCubeArray:
        if (d.width != d.height || d.depth != 1 || d.layers % 6 != 0 ||
            (d.dimension == TextureDimension::textureCube && d.layers != 6)) {
            return Status(StatusCode::invalidArgument,
                          "cubemaps need square faces, depth 1 and 6 layers per cube");
        }
        break;
    case TextureDimension::texture3D:
        if (d.layers != 1) {
            return Status(StatusCode::invalidArgument, "3D image must have exactly 1 layer");
        }
        if (isCompressedFormat(d.format) && d.depth > 1) {
            return Status(StatusCode::unsupported, "block-compressed 3D images are not supported");
        }
        break;
    default:
        return Status(StatusCode::invalidArgument, "unknown texture dimension");
    }
    return Status::success();
}

Image::Image(const ImageDesc& desc) : m_desc(desc) {
    m_subresources.resize(static_cast<std::size_t>(desc.layers) * desc.mipLevels);
    for (std::uint32_t layer = 0; layer < desc.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < desc.mipLevels; ++mip) {
            const Extent3D e = mipExtent(mip);
            m_subresources[subresourceIndex(layer, mip)].assign(
                static_cast<std::size_t>(surfaceByteSize(desc.format, e.width, e.height, e.depth)),
                std::uint8_t{0});
        }
    }
}

Status Image::create(const ImageDesc& desc, Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::Image::create");
    CYTEXYR_RETURN_IF_ERROR(validateImageDesc(desc));
    out = Image(desc);
    return Status::success();
}

Status Image::setData(std::uint32_t layer, std::uint32_t mip, std::span<const std::uint8_t> bytes) {
    if (layer >= m_desc.layers || mip >= m_desc.mipLevels) {
        return Status(StatusCode::outOfRange, "subresource out of range");
    }
    std::vector<std::uint8_t>& dst = m_subresources[subresourceIndex(layer, mip)];
    if (bytes.size() != dst.size()) {
        return Status(StatusCode::invalidArgument, "subresource size mismatch");
    }
    if (!bytes.empty()) {
        std::memcpy(dst.data(), bytes.data(), bytes.size());
    }
    return Status::success();
}

std::uint64_t Image::byteSize() const noexcept {
    std::uint64_t total = 0;
    for (const auto& s : m_subresources) {
        total += s.size();
    }
    return total;
}

void Image::truncateMips(std::uint32_t mipCount) {
    resizeMips(std::min(mipCount, m_desc.mipLevels));
}

void Image::resizeMips(std::uint32_t mipCount) {
    if (mipCount == 0 || mipCount == m_desc.mipLevels) {
        return;
    }
    std::vector<std::vector<std::uint8_t>> next(static_cast<std::size_t>(m_desc.layers) * mipCount);
    for (std::uint32_t layer = 0; layer < m_desc.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < mipCount; ++mip) {
            auto& dst = next[static_cast<std::size_t>(layer) * mipCount + mip];
            if (mip < m_desc.mipLevels) {
                dst = std::move(m_subresources[subresourceIndex(layer, mip)]);
            } else {
                const Extent3D e = mipExtent(mip);
                dst.assign(static_cast<std::size_t>(
                               surfaceByteSize(m_desc.format, e.width, e.height, e.depth)),
                           std::uint8_t{0});
            }
        }
    }
    m_subresources = std::move(next);
    m_desc.mipLevels = mipCount;
}

namespace {

void decodeTexel(const PixelFormatInfo& info, const std::uint8_t* p, float out[4],
                 ChannelExpand expand) noexcept {
    float c[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    for (std::uint32_t i = 0; i < info.channelCount; ++i) {
        switch (info.channelType) {
        case ChannelType::unorm8:
            c[i] = static_cast<float>(p[i]) / 255.0f;
            break;
        case ChannelType::unorm16: {
            std::uint16_t v = 0;
            std::memcpy(&v, p + 2 * i, 2);
            c[i] = static_cast<float>(v) / 65535.0f;
            break;
        }
        case ChannelType::float16: {
            std::uint16_t v = 0;
            std::memcpy(&v, p + 2 * i, 2);
            c[i] = halfToFloat(v);
            break;
        }
        case ChannelType::float32:
            std::memcpy(&c[i], p + 4 * i, 4);
            break;
        default:
            break;
        }
    }
    if (info.bgrOrder) {
        std::swap(c[0], c[2]);
    }
    if (info.channelCount == 1) {
        if (expand == ChannelExpand::replicate) {
            c[1] = c[0];
            c[2] = c[0];
        }
    } else if (info.channelCount == 2 && expand == ChannelExpand::replicate) {
        c[3] = c[1];
        c[1] = c[0];
        c[2] = c[0];
    }
    std::memcpy(out, c, sizeof(c));
}

std::uint32_t quantize(float v, float scale) noexcept {
    float x = v > 0.0f ? v : 0.0f;
    x = x < 1.0f ? x : 1.0f;
    return static_cast<std::uint32_t>(x * scale + 0.5f);
}

void encodeTexel(const PixelFormatInfo& info, const float in[4], std::uint8_t* p) noexcept {
    float c[4] = {in[0], in[1], in[2], in[3]};
    if (info.bgrOrder) {
        std::swap(c[0], c[2]);
    }
    for (std::uint32_t i = 0; i < info.channelCount; ++i) {
        switch (info.channelType) {
        case ChannelType::unorm8:
            p[i] = static_cast<std::uint8_t>(quantize(c[i], 255.0f));
            break;
        case ChannelType::unorm16: {
            const auto v = static_cast<std::uint16_t>(quantize(c[i], 65535.0f));
            std::memcpy(p + 2 * i, &v, 2);
            break;
        }
        case ChannelType::float16: {
            const std::uint16_t v = floatToHalf(c[i]);
            std::memcpy(p + 2 * i, &v, 2);
            break;
        }
        case ChannelType::float32:
            std::memcpy(p + 4 * i, &c[i], 4);
            break;
        default:
            break;
        }
    }
}

} // namespace

Status convertImageFormat(const Image& src, PixelFormat dstFormat, Image& out,
                          ChannelExpand expand) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::convertImageFormat");
    const PixelFormatInfo& si = pixelFormatInfo(src.format());
    const PixelFormatInfo& di = pixelFormatInfo(dstFormat);
    if (si.compressed || di.compressed || !isKnownPixelFormat(dstFormat) ||
        !isKnownPixelFormat(src.format())) {
        return Status(StatusCode::unsupported,
                      "convertImageFormat only handles uncompressed formats");
    }
    ImageDesc desc = src.desc();
    desc.format = dstFormat;
    Image result(desc);
    const simd::KernelTable& k = simd::kernels();
    for (std::uint32_t layer = 0; layer < desc.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < desc.mipLevels; ++mip) {
            const auto in = src.data(layer, mip);
            auto dst = result.data(layer, mip);
            const std::size_t texels = in.size() / si.bytesPerBlock;
            if (src.format() == dstFormat) {
                std::memcpy(dst.data(), in.data(), in.size());
            } else if ((src.format() == PixelFormat::rgba8Unorm ||
                        src.format() == PixelFormat::rgba8Srgb) &&
                       dstFormat == PixelFormat::rgba32Float) {
                k.unpackUnorm8(in.data(), reinterpret_cast<float*>(dst.data()), texels * 4);
            } else if (src.format() == PixelFormat::rgba32Float &&
                       (dstFormat == PixelFormat::rgba8Unorm || dstFormat == PixelFormat::rgba8Srgb)) {
                k.packUnorm8(reinterpret_cast<const float*>(in.data()), dst.data(), texels * 4);
            } else {
                float t[4];
                for (std::size_t i = 0; i < texels; ++i) {
                    decodeTexel(si, in.data() + i * si.bytesPerBlock, t, expand);
                    encodeTexel(di, t, dst.data() + i * di.bytesPerBlock);
                }
            }
        }
    }
    out = std::move(result);
    return Status::success();
}

Status toRgba32f(const Image& src, Image& out, ChannelExpand expand) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::toRgba32f");
    return convertImageFormat(src, PixelFormat::rgba32Float, out, expand);
}

} // namespace cytexyr
