#include "cytexyr/process/ChannelPacker.h"
#include "detail/Trace.h"

#include <array>
#include <string>

namespace cytexyr {

Status packChannels(const ChannelPackDesc& desc, Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::packChannels");
    const std::array<const ChannelSource*, 4> sources = {&desc.r, &desc.g, &desc.b, &desc.a};
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    for (const ChannelSource* s : sources) {
        if (s->image == nullptr) {
            continue;
        }
        if (s->image->empty() || s->channel > 3) {
            return Status(StatusCode::invalidArgument, "invalid channel source");
        }
        if (width == 0) {
            width = s->image->width();
            height = s->image->height();
        } else if (s->image->width() != width || s->image->height() != height) {
            return Status(StatusCode::invalidArgument, "channel pack sources must have the same size");
        }
    }
    if (width == 0) {
        return Status(StatusCode::invalidArgument, "channel pack needs at least one source image");
    }
    // Convert each distinct source once.
    std::array<Image, 4> converted;
    std::array<const float*, 4> planes{};
    for (std::size_t c = 0; c < 4; ++c) {
        const ChannelSource* s = sources[c];
        if (s->image == nullptr) {
            continue;
        }
        std::size_t reuse = c;
        for (std::size_t p = 0; p < c; ++p) {
            if (sources[p]->image == s->image) {
                reuse = p;
                break;
            }
        }
        if (reuse != c) {
            planes[c] = planes[reuse];
            continue;
        }
        if (s->image->format() == PixelFormat::rgba32Float) {
            planes[c] = s->image->pixelsF();
        } else {
            CYTEXYR_RETURN_IF_ERROR(toRgba32f(*s->image, converted[c]));
            planes[c] = converted[c].pixelsF();
        }
    }
    ImageDesc d;
    d.format = PixelFormat::rgba32Float;
    d.width = width;
    d.height = height;
    d.colorSpace = desc.colorSpace;
    d.usage = desc.usage;
    Image result(d);
    float* dst = result.pixelsF();
    const std::size_t texels = static_cast<std::size_t>(width) * height;
    for (std::size_t c = 0; c < 4; ++c) {
        const ChannelSource* s = sources[c];
        for (std::size_t i = 0; i < texels; ++i) {
            float v = s->image != nullptr ? planes[c][4 * i + s->channel] : s->constant;
            dst[4 * i + c] = s->invert ? 1.0f - v : v;
        }
    }
    out = std::move(result);
    return Status::success();
}

Status packOrm(const Image* ambientOcclusion, const Image* roughness, const Image* metallic,
               Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::packOrm");
    ChannelPackDesc d;
    d.r = ChannelSource{ambientOcclusion, 0, 1.0f, false};
    d.g = ChannelSource{roughness, 0, 1.0f, false};
    d.b = ChannelSource{metallic, 0, 0.0f, false};
    d.a = ChannelSource{nullptr, 0, 1.0f, false};
    d.colorSpace = ColorSpace::data;
    d.usage = TextureUsage::ormMetallicRoughness;
    return packChannels(d, out);
}

namespace {

Status requireRgba32f(const Image& image) {
    if (image.format() != PixelFormat::rgba32Float) {
        return Status(StatusCode::invalidArgument, "operation requires an rgba32Float image");
    }
    return Status::success();
}

template <class Fn>
void forEachPixel(Image& image, Fn&& fn) {
    for (std::uint32_t layer = 0; layer < image.layers(); ++layer) {
        for (std::uint32_t mip = 0; mip < image.mipLevels(); ++mip) {
            float* p = image.pixelsF(layer, mip);
            const std::size_t n = image.data(layer, mip).size() / 16;
            for (std::size_t i = 0; i < n; ++i) {
                fn(p + 4 * i);
            }
        }
    }
}

} // namespace

Status swizzleChannels(Image& image, Swizzle r, Swizzle g, Swizzle b, Swizzle a) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::swizzleChannels");
    CYTEXYR_RETURN_IF_ERROR(requireRgba32f(image));
    const Swizzle map[4] = {r, g, b, a};
    forEachPixel(image, [&](float* p) {
        const float in[6] = {p[0], p[1], p[2], p[3], 0.0f, 1.0f};
        for (int c = 0; c < 4; ++c) {
            p[c] = in[static_cast<int>(map[c])];
        }
    });
    return Status::success();
}

Status premultiplyAlpha(Image& image) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::premultiplyAlpha");
    CYTEXYR_RETURN_IF_ERROR(requireRgba32f(image));
    forEachPixel(image, [](float* p) {
        p[0] *= p[3];
        p[1] *= p[3];
        p[2] *= p[3];
    });
    return Status::success();
}

Status unpremultiplyAlpha(Image& image) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::unpremultiplyAlpha");
    CYTEXYR_RETURN_IF_ERROR(requireRgba32f(image));
    forEachPixel(image, [](float* p) {
        if (p[3] > 0.0f) {
            p[0] /= p[3];
            p[1] /= p[3];
            p[2] /= p[3];
        }
    });
    return Status::success();
}

} // namespace cytexyr
