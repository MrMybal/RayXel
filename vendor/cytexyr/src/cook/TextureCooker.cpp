#include "cytexyr/cook/TextureCooker.h"
#include "detail/Trace.h"

#include "cytexyr/cook/SvtBaker.h"

#include "cytexyr/imageio/ImageCodec.h"
#include "cytexyr/process/ColorSpace.h"

#include <algorithm>
#include <cstring>

namespace cytexyr {

PixelFormat selectTextureFormat(TextureUsage usage, TargetPlatform platform, bool astcAvailable) noexcept {
    if (platform == TargetPlatform::pc) {
        switch (usage) {
        case TextureUsage::albedo:
        case TextureUsage::ui:
            return PixelFormat::bc7Srgb;
        case TextureUsage::normalMap:
            return PixelFormat::bc5Unorm;
        case TextureUsage::hdrEnvironment:
            return PixelFormat::bc6hUfloat;
        case TextureUsage::mask:
        case TextureUsage::roughness:
            return PixelFormat::bc4Unorm;
        case TextureUsage::lut3D:
            return PixelFormat::rgba16Float;
        case TextureUsage::ormMetallicRoughness:
        case TextureUsage::generic:
        default:
            return PixelFormat::bc7Unorm;
        }
    }
    switch (usage) {
    case TextureUsage::albedo:
    case TextureUsage::ui:
        return astcAvailable ? PixelFormat::astc4x4Srgb : PixelFormat::rgba8Srgb;
    case TextureUsage::normalMap:
        return astcAvailable ? PixelFormat::astc4x4Unorm : PixelFormat::rg8Unorm;
    case TextureUsage::hdrEnvironment:
        return astcAvailable ? PixelFormat::astc4x4Float : PixelFormat::rgba16Float;
    case TextureUsage::mask:
    case TextureUsage::roughness:
        return astcAvailable ? PixelFormat::astc4x4Unorm : PixelFormat::r8Unorm;
    case TextureUsage::lut3D:
        return PixelFormat::rgba16Float;
    default:
        return astcAvailable ? PixelFormat::astc4x4Unorm : PixelFormat::rgba8Unorm;
    }
}

namespace {

bool isDataUsage(TextureUsage u) noexcept {
    switch (u) {
    case TextureUsage::normalMap:
    case TextureUsage::ormMetallicRoughness:
    case TextureUsage::mask:
    case TextureUsage::roughness:
    case TextureUsage::generic:
    case TextureUsage::lut3D:
        return true;
    default:
        return false;
    }
}

/// Output color space for color usages when not overridden.
ColorSpace defaultOutputColorSpace(TextureUsage usage, ColorSpace source, PixelFormat format) noexcept {
    if (usage == TextureUsage::hdrEnvironment || pixelFormatInfo(format).floatingPoint) {
        return linearColorSpaceOf(source == ColorSpace::data ? ColorSpace::linear : source);
    }
    // 8-bit / BCn / ASTC LDR color: perceptual sRGB-style encoding.
    return colorPrimariesOf(source) == ColorPrimaries::displayP3 ? ColorSpace::displayP3 : ColorSpace::srgb;
}

} // namespace

Status cookTexture(const Image& source, const TexCookSettings& settings, CookedTexture& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::cookTexture");
    if (source.empty()) {
        return Status(StatusCode::invalidArgument, "empty source image");
    }
    CYTEXYR_TRACE_VALUE(inputTexels, static_cast<std::uint64_t>(source.width()) *
        source.height() * source.depth() * source.layers());
    const TextureUsage usage = source.usage();
    PixelFormat format = settings.format != PixelFormat::unknown ? settings.format
                                                                 : selectTextureFormat(usage, settings.platform);
    if (isCompressedFormat(format) && !canEncodeFormat(format)) {
        return Status(StatusCode::unsupported, std::string("cannot encode ") + pixelFormatName(format) +
                                                   " (enable CYTEXYR_ENABLE_ASTC for ASTC)");
    }

    // 1. Working copy in rgba32f (block-compressed sources are decoded first).
    Image work;
    if (isCompressedFormat(source.format())) {
        CYTEXYR_RETURN_IF_ERROR(decodeImage(source, work));
    } else {
        const bool color = !isDataUsage(usage);
        CYTEXYR_RETURN_IF_ERROR(toRgba32f(source, work, color ? ChannelExpand::replicate : ChannelExpand::gpu));
    }
    const bool dataUsage = isDataUsage(usage) || source.colorSpace() == ColorSpace::data;
    if (isDataUsage(usage)) {
        work.setColorSpace(ColorSpace::data); // normals / masks / ORM are never color-managed
    }
    ColorSpace outputCs = ColorSpace::data;
    if (settings.overrideColorSpace) {
        outputCs = settings.colorSpace;
    } else if (!dataUsage) {
        outputCs = defaultOutputColorSpace(usage, work.colorSpace(), format);
    }
    // 2. Strict linear working space (filtering always happens in linear light).
    if (!dataUsage) {
        CYTEXYR_RETURN_IF_ERROR(convertColorSpace(work, linearColorSpaceOf(outputCs), CpuBackend::automatic));
    }

    // 3. Optional downscale of mip 0.
    if (settings.maxDimension > 0 && std::max(work.width(), work.height()) > settings.maxDimension &&
        work.dimension() != TextureDimension::texture3D) {
        const float s = static_cast<float>(settings.maxDimension) / static_cast<float>(std::max(work.width(), work.height()));
        const std::uint32_t nw = std::max(1u, static_cast<std::uint32_t>(static_cast<float>(work.width()) * s));
        const std::uint32_t nh = std::max(1u, static_cast<std::uint32_t>(static_cast<float>(work.height()) * s));
        ImageDesc d = work.desc();
        d.width = nw;
        d.height = work.dimension() == TextureDimension::textureCube ||
                           work.dimension() == TextureDimension::textureCubeArray
                       ? nw
                       : nh;
        d.mipLevels = 1;
        Image resized;
        CYTEXYR_RETURN_IF_ERROR(Image::create(d, resized));
        for (std::uint32_t layer = 0; layer < work.layers(); ++layer) {
            ImageDesc ld = work.desc();
            ld.dimension = TextureDimension::texture2D;
            ld.layers = 1;
            ld.mipLevels = 1;
            Image one(ld);
            std::memcpy(one.pixelsF(), work.pixelsF(layer, 0), work.data(layer, 0).size());
            Image r;
            CYTEXYR_RETURN_IF_ERROR(resizeImage(one, d.width, d.height, MipFilter::kaiser, settings.mips.wrap, r));
            std::memcpy(resized.pixelsF(layer, 0), r.pixelsF(), r.data().size());
        }
        work = std::move(resized);
    }

    // 4. Mips in linear light.
    if (settings.generateMips) {
        MipSettings ms = settings.mips;
        ms.normalMap = ms.normalMap || usage == TextureUsage::normalMap;
        if (ms.jobs == nullptr) {
            ms.jobs = settings.jobs;
        }
        CYTEXYR_RETURN_IF_ERROR(generateMipmaps(work, ms));
    }

    // 5. Output transfer + matching sRGB / UNORM format variant.
    if (!dataUsage) {
        CYTEXYR_RETURN_IF_ERROR(convertColorSpace(work, outputCs));
    } else if (settings.overrideColorSpace) {
        work.setColorSpace(outputCs);
    }
    format = transferFunctionOf(outputCs) == TransferFunction::srgb && outputCs != ColorSpace::data
                 ? toSrgbFormat(format)
                 : toLinearFormat(format);

    // 6. Block encode.
    BlockEncodeSettings bs;
    bs.quality = settings.quality;
    bs.jobs = settings.jobs;
    CookedTexture cooked;
    CYTEXYR_RETURN_IF_ERROR(encodeImage(work, format, bs, cooked.image));
    cooked.image.setColorSpace(work.colorSpace());
    cooked.image.setUsage(usage);

    // 7. Optional SVT tiles.
    if (settings.svtTileSize != 0) {
        SvtBakeSettings sv;
        sv.tileSize = settings.svtTileSize;
        sv.border = settings.svtBorder;
        sv.wrapBorders = settings.mips.wrap == MipWrap::wrap;
        sv.encode = bs;
        CYTEXYR_RETURN_IF_ERROR(bakeSvtTiles(work, format, sv, cooked.svt));
    }
    out = std::move(cooked);
    return Status::success();
}

Status writeCookedCytex(const CookedTexture& cooked, const TexCookSettings& settings, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::writeCookedCytex");
    CytexWriteOptions wo;
    wo.mipTailMaxDimension = settings.mipTailMaxDimension;
    wo.compressor = settings.compressor;
    wo.jobs = settings.jobs;
    return writeCytex(cooked.image, wo, out, cooked.svt.tileSize != 0 ? &cooked.svt : nullptr);
}

Status cookToCytex(const Image& source, const TexCookSettings& settings, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::cookToCytex");
    CookedTexture cooked;
    CYTEXYR_RETURN_IF_ERROR(cookTexture(source, settings, cooked));
    return writeCookedCytex(cooked, settings, out);
}

Status cookToKtx2(const Image& source, const TexCookSettings& settings, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::cookToKtx2");
    TexCookSettings s = settings;
    s.svtTileSize = 0;
    CookedTexture cooked;
    CYTEXYR_RETURN_IF_ERROR(cookTexture(source, s, cooked));
    return saveImageToMemory(cooked.image, ImageFileFormat::ktx2, out);
}

} // namespace cytexyr
