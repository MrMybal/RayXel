#include "cytexyr/cook/TextureCooker.h"
#include "detail/FiniteValues.h"
#include "detail/SvtTiles.h"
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

/// encodeImage() for a chain whose large mips are already encoded as SVT tiles: their blocks are
/// copied from the tiles (blocks are independent, the result is the same) and only the others are
/// encoded.
Status encodeAroundTiles(const Image& chain, PixelFormat format, const BlockEncodeSettings& settings,
                         const CytexSvtPayload& svt, bool wrappedBorders, Image& out) {
    const PixelFormatInfo& info = pixelFormatInfo(format);
    ImageDesc d = chain.desc();
    d.format = format;
    Image result;
    CYTEXYR_RETURN_IF_ERROR(Image::create(d, result));
    const auto fromTiles = [&](std::uint32_t mip) {
        const Extent3D e = chain.mipExtent(mip);
        // A tile completes the last blocks of a mip with its border. Clamped, that is what
        // encodeSurface() does too; wrapped, those blocks would differ.
        const bool wholeBlocks = e.width % info.blockWidth == 0 && e.height % info.blockHeight == 0;
        return mip < svt.tiledMipCount && (wholeBlocks || !wrappedBorders);
    };
    std::vector<std::uint8_t> blocks;
    for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < d.mipLevels; ++mip) {
            if (!fromTiles(mip)) {
                const Extent3D e = chain.mipExtent(mip);
                CYTEXYR_RETURN_IF_ERROR(encodeSurface(chain.pixelsF(layer, mip), e.width, e.height, format, settings, blocks));
                CYTEXYR_RETURN_IF_ERROR(result.setData(layer, mip, blocks));
            }
        }
    }
    for (const CytexSvtTileData& tile : svt.tiles) {
        if (fromTiles(tile.mip)) {
            const Extent3D e = chain.mipExtent(tile.mip);
            detail::copySvtTileInterior(info, svt.tileSize, svt.border, e.width, e.height, tile.tileX, tile.tileY,
                                        tile.bytes.data(), result.data(tile.layer, tile.mip).data());
        }
    }
    out = std::move(result);
    return Status::success();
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
        for (std::uint32_t layer = 0; layer < work.layers(); ++layer) {
            for (std::uint32_t mip = 0; mip < work.mipLevels(); ++mip) {
                detail::makeFinite(work.pixelsF(layer, mip), work.data(layer, mip).size() / 4);
            }
        }
        CYTEXYR_RETURN_IF_ERROR(convertColorSpace(work, linearColorSpaceOf(outputCs), CpuBackend::automatic));
    }

    MipSettings ms = settings.mips;
    ms.normalMap = ms.normalMap || usage == TextureUsage::normalMap;
    if (ms.jobs == nullptr) {
        ms.jobs = settings.jobs;
    }

    Image toksvigNormals; // reduced copy, when mip 0 is reduced

    // 3. Optional downscale of mip 0.
    if (settings.maxDimension > 0 && std::max(work.width(), work.height()) > settings.maxDimension &&
        work.dimension() != TextureDimension::texture3D) {
        const std::uint64_t longest = std::max(work.width(), work.height());
        const auto reduced = [&](std::uint32_t size) { // nearest; the longest side gets maxDimension exactly
            return std::max(1u, static_cast<std::uint32_t>((std::uint64_t{size} * settings.maxDimension + longest / 2) / longest));
        };
        const std::uint32_t nw = reduced(work.width());
        const std::uint32_t nh = reduced(work.height());
        MipSettings rs = ms; // the reduced mip 0 is built like a mip
        rs.filter = MipFilter::kaiser;
        const Image* normals = ms.toksvigNormalMap;
        if (normals != nullptr && normals->width() == nw && normals->height() == nh) {
            rs.toksvigNormalMap = nullptr; // made for the reduced image: serves the mips below
        } else if (normals != nullptr) {
            // The mips below need the normals of the reduced image; what the reduction averages out of
            // the full ones widens the roughness of mip 0.
            Image full;
            CYTEXYR_RETURN_IF_ERROR(toRgba32f(*normals, full));
            MipSettings ns;
            ns.filter = MipFilter::box;
            ns.wrap = ms.wrap;
            ns.backend = ms.backend;
            ns.jobs = ms.jobs;
            ns.normalMap = true;
            ns.normalsUnorm = ms.toksvigNormalsUnorm;
            CYTEXYR_RETURN_IF_ERROR(resizeImage(full, nw, nh, ns, toksvigNormals));
            ms.toksvigNormalMap = &toksvigNormals;
        }
        Image resized;
        CYTEXYR_RETURN_IF_ERROR(resizeImage(work, nw, nh, rs, resized));
        work = std::move(resized);
    }

    // 4. Mips in linear light.
    if (settings.generateMips) {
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

    // 6. Block encode, after the optional SVT tiles: the mips they cover are not encoded twice.
    BlockEncodeSettings bs;
    bs.quality = settings.quality;
    bs.jobs = settings.jobs;
    CookedTexture cooked;
    if (settings.svtTileSize != 0) {
        SvtBakeSettings sv;
        sv.tileSize = settings.svtTileSize;
        sv.border = settings.svtBorder;
        sv.wrapBorders = settings.mips.wrap == MipWrap::wrap;
        sv.encode = bs;
        CYTEXYR_RETURN_IF_ERROR(bakeSvtTiles(work, format, sv, cooked.svt));
    }
    if (cooked.svt.tiledMipCount != 0 && isCompressedFormat(format)) {
        CYTEXYR_RETURN_IF_ERROR(encodeAroundTiles(work, format, bs, cooked.svt, settings.mips.wrap == MipWrap::wrap, cooked.image));
    } else {
        CYTEXYR_RETURN_IF_ERROR(encodeImage(work, format, bs, cooked.image));
    }
    cooked.image.setColorSpace(work.colorSpace());
    cooked.image.setUsage(usage);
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
