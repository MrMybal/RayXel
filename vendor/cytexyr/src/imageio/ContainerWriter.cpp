#include "imageio/ContainerWriter.h"
#include "detail/Trace.h"

#include "cytexyr/runtime/CytexReader.h"
#include "detail/Binary.h"
#include "detail/ContainerFormats.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <string>

namespace cytexyr::detail {

namespace {

struct DfdSample {
    std::uint16_t bitOffset;
    std::uint8_t bitLength; // bits - 1
    std::uint8_t channel;   // channel id | qualifiers
    std::uint32_t lower;
    std::uint32_t upper;
};

void colorSpaceToDf(ColorSpace cs, PixelFormat f, std::uint8_t& primaries, std::uint8_t& transfer) {
    switch (cs) {
    case ColorSpace::acesCg:
        primaries = kDfPrimariesAcesCc;
        break;
    case ColorSpace::rec2020:
        primaries = kDfPrimariesBt2020;
        break;
    case ColorSpace::displayP3:
    case ColorSpace::displayP3Linear:
        primaries = kDfPrimariesDisplayP3;
        break;
    case ColorSpace::data:
        primaries = kDfPrimariesUnspecified;
        break;
    default:
        primaries = kDfPrimariesBt709;
        break;
    }
    transfer = (isSrgbFormat(f) || transferFunctionOf(cs) == TransferFunction::srgb)
                   ? kDfTransferSrgb
                   : kDfTransferLinear;
}

std::vector<std::uint8_t> buildDfd(PixelFormat f, ColorSpace cs) {
    const PixelFormatInfo& info = pixelFormatInfo(f);
    std::uint8_t model = kDfModelRgbsda;
    std::vector<DfdSample> samples;
    const bool srgbTf = isSrgbFormat(f) || transferFunctionOf(cs) == TransferFunction::srgb;
    constexpr std::uint32_t kFloatOne = 0x3F800000u;
    constexpr std::uint32_t kFloatMinusOne = 0xBF800000u;
    if (!info.compressed) {
        static constexpr std::uint8_t kRgba[4] = {0, 1, 2, 15};
        static constexpr std::uint8_t kBgra[4] = {2, 1, 0, 15};
        const std::uint32_t bits = info.channelType == ChannelType::unorm8 ? 8u
                                   : info.channelType == ChannelType::float32 ? 32u
                                                                              : 16u;
        for (std::uint32_t i = 0; i < info.channelCount; ++i) {
            DfdSample s{};
            s.bitOffset = static_cast<std::uint16_t>(i * bits);
            s.bitLength = static_cast<std::uint8_t>(bits - 1);
            s.channel = info.bgrOrder ? kBgra[i] : kRgba[i];
            if (info.floatingPoint) {
                s.channel |= kDfSampleFloat | kDfSampleSigned;
                s.lower = kFloatMinusOne;
                s.upper = kFloatOne;
            } else {
                s.lower = 0;
                s.upper = bits == 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
            }
            if (srgbTf && (s.channel & 0x0F) == 15) {
                s.channel |= kDfSampleLinear; // alpha is always linear
            }
            samples.push_back(s);
        }
    } else {
        const bool sgn = info.signedValues;
        const std::uint32_t lo = sgn ? 0x80000000u : 0u;
        const std::uint32_t hi = sgn ? 0x7FFFFFFFu : 0xFFFFFFFFu;
        switch (info.family) {
        case BlockFamily::bc1:
            model = kDfModelBc1a;
            samples.push_back({0, 63, 1, 0, 0xFFFFFFFFu}); // BC1A alpha-capable color
            break;
        case BlockFamily::bc3:
            model = kDfModelBc3;
            samples.push_back({0, 63, static_cast<std::uint8_t>(15 | (srgbTf ? kDfSampleLinear : 0)), 0,
                               0xFFFFFFFFu});
            samples.push_back({64, 63, 0, 0, 0xFFFFFFFFu});
            break;
        case BlockFamily::bc4:
            model = kDfModelBc4;
            samples.push_back({0, 63, static_cast<std::uint8_t>(sgn ? kDfSampleSigned : 0), lo, hi});
            break;
        case BlockFamily::bc5:
            model = kDfModelBc5;
            samples.push_back({0, 63, static_cast<std::uint8_t>(0 | (sgn ? kDfSampleSigned : 0)), lo, hi});
            samples.push_back({64, 63, static_cast<std::uint8_t>(1 | (sgn ? kDfSampleSigned : 0)), lo, hi});
            break;
        case BlockFamily::bc6h:
            model = kDfModelBc6h;
            samples.push_back({0, 127,
                               static_cast<std::uint8_t>(kDfSampleFloat | (sgn ? kDfSampleSigned : 0)),
                               sgn ? kFloatMinusOne : 0u, kFloatOne});
            break;
        case BlockFamily::bc7:
            model = kDfModelBc7;
            samples.push_back({0, 127, 0, 0, 0xFFFFFFFFu});
            break;
        case BlockFamily::astc:
            model = kDfModelAstc;
            if (info.floatingPoint) {
                samples.push_back({0, 127, static_cast<std::uint8_t>(kDfSampleFloat | kDfSampleSigned),
                                   kFloatMinusOne, kFloatOne});
            } else {
                samples.push_back({0, 127, 0, 0, 0xFFFFFFFFu});
            }
            break;
        default:
            break;
        }
    }
    std::uint8_t primaries = 0;
    std::uint8_t transfer = 0;
    colorSpaceToDf(cs, f, primaries, transfer);

    ByteWriter w;
    const std::uint32_t blockSize = 24u + 16u * static_cast<std::uint32_t>(samples.size());
    w.u32(4u + blockSize); // dfdTotalSize
    w.u32(0);              // vendorId = 0 (Khronos), descriptorType = 0 (basic)
    w.u32(2u | (blockSize << 16u)); // versionNumber = 2 (KDFS 1.3), descriptorBlockSize
    w.u8(model);
    w.u8(primaries);
    w.u8(transfer);
    w.u8(0); // flags: straight alpha
    w.u8(static_cast<std::uint8_t>(info.blockWidth - 1));
    w.u8(static_cast<std::uint8_t>(info.blockHeight - 1));
    w.u8(static_cast<std::uint8_t>(info.blockDepth - 1));
    w.u8(0);
    w.u8(info.bytesPerBlock); // bytesPlane0
    w.zeros(7);
    for (const DfdSample& s : samples) {
        w.u16(s.bitOffset);
        w.u8(s.bitLength);
        w.u8(s.channel);
        w.u32(0); // sample position
        w.u32(s.lower);
        w.u32(s.upper);
    }
    return std::move(w.bytes);
}

void appendKeyValue(ByteWriter& w, const std::string& key, const std::string& value) {
    const std::uint32_t len = static_cast<std::uint32_t>(key.size() + 1 + value.size() + 1);
    w.u32(len);
    w.raw(key.data(), key.size());
    w.u8(0);
    w.raw(value.data(), value.size());
    w.u8(0);
    w.alignTo(4);
}

std::uint32_t ktxTypeSize(PixelFormat f) {
    const PixelFormatInfo& info = pixelFormatInfo(f);
    if (info.compressed) {
        return 1;
    }
    switch (info.channelType) {
    case ChannelType::unorm16:
    case ChannelType::float16:
        return 2;
    case ChannelType::float32:
        return 4;
    default:
        return 1;
    }
}

} // namespace

Status writeKtx2(const Image& image, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::writeKtx2");
    CYTEXYR_RETURN_IF_ERROR(validateImageDesc(image.desc()));
    const ImageDesc& d = image.desc();
    const PixelFormatInfo& info = pixelFormatInfo(d.format);
    if (info.vkFormat == 0) {
        return Status(StatusCode::unsupported, "format has no VkFormat equivalent");
    }
    const std::uint32_t faces = facesPerElement(d.dimension);
    const std::uint32_t elements = d.layers / faces;
    const bool isArray = d.dimension == TextureDimension::texture2DArray ||
                         d.dimension == TextureDimension::textureCubeArray;

    ByteWriter w;
    w.raw(kKtx2Identifier, sizeof(kKtx2Identifier));
    w.u32(info.vkFormat);
    w.u32(ktxTypeSize(d.format));
    w.u32(d.width);
    w.u32(d.height);
    w.u32(d.dimension == TextureDimension::texture3D ? d.depth : 0u);
    w.u32(isArray ? elements : 0u);
    w.u32(faces);
    w.u32(d.mipLevels);
    w.u32(0); // supercompressionScheme
    const std::size_t indexAt = w.bytes.size();
    w.zeros(4 * 4 + 2 * 8); // dfd/kvd offsets & lengths, sgd offset & length
    const std::size_t levelIndexAt = w.bytes.size();
    w.zeros(static_cast<std::size_t>(d.mipLevels) * kKtx2LevelEntrySize);

    const std::vector<std::uint8_t> dfd = buildDfd(d.format, d.colorSpace);
    const std::uint32_t dfdOffset = static_cast<std::uint32_t>(w.size());
    w.raw(dfd.data(), dfd.size());

    w.alignTo(4);
    const std::uint32_t kvdOffset = static_cast<std::uint32_t>(w.size());
    // Keys sorted by byte value as required by the specification.
    appendKeyValue(w, kKtx2KeyColorSpace, colorSpaceName(d.colorSpace));
    appendKeyValue(w, kKtx2KeyUsage, textureUsageName(d.usage));
    appendKeyValue(w, "KTXwriter", "CyTexyr");
    const std::uint32_t kvdLength = static_cast<std::uint32_t>(w.size()) - kvdOffset;

    w.patchU32(indexAt + 0, dfdOffset);
    w.patchU32(indexAt + 4, static_cast<std::uint32_t>(dfd.size()));
    w.patchU32(indexAt + 8, kvdOffset);
    w.patchU32(indexAt + 12, kvdLength);

    // Mip data, smallest level first; each level aligned to lcm(texel block size, 4).
    const std::uint64_t alignment = std::lcm<std::uint64_t>(info.bytesPerBlock, 4);
    for (std::uint32_t m = d.mipLevels; m-- > 0;) {
        w.alignTo(alignment);
        const std::uint64_t levelOffset = w.size();
        for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
            const auto data = image.data(layer, m);
            w.raw(data.data(), data.size());
        }
        const std::uint64_t length = w.size() - levelOffset;
        const std::size_t at = levelIndexAt + static_cast<std::size_t>(m) * kKtx2LevelEntrySize;
        w.patchU64(at, levelOffset);
        w.patchU64(at + 8, length);
        w.patchU64(at + 16, length);
    }
    out = std::move(w.bytes);
    return Status::success();
}

Status writeDds(const Image& image, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::writeDds");
    CYTEXYR_RETURN_IF_ERROR(validateImageDesc(image.desc()));
    const ImageDesc& d = image.desc();
    const PixelFormatInfo& info = pixelFormatInfo(d.format);
    if (info.dxgiFormat == 0) {
        return Status(StatusCode::unsupported, "format has no DXGI equivalent (DDS cannot store it)");
    }
    const bool cube = facesPerElement(d.dimension) == 6;
    const bool volume = d.dimension == TextureDimension::texture3D;

    ByteWriter w;
    w.u32(kDdsMagic);
    w.u32(kDdsHeaderSize);
    std::uint32_t flags = kDdsdCaps | kDdsdHeight | kDdsdWidth | kDdsdPixelFormat | kDdsdMipmapCount;
    flags |= info.compressed ? kDdsdLinearSize : kDdsdPitch;
    if (volume) {
        flags |= kDdsdDepth;
    }
    w.u32(flags);
    w.u32(d.height);
    w.u32(d.width);
    w.u32(static_cast<std::uint32_t>(info.compressed ? surfaceByteSize(d.format, d.width, d.height)
                                                     : surfaceRowPitch(d.format, d.width)));
    w.u32(volume ? d.depth : 0u);
    w.u32(d.mipLevels);
    w.zeros(11 * 4);
    // DDS_PIXELFORMAT with the DX10 FourCC.
    w.u32(32);
    w.u32(kDdpfFourCC);
    w.u32(fourCC('D', 'X', '1', '0'));
    w.zeros(5 * 4);
    std::uint32_t caps = kDdsCapsTexture;
    if (d.mipLevels > 1) {
        caps |= kDdsCapsComplex | kDdsCapsMipmap;
    }
    if (cube || volume || d.layers > 1) {
        caps |= kDdsCapsComplex;
    }
    w.u32(caps);
    w.u32(cube ? (kDdsCaps2Cubemap | kDdsCaps2AllFaces) : volume ? kDdsCaps2Volume : 0u);
    w.zeros(3 * 4); // caps3, caps4, reserved2
    // DDS_HEADER_DXT10
    w.u32(info.dxgiFormat);
    w.u32(volume ? kDdsDimTexture3D : kDdsDimTexture2D);
    w.u32(cube ? kDdsMiscTextureCube : 0u);
    w.u32(cube ? d.layers / 6 : d.layers);
    w.u32(0); // alpha mode unknown
    for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
        for (std::uint32_t m = 0; m < d.mipLevels; ++m) {
            const auto data = image.data(layer, m);
            w.raw(data.data(), data.size());
        }
    }
    out = std::move(w.bytes);
    return Status::success();
}

Status imageFromContainer(IReadSource& source, const ContainerInfo& info, Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::imageFromContainer");
    ImageDesc desc;
    desc.dimension = info.dimension;
    desc.format = info.format;
    desc.width = info.extent.width;
    desc.height = info.extent.height;
    desc.depth = info.extent.depth;
    desc.layers = info.layers;
    desc.mipLevels = info.mipLevels;
    desc.colorSpace = info.colorSpace;
    desc.usage = info.usage;
    Image image;
    CYTEXYR_RETURN_IF_ERROR(Image::create(desc, image));
    for (std::uint32_t layer = 0; layer < desc.layers; ++layer) {
        for (std::uint32_t m = 0; m < desc.mipLevels; ++m) {
            const ContainerSubresource& s = info.subresource(layer, m);
            auto dst = image.data(layer, m);
            if (dst.size() != s.size) {
                return Status(StatusCode::corruptData, "container subresource size mismatch");
            }
            CYTEXYR_RETURN_IF_ERROR(source.read(s.offset, dst.data(), s.size));
        }
    }
    out = std::move(image);
    return Status::success();
}

namespace {

Status assembleSvtMip(CytexReader& reader, std::uint32_t layer, std::uint32_t mip, std::span<std::uint8_t> dst) {
    // Tile interiors are block aligned: copy their block rows into the mip surface.
    const TextureAsset& a = reader.asset();
    const PixelFormatInfo& info = pixelFormatInfo(a.format);
    const std::uint32_t mipW = mipExtent(a.width, mip);
    const std::uint32_t mipH = mipExtent(a.height, mip);
    const std::uint32_t bw = info.blockWidth;
    const std::uint32_t bh = info.blockHeight;
    const std::uint32_t t = a.svtTileSize;
    const std::uint32_t payload = a.svtTilePayloadSize();
    if (t % bw != 0 || a.svtBorder % bw != 0 || t % bh != 0 || a.svtBorder % bh != 0) {
        return Status(StatusCode::corruptData, "SVT tiles not aligned to blocks");
    }
    const std::uint32_t dstBlocksX = blockCount(mipW, bw);
    const std::uint32_t dstBlocksY = blockCount(mipH, bh);
    const std::uint32_t tileBlocksX = blockCount(payload, bw);
    const std::uint32_t bpb = info.bytesPerBlock;
    const std::uint32_t tilesX = (mipW + t - 1) / t;
    const std::uint32_t tilesY = (mipH + t - 1) / t;
    std::vector<std::uint8_t> tile;
    for (std::uint32_t ty = 0; ty < tilesY; ++ty) {
        for (std::uint32_t tx = 0; tx < tilesX; ++tx) {
            const std::uint32_t index = reader.findSvtTile(mip, layer, tx, ty);
            if (index == 0xFFFFFFFFu) {
                return Status(StatusCode::corruptData, "missing SVT tile");
            }
            CYTEXYR_RETURN_IF_ERROR(reader.readSvtTile(index, tile));
            const std::uint32_t originX = tx * (t / bw);
            const std::uint32_t originY = ty * (t / bh);
            for (std::uint32_t by = 0; by < t / bh && originY + by < dstBlocksY; ++by) {
                const std::uint32_t srcRow = a.svtBorder / bh + by;
                const std::uint32_t count = std::min(t / bw, dstBlocksX - originX);
                std::memcpy(dst.data() + (static_cast<std::size_t>(originY + by) * dstBlocksX + originX) * bpb,
                            tile.data() + (static_cast<std::size_t>(srcRow) * tileBlocksX + a.svtBorder / bw) * bpb,
                            static_cast<std::size_t>(count) * bpb);
            }
        }
    }
    return Status::success();
}

} // namespace

Status imageFromCytex(IReadSource& source, Image& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::imageFromCytex");
    CytexReader reader;
    CYTEXYR_RETURN_IF_ERROR(reader.open(source));
    const TextureAsset& a = reader.asset();
    ImageDesc desc;
    desc.dimension = a.dimension;
    desc.format = a.format;
    desc.width = a.width;
    desc.height = a.height;
    desc.depth = a.depth;
    desc.layers = a.layers;
    desc.mipLevels = a.mipCount;
    desc.colorSpace = a.colorSpace;
    desc.usage = a.usage;
    Image image;
    CYTEXYR_RETURN_IF_ERROR(Image::create(desc, image));
    std::vector<std::uint8_t> bytes;
    for (std::uint32_t layer = 0; layer < a.layers; ++layer) {
        for (std::uint32_t m = 0; m < a.mipCount; ++m) {
            if ((a.mipEntry(layer, m).flags & kCytexEntryTiled) != 0) {
                CYTEXYR_RETURN_IF_ERROR(assembleSvtMip(reader, layer, m, image.data(layer, m)));
                continue;
            }
            CYTEXYR_RETURN_IF_ERROR(reader.readMip(layer, m, bytes));
            CYTEXYR_RETURN_IF_ERROR(image.setData(layer, m, bytes));
        }
    }
    out = std::move(image);
    return Status::success();
}

} // namespace cytexyr::detail
