#include "cytexyr/runtime/Ktx2DdsReader.h"
#include "detail/Trace.h"

#include "detail/Binary.h"
#include "detail/ContainerFormats.h"

#include <cstring>
#include <string>

namespace cytexyr {

using namespace detail;

ContainerKind detectContainerKind(const void* prefix, std::uint64_t size) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(prefix);
    if (p == nullptr) {
        return ContainerKind::unknown;
    }
    if (size >= 12 && std::memcmp(p, kKtx2Identifier, 12) == 0) {
        return ContainerKind::ktx2;
    }
    if (size >= 4 && loadU32(p) == kDdsMagic) {
        return ContainerKind::dds;
    }
    if (size >= 8 && std::memcmp(p, "CYTEXYR\x01", 8) == 0) {
        return ContainerKind::cytex;
    }
    return ContainerKind::unknown;
}

namespace {

Status corrupt(const char* what) {
    CYTEXYR_TRACE_ERROR(what);
    return Status(StatusCode::corruptData, what);
}

Status validateCommon(const ContainerInfo& info) {
    if (info.extent.width == 0 || info.extent.height == 0 || info.extent.depth == 0 ||
        info.extent.width > kMaxDimension || info.extent.height > kMaxDimension ||
        info.extent.depth > kMaxDimension) {
        return corrupt("invalid texture extent");
    }
    if (info.layers == 0 || info.layers > kMaxLayers) {
        return corrupt("invalid layer count");
    }
    if (!dimensionAgrees(info.dimension, info.extent, info.layers)) {
        return corrupt("texture dimension, extent and layers do not agree");
    }
    if (info.mipLevels == 0 || info.mipLevels > kMaxMips ||
        info.mipLevels > fullMipCount(info.extent.width, info.extent.height, info.extent.depth)) {
        return corrupt("invalid mip count");
    }
    if (!isKnownPixelFormat(info.format)) {
        return Status(StatusCode::unsupported, "unsupported pixel format");
    }
    if (info.dimension == TextureDimension::texture3D && isCompressedFormat(info.format) &&
        info.extent.depth > 1) {
        return Status(StatusCode::unsupported, "block-compressed 3D textures are not supported");
    }
    return Status::success();
}

ColorSpace defaultColorSpaceForFormat(PixelFormat f) noexcept {
    return isSrgbFormat(f) ? ColorSpace::srgb : ColorSpace::linear;
}

PixelFormat ddsLegacyFormat(const std::uint8_t* pf, bool& ok, bool& opaqueAlpha) noexcept {
    ok = true;
    opaqueAlpha = false;
    const std::uint32_t flags = loadU32(pf + 4);
    const std::uint32_t four = loadU32(pf + 8);
    const std::uint32_t bits = loadU32(pf + 12);
    const std::uint32_t r = loadU32(pf + 16);
    const std::uint32_t g = loadU32(pf + 20);
    const std::uint32_t b = loadU32(pf + 24);
    const std::uint32_t a = loadU32(pf + 28);
    if ((flags & kDdpfFourCC) != 0) {
        switch (four) {
        case fourCC('D', 'X', 'T', '1'):
            return PixelFormat::bc1RgbaUnorm;
        case fourCC('D', 'X', 'T', '5'):
            return PixelFormat::bc3Unorm;
        case fourCC('A', 'T', 'I', '1'):
        case fourCC('B', 'C', '4', 'U'):
            return PixelFormat::bc4Unorm;
        case fourCC('B', 'C', '4', 'S'):
            return PixelFormat::bc4Snorm;
        case fourCC('A', 'T', 'I', '2'):
        case fourCC('B', 'C', '5', 'U'):
            return PixelFormat::bc5Unorm;
        case fourCC('B', 'C', '5', 'S'):
            return PixelFormat::bc5Snorm;
        case 36:
            return PixelFormat::rgba16Unorm;
        case 111:
            return PixelFormat::r16Float;
        case 112:
            return PixelFormat::rg16Float;
        case 113:
            return PixelFormat::rgba16Float;
        case 114:
            return PixelFormat::r32Float;
        case 115:
            return PixelFormat::rg32Float;
        case 116:
            return PixelFormat::rgba32Float;
        default:
            ok = false;
            return PixelFormat::unknown;
        }
    }
    if ((flags & kDdpfRgb) != 0 && bits == 32) {
        opaqueAlpha = a == 0; // X8R8G8B8, X8B8G8R8
        if (r == 0x000000FFu && g == 0x0000FF00u && b == 0x00FF0000u) {
            return PixelFormat::rgba8Unorm;
        }
        if (r == 0x00FF0000u && g == 0x0000FF00u && b == 0x000000FFu) {
            return PixelFormat::bgra8Unorm;
        }
    }
    if ((flags & kDdpfLuminance) != 0) {
        if (bits == 8 && r == 0xFFu) {
            return PixelFormat::r8Unorm;
        }
        if (bits == 16 && r == 0xFFFFu) {
            return PixelFormat::r16Unorm;
        }
    }
    if ((flags & kDdpfAlpha) != 0 && bits == 8 && a == 0xFFu) {
        return PixelFormat::r8Unorm;
    }
    ok = false;
    return PixelFormat::unknown;
}

Status layoutSubresources(ContainerInfo& info, bool mipMajorPerLayer, std::uint64_t dataOffset,
                          const std::vector<std::uint64_t>* levelOffsets,
                          std::uint64_t sourceSize) {
    info.subresources.assign(static_cast<std::size_t>(info.layers) * info.mipLevels, {});
    std::uint64_t cursor = dataOffset;
    for (std::uint32_t layer = 0; layer < info.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < info.mipLevels; ++mip) {
            ContainerSubresource& s =
                info.subresources[static_cast<std::size_t>(layer) * info.mipLevels + mip];
            s.layer = layer;
            s.mip = mip;
            s.extent = mipExtent3D(info.extent, mip);
            s.size = surfaceByteSize(info.format, s.extent.width, s.extent.height, s.extent.depth);
            if (mipMajorPerLayer) { // DDS: layer-major, then mips
                s.offset = cursor;
                cursor += s.size;
            } else { // KTX2: level offset + layer * imageSize
                std::uint64_t rel = 0;
                if (!checkedMul(s.size, layer, rel)) {
                    return corrupt("subresource offset overflow");
                }
                s.offset = (*levelOffsets)[mip] + rel;
            }
            if (s.offset > sourceSize || s.size > sourceSize - s.offset) {
                return corrupt("subresource exceeds file size");
            }
        }
    }
    return Status::success();
}

} // namespace

Status readDdsInfo(IReadSource& source, ContainerInfo& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::readDdsInfo");
    std::uint8_t h[4 + kDdsHeaderSize + kDdsDx10Size]{};
    if (source.size() < 4 + kDdsHeaderSize) {
        return corrupt("file too small for DDS header");
    }
    CYTEXYR_RETURN_IF_ERROR(source.read(0, h, 4 + kDdsHeaderSize));
    if (loadU32(h) != kDdsMagic || loadU32(h + 4) != kDdsHeaderSize || loadU32(h + 76) != 32) {
        return corrupt("bad DDS magic or header size");
    }
    ContainerInfo info;
    info.kind = ContainerKind::dds;
    const std::uint32_t height = loadU32(h + 12);
    const std::uint32_t width = loadU32(h + 16);
    const std::uint32_t depth = loadU32(h + 24);
    const std::uint32_t mips = loadU32(h + 28);
    const std::uint32_t caps2 = loadU32(h + 112);
    const std::uint8_t* pf = h + 76;
    std::uint64_t dataOffset = 4 + kDdsHeaderSize;
    info.extent = Extent3D{width, height == 0 ? 1u : height, 1};
    info.mipLevels = mips == 0 ? 1u : mips;

    const bool dx10 = (loadU32(pf + 4) & kDdpfFourCC) != 0 && loadU32(pf + 8) == fourCC('D', 'X', '1', '0');
    if (dx10) {
        if (source.size() < 4 + kDdsHeaderSize + kDdsDx10Size) {
            return corrupt("file too small for DDS DX10 header");
        }
        std::uint8_t* x = h + 4 + kDdsHeaderSize;
        CYTEXYR_RETURN_IF_ERROR(source.read(4 + kDdsHeaderSize, x, kDdsDx10Size));
        dataOffset += kDdsDx10Size;
        info.format = pixelFormatFromDxgiFormat(loadU32(x));
        const std::uint32_t dim = loadU32(x + 4);
        const std::uint32_t misc = loadU32(x + 8);
        const std::uint32_t arraySize = loadU32(x + 12) == 0 ? 1u : loadU32(x + 12);
        if (dim == kDdsDimTexture3D) {
            info.dimension = TextureDimension::texture3D;
            info.extent.depth = depth == 0 ? 1u : depth;
            info.layers = 1;
        } else if (dim == kDdsDimTexture2D || dim == kDdsDimTexture1D) {
            const bool cube = (misc & kDdsMiscTextureCube) != 0;
            if (cube) {
                info.dimension =
                    arraySize > 1 ? TextureDimension::textureCubeArray : TextureDimension::textureCube;
                if (arraySize > kMaxLayers / 6) {
                    return corrupt("invalid DDS array size");
                }
                info.layers = arraySize * 6;
            } else {
                info.dimension =
                    arraySize > 1 ? TextureDimension::texture2DArray : TextureDimension::texture2D;
                info.layers = arraySize;
            }
        } else {
            return Status(StatusCode::unsupported, "unsupported DDS resource dimension");
        }
        if (info.format == PixelFormat::unknown) {
            return Status(StatusCode::unsupported, "unsupported DXGI format in DDS");
        }
    } else {
        bool ok = false;
        info.format = ddsLegacyFormat(pf, ok, info.opaqueAlpha);
        if (!ok) {
            return Status(StatusCode::unsupported, "unsupported legacy DDS pixel format");
        }
        info.colorSpaceStated = false; // only the DX10 header has sRGB formats
        if ((caps2 & kDdsCaps2Volume) != 0) {
            info.dimension = TextureDimension::texture3D;
            info.extent.depth = depth == 0 ? 1u : depth;
        } else if ((caps2 & kDdsCaps2Cubemap) != 0) {
            if ((caps2 & kDdsCaps2AllFaces) != kDdsCaps2AllFaces) {
                return Status(StatusCode::unsupported, "partial DDS cubemaps are not supported");
            }
            info.dimension = TextureDimension::textureCube;
            info.layers = 6;
        }
    }
    info.colorSpace = defaultColorSpaceForFormat(info.format);
    CYTEXYR_RETURN_IF_ERROR(validateCommon(info));
    CYTEXYR_RETURN_IF_ERROR(layoutSubresources(info, true, dataOffset, nullptr, source.size()));
    out = std::move(info);
    return Status::success();
}

Status readKtx2Info(IReadSource& source, ContainerInfo& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::readKtx2Info");
    if (source.size() < kKtx2HeaderSize) {
        return corrupt("file too small for KTX2 header");
    }
    std::uint8_t h[kKtx2HeaderSize];
    CYTEXYR_RETURN_IF_ERROR(source.read(0, h, kKtx2HeaderSize));
    if (std::memcmp(h, kKtx2Identifier, 12) != 0) {
        return corrupt("bad KTX2 identifier");
    }
    const std::uint32_t vkFormat = loadU32(h + 12);
    const std::uint32_t width = loadU32(h + 20);
    const std::uint32_t height = loadU32(h + 24);
    const std::uint32_t depth = loadU32(h + 28);
    const std::uint32_t layerCount = loadU32(h + 32);
    const std::uint32_t faceCount = loadU32(h + 36);
    const std::uint32_t levelCount = loadU32(h + 40);
    const std::uint32_t scheme = loadU32(h + 44);
    const std::uint32_t dfdOffset = loadU32(h + 48);
    const std::uint32_t dfdLength = loadU32(h + 52);
    const std::uint32_t kvdOffset = loadU32(h + 56);
    const std::uint32_t kvdLength = loadU32(h + 60);
    if (scheme != 0) {
        return Status(StatusCode::unsupported, "KTX2 supercompression is not supported");
    }
    if (faceCount != 1 && faceCount != 6) {
        return corrupt("invalid KTX2 face count");
    }
    ContainerInfo info;
    info.kind = ContainerKind::ktx2;
    info.format = pixelFormatFromVkFormat(vkFormat);
    if (info.format == PixelFormat::unknown) {
        return Status(StatusCode::unsupported, "unsupported KTX2 vkFormat");
    }
    info.extent = Extent3D{width, height == 0 ? 1u : height, depth == 0 ? 1u : depth};
    info.mipLevels = levelCount == 0 ? 1u : levelCount;
    if (info.mipLevels > kMaxMips) {
        return corrupt("invalid KTX2 level count");
    }
    const std::uint32_t elements = layerCount == 0 ? 1u : layerCount;
    if (elements > kMaxLayers / faceCount) {
        return corrupt("invalid KTX2 layer count");
    }
    info.layers = elements * faceCount;
    if (depth > 0) {
        if (faceCount != 1 || layerCount > 1) {
            return Status(StatusCode::unsupported, "3D KTX2 arrays / cubes are not supported");
        }
        info.dimension = TextureDimension::texture3D;
    } else if (faceCount == 6) {
        info.dimension =
            layerCount > 0 ? TextureDimension::textureCubeArray : TextureDimension::textureCube;
    } else {
        info.dimension = layerCount > 0 ? TextureDimension::texture2DArray : TextureDimension::texture2D;
    }

    // Level index.
    const std::uint64_t indexBytes = static_cast<std::uint64_t>(info.mipLevels) * kKtx2LevelEntrySize;
    if (source.size() < kKtx2HeaderSize + indexBytes) {
        return corrupt("truncated KTX2 level index");
    }
    std::vector<std::uint8_t> index(static_cast<std::size_t>(indexBytes));
    CYTEXYR_RETURN_IF_ERROR(source.read(kKtx2HeaderSize, index.data(), indexBytes));
    std::vector<std::uint64_t> levelOffsets(info.mipLevels);
    for (std::uint32_t m = 0; m < info.mipLevels; ++m) {
        levelOffsets[m] = loadU64(index.data() + m * kKtx2LevelEntrySize);
        const std::uint64_t length = loadU64(index.data() + m * kKtx2LevelEntrySize + 8);
        const Extent3D e = mipExtent3D(info.extent, m);
        std::uint64_t need = 0;
        if (!checkedMul(surfaceByteSize(info.format, e.width, e.height, e.depth), info.layers, need) ||
            length < need) {
            return corrupt("KTX2 level too small for its subresources");
        }
        if (levelOffsets[m] > source.size() || length > source.size() - levelOffsets[m]) {
            return corrupt("KTX2 level exceeds file size");
        }
    }

    // Color space from the DFD (transfer + primaries), overridable by CyTexyr key/values.
    info.colorSpace = defaultColorSpaceForFormat(info.format);
    if (dfdLength >= 4 + 24 && dfdLength <= 65536 && dfdOffset <= source.size() &&
        dfdLength <= source.size() - dfdOffset) {
        std::uint8_t dfd[4 + 24];
        CYTEXYR_RETURN_IF_ERROR(source.read(dfdOffset, dfd, sizeof(dfd)));
        const std::uint8_t primaries = dfd[4 + 9];
        const std::uint8_t transfer = dfd[4 + 10];
        // An _SRGB format is decoded by the GPU, whatever the descriptor says.
        const bool srgbTf = transfer == kDfTransferSrgb || isSrgbFormat(info.format);
        switch (primaries) {
        case kDfPrimariesBt2020:
            info.colorSpace = ColorSpace::rec2020;
            break;
        case kDfPrimariesAcesCc:
            info.colorSpace = ColorSpace::acesCg;
            break;
        case kDfPrimariesDisplayP3:
            info.colorSpace = srgbTf ? ColorSpace::displayP3 : ColorSpace::displayP3Linear;
            break;
        case kDfPrimariesUnspecified:
            // The curve makes it a color; Rec.709 is then the usual meaning.
            info.colorSpace = srgbTf ? ColorSpace::srgb : ColorSpace::data;
            break;
        default:
            info.colorSpace = srgbTf ? ColorSpace::srgb : ColorSpace::linear;
            break;
        }
    }
    if (kvdLength > 0 && kvdLength <= (1u << 20) && kvdOffset <= source.size() &&
        kvdLength <= source.size() - kvdOffset) {
        std::vector<std::uint8_t> kvd(kvdLength);
        CYTEXYR_RETURN_IF_ERROR(source.read(kvdOffset, kvd.data(), kvdLength));
        std::size_t pos = 0;
        while (pos + 4 <= kvd.size()) {
            const std::uint32_t len = loadU32(kvd.data() + pos);
            pos += 4;
            if (len == 0 || len > kvd.size() - pos) {
                break;
            }
            const char* kv = reinterpret_cast<const char*>(kvd.data() + pos);
            const void* nul = std::memchr(kv, 0, len);
            const std::size_t keyLen =
                nul != nullptr ? static_cast<std::size_t>(static_cast<const char*>(nul) - kv) : len;
            if (keyLen < len) {
                const std::string key(kv, keyLen);
                std::string value(kv + keyLen + 1, len - keyLen - 1);
                while (!value.empty() && value.back() == '\0') {
                    value.pop_back();
                }
                ColorSpace cs{};
                TextureUsage usage{};
                if (key == kKtx2KeyColorSpace && parseColorSpaceName(value.c_str(), cs)) {
                    info.colorSpace = cs;
                } else if (key == kKtx2KeyUsage && parseTextureUsageName(value.c_str(), usage)) {
                    info.usage = usage;
                }
            }
            pos = static_cast<std::size_t>(alignUp(pos + len, 4));
        }
    }
    CYTEXYR_RETURN_IF_ERROR(validateCommon(info));
    CYTEXYR_RETURN_IF_ERROR(layoutSubresources(info, false, 0, &levelOffsets, source.size()));
    out = std::move(info);
    return Status::success();
}

Status readContainerInfo(IReadSource& source, ContainerInfo& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::readContainerInfo");
    std::uint8_t prefix[12]{};
    const std::uint64_t n = source.size() < 12 ? source.size() : 12;
    CYTEXYR_RETURN_IF_ERROR(source.read(0, prefix, n));
    switch (detectContainerKind(prefix, n)) {
    case ContainerKind::dds:
        return readDdsInfo(source, out);
    case ContainerKind::ktx2:
        return readKtx2Info(source, out);
    default:
        return Status(StatusCode::unsupported, "not a DDS or KTX2 container");
    }
}

Status readContainerSubresource(IReadSource& source, const ContainerInfo& info,
                                std::uint32_t layer, std::uint32_t mip,
                                std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::readContainerSubresource");
    if (layer >= info.layers || mip >= info.mipLevels) {
        return Status(StatusCode::outOfRange, "subresource index out of range");
    }
    const ContainerSubresource& s = info.subresource(layer, mip);
    out.resize(static_cast<std::size_t>(s.size));
    CYTEXYR_RETURN_IF_ERROR(source.read(s.offset, out.data(), s.size));
    if (info.opaqueAlpha) {
        setOpaqueAlpha8(out.data(), out.size());
    }
    return Status::success();
}

} // namespace cytexyr
