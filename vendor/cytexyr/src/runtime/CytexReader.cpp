#include "cytexyr/runtime/CytexReader.h"
#include "detail/Trace.h"

#include "cytexyr/core/Hash.h"
#include "detail/Binary.h"
#include "detail/ContainerFormats.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace cytexyr {

using namespace detail;

std::uint64_t computeCytexContentHash(std::span<const std::uint8_t> file) noexcept {
    Xxh64State h(0);
    if (file.size() < kCytexHeaderSize) {
        h.update(file.data(), file.size());
        return h.digest();
    }
    h.update(file.data(), 48);
    h.update(file.data() + 56, file.size() - 56);
    return h.digest();
}

namespace {

Status corrupt(const char* what) {
    CYTEXYR_TRACE_ERROR(what);
    return Status(StatusCode::corruptData, what);
}

bool rangeOk(std::uint64_t offset, std::uint64_t size, std::uint64_t total) noexcept {
    return offset <= total && size <= total - offset;
}

} // namespace

Status readCytexAsset(IReadSource& source, TextureAsset& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::readCytexAsset");
    if (source.size() < kCytexHeaderSize + kCytexLayoutSize) {
        return corrupt("file too small for a .cytex header");
    }
    std::uint8_t h[kCytexHeaderSize];
    CYTEXYR_RETURN_IF_ERROR(source.read(0, h, kCytexHeaderSize));
    if (std::memcmp(h, kCytexMagic, 8) != 0) {
        return corrupt("bad .cytex magic");
    }
    TextureAsset a;
    a.versionMajor = loadU16(h + 8);
    a.versionMinor = loadU16(h + 10);
    if (a.versionMajor != 1) {
        return Status(StatusCode::unsupported, "unsupported .cytex major version");
    }
    a.width = loadU32(h + 12);
    a.height = loadU32(h + 16);
    a.depth = loadU32(h + 20);
    a.layers = loadU32(h + 24);
    a.mipCount = loadU16(h + 28);
    a.mipTailFirstLevel = loadU16(h + 30);
    a.format = static_cast<PixelFormat>(loadU32(h + 32));
    a.colorSpace = static_cast<ColorSpace>(h[36]);
    a.dimension = static_cast<TextureDimension>(h[37]);
    a.usage = static_cast<TextureUsage>(h[38]);
    a.codec = static_cast<PayloadCodec>(h[39]);
    a.svtTileSize = loadU16(h + 40);
    a.svtBorder = loadU16(h + 42);
    const std::uint32_t svtCount = loadU32(h + 44);
    a.contentHash = loadU64(h + 48);
    a.directoryBytes = loadU32(h + 56);
    a.flags = loadU32(h + 60);

    if (a.width == 0 || a.height == 0 || a.depth == 0 || a.layers == 0 || a.width > kMaxDimension ||
        a.height > kMaxDimension || a.depth > kMaxDimension || a.layers > kMaxLayers) {
        return corrupt("invalid .cytex extent");
    }
    if (a.mipCount == 0 || a.mipCount > kMaxMips || a.mipCount > fullMipCount(a.width, a.height, a.depth) ||
        a.mipTailFirstLevel > a.mipCount) {
        return corrupt("invalid .cytex mip count");
    }
    if (!isKnownPixelFormat(a.format) || static_cast<std::uint8_t>(a.colorSpace) > static_cast<std::uint8_t>(ColorSpace::data) ||
        static_cast<std::uint8_t>(a.dimension) > static_cast<std::uint8_t>(TextureDimension::texture3D) ||
        static_cast<std::uint8_t>(a.usage) > static_cast<std::uint8_t>(TextureUsage::generic)) {
        return corrupt("invalid .cytex enum field");
    }
    if (!dimensionAgrees(a.dimension, Extent3D{a.width, a.height, a.depth}, a.layers)) {
        return corrupt(".cytex dimension, extent and layers do not agree");
    }
    if ((a.svtTileSize != 0) != ((a.flags & kCytexFlagSvt) != 0) ||
        (a.svtTileSize != 0 && (a.svtTileSize % 4 != 0 || a.svtBorder % 4 != 0 || a.svtTileSize > 4096 || a.svtBorder > 64))) {
        return corrupt("invalid .cytex SVT parameters");
    }
    std::uint64_t entries = 0;
    if (!checkedMul(a.layers, a.mipCount, entries)) {
        return corrupt("invalid .cytex entry count");
    }
    const std::uint64_t expectedDir =
        kCytexLayoutSize + entries * kCytexMipEntrySize + static_cast<std::uint64_t>(svtCount) * kCytexSvtEntrySize;
    if (a.directoryBytes != expectedDir || !rangeOk(kCytexHeaderSize, a.directoryBytes, source.size())) {
        return corrupt("invalid .cytex directory size");
    }
    std::vector<std::uint8_t> dir(a.directoryBytes);
    CYTEXYR_RETURN_IF_ERROR(source.read(kCytexHeaderSize, dir.data(), dir.size()));
    a.mipTailOffset = loadU64(dir.data());
    a.mipTailSize = loadU64(dir.data() + 8);
    a.fileSize = loadU64(dir.data() + 16);
    const std::uint32_t mipEntryCount = loadU32(dir.data() + 24);
    const std::uint32_t svtEntryCount = loadU32(dir.data() + 28);
    if (a.fileSize != source.size() || mipEntryCount != entries || svtEntryCount != svtCount ||
        !rangeOk(a.mipTailOffset, a.mipTailSize, a.fileSize)) {
        return corrupt("invalid .cytex layout block");
    }
    a.mips.resize(static_cast<std::size_t>(entries));
    const std::uint8_t* p = dir.data() + kCytexLayoutSize;
    for (std::uint32_t layer = 0; layer < a.layers; ++layer) {
        for (std::uint32_t m = 0; m < a.mipCount; ++m) {
            CytexMipEntry& e = a.mips[static_cast<std::size_t>(layer) * a.mipCount + m];
            e.offset = loadU64(p);
            e.storedSize = loadU64(p + 8);
            e.rawSize = loadU64(p + 16);
            e.width = loadU32(p + 24);
            e.height = loadU32(p + 28);
            e.depth = loadU32(p + 32);
            e.mip = loadU16(p + 36);
            e.flags = loadU16(p + 38);
            p += kCytexMipEntrySize;
            const Extent3D ext = mipExtent3D(Extent3D{a.width, a.height, a.depth}, m);
            const bool tiled = (e.flags & kCytexEntryTiled) != 0;
            const std::uint64_t expectedRaw = tiled ? 0u : surfaceByteSize(a.format, ext.width, ext.height, ext.depth);
            if (e.mip != m || e.width != ext.width || e.height != ext.height || e.depth != ext.depth ||
                e.rawSize != expectedRaw || !rangeOk(e.offset, e.storedSize, a.fileSize) ||
                (a.codec == PayloadCodec::storedRaw && e.storedSize != e.rawSize) ||
                (((e.flags & kCytexEntryInTail) != 0) != (m >= a.mipTailFirstLevel)) ||
                (tiled && (m >= a.mipTailFirstLevel || a.svtTileSize == 0))) {
                return corrupt("invalid .cytex mip entry");
            }
            if ((e.flags & kCytexEntryInTail) != 0 &&
                (e.offset < a.mipTailOffset || e.offset + e.storedSize > a.mipTailOffset + a.mipTailSize)) {
                return corrupt("tail mip outside the mip tail range");
            }
        }
    }
    a.tiles.resize(svtCount);
    const std::uint64_t payload = a.svtTileSize == 0 ? 0 : a.svtTilePayloadSize();
    const std::uint64_t tileRaw = a.svtTileSize == 0 ? 0 : surfaceByteSize(a.format, static_cast<std::uint32_t>(payload),
                                                                          static_cast<std::uint32_t>(payload));
    for (std::uint32_t i = 0; i < svtCount; ++i) {
        CytexSvtTileEntry& t = a.tiles[i];
        t.offset = loadU64(p);
        t.storedSize = loadU32(p + 8);
        t.rawSize = loadU32(p + 12);
        t.mip = loadU16(p + 16);
        t.layer = loadU16(p + 18);
        t.tileX = loadU16(p + 20);
        t.tileY = loadU16(p + 22);
        t.flags = loadU32(p + 24);
        p += kCytexSvtEntrySize;
        if (t.mip >= a.mipTailFirstLevel || t.layer >= a.layers || t.rawSize != tileRaw ||
            !rangeOk(t.offset, t.storedSize, a.fileSize) ||
            (a.codec == PayloadCodec::storedRaw && t.storedSize != t.rawSize)) {
            return corrupt("invalid .cytex SVT tile entry");
        }
    }
    out = std::move(a);
    return Status::success();
}

Status CytexReader::open(IReadSource& source, ITileDecompressor* decompressor) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::CytexReader::open");
    TextureAsset asset;
    CYTEXYR_RETURN_IF_ERROR(readCytexAsset(source, asset));
    if (asset.codec != PayloadCodec::storedRaw && (decompressor == nullptr || decompressor->codec() != asset.codec)) {
        return Status(StatusCode::unsupported, "no decompressor registered for this .cytex payload codec");
    }
    m_tileLookupOffsets.assign(static_cast<std::size_t>(asset.layers) * asset.mipCount + 1,
                               std::numeric_limits<std::uint32_t>::max());
    for (std::uint32_t i = static_cast<std::uint32_t>(asset.tiles.size()); i-- > 0;) {
        const CytexSvtTileEntry& t = asset.tiles[i];
        m_tileLookupOffsets[static_cast<std::size_t>(t.layer) * asset.mipCount + t.mip] = i;
    }
    m_asset = std::move(asset);
    m_source = &source;
    m_decompressor = decompressor;
    return Status::success();
}

Status CytexReader::readPayload(std::uint64_t offset, std::uint64_t storedSize, std::uint64_t rawSize,
                                std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::CytexReader::readPayload");
    if (m_source == nullptr) {
        return Status(StatusCode::invalidArgument, "reader not open");
    }
    if (m_asset.codec == PayloadCodec::storedRaw) {
        out.resize(static_cast<std::size_t>(rawSize));
        return m_source->read(offset, out.data(), storedSize);
    }
    std::vector<std::uint8_t> stored(static_cast<std::size_t>(storedSize));
    CYTEXYR_RETURN_IF_ERROR(m_source->read(offset, stored.data(), storedSize));
    out.resize(static_cast<std::size_t>(rawSize));
    return m_decompressor->decompress(stored, out);
}

Status CytexReader::readMipTail(std::vector<std::uint8_t>& tailBlob) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::CytexReader::readMipTail");
    if (m_source == nullptr) {
        return Status(StatusCode::invalidArgument, "reader not open");
    }
    tailBlob.resize(static_cast<std::size_t>(m_asset.mipTailSize));
    return m_source->read(m_asset.mipTailOffset, tailBlob.data(), m_asset.mipTailSize);
}

std::span<const std::uint8_t> CytexReader::tailSubresource(std::span<const std::uint8_t> tailBlob, std::uint32_t layer,
                                                           std::uint32_t mip) const {
    if (m_source == nullptr || layer >= m_asset.layers || mip >= m_asset.mipCount || !m_asset.isInTail(mip) ||
        tailBlob.size() != m_asset.mipTailSize) {
        return {};
    }
    const CytexMipEntry& e = m_asset.mipEntry(layer, mip);
    return tailBlob.subspan(static_cast<std::size_t>(e.offset - m_asset.mipTailOffset),
                            static_cast<std::size_t>(e.storedSize));
}

Status CytexReader::readMip(std::uint32_t layer, std::uint32_t mip, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::CytexReader::readMip");
    if (m_source == nullptr) {
        return Status(StatusCode::invalidArgument, "reader not open");
    }
    if (layer >= m_asset.layers || mip >= m_asset.mipCount) {
        return Status(StatusCode::outOfRange, "mip / layer out of range");
    }
    const CytexMipEntry& e = m_asset.mipEntry(layer, mip);
    if ((e.flags & kCytexEntryTiled) != 0) {
        return Status(StatusCode::invalidArgument, "this mip is stored as SVT tiles");
    }
    return readPayload(e.offset, e.storedSize, e.rawSize, out);
}

Status CytexReader::readSvtTile(std::uint32_t tileIndex, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::CytexReader::readSvtTile");
    if (m_source == nullptr) {
        return Status(StatusCode::invalidArgument, "reader not open");
    }
    if (tileIndex >= m_asset.tiles.size()) {
        return Status(StatusCode::outOfRange, "SVT tile index out of range");
    }
    const CytexSvtTileEntry& t = m_asset.tiles[tileIndex];
    return readPayload(t.offset, t.storedSize, t.rawSize, out);
}

std::uint32_t CytexReader::findSvtTile(std::uint32_t mip, std::uint32_t layer, std::uint32_t tileX,
                                       std::uint32_t tileY) const noexcept {
    if (!m_asset.isSvt() || mip >= m_asset.svtTiledMipCount() || layer >= m_asset.layers) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    const std::uint32_t first = m_tileLookupOffsets[static_cast<std::size_t>(layer) * m_asset.mipCount + mip];
    if (first == std::numeric_limits<std::uint32_t>::max()) {
        return first;
    }
    const std::uint32_t tilesX = (mipExtent(m_asset.width, mip) + m_asset.svtTileSize - 1) / m_asset.svtTileSize;
    const std::uint32_t tilesY = (mipExtent(m_asset.height, mip) + m_asset.svtTileSize - 1) / m_asset.svtTileSize;
    if (tileX >= tilesX || tileY >= tilesY) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    const std::uint32_t index = first + tileY * tilesX + tileX;
    if (index >= m_asset.tiles.size()) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    const CytexSvtTileEntry& t = m_asset.tiles[index];
    return (t.mip == mip && t.layer == layer && t.tileX == tileX && t.tileY == tileY)
               ? index
               : std::numeric_limits<std::uint32_t>::max();
}

Status CytexReader::verifyContentHash() {
    CYTEXYR_TRACE_SCOPE("CyTexyr::CytexReader::verifyContentHash");
    if (m_source == nullptr) {
        return Status(StatusCode::invalidArgument, "reader not open");
    }
    std::vector<std::uint8_t> all(static_cast<std::size_t>(m_source->size()));
    CYTEXYR_RETURN_IF_ERROR(m_source->read(0, all.data(), all.size()));
    if (computeCytexContentHash(all) != m_asset.contentHash) {
        return corrupt(".cytex content hash mismatch");
    }
    return Status::success();
}

} // namespace cytexyr
