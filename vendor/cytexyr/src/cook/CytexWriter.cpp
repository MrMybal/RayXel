#include "cytexyr/cook/CytexWriter.h"
#include "detail/Trace.h"

#include "cytexyr/core/Version.h"

#include "cytexyr/imageio/ImageCodec.h"
#include "cytexyr/runtime/CytexReader.h"
#include "detail/Binary.h"

#include <algorithm>
#include <cstring>

namespace cytexyr {

using namespace detail;

std::uint32_t computeMipTailFirstLevel(std::uint32_t width, std::uint32_t height, std::uint32_t depth,
                                       std::uint32_t mipCount, std::uint32_t mipTailMaxDimension) noexcept {
    for (std::uint32_t m = 0; m < mipCount; ++m) {
        const std::uint32_t w = mipExtent(width, m);
        const std::uint32_t h = mipExtent(height, m);
        const std::uint32_t d = mipExtent(depth, m);
        if (std::max({w, h, d}) <= mipTailMaxDimension) {
            return m;
        }
    }
    return mipCount;
}

Status writeCytex(const Image& image, const CytexWriteOptions& options, std::vector<std::uint8_t>& out,
                  const CytexSvtPayload* svt) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::writeCytex");
    CYTEXYR_RETURN_IF_ERROR(validateImageDesc(image.desc()));
    const ImageDesc& d = image.desc();
    if (d.mipLevels > 0xFFFFu) {
        return Status(StatusCode::invalidArgument, "too many mips");
    }
    StoredRawCompressor raw;
    ITileCompressor& codec = options.compressor != nullptr ? *options.compressor : raw;
    const bool hasSvt = svt != nullptr && svt->tileSize != 0;
    std::uint32_t tailFirst = 0;
    if (hasSvt) {
        if (svt->tiledMipCount > d.mipLevels || svt->tileSize % 4 != 0 || svt->border % 4 != 0 ||
            svt->tileSize > 4096 || svt->border > 64) {
            return Status(StatusCode::invalidArgument, "invalid SVT payload parameters");
        }
        if (d.dimension == TextureDimension::texture3D) {
            return Status(StatusCode::unsupported, "SVT is not supported for 3D textures");
        }
        tailFirst = svt->tiledMipCount;
        const std::uint32_t payloadTexels = svt->tileSize + 2 * svt->border;
        const std::uint64_t tileBytes = surfaceByteSize(d.format, payloadTexels, payloadTexels);
        for (std::size_t i = 0; i < svt->tiles.size(); ++i) {
            const CytexSvtTileData& t = svt->tiles[i];
            if (t.mip >= svt->tiledMipCount || t.layer >= d.layers || t.bytes.size() != tileBytes) {
                return Status(StatusCode::invalidArgument, "invalid SVT tile");
            }
            if (i > 0) {
                const CytexSvtTileData& p = svt->tiles[i - 1];
                const auto key = [](const CytexSvtTileData& x) {
                    return (static_cast<std::uint64_t>(x.layer) << 48) | (static_cast<std::uint64_t>(x.mip) << 32) |
                           (static_cast<std::uint64_t>(x.tileY) << 16) | x.tileX;
                };
                if (key(p) >= key(t)) {
                    return Status(StatusCode::invalidArgument, "SVT tiles must be sorted (layer, mip, y, x)");
                }
            }
        }
    } else {
        tailFirst = computeMipTailFirstLevel(d.width, d.height, d.depth, d.mipLevels, options.mipTailMaxDimension);
    }

    // Compress every payload (parallel, deterministic: fixed slots).
    const std::uint32_t mipEntries = d.layers * d.mipLevels;
    const std::uint32_t tileEntries = hasSvt ? static_cast<std::uint32_t>(svt->tiles.size()) : 0u;
    std::vector<std::vector<std::uint8_t>> stored(mipEntries + tileEntries);
    std::vector<Status> statuses(mipEntries + tileEntries);
    IJobSystem& js = options.jobs != nullptr ? *options.jobs : serialJobSystem();
    js.parallelFor(mipEntries + tileEntries, [&](std::uint32_t i) {
        if (i < mipEntries) {
            const std::uint32_t layer = i / d.mipLevels;
            const std::uint32_t mip = i % d.mipLevels;
            if (hasSvt && mip < tailFirst) {
                return; // tiled level: no mip payload
            }
            statuses[i] = codec.compress(image.data(layer, mip), stored[i]);
        } else {
            statuses[i] = codec.compress(svt->tiles[i - mipEntries].bytes, stored[i]);
        }
    });
    for (const Status& s : statuses) {
        CYTEXYR_RETURN_IF_ERROR(s);
    }

    const std::uint64_t directoryBytes = kCytexLayoutSize + static_cast<std::uint64_t>(mipEntries) * kCytexMipEntrySize +
                                         static_cast<std::uint64_t>(tileEntries) * kCytexSvtEntrySize;
    // Lay out the file.
    std::vector<std::uint64_t> mipOffset(mipEntries, 0);
    std::vector<std::uint64_t> tileOffset(tileEntries, 0);
    std::uint64_t cursor = alignUp(kCytexHeaderSize + directoryBytes, kCytexTailAlignment);
    const std::uint64_t tailOffset = cursor;
    for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
        for (std::uint32_t mip = tailFirst; mip < d.mipLevels; ++mip) {
            const std::uint32_t i = layer * d.mipLevels + mip;
            cursor = alignUp(cursor, kCytexTailAlignment);
            mipOffset[i] = cursor;
            cursor += stored[i].size();
        }
    }
    const std::uint64_t tailSize = cursor - tailOffset;
    if (!hasSvt) {
        for (std::uint32_t mip = tailFirst; mip-- > 0;) { // coarse -> fine
            for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
                const std::uint32_t i = layer * d.mipLevels + mip;
                cursor = alignUp(cursor, kCytexPageAlignment);
                mipOffset[i] = cursor;
                cursor += stored[i].size();
            }
        }
    }
    for (std::uint32_t t = 0; t < tileEntries; ++t) {
        cursor = alignUp(cursor, kCytexPageAlignment);
        tileOffset[t] = cursor;
        cursor += stored[mipEntries + t].size();
    }
    const std::uint64_t fileSize = cursor;

    ByteWriter w;
    w.bytes.reserve(static_cast<std::size_t>(fileSize));
    w.raw(kCytexMagic, 8);
    w.u16(CYTEXYR_FORMAT_VERSION_MAJOR);
    w.u16(CYTEXYR_FORMAT_VERSION_MINOR);
    w.u32(d.width);
    w.u32(d.height);
    w.u32(d.depth);
    w.u32(d.layers);
    w.u16(static_cast<std::uint16_t>(d.mipLevels));
    w.u16(static_cast<std::uint16_t>(tailFirst));
    w.u32(static_cast<std::uint32_t>(d.format));
    w.u8(static_cast<std::uint8_t>(d.colorSpace));
    w.u8(static_cast<std::uint8_t>(d.dimension));
    w.u8(static_cast<std::uint8_t>(d.usage));
    w.u8(static_cast<std::uint8_t>(codec.codec()));
    w.u16(static_cast<std::uint16_t>(hasSvt ? svt->tileSize : 0u));
    w.u16(static_cast<std::uint16_t>(hasSvt ? svt->border : 0u));
    w.u32(tileEntries);
    w.u64(0); // content hash, patched below
    w.u32(static_cast<std::uint32_t>(directoryBytes));
    w.u32(hasSvt ? static_cast<std::uint32_t>(kCytexFlagSvt) : 0u);
    // Layout block.
    w.u64(tailOffset);
    w.u64(tailSize);
    w.u64(fileSize);
    w.u32(mipEntries);
    w.u32(tileEntries);
    for (std::uint32_t layer = 0; layer < d.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < d.mipLevels; ++mip) {
            const std::uint32_t i = layer * d.mipLevels + mip;
            const Extent3D e = image.mipExtent(mip);
            const bool tiled = hasSvt && mip < tailFirst;
            w.u64(tiled ? 0u : mipOffset[i]);
            w.u64(stored[i].size());
            w.u64(tiled ? 0u : image.data(layer, mip).size());
            w.u32(e.width);
            w.u32(e.height);
            w.u32(e.depth);
            w.u16(static_cast<std::uint16_t>(mip));
            w.u16(static_cast<std::uint16_t>((mip >= tailFirst ? kCytexEntryInTail : 0u) | (tiled ? kCytexEntryTiled : 0u)));
        }
    }
    for (std::uint32_t t = 0; t < tileEntries; ++t) {
        const CytexSvtTileData& tile = svt->tiles[t];
        w.u64(tileOffset[t]);
        w.u32(static_cast<std::uint32_t>(stored[mipEntries + t].size()));
        w.u32(static_cast<std::uint32_t>(tile.bytes.size()));
        w.u16(tile.mip);
        w.u16(tile.layer);
        w.u16(tile.tileX);
        w.u16(tile.tileY);
        w.u32(0);
        w.u32(0);
    }
    // Payloads in offset order.
    struct Item {
        std::uint64_t offset;
        const std::vector<std::uint8_t>* bytes;
    };
    std::vector<Item> items;
    for (std::uint32_t i = 0; i < mipEntries; ++i) {
        if (!(hasSvt && (i % d.mipLevels) < tailFirst)) {
            items.push_back({mipOffset[i], &stored[i]});
        }
    }
    for (std::uint32_t t = 0; t < tileEntries; ++t) {
        items.push_back({tileOffset[t], &stored[mipEntries + t]});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.offset < b.offset; });
    for (const Item& it : items) {
        w.zeros(static_cast<std::size_t>(it.offset - w.size()));
        w.raw(it.bytes->data(), it.bytes->size());
    }
    w.zeros(static_cast<std::size_t>(fileSize - w.size()));
    w.patchU64(48, computeCytexContentHash(w.bytes));
    out = std::move(w.bytes);
    CYTEXYR_TRACE_VALUE(outputBytes, out.size());
    return Status::success();
}

Status writeCytexFile(const std::filesystem::path& path, const Image& image, const CytexWriteOptions& options,
                      const CytexSvtPayload* svt) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::writeCytexFile");
    std::vector<std::uint8_t> bytes;
    CYTEXYR_RETURN_IF_ERROR(writeCytex(image, options, bytes, svt));
    return writeFileBytes(path, bytes);
}

} // namespace cytexyr
