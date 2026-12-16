#pragma once

#include "cytexyr/core/PixelFormat.h"
#include "cytexyr/core/Types.h"

#include <cstdint>
#include <vector>

namespace cytexyr {

/// `.cytex` binary layout (little-endian). See docs/BinaryFormat.md.
///
///   [CytexHeader 64 B][CytexLayout 32 B][CytexMipEntry x (layers * mips)][CytexSvtTileEntry x N]
///   [MipTail: every mip >= mipTailFirstLevel of every layer, contiguous, 16 B aligned]
///   [High mips: one 4 KiB aligned range per (mip < mipTailFirstLevel, layer), coarse to fine]
///   [SVT tiles: one 4 KiB aligned range per tile]
inline constexpr char kCytexMagic[8] = {'C', 'Y', 'T', 'E', 'X', 'Y', 'R', '\x01'};
inline constexpr std::uint32_t kCytexHeaderSize = 64;
inline constexpr std::uint32_t kCytexLayoutSize = 32;
inline constexpr std::uint32_t kCytexMipEntrySize = 40;
inline constexpr std::uint32_t kCytexSvtEntrySize = 32;
inline constexpr std::uint32_t kCytexPageAlignment = 4096;
inline constexpr std::uint32_t kCytexTailAlignment = 16;

/// Codec of every stored mip / tile payload (header byte 39).
enum class PayloadCodec : std::uint8_t {
    storedRaw = 0, ///< GPU-ready blocks, byte-identical to the upload data.
    cyFold = 1,    ///< Reserved for CyFold::Texture (GPU decompression in Cyveyl).
    custom = 255,  ///< Application-defined ITileCompressor.
};

enum CytexHeaderFlags : std::uint32_t {
    kCytexFlagSvt = 1u << 0,
};

enum CytexEntryFlags : std::uint16_t {
    kCytexEntryInTail = 1u << 0, ///< Stored inside the contiguous mip tail.
    kCytexEntryTiled = 1u << 1,  ///< SVT level: data lives in tiles, entry has no payload.
};

struct CytexMipEntry {
    std::uint64_t offset = 0;     ///< Absolute file offset of the stored payload.
    std::uint64_t storedSize = 0; ///< Bytes on disk (== rawSize for storedRaw).
    std::uint64_t rawSize = 0;    ///< Bytes after decompression (GPU upload size).
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t depth = 1;
    std::uint16_t mip = 0;
    std::uint16_t flags = 0;
};

struct CytexSvtTileEntry {
    std::uint64_t offset = 0;
    std::uint32_t storedSize = 0;
    std::uint32_t rawSize = 0;
    std::uint16_t mip = 0;
    std::uint16_t layer = 0;
    std::uint16_t tileX = 0;
    std::uint16_t tileY = 0;
    std::uint32_t flags = 0;
};

/// Parsed `.cytex` header + directory: everything a runtime needs to stream mips / tiles
/// without touching pixel data.
struct TextureAsset {
    std::uint16_t versionMajor = 1;
    std::uint16_t versionMinor = 0;
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t depth = 1;
    std::uint32_t layers = 1; ///< Total 2D layers (6 per cube).
    std::uint32_t mipCount = 1;
    std::uint32_t mipTailFirstLevel = 0;
    PixelFormat format = PixelFormat::unknown;
    ColorSpace colorSpace = ColorSpace::linear;
    TextureDimension dimension = TextureDimension::texture2D;
    TextureUsage usage = TextureUsage::generic;
    PayloadCodec codec = PayloadCodec::storedRaw;
    std::uint32_t svtTileSize = 0; ///< 0 for classic textures, 128 / 256 for SVT.
    std::uint32_t svtBorder = 0;
    std::uint32_t flags = 0;
    std::uint64_t contentHash = 0;
    std::uint64_t mipTailOffset = 0;
    std::uint64_t mipTailSize = 0;
    std::uint64_t fileSize = 0;
    std::uint32_t directoryBytes = 0;
    std::vector<CytexMipEntry> mips;  ///< Index = layer * mipCount + mip.
    std::vector<CytexSvtTileEntry> tiles;

    [[nodiscard]] const CytexMipEntry& mipEntry(std::uint32_t layer, std::uint32_t mip) const {
        return mips[static_cast<std::size_t>(layer) * mipCount + mip];
    }
    [[nodiscard]] bool isSvt() const noexcept {
        return svtTileSize != 0;
    }
    [[nodiscard]] bool isInTail(std::uint32_t mip) const noexcept {
        return mip >= mipTailFirstLevel;
    }
    /// Bytes of header + directory (the first read of any `.cytex`).
    [[nodiscard]] std::uint64_t headerAndDirectorySize() const noexcept {
        return kCytexHeaderSize + directoryBytes;
    }
    /// Tile payload side in texels (tile + 2 * border).
    [[nodiscard]] std::uint32_t svtTilePayloadSize() const noexcept {
        return svtTileSize + 2 * svtBorder;
    }
    /// Number of mips stored as SVT tiles (0 for classic textures).
    [[nodiscard]] std::uint32_t svtTiledMipCount() const noexcept {
        return isSvt() ? mipTailFirstLevel : 0u;
    }
};

} // namespace cytexyr
