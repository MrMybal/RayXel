#pragma once

#include "cytexyr/core/Status.h"
#include "cytexyr/runtime/ReadSource.h"
#include "cytexyr/runtime/TextureAsset.h"

#include <cstdint>
#include <span>
#include <vector>

namespace cytexyr {

/// Decodes stored payloads back to GPU-ready bytes. `storedRaw` needs no decompressor;
/// register one (e.g. a future CyFold::Texture adapter) for other codecs.
class ITileDecompressor {
public:
    virtual ~ITileDecompressor() = default;
    [[nodiscard]] virtual PayloadCodec codec() const noexcept = 0;
    /// `out` is pre-sized to the raw size.
    [[nodiscard]] virtual Status decompress(std::span<const std::uint8_t> stored,
                                            std::span<std::uint8_t> out) = 0;
};

/// Parses header + directory with exactly two range reads (64 bytes, then the directory).
/// Validates magic, version, sizes and every entry range against the source size.
[[nodiscard]] Status readCytexAsset(IReadSource& source, TextureAsset& out);

/// Streaming `.cytex` reader. Every accessor issues exactly one range read
/// (`CyPakyr::ReadRange` friendly) and never reads more than the requested payload.
class CytexReader {
public:
    CytexReader() = default;

    [[nodiscard]] Status open(IReadSource& source, ITileDecompressor* decompressor = nullptr);

    [[nodiscard]] const TextureAsset& asset() const noexcept {
        return m_asset;
    }
    [[nodiscard]] bool isOpen() const noexcept {
        return m_source != nullptr;
    }

    /// Reads the whole contiguous mip tail in one request (always-resident data).
    [[nodiscard]] Status readMipTail(std::vector<std::uint8_t>& tailBlob);
    /// View of one tail subresource inside a blob returned by `readMipTail` (raw codec only).
    [[nodiscard]] std::span<const std::uint8_t> tailSubresource(std::span<const std::uint8_t> tailBlob,
                                                                std::uint32_t layer,
                                                                std::uint32_t mip) const;

    /// Reads (and decompresses) exactly one mip of one layer.
    [[nodiscard]] Status readMip(std::uint32_t layer, std::uint32_t mip, std::vector<std::uint8_t>& out);

    /// Reads exactly one SVT tile (payload = (tile + 2 * border)^2 texels of `format`).
    [[nodiscard]] Status readSvtTile(std::uint32_t tileIndex, std::vector<std::uint8_t>& out);

    /// Index of the tile (mip, layer, x, y), or UINT32_MAX when absent.
    [[nodiscard]] std::uint32_t findSvtTile(std::uint32_t mip, std::uint32_t layer, std::uint32_t tileX,
                                            std::uint32_t tileY) const noexcept;

    /// Re-reads the whole file and checks the XXH64 content hash.
    [[nodiscard]] Status verifyContentHash();

private:
    [[nodiscard]] Status readPayload(std::uint64_t offset, std::uint64_t storedSize, std::uint64_t rawSize,
                                     std::vector<std::uint8_t>& out);

    IReadSource* m_source = nullptr;
    ITileDecompressor* m_decompressor = nullptr;
    TextureAsset m_asset{};
    std::vector<std::uint32_t> m_tileLookupOffsets; // per (layer, mip): first tile index
};

/// XXH64 content hash of a complete `.cytex` image: every byte of the file except the 8-byte
/// hash field itself (bytes [0, 48) followed by bytes [56, end)).
[[nodiscard]] std::uint64_t computeCytexContentHash(std::span<const std::uint8_t> file) noexcept;

} // namespace cytexyr
