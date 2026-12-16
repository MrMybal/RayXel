#pragma once

#include "cytexyr/core/JobSystem.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/imageio/Image.h"
#include "cytexyr/runtime/TextureAsset.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cytexyr {

/// Payload compressor plugged into the `.cytex` writer. Every mip / SVT tile is compressed
/// independently, so readers can still fetch a single range. Today CyTexyr ships
/// `StoredRawCompressor`; a `CyFold::Texture` adapter only has to implement this interface
/// (codec = PayloadCodec::cyFold) and the matching `ITileDecompressor` on the runtime side.
class ITileCompressor {
public:
    virtual ~ITileCompressor() = default;
    [[nodiscard]] virtual PayloadCodec codec() const noexcept = 0;
    /// Must be deterministic and thread-safe (called concurrently for different payloads).
    [[nodiscard]] virtual Status compress(std::span<const std::uint8_t> raw, std::vector<std::uint8_t>& out) = 0;
};

/// Identity codec: payloads are stored as GPU-ready blocks.
class StoredRawCompressor final : public ITileCompressor {
public:
    [[nodiscard]] PayloadCodec codec() const noexcept override {
        return PayloadCodec::storedRaw;
    }
    [[nodiscard]] Status compress(std::span<const std::uint8_t> raw, std::vector<std::uint8_t>& out) override {
        out.assign(raw.begin(), raw.end());
        return Status::success();
    }
};

/// One baked SVT tile (payload = (tileSize + 2 * border)^2 texels, block-compressed).
struct CytexSvtTileData {
    std::uint16_t mip = 0;
    std::uint16_t layer = 0;
    std::uint16_t tileX = 0;
    std::uint16_t tileY = 0;
    std::vector<std::uint8_t> bytes;
};

/// SVT section of a `.cytex`. Mips [0, tiledMipCount) are stored only as tiles; the remaining
/// mips form the always-resident mip tail. Tiles must be sorted by (layer, mip, tileY, tileX).
struct CytexSvtPayload {
    std::uint32_t tileSize = 0;
    std::uint32_t border = 0;
    std::uint32_t tiledMipCount = 0;
    std::vector<CytexSvtTileData> tiles;
};

struct CytexWriteOptions {
    /// Mips whose largest dimension is <= this value go to the contiguous mip tail.
    std::uint32_t mipTailMaxDimension = 64;
    ITileCompressor* compressor = nullptr; ///< nullptr -> stored raw.
    IJobSystem* jobs = nullptr;            ///< Parallel payload compression (deterministic).
};

/// First mip stored in the tail for a classic (non-SVT) texture.
[[nodiscard]] std::uint32_t computeMipTailFirstLevel(std::uint32_t width, std::uint32_t height,
                                                     std::uint32_t depth, std::uint32_t mipCount,
                                                     std::uint32_t mipTailMaxDimension) noexcept;

/// Serializes `image` (any format, all layers / mips) into a deterministic `.cytex`:
/// identical inputs and options always produce identical bytes, for any job system.
[[nodiscard]] Status writeCytex(const Image& image, const CytexWriteOptions& options,
                                std::vector<std::uint8_t>& out, const CytexSvtPayload* svt = nullptr);

[[nodiscard]] Status writeCytexFile(const std::filesystem::path& path, const Image& image,
                                    const CytexWriteOptions& options, const CytexSvtPayload* svt = nullptr);

} // namespace cytexyr
