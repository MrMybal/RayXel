#pragma once

#include "cytexyr/core/PixelFormat.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cytexyr::detail {

/// Copies the useful texels of an encoded SVT tile (its border left out) to their place in the
/// encoded surface of the mip. `tileSize` and `border` are multiples of the block size.
inline void copySvtTileInterior(const PixelFormatInfo& info, std::uint32_t tileSize, std::uint32_t border,
                                std::uint32_t mipWidth, std::uint32_t mipHeight, std::uint32_t tileX,
                                std::uint32_t tileY, const std::uint8_t* tile, std::uint8_t* mip) noexcept {
    const std::uint32_t mipBlocksX = blockCount(mipWidth, info.blockWidth);
    const std::uint32_t mipBlocksY = blockCount(mipHeight, info.blockHeight);
    const std::uint32_t tileBlocksX = blockCount(tileSize + 2 * border, info.blockWidth);
    const std::uint32_t originX = tileX * (tileSize / info.blockWidth);
    const std::uint32_t originY = tileY * (tileSize / info.blockHeight);
    const std::uint32_t rows = std::min(tileSize / info.blockHeight, mipBlocksY - originY);
    const std::uint32_t columns = std::min(tileSize / info.blockWidth, mipBlocksX - originX);
    for (std::uint32_t y = 0; y < rows; ++y) {
        const std::size_t from = static_cast<std::size_t>(border / info.blockHeight + y) * tileBlocksX + border / info.blockWidth;
        const std::size_t to = static_cast<std::size_t>(originY + y) * mipBlocksX + originX;
        std::memcpy(mip + to * info.bytesPerBlock, tile + from * info.bytesPerBlock,
                    static_cast<std::size_t>(columns) * info.bytesPerBlock);
    }
}

} // namespace cytexyr::detail
