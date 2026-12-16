#pragma once

#include "cytexyr/cook/BlockEncoder.h"
#include "cytexyr/cook/CytexWriter.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/imageio/Image.h"

#include <cstdint>

namespace cytexyr {

struct SvtBakeSettings {
    std::uint32_t tileSize = 128; ///< Useful texels per tile side: 128 or 256.
    std::uint32_t border = 4;     ///< Border texels per side (4 or 8) for seamless anisotropic filtering.
    bool wrapBorders = false;     ///< Tiling textures: borders wrap around instead of clamping.
    BlockEncodeSettings encode{}; ///< `encode.jobs` parallelizes across tiles (deterministic).
};

/// Number of leading mips stored as SVT tiles: mips whose largest side exceeds `tileSize`.
/// The remaining (smaller) mips form the always-resident mip tail.
[[nodiscard]] std::uint32_t svtTiledMipCount(std::uint32_t width, std::uint32_t height,
                                             std::uint32_t mipCount, std::uint32_t tileSize) noexcept;

/// Cuts every tiled mip of `chain` (rgba32Float, all mips, values already in storage encoding)
/// into (tileSize + 2 * border)^2 tiles - borders copied from the neighboring texels of the same
/// mip (clamped or wrapped at the texture edge) - and encodes each tile to `format`.
/// Tiles are emitted sorted by (layer, mip, tileY, tileX).
[[nodiscard]] Status bakeSvtTiles(const Image& chain, PixelFormat format, const SvtBakeSettings& settings,
                                  CytexSvtPayload& out);

} // namespace cytexyr
