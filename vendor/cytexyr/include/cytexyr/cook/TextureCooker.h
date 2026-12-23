#pragma once

#include "cytexyr/cook/BlockEncoder.h"
#include "cytexyr/cook/CytexWriter.h"
#include "cytexyr/core/JobSystem.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/core/Types.h"
#include "cytexyr/imageio/Image.h"
#include "cytexyr/process/MipGenerator.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace cytexyr {

struct TexCookSettings {
    TargetPlatform platform = TargetPlatform::pc;
    /// Output format. `unknown` selects one from the usage and platform (see selectTextureFormat).
    PixelFormat format = PixelFormat::unknown;
    EncodeQuality quality = EncodeQuality::normal;

    bool generateMips = true;
    MipSettings mips{}; ///< `normalMap` is forced on for TextureUsage::normalMap.

    /// Output color space. When `overrideColorSpace` is false: color usages (albedo, ui) are
    /// stored sRGB for 8-bit / BCn / ASTC LDR formats, HDR environments stay scene-linear in
    /// their source primaries, data usages are stored as is.
    bool overrideColorSpace = false;
    ColorSpace colorSpace = ColorSpace::srgb;

    /// Downscale (Kaiser) so the largest side is <= maxDimension (0 = keep size).
    std::uint32_t maxDimension = 0;

    /// `.cytex` options.
    std::uint32_t mipTailMaxDimension = 64;
    /// SVT tiles: 0 (classic texture), 128 or 256. Border: 4 or 8 texels.
    std::uint32_t svtTileSize = 0;
    std::uint32_t svtBorder = 4;
    ITileCompressor* compressor = nullptr;

    IJobSystem* jobs = nullptr; ///< Used everywhere; results never depend on it.
};

/// Cooked texture: GPU-ready subresources plus the optional SVT tile set.
struct CookedTexture {
    /// Every layer / mip in the final format, those stored as SVT tiles included (their blocks are
    /// copied from the tiles, not encoded a second time).
    Image image;
    CytexSvtPayload svt; ///< Empty unless svtTileSize != 0.
};

/// Automatic format for a usage on a platform:
///   PC:      albedo/ui -> BC7 sRGB, normal -> BC5, ORM/generic -> BC7, HDR -> BC6H UF16,
///            mask/roughness -> BC4, LUT 3D -> RGBA16F.
///   Mobile:  ASTC 4x4 (sRGB / UNORM / HDR) when the ASTC backend is built, otherwise
///            uncompressed RGBA8 / RGBA16F fallbacks.
[[nodiscard]] PixelFormat selectTextureFormat(TextureUsage usage, TargetPlatform platform,
                                              bool astcAvailable = isAstcEncoderAvailable()) noexcept;

/// Full pipeline: convert to linear float -> optional downscale -> mips (linear) -> transfer
/// encode (-> SVT bake) -> block encode. Deterministic for any job system.
[[nodiscard]] Status cookTexture(const Image& source, const TexCookSettings& settings, CookedTexture& out);

/// Cooks and serializes to `.cytex`.
[[nodiscard]] Status cookToCytex(const Image& source, const TexCookSettings& settings,
                                 std::vector<std::uint8_t>& out);
/// Cooks and serializes to KTX2 (SVT tiles are not representable in KTX2 and are ignored).
[[nodiscard]] Status cookToKtx2(const Image& source, const TexCookSettings& settings,
                                std::vector<std::uint8_t>& out);

/// Writes an already cooked texture (`.cytex`).
[[nodiscard]] Status writeCookedCytex(const CookedTexture& cooked, const TexCookSettings& settings,
                                      std::vector<std::uint8_t>& out);

} // namespace cytexyr
