#pragma once

#include "cytexyr/core/PixelFormat.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/core/Types.h"
#include "cytexyr/runtime/ReadSource.h"

#include <cstdint>
#include <vector>

namespace cytexyr {

enum class ContainerKind : std::uint8_t {
    unknown = 0,
    dds,
    ktx2,
    cytex,
};

/// Identifies a container from its first bytes (needs >= 12 bytes for KTX2, 8 for .cytex).
[[nodiscard]] ContainerKind detectContainerKind(const void* prefix, std::uint64_t size) noexcept;

/// Location of one subresource (one mip of one 2D layer / cube face, all depth slices).
struct ContainerSubresource {
    std::uint32_t layer = 0;
    std::uint32_t mip = 0;
    Extent3D extent{};
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
};

/// Parsed DDS / KTX2 metadata. Pixel data is never read until requested.
struct ContainerInfo {
    ContainerKind kind = ContainerKind::unknown;
    PixelFormat format = PixelFormat::unknown;
    TextureDimension dimension = TextureDimension::texture2D;
    Extent3D extent{};
    std::uint32_t layers = 1; ///< Total 2D layers (6 per cube for cubemaps).
    std::uint32_t mipLevels = 1;
    ColorSpace colorSpace = ColorSpace::linear;
    TextureUsage usage = TextureUsage::generic;
    /// Index = layer * mipLevels + mip.
    std::vector<ContainerSubresource> subresources;
    /// The file declares no alpha: the fourth byte of its 32-bit texels is unused (legacy X8R8G8B8
    /// DDS, often 0). readContainerSubresource() and loadImage() set it to 255; a host that reads
    /// the byte ranges by itself has to do the same.
    bool opaqueAlpha = false;
    /// False when the file does not say its color space (DDS without DX10 header): `colorSpace` is
    /// then only a default, `linear`. loadImage() assumes sRGB for albedo and ui textures.
    bool colorSpaceStated = true;

    [[nodiscard]] const ContainerSubresource& subresource(std::uint32_t layer,
                                                          std::uint32_t mip) const {
        return subresources[static_cast<std::size_t>(layer) * mipLevels + mip];
    }
};

/// Zero-dependency DDS reader (DX10 extension + legacy DXT1/DXT5/ATI1/ATI2/BC4/BC5, float and
/// RGBA8/BGRA8/L8 masks). Reads only the header (<= 148 bytes).
[[nodiscard]] Status readDdsInfo(IReadSource& source, ContainerInfo& out);

/// Zero-dependency KTX2 reader (no supercompression). Reads header, level index, DFD and
/// key/value data only. Honors the "CyTexyr.colorSpace" / "CyTexyr.usage" keys.
[[nodiscard]] Status readKtx2Info(IReadSource& source, ContainerInfo& out);

/// Detects DDS or KTX2 and parses it.
[[nodiscard]] Status readContainerInfo(IReadSource& source, ContainerInfo& out);

/// Reads exactly one subresource (single range request).
[[nodiscard]] Status readContainerSubresource(IReadSource& source, const ContainerInfo& info,
                                              std::uint32_t layer, std::uint32_t mip,
                                              std::vector<std::uint8_t>& out);

} // namespace cytexyr
