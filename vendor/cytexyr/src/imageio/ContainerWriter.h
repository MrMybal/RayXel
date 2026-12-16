#pragma once

#include "cytexyr/imageio/Image.h"
#include "cytexyr/runtime/Ktx2DdsReader.h"

#include <cstdint>
#include <vector>

namespace cytexyr::detail {

/// KTX2 (no supercompression): DFD + CyTexyr key/values, levels stored smallest first.
[[nodiscard]] Status writeKtx2(const Image& image, std::vector<std::uint8_t>& out);
/// DDS with the DX10 extension header (any DXGI-mappable format, arrays, cubes, volumes).
[[nodiscard]] Status writeDds(const Image& image, std::vector<std::uint8_t>& out);
/// Builds an `Image` from a parsed DDS / KTX2 container.
[[nodiscard]] Status imageFromContainer(IReadSource& source, const ContainerInfo& info, Image& out);
/// Builds an `Image` (every layer / mip, SVT levels re-assembled from their tiles) from a `.cytex`.
[[nodiscard]] Status imageFromCytex(IReadSource& source, Image& out);

} // namespace cytexyr::detail
