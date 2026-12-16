#pragma once

#include "cytexyr/core/PixelFormat.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/core/Types.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cytexyr {

struct ImageDesc {
    TextureDimension dimension = TextureDimension::texture2D;
    PixelFormat format = PixelFormat::rgba8Unorm;
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t depth = 1;     ///< > 1 only for texture3D.
    std::uint32_t layers = 1;    ///< Total 2D layers; cubemaps use 6 per cube (face-major order).
    std::uint32_t mipLevels = 1;
    ColorSpace colorSpace = ColorSpace::srgb;
    TextureUsage usage = TextureUsage::albedo;

    friend bool operator==(const ImageDesc&, const ImageDesc&) = default;
};

/// Validates dimensions/layers/mips coherence of a descriptor.
[[nodiscard]] Status validateImageDesc(const ImageDesc& desc);

/// Generic CPU texture: 2D, cubemap, 2D array, cube array or 3D volume with a full or partial
/// mip chain, in any `PixelFormat` (uncompressed or block-compressed). Each subresource
/// (layer, mip) is stored contiguously and tightly packed (row pitch = `surfaceRowPitch`).
class Image {
public:
    Image() = default;
    /// Allocates zero-initialized storage. Call `validateImageDesc` first for untrusted input.
    explicit Image(const ImageDesc& desc);

    [[nodiscard]] static Status create(const ImageDesc& desc, Image& out);

    [[nodiscard]] const ImageDesc& desc() const noexcept {
        return m_desc;
    }
    [[nodiscard]] bool empty() const noexcept {
        return m_subresources.empty();
    }
    [[nodiscard]] PixelFormat format() const noexcept {
        return m_desc.format;
    }
    [[nodiscard]] std::uint32_t width() const noexcept {
        return m_desc.width;
    }
    [[nodiscard]] std::uint32_t height() const noexcept {
        return m_desc.height;
    }
    [[nodiscard]] std::uint32_t depth() const noexcept {
        return m_desc.depth;
    }
    [[nodiscard]] std::uint32_t layers() const noexcept {
        return m_desc.layers;
    }
    [[nodiscard]] std::uint32_t mipLevels() const noexcept {
        return m_desc.mipLevels;
    }
    [[nodiscard]] TextureDimension dimension() const noexcept {
        return m_desc.dimension;
    }
    [[nodiscard]] ColorSpace colorSpace() const noexcept {
        return m_desc.colorSpace;
    }
    [[nodiscard]] TextureUsage usage() const noexcept {
        return m_desc.usage;
    }
    void setColorSpace(ColorSpace cs) noexcept {
        m_desc.colorSpace = cs;
    }
    void setUsage(TextureUsage usage) noexcept {
        m_desc.usage = usage;
    }

    [[nodiscard]] Extent3D mipExtent(std::uint32_t mip) const noexcept {
        return mipExtent3D(Extent3D{m_desc.width, m_desc.height, m_desc.depth}, mip);
    }
    [[nodiscard]] std::size_t subresourceIndex(std::uint32_t layer, std::uint32_t mip) const noexcept {
        return static_cast<std::size_t>(layer) * m_desc.mipLevels + mip;
    }
    [[nodiscard]] std::span<std::uint8_t> data(std::uint32_t layer = 0, std::uint32_t mip = 0) noexcept {
        return m_subresources[subresourceIndex(layer, mip)];
    }
    [[nodiscard]] std::span<const std::uint8_t> data(std::uint32_t layer = 0,
                                                     std::uint32_t mip = 0) const noexcept {
        return m_subresources[subresourceIndex(layer, mip)];
    }
    /// RGBA32F view (valid only when format() == rgba32Float).
    [[nodiscard]] float* pixelsF(std::uint32_t layer = 0, std::uint32_t mip = 0) noexcept {
        return reinterpret_cast<float*>(m_subresources[subresourceIndex(layer, mip)].data());
    }
    [[nodiscard]] const float* pixelsF(std::uint32_t layer = 0, std::uint32_t mip = 0) const noexcept {
        return reinterpret_cast<const float*>(m_subresources[subresourceIndex(layer, mip)].data());
    }
    /// Replaces one subresource (size must match exactly).
    [[nodiscard]] Status setData(std::uint32_t layer, std::uint32_t mip,
                                 std::span<const std::uint8_t> bytes);

    /// Total bytes of all subresources.
    [[nodiscard]] std::uint64_t byteSize() const noexcept;

    /// Keeps only mips [0, mipCount) (no-op when larger).
    void truncateMips(std::uint32_t mipCount);

    /// Resizes the mip chain to `mipCount` levels; new levels are zero-filled.
    void resizeMips(std::uint32_t mipCount);

private:
    ImageDesc m_desc{};
    std::vector<std::vector<std::uint8_t>> m_subresources;
};

/// How 1- and 2-channel sources expand into RGBA during `convertImageFormat`.
enum class ChannelExpand : std::uint8_t {
    gpu,       ///< GPU sampling semantics: R -> (r, 0, 0, 1), RG -> (r, g, 0, 1).
    replicate, ///< Grayscale semantics: R -> (r, r, r, 1), RG -> (r, r, r, g) (gray + alpha).
};

/// Converts between uncompressed formats (u8 / u16 / f16 / f32, 1/2/4 channels, RGBA/BGRA).
/// Values are copied as stored (no transfer function applied); unorm outputs are clamped and
/// rounded to nearest. Color space metadata is preserved. Block formats are rejected (use the
/// Cook block encoder/decoder).
[[nodiscard]] Status convertImageFormat(const Image& src, PixelFormat dstFormat, Image& out,
                                        ChannelExpand expand = ChannelExpand::gpu);

/// Shortcut: converts to rgba32Float.
[[nodiscard]] Status toRgba32f(const Image& src, Image& out,
                               ChannelExpand expand = ChannelExpand::gpu);

/// Bytes of one texel for uncompressed formats.
[[nodiscard]] constexpr std::uint32_t texelBytes(PixelFormat f) noexcept {
    return pixelFormatInfo(f).compressed ? 0u : pixelFormatInfo(f).bytesPerBlock;
}

} // namespace cytexyr
