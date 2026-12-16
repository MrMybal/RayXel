#pragma once

#include "cytexyr/core/Status.h"
#include "cytexyr/imageio/Image.h"

#include <cstdint>

namespace cytexyr {

/// One output channel of a packed texture: a channel of a source image, or a constant.
struct ChannelSource {
    const Image* image = nullptr; ///< nullptr -> `constant`.
    std::uint8_t channel = 0;     ///< 0 = R, 1 = G, 2 = B, 3 = A (GPU expansion rules for 1/2-ch).
    float constant = 0.0f;
    bool invert = false;          ///< v -> 1 - v (e.g. smoothness -> roughness, gloss maps).
};

struct ChannelPackDesc {
    ChannelSource r;
    ChannelSource g;
    ChannelSource b;
    ChannelSource a{nullptr, 0, 1.0f, false};
    ColorSpace colorSpace = ColorSpace::data;
    TextureUsage usage = TextureUsage::ormMetallicRoughness;
};

/// Packs channels of up to four images (mip 0, layer 0; all the same size) into one rgba32Float
/// image. Values are taken as stored (no transfer function), as is standard for data maps.
[[nodiscard]] Status packChannels(const ChannelPackDesc& desc, Image& out);

/// ORM convention: R = ambient occlusion, G = roughness, B = metallic, A = 1.
/// Missing inputs default to AO = 1, roughness = 1, metallic = 0.
[[nodiscard]] Status packOrm(const Image* ambientOcclusion, const Image* roughness,
                             const Image* metallic, Image& out);

/// Channel selectors for `swizzleChannels`.
enum class Swizzle : std::uint8_t { r = 0, g = 1, b = 2, a = 3, zero = 4, one = 5 };

/// In-place swizzle of an rgba32Float image (all subresources).
[[nodiscard]] Status swizzleChannels(Image& image, Swizzle r, Swizzle g, Swizzle b, Swizzle a);

/// rgb *= a (rgba32Float, all subresources).
[[nodiscard]] Status premultiplyAlpha(Image& image);
/// rgb /= a where a > 0.
[[nodiscard]] Status unpremultiplyAlpha(Image& image);

} // namespace cytexyr
