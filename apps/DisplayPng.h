#pragma once

#include "rayxel/render/RenderSession.h"
#include <cytexyr/imageio/ImageCodec.h>
#include <string>
#include <vector>

namespace rayxel::app {
inline bool saveDisplayPng(render::RenderSession& session, u32 width, u32 height, const std::string& path,
                           bool interpolated = false) {
    cytexyr::ImageDesc desc{};
    desc.width = width;
    desc.height = height;
    cytexyr::Image image(desc);
    std::vector<u8> rgba;
    const auto status = interpolated ? session.readInterpolatedRgba8(rgba) : session.readDisplayRgba8(rgba);
    return status && image.setData(0, 0, rgba) && cytexyr::saveImage(path, image);
}
} // namespace rayxel::app
