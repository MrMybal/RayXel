#include "cytexyr/core/PixelFormat.h"
#include "cytexyr/core/Status.h"
#include "cytexyr/core/Types.h"
#include "cytexyr/core/Version.h"

#include <cstring>

#define CYTEXYR_STR2(x) #x
#define CYTEXYR_STR(x) CYTEXYR_STR2(x)

namespace cytexyr {

LibraryVersion libraryVersion() noexcept {
    return LibraryVersion{};
}

const char* versionString() noexcept {
    return CYTEXYR_STR(CYTEXYR_VERSION_MAJOR) "." CYTEXYR_STR(CYTEXYR_VERSION_MINOR) "." CYTEXYR_STR(
        CYTEXYR_VERSION_PATCH);
}

const char* statusCodeName(StatusCode code) noexcept {
    switch (code) {
    case StatusCode::ok:
        return "ok";
    case StatusCode::invalidArgument:
        return "invalid_argument";
    case StatusCode::unsupported:
        return "unsupported";
    case StatusCode::ioError:
        return "io_error";
    case StatusCode::corruptData:
        return "corrupt_data";
    case StatusCode::outOfRange:
        return "out_of_range";
    case StatusCode::outOfMemory:
        return "out_of_memory";
    case StatusCode::notFound:
        return "not_found";
    case StatusCode::internalError:
        return "internal_error";
    }
    return "unknown";
}

const char* colorSpaceName(ColorSpace cs) noexcept {
    switch (cs) {
    case ColorSpace::linear:
        return "linear";
    case ColorSpace::srgb:
        return "srgb";
    case ColorSpace::acesCg:
        return "acescg";
    case ColorSpace::rec2020:
        return "rec2020";
    case ColorSpace::displayP3:
        return "display_p3";
    case ColorSpace::displayP3Linear:
        return "display_p3_linear";
    case ColorSpace::data:
        return "data";
    }
    return "unknown";
}

bool parseColorSpaceName(const char* name, ColorSpace& out) noexcept {
    if (name == nullptr) {
        return false;
    }
    for (std::uint8_t v = 0; v <= static_cast<std::uint8_t>(ColorSpace::data); ++v) {
        if (std::strcmp(name, colorSpaceName(static_cast<ColorSpace>(v))) == 0) {
            out = static_cast<ColorSpace>(v);
            return true;
        }
    }
    return false;
}

bool parseTextureUsageName(const char* name, TextureUsage& out) noexcept {
    if (name == nullptr) {
        return false;
    }
    for (std::uint8_t v = 0; v <= static_cast<std::uint8_t>(TextureUsage::generic); ++v) {
        if (std::strcmp(name, textureUsageName(static_cast<TextureUsage>(v))) == 0) {
            out = static_cast<TextureUsage>(v);
            return true;
        }
    }
    return false;
}

const char* textureDimensionName(TextureDimension d) noexcept {
    switch (d) {
    case TextureDimension::texture2D:
        return "2d";
    case TextureDimension::textureCube:
        return "cube";
    case TextureDimension::texture2DArray:
        return "2d_array";
    case TextureDimension::textureCubeArray:
        return "cube_array";
    case TextureDimension::texture3D:
        return "3d";
    }
    return "unknown";
}

const char* textureUsageName(TextureUsage u) noexcept {
    switch (u) {
    case TextureUsage::albedo:
        return "albedo";
    case TextureUsage::normalMap:
        return "normal";
    case TextureUsage::ormMetallicRoughness:
        return "orm";
    case TextureUsage::hdrEnvironment:
        return "hdr_environment";
    case TextureUsage::mask:
        return "mask";
    case TextureUsage::ui:
        return "ui";
    case TextureUsage::lut3D:
        return "lut3d";
    case TextureUsage::roughness:
        return "roughness";
    case TextureUsage::generic:
        return "generic";
    }
    return "unknown";
}

const char* pixelFormatName(PixelFormat format) noexcept {
    return pixelFormatInfo(format).name;
}

PixelFormat pixelFormatFromName(const char* name) noexcept {
    if (name == nullptr) {
        return PixelFormat::unknown;
    }
    for (std::size_t i = 1; i < pixelFormatCount(); ++i) {
        if (std::strcmp(pixelFormatInfoAt(i).name, name) == 0) {
            return pixelFormatInfoAt(i).format;
        }
    }
    return PixelFormat::unknown;
}

} // namespace cytexyr
