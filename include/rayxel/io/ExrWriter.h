#pragma once

#include "rayxel/core/Status.h"
#include "rayxel/core/Types.h"

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace rayxel::io {

struct ExrChannel {
    std::string name;               // e.g. "R", "Albedo.R", "Normal.X", "CryptoObject00.R"
    std::vector<f32> pixels;        // width * height FLOAT32 scanlines, top-to-bottom
};

struct ExrStringAttribute {
    std::string name;
    std::string value;
};

struct ExrImage {
    u32 width = 0u;
    u32 height = 0u;
    std::vector<ExrChannel> channels;
    std::vector<ExrStringAttribute> stringAttributes;
};

// MurmurHash3_x86_32 hash formatted as Cryptomatte IEEE-754 float ID (matches Psyop / Blender spec)
[[nodiscard]] f32 cryptomatteIdFloat(u32 objectId) noexcept;
[[nodiscard]] std::string cryptomatteManifestJson(std::span<const u32> uniqueObjectIds);

// Writes a standards-compliant OpenEXR 2.0 FLOAT32 multi-channel scanline file, RLE compressed (lossless).
[[nodiscard]] Status writeExrFile(const std::filesystem::path& path, const ExrImage& image);

} // namespace rayxel::io
