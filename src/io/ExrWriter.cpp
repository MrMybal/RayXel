#include "rayxel/io/ExrWriter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace rayxel::io {

namespace {

u32 murmur3_32(const void* data, std::size_t len, u32 seed = 0u) noexcept {
    const auto* bytes = static_cast<const u8*>(data);
    const std::size_t nblocks = len / 4u;
    u32 h1 = seed;
    constexpr u32 c1 = 0xcc9e2d51u;
    constexpr u32 c2 = 0x1b873593u;

    auto rotl32 = [](u32 x, int r) noexcept -> u32 {
        return (x << r) | (x >> (32 - r));
    };

    for (std::size_t i = 0u; i < nblocks; ++i) {
        u32 k1 = 0u;
        std::memcpy(&k1, bytes + i * 4u, 4u);
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        h1 ^= k1;
        h1 = rotl32(h1, 13);
        h1 = h1 * 5u + 0xe6546b64u;
    }

    const u8* tail = bytes + nblocks * 4u;
    u32 k1 = 0u;
    switch (len & 3u) {
    case 3: k1 ^= static_cast<u32>(tail[2]) << 16u; [[fallthrough]];
    case 2: k1 ^= static_cast<u32>(tail[1]) << 8u; [[fallthrough]];
    case 1:
        k1 ^= static_cast<u32>(tail[0]);
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        h1 ^= k1;
        break;
    default: break;
    }

    h1 ^= static_cast<u32>(len);
    h1 ^= h1 >> 16u;
    h1 *= 0x85ebca6bu;
    h1 ^= h1 >> 13u;
    h1 *= 0xc2b2ae35u;
    h1 ^= h1 >> 16u;
    return h1;
}

f32 hashToCryptomatteFloat(u32 hash) noexcept {
    // Psyop Cryptomatte spec: avoid NaN/Inf/denormals by clamping exponent to [1, 254]
    const u32 signAndMantissa = hash & 0x807fffffu;
    u32 exponent = (hash >> 23u) & 0xFFu;
    if (exponent == 0u || exponent == 255u) {
        exponent ^= 1u;
    }
    const u32 bits = (exponent << 23u) | signAndMantissa;
    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

class ByteWriter {
public:
    void u8Val(u8 v) { buf_.push_back(v); }
    void i32Val(i32 v) { raw(&v, 4u); }
    void u32Val(u32 v) { raw(&v, 4u); }
    void u64Val(u64 v) { raw(&v, 8u); }
    void f32Val(f32 v) { raw(&v, 4u); }
    void cstr(const std::string& s) {
        raw(s.data(), s.size());
        u8Val(0u);
    }
    void raw(const void* p, std::size_t n) {
        const auto* b = static_cast<const u8*>(p);
        buf_.insert(buf_.end(), b, b + n);
    }
    void writeAttrHeader(const std::string& name, const std::string& type, i32 size) {
        cstr(name);
        cstr(type);
        i32Val(size);
    }
    [[nodiscard]] const std::vector<u8>& data() const noexcept { return buf_; }
    [[nodiscard]] std::size_t size() const noexcept { return buf_.size(); }

private:
    std::vector<u8> buf_;
};

} // namespace

f32 cryptomatteIdFloat(u32 objectId) noexcept {
    if (objectId == 0u) return 0.0f;
    const std::string name = "object_" + std::to_string(objectId);
    return hashToCryptomatteFloat(murmur3_32(name.data(), name.size()));
}

std::string cryptomatteManifestJson(std::span<const u32> uniqueObjectIds) {
    std::ostringstream oss;
    oss << "{";
    bool first = true;
    for (u32 id : uniqueObjectIds) {
        if (id == 0u) continue;
        if (!first) oss << ",";
        first = false;
        const std::string name = "object_" + std::to_string(id);
        const u32 bits = murmur3_32(name.data(), name.size());
        oss << "\"" << name << "\":\"" << std::hex << std::setw(8) << std::setfill('0') << bits << std::dec << "\"";
    }
    oss << "}";
    return oss.str();
}

Status writeExrFile(const std::filesystem::path& path, const ExrImage& image) {
    if (image.width == 0u || image.height == 0u || image.channels.empty()) {
        return Status::error(StatusCode::InvalidArgument, "ExrImage must have non-zero size and >= 1 channel");
    }
    const std::size_t numPixels = static_cast<std::size_t>(image.width) * image.height;
    for (const auto& ch : image.channels) {
        if (ch.name.empty() || ch.pixels.size() != numPixels) {
            return Status::error(StatusCode::InvalidArgument,
                                 "ExrChannel '" + ch.name + "' has invalid name or pixel count");
        }
    }

    // OpenEXR requires channels sorted lexicographically by name
    std::vector<const ExrChannel*> sorted;
    sorted.reserve(image.channels.size());
    for (const auto& ch : image.channels) sorted.push_back(&ch);
    std::sort(sorted.begin(), sorted.end(), [](const ExrChannel* a, const ExrChannel* b) {
        return a->name < b->name;
    });

    ByteWriter hdr;
    // Magic (20000630 = 0x76 0x2f 0x31 0x01) + version 2 (single-part scanline)
    hdr.u32Val(20000630u);
    hdr.u32Val(2u);

    // channels attribute
    {
        ByteWriter chBuf;
        for (const ExrChannel* ch : sorted) {
            chBuf.cstr(ch->name);
            chBuf.i32Val(2); // FLOAT (32-bit IEEE 754)
            chBuf.u8Val(0u); // pLinear
            chBuf.u8Val(0u); chBuf.u8Val(0u); chBuf.u8Val(0u); // reserved[3]
            chBuf.i32Val(1); // xSampling
            chBuf.i32Val(1); // ySampling
        }
        chBuf.u8Val(0u); // channel list terminator
        hdr.writeAttrHeader("channels", "chlist", static_cast<i32>(chBuf.size()));
        hdr.raw(chBuf.data().data(), chBuf.size());
    }

    // compression = NO_COMPRESSION (0)
    hdr.writeAttrHeader("compression", "compression", 1);
    hdr.u8Val(0u);

    // dataWindow & displayWindow (box2i: xMin, yMin, xMax, yMax inclusive)
    auto writeBox2i = [&](const std::string& attrName) {
        hdr.writeAttrHeader(attrName, "box2i", 16);
        hdr.i32Val(0);
        hdr.i32Val(0);
        hdr.i32Val(static_cast<i32>(image.width) - 1);
        hdr.i32Val(static_cast<i32>(image.height) - 1);
    };
    writeBox2i("dataWindow");
    writeBox2i("displayWindow");

    // lineOrder = INCREASING_Y (0)
    hdr.writeAttrHeader("lineOrder", "lineOrder", 1);
    hdr.u8Val(0u);

    // pixelAspectRatio = 1.0
    hdr.writeAttrHeader("pixelAspectRatio", "float", 4);
    hdr.f32Val(1.0f);

    // screenWindowCenter = (0, 0)
    hdr.writeAttrHeader("screenWindowCenter", "v2f", 8);
    hdr.f32Val(0.0f);
    hdr.f32Val(0.0f);

    // screenWindowWidth = 1.0
    hdr.writeAttrHeader("screenWindowWidth", "float", 4);
    hdr.f32Val(1.0f);

    // Custom string attributes (e.g. writer, cryptomatte metadata)
    for (const auto& attr : image.stringAttributes) {
        hdr.writeAttrHeader(attr.name, "string", static_cast<i32>(attr.value.size()));
        hdr.raw(attr.value.data(), attr.value.size());
    }

    // End of header
    hdr.u8Val(0u);

    const u64 offsetTableOffset = static_cast<u64>(hdr.size());
    const u64 offsetTableBytes = static_cast<u64>(image.height) * sizeof(u64);
    const u64 scanlineDataBytes = static_cast<u64>(sorted.size()) * image.width * sizeof(f32);
    const u64 scanlineBlockBytes = 8ull + scanlineDataBytes; // int32 y + int32 pixelDataSize + raw

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::error(StatusCode::IoError, "Failed to open EXR output file: " + path.string());
    }

    out.write(reinterpret_cast<const char*>(hdr.data().data()), static_cast<std::streamsize>(hdr.size()));

    // Scanline offset table
    u64 curOff = offsetTableOffset + offsetTableBytes;
    for (u32 y = 0u; y < image.height; ++y) {
        out.write(reinterpret_cast<const char*>(&curOff), sizeof(curOff));
        curOff += scanlineBlockBytes;
    }

    // Scanline blocks (each block: y, byteSize, then channel-planar float rows)
    const i32 dataBytesI32 = static_cast<i32>(scanlineDataBytes);
    std::vector<f32> rowBuf(image.width);
    for (u32 y = 0u; y < image.height; ++y) {
        const i32 yi = static_cast<i32>(y);
        out.write(reinterpret_cast<const char*>(&yi), 4);
        out.write(reinterpret_cast<const char*>(&dataBytesI32), 4);
        const std::size_t rowOff = static_cast<std::size_t>(y) * image.width;
        for (const ExrChannel* ch : sorted) {
            for (u32 x = 0u; x < image.width; ++x) {
                const f32 v = ch->pixels[rowOff + x];
                rowBuf[x] = std::isfinite(v) ? v : 0.0f;
            }
            out.write(reinterpret_cast<const char*>(rowBuf.data()),
                      static_cast<std::streamsize>(image.width * sizeof(f32)));
        }
    }

    out.close();
    if (!out.good()) {
        return Status::error(StatusCode::IoError, "Failed writing EXR file: " + path.string());
    }
    return Status::ok();
}

} // namespace rayxel::io
