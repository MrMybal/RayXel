#include "rayxel/io/ExrWriter.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <execution>
#include <fstream>
#include <iomanip>
#include <numeric>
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

u32 cryptomatteBits(u32 objectId) noexcept {
    const std::string name = "object_" + std::to_string(objectId);
    return std::bit_cast<u32>(hashToCryptomatteFloat(murmur3_32(name.data(), name.size())));
}

// OpenEXR RLE: low and high bytes apart, difference with the previous byte, then run lengths.
// Returns false when the row does not shrink; the format then stores it as is.
bool rleCompress(std::span<const u8> in, std::vector<u8>& scratch, std::vector<u8>& out) {
    const std::size_t n = in.size(), half = (n + 1u) / 2u;
    scratch.resize(n);
    for (std::size_t i = 0u; i < n; ++i) scratch[i / 2u + (i % 2u) * half] = in[i];
    for (std::size_t i = n; i-- > 1u;) scratch[i] = static_cast<u8>(scratch[i] - scratch[i - 1u] + 128u);

    constexpr std::size_t kMinRun = 3u, kMaxRun = 127u;
    out.clear();
    out.reserve(n);
    const u8* s = scratch.data();
    for (std::size_t start = 0u; start < n;) {
        std::size_t end = start + 1u;
        while (end < n && s[end] == s[start] && end - start - 1u < kMaxRun) ++end;
        if (end - start >= kMinRun) {
            out.push_back(static_cast<u8>(end - start - 1u));
            out.push_back(s[start]);
        } else {
            while (end < n && end - start < kMaxRun &&
                   (end + 2u >= n || s[end] != s[end + 1u] || s[end + 1u] != s[end + 2u])) ++end;
            out.push_back(static_cast<u8>(-static_cast<int>(end - start)));
            out.insert(out.end(), s + start, s + end);
        }
        if (out.size() >= n) return false;
        start = end;
    }
    return true;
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
    return objectId == 0u ? 0.0f : std::bit_cast<f32>(cryptomatteBits(objectId));
}

std::string cryptomatteManifestJson(std::span<const u32> uniqueObjectIds) {
    std::ostringstream oss;
    oss << "{";
    bool first = true;
    for (u32 id : uniqueObjectIds) {
        if (id == 0u) continue;
        if (!first) oss << ",";
        first = false;
        // Readers turn these bits into the pixel value as they are: they must be the adjusted ones.
        oss << "\"object_" << id << "\":\"" << std::hex << std::setw(8) << std::setfill('0') << cryptomatteBits(id)
            << std::dec << "\"";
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

    // compression = RLE_COMPRESSION (1), one scanline per block
    hdr.writeAttrHeader("compression", "compression", 1);
    hdr.u8Val(1u);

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

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::error(StatusCode::IoError, "Failed to open EXR output file: " + pathText(path));
    }
    out.write(reinterpret_cast<const char*>(hdr.data().data()), static_cast<std::streamsize>(hdr.size()));

    // Scanline offset table, filled once the compressed sizes are known.
    std::vector<u64> offsets(image.height);
    const auto tableBytes = static_cast<std::streamsize>(offsets.size() * sizeof(u64));
    out.write(reinterpret_cast<const char*>(offsets.data()), tableBytes);
    u64 position = static_cast<u64>(hdr.size()) + static_cast<u64>(tableBytes);

    // Scanline blocks: y, byte size, then the rows of every channel.
    struct Row { std::vector<f32> values; std::vector<u8> scratch, packed; bool compressed = false; };
    std::vector<Row> rows(std::min(image.height, 64u));
    std::vector<u32> slots(rows.size());
    std::iota(slots.begin(), slots.end(), 0u);
    for (u32 first = 0u; first < image.height; first += static_cast<u32>(rows.size())) {
        const u32 count = std::min(static_cast<u32>(rows.size()), image.height - first);
        std::for_each(std::execution::par, slots.begin(), slots.begin() + count, [&](u32 slot) {
            Row& row = rows[slot];
            row.values.resize(sorted.size() * image.width);
            f32* dst = row.values.data();
            for (const ExrChannel* ch : sorted) {
                const f32* src = ch->pixels.data() + static_cast<std::size_t>(first + slot) * image.width;
                for (u32 x = 0u; x < image.width; ++x) *dst++ = std::isfinite(src[x]) ? src[x] : 0.0f;
            }
            const auto* bytes = reinterpret_cast<const u8*>(row.values.data());
            row.compressed = rleCompress({bytes, row.values.size() * sizeof(f32)}, row.scratch, row.packed);
        });
        for (u32 slot = 0u; slot < count; ++slot) {
            const Row& row = rows[slot];
            const i32 y = static_cast<i32>(first + slot);
            const i32 size = static_cast<i32>(row.compressed ? row.packed.size() : row.values.size() * sizeof(f32));
            offsets[first + slot] = position;
            position += 8u + static_cast<u64>(size);
            out.write(reinterpret_cast<const char*>(&y), 4);
            out.write(reinterpret_cast<const char*>(&size), 4);
            out.write(row.compressed ? reinterpret_cast<const char*>(row.packed.data())
                                     : reinterpret_cast<const char*>(row.values.data()), size);
        }
    }
    out.seekp(static_cast<std::streamoff>(hdr.size()));
    out.write(reinterpret_cast<const char*>(offsets.data()), tableBytes);

    out.close();
    if (!out.good()) {
        return Status::error(StatusCode::IoError, "Failed writing EXR file: " + pathText(path));
    }
    return Status::ok();
}

} // namespace rayxel::io
