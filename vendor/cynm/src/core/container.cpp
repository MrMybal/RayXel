// SPDX-License-Identifier: MIT
#include "cynm/core/container.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <cynnl/core/serializer.hpp>
#include <fstream>
namespace cynm {
namespace {
constexpr uint64_t maxBytes = 256ull * 1024 * 1024, networkOffset = 192;
void put(std::vector<uint8_t> &b, size_t p, uint64_t v, size_t n) {
    for (size_t i = 0; i < n; i++)
        b[p + i] = uint8_t(v >> (8 * i));
}
uint64_t get(std::span<const uint8_t> b, size_t p, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++)
        v |= uint64_t(b[p + i]) << (8 * i);
    return v;
}
Status invalid(const char *m) {
    return Status::error(StatusCode::InvalidFormat, m);
}
} // namespace
namespace {
// Reflected CRC-32 (polynomial 0xEDB88320), one table lookup per byte.
constexpr std::array<uint32_t, 256> crcTable = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1)));
        t[i] = c;
    }
    return t;
}();
} // namespace
uint32_t crc32(std::span<const uint8_t> bytes) {
    uint32_t c = ~0u;
    for (auto b : bytes)
        c = (c >> 8) ^ crcTable[(c ^ b) & 0xffu];
    return ~c;
}
Result<std::vector<uint8_t>> serialize(const MaterialAsset &a) {
    auto valid = validateAsset(a);
    if (!valid)
        return valid;
    auto net = cynnl::serializeNetwork(a.network);
    if (!net)
        return net.status();
    if (net.value().size() > maxBytes - networkOffset)
        return invalid("Network too large");
    std::vector<uint8_t> b(size_t(networkOffset) + net.value().size(), 0);
    const char magic[8] = {'C', 'Y', 'N', 'M', 0, '\r', '\n', 0};
    std::memcpy(b.data(), magic, 8);
    put(b, 8, 1, 4);
    put(b, 12, 64, 4);
    put(b, 16, b.size(), 8);
    put(b, 24, uint32_t(a.mode), 4);
    put(b, 28, uint32_t(a.profile), 4);
    put(b, 32, networkOffset, 8);
    put(b, 40, net.value().size(), 8);
    size_t p = 64;
    auto f = [&](float v) {
        put(b, p, std::bit_cast<uint32_t>(v), 4);
        p += 4;
    };
    for (float v : packParameters(a.fallback))
        f(v);
    for (auto g : {a.guide, a.samplingGuide})
        for (float v : {g.diffuseWeight, g.specRoughness, g.coatWeight, g.coatRoughness})
            f(v);
    for (float v : {a.quality.psnr, a.quality.relativeMse, a.quality.maxReciprocityError,
                    a.quality.maxDirectionalAlbedo, a.quality.initialPsnr, a.quality.finalLoss})
        f(v);
    put(b, p, a.quality.validationSamples, 4);
    // Zero padding before CyNM 0.3.1, which older readers ignore: still version 1.
    put(b, 180, std::bit_cast<uint32_t>(a.quality.detail), 4);
    put(b, 184, a.quality.detailSamples, 4);
    std::copy(net.value().begin(), net.value().end(), b.begin() + networkOffset);
    put(b, 48, crc32(std::span(b).subspan(64)), 4);
    put(b, 52, crc32(std::span(b).first(52)), 4);
    return b;
}
Result<MaterialAsset> deserialize(std::span<const uint8_t> b) {
    const char magic[8] = {'C', 'Y', 'N', 'M', 0, '\r', '\n', 0};
    if (b.size() < networkOffset || b.size() > maxBytes || std::memcmp(b.data(), magic, 8) != 0)
        return invalid("Invalid CyNM magic/size");
    if (get(b, 8, 4) != 1 || get(b, 12, 4) != 64 || get(b, 16, 8) != b.size())
        return invalid("Unsupported version or inconsistent length");
    if (get(b, 52, 4) != crc32(b.first(52)) || get(b, 48, 4) != crc32(b.subspan(64)))
        return Status::error(StatusCode::ChecksumMismatch, "CyNM CRC32 mismatch");
    for (size_t i = 56; i < 64; i++)
        if (b[i])
            return invalid("Reserved header bytes are nonzero");
    if (get(b, 32, 8) != networkOffset || get(b, 40, 8) != b.size() - networkOffset)
        return invalid("Invalid network extent");
    auto mode = MaterialMode(get(b, 24, 4));
    auto profile = Profile(get(b, 28, 4));
    if ((mode != MaterialMode::NeuralBrdf && mode != MaterialMode::NeuralParametric) || uint32_t(profile) > 2)
        return invalid("Invalid mode/profile");
    MaterialAsset a;
    a.mode = mode;
    a.profile = profile;
    size_t p = 64;
    bool finite = true;
    auto f = [&]() {
        float v = std::bit_cast<float>(uint32_t(get(b, p, 4)));
        p += 4;
        finite = finite && std::isfinite(v);
        return v;
    };
    std::array<float, 14> params;
    for (float &v : params)
        v = f();
    a.fallback = unpackParameters(params.data());
    a.guide = {f(), f(), f(), f()};
    a.samplingGuide = {f(), f(), f(), f()};
    a.quality = {f(), f(), f(), f(), f(), f(), uint32_t(get(b, p, 4))};
    p = 180;
    a.quality.detail = f();
    a.quality.detailSamples = uint32_t(get(b, p, 4));
    if (!finite)
        return invalid("Non-finite material metadata");
    auto n = cynnl::deserializeNetwork(b.subspan(networkOffset));
    if (!n)
        return n.status();
    a.network = std::move(n.value());
    auto status = validateAsset(a);
    if (!status)
        return status;
    return a;
}
Status save(const MaterialAsset &a, const std::filesystem::path &path) {
    auto data = serialize(a);
    if (!data)
        return data.status();
    // Write a sibling temporary file, then rename it over the target: a crash or a full disk never
    // leaves a truncated .cynm behind (rename replaces an existing file on POSIX and Windows).
    auto temp = path;
    temp += ".tmp";
    {
        std::ofstream f(temp, std::ios::binary | std::ios::trunc);
        if (!f)
            return Status::error(StatusCode::IoError, "Cannot create material file");
        f.write(reinterpret_cast<const char *>(data.value().data()), std::streamsize(data.value().size()));
        f.close();
        if (!f) {
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            return Status::error(StatusCode::IoError, "Material write failed");
        }
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        return Status::error(StatusCode::IoError, "Cannot replace material file: " + ec.message());
    }
    return Status::success();
}
Result<MaterialAsset> load(const std::filesystem::path &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        return Status::error(StatusCode::IoError, "Cannot read material file");
    auto size = f.tellg();
    if (size < 0 || uint64_t(size) > maxBytes)
        return invalid("Material exceeds 256 MiB");
    std::vector<uint8_t> b(static_cast<size_t>(size));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(b.data()), size))
        return Status::error(StatusCode::IoError, "Truncated material file");
    return deserialize(b);
}
} // namespace cynm
