// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/train/training_pair.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <system_error>

namespace cy3dgne {

static_assert(std::endian::native == std::endian::little,
              ".cy3pair serialization requires a little-endian target");

namespace {

constexpr char kPairMagic[8] = {'C', 'Y', '3', 'P', 'A', 'I', 'R', '\0'};
constexpr uint32_t kMaxPairDim = 16384u;

enum PairFlags : uint32_t {
    kPairHasSssMask = 1u << 0,
    kPairHasContactMask = 1u << 1,
    kPairHasCheckerMask = 1u << 2,
    kPairKnownFlags = kPairHasSssMask | kPairHasContactMask | kPairHasCheckerMask
};

// Followed by the tightly packed planes, in this order: baseColorHDR, albedoRoughness, normalMetallic
// (4 floats each), depth (1 float), motionVectors (2 floats), materialClassId (uint32), reference
// (4 floats), then the masks present (1 byte each): SSS, contact, checker.
struct PairHeader {
    char magic[8]{};
    uint32_t formatVersion = kTrainingPairFormatVersion;
    uint32_t headerSize = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    float depthToMeters = 1.0f;
    float exposureScale = 1.0f;
    uint32_t flags = 0u;
    uint32_t reserved[4]{};
    uint32_t payloadCrc32 = 0u;
    uint32_t reserved2 = 0u;
    uint32_t headerCrc32 = 0u; // of the bytes before it
};
static_assert(sizeof(PairHeader) == 64u);

constexpr size_t kPairBytesPerPixel =
    4u * sizeof(Float4) + sizeof(float) + sizeof(Float2) + sizeof(uint32_t);
static_assert(kPairBytesPerPixel == 80u);

[[nodiscard]] uint32_t headerCrc(const PairHeader& h) noexcept {
    return cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&h),
                                                 offsetof(PairHeader, headerCrc32)));
}

[[nodiscard]] bool finiteColor(const Float4& c) noexcept {
    return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z) && std::isfinite(c.w);
}

[[nodiscard]] Status pairError(StatusCode code, const std::string& what) {
    return Status::error(code, "Training pair: " + what);
}

} // namespace

TrainingPairView trainingPairView(const SceneFrame& f) noexcept {
    return TrainingPairView{f.gbuffer.view(), f.teacherHDR, f.sssMask, f.contactMask, f.checkerMask};
}

Result<std::vector<uint8_t>> serializeTrainingPair(const TrainingPairView& p) {
    const GbufferView& g = p.gbuffer;
    if (!g.valid() || g.width > kMaxPairDim || g.height > kMaxPairDim) {
        return pairError(StatusCode::InvalidArgument, "invalid G-buffer (sizes, depthToMeters or exposureScale)");
    }
    const size_t n = g.pixelCount();
    if (p.reference.size() != n) {
        return pairError(StatusCode::InvalidArgument, "the reference does not have the size of the G-buffer");
    }
    PairHeader h{};
    std::memcpy(h.magic, kPairMagic, sizeof(h.magic));
    h.headerSize = sizeof(PairHeader);
    h.width = g.width;
    h.height = g.height;
    h.depthToMeters = g.depthToMeters;
    h.exposureScale = g.exposureScale;

    size_t maskCount = 0u;
    const std::array<std::span<const uint8_t>, 3> masks{p.sssMask, p.contactMask, p.checkerMask};
    for (size_t m = 0u; m < masks.size(); ++m) {
        if (masks[m].empty()) continue;
        if (masks[m].size() != n) {
            return pairError(StatusCode::InvalidArgument, "a mask does not have the size of the G-buffer");
        }
        h.flags |= 1u << m;
        ++maskCount;
    }

    std::vector<uint8_t> out;
    out.reserve(sizeof(h) + n * (kPairBytesPerPixel + maskCount));
    out.resize(sizeof(h));
    auto append = [&](const void* src, size_t bytes) {
        const auto* b = static_cast<const uint8_t*>(src);
        out.insert(out.end(), b, b + bytes);
    };
    append(g.baseColorHDR.data(), n * sizeof(Float4));
    append(g.albedoRoughness.data(), n * sizeof(Float4));
    append(g.normalMetallic.data(), n * sizeof(Float4));
    append(g.depth.data(), n * sizeof(float));
    append(g.motionVectors.data(), n * sizeof(Float2));
    append(g.materialClassId.data(), n * sizeof(uint32_t));
    append(p.reference.data(), n * sizeof(Float4));
    for (const auto& m : masks) append(m.data(), m.size());

    h.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out).subspan(sizeof(h)));
    h.headerCrc32 = headerCrc(h);
    std::memcpy(out.data(), &h, sizeof(h));
    return out;
}

Status saveTrainingPair(const TrainingPairView& pair, const std::filesystem::path& path) {
    auto bytes = serializeTrainingPair(pair);
    if (!bytes.ok()) return bytes.status();
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(reinterpret_cast<const char*>(bytes.value().data()),
                      static_cast<std::streamsize>(bytes.value().size()));
            ofs.flush();
        }
        if (!ofs) {
            ofs.close();
            std::filesystem::remove(tmp, ec);
            return pairError(StatusCode::IoError, "cannot write " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        const std::string why = ec.message();
        std::filesystem::remove(tmp, ec);
        return pairError(StatusCode::IoError, "cannot move the file to " + path.string() + " (" + why + ")");
    }
    return Status::success();
}

Result<SceneFrame> deserializeTrainingPair(std::span<const uint8_t> bytes) {
    PairHeader h{};
    if (bytes.size() < sizeof(h)) return pairError(StatusCode::InvalidFormat, "file too small");
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (std::memcmp(h.magic, kPairMagic, sizeof(h.magic)) != 0) {
        return pairError(StatusCode::InvalidFormat, "this is not a .cy3pair file");
    }
    if (h.formatVersion != kTrainingPairFormatVersion) {
        return pairError(StatusCode::InvalidFormat, "unsupported format version " + std::to_string(h.formatVersion));
    }
    if (h.headerCrc32 != headerCrc(h) || h.headerSize != sizeof(h) || (h.flags & ~kPairKnownFlags) != 0u) {
        return pairError(StatusCode::InvalidFormat, "damaged header");
    }
    if (h.width == 0u || h.height == 0u || h.width > kMaxPairDim || h.height > kMaxPairDim) {
        return pairError(StatusCode::InvalidFormat, "size outside [1, 16384]");
    }
    const size_t n = static_cast<size_t>(h.width) * h.height;
    const size_t maskCount = static_cast<size_t>(std::popcount(h.flags));
    const std::span<const uint8_t> payload = bytes.subspan(sizeof(h));
    if (payload.size() != n * (kPairBytesPerPixel + maskCount)) {
        return pairError(StatusCode::InvalidFormat, "truncated file or wrong size");
    }
    if (cynnl::crc32(payload) != h.payloadCrc32) {
        return pairError(StatusCode::InvalidFormat, "damaged content (checksum)");
    }

    SceneFrame f{};
    f.width = h.width;
    f.height = h.height;
    f.gbuffer.resize(h.width, h.height);
    f.gbuffer.depthToMeters = h.depthToMeters;
    f.gbuffer.exposureScale = h.exposureScale;
    size_t offset = 0u;
    auto read = [&](auto& dst) {
        dst.resize(n);
        const size_t size = n * sizeof(dst[0]);
        std::memcpy(dst.data(), payload.data() + offset, size);
        offset += size;
    };
    read(f.gbuffer.baseColorHDR);
    read(f.gbuffer.albedoRoughness);
    read(f.gbuffer.normalMetallic);
    read(f.gbuffer.depth);
    read(f.gbuffer.motionVectors);
    read(f.gbuffer.materialClassId);
    read(f.teacherHDR);
    if (h.flags & kPairHasSssMask) read(f.sssMask);
    if (h.flags & kPairHasContactMask) read(f.contactMask);
    if (h.flags & kPairHasCheckerMask) read(f.checkerMask);
    if (f.sssMask.empty()) {
        f.sssMask.resize(n);
        std::transform(f.gbuffer.materialClassId.begin(), f.gbuffer.materialClassId.end(), f.sssMask.begin(),
                       [](uint32_t id) { return static_cast<uint8_t>(isSssMaterial(id) ? 1u : 0u); });
    }
    if (!f.gbuffer.view().valid()) {
        return pairError(StatusCode::InvalidFormat, "depthToMeters or exposureScale is not valid");
    }
    if (excludeInvalidReference(f) == 0u) {
        return pairError(StatusCode::InvalidFormat, "no pixel to learn (sky only, or no valid reference)");
    }
    return f;
}

Result<SceneFrame> loadTrainingPair(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return pairError(StatusCode::IoError, "cannot open " + path.string());
    const std::streamoff size = ifs.tellg();
    std::vector<uint8_t> bytes(size > 0 ? static_cast<size_t>(size) : 0u);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!ifs || size < 0) return pairError(StatusCode::IoError, "cannot read " + path.string());
    auto frame = deserializeTrainingPair(bytes);
    if (!frame.ok()) {
        return Status::error(frame.status().code, frame.status().message + " [" + path.string() + "]");
    }
    return frame;
}

Result<std::vector<SceneFrame>> loadTrainingPairs(std::span<const std::filesystem::path> paths) {
    std::vector<std::filesystem::path> files;
    for (const auto& p : paths) {
        std::error_code ec;
        if (!std::filesystem::is_directory(p, ec)) {
            files.push_back(p);
            continue;
        }
        const size_t first = files.size();
        for (std::filesystem::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() == kTrainingPairExtension) files.push_back(it->path());
        }
        if (ec) return pairError(StatusCode::IoError, "cannot list " + p.string() + " (" + ec.message() + ")");
        if (files.size() == first) {
            return pairError(StatusCode::InvalidArgument, "no " + std::string(kTrainingPairExtension) + " file in " + p.string());
        }
        std::sort(files.begin() + static_cast<std::ptrdiff_t>(first), files.end());
    }
    std::vector<SceneFrame> frames;
    frames.reserve(files.size());
    for (const auto& file : files) {
        auto frame = loadTrainingPair(file);
        if (!frame.ok()) return frame.status();
        frames.push_back(std::move(frame.value()));
    }
    return frames;
}

size_t excludeInvalidReference(SceneFrame& f) noexcept {
    size_t learned = 0u;
    const size_t n = std::min(f.gbuffer.baseColorHDR.size(), f.teacherHDR.size());
    for (size_t i = 0u; i < n; ++i) {
        Float4& base = f.gbuffer.baseColorHDR[i];
        Float4& ref = f.teacherHDR[i];
        const bool learn = base.w > 0.0f && ref.w > 0.0f && finiteColor(ref);
        if (learn) {
            ref.w = 1.0f;
            ++learned;
        } else {
            base.w = 0.0f;
            ref = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    return learned;
}

} // namespace cy3dgne
