// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/serializer.hpp"

#include "cynnl/core/serializer.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

namespace cybssrdf {

static_assert(std::endian::native == std::endian::little,
              "CyBSSRDF serializer requires a little-endian host");

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'B', 'S', 'S', 'R', 'D', 'F'};

bool isValidPreset(uint32_t v) noexcept {
    return v == static_cast<uint32_t>(ModelPreset::Tiny)
        || v == static_cast<uint32_t>(ModelPreset::Balanced)
        || v == static_cast<uint32_t>(ModelPreset::Ultra)
        || v == static_cast<uint32_t>(ModelPreset::Custom);
}

bool isValidMaterial(uint32_t v) noexcept {
    return v <= static_cast<uint32_t>(MaterialPreset::PlantLeaf)
        || v == static_cast<uint32_t>(MaterialPreset::Universal);
}

// UTF-8 text of a path for messages. path::string() throws for characters outside the Windows code page.
std::string pathText(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

// A name of its own for each save, next to the destination so that the final rename stays on one volume
std::filesystem::path temporaryPathFor(const std::filesystem::path& path) {
    static std::atomic<uint64_t> counter{0u};
    const uint64_t id = (static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count())
                         ^ (std::hash<std::thread::id>{}(std::this_thread::get_id()) << 20u))
                      + counter.fetch_add(1u);
    auto tmp = path;
    tmp += "." + std::to_string(id) + ".tmp";
    return tmp;
}

// Replaces `path` by `tmpPath` in one step, or leaves it untouched and returns the error
std::error_code replaceFile(const std::filesystem::path& tmpPath, const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::rename(tmpPath, path, ec);
#if defined(_WIN32)
    // An antivirus or an indexer may hold a new file for a moment
    for (int attempt = 0; attempt < 10 && ec == std::errc::permission_denied; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        std::filesystem::rename(tmpPath, path, ec);
    }
#endif
    return ec;
}

} // namespace

Result<std::vector<uint8_t>> serializeModel(const BssrdfModel& model,
                                            cynnl::SaveFlags cynnlFlags) {
    if (!model.valid()) {
        return Status::error(StatusCode::InvalidArgument, "serializeModel: invalid BssrdfModel");
    }

    auto blobRes = cynnl::serializeNetwork(model.network(), cynnlFlags);
    if (!blobRes.ok()) {
        return blobRes.status();
    }
    const auto& cynnlBlob = blobRes.value();

    const uint64_t totalSize = sizeof(CybssrdfFileHeader) + sizeof(CybssrdfMetadata) + cynnlBlob.size();
    if (totalSize > kCybssrdfMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "serializeModel: model exceeds maximum file size");
    }

    std::vector<uint8_t> out(static_cast<size_t>(totalSize), 0u);
    std::memcpy(out.data() + sizeof(CybssrdfFileHeader), &model.metadata(), sizeof(CybssrdfMetadata));
    if (!cynnlBlob.empty()) {
        std::memcpy(out.data() + sizeof(CybssrdfFileHeader) + sizeof(CybssrdfMetadata),
                    cynnlBlob.data(), cynnlBlob.size());
    }

    CybssrdfFileHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.formatVersion = kCybssrdfFormatVersion;
    hdr.flags = 0u;
    hdr.preset = static_cast<uint32_t>(model.preset());
    hdr.materialKind = static_cast<uint32_t>(model.material());
    hdr.metadataSize = static_cast<uint32_t>(sizeof(CybssrdfMetadata));
    hdr.cynnlBlobSize = static_cast<uint32_t>(cynnlBlob.size());
    hdr.totalFileSize = totalSize;
    hdr.payloadCrc32 = cynnl::crc32(
        std::span<const uint8_t>(out.data() + sizeof(CybssrdfFileHeader),
                                 static_cast<size_t>(totalSize - sizeof(CybssrdfFileHeader))));
    hdr.headerCrc32 = cynnl::crc32(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 44u));

    std::memcpy(out.data(), &hdr, sizeof(CybssrdfFileHeader));
    return out;
}

Result<BssrdfModel> deserializeModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CybssrdfFileHeader) + sizeof(CybssrdfMetadata)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: file too small");
    }
    if (bytes.size() > kCybssrdfMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: file exceeds safety cap");
    }

    CybssrdfFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CybssrdfFileHeader));

    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: bad magic");
    }
    if (hdr.formatVersion != kCybssrdfFormatVersion) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: unsupported format version");
    }
    if (hdr.flags != 0u) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: non-zero header flags");
    }
    for (uint8_t r : hdr.reserved) {
        if (r != 0u) {
            return Status::error(StatusCode::InvalidFormat, "deserializeModel: non-zero reserved header bytes");
        }
    }

    const uint32_t expectedHeaderCrc = cynnl::crc32(bytes.subspan(0u, 44u));
    if (expectedHeaderCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "deserializeModel: header CRC32 mismatch");
    }

    if (hdr.metadataSize != sizeof(CybssrdfMetadata)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: unexpected metadata size");
    }
    const uint64_t expectedTotal = static_cast<uint64_t>(sizeof(CybssrdfFileHeader))
                                 + static_cast<uint64_t>(hdr.metadataSize)
                                 + static_cast<uint64_t>(hdr.cynnlBlobSize);
    if (hdr.totalFileSize != expectedTotal || bytes.size() != expectedTotal) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: truncated or mismatched file size");
    }
    if (!isValidPreset(hdr.preset) || !isValidMaterial(hdr.materialKind)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: unknown preset or material enum");
    }

    const auto payload = bytes.subspan(sizeof(CybssrdfFileHeader));
    const uint32_t expectedPayloadCrc = cynnl::crc32(payload);
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "deserializeModel: payload CRC32 mismatch");
    }

    CybssrdfMetadata meta{};
    std::memcpy(&meta, payload.data(), sizeof(CybssrdfMetadata));
    if (meta.unitsPerMeter == 0.0f) {
        meta.unitsPerMeter = kMeterUnits; // written before the unit was recorded
    }
    if (!std::isfinite(meta.unitsPerMeter) || meta.unitsPerMeter < 0.0f) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: invalid length unit");
    }

    const auto cynnlSpan = payload.subspan(sizeof(CybssrdfMetadata), hdr.cynnlBlobSize);
    auto netRes = cynnl::deserializeNetwork(cynnlSpan);
    if (!netRes.ok()) {
        return netRes.status();
    }

    return BssrdfModel::fromNetwork(
        std::move(netRes.value()),
        static_cast<ModelPreset>(hdr.preset),
        static_cast<MaterialPreset>(hdr.materialKind),
        meta);
}

Status saveModelToFile(const BssrdfModel& model,
                       const std::filesystem::path& path,
                       cynnl::SaveFlags cynnlFlags) {
    auto bytesRes = serializeModel(model, cynnlFlags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& bytes = bytesRes.value();

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const auto tmpPath = temporaryPathFor(path);
    bool written = false;
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return Status::error(StatusCode::IoError, "saveModelToFile: failed to open " + pathText(tmpPath));
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.close();
        written = ofs.good();
    }
    if (written) {
        const std::error_code replaceError = replaceFile(tmpPath, path);
        if (!replaceError) {
            return Status::success();
        }
        // The previous file is never deleted to make room: it would be lost if the rename failed again
        std::filesystem::remove(tmpPath, ec);
        return Status::error(StatusCode::IoError, "saveModelToFile: cannot replace " + pathText(path)
                                                  + ", kept as it was (" + replaceError.message() + ")");
    }
    std::filesystem::remove(tmpPath, ec);
    return Status::error(StatusCode::IoError, "saveModelToFile: write failed for " + pathText(tmpPath));
}

Result<BssrdfModel> loadModelFromFile(const std::filesystem::path& path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "loadModelFromFile: cannot stat " + pathText(path));
    }
    if (sz > kCybssrdfMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, "loadModelFromFile: file too large");
    }

    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return Status::error(StatusCode::IoError, "loadModelFromFile: cannot open " + pathText(path));
    }
    if (sz > 0u) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
        if (!ifs.good()) {
            return Status::error(StatusCode::IoError, "loadModelFromFile: read error");
        }
    }
    return deserializeModel(bytes);
}

} // namespace cybssrdf
