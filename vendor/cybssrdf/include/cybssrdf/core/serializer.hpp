// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cybssrdf {

inline constexpr uint32_t kCybssrdfFormatVersion = 1u;
inline constexpr uint64_t kCybssrdfMaxFileSize = 512ull << 20; // 512 MiB safety cap

// 64-byte little-endian header for .cybssrdf model files (CRC32 protected).
struct CybssrdfFileHeader {
    char magic[8];          // "CYBSSRDF"
    uint32_t formatVersion; // 1
    uint32_t flags;         // reserved (0)
    uint32_t preset;        // ModelPreset
    uint32_t materialKind;  // MaterialPreset
    uint32_t metadataSize;  // sizeof(CybssrdfMetadata) == 96
    uint32_t cynnlBlobSize; // byte length of embedded .cynnl payload
    uint64_t totalFileSize; // 64 + metadataSize + cynnlBlobSize
    uint32_t payloadCrc32;  // IEEE 802.3 CRC32 over bytes [64 .. totalFileSize)
    uint32_t headerCrc32;   // IEEE 802.3 CRC32 over bytes [0 .. 44)
    uint8_t reserved[16];   // must be 0
};
static_assert(sizeof(CybssrdfFileHeader) == 64, "CybssrdfFileHeader must be 64 bytes");

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(
    const BssrdfModel& model,
    cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<BssrdfModel> deserializeModel(std::span<const uint8_t> bytes);

// Atomic file save (writes "<path>.tmp", checks stream, renames over `path`).
// Writes a temporary file beside `path`, then renames it. On failure (file in use, read-only, disk full...) the
// previous file keeps its content and the temporary one is removed.
[[nodiscard]] Status saveModelToFile(const BssrdfModel& model,
                                     const std::filesystem::path& path,
                                     cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<BssrdfModel> loadModelFromFile(const std::filesystem::path& path);

} // namespace cybssrdf
