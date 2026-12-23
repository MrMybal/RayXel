// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

// Training pairs: the G-buffer of one frame of the host and the reference image to learn, in one
// file (.cy3pair). An engine writes them with saveTrainingPair(), cy3dgne-train reads them with
// --pairs and --val-pairs. This header and training_pair.cpp only need cy3dgne_core: a capture tool
// can compile them without the distillers.

#pragma once

#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cy3dgne {

inline constexpr uint32_t kTrainingPairFormatVersion = 1u;
inline constexpr const char* kTrainingPairExtension = ".cy3pair";

// One pair to write. The G-buffer is exactly what the host gives to the enhancer: same units
// (depthToMeters), same exposureScale, view-space normals. The reference shows the same camera, the
// same instant and the same pixels, without jitter, tone mapping or exposure: linear HDR in the units
// of baseColorHDR. reference.w <= 0 excludes a pixel from the training.
struct TrainingPairView {
    GbufferView gbuffer;
    std::span<const Float4> reference;
    // Optional masks (one byte per pixel, not 0 = inside) that only restrict some quality metrics.
    std::span<const uint8_t> sssMask{};     // empty: deduced from materialClassId when read
    std::span<const uint8_t> contactMask{};
    std::span<const uint8_t> checkerMask{};
};

[[nodiscard]] TrainingPairView trainingPairView(const SceneFrame& frame) noexcept;

// 80 bytes per pixel, plus one per mask, uncompressed, with checksums. The file is replaced at once: a
// failed write leaves the previous file.
[[nodiscard]] Result<std::vector<uint8_t>> serializeTrainingPair(const TrainingPairView& pair);
[[nodiscard]] Status saveTrainingPair(const TrainingPairView& pair, const std::filesystem::path& path);

// Reads one pair and applies excludeInvalidReference().
[[nodiscard]] Result<SceneFrame> deserializeTrainingPair(std::span<const uint8_t> bytes);
[[nodiscard]] Result<SceneFrame> loadTrainingPair(const std::filesystem::path& path);

// Reads every path in order: a file, or a folder whose .cy3pair files are read in name order. An empty
// folder is an error.
[[nodiscard]] Result<std::vector<SceneFrame>> loadTrainingPairs(std::span<const std::filesystem::path> paths);

// Excludes from the training (baseColorHDR.w = 0, as the sky) every pixel whose reference is not
// finite or has w <= 0, and gives the reference w = 1 where it is learned, 0 elsewhere. Returns the
// number of learned pixels. One invalid reference pixel would otherwise cancel every training step.
size_t excludeInvalidReference(SceneFrame& frame) noexcept;

} // namespace cy3dgne
