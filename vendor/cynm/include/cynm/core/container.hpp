// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/material.hpp"
#include <filesystem>
namespace cynm {
inline constexpr uint32_t containerVersion = 1;
uint32_t crc32(std::span<const uint8_t>);
Result<std::vector<uint8_t>> serialize(const MaterialAsset &);
Result<MaterialAsset> deserialize(std::span<const uint8_t>);
Status save(const MaterialAsset &, const std::filesystem::path &);
Result<MaterialAsset> load(const std::filesystem::path &);
} // namespace cynm
