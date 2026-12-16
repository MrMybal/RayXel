// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cybssrdf::vk {

struct SpirvProgramInfo {
    const char* name;
    const char* source;
    const char* entryPoint;
    const char* profile;
    const char* capabilities;
    const char* defines;
};

[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;

[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

// External SPIR-V binary provider (used when CYBSSRDF_EMBED_SPIRV=OFF or by engines with custom shader pipelines).
class IShaderBinarySource {
public:
    virtual ~IShaderBinarySource() = default;
    [[nodiscard]] virtual std::span<const uint32_t> spirv(std::string_view name) const = 0;
};

class SpirvLibrary final : public IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    Status add(std::string_view name, std::span<const uint32_t> words);
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Resolves a program's SPIR-V words: caller's source first, then embedded fallback.
[[nodiscard]] Result<std::span<const uint32_t>> resolveProgramSpirv(
    std::string_view name,
    const IShaderBinarySource* source = nullptr);

} // namespace cybssrdf::vk
