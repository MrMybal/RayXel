// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Where VkNrcSession's compute programs come from (v0.2).
//
// CyNRC compiles every program to SPIR-V at build time (slangc, src/vk/programs.inc) and never
// compiles a shader at run time. By default the SPIR-V is embedded in cynrc_vk. A host that compiles
// the programs itself (an engine with its own shader build) or ships them as files gives them through
// a cynnl::vk::IShaderBinarySource, the interface CyNNL uses for its own programs:
//
//     cynrc::vk::SpirvLibrary spirv;                       // or any IShaderBinarySource of the host
//     if (auto n = spirv.loadDirectory("Shaders/CyNRC", /*requireAll=*/true); !n.ok()) { ... }
//     cynrc::vk::VkNrcCreateInfo info{...};
//     info.shaderSource = &spirv;                          // must outlive the session's creation
//
// Lookup order for each program: VkNrcCreateInfo::shaderSource, then the context's
// ExternalVkContext::shaderSource (every CyNRC program name starts with "cynrc_", so one engine-wide
// source can serve CyNNL's programs and CyNRC's), then the embedded SPIR-V. Built without embedded
// SPIR-V (CYNRC_EMBED_SPIRV=OFF), a missing required program makes VkNrcSession::create fail and a
// missing optional one (cynrc_inline_eval_coopvec) disables that path. The words are copied into the
// pipelines during VkNrcSession::create: the source is not read afterwards.

#pragma once

#include "cynnl/vk/shader_source.hpp"
#include "cynrc/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cynrc::vk {

// One compute program (one line of src/vk/programs.inc). Strings are static.
using SpirvProgramInfo = cynnl::vk::SpirvProgramInfo;

// Every program cynrc_vk may load, in the order of programs.inc.
[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;

// True when this build of cynrc_vk embeds the SPIR-V of every program.
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

// A cynnl::vk::IShaderBinarySource that owns copies of CyNRC's programs (memory or files). It only
// accepts the names of spirvPrograms(); cynnl::vk::SpirvLibrary holds CyNNL's.
class SpirvLibrary final : public cynnl::vk::IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    // Copies a program (replaces one of the same name). The name must be one of spirvPrograms().
    Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of spirvPrograms(); returns how many were read.
    // requireAll: a missing file is an error (nothing is kept from this call then).
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynrc::vk
