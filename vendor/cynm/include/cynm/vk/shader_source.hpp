// SPDX-License-Identifier: MIT
#pragma once
// Where CyNM's compute programs come from (CyNM 0.3, on the CyNNL 0.4 contract).
//
// CyNM compiles its programs to SPIR-V at build time (slangc, src/vk/programs.inc) and never compiles
// a shader at run time. By default the SPIR-V is embedded in cynm_vk. Built with CYNM_EMBED_SPIRV=OFF,
// cynm_vk carries none: the host gives the programs through the same IShaderBinarySource as CyNNL's,
// ExternalVkContext::shaderSource. CyNNL's SpirvLibrary only accepts CyNNL's program names, so CyNM
// has its own library, which hands every other name to the next source:
//
//     cynnl::vk::SpirvLibrary cynnlSpirv;            // CyNNL's programs
//     cynnlSpirv.loadDirectory("Shaders/CyNNL", true);
//     cynm::SpirvLibrary spirv(&cynnlSpirv);         // CyNM's programs, then CyNNL's
//     spirv.loadDirectory("Shaders/CyNM", true);
//     ext.shaderSource = &spirv;                     // both must outlive every object of the context
//
// A host with its own shader build implements IShaderBinarySource and answers both lists
// (cynnl::vk::spirvPrograms() and cynm::spirvPrograms()). A program the source does not have falls
// back to the embedded copy; without one, VkNeuralMaterial::create fails with Unsupported.
#include "cynm/core/material.hpp"
#include <cynnl/vk/context.hpp>
#include <cynnl/vk/shader_source.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
namespace cynm {
// One compute program (one line of src/vk/programs.inc). Strings are static.
struct SpirvProgramInfo {
    const char *name;         // <name>.spv, key of IShaderBinarySource::spirv()
    const char *source;       // file in shaders/
    const char *entryPoint;   // compute entry point
    const char *stage;        // slangc -stage
    const char *profile;      // slangc -profile
    const char *capabilities; // slangc -capability, space separated ("" = none)
    const char *defines;      // slangc -D, space separated ("" = none)
};
// Every program cynm_vk may load, in the order of programs.inc.
[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo *findSpirvProgram(std::string_view name) noexcept;
// True when this build of cynm_vk embeds the SPIR-V of its programs (CYNM_EMBED_SPIRV=ON).
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;
// The SPIR-V cynm_vk uses for `name`: the context's shaderSource first, then the embedded copy.
[[nodiscard]] Result<std::span<const uint32_t>> resolveSpirv(const cynnl::vk::VkContext &, std::string_view name);

// An IShaderBinarySource that owns copies of CyNM's programs and passes every other name (CyNNL's) to
// `next`. spirv() is const and may be called from several threads once loading is done.
class SpirvLibrary final : public cynnl::vk::IShaderBinarySource {
  public:
    explicit SpirvLibrary(const cynnl::vk::IShaderBinarySource *next = nullptr);
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary &&) noexcept;
    SpirvLibrary &operator=(SpirvLibrary &&) noexcept;
    SpirvLibrary(const SpirvLibrary &) = delete;
    SpirvLibrary &operator=(const SpirvLibrary &) = delete;
    // The source asked for names that are not CyNM's (not owned; must outlive this library).
    void setNext(const cynnl::vk::IShaderBinarySource *next) noexcept;
    // Copies a program (replaces one of the same name). The name must be one of spirvPrograms().
    Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of spirvPrograms(); returns how many were read.
    // requireAll: a missing file is an error (nothing is kept from this call then).
    Result<uint32_t> loadDirectory(const std::filesystem::path &directory, bool requireAll = false);
    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cynm
