// SPDX-License-Identifier: MIT
// Where cynpg_vk's compute programs come from (contract of CyNNL 0.4).
//
// CyNPG compiles its programs to SPIR-V at build time (slangc, src/vk/programs.inc) and never
// compiles a shader at run time. By default the SPIR-V is embedded in cynpg_vk. A host that
// compiles the programs itself, or ships them as files, builds with CYNPG_EMBED_SPIRV=OFF and gives
// them through an IShaderBinarySource, either for one session (VkNpgCreateInfo::shaderSource) or
// for the whole context (ExternalVkContext::shaderSource, shared with CyNNL):
//
//     cynnl::vk::SpirvLibrary cynnlSpirv;                  // CyNNL's programs
//     cynnlSpirv.loadDirectory("Shaders/Neural", true);
//     cynpg::vk::SpirvLibrary spirv(&cynnlSpirv);          // CyNPG's, then CyNNL's
//     spirv.loadDirectory("Shaders/Neural", true);
//     ext.shaderSource = &spirv;                           // one source for both libraries
//
// The two libraries prefix nothing in common (CyNPG's names start with cynpg_), so their .spv files
// can share one directory. A CyNPG program is looked up in VkNpgCreateInfo::shaderSource, then in
// the context's shaderSource, then in the embedded SPIR-V; VkNpgSession::create fails when none has
// it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cynnl/vk/context.hpp>
#include <cynnl/vk/shader_source.hpp>
#include <filesystem>
#include <span>
#include <string_view>

namespace cynpg::vk {
using cynnl::vk::IShaderBinarySource;
using cynnl::vk::SpirvProgramInfo; // name, source (shaders/kernels/), entry, profile, caps, defines

// Every program cynpg_vk may load, in the order of src/vk/programs.inc.
[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
// True when this build of cynpg_vk embeds the SPIR-V of every program (CYNPG_EMBED_SPIRV=ON).
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;
// Resolves a CyNPG program: `source`, then ctx.shaderSource(), then the embedded SPIR-V. The words
// stay valid as long as the source that gave them (forever for the embedded ones).
[[nodiscard]] cynnl::Result<std::span<const uint32_t>>
programSpirv(const cynnl::vk::VkContext& ctx, std::string_view name,
             const IShaderBinarySource* source = nullptr);

// An IShaderBinarySource that owns copies of CyNPG's programs (memory or files) and forwards every
// other name to `next` (typically a cynnl::vk::SpirvLibrary), so one source serves both libraries.
// The programs are held by the library class CyNNL shares (0.4.2), on CyNPG's table. Not
// thread-safe to modify; spirv() may be called from several threads once loaded.
class SpirvLibrary final : public IShaderBinarySource {
  public:
    explicit SpirvLibrary(const IShaderBinarySource* next = nullptr);
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;
    // Copies a program (replaces one of the same name). The name must be one of spirvPrograms().
    cynnl::Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    cynnl::Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of spirvPrograms(); returns how many were
    // read. A file that is there but unreadable or invalid is an error; requireAll: a missing one
    // too (nothing is kept from this call then).
    cynnl::Result<uint32_t> loadDirectory(const std::filesystem::path& directory,
                                          bool requireAll = false);
    // CyNPG's own program, else next->spirv(name), else empty.
    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept { return programs_.size(); } // CyNPG programs held
    void clear() noexcept { programs_.clear(); }
    void setNext(const IShaderBinarySource* next) noexcept { next_ = next; }
    [[nodiscard]] const IShaderBinarySource* next() const noexcept { return next_; }

  private:
    cynnl::vk::SpirvLibrary programs_;
    const IShaderBinarySource* next_ = nullptr;
};
} // namespace cynpg::vk
