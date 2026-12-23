// SPDX-License-Identifier: MIT
#include "cynm/vk/shader_source.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#ifndef CYNM_EMBEDDED_SPIRV
#define CYNM_EMBEDDED_SPIRV 0
#endif
#if CYNM_EMBEDDED_SPIRV
#include "cynm_builtin_spirv.hpp"
#endif
namespace cynm {
namespace {
constexpr SpirvProgramInfo kPrograms[] = {
#define CYNM_PROGRAM(name, source, entry, stage, profile, caps, defines)                                        \
    SpirvProgramInfo{#name, source, entry, stage, profile, caps, defines},
#include "programs.inc"
#undef CYNM_PROGRAM
};
constexpr size_t kProgramCount = std::size(kPrograms);
size_t programIndex(std::string_view name) {
    for (size_t i = 0; i < kProgramCount; i++)
        if (name == kPrograms[i].name)
            return i;
    return kProgramCount;
}
Status unknown(std::string_view name) {
    return Status::error(StatusCode::InvalidArgument, "Not a CyNM program: " + std::string(name));
}
} // namespace
std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}
const SpirvProgramInfo *findSpirvProgram(std::string_view name) noexcept {
    const size_t i = programIndex(name);
    return i < kProgramCount ? &kPrograms[i] : nullptr;
}
bool hasEmbeddedSpirv() noexcept {
    return CYNM_EMBEDDED_SPIRV != 0;
}
std::span<const uint32_t> embeddedSpirv([[maybe_unused]] std::string_view name) noexcept {
#if CYNM_EMBEDDED_SPIRV
    for (const auto &b : detail::kBuiltinSpirv)
        if (name == b.name)
            return b.words;
#endif
    return {};
}
Result<std::span<const uint32_t>> resolveSpirv(const cynnl::vk::VkContext &ctx, std::string_view name) {
    if (!findSpirvProgram(name))
        return unknown(name);
    std::span<const uint32_t> words;
    if (const auto *source = ctx.shaderSource())
        words = source->spirv(name);
    if (words.empty())
        words = embeddedSpirv(name);
    if (words.empty())
        return Status::error(StatusCode::Unsupported,
                             "CyNM program " + std::string(name) +
                                 ".spv is missing: cynm_vk was built with CYNM_EMBED_SPIRV=OFF; give it through "
                                 "ExternalVkContext::shaderSource (cynm::SpirvLibrary)");
    if (auto st = cynnl::vk::validateSpirv(words, name); !st)
        return st;
    return words;
}
struct SpirvLibrary::Impl {
    const cynnl::vk::IShaderBinarySource *next = nullptr;
    std::array<std::vector<uint32_t>, kProgramCount> programs;
};
SpirvLibrary::SpirvLibrary(const cynnl::vk::IShaderBinarySource *next) : impl_(std::make_unique<Impl>()) {
    impl_->next = next;
}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary &&) noexcept = default;
SpirvLibrary &SpirvLibrary::operator=(SpirvLibrary &&) noexcept = default;
void SpirvLibrary::setNext(const cynnl::vk::IShaderBinarySource *next) noexcept {
    if (impl_)
        impl_->next = next;
}
Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    const size_t i = programIndex(name);
    if (i == kProgramCount)
        return unknown(name);
    if (auto st = cynnl::vk::validateSpirv(words, name); !st)
        return st;
    if (!impl_)
        impl_ = std::make_unique<Impl>();
    impl_->programs[i].assign(words.begin(), words.end());
    return Status::success();
}
Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.size() % 4)
        return Status::error(StatusCode::InvalidArgument, "SPIR-V size is not a multiple of 4: " + std::string(name));
    std::vector<uint32_t> words(bytes.size() / 4);
    if (!bytes.empty())
        std::memcpy(words.data(), bytes.data(), bytes.size());
    return add(name, words);
}
Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path &directory, bool requireAll) {
    std::array<std::vector<uint32_t>, kProgramCount> loaded;
    uint32_t count = 0;
    for (size_t i = 0; i < kProgramCount; i++) {
        const auto path = directory / (std::string(kPrograms[i].name) + ".spv");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            if (requireAll)
                return Status::error(StatusCode::IoError, "Missing CyNM program " + path.string());
            continue;
        }
        const auto bytes = static_cast<std::streamoff>(file.tellg());
        if (bytes <= 0 || bytes % 4)
            return Status::error(StatusCode::IoError, "Invalid SPIR-V file " + path.string());
        std::vector<uint32_t> words(size_t(bytes) / 4);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char *>(words.data()), bytes))
            return Status::error(StatusCode::IoError, "Cannot read " + path.string());
        if (auto st = cynnl::vk::validateSpirv(words, kPrograms[i].name); !st)
            return st;
        loaded[i] = std::move(words);
        count++;
    }
    if (!impl_)
        impl_ = std::make_unique<Impl>();
    for (size_t i = 0; i < kProgramCount; i++)
        if (!loaded[i].empty())
            impl_->programs[i] = std::move(loaded[i]);
    return count;
}
std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    if (!impl_)
        return {};
    const size_t i = programIndex(name);
    if (i < kProgramCount)
        return impl_->programs[i];
    return impl_->next ? impl_->next->spirv(name) : std::span<const uint32_t>{};
}
uint32_t SpirvLibrary::size() const noexcept {
    uint32_t n = 0;
    if (impl_)
        for (const auto &p : impl_->programs)
            n += p.empty() ? 0u : 1u;
    return n;
}
void SpirvLibrary::clear() noexcept {
    if (impl_)
        for (auto &p : impl_->programs)
            p = {};
}
} // namespace cynm
