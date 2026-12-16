// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#include "cyncc/vk/shader_source.hpp"

#include "cynnl/core/host_allocator.hpp"

#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>

#ifndef CYNCC_EMBEDDED_SPIRV
#define CYNCC_EMBEDDED_SPIRV 0
#endif

#if CYNCC_EMBEDDED_SPIRV
#include "cyncc_builtin_spirv.hpp"
#endif

namespace cyncc::vk {

namespace {

constexpr SpirvProgramInfo kPrograms[] = {
#define CYNCC_PROGRAM(name, source, entry, profile, caps, defines) {#name, source, entry, profile, caps, defines},
#include "programs.inc"
#undef CYNCC_PROGRAM
};
constexpr size_t kProgramCount = sizeof(kPrograms) / sizeof(kPrograms[0]);

int64_t programIndex(std::string_view name) noexcept {
    for (size_t i = 0; i < kProgramCount; ++i) {
        if (name == kPrograms[i].name) {
            return static_cast<int64_t>(i);
        }
    }
    return -1;
}

#if CYNCC_EMBEDDED_SPIRV
static_assert(sizeof(detail::kBuiltinSpirv) / sizeof(detail::kBuiltinSpirv[0]) == kProgramCount,
              "every program of programs.inc must be embedded");
#endif

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return {kPrograms, kProgramCount};
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    const int64_t i = programIndex(name);
    return i < 0 ? nullptr : &kPrograms[i];
}

bool hasEmbeddedSpirv() noexcept {
    return CYNCC_EMBEDDED_SPIRV != 0;
}

std::span<const uint32_t> embeddedSpirv([[maybe_unused]] std::string_view name) noexcept {
#if CYNCC_EMBEDDED_SPIRV
    for (const auto& b : detail::kBuiltinSpirv) {
        if (name == b.name) {
            return b.words;
        }
    }
#endif
    return {};
}

struct SpirvLibrary::Impl : cynnl::HostAllocated {
    std::array<cynnl::Vector<uint32_t>, kProgramCount> programs;
};

SpirvLibrary::SpirvLibrary() : impl_(new Impl()) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&&) noexcept = default;
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&&) noexcept = default;

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    const int64_t i = programIndex(name);
    if (i < 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "cyncc::vk::SpirvLibrary::add: '" + std::string(name) + "' is not a CyNCC program");
    }
    if (Status st = cynnl::vk::validateSpirv(words, name); !st.ok()) {
        return st;
    }
    if (!impl_) {
        impl_.reset(new Impl());
    }
    impl_->programs[static_cast<size_t>(i)].assign(words.begin(), words.end());
    return Status::success();
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.size() % sizeof(uint32_t) != 0u) {
        return Status::error(StatusCode::InvalidFormat,
                             std::string(name) + ": SPIR-V size is not a multiple of 4 bytes");
    }
    cynnl::Vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
    if (!words.empty()) {
        std::memcpy(words.data(), bytes.data(), bytes.size());
    }
    return add(name, words);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    std::array<cynnl::Vector<uint32_t>, kProgramCount> loaded;
    uint32_t count = 0u;
    for (size_t i = 0; i < kProgramCount; ++i) {
        const std::filesystem::path file = directory / (std::string(kPrograms[i].name) + ".spv");
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        if (!in) {
            if (requireAll) {
                return Status::error(StatusCode::IoError,
                                     "cyncc::vk::SpirvLibrary::loadDirectory: cannot open " + file.string());
            }
            continue;
        }
        const std::streamoff size = in.tellg();
        if (size <= 0 || size % static_cast<std::streamoff>(sizeof(uint32_t)) != 0) {
            return Status::error(StatusCode::InvalidFormat,
                                 file.string() + ": SPIR-V size is not a positive multiple of 4 bytes");
        }
        cynnl::Vector<uint32_t> words(static_cast<size_t>(size) / sizeof(uint32_t));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(words.data()), size)) {
            return Status::error(StatusCode::IoError,
                                 "cyncc::vk::SpirvLibrary::loadDirectory: cannot read " + file.string());
        }
        if (Status st = cynnl::vk::validateSpirv(words, file.string()); !st.ok()) {
            return st;
        }
        loaded[i] = std::move(words);
        ++count;
    }
    if (!impl_) {
        impl_.reset(new Impl());
    }
    for (size_t i = 0; i < kProgramCount; ++i) {
        if (!loaded[i].empty()) {
            impl_->programs[i] = std::move(loaded[i]);
        }
    }
    return count;
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    const int64_t i = programIndex(name);
    if (i < 0 || !impl_) {
        return {};
    }
    return impl_->programs[static_cast<size_t>(i)];
}

uint32_t SpirvLibrary::size() const noexcept {
    uint32_t n = 0u;
    if (impl_) {
        for (const auto& p : impl_->programs) {
            n += p.empty() ? 0u : 1u;
        }
    }
    return n;
}

void SpirvLibrary::clear() noexcept {
    if (impl_) {
        for (auto& p : impl_->programs) {
            p.clear();
            p.shrink_to_fit();
        }
    }
}

} // namespace cyncc::vk
