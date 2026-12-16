#pragma once

#include "cytexyr/core/Cpu.h"
#include <cstdint>

namespace cytexyr::detail {

struct X86Snapshot {
    Architecture architecture = Architecture::x64;
    std::uint32_t maxLeaf = 0;
    std::uint32_t leaf1ecx = 0;
    std::uint32_t leaf1edx = 0;
    std::uint32_t leaf7ebx = 0;
    std::uint64_t xcr0 = 0;
};

[[nodiscard]] constexpr CpuFeatures decodeX86(const X86Snapshot& raw) noexcept {
    CpuFeatures result{};
    result.architecture = raw.architecture;
    if (raw.maxLeaf < 1) {
        return result;
    }
    result.sse2 = (raw.leaf1edx & (1u << 26u)) != 0;
    constexpr std::uint32_t avxMask = (1u << 26u) | (1u << 27u) | (1u << 28u);
    const bool avxState = (raw.leaf1ecx & avxMask) == avxMask && (raw.xcr0 & 6u) == 6u;
    result.avx2 = raw.maxLeaf >= 7 && avxState && (raw.leaf7ebx & (1u << 5u)) != 0;
    constexpr std::uint32_t avx512Mask =
        (1u << 16u) | (1u << 17u) | (1u << 28u) | (1u << 30u) | (1u << 31u);
    result.avx512 = raw.maxLeaf >= 7 && result.avx2 && avxState && (raw.xcr0 & 0xe6u) == 0xe6u &&
                    (raw.leaf7ebx & avx512Mask) == avx512Mask;
    return result;
}

[[nodiscard]] constexpr bool backendAvailable(CpuBackend backend, CpuFeatures cpu,
                                              CompiledBackends built) noexcept {
    const bool x86 = cpu.architecture == Architecture::x86 || cpu.architecture == Architecture::x64;
    const bool arm =
        cpu.architecture == Architecture::arm32 || cpu.architecture == Architecture::arm64;
    switch (backend) {
    case CpuBackend::scalar:
        return true;
    case CpuBackend::sse2:
        return x86 && built.sse2 && cpu.sse2;
    case CpuBackend::avx2:
        return x86 && built.avx2 && cpu.avx2;
    case CpuBackend::avx512:
        return x86 && built.avx512 && cpu.avx512;
    case CpuBackend::sve:
        return cpu.architecture == Architecture::arm64 && built.sve && cpu.sve;
    case CpuBackend::neon:
        return arm && built.neon && cpu.neon;
    case CpuBackend::automatic:
        return false;
    }
    return false;
}

[[nodiscard]] constexpr CpuBackend chooseBackend(CpuFeatures cpu, CompiledBackends built) noexcept {
    if (backendAvailable(CpuBackend::avx512, cpu, built)) {
        return CpuBackend::avx512;
    }
    if (backendAvailable(CpuBackend::sve, cpu, built)) {
        return CpuBackend::sve;
    }
    if (backendAvailable(CpuBackend::avx2, cpu, built)) {
        return CpuBackend::avx2;
    }
    if (backendAvailable(CpuBackend::sse2, cpu, built)) {
        return CpuBackend::sse2;
    }
    if (backendAvailable(CpuBackend::neon, cpu, built)) {
        return CpuBackend::neon;
    }
    return CpuBackend::scalar;
}

} // namespace cytexyr::detail
