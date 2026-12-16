// CySokl - Cpu.h
// Runtime CPU identification: architecture, SIMD features validated against OS support, best
// dispatch backend, core counts and cache geometry.
//
// Detection is trustworthy: on x86 a feature is reported only if CPUID advertises it AND the OS
// saves the matching register state (XGETBV/XCR0: YMM for AVX/AVX2/FMA, opmask+ZMM for AVX-512).
// On ARM64 features come from HWCAP (Linux/Android), sysctl (Apple) or IsProcessorFeaturePresent
// (Windows). Detection runs once (thread-safe) and the result is immutable.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/BitFlags.h"
#include "cysokl/types/Primitives.h"

namespace cysokl {

enum class Architecture : u8 {
    Unknown = 0,
    X86,
    X64,
    Arm32,
    Arm64,
    Wasm,
    RiscV64,
};

/// Individual instruction-set extensions. A bit is set only if usable (CPU + OS support).
enum class CpuFeature : u64 {
    None = 0,
    // x86 / x64
    Sse2 = 1ull << 0,
    Sse3 = 1ull << 1,
    Ssse3 = 1ull << 2,
    Sse41 = 1ull << 3,
    Sse42 = 1ull << 4,
    Popcnt = 1ull << 5,
    Avx = 1ull << 6,
    Avx2 = 1ull << 7,
    Fma = 1ull << 8,
    F16c = 1ull << 9,
    Bmi1 = 1ull << 10,
    Bmi2 = 1ull << 11,
    Lzcnt = 1ull << 12,
    Avx512F = 1ull << 13,
    Avx512CD = 1ull << 14,
    Avx512BW = 1ull << 15,
    Avx512DQ = 1ull << 16,
    Avx512VL = 1ull << 17,
    AesNi = 1ull << 18,
    Pclmul = 1ull << 19,
    ShaNi = 1ull << 20,
    // ARM
    Neon = 1ull << 32,
    ArmFp16 = 1ull << 33,
    ArmDotProd = 1ull << 34,
    ArmCrc32 = 1ull << 35,
    ArmAes = 1ull << 36,
    ArmSha2 = 1ull << 37,
    Sve = 1ull << 38,
    Sve2 = 1ull << 39,
};
CY_ENABLE_BITFLAGS(CpuFeature);

/// SIMD dispatch tiers. Each x86 tier implies all lower x86 tiers; Sve implies Neon.
///   Sse42  = SSE2..SSE4.2 + POPCNT
///   Avx2   = AVX + AVX2 + FMA + F16C + BMI1/2 + LZCNT (the "x86-64-v3" level)
///   Avx512 = Avx2 + AVX-512 F/CD/BW/DQ/VL (the "x86-64-v4" level)
enum class CpuBackend : u8 {
    Scalar = 0,
    Sse2,
    Sse42,
    Avx2,
    Avx512,
    Neon,
    Sve,
};

inline constexpr CpuFeature kSse42TierFeatures = CpuFeature::Sse2 | CpuFeature::Sse3 | CpuFeature::Ssse3 |
                                                 CpuFeature::Sse41 | CpuFeature::Sse42 | CpuFeature::Popcnt;
inline constexpr CpuFeature kAvx2TierFeatures = kSse42TierFeatures | CpuFeature::Avx | CpuFeature::Avx2 |
                                                CpuFeature::Fma | CpuFeature::F16c | CpuFeature::Bmi1 |
                                                CpuFeature::Bmi2 | CpuFeature::Lzcnt;
inline constexpr CpuFeature kAvx512TierFeatures = kAvx2TierFeatures | CpuFeature::Avx512F | CpuFeature::Avx512CD |
                                                  CpuFeature::Avx512BW | CpuFeature::Avx512DQ |
                                                  CpuFeature::Avx512VL;

struct CpuInfo {
    Architecture architecture = Architecture::Unknown;
    CpuFeature features = CpuFeature::None;
    CpuBackend bestBackend = CpuBackend::Scalar; ///< Highest tier fully supported by CPU + OS.

    u32 logicalCores = 1;   ///< Hardware threads available to the process (>= 1).
    u32 physicalCores = 1;  ///< Physical cores (>= 1, <= logicalCores).
    u32 cacheLineSize = 64; ///< L1 data cache line in bytes (64 if unknown).
    u32 l1DataCacheBytes = 0; ///< Per-core L1 data cache (0 if unknown).
    u32 l2CacheBytes = 0;     ///< L2 cache seen by one core (0 if unknown).
    u32 l3CacheBytes = 0;     ///< Last-level shared cache (0 if unknown / absent).

    bool osSupportsAvx = false;    ///< x86: OS saves YMM state (XCR0 bits 1-2).
    bool osSupportsAvx512 = false; ///< x86: OS saves opmask/ZMM state (XCR0 bits 5-7).

    char vendor[16] = {};  ///< "GenuineIntel", "AuthenticAMD", "Apple", "ARM", ...
    char brand[64] = {};   ///< Marketing name when available.

    [[nodiscard]] constexpr bool has(CpuFeature f) const noexcept { return hasAll(features, f); }
    [[nodiscard]] CYSOKL_API bool supports(CpuBackend backend) const noexcept;
};

/// Detected once on first call (thread-safe), then cached for the process lifetime.
[[nodiscard]] CYSOKL_API const CpuInfo& cpuInfo() noexcept;

/// Shorthand for cpuInfo().has(f).
[[nodiscard]] CYSOKL_API bool hasCpuFeature(CpuFeature f) noexcept;

/// Backend that dispatching code should use: the best supported backend, optionally clamped by
/// setMaxCpuBackend() or by the environment variable CYSOKL_MAX_CPU_BACKEND
/// (scalar | sse2 | sse42 | avx2 | avx512 | neon | sve), read once at first detection.
[[nodiscard]] CYSOKL_API CpuBackend activeCpuBackend() noexcept;

/// Clamps activeCpuBackend() (testing scalar fallbacks, working around CPU errata, A/B benchmarks).
/// A limit from another ISA family than the host (e.g. Neon on x64) is ignored, except Scalar which
/// is honoured everywhere. Returns the newly active backend.
CYSOKL_API CpuBackend setMaxCpuBackend(CpuBackend limit) noexcept;

/// Removes any clamp set by setMaxCpuBackend() / CYSOKL_MAX_CPU_BACKEND.
CYSOKL_API void resetMaxCpuBackend() noexcept;

/// Features that a backend tier requires (None for Scalar).
[[nodiscard]] CYSOKL_API CpuFeature requiredFeatures(CpuBackend backend) noexcept;

[[nodiscard]] CYSOKL_API const char* toString(Architecture a) noexcept;
[[nodiscard]] CYSOKL_API const char* toString(CpuBackend b) noexcept;
/// Name of a single feature bit ("avx2"); "none" for None, "multiple" if several bits are set.
[[nodiscard]] CYSOKL_API const char* toString(CpuFeature f) noexcept;

/// Parses "avx2", "AVX2", "neon"... Returns false if unknown.
[[nodiscard]] CYSOKL_API bool parseCpuBackend(const char* text, CpuBackend& out) noexcept;

/// Busy-wait hint for spin loops (PAUSE on x86, YIELD on ARM).
CYSOKL_API void cpuRelax() noexcept;

} // namespace cysokl
