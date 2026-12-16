#pragma once

namespace cytexyr {

enum class Architecture {
    unknown,
    x86,
    x64,
    arm32,
    arm64,
};

/// SIMD backends. Kernels are compiled per source file (no global -march=native) and selected
/// at runtime; every backend produces results bit-identical to `scalar`.
enum class CpuBackend {
    automatic,
    scalar,
    sse2,
    avx2,
    avx512,
    neon,
    sve,
};

struct CpuFeatures {
    Architecture architecture = Architecture::unknown;
    bool sse2 = false;
    bool avx2 = false;
    bool avx512 = false; ///< AVX-512 F + DQ + CD + BW + VL with OS ZMM state support.
    bool neon = false;
    bool sve = false;
};

struct CompiledBackends {
    bool sse2 = false;
    bool avx2 = false;
    bool avx512 = false;
    bool neon = false;
    bool sve = false;
};

/// CPU/OS feature query. Wide backends require CPU AND OS register-state support.
[[nodiscard]] CpuFeatures detectCpuFeatures() noexcept;

/// Backends compiled into this binary.
[[nodiscard]] CompiledBackends compiledBackends() noexcept;

/// True when `backend` is compiled in and supported by the host (always true for scalar).
[[nodiscard]] bool isBackendAvailable(CpuBackend backend) noexcept;

/// Resolves `automatic` to the best available backend, or validates a requested one
/// (falls back to scalar when unavailable).
[[nodiscard]] CpuBackend resolveBackend(CpuBackend requested = CpuBackend::automatic) noexcept;

[[nodiscard]] const char* backendName(CpuBackend backend) noexcept;

/// Parses "auto", "scalar", "sse2", "avx2", "avx512", "neon", "sve". Returns false on failure.
[[nodiscard]] bool parseBackendName(const char* name, CpuBackend& out) noexcept;

} // namespace cytexyr
