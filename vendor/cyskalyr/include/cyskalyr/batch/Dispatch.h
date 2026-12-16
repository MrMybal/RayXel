// CySkalyr - batch/Dispatch.h
// Which instruction set the batch kernels (batch/Kernels.h) run on.
//
//   cysokl::setMaxCpuBackend(cysokl::CpuBackend::Sse42);   // e.g. to compare two code paths
//   cyskalyr::selectKernels();                             // CySkalyr follows
//
// Nothing has to be called in normal use: the first kernel call selects the best set for
// cysokl::activeCpuBackend(). Call selectKernels() only after changing the limit with
// cysokl::setMaxCpuBackend() / resetMaxCpuBackend() once kernels have already run.
//
// Tiers built into the library: Scalar everywhere; Sse2, Sse42, Avx2 and Avx512 on x86-64; Neon
// on ARM64 (an active Sve backend uses the Neon kernels). Whatever the tier, results are the
// same bits.
//
// The Avx2, Avx512 and Neon tiers also have a fused multiply-add variant, used by the calls that
// pass KernelArithmetic::Fused (batch/Kernels.h); fusedKernelsAvailable() tells whether the active tier
// is one of them.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

#include "cysokl/platform/Cpu.h"

namespace cyskalyr {

/// Re-reads cysokl::activeCpuBackend() and switches the kernels to the best tier it allows.
/// Returns the tier now in use. Thread-safe, including while other threads run kernels (each
/// kernel call uses one tier from start to end).
CYSKALYR_API cysokl::CpuBackend selectKernels() noexcept;

/// The tier the kernels currently run on (selects it first if no kernel has run yet).
[[nodiscard]] CYSKALYR_API cysokl::CpuBackend activeKernelBackend() noexcept;

/// True when this build of the library contains kernels for `backend` and this CPU can run them.
[[nodiscard]] CYSKALYR_API bool hasKernelBackend(cysokl::CpuBackend backend) noexcept;

/// True when a call with KernelArithmetic::Fused really uses fused multiply-adds on the active tier
/// (Avx2, Avx512, Neon). False on Scalar, Sse2 and Sse42, where such a call runs the exact
/// kernels: its results are then the Exact ones.
[[nodiscard]] CYSKALYR_API bool fusedKernelsAvailable() noexcept;

} // namespace cyskalyr
