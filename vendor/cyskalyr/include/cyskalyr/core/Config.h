// CySkalyr - Config.h
// Build configuration of CySkalyr: API macro, feature switches and the primitive aliases imported
// from CySokl. Every CySkalyr header includes this one first.
//
// CySkalyr never redefines a CY_* macro: inlining, alignment, assertions and export attributes all
// come from CySokl (CY_FORCEINLINE, CY_VECTORCALL, CY_ALIGN, CY_ASSERT_MSG, CY_DLL_EXPORT...).
//
// Floating-point contract
// - Results are specified for strict IEEE-754 evaluation: no fast-math, no implicit FMA
//   contraction. CySkalyr::CySkalyr propagates -ffp-contract=off to GCC / Clang consumers; MSVC's
//   /fp:precise does not contract. cyskalyr::floatEnvironmentIsStrict() checks it at run time.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/platform/Platform.h"
#include "cysokl/types/Primitives.h"
#include "cysokl/types/Version.h"

#include <concepts>

#if CYSOKL_VERSION < 30001
#error "CySkalyr requires CySokl 0.3.1 or newer"
#endif

/// CYSKALYR_SHARED is defined (and propagated to consumers by the CySkalyr::CySkalyr target) when
/// CySkalyr is built as a shared library; CYSKALYR_BUILDING only while compiling CySkalyr itself.
#if defined(CYSKALYR_SHARED)
#if defined(CYSKALYR_BUILDING)
#define CYSKALYR_API CY_DLL_EXPORT
#else
#define CYSKALYR_API CY_DLL_IMPORT
#endif
#else
#define CYSKALYR_API
#endif

/// 1: the inline SIMD layer (simd/Float4.h) uses its scalar fallback even where SSE2 / NEON exist.
/// Results are bit-identical either way; the switch exists to test the fallback and to debug.
/// Set it through the CMake option CYSKALYR_SIMD_FORCE_SCALAR so that every module agrees.
#if !defined(CYSKALYR_SIMD_FORCE_SCALAR)
#define CYSKALYR_SIMD_FORCE_SCALAR 0
#endif

/// The compiled library's profiling mode, exported by CySkalyr::CySkalyr.
/// Inline/constexpr mathematics remain uninstrumented in both modes.
/// When not defined (a build that compiles the sources itself, as Cyngine does), it follows
/// CYINSIGHTLIB_ENABLED: the trace is on or off for the whole build.
#ifndef CYSKALYR_TRACE_ENABLED
#if defined(CYINSIGHTLIB_ENABLED)
#define CYSKALYR_TRACE_ENABLED CYINSIGHTLIB_ENABLED
#else
#define CYSKALYR_TRACE_ENABLED 0
#endif
#endif

namespace cyskalyr {

// i8..u64, f32, f64, usize... are CySokl's aliases: cyskalyr::f32 is cysokl::f32.
using namespace cysokl::primitives;

/// Scalar types the floating-point API is instantiated for.
template <typename T>
concept Real = std::same_as<T, f32> || std::same_as<T, f64>;

} // namespace cyskalyr
