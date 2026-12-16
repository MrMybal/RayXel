// CySokl - Platform.h
// Compile-time identification of the operating system, CPU architecture, compiler and build flavour.
//
// Every macro below is ALWAYS defined, to 0 or 1 (or to a value), so that it can be used with `#if`
// (never `#ifdef`). This header includes nothing: it is safe to include from anywhere.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

// ---------------------------------------------------------------------------------------------------
// Operating system
// ---------------------------------------------------------------------------------------------------
#define CYSOKL_OS_WINDOWS 0
#define CYSOKL_OS_LINUX 0
#define CYSOKL_OS_ANDROID 0
#define CYSOKL_OS_MACOS 0
#define CYSOKL_OS_IOS 0
#define CYSOKL_OS_FREEBSD 0
#define CYSOKL_OS_EMSCRIPTEN 0

#if defined(_WIN32)
#undef CYSOKL_OS_WINDOWS
#define CYSOKL_OS_WINDOWS 1
#define CYSOKL_OS_NAME "Windows"
#elif defined(__ANDROID__)
#undef CYSOKL_OS_ANDROID
#define CYSOKL_OS_ANDROID 1
#define CYSOKL_OS_NAME "Android"
#elif defined(__linux__)
#undef CYSOKL_OS_LINUX
#define CYSOKL_OS_LINUX 1
#define CYSOKL_OS_NAME "Linux"
#elif defined(__APPLE__) && defined(__MACH__)
// TARGET_OS_* come from <TargetConditionals.h>; avoid the include and rely on compiler macros.
#if defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__) || defined(__IPHONE_OS_VERSION_MIN_REQUIRED)
#undef CYSOKL_OS_IOS
#define CYSOKL_OS_IOS 1
#define CYSOKL_OS_NAME "iOS"
#else
#undef CYSOKL_OS_MACOS
#define CYSOKL_OS_MACOS 1
#define CYSOKL_OS_NAME "macOS"
#endif
#elif defined(__FreeBSD__)
#undef CYSOKL_OS_FREEBSD
#define CYSOKL_OS_FREEBSD 1
#define CYSOKL_OS_NAME "FreeBSD"
#elif defined(__EMSCRIPTEN__)
#undef CYSOKL_OS_EMSCRIPTEN
#define CYSOKL_OS_EMSCRIPTEN 1
#define CYSOKL_OS_NAME "Emscripten"
#else
#error "CySokl: unsupported operating system"
#endif

#define CYSOKL_OS_APPLE (CYSOKL_OS_MACOS || CYSOKL_OS_IOS)
#define CYSOKL_OS_POSIX (CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID || CYSOKL_OS_APPLE || CYSOKL_OS_FREEBSD || CYSOKL_OS_EMSCRIPTEN)
#define CYSOKL_OS_MOBILE (CYSOKL_OS_ANDROID || CYSOKL_OS_IOS)

// ---------------------------------------------------------------------------------------------------
// CPU architecture
// ---------------------------------------------------------------------------------------------------
#define CYSOKL_ARCH_X64 0
#define CYSOKL_ARCH_X86 0
#define CYSOKL_ARCH_ARM64 0
#define CYSOKL_ARCH_ARM32 0
#define CYSOKL_ARCH_WASM 0
#define CYSOKL_ARCH_RISCV64 0

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
// Note: _M_ARM64EC also defines _M_X64; ARM64EC code is treated as x64 (its intrinsics are emulated).
#undef CYSOKL_ARCH_X64
#define CYSOKL_ARCH_X64 1
#define CYSOKL_ARCH_NAME "x64"
#elif defined(__i386__) || defined(_M_IX86)
#undef CYSOKL_ARCH_X86
#define CYSOKL_ARCH_X86 1
#define CYSOKL_ARCH_NAME "x86"
#elif defined(__aarch64__) || defined(_M_ARM64)
#undef CYSOKL_ARCH_ARM64
#define CYSOKL_ARCH_ARM64 1
#define CYSOKL_ARCH_NAME "arm64"
#elif defined(__arm__) || defined(_M_ARM)
#undef CYSOKL_ARCH_ARM32
#define CYSOKL_ARCH_ARM32 1
#define CYSOKL_ARCH_NAME "arm32"
#elif defined(__wasm__)
#undef CYSOKL_ARCH_WASM
#define CYSOKL_ARCH_WASM 1
#define CYSOKL_ARCH_NAME "wasm"
#elif defined(__riscv) && (__riscv_xlen == 64)
#undef CYSOKL_ARCH_RISCV64
#define CYSOKL_ARCH_RISCV64 1
#define CYSOKL_ARCH_NAME "riscv64"
#else
#error "CySokl: unsupported CPU architecture"
#endif

#define CYSOKL_ARCH_X86_FAMILY (CYSOKL_ARCH_X64 || CYSOKL_ARCH_X86)
#define CYSOKL_ARCH_ARM_FAMILY (CYSOKL_ARCH_ARM64 || CYSOKL_ARCH_ARM32)

#if defined(_WIN64) || defined(__LP64__) || defined(_LP64) || (defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8)
#define CYSOKL_ARCH_64BIT 1
#else
#define CYSOKL_ARCH_64BIT 0
#endif

// ---------------------------------------------------------------------------------------------------
// Compiler
//   CYSOKL_COMPILER_MSVC     : the Microsoft front-end (cl.exe), NOT clang-cl.
//   CYSOKL_COMPILER_CLANG    : any Clang (including clang-cl and Apple Clang).
//   CYSOKL_COMPILER_CLANG_CL : Clang with the MSVC driver/ABI (also defines _MSC_VER).
//   CYSOKL_COMPILER_GCC      : GNU GCC (not Clang, which also defines __GNUC__).
//   CYSOKL_COMPILER_MSVC_ABI : any compiler targeting the MSVC ABI (cl.exe or clang-cl).
// ---------------------------------------------------------------------------------------------------
#define CYSOKL_COMPILER_MSVC 0
#define CYSOKL_COMPILER_CLANG 0
#define CYSOKL_COMPILER_CLANG_CL 0
#define CYSOKL_COMPILER_GCC 0

#if defined(__clang__)
#undef CYSOKL_COMPILER_CLANG
#define CYSOKL_COMPILER_CLANG 1
#define CYSOKL_COMPILER_VERSION (__clang_major__ * 10000 + __clang_minor__ * 100 + __clang_patchlevel__)
#if defined(_MSC_VER)
#undef CYSOKL_COMPILER_CLANG_CL
#define CYSOKL_COMPILER_CLANG_CL 1
#define CYSOKL_COMPILER_NAME "clang-cl"
#else
#define CYSOKL_COMPILER_NAME "clang"
#endif
#elif defined(_MSC_VER)
#undef CYSOKL_COMPILER_MSVC
#define CYSOKL_COMPILER_MSVC 1
#define CYSOKL_COMPILER_VERSION _MSC_FULL_VER
#define CYSOKL_COMPILER_NAME "msvc"
#elif defined(__GNUC__)
#undef CYSOKL_COMPILER_GCC
#define CYSOKL_COMPILER_GCC 1
#define CYSOKL_COMPILER_VERSION (__GNUC__ * 10000 + __GNUC_MINOR__ * 100 + __GNUC_PATCHLEVEL__)
#define CYSOKL_COMPILER_NAME "gcc"
#else
#error "CySokl: unsupported compiler (MSVC, Clang, clang-cl or GCC required)"
#endif

#define CYSOKL_COMPILER_MSVC_ABI (CYSOKL_COMPILER_MSVC || CYSOKL_COMPILER_CLANG_CL)
#define CYSOKL_COMPILER_GNU_LIKE (CYSOKL_COMPILER_GCC || CYSOKL_COMPILER_CLANG)

// MSVC only reports the real language level with /Zc:__cplusplus; _MSVC_LANG is always accurate.
#if defined(_MSVC_LANG)
#define CYSOKL_CPLUSPLUS _MSVC_LANG
#else
#define CYSOKL_CPLUSPLUS __cplusplus
#endif

#if CYSOKL_CPLUSPLUS < 202002L
#error "CySokl requires C++20 or later"
#endif

// ---------------------------------------------------------------------------------------------------
// Build flavour
//   CYSOKL_DEBUG may be forced by the user (-DCYSOKL_DEBUG=0/1); otherwise it follows NDEBUG.
// ---------------------------------------------------------------------------------------------------
#if !defined(CYSOKL_DEBUG)
#if defined(NDEBUG)
#define CYSOKL_DEBUG 0
#else
#define CYSOKL_DEBUG 1
#endif
#endif

// ---------------------------------------------------------------------------------------------------
// Build tier: exactly one of the three macros below is 1.
//
//   CYSOKL_BUILD_DEBUG        CYSOKL_DEBUG is 1: unoptimised, every check on.
//   CYSOKL_BUILD_DEVELOPMENT  optimised build that keeps diagnostics (CY_ENSURE reports, logs,
//                             profiling, cheats, editor hooks). Default of any NDEBUG build.
//   CYSOKL_BUILD_SHIPPING     what players get: define CYSOKL_BUILD_SHIPPING=1 project-wide
//                             (CMake: -DCYSOKL_BUILD_TIER=Shipping). Development-only code must be
//                             compiled out under `#if !CYSOKL_BUILD_SHIPPING`.
//
// Only CYSOKL_BUILD_SHIPPING is meant to be set by the build system; the other two are derived.
// Every module of a process must agree on the tier.
// ---------------------------------------------------------------------------------------------------
// Cyngine: the tier comes from the build configuration (CYNGINE_BUILD_SHIPPING, set by CyngineBuild
// for every module), so every module of the process agrees.
#if !defined(CYSOKL_BUILD_SHIPPING)
#if defined(CYNGINE_BUILD_SHIPPING)
#define CYSOKL_BUILD_SHIPPING CYNGINE_BUILD_SHIPPING
#else
#define CYSOKL_BUILD_SHIPPING 0
#endif
#endif

#if CYSOKL_BUILD_SHIPPING && CYSOKL_DEBUG
#error "CySokl: CYSOKL_BUILD_SHIPPING requires a release build (define NDEBUG or CYSOKL_DEBUG=0)"
#endif

#if CYSOKL_BUILD_SHIPPING
#define CYSOKL_BUILD_DEBUG 0
#define CYSOKL_BUILD_DEVELOPMENT 0
#define CYSOKL_BUILD_TIER_NAME "Shipping"
#elif CYSOKL_DEBUG
#define CYSOKL_BUILD_DEBUG 1
#define CYSOKL_BUILD_DEVELOPMENT 0
#define CYSOKL_BUILD_TIER_NAME "Debug"
#else
#define CYSOKL_BUILD_DEBUG 0
#define CYSOKL_BUILD_DEVELOPMENT 1
#define CYSOKL_BUILD_TIER_NAME "Development"
#endif

// Exceptions / RTTI availability (CySokl never requires either).
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || (defined(_MSC_VER) && defined(_CPPUNWIND))
#define CYSOKL_HAS_EXCEPTIONS 1
#else
#define CYSOKL_HAS_EXCEPTIONS 0
#endif

#if defined(__cpp_rtti) || defined(__GXX_RTTI) || (defined(_MSC_VER) && defined(_CPPRTTI))
#define CYSOKL_HAS_RTTI 1
#else
#define CYSOKL_HAS_RTTI 0
#endif

// Sanitizers active in the current translation unit.
#if defined(__has_feature)
#define CYSOKL_DETAIL_HAS_FEATURE(x) __has_feature(x)
#else
#define CYSOKL_DETAIL_HAS_FEATURE(x) 0
#endif

#if defined(__SANITIZE_ADDRESS__) || CYSOKL_DETAIL_HAS_FEATURE(address_sanitizer)
#define CYSOKL_ASAN_ACTIVE 1
#else
#define CYSOKL_ASAN_ACTIVE 0
#endif

#if defined(__SANITIZE_THREAD__) || CYSOKL_DETAIL_HAS_FEATURE(thread_sanitizer)
#define CYSOKL_TSAN_ACTIVE 1
#else
#define CYSOKL_TSAN_ACTIVE 0
#endif

// ---------------------------------------------------------------------------------------------------
// Compile-time SIMD baseline: what the compiler is ALLOWED to emit in this translation unit.
// This is NOT what the running CPU supports: use cysokl::cpuInfo() (platform/Cpu.h) for that.
// CySokl itself is always compiled for the architecture baseline (no -march=native).
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_ARCH_X64 || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
#define CYSOKL_SIMD_SSE2 1
#else
#define CYSOKL_SIMD_SSE2 0
#endif

#if defined(__SSE4_2__) || defined(__AVX__)
#define CYSOKL_SIMD_SSE42 1
#else
#define CYSOKL_SIMD_SSE42 0
#endif

#if defined(__AVX2__)
#define CYSOKL_SIMD_AVX2 1
#else
#define CYSOKL_SIMD_AVX2 0
#endif

#if defined(__AVX512F__)
#define CYSOKL_SIMD_AVX512 1
#else
#define CYSOKL_SIMD_AVX512 0
#endif

#if CYSOKL_ARCH_ARM64 || defined(__ARM_NEON) || defined(__ARM_NEON__)
#define CYSOKL_SIMD_NEON 1
#else
#define CYSOKL_SIMD_NEON 0
#endif

#if defined(__ARM_FEATURE_SVE)
#define CYSOKL_SIMD_SVE 1
#else
#define CYSOKL_SIMD_SVE 0
#endif
