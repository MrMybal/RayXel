// CySokl - Macros.h
// Portable compiler attributes, optimisation hints, DLL export helpers and class boilerplate macros.
//
// Includes only Platform.h. No OS header, no standard header.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Platform.h"

// ---------------------------------------------------------------------------------------------------
// Token helpers
// ---------------------------------------------------------------------------------------------------
#define CY_STRINGIFY_IMPL(x) #x
#define CY_STRINGIFY(x) CY_STRINGIFY_IMPL(x)
#define CY_CONCAT_IMPL(a, b) a##b
#define CY_CONCAT(a, b) CY_CONCAT_IMPL(a, b)

/// Unique identifier for macro-generated locals: CY_ANON_VAR(guard_) -> guard_42
#if defined(__COUNTER__)
#define CY_ANON_VAR(prefix) CY_CONCAT(prefix, __COUNTER__)
#else
#define CY_ANON_VAR(prefix) CY_CONCAT(prefix, __LINE__)
#endif

#define CY_UNUSED(x) static_cast<void>(x)

/// Number of elements of a C array (compile-time error for pointers).
template <typename T, decltype(sizeof(0)) N>
char (&cysoklDetailArrayCountHelper(T (&)[N]))[N];
#define CY_ARRAY_COUNT(arr) (sizeof(cysoklDetailArrayCountHelper(arr)))

// ---------------------------------------------------------------------------------------------------
// Inlining / calling hints
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_COMPILER_MSVC
#define CY_FORCEINLINE __forceinline
#define CY_NOINLINE __declspec(noinline)
#define CY_RESTRICT __restrict
#define CY_NORETURN __declspec(noreturn)
#define CY_VECTORCALL __vectorcall
#define CY_FUNCTION_NAME __FUNCSIG__
#else
#define CY_FORCEINLINE inline __attribute__((always_inline))
#define CY_NOINLINE __attribute__((noinline))
#define CY_RESTRICT __restrict__
#define CY_NORETURN __attribute__((noreturn))
#if CYSOKL_COMPILER_CLANG_CL && (CYSOKL_ARCH_X64 || CYSOKL_ARCH_X86)
#define CY_VECTORCALL __vectorcall
#else
#define CY_VECTORCALL
#endif
#define CY_FUNCTION_NAME __PRETTY_FUNCTION__
#endif

/// Cold, rarely executed function (error paths): keeps hot code compact.
#if CYSOKL_COMPILER_GNU_LIKE
#define CY_COLD __attribute__((cold))
#else
#define CY_COLD
#endif

// ---------------------------------------------------------------------------------------------------
// Branch / optimisation hints
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_COMPILER_GNU_LIKE
#define CY_LIKELY(x) (__builtin_expect(!!(x), 1))
#define CY_UNLIKELY(x) (__builtin_expect(!!(x), 0))
#else
#define CY_LIKELY(x) (!!(x))
#define CY_UNLIKELY(x) (!!(x))
#endif

/// Tells the optimiser `cond` is always true. Undefined behaviour if it is not: never use for
/// validation, only to document an invariant already checked elsewhere.
#if CYSOKL_COMPILER_MSVC
#define CY_ASSUME(cond) __assume(cond)
#elif CYSOKL_COMPILER_CLANG
#define CY_ASSUME(cond) __builtin_assume(cond)
#elif CYSOKL_COMPILER_GCC && (__GNUC__ >= 13)
#define CY_ASSUME(cond) __attribute__((assume(cond)))
#else
#define CY_ASSUME(cond) ((cond) ? static_cast<void>(0) : __builtin_unreachable())
#endif

#if CYSOKL_COMPILER_MSVC
#define CY_UNREACHABLE() __assume(0)
#else
#define CY_UNREACHABLE() __builtin_unreachable()
#endif

/// Hints that `ptr` is aligned on `align` bytes (power of two). Evaluates to the pointer.
#if CYSOKL_COMPILER_GNU_LIKE
#define CY_ASSUME_ALIGNED(ptr, align) __builtin_assume_aligned((ptr), (align))
#else
#define CY_ASSUME_ALIGNED(ptr, align) (ptr)
#endif

/// Software prefetch for reading (locality 3 = keep in all cache levels).
#if CYSOKL_COMPILER_GNU_LIKE
#define CY_PREFETCH(addr) __builtin_prefetch((addr), 0, 3)
#define CY_PREFETCH_WRITE(addr) __builtin_prefetch((addr), 1, 3)
#else
#define CY_PREFETCH(addr) static_cast<void>(addr)
#define CY_PREFETCH_WRITE(addr) static_cast<void>(addr)
#endif

/// Hardware breakpoint; an expression of type void (usable inside ?: ).
#if CYSOKL_COMPILER_MSVC_ABI
#define CY_DEBUGBREAK() __debugbreak()
#elif CYSOKL_COMPILER_CLANG
#define CY_DEBUGBREAK() __builtin_debugtrap()
#elif CYSOKL_ARCH_X86_FAMILY
inline __attribute__((always_inline)) void cysoklDetailDebugBreak() noexcept { __asm__ volatile("int3"); }
#define CY_DEBUGBREAK() cysoklDetailDebugBreak()
#elif CYSOKL_ARCH_ARM64
inline __attribute__((always_inline)) void cysoklDetailDebugBreak() noexcept { __asm__ volatile("brk #0xf000"); }
#define CY_DEBUGBREAK() cysoklDetailDebugBreak()
#else
#define CY_DEBUGBREAK() __builtin_trap()
#endif

// Local optimisation switches (debugging a single function in an optimised build).
#if CYSOKL_COMPILER_MSVC
#define CY_OPTIMIZE_OFF __pragma(optimize("", off))
#define CY_OPTIMIZE_ON __pragma(optimize("", on))
#elif CYSOKL_COMPILER_CLANG
#define CY_OPTIMIZE_OFF _Pragma("clang optimize off")
#define CY_OPTIMIZE_ON _Pragma("clang optimize on")
#elif CYSOKL_COMPILER_GCC
#define CY_OPTIMIZE_OFF _Pragma("GCC push_options") _Pragma("GCC optimize(\"O0\")")
#define CY_OPTIMIZE_ON _Pragma("GCC pop_options")
#endif

// ---------------------------------------------------------------------------------------------------
// Warning control
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_COMPILER_MSVC
#define CY_WARNING_PUSH __pragma(warning(push))
#define CY_WARNING_POP __pragma(warning(pop))
#define CY_WARNING_DISABLE_MSVC(id) __pragma(warning(disable : id))
#define CY_WARNING_DISABLE_GNU(name)
#elif CYSOKL_COMPILER_CLANG
#define CY_WARNING_PUSH _Pragma("clang diagnostic push")
#define CY_WARNING_POP _Pragma("clang diagnostic pop")
#define CY_WARNING_DISABLE_MSVC(id)
#define CY_WARNING_DISABLE_GNU(name) _Pragma(CY_STRINGIFY(clang diagnostic ignored name))
#else
#define CY_WARNING_PUSH _Pragma("GCC diagnostic push")
#define CY_WARNING_POP _Pragma("GCC diagnostic pop")
#define CY_WARNING_DISABLE_MSVC(id)
#define CY_WARNING_DISABLE_GNU(name) _Pragma(CY_STRINGIFY(GCC diagnostic ignored name))
#endif

// ---------------------------------------------------------------------------------------------------
// Alignment
// ---------------------------------------------------------------------------------------------------
#define CY_ALIGN(n) alignas(n)

/// Destructive interference size used to separate data written by different threads.
/// 64 bytes on every supported target by default (x64, most ARM64 cores). Apple M-series cores use
/// 128-byte lines at L2: define CY_CACHELINE_SIZE=128 project-wide if that matters for you.
#if !defined(CY_CACHELINE_SIZE)
#define CY_CACHELINE_SIZE 64
#endif

/// Widest SIMD register in bytes on any supported target (AVX-512 = 64).
#define CY_SIMD_ALIGN 64

// ---------------------------------------------------------------------------------------------------
// Symbol visibility / DLL export
//
// Every Cyngine module defines its own API macro on top of these:
//
//     #if defined(MYMODULE_SHARED)
//     #  if defined(MYMODULE_BUILDING)
//     #    define MYMODULE_API CY_DLL_EXPORT
//     #  else
//     #    define MYMODULE_API CY_DLL_IMPORT
//     #  endif
//     #else
//     #  define MYMODULE_API
//     #endif
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_OS_WINDOWS
#define CY_DLL_EXPORT __declspec(dllexport)
#define CY_DLL_IMPORT __declspec(dllimport)
#define CY_HIDDEN
#else
#define CY_DLL_EXPORT __attribute__((visibility("default")))
#define CY_DLL_IMPORT __attribute__((visibility("default")))
#define CY_HIDDEN __attribute__((visibility("hidden")))
#endif

/// Shorthand used by modules that only ever export (plugins, hot-reloadable DLLs).
#define CY_EXPORT CY_DLL_EXPORT
#define CY_IMPORT CY_DLL_IMPORT

/// C linkage export of a plugin entry point: CY_EXTERN_C_EXPORT int cyPluginVersion();
#define CY_EXTERN_C_EXPORT extern "C" CY_DLL_EXPORT

/// CySokl's own API macro. CYSOKL_SHARED is defined (and propagated to consumers by the
/// CySokl::CySokl target) when CySokl is built as a shared library (CYSOKL_BUILD_SHARED=ON);
/// CYSOKL_BUILDING is defined only while compiling CySokl itself.
#if defined(CYSOKL_SHARED)
#if defined(CYSOKL_BUILDING)
#define CYSOKL_API CY_DLL_EXPORT
#else
#define CYSOKL_API CY_DLL_IMPORT
#endif
#else
#define CYSOKL_API
#endif

// ---------------------------------------------------------------------------------------------------
// Class boilerplate
// ---------------------------------------------------------------------------------------------------
#define CY_NON_COPYABLE(Type)                                                                      \
    Type(const Type&) = delete;                                                                    \
    Type& operator=(const Type&) = delete

#define CY_NON_MOVABLE(Type)                                                                       \
    Type(Type&&) = delete;                                                                         \
    Type& operator=(Type&&) = delete

#define CY_NON_COPYABLE_NON_MOVABLE(Type)                                                          \
    CY_NON_COPYABLE(Type);                                                                         \
    CY_NON_MOVABLE(Type)

#define CY_DEFAULT_MOVABLE(Type)                                                                   \
    Type(Type&&) noexcept = default;                                                               \
    Type& operator=(Type&&) noexcept = default

// ---------------------------------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------------------------------
/// Empty-member optimisation that also works on MSVC (which ignores [[no_unique_address]]).
#if CYSOKL_COMPILER_MSVC_ABI
#define CY_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#else
#define CY_NO_UNIQUE_ADDRESS [[no_unique_address]]
#endif

/// printf-style format checking on GCC/Clang: CY_PRINTF_FORMAT(2, 3) for (ctx, fmt, ...).
#if CYSOKL_COMPILER_GNU_LIKE
#define CY_PRINTF_FORMAT(fmtIndex, firstArg) __attribute__((format(printf, fmtIndex, firstArg)))
#else
#define CY_PRINTF_FORMAT(fmtIndex, firstArg)
#endif

/// Disables sanitizer instrumentation for one function (lock-free code with intended races).
#if CYSOKL_COMPILER_GNU_LIKE
#define CY_NO_SANITIZE_ADDRESS __attribute__((no_sanitize_address))
#elif CYSOKL_COMPILER_MSVC
#define CY_NO_SANITIZE_ADDRESS __declspec(no_sanitize_address)
#else
#define CY_NO_SANITIZE_ADDRESS
#endif
