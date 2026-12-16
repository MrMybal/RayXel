// CySokl - Assert.h
// Assertion macros with a process-wide injectable handler (Cyngine Core plugs its crash handler /
// logger here, without CySokl depending on it).
//
//   CY_ASSERT(expr)            debug-only check (expr NOT evaluated when asserts are disabled).
//   CY_ASSERT_MSG(expr, fmt, ...)  same, with a printf-style message.
//   CY_VERIFY(expr)            expr ALWAYS evaluated; checked only when asserts are enabled.
//                              Yields the boolean value: if (!CY_VERIFY(ok)) return;
//   CY_ENSURE(expr)            checked in ALL builds, non-fatal by default, reported once per call
//                              site. Yields the boolean value: if (!CY_ENSURE(ptr)) return;
//                              In Shipping builds the expression is still evaluated and its
//                              value returned, but nothing is reported.
//   CY_PANIC(fmt, ...)         unconditional fatal error, in all builds.
//
// Asserts are enabled when CYSOKL_ENABLE_ASSERTS is 1 (defaults to CYSOKL_DEBUG). Ensure reports
// are enabled when CYSOKL_ENABLE_ENSURES is 1 (defaults to 1, except in Shipping builds).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <atomic>

#if !defined(CYSOKL_ENABLE_ASSERTS)
#define CYSOKL_ENABLE_ASSERTS CYSOKL_DEBUG
#endif

#if !defined(CYSOKL_ENABLE_ENSURES)
#define CYSOKL_ENABLE_ENSURES (!CYSOKL_BUILD_SHIPPING)
#endif

namespace cysokl {

enum class AssertKind : u8 {
    Assert, ///< CY_ASSERT / CY_ASSERT_MSG
    Verify, ///< CY_VERIFY / CY_VERIFY_MSG
    Ensure, ///< CY_ENSURE / CY_ENSURE_MSG (non-fatal by default)
    Panic,  ///< CY_PANIC and internal unrecoverable errors (Result::value() on error...)
};

/// What the failing call site must do after the handler returns.
enum class AssertAction : u8 {
    Continue, ///< Ignore and continue execution (always the case for a handled Ensure).
    Break,    ///< Trigger a debugger breakpoint at the call site, then continue.
    Abort,    ///< Terminate the process (std::abort).
};

struct AssertInfo {
    AssertKind kind;
    const char* expression; ///< Stringified expression ("" for CY_PANIC).
    const char* message;    ///< Formatted message, never null ("" when none).
    const char* file;
    const char* function;
    int line;
};

/// Handler signature. Called from the failing thread; may be called concurrently from several
/// threads. A Panic always aborts after the handler returns, whatever the returned action.
using AssertHandler = AssertAction (*)(const AssertInfo& info, void* user);

/// Installs a handler (nullptr restores the default one). Returns the previous handler.
CYSOKL_API AssertHandler setAssertHandler(AssertHandler handler, void* user = nullptr) noexcept;

/// Current handler (the default handler when none was installed).
[[nodiscard]] CYSOKL_API AssertHandler assertHandler() noexcept;

/// Built-in handler: prints to stderr; Assert/Verify/Panic -> Break when a debugger is attached,
/// otherwise Abort; Ensure -> Continue.
CYSOKL_API AssertAction defaultAssertHandler(const AssertInfo& info, void* user) noexcept;

/// True if a debugger is attached to the process (Windows, Linux/Android, Apple; false elsewhere).
[[nodiscard]] CYSOKL_API bool isDebuggerAttached() noexcept;

namespace detail {

/// Formats the message, calls the handler, aborts on AssertAction::Abort (or for Panic).
/// Returns true when the call site must break into the debugger.
CY_COLD CYSOKL_API bool reportAssertFailure(AssertKind kind, const char* expression, const char* file,
                                            int line, const char* function) noexcept;
CY_COLD CYSOKL_API bool reportAssertFailureFmt(AssertKind kind, const char* expression, const char* file,
                                               int line, const char* function, const char* format, ...) noexcept
    CY_PRINTF_FORMAT(6, 7);

/// Panic entry point: never returns.
CY_NORETURN CY_COLD CYSOKL_API void panic(const char* file, int line, const char* function, const char* format,
                                          ...) noexcept CY_PRINTF_FORMAT(4, 5);

/// Returns true the first time it is called for `flag` (thread-safe).
[[nodiscard]] inline bool firstTime(std::atomic<bool>& flag) noexcept {
    return !flag.load(std::memory_order_relaxed) && !flag.exchange(true, std::memory_order_relaxed);
}

} // namespace detail
} // namespace cysokl

// ---------------------------------------------------------------------------------------------------
// Implementation macros. Written for every preprocessor, including MSVC's traditional one
// (no __VA_OPT__, no reliance on /Zc:preprocessor in consumer projects).
// ---------------------------------------------------------------------------------------------------
#define CYSOKL_DETAIL_FAIL(kind, exprText)                                                         \
    (::cysokl::detail::reportAssertFailure(kind, exprText, __FILE__, __LINE__, CY_FUNCTION_NAME)   \
         ? CY_DEBUGBREAK()                                                                         \
         : static_cast<void>(0))

#define CYSOKL_DETAIL_FAIL_MSG(kind, exprText, ...)                                                \
    (::cysokl::detail::reportAssertFailureFmt(kind, exprText, __FILE__, __LINE__, CY_FUNCTION_NAME, \
                                              __VA_ARGS__)                                         \
         ? CY_DEBUGBREAK()                                                                         \
         : static_cast<void>(0))

/// true the first time this call site executes (one static flag per expansion, shared across TUs).
#define CYSOKL_DETAIL_FIRST_TIME()                                                                 \
    ([]() noexcept -> bool {                                                                       \
        static ::std::atomic<bool> cyReported{false};                                              \
        return ::cysokl::detail::firstTime(cyReported);                                            \
    }())

#if CYSOKL_ENABLE_ASSERTS
#define CY_ASSERT(expr)                                                                            \
    (CY_LIKELY(expr) ? static_cast<void>(0) : CYSOKL_DETAIL_FAIL(::cysokl::AssertKind::Assert, #expr))
#define CY_ASSERT_MSG(expr, ...)                                                                   \
    (CY_LIKELY(expr) ? static_cast<void>(0)                                                        \
                     : CYSOKL_DETAIL_FAIL_MSG(::cysokl::AssertKind::Assert, #expr, __VA_ARGS__))
#define CY_VERIFY(expr)                                                                            \
    (CY_LIKELY(expr) ? true : (CYSOKL_DETAIL_FAIL(::cysokl::AssertKind::Verify, #expr), false))
#define CY_VERIFY_MSG(expr, ...)                                                                   \
    (CY_LIKELY(expr) ? true : (CYSOKL_DETAIL_FAIL_MSG(::cysokl::AssertKind::Verify, #expr, __VA_ARGS__), false))
#else
// sizeof keeps the expression type-checked (and silences unused warnings) without evaluating it.
#define CY_ASSERT(expr) static_cast<void>(sizeof(!(expr)))
#define CY_ASSERT_MSG(expr, ...) static_cast<void>(sizeof(!(expr)))
#define CY_VERIFY(expr) (!!(expr))
#define CY_VERIFY_MSG(expr, ...) (!!(expr))
#endif

/// Always evaluated (all builds); reported once per call site; evaluates to the condition.
#if CYSOKL_ENABLE_ENSURES
#define CY_ENSURE(expr)                                                                           \
    (CY_LIKELY(expr) ? true                                                                        \
                     : ((CYSOKL_DETAIL_FIRST_TIME() ? CYSOKL_DETAIL_FAIL(::cysokl::AssertKind::Ensure, #expr) \
                                                    : static_cast<void>(0)),                       \
                        false))
#define CY_ENSURE_MSG(expr, ...)                                                                   \
    (CY_LIKELY(expr) ? true                                                                        \
                     : ((CYSOKL_DETAIL_FIRST_TIME()                                                \
                             ? CYSOKL_DETAIL_FAIL_MSG(::cysokl::AssertKind::Ensure, #expr, __VA_ARGS__) \
                             : static_cast<void>(0)),                                              \
                        false))
#else
#define CY_ENSURE(expr) (!!(expr))
#define CY_ENSURE_MSG(expr, ...) (!!(expr))
#endif

/// Unconditional fatal error with a printf-style message (all builds). Never returns.
#define CY_PANIC(...) ::cysokl::detail::panic(__FILE__, __LINE__, CY_FUNCTION_NAME, __VA_ARGS__)
