// CySokl - Assert.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/diag/Assert.h"
#include "cysokl/diag/Trace.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if CYSOKL_OS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif CYSOKL_OS_APPLE
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace cysokl {
namespace {

struct HandlerSlot {
    AssertHandler handler;
    void* user;
};

/// Tiny spin lock: setting/reading the handler is rare and must not allocate or depend on
/// std::mutex being constructed (asserts may fire during static initialisation).
std::atomic_flag gLock = ATOMIC_FLAG_INIT;
HandlerSlot gSlot{nullptr, nullptr};

HandlerSlot loadSlot() noexcept {
    while (gLock.test_and_set(std::memory_order_acquire)) {
    }
    const HandlerSlot slot = gSlot;
    gLock.clear(std::memory_order_release);
    return slot;
}

thread_local int tReportDepth = 0;

const char* kindName(AssertKind kind) noexcept {
    switch (kind) {
    case AssertKind::Assert: return "Assertion";
    case AssertKind::Verify: return "Verify";
    case AssertKind::Ensure: return "Ensure";
    case AssertKind::Panic: return "Panic";
    }
    return "Assertion";
}

[[noreturn]] void abortProcess() noexcept {
    std::fflush(stderr);
    std::abort();
}

/// Calls the handler with re-entrancy protection; returns the action to apply.
AssertAction dispatch(const AssertInfo& info) noexcept {
    if (tReportDepth > 0) {
        // An assertion fired inside the handler itself: do not recurse.
        std::fprintf(stderr, "[CySokl] %s failed inside the assert handler: %s (%s:%d)\n", kindName(info.kind),
                     info.expression, info.file, info.line);
        abortProcess();
    }
    ++tReportDepth;
    if (info.kind == AssertKind::Ensure) {
        CYSOKL_TRACE_LOG(Warning, "CySokl/Diagnostics", info.message[0] != '\0' ? info.message : info.expression);
    } else {
        CYSOKL_TRACE_LOG(Error, "CySokl/Diagnostics", info.message[0] != '\0' ? info.message : info.expression);
    }
    const HandlerSlot slot = loadSlot();
    const AssertAction action =
        slot.handler != nullptr ? slot.handler(info, slot.user) : defaultAssertHandler(info, nullptr);
    --tReportDepth;
    return action;
}

bool apply(const AssertInfo& info, AssertAction action) noexcept {
    if (info.kind == AssertKind::Panic) {
        if (action == AssertAction::Break && isDebuggerAttached()) {
            CY_DEBUGBREAK();
        }
        abortProcess();
    }
    switch (action) {
    case AssertAction::Continue: return false;
    case AssertAction::Break: return true;
    case AssertAction::Abort: abortProcess();
    }
    return false;
}

} // namespace

AssertHandler setAssertHandler(AssertHandler handler, void* user) noexcept {
    while (gLock.test_and_set(std::memory_order_acquire)) {
    }
    const AssertHandler previous = gSlot.handler != nullptr ? gSlot.handler : &defaultAssertHandler;
    gSlot.handler = handler == &defaultAssertHandler ? nullptr : handler;
    gSlot.user = user;
    gLock.clear(std::memory_order_release);
    return previous;
}

AssertHandler assertHandler() noexcept {
    const HandlerSlot slot = loadSlot();
    return slot.handler != nullptr ? slot.handler : &defaultAssertHandler;
}

AssertAction defaultAssertHandler(const AssertInfo& info, void* /*user*/) noexcept {
    std::fprintf(stderr, "[CySokl] %s failed: %s\n", kindName(info.kind),
                 info.expression[0] != '\0' ? info.expression : "(panic)");
    if (info.message[0] != '\0') {
        std::fprintf(stderr, "  message : %s\n", info.message);
    }
    std::fprintf(stderr, "  location: %s:%d\n  function: %s\n", info.file, info.line, info.function);
    std::fflush(stderr);
    const bool debugger = isDebuggerAttached();
    if (info.kind == AssertKind::Ensure) {
        return debugger ? AssertAction::Break : AssertAction::Continue;
    }
    return debugger ? AssertAction::Break : AssertAction::Abort;
}

bool isDebuggerAttached() noexcept {
#if CYSOKL_OS_WINDOWS
    return IsDebuggerPresent() != 0;
#elif CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID
    FILE* file = std::fopen("/proc/self/status", "r");
    if (file == nullptr) {
        return false;
    }
    char line[256];
    bool traced = false;
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::strncmp(line, "TracerPid:", 10) == 0) {
            traced = std::strtol(line + 10, nullptr, 10) != 0;
            break;
        }
    }
    std::fclose(file);
    return traced;
#elif CYSOKL_OS_APPLE
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, static_cast<int>(getpid())};
    struct kinfo_proc proc;
    std::memset(&proc, 0, sizeof(proc));
    size_t size = sizeof(proc);
    if (sysctl(mib, 4, &proc, &size, nullptr, 0) != 0) {
        return false;
    }
    return (proc.kp_proc.p_flag & P_TRACED) != 0;
#else
    return false;
#endif
}

namespace detail {

bool reportAssertFailure(AssertKind kind, const char* expression, const char* file, int line,
                         const char* function) noexcept {
    const AssertInfo info{kind, expression != nullptr ? expression : "", "", file, function, line};
    return apply(info, dispatch(info));
}

bool reportAssertFailureFmt(AssertKind kind, const char* expression, const char* file, int line, const char* function,
                            const char* format, ...) noexcept {
    char message[1024];
    message[0] = '\0';
    if (format != nullptr) {
        va_list args;
        va_start(args, format);
        std::vsnprintf(message, sizeof(message), format, args);
        va_end(args);
    }
    const AssertInfo info{kind, expression != nullptr ? expression : "", message, file, function, line};
    return apply(info, dispatch(info));
}

void panic(const char* file, int line, const char* function, const char* format, ...) noexcept {
    char message[1024];
    message[0] = '\0';
    if (format != nullptr) {
        va_list args;
        va_start(args, format);
        std::vsnprintf(message, sizeof(message), format, args);
        va_end(args);
    }
    const AssertInfo info{AssertKind::Panic, "", message, file, function, line};
    apply(info, dispatch(info));
    abortProcess(); // apply() never returns for a Panic; keeps [[noreturn]] honest.
}

} // namespace detail
} // namespace cysokl
