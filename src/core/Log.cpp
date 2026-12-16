#include "rayxel/core/Log.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>

namespace rayxel {

namespace {
std::atomic<LogSink> gSink{nullptr};
std::atomic<void*> gSinkUser{nullptr};
} // namespace

void setLogSink(LogSink sink, void* user) noexcept {
    gSinkUser.store(user, std::memory_order_release);
    gSink.store(sink, std::memory_order_release);
}

namespace detail {

void log(LogLevel level, const char* format, ...) noexcept {
    char text[1024];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(text, sizeof(text), format, arguments);
    va_end(arguments);
    if (const LogSink sink = gSink.load(std::memory_order_acquire)) {
        sink(level, text, gSinkUser.load(std::memory_order_acquire));
        return;
    }
    std::fprintf(stderr, "[RayXel] %s%s\n", level == LogLevel::Error ? "Error: " : level == LogLevel::Warning ? "Warning: " : "", text);
}

} // namespace detail
} // namespace rayxel
