// CySokl - AddressWait.cpp: waitOnAddress, wakeOneOnAddress, wakeAllOnAddress.
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/thread/AddressWait.h"

#include "cysokl/platform/Platform.h"

#if CYSOKL_OS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// WaitOnAddress and its two wakes are not in kernel32's import library.
#pragma comment(lib, "synchronization.lib")
#elif CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID
#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif CYSOKL_OS_APPLE
#include <cstdint>
// The calls libc++ itself uses for std::atomic::wait. Not declared in a public header.
extern "C" int __ulock_wait(uint32_t operation, void* address, uint64_t value, uint32_t timeoutMicroseconds);
extern "C" int __ulock_wake(uint32_t operation, void* address, uint64_t wakeValue);
#else
#error "cysokl/thread/AddressWait.h: no wait-on-address primitive is written for this system"
#endif

namespace cysokl {

// The system is handed the address of the atomic itself: that is only right when the atomic is
// nothing more than its value.
static_assert(sizeof(std::atomic<u32>) == sizeof(u32) && alignof(std::atomic<u32>) == alignof(u32));

namespace {

[[nodiscard]] void* addressOf(const std::atomic<u32>& word) noexcept {
    return const_cast<void*>(static_cast<const void*>(&word));
}

} // namespace

#if CYSOKL_OS_WINDOWS

void waitOnAddress(const std::atomic<u32>& word, u32 expected) noexcept {
    ::WaitOnAddress(addressOf(word), &expected, sizeof(u32), INFINITE);
}
void wakeOneOnAddress(const std::atomic<u32>& word) noexcept { ::WakeByAddressSingle(addressOf(word)); }
void wakeAllOnAddress(const std::atomic<u32>& word) noexcept { ::WakeByAddressAll(addressOf(word)); }

#elif CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID

void waitOnAddress(const std::atomic<u32>& word, u32 expected) noexcept {
    // Returns at once (EAGAIN) when the word differs, and on a signal (EINTR): both are the
    // "woken for no reason" the caller has to expect anyway.
    ::syscall(SYS_futex, addressOf(word), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}
void wakeOneOnAddress(const std::atomic<u32>& word) noexcept {
    ::syscall(SYS_futex, addressOf(word), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}
void wakeAllOnAddress(const std::atomic<u32>& word) noexcept {
    ::syscall(SYS_futex, addressOf(word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

#elif CYSOKL_OS_APPLE

namespace {
constexpr uint32_t kCompareAndWait = 1;   // UL_COMPARE_AND_WAIT
constexpr uint32_t kWakeAll = 0x00000100; // ULF_WAKE_ALL
constexpr uint32_t kNoErrno = 0x01000000; // ULF_NO_ERRNO
} // namespace

void waitOnAddress(const std::atomic<u32>& word, u32 expected) noexcept {
    ::__ulock_wait(kCompareAndWait | kNoErrno, addressOf(word), expected, 0);
}
void wakeOneOnAddress(const std::atomic<u32>& word) noexcept {
    ::__ulock_wake(kCompareAndWait | kNoErrno, addressOf(word), 0);
}
void wakeAllOnAddress(const std::atomic<u32>& word) noexcept {
    ::__ulock_wake(kCompareAndWait | kNoErrno | kWakeAll, addressOf(word), 0);
}

#endif

} // namespace cysokl
