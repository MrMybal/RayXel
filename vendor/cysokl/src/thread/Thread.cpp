// CySokl - Thread.cpp: Mutex, ConditionVariable, Thread, thisThread, clocks.
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/thread/Thread.h"

#include "cysokl/memory/Allocator.h"
#include "cysokl/platform/Platform.h"
#include "cysokl/text/FixedString.h"
#include "cysokl/text/Utf.h"
#include "cysokl/thread/Mutex.h"
#include "cysokl/time/Clock.h"

#include <new>

#if CYSOKL_OS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <process.h>
#else
#include <cerrno>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#if CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID
#include <sys/syscall.h>
#endif
#endif

namespace cysokl {

// ---------------------------------------------------------------------------------------------
// Mutex and ConditionVariable
// ---------------------------------------------------------------------------------------------
#if CYSOKL_OS_WINDOWS

static_assert(sizeof(SRWLOCK) == sizeof(void*) && sizeof(CONDITION_VARIABLE) == sizeof(void*));

void Mutex::lock() noexcept { ::AcquireSRWLockExclusive(reinterpret_cast<SRWLOCK*>(&native_)); }
bool Mutex::tryLock() noexcept { return ::TryAcquireSRWLockExclusive(reinterpret_cast<SRWLOCK*>(&native_)) != 0; }
void Mutex::unlock() noexcept { ::ReleaseSRWLockExclusive(reinterpret_cast<SRWLOCK*>(&native_)); }

void ConditionVariable::wait(Mutex& mutex) noexcept {
    ::SleepConditionVariableSRW(reinterpret_cast<CONDITION_VARIABLE*>(&native_),
                                reinterpret_cast<SRWLOCK*>(&mutex.native_), INFINITE, 0);
}

bool ConditionVariable::waitFor(Mutex& mutex, u64 nanoseconds) noexcept {
    // Rounded up to the millisecond: never return before the requested time for lack of precision.
    u64 milliseconds = (nanoseconds + kNanosecondsPerMillisecond - 1) / kNanosecondsPerMillisecond;
    if (milliseconds >= INFINITE) {
        milliseconds = INFINITE - 1;
    }
    return ::SleepConditionVariableSRW(reinterpret_cast<CONDITION_VARIABLE*>(&native_),
                                       reinterpret_cast<SRWLOCK*>(&mutex.native_),
                                       static_cast<DWORD>(milliseconds), 0) != 0;
}

void ConditionVariable::notifyOne() noexcept { ::WakeConditionVariable(reinterpret_cast<CONDITION_VARIABLE*>(&native_)); }
void ConditionVariable::notifyAll() noexcept {
    ::WakeAllConditionVariable(reinterpret_cast<CONDITION_VARIABLE*>(&native_));
}

#else // POSIX

static_assert(sizeof(pthread_mutex_t) <= 64 && alignof(pthread_mutex_t) <= 8);
static_assert(sizeof(pthread_cond_t) <= 64 && alignof(pthread_cond_t) <= 8);

namespace {
[[nodiscard]] pthread_mutex_t* nativeMutex(unsigned char* storage) noexcept {
    return reinterpret_cast<pthread_mutex_t*>(storage);
}
[[nodiscard]] pthread_cond_t* nativeCondition(unsigned char* storage) noexcept {
    return reinterpret_cast<pthread_cond_t*>(storage);
}
} // namespace

#if CYSOKL_OS_APPLE
Mutex::Mutex() noexcept { ::pthread_mutex_init(nativeMutex(native_), nullptr); }
#endif
Mutex::~Mutex() { ::pthread_mutex_destroy(nativeMutex(native_)); }
void Mutex::lock() noexcept { ::pthread_mutex_lock(nativeMutex(native_)); }
bool Mutex::tryLock() noexcept { return ::pthread_mutex_trylock(nativeMutex(native_)) == 0; }
void Mutex::unlock() noexcept { ::pthread_mutex_unlock(nativeMutex(native_)); }

ConditionVariable::ConditionVariable() noexcept {
    pthread_condattr_t attributes;
    ::pthread_condattr_init(&attributes);
#if !CYSOKL_OS_APPLE
    // Timed waits count on the monotonic clock: changing the date never shortens or lengthens them.
    ::pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
#endif
    ::pthread_cond_init(nativeCondition(native_), &attributes);
    ::pthread_condattr_destroy(&attributes);
}
ConditionVariable::~ConditionVariable() { ::pthread_cond_destroy(nativeCondition(native_)); }

void ConditionVariable::wait(Mutex& mutex) noexcept {
    ::pthread_cond_wait(nativeCondition(native_), nativeMutex(mutex.native_));
}

bool ConditionVariable::waitFor(Mutex& mutex, u64 nanoseconds) noexcept {
    timespec deadline{};
#if CYSOKL_OS_APPLE
    ::clock_gettime(CLOCK_REALTIME, &deadline);
#else
    ::clock_gettime(CLOCK_MONOTONIC, &deadline);
#endif
    const u64 total = static_cast<u64>(deadline.tv_nsec) + nanoseconds % kNanosecondsPerSecond;
    deadline.tv_sec += static_cast<time_t>(nanoseconds / kNanosecondsPerSecond + total / kNanosecondsPerSecond);
    deadline.tv_nsec = static_cast<long>(total % kNanosecondsPerSecond);
    return ::pthread_cond_timedwait(nativeCondition(native_), nativeMutex(mutex.native_), &deadline) == 0;
}

void ConditionVariable::notifyOne() noexcept { ::pthread_cond_signal(nativeCondition(native_)); }
void ConditionVariable::notifyAll() noexcept { ::pthread_cond_broadcast(nativeCondition(native_)); }

#endif

// ---------------------------------------------------------------------------------------------
// Thread
// ---------------------------------------------------------------------------------------------
namespace {

/// What a new thread receives. It owns it and frees it.
struct ThreadStart {
    Thread::Entry entry;
    FixedString<63> name;
};

void runThread(ThreadStart* start) noexcept {
    thisThread::setName(start->name.c_str());
    start->entry();
    allocatorDelete(GlobalAllocator{}, start);
}

#if CYSOKL_OS_WINDOWS
unsigned __stdcall threadMain(void* argument) {
    runThread(static_cast<ThreadStart*>(argument));
    return 0;
}
#else
void* threadMain(void* argument) {
    runThread(static_cast<ThreadStart*>(argument));
    return nullptr;
}
#endif

} // namespace

Status Thread::start(Entry entry, const Desc& desc) noexcept {
    if (native_ != 0) {
        return Status(ErrorCode::InvalidState, "this Thread already runs a thread");
    }
    if (!entry) {
        return Status(ErrorCode::InvalidArgument, "a Thread needs something to run");
    }

    // A stack size the system cannot give is refused here: a thread that runs with another one than
    // the caller asked for overflows much later, or wastes memory in silence.
#if CYSOKL_OS_WINDOWS
    if (static_cast<u64>(desc.stackSize) > 0xFFFFFFFFull) {
        return Status(ErrorCode::InvalidArgument, "the stack size does not fit in 32 bits");
    }
#else
    pthread_attr_t attributes;
    ::pthread_attr_init(&attributes);
    if (desc.stackSize != 0) {
        // Some systems only take whole pages. A size that wraps around gives 0, which is refused.
        const auto page = static_cast<usize>(::sysconf(_SC_PAGESIZE));
        const usize rounded = (desc.stackSize + page - 1) / page * page;
        if (::pthread_attr_setstacksize(&attributes, rounded) != 0) {
            ::pthread_attr_destroy(&attributes);
            return Status(ErrorCode::InvalidArgument, "the system does not accept this stack size");
        }
    }
#endif

    ThreadStart* start = allocatorNew<ThreadStart>(GlobalAllocator{});
    if (start == nullptr) {
#if !CYSOKL_OS_WINDOWS
        ::pthread_attr_destroy(&attributes);
#endif
        return Status(ErrorCode::OutOfMemory);
    }
    start->entry = std::move(entry);
    start->name = desc.name != nullptr ? desc.name : "Thread";

#if CYSOKL_OS_WINDOWS
    unsigned identifier = 0;
    // Without the flag the size is what Windows commits at once, and the reserve, which is the real
    // limit, stays the one of the executable.
    const uintptr_t handle = ::_beginthreadex(nullptr, static_cast<unsigned>(desc.stackSize), &threadMain, start,
                                              STACK_SIZE_PARAM_IS_A_RESERVATION, &identifier);
    if (handle == 0) {
        allocatorDelete(GlobalAllocator{}, start);
        return Status(ErrorCode::Unavailable, "the system refused to create a thread");
    }
    native_ = static_cast<uptr>(handle);
    id_ = identifier;
#else
    pthread_t thread{};
    const int created = ::pthread_create(&thread, &attributes, &threadMain, start);
    ::pthread_attr_destroy(&attributes);
    if (created != 0) {
        allocatorDelete(GlobalAllocator{}, start);
        // The size is the only attribute: EINVAL means that it does not even hold the thread's own data.
        return created == EINVAL ? Status(ErrorCode::InvalidArgument, "the stack size is too small")
                                 : Status(ErrorCode::Unavailable, "the system refused to create a thread");
    }
    static_assert(sizeof(pthread_t) <= sizeof(uptr));
    native_ = static_cast<uptr>(thread);
    // The thread's own identifier is only known to itself; the pthread handle is unique while it lives.
    id_ = static_cast<u64>(native_);
#endif
    return Status::success();
}

void Thread::join() noexcept {
    if (native_ == 0) {
        return;
    }
#if CYSOKL_OS_WINDOWS
    const HANDLE handle = reinterpret_cast<HANDLE>(native_);
    ::WaitForSingleObject(handle, INFINITE);
    ::CloseHandle(handle);
#else
    ::pthread_join(static_cast<pthread_t>(native_), nullptr);
#endif
    native_ = 0;
    id_ = 0;
}

namespace thisThread {

u64 id() noexcept {
#if CYSOKL_OS_WINDOWS
    return ::GetCurrentThreadId();
#else
    // Matches Thread::id(): the pthread handle.
    return static_cast<u64>(static_cast<uptr>(::pthread_self()));
#endif
}

void setName(const char* name) noexcept {
    const FixedString<63> text(name != nullptr ? name : "");
#if CYSOKL_OS_WINDOWS
    wchar_t wide[64] = {};
    const TranscodeResult converted = utf8ToWide(text.view(), wide, 63);
    wide[converted.written] = L'\0';
    ::SetThreadDescription(::GetCurrentThread(), wide);
#elif CYSOKL_OS_APPLE
    ::pthread_setname_np(text.c_str());
#else
    FixedString<15> shortName(text.view()); // the kernel keeps 15 bytes
    ::pthread_setname_np(::pthread_self(), shortName.c_str());
#endif
}

void yield() noexcept {
#if CYSOKL_OS_WINDOWS
    ::SwitchToThread();
#else
    ::sched_yield();
#endif
}

#if CYSOKL_OS_WINDOWS
namespace {

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002 // Windows 10 1803 and later
#endif

/// The high-resolution timer of the calling thread, made at its first sleep. Sleep() wakes on the
/// system's timer tick, 15.6 ms unless some program asked for less: a sleep of one millisecond
/// lasted sixteen. This timer is good to about half a millisecond and changes nothing for the
/// rest of the system (timeBeginPeriod would).
struct SleepTimer {
    HANDLE handle = nullptr;
    bool tried = false;
    ~SleepTimer() {
        if (handle != nullptr) {
            ::CloseHandle(handle);
        }
    }
};
thread_local SleepTimer tSleepTimer;

} // namespace
#endif

void sleepFor(u64 nanoseconds) noexcept {
#if CYSOKL_OS_WINDOWS
    if (nanoseconds != 0) {
        SleepTimer& timer = tSleepTimer;
        if (!timer.tried) {
            timer.tried = true;
            timer.handle = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                                    TIMER_ALL_ACCESS);
        }
        if (timer.handle != nullptr) {
            LARGE_INTEGER due{};
            const u64 ticks = nanoseconds / 100 + (nanoseconds % 100 != 0 ? 1 : 0); // 100 ns each
            due.QuadPart = ticks > static_cast<u64>(INT64_MAX) ? -INT64_MAX : -static_cast<LONGLONG>(ticks); // relative
            if (::SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) != 0 &&
                ::WaitForSingleObject(timer.handle, INFINITE) == WAIT_OBJECT_0) {
                return;
            }
        }
    }
    // An older Windows, or the timer could not be made: the system's sleep.
    const u64 milliseconds = (nanoseconds + kNanosecondsPerMillisecond - 1) / kNanosecondsPerMillisecond;
    ::Sleep(milliseconds >= INFINITE ? INFINITE - 1 : static_cast<DWORD>(milliseconds));
#else
    timespec remaining{};
    remaining.tv_sec = static_cast<time_t>(nanoseconds / kNanosecondsPerSecond);
    remaining.tv_nsec = static_cast<long>(nanoseconds % kNanosecondsPerSecond);
    while (::nanosleep(&remaining, &remaining) != 0 && errno == EINTR) {
    }
#endif
}

} // namespace thisThread

// ---------------------------------------------------------------------------------------------
// Clocks
// ---------------------------------------------------------------------------------------------
u64 monotonicNanoseconds() noexcept {
#if CYSOKL_OS_WINDOWS
    // The frequency is fixed at boot; reading it each time costs nothing and needs no shared state.
    LARGE_INTEGER frequency{};
    LARGE_INTEGER counter{};
    ::QueryPerformanceFrequency(&frequency);
    ::QueryPerformanceCounter(&counter);
    const u64 ticks = static_cast<u64>(counter.QuadPart);
    const u64 perSecond = static_cast<u64>(frequency.QuadPart);
    // Whole seconds and the remainder apart: ticks * 1e9 would overflow after a few hours.
    return (ticks / perSecond) * kNanosecondsPerSecond + (ticks % perSecond) * kNanosecondsPerSecond / perSecond;
#else
    timespec now{};
    ::clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<u64>(now.tv_sec) * kNanosecondsPerSecond + static_cast<u64>(now.tv_nsec);
#endif
}

i64 systemNanoseconds() noexcept {
#if CYSOKL_OS_WINDOWS
    FILETIME time{};
    ::GetSystemTimePreciseAsFileTime(&time);
    // FILETIME counts 100 ns steps from 1601-01-01; 1970-01-01 is 116444736000000000 steps later.
    const u64 ticks = (static_cast<u64>(time.dwHighDateTime) << 32) | time.dwLowDateTime;
    return (static_cast<i64>(ticks) - 116444736000000000LL) * 100;
#else
    timespec now{};
    ::clock_gettime(CLOCK_REALTIME, &now);
    return static_cast<i64>(now.tv_sec) * static_cast<i64>(kNanosecondsPerSecond) + now.tv_nsec;
#endif
}

} // namespace cysokl
