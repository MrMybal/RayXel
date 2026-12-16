// CySokl - Mutex.h
// Mutex and ConditionVariable on the operating system's own primitives.
//
//   Mutex mutex;
//   ConditionVariable ready;
//   {
//       LockGuard<Mutex> lock(mutex);          // LockGuard comes from SpinLock.h
//       while (!condition) ready.wait(mutex);  // always re-check: wake-ups can be spurious
//   }
//
// - Mutex is not recursive: locking it twice on one thread deadlocks.
// - Use SpinLock for a handful of instructions, Mutex for anything that may wait.
// - A Mutex is 8 bytes on Windows (a slim reader/writer lock) and needs no destruction there.
// - On Windows, Linux and Android a Mutex is constant-initialised: a global one is usable before
//   main and during static destruction.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/platform/Platform.h"
#include "cysokl/thread/SpinLock.h"
#include "cysokl/types/Primitives.h"

namespace cysokl {

class ConditionVariable;

class Mutex {
public:
#if CYSOKL_OS_APPLE
    CYSOKL_API Mutex() noexcept;
#else
    constexpr Mutex() noexcept = default; // all zero is an unlocked mutex on these systems
#endif
#if CYSOKL_OS_WINDOWS
    ~Mutex() = default;
#else
    CYSOKL_API ~Mutex();
#endif
    CY_NON_COPYABLE_NON_MOVABLE(Mutex);

    CYSOKL_API void lock() noexcept;
    [[nodiscard]] CYSOKL_API bool tryLock() noexcept;
    CYSOKL_API void unlock() noexcept;

    // Lowercase alias so std::lock_guard / std::scoped_lock also work.
    [[nodiscard]] bool try_lock() noexcept { return tryLock(); }

private:
    friend class ConditionVariable;
#if CYSOKL_OS_WINDOWS
    void* native_ = nullptr; ///< SRWLOCK
#else
    alignas(8) unsigned char native_[64] = {}; ///< pthread_mutex_t
#endif
};

class ConditionVariable {
public:
#if CYSOKL_OS_WINDOWS
    constexpr ConditionVariable() noexcept = default;
    ~ConditionVariable() = default;
#else
    CYSOKL_API ConditionVariable() noexcept;
    CYSOKL_API ~ConditionVariable();
#endif
    CY_NON_COPYABLE_NON_MOVABLE(ConditionVariable);

    /// Releases `mutex`, sleeps until notified, locks `mutex` again. `mutex` must be locked by the
    /// caller. May return without a notification: test the condition in a loop.
    CYSOKL_API void wait(Mutex& mutex) noexcept;

    /// Like wait(), for at most `nanoseconds`. False when the time ran out.
    [[nodiscard]] CYSOKL_API bool waitFor(Mutex& mutex, u64 nanoseconds) noexcept;

    CYSOKL_API void notifyOne() noexcept;
    CYSOKL_API void notifyAll() noexcept;

private:
#if CYSOKL_OS_WINDOWS
    void* native_ = nullptr; ///< CONDITION_VARIABLE
#else
    alignas(8) unsigned char native_[64] = {}; ///< pthread_cond_t
#endif
};

} // namespace cysokl
