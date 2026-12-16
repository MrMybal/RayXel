// CySokl - SpinLock.h
// SpinLock: a one-byte mutual exclusion lock for very short critical sections (a few dozen
// instructions: pushing to a free list, swapping two pointers), plus a generic scope guard.
//
//   SpinLock lock;
//   { LockGuard guard(lock);  freeList.push_back(slot); }
//
// - The uncontended path is one atomic exchange, inline. Under contention the waiter spins on a
//   plain load (test-and-test-and-set) with cpuRelax(), then starts yielding its time slice so a
//   preempted owner can run.
// - Not recursive, not fair. Never hold it across a blocking call, an allocation of unknown cost
//   or user callbacks: use a real mutex (Cyngine Core) for anything longer.
// - Constant-initialised: safe as a global, usable before main().
// - lock() / unlock() / try_lock() also satisfy the standard Lockable requirements
//   (std::lock_guard, std::scoped_lock, std::unique_lock).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <atomic>

namespace cysokl {

class SpinLock {
public:
    constexpr SpinLock() noexcept = default;
    CY_NON_COPYABLE_NON_MOVABLE(SpinLock);

    void lock() noexcept {
        if (CY_UNLIKELY(locked_.exchange(true, std::memory_order_acquire))) {
            lockContended();
        }
    }

    /// Acquires the lock if it is free; never waits.
    [[nodiscard]] bool tryLock() noexcept {
        return !locked_.load(std::memory_order_relaxed) && !locked_.exchange(true, std::memory_order_acquire);
    }

    void unlock() noexcept { locked_.store(false, std::memory_order_release); }

    /// Snapshot, for assertions and diagnostics only.
    [[nodiscard]] bool isLocked() const noexcept { return locked_.load(std::memory_order_relaxed); }

    /// Standard spelling of tryLock().
    [[nodiscard]] bool try_lock() noexcept { return tryLock(); }

private:
    CYSOKL_API void lockContended() noexcept;

    std::atomic<bool> locked_{false};
};

static_assert(sizeof(SpinLock) == 1);

/// Locks in the constructor, unlocks in the destructor. Works with anything that has lock() and
/// unlock() (SpinLock, std::mutex, Cyngine Core mutexes).
template <typename Lock>
class [[nodiscard]] LockGuard {
public:
    explicit LockGuard(Lock& lock) noexcept(noexcept(lock.lock())) : lock_(lock) { lock_.lock(); }
    ~LockGuard() { lock_.unlock(); }
    CY_NON_COPYABLE_NON_MOVABLE(LockGuard);

private:
    Lock& lock_;
};

} // namespace cysokl
