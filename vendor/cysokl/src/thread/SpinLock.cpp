// CySokl - SpinLock.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/thread/SpinLock.h"

#include "cysokl/platform/Cpu.h"

#include <thread>

namespace cysokl {

void SpinLock::lockContended() noexcept {
    // Short waits are far cheaper than a context switch; a long wait usually means the owner was
    // preempted, and spinning then only burns the time slice it needs.
    constexpr u32 kSpinsBeforeYield = 128;
    u32 spins = 0;
    for (;;) {
        // Wait on a plain load: the cache line stays shared between waiters instead of bouncing.
        while (locked_.load(std::memory_order_relaxed)) {
            if (spins < kSpinsBeforeYield) {
                ++spins;
                cpuRelax();
            } else {
                std::this_thread::yield();
            }
        }
        if (!locked_.exchange(true, std::memory_order_acquire)) {
            return;
        }
    }
}

} // namespace cysokl
