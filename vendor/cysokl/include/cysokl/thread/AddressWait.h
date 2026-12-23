// CySokl - AddressWait.h
// Sleeping on a 32-bit word without a mutex: what the operating systems call "wait on address"
// (Windows) or a futex (Linux). This is the primitive lock-free code sleeps on.
//
//   std::atomic<u32> epoch{0};
//
//   // The thread that waits:
//   const u32 seen = epoch.load();
//   if (!workAvailable()) {
//       waitOnAddress(epoch, seen);     // sleeps only while epoch still holds `seen`
//   }
//
//   // The thread that provides work:
//   publishWork();
//   epoch.fetch_add(1);
//   wakeOneOnAddress(epoch);
//
// - waitOnAddress() compares and goes to sleep in one step, as the system sees it: a wake that
//   comes between the comparison and the sleep is not lost. When the word no longer holds
//   `expected`, it returns at once.
// - It may return although nobody woke it: always test the condition again, in a loop.
// - A wake reaches only threads that are already asleep on that word. Change the word before
//   waking: a thread about to sleep on the old value then does not sleep at all.
// - Waking costs a call to the system even when nobody sleeps. Callers that wake often keep a
//   count of sleepers beside the word and skip the call when it is zero.
// - The word must stay alive until every thread has left waitOnAddress().
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <atomic>

namespace cysokl {

/// Sleeps until woken, provided `word` still holds `expected` at the moment of sleeping.
CYSOKL_API void waitOnAddress(const std::atomic<u32>& word, u32 expected) noexcept;

/// Wakes one thread asleep on `word`, if there is one.
CYSOKL_API void wakeOneOnAddress(const std::atomic<u32>& word) noexcept;

/// Wakes every thread asleep on `word`.
CYSOKL_API void wakeAllOnAddress(const std::atomic<u32>& word) noexcept;

} // namespace cysokl
