// CySokl - Clock.h
// The two clocks of the operating system, in nanoseconds.
//
//   const u64 start = monotonicNanoseconds();
//   work();
//   const u64 elapsed = monotonicNanoseconds() - start;
//
// - monotonicNanoseconds() never goes back and is not affected by the user changing the date:
//   measure durations with it. Its origin is arbitrary and differs between runs.
// - systemNanoseconds() is the calendar clock (UTC): use it to date things, never to measure.
// - Neither is a simulation clock. Game time advances by fixed steps counted in integers, and
//   must never read these: results would depend on the machine.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

namespace cysokl {

inline constexpr u64 kNanosecondsPerMicrosecond = 1'000;
inline constexpr u64 kNanosecondsPerMillisecond = 1'000'000;
inline constexpr u64 kNanosecondsPerSecond = 1'000'000'000;

/// Nanoseconds on a clock that only moves forward.
[[nodiscard]] CYSOKL_API u64 monotonicNanoseconds() noexcept;

/// Nanoseconds since 1970-01-01 00:00:00 UTC.
[[nodiscard]] CYSOKL_API i64 systemNanoseconds() noexcept;

} // namespace cysokl
