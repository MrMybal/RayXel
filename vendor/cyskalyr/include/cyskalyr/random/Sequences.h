// CySkalyr - random/Sequences.h
// Random numbers without a state, and low-discrepancy sequences.
//
//   const u32 bits = pcgHash(emitterSeed, particleId, tick, stream);   // the same on CPU and GPU
//   CounterRng rng{emitterSeed, particleId, tick};                     // a stream per particle and tick
//   const Vec3 direction = onUnitSphere(rng);                          // any distribution
//   const Vec2 jitter = halton2D(frameIndex);                          // sub-pixel offsets
//
// A generator with a state (cysokl::Pcg32) gives its numbers in the order they are asked for: two
// threads, or a CPU and a GPU, cannot draw from it and agree. Here a number is a pure function of
// what identifies the draw (a seed, an entity, a tick, a stream): it does not depend on the order,
// on the number of threads or on where it is computed. pcgHash is three lines of 32-bit integer
// arithmetic and is meant to be copied as it is in a shader.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/detail/FloatBits.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec2.h"

#include "cysokl/diag/Assert.h"

namespace cyskalyr {

// ---------------------------------------------------------------------------------------------------
// Hash of a counter
// ---------------------------------------------------------------------------------------------------
/// The PCG hash of a 32-bit value (Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020):
///     state = value * 747796405 + 2891336453
///     word  = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
///     hash  = (word >> 22) ^ word
/// all in 32-bit unsigned arithmetic, wrapping.
[[nodiscard]] constexpr u32 pcgHash(u32 value) noexcept {
    const u32 state = value * 747796405u + 2891336453u;
    const u32 word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
/// One draw named by four integers: pcgHash(a ^ pcgHash(b ^ pcgHash(c ^ pcgHash(d)))). Typically
/// (seed, entity, tick, stream): changing any of the four gives an unrelated number.
[[nodiscard]] constexpr u32 pcgHash(u32 a, u32 b, u32 c, u32 d) noexcept {
    return pcgHash(a ^ pcgHash(b ^ pcgHash(c ^ pcgHash(d))));
}
/// 32 random bits as a number of [0, 1): the 24 high bits times 2^-24, exactly (the conversion of
/// uniform01 in random/Distributions.h).
[[nodiscard]] constexpr f32 unitFloat(u32 bits) noexcept {
    return static_cast<f32>(bits >> 8u) * 0x1.0p-24f;
}

/// A random stream named by (seed, key, subkey), without any shared state: draw number n is
/// pcgHash(seed, key, subkey, n), whoever asks and in whatever order the streams are used. The
/// three names are the first three arguments of pcgHash and the draw is the fourth: a shader, or
/// code that calls pcgHash(emitterSeed, particleId, tick, n) by hand, reads the same numbers as
/// CounterRng{emitterSeed, particleId, tick}. `counter` may be set to start, or to resume, at any
/// draw. It satisfies RandomGenerator: every distribution of random/Distributions.h accepts it.
struct CounterRng {
    u32 seed = 0;
    u32 key = 0;
    u32 subkey = 0;
    u32 counter = 0;

    [[nodiscard]] constexpr u32 nextU32() noexcept {
        const u32 value = pcgHash(seed, key, subkey, counter);
        ++counter;
        return value;
    }
    [[nodiscard]] constexpr u64 nextU64() noexcept {
        const u64 high = nextU32();
        const u64 low = nextU32();
        return (high << 32) | low;
    }
};

// ---------------------------------------------------------------------------------------------------
// Low-discrepancy sequences
// ---------------------------------------------------------------------------------------------------
/// Element `index` of the Halton sequence in base `base` (2 or more), in [0, 1): the digits of
/// `index` in that base, mirrored around the point (the radical inverse). The digits are gathered
/// as an exact fraction and divided once: the nearest f32 of the mathematical value (the largest
/// f32 below 1 where that would be 1), the same everywhere. Bases 2 and 3 give the usual
/// sub-pixel jitter.
[[nodiscard]] constexpr f32 halton(u32 index, u32 base) noexcept {
    CY_ASSERT_MSG(base >= 2, "halton: the base must be at least 2");
    u64 numerator = 0;
    u64 denominator = 1;
    while (index != 0) { // at most 32 digits: both numbers stay below 2^64
        numerator = numerator * base + index % base;
        denominator *= base;
        index /= base;
    }
    const f32 value = detail::narrowToF32(static_cast<f64>(numerator) / static_cast<f64>(denominator));
    return value >= 1.0f ? 0x1.fffffep-1f : value; // a fraction this close to 1 would round up to it
}
/// (halton(index, 2), halton(index, 3)).
[[nodiscard]] constexpr Vec2 halton2D(u32 index) noexcept {
    return {halton(index, 2u), halton(index, 3u)};
}

} // namespace cyskalyr
