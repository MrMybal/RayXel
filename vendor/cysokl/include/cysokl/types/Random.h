// CySokl - Random.h
// Fast, deterministic pseudo-random generators for gameplay, procedural content and tests.
//
//   Pcg32 rng(seed);                         // 16 bytes of state, 32-bit output
//   u32  roll  = rng.nextBounded(6) + 1;     // unbiased 1..6
//   f32  t     = rng.nextFloat();            // [0, 1)
//   i32  delta = rng.rangeInt(-5, 5);        // inclusive
//
//   Xoshiro256 big(seed);                    // 32 bytes of state, 64-bit output
//
// - Deterministic everywhere: the same seed gives the same integers on every compiler, OS and
//   CPU (only integer arithmetic), and nextFloat / nextDouble are exact conversions of those
//   integers. That makes replays, lockstep simulation and reproducible tests possible.
// - NOT cryptographic: for keys, tokens or ids use secureRandomBytes / Uuid::generateV4 (Uuid.h).
// - Not thread-safe: one generator per thread or per system. Pcg32 streams and Xoshiro256::jump
//   give independent sequences from one seed.
// - Each generator also satisfies std::uniform_random_bit_generator (std::shuffle, <random>
//   distributions), but standard distributions are NOT reproducible across standard libraries:
//   prefer the members below when determinism matters.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <bit>
#include <limits>

namespace cysokl {

/// SplitMix64: a tiny generator whose main job is to expand one 64-bit seed into the state of a
/// bigger generator (every output bit depends on every seed bit, a zero seed is fine).
class SplitMix64 {
public:
    constexpr explicit SplitMix64(u64 seed = 0) noexcept : state_(seed) {}

    constexpr u64 next() noexcept {
        u64 z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

private:
    u64 state_;
};

namespace detail {

/// The largest f32 below `value`, which is not a NaN nor minus infinity.
[[nodiscard]] constexpr f32 floatBelow(f32 value) noexcept {
    if (value == 0.0f) {
        return -std::numeric_limits<f32>::denorm_min();
    }
    const u32 bits = std::bit_cast<u32>(value); // the magnitude grows with the bits
    return std::bit_cast<f32>(value > 0.0f ? bits - 1u : bits + 1u);
}

/// Distribution helpers shared by the generators (CRTP: Derived provides nextU32 / nextU64).
template <typename Derived>
class RandomOps {
public:
    /// Uniform integer in [0, bound), without modulo bias (Lemire's method). bound == 0 yields 0.
    constexpr u32 nextBounded(u32 bound) noexcept {
        if (bound == 0) {
            return 0;
        }
        u64 product = static_cast<u64>(self().nextU32()) * bound;
        auto low = static_cast<u32>(product);
        if (low < bound) {
            const u32 threshold = (0u - bound) % bound;
            while (low < threshold) {
                product = static_cast<u64>(self().nextU32()) * bound;
                low = static_cast<u32>(product);
            }
        }
        return static_cast<u32>(product >> 32);
    }

    /// Uniform integer in [0, bound) for 64-bit bounds (rejection sampling). bound == 0 yields 0.
    constexpr u64 nextBounded64(u64 bound) noexcept {
        if (bound == 0) {
            return 0;
        }
        const u64 threshold = (0ull - bound) % bound;
        for (;;) {
            const u64 value = self().nextU64();
            if (value >= threshold) {
                return value % bound;
            }
        }
    }

    /// Uniform integer in [minimum, maximum] (both inclusive; requires minimum <= maximum).
    constexpr i32 rangeInt(i32 minimum, i32 maximum) noexcept {
        CY_ASSERT_MSG(minimum <= maximum, "rangeInt: empty range [%d, %d]", minimum, maximum);
        const u32 span = static_cast<u32>(maximum) - static_cast<u32>(minimum);
        const u32 offset = span == std::numeric_limits<u32>::max() ? self().nextU32() : nextBounded(span + 1u);
        return static_cast<i32>(static_cast<u32>(minimum) + offset);
    }

    /// Uniform f32 in [0, 1): 24 random bits, every value exactly representable.
    constexpr f32 nextFloat() noexcept { return static_cast<f32>(self().nextU32() >> 8) * 0x1.0p-24f; }

    /// Uniform f64 in [0, 1): 53 random bits.
    constexpr f64 nextDouble() noexcept { return static_cast<f64>(self().nextU64() >> 11) * 0x1.0p-53; }

    /// Uniform f32 in [minimum, maximum); `minimum` when both are equal.
    constexpr f32 rangeFloat(f32 minimum, f32 maximum) noexcept {
        const f32 value = minimum + (maximum - minimum) * nextFloat();
        // The largest draws round to the excluded bound itself: about one in 14 million for [1, 2).
        return value >= maximum && minimum < maximum ? floatBelow(maximum) : value;
    }

    /// true with probability 1/2.
    constexpr bool nextBool() noexcept { return (self().nextU32() >> 31) != 0; }

    /// true with the given probability (clamped to [0, 1]).
    constexpr bool chance(f32 probability) noexcept { return nextFloat() < probability; }

private:
    constexpr Derived& self() noexcept { return static_cast<Derived&>(*this); }
};

} // namespace detail

/// PCG-XSH-RR 64/32 (M. O'Neill): small, fast, statistically solid. The default choice.
class Pcg32 : public detail::RandomOps<Pcg32> {
public:
    using result_type = u32;

    /// `stream` selects one of 2^63 independent sequences for the same seed.
    constexpr explicit Pcg32(u64 seed = 0x853C49E6748FEA9Bull, u64 stream = 0xDA3E39CB94B95BDBull) noexcept {
        reseed(seed, stream);
    }

    constexpr void reseed(u64 seed, u64 stream = 0xDA3E39CB94B95BDBull) noexcept {
        state_ = 0;
        increment_ = (stream << 1) | 1u;
        nextU32();
        state_ += seed;
        nextU32();
    }

    constexpr u32 nextU32() noexcept {
        const u64 old = state_;
        state_ = old * 6364136223846793005ull + increment_;
        const auto xorShifted = static_cast<u32>(((old >> 18) ^ old) >> 27);
        const auto rotation = static_cast<int>(old >> 59);
        return std::rotr(xorShifted, rotation);
    }

    constexpr u64 nextU64() noexcept {
        const u64 high = nextU32();
        return (high << 32) | nextU32();
    }

    // std::uniform_random_bit_generator
    constexpr u32 operator()() noexcept { return nextU32(); }
    [[nodiscard]] static constexpr u32 min() noexcept { return 0; }
    [[nodiscard]] static constexpr u32 max() noexcept { return std::numeric_limits<u32>::max(); }

    /// Same state: both generators will produce the same sequence.
    friend constexpr bool operator==(const Pcg32& a, const Pcg32& b) noexcept {
        return a.state_ == b.state_ && a.increment_ == b.increment_;
    }

private:
    u64 state_ = 0;
    u64 increment_ = 1;
};

/// xoshiro256++ (D. Blackman, S. Vigna): 64-bit output, 2^256 - 1 period, jump() for parallel
/// streams. Use it when 64-bit values or very long sequences are needed.
class Xoshiro256 : public detail::RandomOps<Xoshiro256> {
public:
    using result_type = u64;

    /// The four state words are derived from `seed` with SplitMix64 (never all zero).
    constexpr explicit Xoshiro256(u64 seed = 0) noexcept { reseed(seed); }

    constexpr void reseed(u64 seed) noexcept {
        SplitMix64 mixer(seed);
        for (u64& word : state_) {
            word = mixer.next();
        }
    }

    /// Sets the raw state (must not be all zero).
    constexpr void setState(u64 s0, u64 s1, u64 s2, u64 s3) noexcept {
        CY_ASSERT_MSG((s0 | s1 | s2 | s3) != 0, "Xoshiro256: the all-zero state is invalid");
        state_[0] = s0;
        state_[1] = s1;
        state_[2] = s2;
        state_[3] = s3;
    }

    constexpr u64 nextU64() noexcept {
        const u64 result = std::rotl(state_[0] + state_[3], 23) + state_[0];
        const u64 t = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = std::rotl(state_[3], 45);
        return result;
    }

    /// Upper half of a 64-bit output (the high bits are the strongest).
    constexpr u32 nextU32() noexcept { return static_cast<u32>(nextU64() >> 32); }

    /// Advances by 2^128 outputs: call it n times to get n non-overlapping generators.
    constexpr void jump() noexcept {
        constexpr u64 kJump[4] = {0x180EC6D33CFD0ABAull, 0xD5A61266F0C9392Cull, 0xA9582618E03FC9AAull,
                                  0x39ABDC4529B1661Cull};
        u64 next[4] = {};
        for (const u64 word : kJump) {
            for (int bit = 0; bit < 64; ++bit) {
                if ((word >> bit) & 1u) {
                    for (int i = 0; i < 4; ++i) {
                        next[i] ^= state_[i];
                    }
                }
                nextU64();
            }
        }
        for (int i = 0; i < 4; ++i) {
            state_[i] = next[i];
        }
    }

    // std::uniform_random_bit_generator
    constexpr u64 operator()() noexcept { return nextU64(); }
    [[nodiscard]] static constexpr u64 min() noexcept { return 0; }
    [[nodiscard]] static constexpr u64 max() noexcept { return std::numeric_limits<u64>::max(); }

    /// Same state: both generators will produce the same sequence.
    friend constexpr bool operator==(const Xoshiro256& a, const Xoshiro256& b) noexcept {
        return a.state_[0] == b.state_[0] && a.state_[1] == b.state_[1] && a.state_[2] == b.state_[2] &&
               a.state_[3] == b.state_[3];
    }

private:
    u64 state_[4] = {};
};

} // namespace cysokl
