// CySkalyr - random/Distributions.h
// Random scalars, directions, rotations and points in shapes, on top of CySokl's generators.
//
//   cysokl::Pcg32 rng(seed);
//   f32 damage = uniform(rng, 10.0f, 20.0f);
//   Vec3 direction = onUnitSphere(rng);                 // uniform over the sphere
//   Vec3 spread = inCone(rng, muzzle, radians(5.0f));   // uniform over the solid angle
//   Quat orientation = randomRotation(rng);             // uniform over all rotations
//   Vec3 spawn = inAabb(rng, volume);
//   f32 height = normal(rng, 175.0f, 7.0f);             // Gaussian
//   DVec3 far = onUnitSphere<f64>(rng);                 // f64 on request
//
// Deterministic: a generator in a given state produces the same values on every compiler,
// operating system and CPU. The generators give the same integers everywhere (cysokl/types/
// Random.h), and everything here uses only IEEE arithmetic and CySkalyr's own sqrt / sin / cos /
// log (core/Math.h), never the C library. Replays and lockstep simulation can rely on it.
// Everything is constexpr.
//
// Any type with nextU32() and nextU64() works: cysokl::Pcg32, cysokl::Xoshiro256. The number of
// integers consumed by one call is fixed, except for the rejection-sampled functions marked
// "(rejection)", which consume a variable number.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/geom/Triangle.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/Vec2.h"
#include "cyskalyr/linear/Vec3.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/types/Random.h"

#include <concepts>

namespace cyskalyr {

/// A source of uniform random integers (cysokl::Pcg32, cysokl::Xoshiro256).
template <typename G>
concept RandomGenerator = requires(G& generator) {
    { generator.nextU32() } -> std::convertible_to<u32>;
    { generator.nextU64() } -> std::convertible_to<u64>;
};

// ---------------------------------------------------------------------------------------------------
// Scalars
// ---------------------------------------------------------------------------------------------------
/// Uniform in [0, 1): 24 random bits (f32) or 53 (f64); every value is a multiple of 2^-24 / 2^-53.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr T uniform01(G& rng) noexcept {
    if constexpr (std::same_as<T, f32>) {
        return static_cast<f32>(static_cast<u32>(rng.nextU32()) >> 8) * 0x1.0p-24f;
    } else {
        return static_cast<f64>(static_cast<u64>(rng.nextU64()) >> 11) * 0x1.0p-53;
    }
}
/// Uniform in (0, 1]: never 0, so its logarithm is finite.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr T uniform01Open(G& rng) noexcept {
    if constexpr (std::same_as<T, f32>) {
        return static_cast<f32>((static_cast<u32>(rng.nextU32()) >> 8) + 1u) * 0x1.0p-24f;
    } else {
        return static_cast<f64>((static_cast<u64>(rng.nextU64()) >> 11) + 1u) * 0x1.0p-53;
    }
}
/// Uniform in [-1, 1).
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr T uniformSigned(G& rng) noexcept {
    return T(2) * uniform01<T>(rng) - T(1);
}
/// Uniform between `low` and `high`: low + (high - low) * uniform01. The result is in
/// [low, high]; `high` itself can only come out through the rounding of the last addition.
template <Real T, RandomGenerator G> [[nodiscard]] constexpr T uniform(G& rng, T low, T high) noexcept {
    return (min)(low + (high - low) * uniform01<T>(rng), (max)(low, high));
}
/// -1 or +1, each with probability 1/2.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr T randomSign(G& rng) noexcept {
    return (static_cast<u32>(rng.nextU32()) >> 31) != 0 ? T(1) : T(-1);
}

/// Two independent samples of the standard normal distribution (mean 0, deviation 1), by the
/// Box-Muller transform. Consumes two uniforms.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr TVec2<T> normalPair(G& rng) noexcept {
    const T radius = sqrt(T(-2) * log(uniform01Open<T>(rng)));
    const SinCos<T> angle = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    return {radius * angle.cos, radius * angle.sin};
}
/// One sample of the standard normal distribution.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr T normal(G& rng) noexcept {
    return normalPair<T>(rng).x;
}
/// One sample of the normal distribution of the given mean and standard deviation.
template <Real T, RandomGenerator G> [[nodiscard]] constexpr T normal(G& rng, T mean, T deviation) noexcept {
    return mean + deviation * normal<T>(rng);
}
/// Exponential distribution of the given rate (mean 1 / rate): time until the next event of a
/// process that fires `rate` times per unit of time on average.
template <Real T, RandomGenerator G> [[nodiscard]] constexpr T exponential(G& rng, T rate) noexcept {
    CY_ASSERT_MSG(rate > T(0), "exponential: the rate must be positive");
    return -log(uniform01Open<T>(rng)) / rate;
}

// ---------------------------------------------------------------------------------------------------
// Directions
// ---------------------------------------------------------------------------------------------------
/// A unit vector, uniform over the circle.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr TVec2<T> onUnitCircle(G& rng) noexcept {
    const SinCos<T> angle = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    return {angle.cos, angle.sin};
}
/// A point uniform over the unit disc (rejection: 1.27 tries on average).
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr TVec2<T> insideUnitCircle(G& rng) noexcept {
    for (;;) {
        const T x = uniformSigned<T>(rng);
        const T y = uniformSigned<T>(rng);
        if (T(1) >= x * x + y * y) {
            return {x, y};
        }
    }
}
/// A unit vector, uniform over the sphere (Archimedes: z uniform in [-1, 1), longitude uniform).
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr TVec3<T> onUnitSphere(G& rng) noexcept {
    const T z = uniformSigned<T>(rng);
    const SinCos<T> longitude = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    const T radius = sqrt((max)(T(0), T(1) - z * z));
    return {radius * longitude.cos, radius * longitude.sin, z};
}
/// A point uniform over the unit ball (rejection: 1.91 tries on average).
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr TVec3<T> insideUnitSphere(G& rng) noexcept {
    for (;;) {
        const TVec3<T> p{uniformSigned<T>(rng), uniformSigned<T>(rng), uniformSigned<T>(rng)};
        if (T(1) >= lengthSquared(p)) {
            return p;
        }
    }
}

namespace detail {

/// The unit vector of polar angle given by its cosine and its sine (>= 0) and of the given azimuth,
/// around `axis` (unit): cosPolar * axis + sinPolar * (cos * u + sin * v) with (u, v, axis)
/// orthonormal.
template <Real T>
[[nodiscard]] constexpr TVec3<T> aroundAxis(const TVec3<T>& axis, T cosPolar, T sinPolar,
                                            const SinCos<T>& azimuth) noexcept {
    const TVec3<T> u = normalize(anyPerpendicular(axis));
    const TVec3<T> v = cross(axis, u);
    return axis * cosPolar + (u * azimuth.cos + v * azimuth.sin) * sinPolar;
}

} // namespace detail

/// A unit vector uniform over the hemisphere around `normal` (unit).
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> onHemisphere(G& rng, const TVec3<T>& normal) noexcept {
    const TVec3<T> direction = onUnitSphere<T>(rng);
    return T(0) > dot(direction, normal) ? -direction : direction;
}
/// A unit vector around `normal` (unit) with probability proportional to the cosine of its angle
/// to the normal: the distribution of diffuse (Lambert) reflection.
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> cosineHemisphere(G& rng, const TVec3<T>& normal) noexcept {
    // The square of the cosine is uniform in (0, 1].
    const T cosPolar = sqrt(uniform01Open<T>(rng));
    const SinCos<T> azimuth = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    const T sinPolar = sqrt((max)(T(0), T(1) - cosPolar * cosPolar));
    return detail::aroundAxis(normal, cosPolar, sinPolar, azimuth);
}
/// A unit vector uniform over the cone of half angle `halfAngle` (radians, in [0, pi]) around
/// `axis` (unit): uniform over the solid angle, not denser near the axis, for the narrowest cones
/// too.
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> inCone(G& rng, const TVec3<T>& axis, T halfAngle) noexcept {
    // The height of the cap, 1 - cos, is uniform. Drawn as such: a cosine near 1 has no digit left.
    const T sinHalf = sin(halfAngle * T(0.5));
    const T height = (T(2) * sinHalf * sinHalf) * uniform01<T>(rng);
    const SinCos<T> azimuth = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    return detail::aroundAxis(axis, T(1) - height, sqrt((max)(T(0), height * (T(2) - height))), azimuth);
}

/// A rotation uniform over all rotations (Shoemake): a unit quaternion uniform over the 3-sphere.
template <Real T = f32, RandomGenerator G> [[nodiscard]] constexpr TQuat<T> randomRotation(G& rng) noexcept {
    const T u = uniform01<T>(rng);
    const SinCos<T> a = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    const SinCos<T> b = sinCos(Constants<T>::twoPi * uniform01<T>(rng));
    const T r1 = sqrt(T(1) - u);
    const T r2 = sqrt(u);
    return normalize(TQuat<T>{r1 * a.sin, r1 * a.cos, r2 * b.sin, r2 * b.cos});
}

// ---------------------------------------------------------------------------------------------------
// Points in shapes
// ---------------------------------------------------------------------------------------------------
/// A point uniform in a non-empty box.
template <Real T, RandomGenerator G> [[nodiscard]] constexpr TVec3<T> inAabb(G& rng, const TAabb<T>& box) noexcept {
    CY_ASSERT_MSG(!box.isEmpty(), "inAabb: empty box");
    const T x = uniform(rng, box.lower.x, box.upper.x);
    const T y = uniform(rng, box.lower.y, box.upper.y);
    const T z = uniform(rng, box.lower.z, box.upper.z);
    return {x, y, z};
}
/// A point uniform in the volume of a sphere (rejection).
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> inSphere(G& rng, const TSphere<T>& sphere) noexcept {
    return sphere.center + insideUnitSphere<T>(rng) * sphere.radius;
}
/// A point uniform on the surface of a sphere.
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> onSphere(G& rng, const TSphere<T>& sphere) noexcept {
    return sphere.center + onUnitSphere<T>(rng) * sphere.radius;
}
/// A point uniform on a segment.
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> onSegment(G& rng, const TSegment<T>& segment) noexcept {
    return segment.pointAt(uniform01<T>(rng));
}
/// A point uniform over the area of a triangle (the unit square folded onto the triangle).
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr TVec3<T> inTriangle(G& rng, const TTriangle<T>& triangle) noexcept {
    T u = uniform01<T>(rng);
    T v = uniform01<T>(rng);
    if (u + v > T(1)) {
        u = T(1) - u;
        v = T(1) - v;
    }
    return triangle.pointAt(u, v);
}

// ---------------------------------------------------------------------------------------------------
// Sequences
// ---------------------------------------------------------------------------------------------------
namespace detail {

/// Uniform integer in [0, bound) without modulo bias (Lemire), bound > 0.
template <RandomGenerator G> [[nodiscard]] constexpr u32 boundedU32(G& rng, u32 bound) noexcept {
    u64 product = static_cast<u64>(static_cast<u32>(rng.nextU32())) * bound;
    u32 low = static_cast<u32>(product);
    if (bound > low) {
        const u32 threshold = (0u - bound) % bound;
        while (threshold > low) {
            product = static_cast<u64>(static_cast<u32>(rng.nextU32())) * bound;
            low = static_cast<u32>(product);
        }
    }
    return static_cast<u32>(product >> 32);
}

} // namespace detail

/// Shuffles `count` elements in place (Fisher-Yates): every permutation is equally likely.
/// `count` must fit in 32 bits.
template <typename E, RandomGenerator G> constexpr void shuffle(G& rng, E* elements, usize count) noexcept {
    CY_ASSERT_MSG(count <= 0xFFFFFFFFull, "shuffle: more than 2^32 - 1 elements");
    for (usize i = count; i > 1; --i) {
        const usize j = detail::boundedU32(rng, static_cast<u32>(i));
        const E moved = elements[i - 1];
        elements[i - 1] = elements[j];
        elements[j] = moved;
    }
}

/// An index in [0, count) drawn with probability weights[i] / sum(weights). Weights must be
/// non-negative with a positive sum; `count` >= 1. Consumes one uniform.
template <Real T, RandomGenerator G>
[[nodiscard]] constexpr usize weightedIndex(G& rng, const T* weights, usize count) noexcept {
    CY_ASSERT_MSG(count > 0, "weightedIndex: no weight");
    T total = T(0);
    for (usize i = 0; i < count; ++i) {
        total += weights[i];
    }
    CY_ASSERT_MSG(total > T(0), "weightedIndex: the weights must have a positive sum");
    T target = uniform01<T>(rng) * total;
    usize last = 0;
    for (usize i = 0; i < count; ++i) {
        if (weights[i] > T(0)) {
            if (weights[i] > target) {
                return i;
            }
            target -= weights[i];
            last = i;
        }
    }
    return last; // only reachable through rounding: the last index with a positive weight
}

} // namespace cyskalyr
