// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cyncc {

using Status = cynnl::Status;
using StatusCode = cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kInvPi = 0.31830988618379067154f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kFourPi = 12.56637061435917295385f;

inline constexpr uint32_t kNccInputDim = 6u;  // normalized pos (3) + normal (3)
inline constexpr uint32_t kNccOutputDim = 3u; // linear HDR caustic irradiance RGB (3)
inline constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& b) const noexcept { return {x + b.x, y + b.y, z + b.z}; }
    [[nodiscard]] constexpr Vec3 operator-(const Vec3& b) const noexcept { return {x - b.x, y - b.y, z - b.z}; }
    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    [[nodiscard]] constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    [[nodiscard]] constexpr Vec3 operator*(const Vec3& b) const noexcept { return {x * b.x, y * b.y, z * b.z}; }
    [[nodiscard]] constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    [[nodiscard]] constexpr Vec3 operator/(const Vec3& b) const noexcept { return {x / b.x, y / b.y, z / b.z}; }

    constexpr Vec3& operator+=(const Vec3& b) noexcept {
        x += b.x;
        y += b.y;
        z += b.z;
        return *this;
    }
    constexpr Vec3& operator-=(const Vec3& b) noexcept {
        x -= b.x;
        y -= b.y;
        z -= b.z;
        return *this;
    }
    constexpr Vec3& operator*=(float s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    constexpr Vec3& operator*=(const Vec3& b) noexcept {
        x *= b.x;
        y *= b.y;
        z *= b.z;
        return *this;
    }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept {
    return {s * v.x, s * v.y, s * v.z};
}

struct alignas(16) Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Vec4) == 16);

struct Aabb {
    Vec3 min{-3.0f, -0.05f, -3.0f};
    Vec3 max{3.0f, 2.5f, 3.0f};

    [[nodiscard]] bool contains(const Vec3& p) const noexcept {
        return p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y && p.z >= min.z && p.z <= max.z;
    }
    [[nodiscard]] Vec3 extent() const noexcept { return max - min; }
    [[nodiscard]] Vec3 center() const noexcept { return 0.5f * (min + max); }
};

[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

[[nodiscard]] inline float lengthSq(const Vec3& v) noexcept {
    return dot(v, v);
}

[[nodiscard]] inline float length(const Vec3& v) noexcept {
    return std::sqrt(dot(v, v));
}

[[nodiscard]] inline Vec3 safeNormalize(const Vec3& v, const Vec3& fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float len = length(v);
    return (len > 1e-8f) ? (v / len) : fallback;
}

[[nodiscard]] inline Vec3 clampVec3(const Vec3& v, float lo, float hi) noexcept {
    return {std::clamp(v.x, lo, hi), std::clamp(v.y, lo, hi), std::clamp(v.z, lo, hi)};
}

[[nodiscard]] inline Vec3 maxVec3(const Vec3& a, const Vec3& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

[[nodiscard]] inline Vec3 minVec3(const Vec3& a, const Vec3& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

[[nodiscard]] inline bool isFiniteVec3(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline float sanitizeScalar(float v, float maxVal) noexcept {
    if (!std::isfinite(v) || v < 0.0f) {
        return 0.0f;
    }
    return std::min(v, maxVal);
}

[[nodiscard]] inline Vec3 sanitizeIrradiance(const Vec3& v, float maxVal) noexcept {
    return {sanitizeScalar(v.x, maxVal), sanitizeScalar(v.y, maxVal), sanitizeScalar(v.z, maxVal)};
}

[[nodiscard]] inline float luminance(const Vec3& rgb) noexcept {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

[[nodiscard]] inline uint32_t wangHash(uint32_t x) noexcept {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

[[nodiscard]] inline float rand01(uint32_t& state) noexcept {
    state = wangHash(state);
    return static_cast<float>(state & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Builds an orthonormal tangent basis (t, b) around unit normal n.
inline void buildOrthonormalBasis(const Vec3& n, Vec3& t, Vec3& b) noexcept {
    const float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + n.z);
    const float c = n.x * n.y * a;
    t = {1.0f + sign * n.x * n.x * a, sign * c, -sign * n.x};
    b = {c, sign + n.y * n.y * a, -n.y};
}

} // namespace cyncc
