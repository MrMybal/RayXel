// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cynrc {

using Status = cynnl::Status;
using StatusCode = cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;
using Rng = cynnl::Rng;

constexpr uint32_t kNrcInputDim = 16u;
constexpr uint32_t kNrcOutputDim = 3u;
constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 0.31830988618379067154f;
constexpr float kFourPi = 12.56637061435917295385f;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr explicit Vec3(float s) noexcept : x(s), y(s), z(s) {}
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}
    constexpr explicit Vec3(const float v[3]) noexcept : x(v[0]), y(v[1]), z(v[2]) {}

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& b) const noexcept { return {x + b.x, y + b.y, z + b.z}; }
    [[nodiscard]] constexpr Vec3 operator-(const Vec3& b) const noexcept { return {x - b.x, y - b.y, z - b.z}; }
    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    [[nodiscard]] constexpr Vec3 operator*(const Vec3& b) const noexcept { return {x * b.x, y * b.y, z * b.z}; }
    [[nodiscard]] constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    [[nodiscard]] constexpr Vec3 operator/(const Vec3& b) const noexcept { return {x / b.x, y / b.y, z / b.z}; }
    [[nodiscard]] constexpr Vec3 operator/(float s) const noexcept {
        const float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }

    constexpr Vec3& operator+=(const Vec3& b) noexcept { x += b.x; y += b.y; z += b.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& b) noexcept { x -= b.x; y -= b.y; z -= b.z; return *this; }
    constexpr Vec3& operator*=(const Vec3& b) noexcept { x *= b.x; y *= b.y; z *= b.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }

    [[nodiscard]] constexpr float operator[](uint32_t i) const noexcept {
        return (i == 0u) ? x : ((i == 1u) ? y : z);
    }
    [[nodiscard]] constexpr float& operator[](uint32_t i) noexcept {
        return (i == 0u) ? x : ((i == 1u) ? y : z);
    }

    void storeTo(float dst[3]) const noexcept {
        dst[0] = x;
        dst[1] = y;
        dst[2] = z;
    }

    [[nodiscard]] constexpr std::array<float, 3> toArray() const noexcept { return {x, y, z}; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }

[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

[[nodiscard]] constexpr float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(lengthSq(v)); }

[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    return (len > 1e-8f) ? (v * (1.0f / len)) : Vec3{0.0f, 1.0f, 0.0f};
}

[[nodiscard]] constexpr Vec3 vecMin(const Vec3& a, const Vec3& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

[[nodiscard]] constexpr Vec3 vecMax(const Vec3& a, const Vec3& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

[[nodiscard]] constexpr Vec3 vecClamp(const Vec3& v, float lo, float hi) noexcept {
    return {
        std::clamp(v.x, lo, hi),
        std::clamp(v.y, lo, hi),
        std::clamp(v.z, lo, hi)
    };
}

[[nodiscard]] inline bool isFinite(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] constexpr float luminance(const Vec3& rgb) noexcept {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

} // namespace cynrc
