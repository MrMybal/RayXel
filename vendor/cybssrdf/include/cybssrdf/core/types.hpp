// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/host_allocator.hpp"
#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cybssrdf {

using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;
using cynnl::Vector;

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kInvPi = 0.31830988618379067154f;
inline constexpr float kInvTwoPi = 0.15915494309189533577f;

inline constexpr uint32_t kFeatureDim = 16u;
inline constexpr uint32_t kOutputDim = 16u;
inline constexpr uint32_t kNumLobes = 2u;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr Vec2() noexcept = default;
    constexpr Vec2(float x_, float y_) noexcept : x(x_), y(y_) {}

    constexpr Vec2 operator+(const Vec2& b) const noexcept { return {x + b.x, y + b.y}; }
    constexpr Vec2 operator-(const Vec2& b) const noexcept { return {x - b.x, y - b.y}; }
    constexpr Vec2 operator*(float s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2 operator/(float s) const noexcept { return {x / s, y / s}; }
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float v) noexcept : x(v), y(v), z(v) {}
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr float& operator[](uint32_t i) noexcept { return i == 0u ? x : (i == 1u ? y : z); }
    constexpr float operator[](uint32_t i) const noexcept { return i == 0u ? x : (i == 1u ? y : z); }

    constexpr Vec3 operator+(const Vec3& b) const noexcept { return {x + b.x, y + b.y, z + b.z}; }
    constexpr Vec3 operator-(const Vec3& b) const noexcept { return {x - b.x, y - b.y, z - b.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(const Vec3& b) const noexcept { return {x * b.x, y * b.y, z * b.z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3& operator+=(const Vec3& b) noexcept { x += b.x; y += b.y; z += b.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& b) noexcept { x -= b.x; y -= b.y; z -= b.z; return *this; }
    constexpr Vec3& operator*=(const Vec3& b) noexcept { x *= b.x; y *= b.y; z *= b.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }
[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(lengthSq(v)); }
[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    return len > 1e-20f ? (v / len) : Vec3{0.0f, 0.0f, 1.0f};
}
[[nodiscard]] inline float luminance(const Vec3& rgb) noexcept {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}
[[nodiscard]] inline float maxComponent(const Vec3& v) noexcept {
    return std::max({v.x, v.y, v.z});
}
[[nodiscard]] inline float minComponent(const Vec3& v) noexcept {
    return std::min({v.x, v.y, v.z});
}
[[nodiscard]] inline Vec3 clampVec3(const Vec3& v, float lo, float hi) noexcept {
    return {std::clamp(v.x, lo, hi), std::clamp(v.y, lo, hi), std::clamp(v.z, lo, hi)};
}

// Orthonormal tangent basis (Duff et al. 2017)
inline void buildOrthonormalBasis(const Vec3& n, Vec3& t, Vec3& b) noexcept {
    const float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + n.z);
    const float bb = n.x * n.y * a;
    t = {1.0f + sign * n.x * n.x * a, sign * bb, -sign * n.x};
    b = {bb, sign + n.y * n.y * a, -n.y};
}

enum class ModelPreset : uint32_t {
    Tiny = 0,      // 2 x 16 hidden MLP (CoopVec/CoopMat/DP4a/FP16)
    Balanced = 1,  // 2 x 32 hidden MLP (CoopVec/CoopMat/DP4a/FP16)
    Ultra = 2,     // 3 x 48 hidden MLP (CoopMat/DP4a/FP16; inline CoopVec auto-fallback FP16)
    Custom = 255
};

[[nodiscard]] constexpr const char* modelPresetName(ModelPreset p) noexcept {
    switch (p) {
    case ModelPreset::Tiny:     return "tiny";
    case ModelPreset::Balanced: return "balanced";
    case ModelPreset::Ultra:    return "ultra";
    case ModelPreset::Custom:   return "custom";
    }
    return "unknown";
}

enum class EvalMode : uint32_t {
    PathTraceSurrogate = 0, // Mode 1: mixture lobe sampling + chromatic T_rgb + exact MIS PDF
    RealTimeEval = 1        // Mode 2: backlit translucency + adaptive multi-radius diffusion weights
};

enum class Backend : uint32_t {
    NeuralAuto = 0,       // Best available CyNNL backend (CoopVec -> CoopMat -> DP4a -> FP16 -> CPU)
    NeuralCpu = 1,        // Pure CPU CyNNL reference
    AnalyticalBurley = 2, // Christensen-Burley Normalized Diffusion analytical fallback
    GpuFp16 = 3,
    GpuDp4a = 4,
    GpuCoopMat = 5,
    GpuCoopVec = 6
};

[[nodiscard]] constexpr const char* backendName(Backend b) noexcept {
    switch (b) {
    case Backend::NeuralAuto:       return "neural-auto";
    case Backend::NeuralCpu:        return "neural-cpu";
    case Backend::AnalyticalBurley: return "analytical-burley";
    case Backend::GpuFp16:          return "fp16";
    case Backend::GpuDp4a:          return "dp4a";
    case Backend::GpuCoopMat:       return "coopmat";
    case Backend::GpuCoopVec:       return "coopvec";
    }
    return "unknown";
}

} // namespace cybssrdf
