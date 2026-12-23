#pragma once

#include "rayxel/core/Types.h"

#include <array>
#include <cmath>
#include <cstddef>

namespace rayxel::scene {

struct Vec2f {
    f32 x = 0.0f;
    f32 y = 0.0f;
};

struct Vec3f {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    [[nodiscard]] bool operator==(const Vec3f&) const noexcept = default;
};

struct Vec4f {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 w = 0.0f;
};

struct Vec3d {
    f64 x = 0.0;
    f64 y = 0.0;
    f64 z = 0.0;
    [[nodiscard]] bool operator==(const Vec3d&) const noexcept = default;
};

// Column-major 4x4 matrix (matches Slang Mat4Col: c0, c1, c2, c3).
struct alignas(16) Mat4f {
    std::array<f32, 16> m{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };

    static Mat4f identity() noexcept { return Mat4f{}; }

    static Mat4f fromTranslationScale(Vec3f t, Vec3f s = {1.0f, 1.0f, 1.0f}) noexcept {
        Mat4f r{};
        r.m[0] = s.x;
        r.m[5] = s.y;
        r.m[10] = s.z;
        r.m[12] = t.x;
        r.m[13] = t.y;
        r.m[14] = t.z;
        return r;
    }
};
static_assert(sizeof(Mat4f) == 64, "Mat4f must be 64 bytes");

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, f32 s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3f operator*(f32 s, Vec3f a) noexcept { return {a.x * s, a.y * s, a.z * s}; }

inline f32 dot(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline f32 length(Vec3f a) noexcept { return std::sqrt(dot(a, a)); }
inline Vec3f normalize(Vec3f a) noexcept {
    const f32 len = length(a);
    return (len > 1e-12f) ? (a * (1.0f / len)) : Vec3f{0.0f, 1.0f, 0.0f};
}

Mat4f invertMat4(const Mat4f& in) noexcept;

enum class DofMode : u32 { Off = 0, Physical = 1, Realtime = 2, NeuralRealtime = 3, NeuralPt = 4 };

// Physical camera descriptor (metres, right-handed by default).
struct CameraDesc {
    Vec3d position{0.0, 1.0, 3.2};
    Vec3d target{0.0, 1.0, 0.0};
    Vec3f up{0.0f, 1.0f, 0.0f};
    f32 verticalFovDeg = 40.0f;
    f32 apertureRadius = 0.0f;  // metres (0 = pinhole)
    f32 focusDistance = 3.0f;   // metres
    f32 nearClip = 0.001f;
    f32 farClip = 100000.0f;
    f32 exposure = 1.0f;        // linear exposure multiplier
    DofMode dofMode = DofMode::Physical; // preserve existing apertureRadius calls
};

// GPU camera uniform block (144 bytes, matches RayXelScene.slang GpuCamera).
struct alignas(16) GpuCamera {
    Vec4f originAndNear{0.0f, 0.0f, 0.0f, 0.001f};   // camera position in TLAS space, w = nearClip
    Vec4f forwardAndFar{0.0f, 0.0f, -1.0f, 1e5f};    // unit forward, w = farClip
    Vec4f rightAndTanHalfX{1.0f, 0.0f, 0.0f, 0.5f};  // unit right, w = tan(fovX/2)
    Vec4f upAndTanHalfY{0.0f, 1.0f, 0.0f, 0.5f};     // unit up, w = tan(fovY/2)
    Vec4f dofParams{0.0f, 3.0f, 1.0f, 0.0f};         // x = apertureRadius, y = focusDist, z = exposure, w = pad
    Vec4f prevCameraDelta{0.0f, 0.0f, 0.0f, 0.0f};   // prevCameraWorld - curCameraWorld (metres)
    Vec4f prevForwardAndTanX{0.0f, 0.0f, -1.0f, 0.5f};
    Vec4f prevUpAndTanY{0.0f, 1.0f, 0.0f, 0.5f};
    Vec4f prevOrigin{};  // camera position in the previous TLAS space, including across rebases
};
static_assert(sizeof(GpuCamera) == 144, "GpuCamera must be 144 bytes");

GpuCamera buildGpuCamera(const CameraDesc& cur, const CameraDesc& prev, u32 width, u32 height) noexcept;

} // namespace rayxel::scene
