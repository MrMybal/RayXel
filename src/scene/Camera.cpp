#include "rayxel/scene/Camera.h"

#include <algorithm>
#include <cmath>

namespace rayxel::scene {

namespace {

constexpr f32 kPi = 3.14159265358979323846f;

} // namespace

Mat4f invertMat4(const Mat4f& in) noexcept {
    const f32* m = in.m.data();
    f32 inv[16]{};

    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] +
             m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] -
             m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] +
             m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] -
              m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];

    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] -
             m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] +
             m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] -
             m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] +
              m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];

    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] +
             m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] -
             m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] +
              m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] -
              m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];

    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] -
             m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] +
             m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] -
              m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] +
              m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

    const f32 det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (std::abs(det) < 1e-20f) {
        return Mat4f::identity();
    }
    const f32 invDet = 1.0f / det;
    Mat4f out{};
    for (int i = 0; i < 16; ++i) {
        out.m[static_cast<std::size_t>(i)] = inv[i] * invDet;
    }
    return out;
}

GpuCamera buildGpuCamera(const CameraDesc& cur, const CameraDesc& prev, u32 width, u32 height) noexcept {
    const f32 aspect = (height > 0u) ? (static_cast<f32>(width) / static_cast<f32>(height)) : 1.0f;

    auto computeBasis = [&](const CameraDesc& c, Vec3f& fwd, Vec3f& right, Vec3f& up, f32& tanX, f32& tanY) {
        const Vec3f d{
            static_cast<f32>(c.target.x - c.position.x),
            static_cast<f32>(c.target.y - c.position.y),
            static_cast<f32>(c.target.z - c.position.z),
        };
        fwd = normalize(d);
        Vec3f upHint = normalize(c.up);
        if (std::abs(dot(fwd, upHint)) > 0.999f) {
            upHint = (std::abs(fwd.y) < 0.9f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
        }
        right = normalize(cross(fwd, upHint));
        up = normalize(cross(right, fwd));
        const f32 fovRad = std::clamp(c.verticalFovDeg, 1.0f, 175.0f) * (kPi / 180.0f);
        tanY = std::tan(0.5f * fovRad);
        tanX = tanY * aspect;
    };

    Vec3f fwd{}, right{}, up{};
    f32 tanX = 0.5f, tanY = 0.5f;
    computeBasis(cur, fwd, right, up, tanX, tanY);

    Vec3f pFwd{}, pRight{}, pUp{};
    f32 pTanX = 0.5f, pTanY = 0.5f;
    computeBasis(prev, pFwd, pRight, pUp, pTanX, pTanY);

    GpuCamera gpu{};
    gpu.originAndNear = {0.0f, 0.0f, 0.0f, std::max(cur.nearClip, 1e-5f)};
    gpu.forwardAndFar = {fwd.x, fwd.y, fwd.z, std::max(cur.farClip, 1.0f)};
    gpu.rightAndTanHalfX = {right.x, right.y, right.z, tanX};
    gpu.upAndTanHalfY = {up.x, up.y, up.z, tanY};
    gpu.dofParams = {(cur.dofMode == DofMode::Physical || cur.dofMode == DofMode::NeuralPt) ? std::max(cur.apertureRadius, 0.0f) : 0.0f, std::max(cur.focusDistance, 0.01f),
                     std::max(cur.exposure, 1e-4f), 0.0f};
    gpu.prevCameraDelta = {
        static_cast<f32>(prev.position.x - cur.position.x),
        static_cast<f32>(prev.position.y - cur.position.y),
        static_cast<f32>(prev.position.z - cur.position.z),
        0.0f,
    };
    gpu.prevForwardAndTanX = {pFwd.x, pFwd.y, pFwd.z, pTanX};
    gpu.prevUpAndTanY = {pUp.x, pUp.y, pUp.z, pTanY};
    return gpu;
}

} // namespace rayxel::scene
