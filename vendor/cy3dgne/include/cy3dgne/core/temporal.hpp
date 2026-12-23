// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cy3dgne {

// Persistent temporal history state (stores ONLY stabilized residuals + prev geometry for disocclusion)
struct TemporalHistoryCpu {
    uint32_t width = 0u;
    uint32_t height = 0u;
    bool hasHistory = false;
    std::vector<ResidualPacket> prevResiduals;
    std::vector<float> prevDepth;
    std::vector<Float4> prevNormalMetallic;
    std::vector<uint32_t> prevMaterialClassId;
    float prevExposureScale = 1.0f; // GbufferView::exposureScale of prevResiduals

    void resize(uint32_t w, uint32_t h) {
        width = w;
        height = h;
        hasHistory = false;
        const size_t n = static_cast<size_t>(w) * h;
        prevResiduals.assign(n, ResidualPacket::identity());
        prevDepth.assign(n, 0.0f);
        prevNormalMetallic.assign(n, Float4{0.0f, 1.0f, 0.0f, 0.0f});
        prevMaterialClassId.assign(n, 0u);
    }

    void reset() noexcept { hasHistory = false; }
};

// Camera of a frame. Positions are in the units of GbufferView::depth; with a large world, give them
// relative to a common origin near the camera.
struct CameraPose {
    Float3 position{};
    Float3 forward{0.0f, 0.0f, -1.0f}; // unit vectors
    Float3 right{1.0f, 0.0f, 0.0f};
    Float3 up{0.0f, 1.0f, 0.0f};
    float fovYRad = 1.0f;
    float aspect = 16.0f / 9.0f; // width / height
};

// GbufferView::previousDepth for a perspective camera that moved from `previous` to `current`.
[[nodiscard]] Float4 previousDepthTransform(const CameraPose& current, const CameraPose& previous) noexcept;

// Temporal stabilization of predicted residuals ONLY (Catmull-Rom reprojection +
// depth/normal/material disocclusion rejection + 3x3 variance clamp).
// Never blurs baseColorHDR!
void temporalStabilizeResidualsCpu(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> rawResiduals,
    const TemporalHistoryCpu& history,
    std::span<ResidualPacket> stabilizedOut,
    const TemporalConfig& cfg);

// Commit current frame's stabilized residuals & geometry into history for next frame
void updateTemporalHistoryCpu(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> stabilizedResiduals,
    TemporalHistoryCpu& history);

} // namespace cy3dgne
