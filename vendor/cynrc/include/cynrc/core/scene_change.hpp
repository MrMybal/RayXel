// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Reaction of the cache to a change of the lighting or of the geometry (a lamp switched off, a door
// opened). Training alone removes the old light slowly: the EMA weights that queries and bootstraps read
// trail the trained weights by about 100 steps, so the cache shows a "ghost light" for tens of frames. A
// session told of the change (notifySceneChange) reacts during a few training calls, the same way on the
// CPU and on the GPU: it runs more optimizer steps, and averages the weights over a few steps only.

#pragma once

#include "cynrc/core/types.hpp"

#include <algorithm>
#include <cstdint>

namespace cynrc {

// Optimizer steps of a reacting call at intensity 1: 4 times those of the configuration, at least 8 (a
// change of light needs about that many to be learnt) and at most 16 (the limit of trainStepsPerFrame).
inline constexpr uint32_t kNrcMinReactionSteps = 8u;
inline constexpr uint32_t kNrcMaxReactionSteps = 16u;
// EMA decay per optimizer step at intensity 1: the weights are averaged over the last 5 steps or so. Without
// any average the image overshoots when a light comes on.
inline constexpr float kNrcReactionEmaDecay = 0.8f;

// The reaction in progress of a session (sceneReaction()).
struct NrcSceneReaction {
    float intensity = 0.0f;   // (0, 1]; 0 without a reaction
    uint32_t framesLeft = 0u; // training calls still to react; 0 = no reaction

    [[nodiscard]] constexpr bool active() const noexcept { return framesLeft > 0u; }

    // Optimizer steps of a call that runs `baseSteps` (1 to 16) without a reaction.
    [[nodiscard]] constexpr uint32_t trainSteps(uint32_t baseSteps) const noexcept {
        const uint32_t full = std::clamp(4u * baseSteps, kNrcMinReactionSteps, kNrcMaxReactionSteps);
        if (!active() || full <= baseSteps) {
            return baseSteps;
        }
        return baseSteps + static_cast<uint32_t>(static_cast<float>(full - baseSteps) * intensity + 0.5f);
    }

    // Part of the way that the EMA weights move towards the trained weights before each optimizer step
    // (0 without a reaction). The step then applies the usual decay of the configuration.
    [[nodiscard]] constexpr float emaBlend() const noexcept {
        return active() ? intensity * (1.0f - kNrcReactionEmaDecay) : 0.0f;
    }

    // One reacting training call is done.
    constexpr void advance() noexcept {
        if (framesLeft > 0u && --framesLeft == 0u) {
            intensity = 0.0f;
        }
    }
};

// Starts a reaction of `frames` training calls, or extends the one in progress (the higher intensity and
// the longer duration win). Refuses (InvalidArgument, reaction unchanged) an intensity outside (0, 1],
// NaN included, and 0 frames.
[[nodiscard]] inline Status addSceneChange(NrcSceneReaction& reaction, float intensity, uint32_t frames) {
    if (!(intensity > 0.0f && intensity <= 1.0f)) {
        return Status::error(StatusCode::InvalidArgument, "CyNRC: notifySceneChange: intensity must be in (0, 1]");
    }
    if (frames == 0u) {
        return Status::error(StatusCode::InvalidArgument, "CyNRC: notifySceneChange: frames must be > 0");
    }
    reaction.intensity = std::max(reaction.intensity, intensity);
    reaction.framesLeft = std::max(reaction.framesLeft, frames);
    return Status::success();
}

} // namespace cynrc
