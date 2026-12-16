// SPDX-License-Identifier: MIT
#pragma once
#include "core.hpp"
namespace cyndl::scene {
struct ReflectionView {
    float roughness = -1.f; // -1 selects the original validation scene
    float cameraX = 0;
    uint referenceSeed = 0;
    void validate() const;
};
LightCond lighting(float timeOfDay, float lamp = 0);
Vector<GBuffer> gbuffer(Extent);
Vector<GBuffer> gbuffer(Extent, ReflectionView);
Lobes traceReflection(GBuffer, LightCond, uint pixel, uint spp, uint bounces, ReflectionView);
Lobes trace(GBuffer, LightCond, uint seed, uint spp = 1, uint bounces = 8);
Vector<Sample> samples(std::span<const GBuffer>, LightCond, uint count, uint frame, uint spp = 1,
                       uint bounces = 8, bool varyLight = false);
} // namespace cyndl::scene
