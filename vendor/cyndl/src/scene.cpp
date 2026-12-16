// SPDX-License-Identifier: MIT
#include <cyndl/scene.hpp>
#include <stdexcept>
namespace cyndl::scene {
namespace {
#include "shared.h"
#include "scene.h"
void validate(uint spp, uint bounces) {
    if (!spp || !bounces || bounces > 8)
        throw std::invalid_argument("Invalid path tracer settings");
}
} // namespace
LightCond lighting(float t, float lamp) {
    return daylight(t, lamp);
}
Vector<GBuffer> gbuffer(Extent size) {
    return gbuffer(size, {});
}
void ReflectionView::validate() const {
    if (!std::isfinite(cameraX) || !(roughness == -1.f || (roughness > 0 && roughness <= 1)))
        throw std::invalid_argument("Invalid reflection view");
}
Vector<GBuffer> gbuffer(Extent size, ReflectionView view) {
    view.validate();
    Vector<GBuffer> result(size.count());
    cynnl::parallelFor(size.count(), [&](uint b, uint e, uint) {
        for (uint i = b; i < e; ++i)
            result[i] = primary(i, size.width, size.height, view.roughness, view.cameraX);
    });
    return result;
}
Lobes trace(GBuffer g, LightCond l, uint seed, uint spp, uint bounces) {
    validate(spp, bounces);
    return integrate(g, l, seed, spp, bounces, -1.f);
}
Lobes traceReflection(GBuffer g, LightCond l, uint pixel, uint spp, uint bounces, ReflectionView view) {
    validate(spp, bounces);
    view.validate();
    return integrate(g, l, pixel ^ view.referenceSeed, spp, bounces, view.roughness);
}
Vector<Sample> samples(std::span<const GBuffer> g, LightCond l, uint count, uint frame, uint spp,
                       uint bounces, bool vary) {
    validate(spp, bounces);
    if (g.empty() || g.size() > UINT32_MAX || !count)
        throw std::invalid_argument("Invalid sample pool");
    Vector<Sample> batch(count);
    cynnl::parallelFor(
        count,
        [&](uint b, uint e, uint) {
            for (uint i = b; i < e; ++i) {
                uint key = scramble(i + frame * count);
                auto light = vary ? trainingLight(key) : l;
                auto p = g[sampleIndex(i, count, uint(g.size()), key)];
                batch[i] = {p, light, integrate(p, light, key + 5, spp, bounces, -1.f)};
            }
        },
        32);
    return batch;
}
} // namespace cyndl::scene
