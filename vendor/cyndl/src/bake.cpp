// SPDX-License-Identifier: MIT
#include <cyndl/bake.hpp>
#include <cyndl/scene.hpp>
#include <stdexcept>
namespace cyndl {
#ifdef CYNDL_HAS_VULKAN
BakeResult bakeGpu(const BakeOptions&);
#endif
BakeResult bake(const BakeOptions& o) {
    if (!o.steps || !o.batch || !o.spp || !o.bounces || o.bounces > 8 ||
        o.config.mode != Mode::BakedConditioned)
        throw std::invalid_argument("Invalid bake parameters");
    if (o.backend != Backend::Cpu) {
#ifdef CYNDL_HAS_VULKAN
        try {
            return bakeGpu(o);
        } catch (const std::runtime_error&) {
            if (o.backend == Backend::Gpu)
                throw;
        }
#else
        if (o.backend == Backend::Gpu)
            throw std::runtime_error("Built without Vulkan");
#endif
    }
    CpuNdlSession cpu(o.config);
    Vector<GBuffer> g;
    Vector<Sample> batch(o.batch);
    if (!o.sampler)
        g = scene::gbuffer(o.size);
    float loss = 0;
    for (uint step = 0; step < o.steps; ++step) {
        if (o.sampler)
            o.sampler(step, batch);
        else
            batch = scene::samples(g, {}, o.batch, step, o.spp, o.bounces, true);
        loss = cpu.train(batch);
    }
    cpu.setWeightsFrozen(true);
    return {std::move(cpu), "cpu", loss};
}
} // namespace cyndl
