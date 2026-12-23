// SPDX-License-Identifier: MIT
#pragma once
#include "core.hpp"
#include <functional>
namespace cyndl {
enum class Backend { Auto, Cpu, Gpu };
struct BakeOptions {
    Config config{Preset::Balanced, Mode::BakedConditioned};
    Backend backend = Backend::Auto;
    uint steps = 512, batch = 2048, spp = 2, bounces = 8;
    Extent size{160, 90};
    std::string device;
    // Optional host scene. Fill a batch with independently conditioned samples.
    std::function<void(uint step, std::span<Sample>)> sampler;
};
struct BakeResult {
    CpuNdlSession model;
    std::string device;
    float lastLoss;
    std::string gpuError; // Backend::Auto only: why the GPU was not used
};
BakeResult bake(const BakeOptions&);
} // namespace cyndl
