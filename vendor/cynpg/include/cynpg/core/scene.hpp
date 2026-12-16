// SPDX-License-Identifier: MIT
#pragma once
#include <cynpg/core/session.hpp>
#include <filesystem>

namespace cynpg::scene {
struct DoorScene {
    float doorCenter = 0, doorWidth = .24f, doorBottom = .15f, doorTop = 1.45f;
    Vec3 emission{320, 280, 200};
    bool analyticLight = false; // Cosine point emitter: deterministic NEE control scene.
    void moveDoor() { doorCenter = .48f; }
};
struct Hit {
    Vec3 position{}, normal{}, albedo{};
    float distance = 1e30f;
    bool light = false, found = false;
};
Hit intersect(const DoorScene& scene, Vec3 origin, Vec3 direction);
GuideQuery cameraQuery(const DoorScene& scene, uint32_t x, uint32_t y, uint32_t width,
                       uint32_t height);
struct RenderConfig {
    uint32_t width = 64, height = 64, spp = 4, seed = 19;
    float alpha = .5f;
};
struct Image {
    uint32_t width = 0, height = 0;
    std::vector<Vec3> pixels;
};
struct RenderResult {
    Image image;
    std::vector<TrainingSample> samples;
};
std::vector<GuideQuery> cameraQueries(const DoorScene&, uint32_t width, uint32_t height);
RenderResult render(const DoorScene&, const RenderConfig&, std::span<const VmfMixture> guides = {},
                    uint32_t trainingCapacity = 16384);
double relativeMse(const Image& image, const Image& reference);
double psnr(const Image& image, const Image& reference);
void writePpm(const std::filesystem::path&, const Image&, float exposure = 1);
} // namespace cynpg::scene
