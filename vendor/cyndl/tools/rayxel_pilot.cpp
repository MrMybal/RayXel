// SPDX-License-Identifier: MIT
#include "RxsScene.h"
#include <rayxel/rhi/CommandList.h>
#include <cyndl/game_points.hpp>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <bit>
#include <numeric>

namespace rayxel::render {
neural::NdlBuffers pilotBuffers;
u32 pilotSalt = 0;
std::vector<u32> pilotTile;
// One traced sample per pilotDense pixels, more than the training points, for the correction.
u32 pilotDense = 0;
} // namespace rayxel::render
namespace rayxel::neural {
std::string pilotModel;
bool pilotHybrid = false;
// Cold start with the MLPs of the snapshot, a decoder trained on other scenes.
bool pilotDecoder = false;
float pilotMlpRate = cyndl::QualityModel::hybridMlpRate;
} // namespace rayxel::neural

namespace fs = std::filesystem;
using namespace rayxel;
using namespace rayxel::app::rxs;
using namespace rayxel::render;
using namespace cyndl;

template <class T> void download(rhi::Device& dev, rhi::BufferHandle source, std::vector<T>& data) {
    const auto bytes = data.size() * sizeof(T);
    rhi::BufferDesc d{};
    d.size = bytes;
    d.usage = rhi::BufferUsage::TransferDst;
    d.memory = rhi::MemoryUsage::GpuToCpu;
    d.registerBindless = false;
    auto rb = take(dev.createBuffer(d));
    auto cmd = take(dev.beginCommandList(rhi::QueueType::Graphics));
    rhi::BarrierBatch batch{};
    batch.memoryBarriers.push_back({rhi::PipelineStage::ComputeShader, rhi::AccessFlags::ShaderWrite,
                                    rhi::PipelineStage::Transfer, rhi::AccessFlags::TransferRead});
    cmd->pipelineBarrier(batch);
    cmd->copyBuffer(source, rb, bytes);
    check(dev.submitAndWait(std::move(cmd)));
    check(dev.readBuffer(rb, data.data(), bytes));
    dev.destroyBuffer(rb);
}

int main(int argc, char** argv) try {
    require(argc >= 5, "pilot RX_ROOT SHOTS OUT capture|paths|online|initial|warm|frozen|hybrid|decoder [temporal 0|1] "
                       "[snapshot] [--jungle]");
    const fs::path rx(argv[1]), out(argv[3]);
    const std::string mode(argv[4]);
    const bool capture = mode == "capture";
    const bool jungle = std::string(argv[argc - 1]) == "--jungle";
    if (jungle)
        --argc;
    const bool temporal = !capture && argc > 5 && std::string(argv[5]) == "1";
    if (mode == "frozen" || mode == "hybrid" || mode == "decoder") {
        require(argc == 7, "Missing trained snapshot");
        neural::pilotModel = argv[6];
        neural::pilotHybrid = mode == "hybrid";
        neural::pilotDecoder = mode == "decoder";
        // Experiments only. The default is the rate that loadHybrid applies.
        if (const char* rate = std::getenv("CYNDL_HYBRID_MLP_RATE"))
            neural::pilotMlpRate = std::stof(rate);
    } else
        require(capture || mode == "paths" || mode == "online" || mode == "initial" || mode == "warm", "Unknown mode");
    std::ifstream plan(argv[2]);
    u32 w = 0, h = 0;
    plan >> w >> h;
    const auto n = w * h;
    const u32 batch = std::min(n, 16384u);
    // Captures read the points back tile by tile. Playback may use a full frame.
    require(w > 0 && h > 0 && (capture ? w <= 1024 && h <= 1024 && n % batch == 0 : w <= 3840 && h <= 2160),
            "Invalid image size or tile count");
    if (capture && n > batch)
        pilotTile.resize(batch);
    fs::create_directories(out);
    neural::NeuralDeviceRequest request{};
    rhi::DeviceDesc desc{};
    desc.headless = true;
    desc.enableValidation = false;
    desc.applicationName = "CyNDL Game pilot";
    desc.pipelineCachePath = (fs::path(argv[0]).parent_path() / "pilot.vkcache").string();
    desc.hostDeviceRequest = request.callback();
    auto device = take(rhi::createVulkanDevice(desc));
    require(request.usable(), "CyNNL unavailable");
    std::cout << device->capabilities().deviceName << std::endl;
    Textures textures(*device);
    scene::Scene scene(*device);
    const auto bounds =
        rayxel::app::rxs::load(scene, textures, rx / "scenes/intel" / (jungle ? "jungle.rxs" : "sponza.rxs"));
    if (jungle) {
        scene::EnvironmentDesc black;
        black.zenithColor = black.horizonColor = black.groundColor = {};
        scene.setEnvironment(black);
    }
    std::ofstream meta(out / "bounds.txt");
    meta << std::setprecision(9);
    for (auto p : {bounds.lo, bounds.hi})
        meta << p.x << " " << p.y << " " << p.z << " ";
    meta.close();
    neural::NeuralHub hub;
    check(hub.initialize(*device, request, bounds.lo, bounds.hi));
    RenderSession session(*device);
    check(session.initialize((rx / "build/win64-clang-release/shaders").string()));
    session.setNeuralHub(&hub);
    RenderSettings settings{};
    settings.profile = RenderProfile::NeuralDeferred;
    settings.width = w;
    settings.height = h;
    settings.maxBounces = 6;
    settings.ndl.profile = 3;
    settings.ndl.model = neural::NdlModel::Balanced;
    settings.ndl.temporal = temporal;
    settings.ndl.mixed = !capture;
    settings.ndl.grid = !capture;
    settings.ndl.steps = capture ? 1 : 2;
    settings.ndl.spp = capture ? 32 : 1;
    settings.ndl.points = capture ? batch : 4096;
    // Experiments only: more training points per frame than the Game profile.
    if (const char* points = std::getenv("CYNDL_POINTS"); points && !capture)
        settings.ndl.points = u32(std::stoul(points));
    if (const char* dense = std::getenv("CYNDL_DENSE"); dense && !capture)
        pilotDense = u32(std::stoul(dense));
    settings.ndlScale = 2;
    settings.gpuTiming = true;
    settings.neural.freezeWeights = mode == "frozen" || mode == "initial";
    if (mode == "paths") {
        // What one path per pixel costs: the unbiased tracer, one sample per step, no accumulation.
        settings.profile = RenderProfile::OfflineUnbiased;
        settings.samplesPerStep = 1;
        settings.resetAccumulation = true;
    }
    std::vector<QualitySurface> g(n);
    std::vector<QualitySample> samples(batch), sums(n);
    std::vector<Vec3> direct(batch), total(n);
    std::ofstream timing(out / "timing.csv");
    timing << "frame,gpu_ms,paths_ms,ndl_ms,step_ms,updates\n";
    std::string key;
    u32 spp = 0;
    scene::CameraDesc cam{};
    cam.dofMode = scene::DofMode::Off;
    auto& eye = cam.position;
    auto& aim = cam.target;
    u32 count = 0;
    std::cout << "Starting " << mode << " " << w << "x" << h << std::endl;
    if (mode == "warm") {
        const auto start = plan.tellg();
        while (plan >> key >> spp >> eye.x >> eye.y >> eye.z >> aim.x >> aim.y >> aim.z >>
               cam.verticalFovDeg) {
            scene.setCamera(cam);
            check(session.renderStep(scene, settings));
        }
        plan.clear();
        plan.seekg(start);
        settings.neural.freezeWeights = true;
    }
    while (plan >> key >> spp >> eye.x >> eye.y >> eye.z >> aim.x >> aim.y >> aim.z >> cam.verticalFovDeg) {
        require(key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos,
                "Invalid key");
        // Below 32, one pass of that many paths: noisy inputs for denoising experiments.
        require(!capture || (spp >= 1 && spp <= 512 && (spp < 32 || spp % 32 == 0)), "Invalid spp");
        const u32 perPass = capture ? std::min(spp, 32u) : 1u;
        if (capture)
            settings.ndl.spp = perPass;
        pilotSalt = capture ? 1000000u : 0u;
        auto start = std::chrono::steady_clock::now();
        scene.setCamera(cam);
        double gpu = 0;
        const u32 passes = capture ? spp / perPass : 1;
        for (u32 it = 0; it < passes * (capture ? n / batch : 1); ++it) {
            const u32 first = it / passes * batch;
            const u32 pass = it % passes;
            std::iota(pilotTile.begin(), pilotTile.end(), first);
            check(session.renderStep(scene, settings));
            const auto& stats = session.stats();
            gpu += stats.gpuStepMs;
            if (!capture) {
                timing << key << "," << stats.gpuStepMs << "," << stats.gpuPathsMs << "," << stats.gpuNdlMs
                       << "," << stats.lastStepMs << "," << stats.ndlUpdates << std::endl;
                break;
            }
            require(stats.ndlTrainingPaths == batch * perPass, "Unexpected training budget");
            if (!it)
                download(*device, pilotBuffers.gbuffer, g);
            download(*device, pilotBuffers.samples, samples);
            download(*device, pilotBuffers.direct, direct);
            for (u32 j = 0; j < batch; ++j) {
                u32 i = first + j;
                require(samples[j].pixel == i, "Strata are not aligned");
                if (!pass) {
                    sums[i] = {i, {}};
                    total[i] = {};
                }
                auto& a = sums[i].light;
                auto& b = samples[j].light;
                a.diffuse = a.diffuse + b.diffuse / float(passes);
                a.specular = a.specular + b.specular / float(passes);
                a.transmitted = a.transmitted + b.transmitted / float(passes);
                total[i] = total[i] + direct[j] / float(passes);
            }
        }
        if (capture) {
            std::ofstream file(out / (key + ".bin"), std::ios::binary);
            for (u32 i = 0; i < n; i += batch)
                writeGameBlock(file, g, std::span(sums).subspan(i, batch),
                               std::span(total).subspan(i, batch));
            file.close();
            require(bool(file), "Cannot save point block");
            timing << key << "," << gpu << ",0,0,0," << session.stats().ndlUpdates << std::endl;
        } else if (spp) {
            std::vector<float> rgba;
            check(session.readAovRgba32f(AovType::Combined, rgba));
            std::ofstream file(out / (key + ".rgba"), std::ios::binary);
            file.write(reinterpret_cast<const char*>(rgba.data()), rgba.size() * 4);
            download(*device, pilotBuffers.gbuffer, g);
            std::ofstream(out / (key + ".surface"), std::ios::binary)
                .write(reinterpret_cast<const char*>(g.data()), g.size() * sizeof(g[0]));
        }
        ++count;
        if (capture || spp || count % 30 == 0)
            std::cout << key << " GPU " << gpu << " ms wall "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                      << " s" << std::endl;
    }
    require(plan.eof() && count, "Invalid camera file");
    check(device->waitIdle());
    std::cout << "OK " << count << " views" << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
