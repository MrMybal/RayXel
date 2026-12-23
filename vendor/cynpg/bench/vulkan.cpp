// SPDX-License-Identifier: MIT
#include "door_runner.hpp"
#include "host.hpp"
#include <cynnl/vk/profiler.hpp>
#include <cynpg/vk/session.hpp>
#include <fstream>
#include <iostream>
using namespace cynpg;
using namespace cynpg::test;
using cynpg::vk::detail::DoorRunner;
namespace {
const char* backend(cynnl::ExecutionBackend b) {
    switch (b) {
    case cynnl::ExecutionBackend::GpuCoopVec:
        return "CoopVec";
    case cynnl::ExecutionBackend::GpuCoopMat:
        return "CoopMat";
    case cynnl::ExecutionBackend::GpuFp16:
        return "FP16";
    default:
        return "Other";
    }
}
const char* presetName(Preset p) {
    return p == Preset::Lite ? "Lite" : p == Preset::Ultra ? "Ultra" : "Balanced";
}
double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}
void throughput(Host& host, const std::filesystem::path& dump, uint32_t overrideCount,
                uint32_t trainBatch, uint32_t trainSteps) {
    std::ofstream csv;
    if (!dump.empty()) {
        csv.open(dump / "timings.csv");
        csv << "device,preset,requested,active,train_backend,samples,train_batch,train_steps,query_"
               "ms,train_ms\n";
    }
    for (auto preset : {Preset::Lite, Preset::Balanced, Preset::Ultra})
        for (uint32_t resolution : {1920u * 1080u, 2560u * 1440u})
            for (auto requested :
                 {cynnl::ExecutionBackend::GpuCoopVec, cynnl::ExecutionBackend::GpuCoopMat}) {
                const uint32_t n = overrideCount ? overrideCount : resolution;
                if (overrideCount && resolution != 1920u * 1080u)
                    continue;
                NpgConfig c;
                c.preset = preset;
                c.maxInferBatchSize = n;
                c.maxTrainBatchSize = std::min(trainBatch, n);
                auto session = take(cynpg::vk::VkNpgSession::create(
                    host.ctx(), {c, requested, cynnl::ExecutionBackend::Auto}));
                must(session.initialize(host.queue(), host.pool()));
                DoorRunner runner(host.ctx(),
                                  overrideCount ? n : (resolution == 1920u * 1080u ? 1920u : 2560u),
                                  overrideCount ? 1 : (resolution == 1920u * 1080u ? 1080u : 1440u),
                                  c.maxTrainBatchSize, c.lobeCount());
                scene::DoorScene door;
                std::vector<TrainingSample> samples(c.maxTrainBatchSize);
                Rng rng(421);
                for (auto& t : samples) {
                    float u = rng.uniform(), v = rng.uniform();
                    const Vec3 direction = sampleVmf({1, 0, 0}, 8, u, v);
                    t = {{{-1.5f, .5f, 0}, 0, {1, 0, 0}, 1},
                         direction,
                         float(vmfPdf({1, 0, 0}, 8, direction)),
                         {1, 1, 1},
                         0};
                }
                auto staging = host.upload(samples);
                host.submit([&](VkCommandBuffer cmd) {
                    runner.recordPrepare(cmd, door);
                    VkBufferCopy cp{0, 0, uint64_t(samples.size()) * 64};
                    host.ctx().table().vkCmdCopyBuffer(cmd, staging.handle(),
                                                       runner.samples.handle(), 1, &cp);
                    host.ctx().barrierTransferToCompute(cmd);
                });
                auto profiler = take(cynnl::vk::VkTimestampProfiler::create(host.ctx(), 4));
                std::vector<double> qm, tm;
                for (int run = 0; run < 8; ++run) {
                    host.submit([&](VkCommandBuffer cmd) {
                        profiler.reset(cmd, 3);
                        profiler.writeTimestamp(cmd, 0);
                        must(session.recordQueryGuide(cmd, runner.queries.slice(),
                                                      runner.lobes.slice(), n));
                        profiler.writeTimestamp(cmd, 1);
                        for (uint32_t step = 0; step < trainSteps; ++step)
                            must(session.recordTrainStep(cmd, runner.samples.slice(),
                                                         c.maxTrainBatchSize));
                        profiler.writeTimestamp(cmd, 2);
                    });
                    auto ticks = take(profiler.readResults(3));
                    if (run) {
                        qm.push_back(profiler.ticksToMs(ticks[0], ticks[1]));
                        tm.push_back(profiler.ticksToMs(ticks[1], ticks[2]));
                    }
                }
                const auto active = session.network().activeInferBackend(),
                           tr = session.network().activeTrainBackend();
                std::cout << presetName(preset) << " samples=" << n
                          << " requested=" << backend(requested) << " active=" << backend(active)
                          << " train=" << backend(tr) << " query_ms=" << median(qm)
                          << " train_ms=" << median(tm) << '\n';
                if (csv)
                    csv << host.ctx().capabilities().deviceName << ',' << presetName(preset) << ','
                        << backend(requested) << ',' << backend(active) << ',' << backend(tr) << ','
                        << n << ',' << c.maxTrainBatchSize << ',' << trainSteps << ',' << median(qm)
                        << ',' << median(tm) << '\n';
            }
}
} // namespace
int vulkanBenchmark(int argc, char** argv) {
    try {
        uint32_t size = 256, gtSpp = 1024, frames = 45, overrideCount = 0, trainBatch = 16384,
                 trainSteps = 1;
        float alpha = .5f;
        bool measure = false, triangleWave = false, firstOnly = true, analyticLight = false;
        Preset preset = Preset::Balanced;
        std::filesystem::path dump;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--vulkan")
                continue;
            if (a == "--help") {
                std::cout
                    << "cynpg-bench --vulkan [--size 256] [--gt-spp 1024] [--frames 45] "
                       "[--dump-images DIR] [--preset Lite|Balanced|Ultra] [--alpha .5] "
                       "[--train-batch 16384] [--train-steps 1|2] [--triangle-wave] "
                       "[--all-bounces] [--analytic-light] [--throughput] [--sample-count N]\n";
                return 0;
            }
            if (a == "--all-bounces") {
                firstOnly = false;
                continue;
            }
            if (a == "--analytic-light") {
                analyticLight = true;
                continue;
            }
            if (a == "--triangle-wave") {
                triangleWave = true;
                continue;
            }
            if (a == "--first-bounce-only") {
                firstOnly = true;
                continue;
            }
            if (a == "--size" && i + 1 < argc)
                size = uint32_t(std::stoul(argv[++i]));
            else if (a == "--gt-spp" && i + 1 < argc)
                gtSpp = uint32_t(std::stoul(argv[++i]));
            else if (a == "--frames" && i + 1 < argc)
                frames = uint32_t(std::stoul(argv[++i]));
            else if (a == "--dump-images" && i + 1 < argc)
                dump = argv[++i];
            else if (a == "--alpha" && i + 1 < argc)
                alpha = std::stof(argv[++i]);
            else if (a == "--throughput")
                measure = true;
            else if (a == "--sample-count" && i + 1 < argc)
                overrideCount = uint32_t(std::stoul(argv[++i]));
            else if (a == "--train-batch" && i + 1 < argc)
                trainBatch = uint32_t(std::stoul(argv[++i]));
            else if (a == "--train-steps" && i + 1 < argc)
                trainSteps = uint32_t(std::stoul(argv[++i]));
            else if (a == "--preset" && i + 1 < argc) {
                std::string p = argv[++i];
                if (p == "Lite")
                    preset = Preset::Lite;
                else if (p == "Balanced")
                    preset = Preset::Balanced;
                else if (p == "Ultra")
                    preset = Preset::Ultra;
                else
                    throw std::runtime_error("unknown preset");
            } else
                throw std::runtime_error("unknown Vulkan argument: " + a);
        }
        if (!(alpha >= .25f && alpha <= .75f))
            throw std::runtime_error("--alpha must be in [0.25, 0.75]");
        if (!size || !gtSpp || frames < 30 || trainSteps < 1 || trainSteps > 2 || !trainBatch)
            throw std::runtime_error("invalid benchmark dimensions, frames or training count");
        if (!dump.empty())
            std::filesystem::create_directories(dump);
        Host host;
        if (measure) {
            throughput(host, dump, overrideCount, trainBatch, trainSteps);
            return 0;
        }
        NpgConfig c;
        c.preset = preset;
        c.liteTriangleWave = triangleWave;
        c.alpha = alpha;
        c.maxInferBatchSize = size * size;
        c.maxTrainBatchSize = std::min(trainBatch, size * size);
        auto session = take(cynpg::vk::VkNpgSession::create(host.ctx(), {c}));
        must(session.initialize(host.queue(), host.pool()));
        std::cout << "Scene preset=" << presetName(preset)
                  << " infer=" << backend(session.network().activeInferBackend())
                  << " train=" << backend(session.network().activeTrainBackend()) << '\n';
        DoorRunner runner(host.ctx(), size, size, c.maxTrainBatchSize, c.lobeCount());
        runner.inlineData = session.inlineBindings();
        runner.allBounces = !firstOnly;
        scene::DoorScene door;
        door.analyticLight = analyticLight;
        auto gt = runner.reference(host.queue(), host.pool(), door, gtSpp, 9041);
        host.submit([&](VkCommandBuffer cmd) { runner.recordRender(cmd, door, 4, 71, false); });
        auto base = runner.download(host.queue(), host.pool());
        if (!dump.empty()) {
            scene::writePpm(dump / "gt.ppm", gt);
            scene::writePpm(dump / "bsdf_4spp.ppm", base);
        }
        auto profiler = take(cynnl::vk::VkTimestampProfiler::create(host.ctx(), 8));
        std::ofstream csv;
        if (!dump.empty()) {
            std::ofstream configFile(dump / "benchmark_config.txt");
            configFile << "device=" << host.ctx().capabilities().deviceName
                       << "\npreset=" << presetName(preset) << "\nwidth=" << size
                       << "\nheight=" << size << "\nspp=4\nreference_spp=" << gtSpp
                       << "\nalpha=" << c.alpha << "\ntrain_batch=" << c.maxTrainBatchSize
                       << "\ntrain_steps=" << trainSteps << "\ntriangle_wave=" << triangleWave
                       << "\nall_bounces=" << !firstOnly << "\nanalytic_light=" << analyticLight
                       << "\ngradient_clip=" << c.gradientClip
                       << "\nmax_training_weight=" << c.maxTrainingWeight
                       << "\nnormalize_training_weight=" << c.normalizeTrainingWeight
                       << "\ntraining_weight_decay=" << c.trainingWeightDecay
                       << "\nnetwork_seed=" << c.seed
                       << "\nreference_seed=9041\ndynamic_reference_seed=8903\nbaseline_seed=71"
                          "\nframe_seed=57+11*frame\ndoor_moves_at_frame=31\n";
            if (!configFile)
                throw std::runtime_error("cannot write benchmark configuration");
            csv.open(dump / "scene_metrics.csv");
            if (!csv)
                throw std::runtime_error("cannot write scene metrics");
            csv << "frame,query_ms,render_ms,train_ms,relmse,psnr,bsdf_relmse,mse_gain\n";
        }
        for (uint32_t frame = 1; frame <= frames; ++frame) {
            if (frame == 31) {
                door.moveDoor();
                gt = runner.reference(host.queue(), host.pool(), door, gtSpp, 8903);
                host.submit(
                    [&](VkCommandBuffer cmd) { runner.recordRender(cmd, door, 4, 71, false); });
                base = runner.download(host.queue(), host.pool());
                if (!dump.empty())
                    scene::writePpm(dump / "gt_dynamic.ppm", gt);
            }
            host.submit([&](VkCommandBuffer cmd) {
                profiler.reset(cmd, 5);
                profiler.writeTimestamp(cmd, 0);
                runner.recordPrepare(cmd, door, frame * 11 + 57);
                must(session.recordQueryGuide(cmd, runner.queries.slice(), runner.lobes.slice(),
                                              size * size));
                profiler.writeTimestamp(cmd, 1);
                runner.recordRender(cmd, door, 4, frame * 11 + 57, true, c.alpha);
                profiler.writeTimestamp(cmd, 2);
                for (uint32_t step = 0; step < trainSteps; ++step)
                    must(session.recordTrainStep(cmd, runner.samples.slice(), runner.count.slice(),
                                                 c.maxTrainBatchSize));
                profiler.writeTimestamp(cmd, 3);
            });
            auto image = runner.download(host.queue(), host.pool());
            for (auto p : image.pixels)
                if (!finite(p))
                    throw std::runtime_error("non-finite scene output");
            auto ticks = take(profiler.readResults(4));
            double queryMs = profiler.ticksToMs(ticks[0], ticks[1]),
                   renderMs = profiler.ticksToMs(ticks[1], ticks[2]),
                   trainMs = profiler.ticksToMs(ticks[2], ticks[3]),
                   mse = scene::relativeMse(image, gt), p = scene::psnr(image, gt),
                   bm = scene::relativeMse(base, gt), gain = bm / mse;
            if (frame == 1 || frame == 10 || frame == 30 || frame == 45) {
                std::cout << "GPU frame=" << frame << " query_ms=" << queryMs
                          << " render_ms=" << renderMs << " train_ms=" << trainMs
                          << " relMSE=" << mse << " psnr=" << p << " mse_gain=" << gain << '\n';
            }
            if (csv)
                csv << frame << ',' << queryMs << ',' << renderMs << ',' << trainMs << ',' << mse
                    << ',' << p << ',' << bm << ',' << gain << '\n';
            if (!dump.empty() && frame == 30)
                scene::writePpm(dump / "guided_4spp_f30.ppm", image);
            if (!dump.empty() && frame == 45)
                scene::writePpm(dump / "guided_dynamic_f45.ppm", image);
        }
        if (!dump.empty()) {
            auto staging = host.buffer(runner.lobes.size());
            host.submit([&](VkCommandBuffer cmd) {
                host.ctx().barrierComputeToTransfer(cmd);
                VkBufferCopy cp{0, 0, runner.lobes.size()};
                host.ctx().table().vkCmdCopyBuffer(cmd, runner.lobes.handle(), staging.handle(), 1,
                                                   &cp);
            });
            auto lobes = host.read<VmfLobe>(staging, size_t(size) * size * c.lobeCount());
            scene::Image viz{size, size, {}};
            viz.pixels.resize(size_t(size) * size);
            for (size_t i = 0; i < viz.pixels.size(); ++i) {
                auto best = lobes[i * c.lobeCount()];
                for (uint32_t k = 1; k < c.lobeCount(); ++k)
                    if (lobes[i * c.lobeCount() + k].weight > best.weight)
                        best = lobes[i * c.lobeCount() + k];
                viz.pixels[i] = (best.direction + Vec3{1, 1, 1}) * .5f;
            }
            scene::writePpm(dump / "lobe_direction_viz.ppm", viz);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Vulkan benchmark: " << e.what() << '\n';
        return 1;
    }
}
