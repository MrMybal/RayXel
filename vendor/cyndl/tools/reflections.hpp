// SPDX-License-Identifier: MIT
#pragma once
#include "reflection_metrics.hpp"
#include <chrono>
#include <thread>

namespace lab::reflection {
constexpr Extent size{512, 512};
constexpr uint batch = 2048, frames = 256, bounces = 6, referenceSpp = 64;
constexpr std::array<Resolution, 3> scales{Resolution::Full, Resolution::Half, Resolution::Quarter};
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline float camera(uint frame) {
    // Train at multiples of 0.025, hold out the half-steps between them.
    if (frame <= 128)
        return 0;
    if (frame <= 160)
        return (int(frame) - 128) * .025f;
    if (frame <= 224)
        return (192 - int(frame)) * .025f;
    return (int(frame) - 256) * .025f;
}
inline VkOptions options(DirectionEncoding d) {
    VkOptions v;
    v.config.direction = d;
    v.config.emaDecay = .985f;
    v.maxInferBatchSize = size.count();
    v.maxTrainBatchSize = batch;
    v.validationScene = true;
    return v;
}
inline void parity(Headless& device, VkNdlSession& gpu, DirectionEncoding encoding, std::ostream& report) {
    auto cfg = options(encoding).config;
    CpuNdlSession cpu(cfg);
    Lab small(device, {48, 37});
    const auto light = scene::lighting(0, 1);
    scene::ReflectionView pose{.2f, .45f, 0x76240000u};
    gpu.beginFrame(0);
    device.submit([&](auto cmd) {
        gpu.recordGBuffer(cmd, small.size, small.g.slice(), pose);
        gpu.recordReference(cmd, small.size, small.g.slice(), small.out.slice(), light, 4, bounces, 0, 0,
                            pose);
        small.ctx.barrierToHost(cmd);
    });
    auto g = read<GBuffer>(small.g);
    auto gt = read<Pixel>(small.out);
    auto geom = scene::gbuffer(small.size, pose);
    Vector<Sample> samples;
    for (uint i = 0; i < small.n; ++i) {
        auto delta = geom[i].view - g[i].view;
        ensure(dot(delta, delta) < 1e-8f && geom[i].metallic == g[i].metallic &&
                   geom[i].roughness == g[i].roughness,
               "Primary CPU/Vulkan mismatch");
        if (i % 4 == 0)
            samples.push_back({g[i], light, scene::traceReflection(g[i], light, i, 4, bounces, pose)});
    }
    for (int j = 0; j < 12; ++j)
        ensure(std::isfinite(cpu.train(samples)), "CPU training loss");
    device.upload(gpu, cpu);
    for (auto res : scales) {
        auto cpuImage = cpu.renderLighting(small.size, g, light, {res});
        auto gpuImage = small.render(gpu, light, res);
        auto error = rmse(cpuImage.pixels, gpuImage, false);
        report << "parity direction=" << uint(encoding) << " divisor=" << uint(res) << " hdr_rmse=" << error
               << std::endl;
        ensure(error < .01, "Direction packing CPU/Vulkan mismatch");
    }
    for (auto& px : gt)
        ensure(std::isfinite(dot(px.litHDR, px.litHDR)), "Reference non-finite");
}
struct Timing {
    Vector<double> values;
    void write(std::ostream& out) {
        ensure(!values.empty(), "No GPU measurements");
        std::sort(values.begin(), values.end());
        auto n = values.size();
        out << ',' << (values[(n - 1) / 2] + values[n / 2]) * .5 << ',' << values[(95 * n + 99) / 100 - 1];
    }
};
struct Times {
    Timing trace, train, render, total;
};
struct Experiment {
    Headless& device;
    const vk::VkContext& ctx;
    std::filesystem::path dir;
    LightCond light = scene::lighting(0, 1);
    std::ofstream metrics, timing, info;
    vk::GpuBuffer g, out, samples, readG, readImage;
    vk::VkTimestampProfiler timer;
    std::array<std::unique_ptr<VkNdlSession>, 2> networks;
    std::array<std::array<std::array<Position, 3>, 3>, 2> previous{};
    std::array<std::array<std::array<Times, 3>, 2>, 2> times{};
    double traceMs = 0;
    uint seed = 0, rough = 0;
    uint64_t trainingPaths = 0, referencePaths = 0;
    void stopCheck() const { ensure(!std::filesystem::exists(dir / "STOP"), "Stopped at user request"); }
    explicit Experiment(Headless& d, const std::filesystem::path& path)
        : device(d), ctx(d.context()), dir(path), timer(take(vk::VkTimestampProfiler::create(ctx, 4))) {
        stopCheck();
        for (auto* file : {&metrics, &timing, &info})
            file->exceptions(std::ios::failbit | std::ios::badbit);
        metrics.open(dir / "metrics.csv");
        timing.open(dir / "timings.csv");
        info.open(dir / "run.txt");
        metrics << std::setprecision(9)
                << "roughness,seed,frame,phase,camera_x,direction,divisor,region,pixels,local_pixels,"
                   "hdr_rmse,local_rmse,luma_p95,ref_p95,peak_x,peak_y,ref_x,ref_y,peak_distance_px,delta_"
                   "error_px\n";
        timing
            << std::setprecision(9)
            << "roughness,seed,direction,divisor,phase,frames,train_paths_per_frame,"
               "trace_ms,trace_p95_ms,train_ms,train_p95_ms,render_ms,render_p95_ms,total_ms,total_p95_ms\n";
        info << "device=" << ctx.capabilities().deviceName
             << " size=512x512 Balanced EMA=0.985 training=256x2048x1 "
                "steps=2 bounces=6 reference_spp=64 seeds=17,43,97"
             << std::endl;
        g = buffer(ctx, size.count() * sizeof(GBuffer));
        out = buffer(ctx, size.count() * sizeof(Pixel));
        samples = buffer(ctx, batch * sizeof(Sample));
        readG = buffer(ctx, g.size(), true);
        readImage = buffer(ctx, out.size(), true);
        uint64_t memory = g.size() + out.size() + samples.size();
        for (uint i = 0; i < 2; ++i) {
            stopCheck();
            auto start = Clock::now();
            std::cout << "Creating " << (i ? "R" : "V") << " on " << ctx.capabilities().deviceName
                      << std::endl;
            networks[i] = std::make_unique<VkNdlSession>(ctx, options(DirectionEncoding(i)));
            auto& net = networks[i]->network();
            memory += networks[i]->allocatedDeviceBytes();
            info << "direction=" << i << " startup_wall_ms=" << elapsed(start)
                 << " device_bytes=" << networks[i]->allocatedDeviceBytes()
                 << " infer=" << cynnl::executionBackendName(net.activeInferBackend())
                 << " train=" << cynnl::executionBackendName(net.activeTrainBackend()) << std::endl;
            stopCheck();
            parity(device, *networks[i], DirectionEncoding(i), info);
        }
        info << "paired_device_bytes=" << memory << " host_staging_bytes=" << readG.size() + readImage.size()
             << std::endl;
    }
    template <typename T> Vector<T> copy(const vk::GpuBuffer& src, const vk::GpuBuffer& staging) {
        device.submit([&](auto cmd) {
            ctx.barrierAllComputeTransfer(cmd);
            VkBufferCopy c{0, 0, src.size()};
            ctx.table().vkCmdCopyBuffer(cmd, src.handle(), staging.handle(), 1, &c);
            ctx.barrierToHost(cmd);
        });
        return read<T>(staging);
    }
    void reset() {
        times = {};
        previous = {};
        for (auto& s : networks) {
            s->setWeightsFrozen(false);
            s->beginFrame(0);
            auto staging = buffer(ctx, s->network().uploadStagingBytes(), true);
            void* ptr = nullptr;
            ensure(ctx.table().vkMapMemory(ctx.device(), staging.memory(), 0, VK_WHOLE_SIZE, 0, &ptr) ==
                       VK_SUCCESS,
                   "Staging map");
            device.submit(
                [&](auto cmd) { check(s->network().recordReinitialize(cmd, {staging.slice(), ptr}, seed)); });
            ctx.table().vkUnmapMemory(ctx.device(), staging.memory());
        }
    }
    void prepare(uint frame, scene::ReflectionView view, bool frozen) {
        auto& s = *networks[0];
        s.beginFrame(0);
        device.submit([&](auto cmd) {
            s.recordGBuffer(cmd, size, g.slice(), view);
            if (!frozen) {
                timer.reset(cmd, 2);
                timer.writeTimestamp(cmd, 0);
                s.recordTrace(cmd, size, g.slice(), samples.slice(),
                              {light, batch, seed * 1024 + frame, 1, bounces, false, view});
                timer.writeTimestamp(cmd, 1);
            }
        });
        traceMs = 0;
        if (!frozen) {
            auto t = take(timer.readResults(2));
            traceMs = timer.ticksToMs(t[0], t[1]);
            trainingPaths += batch;
        }
    }
    Image reference(scene::ReflectionView view) {
        auto& s = *networks[0];
        s.beginFrame(0);
        device.submit([&](auto cmd) {
            s.recordReference(cmd, size, g.slice(), out.slice(), light, referenceSpp, bounces, 0, 0, view);
        });
        referencePaths += uint64_t(size.count()) * referenceSpp;
        return copy<Pixel>(out, readImage);
    }
    void render(uint which, uint level, bool frozen, bool sampleTime, double& updateMs) {
        auto& s = *networks[which];
        s.beginFrame(0);
        const bool update = level == 0 && !frozen;
        device.submit([&](auto cmd) {
            timer.reset(cmd, 3);
            timer.writeTimestamp(cmd, 0);
            if (update)
                s.recordTrain(cmd, samples.slice(), batch, 2);
            timer.writeTimestamp(cmd, 1);
            s.recordRenderLighting(cmd, {size, g.slice(), out.slice(), light, scales[level]});
            timer.writeTimestamp(cmd, 2);
        });
        auto ticks = take(timer.readResults(3));
        if (update)
            updateMs = timer.ticksToMs(ticks[0], ticks[1]);
        auto renderMs = timer.ticksToMs(ticks[1], ticks[2]);
        if (sampleTime) {
            auto& m = times[frozen][which][level];
            m.trace.values.push_back(traceMs);
            m.train.values.push_back(updateMs);
            m.render.values.push_back(renderMs);
            m.total.values.push_back(traceMs + updateMs + renderMs);
        }
    }
    void evaluate(uint which, uint level, uint frame, scene::ReflectionView view, const Image& gt,
                  const std::array<Region, 3>& masks, const std::string& tag) {
        auto img = copy<Pixel>(out, readImage);
        uint divisor = uint(scales[level]);
        const char* variant = which ? "R" : "V";
        if (!tag.empty())
            png(dir / (tag + "_" + variant + std::to_string(divisor) + ".png"), size, img);
        for (uint k = 0; k < masks.size(); ++k) {
            const auto& mask = masks[k];
            auto ref = mask.reference;
            auto p = mask.measure(img, gt, size.width);
            Position delta{p.peak.x - ref.peak.x, p.peak.y - ref.peak.y};
            auto& prior = previous[which][level][k];
            metrics << view.roughness << ',' << seed << ',' << frame << ','
                    << (frame > frames ? "held"
                        : frame <= 128 ? "fixed"
                                       : "motion")
                    << ',' << view.cameraX << ',' << variant << ',' << divisor << ',' << mask.name << ','
                    << mask.pixels.size() << ',' << mask.local.size() << ',' << p.rmse << ',' << p.local
                    << ',' << p.p95 << ',' << ref.p95 << ',' << p.peak.x << ',' << p.peak.y << ','
                    << ref.peak.x << ',' << ref.peak.y << ',' << std::hypot(delta.x, delta.y) << ',';
            if (frame > 128 && frame <= frames)
                metrics << std::hypot(delta.x - prior.x, delta.y - prior.y);
            metrics << '\n';
            prior = delta;
        }
    }
    void run(uint r, uint key) {
        rough = r;
        seed = key;
        stopCheck();
        reset();
        auto tag = "r" + std::to_string(r) + "_s" + std::to_string(seed);
        std::cout << tag << " started" << std::endl;
        constexpr std::array<float, 4> held{-.6125f, -.1875f, .1875f, .6125f};
        for (uint f = 1; f <= frames + held.size(); ++f) {
            stopCheck();
            bool frozen = f > frames;
            bool inspect = frozen || f == 128 || (f > 128 && f % 8 == 0);
            scene::ReflectionView view{float(r) / 100.f, frozen ? held[f - frames - 1] : camera(f),
                                       0xa5a50000u ^ (seed * 0x9e3779b9u) ^ (f * 0x85ebca6bu)};
            if (f == frames + 1) {
                for (auto& s : networks) {
                    auto state =
                        take(s->network().readTrainState(device.host().queue(), device.host().commandPool()));
                    info << tag << " loss=" << state.loss << " steps=" << state.mlpStep
                         << " skipped=" << state.skippedSteps << std::endl;
                    ensure(!state.skippedSteps && state.mlpStep == frames * 2 && std::isfinite(state.loss),
                           "Invalid training state");
                    s->setWeightsFrozen(true);
                }
            }
            prepare(f, view, frozen);
            std::string capture;
            Image gt;
            std::array<Region, 3> masks;
            if (inspect) {
                gt = reference(view);
                masks = regions(copy<GBuffer>(g, readG), gt, size.width);
                if (f == frames + 3 || (seed == 17 && (f == 128 || f == 160))) {
                    capture = tag + "_f" + std::to_string(f);
                    png(dir / (capture + "_pt.png"), size, gt);
                }
            }
            // One shared batch per frame. Swap execution order and keep a single
            // queue submission in flight. All scales see the exact same weights.
            double trainMs[2]{};
            for (uint level = 0; level < 3; ++level) {
                for (uint order = 0; order < 2; ++order) {
                    uint i = order ^ (f & 1u);
                    if (frozen) {
                        for (int j = 0; j < 8; ++j)
                            render(i, level, true, j > 0, trainMs[i]);
                    } else
                        render(i, level, false, f > 8, trainMs[i]);
                    if (inspect)
                        evaluate(i, level, f, view, gt, masks, capture);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        for (uint frozen = 0; frozen < 2; ++frozen)
            for (uint which = 0; which < 2; ++which)
                for (uint level = 0; level < 3; ++level) {
                    auto& t = times[frozen][which][level];
                    timing << float(r) / 100.f << ',' << key << ',' << (which ? "R" : "V") << ','
                           << uint(scales[level]) << ',' << (frozen ? "held" : "online") << ','
                           << t.total.values.size() << ',' << (frozen ? 0 : batch);
                    t.trace.write(timing);
                    t.train.write(timing);
                    t.render.write(timing);
                    t.total.write(timing);
                    timing << '\n';
                }
        timing.flush();
        metrics.flush();
        std::cout << tag << " completed" << std::endl;
    }
};
} // namespace lab::reflection
