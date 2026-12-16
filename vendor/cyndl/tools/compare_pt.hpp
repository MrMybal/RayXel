// SPDX-License-Identifier: MIT
#pragma once
#include "lab.hpp"
#include "reflections.hpp"

namespace lab {
inline void compareReflections(Headless& device, const std::filesystem::path& path) {
    std::filesystem::create_directories(path);
    ensure(std::filesystem::is_empty(path), "Choose an empty directory for --reflections");
    reflection::Experiment experiment(device, path);
    for (uint r : {2, 8, 20, 50})
        for (uint seed : {17, 43, 97})
            experiment.run(r, seed);
    experiment.info << "training_paths_shared=" << experiment.trainingPaths
                    << " reference_paths=" << experiment.referencePaths << std::endl;
}
inline double median(Vector<double>& times) {
    std::sort(times.begin(), times.end());
    return (times[(times.size() - 1) / 2] + times[times.size() / 2]) * .5;
}

// Verify row addressing and random seeds on a non-aligned image before timing.
inline void checkReferenceRows(Headless& device, VkNdlSession& live, LightCond light) {
    Lab test(device, {49, 27});
    live.beginFrame(0);
    device.submit([&](auto cmd) { live.recordGBuffer(cmd, test.size, test.g.slice()); });
    auto expected = test.reference(live, light);
    Image zeros(test.n);
    check(test.out.uploadHost(zeros.data(), test.out.size()));
    live.beginFrame(0);
    device.submit([&](auto cmd) {
        live.recordReference(cmd, test.size, test.g.slice(), test.out.slice(), light, 256, 8, 0, 9);
        live.recordReference(cmd, test.size, test.g.slice(), test.out.slice(), light, 256, 8, 9);
        test.ctx.barrierToHost(cmd);
    });
    ensure(rmse(expected, read<Pixel>(test.out), false) < 1e-6, "Striped path tracing mismatch");
}

// Compare the paths on the same device-local buffers. Only GPU commands between
// the timestamps count. All submissions finish before reusing the frame slot.
inline void comparePathTracing(Headless& device, const std::filesystem::path& file, uint frames) {
    auto model = CpuNdlSession::load(file);
    ensure(model.config().mode == Mode::BakedConditioned, "Expected a BakedConditioned model");
    const auto& ctx = device.context();
    constexpr Extent largest{2560, 1440};
    const uint capacity = largest.count();
    VkOptions v;
    v.config = model.config();
    v.config.mode = Mode::OnlineLive;
    v.maxInferBatchSize = capacity;
    v.maxTrainBatchSize = capacity * 15 / 1000;
    v.validationScene = true;
    VkNdlSession live(ctx, v);
    CpuNdlSession initial(v.config);
    v.config = model.config();
    v.training = v.validationScene = false;
    VkNdlSession frozen(ctx, v);
    device.upload(frozen, model);
    ensure(frozen.network().weightsFrozen(), "Expected frozen network");
    auto g = buffer(ctx, capacity * sizeof(GBuffer));
    auto out = buffer(ctx, capacity * sizeof(Pixel));
    auto samples = buffer(ctx, v.maxTrainBatchSize * sizeof(Sample));
    const auto light = scene::lighting(.5f);
    checkReferenceRows(device, live, light);
    auto timer = take(vk::VkTimestampProfiler::create(ctx, 3));

    auto timePass = [&](VkNdlSession& session, auto record) {
        session.beginFrame(0);
        device.submit([&](auto cmd) {
            timer.reset(cmd, 2);
            timer.writeTimestamp(cmd, 0);
            record(cmd);
            timer.writeTimestamp(cmd, 1);
        });
        auto ticks = take(timer.readResults(2));
        return timer.ticksToMs(ticks[0], ticks[1]);
    };
    constexpr uint warmup = 5, referenceFrames = 3;
    std::cout << "preset="
              << (v.config.preset == Preset::Balanced ? "Balanced"
                  : v.config.preset == Preset::Lite   ? "Lite"
                                                      : "Ultra")
              << " live=" << cynnl::executionBackendName(live.network().activeInferBackend())
              << " train=" << cynnl::executionBackendName(live.network().activeTrainBackend())
              << " baked=" << cynnl::executionBackendName(frozen.network().activeInferBackend())
              << " warmup=" << warmup << " reference_frames=" << referenceFrames << std::endl;
    std::cout
        << "height,divisor,pt1_ms,pt4_ms,pt16_ms,pt64_ms,pt256_ms,baked_ms,online_render_ms,online_total_ms,"
           "pt1_rmse,pt4_rmse,pt16_rmse,pt64_rmse,baked_rmse,online30_rmse"
        << std::endl;
    for (Extent e : {Extent{1920, 1080}, largest}) {
        live.beginFrame(0);
        device.submit([&](auto cmd) { live.recordGBuffer(cmd, e, g.slice()); });
        // Only the active pixels are copied. Downloads and comparisons are untimed.
        auto staging = buffer(ctx, e.count() * sizeof(Pixel), true);
        auto snapshot = [&]() {
            device.submit([&](auto cmd) {
                ctx.barrierAllComputeTransfer(cmd);
                VkBufferCopy copy{0, 0, staging.size()};
                ctx.table().vkCmdCopyBuffer(cmd, out.handle(), staging.handle(), 1, &copy);
                ctx.barrierToHost(cmd);
            });
            return read<Pixel>(staging);
        };
        auto traceFrame = [&](uint spp, uint rows) {
            double total = 0;
            for (uint y = 0; y < e.height; y += rows) {
                total += timePass(live, [&](auto cmd) {
                    live.recordReference(cmd, e, g.slice(), out.slice(), light, spp, 8, y,
                                         std::min(rows, e.height - y));
                });
            }
            ensure(std::isfinite(total) && total > 0, "Invalid path tracing timestamp");
            return total;
        };
        // Pipeline creation can leave the GPU at idle clocks, especially at 1080p.
        double preheat = 0;
        while (preheat < 750.)
            preheat += traceFrame(1, e.height);
        constexpr std::array<uint, 5> levels{1, 4, 16, 64, 256};
        std::array<double, levels.size()> pt{};
        std::array<Image, levels.size()> captures;
        for (uint k = 0; k < levels.size(); ++k) {
            const uint spp = levels[k];
            // Use 1 spp only to limit work per submission on slower GPUs. Each
            // reported time sums the measured timestamps for every actual row.
            const uint bands = uint(std::clamp(std::ceil(pt[0] * spp / 125.), 1., double(e.height)));
            const uint rows = (e.height + bands - 1) / bands;
            const uint repeats = spp >= 64 ? referenceFrames : frames;
            const uint skip = spp >= 64 ? 0 : warmup;
            Vector<double> ms;
            if (spp >= 64)
                timePass(live, [&](auto cmd) {
                    live.recordReference(cmd, e, g.slice(), out.slice(), light, spp, 8, 0, rows);
                });
            for (uint i = 0; i < repeats + skip; ++i) {
                double elapsed = traceFrame(spp, rows);
                if (i >= skip)
                    ms.push_back(elapsed);
                if (spp >= 64)
                    std::cout << "# PT" << spp << " " << e.height << "p rows=" << rows << " frame=" << i + 1
                              << " ms=" << elapsed << std::endl;
            }
            pt[k] = median(ms);
            captures[k] = snapshot();
            std::cout << "# PT" << spp << " " << e.height << "p rows=" << rows << " median_ms=" << pt[k]
                      << std::endl;
        }
        const auto& gt = captures.back();
        std::array<double, levels.size() - 1> errors{};
        for (size_t i = 0; i < errors.size(); ++i)
            errors[i] = rmse(captures[i], gt);
        ensure(pt.back() > pt[0] && errors[0] > 0, "Invalid reference comparison");
        const auto batch = e.count() * 15 / 1000;
        for (auto scale : {Resolution::Full, Resolution::Half, Resolution::Quarter}) {
            device.upload(live, initial);
            VkRender render{e, g.slice(), out.slice(), light, scale};
            Vector<double> baked, lighting, online;
            for (uint i = 0; i < frames + warmup; ++i) {
                double ms = timePass(frozen, [&](auto cmd) { frozen.recordRenderLighting(cmd, render); });
                if (i >= warmup)
                    baked.push_back(ms);
            }
            auto bakedImage = snapshot();
            auto advance = [&](uint frame) {
                live.beginFrame(0);
                device.submit([&](auto cmd) {
                    timer.reset(cmd, 3);
                    timer.writeTimestamp(cmd, 0);
                    live.recordTrace(cmd, e, g.slice(), samples.slice(), {light, batch, frame});
                    live.recordTrain(cmd, samples.slice(), batch, 2);
                    timer.writeTimestamp(cmd, 1);
                    live.recordRenderLighting(cmd, render);
                    timer.writeTimestamp(cmd, 2);
                });
            };
            for (uint i = 1; i <= frames + warmup; ++i) {
                advance(i);
                auto ticks = take(timer.readResults(3));
                if (i > warmup) {
                    lighting.push_back(timer.ticksToMs(ticks[1], ticks[2]));
                    online.push_back(timer.ticksToMs(ticks[0], ticks[2]));
                }
            }
            // Keep the frame used for quality fixed regardless of --frames.
            uint done = frames + warmup;
            if (done > 30) {
                device.upload(live, initial);
                done = 0;
            }
            for (uint i = done + 1; i <= 30; ++i)
                advance(i);
            auto onlineImage = snapshot();
            std::cout << e.height << "," << uint(scale);
            for (double ms : pt)
                std::cout << "," << ms;
            std::cout << "," << median(baked) << "," << median(lighting) << "," << median(online);
            for (double err : errors)
                std::cout << "," << err;
            std::cout << "," << rmse(bakedImage, gt) << "," << rmse(onlineImage, gt) << std::endl;
        }
    }
}
} // namespace lab
