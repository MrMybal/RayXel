// SPDX-License-Identifier: MIT
#include "compare_pt.hpp"
#include <charconv>
using namespace lab;
void measure(Headless& device, Preset preset, uint frames) {
    constexpr Extent maxSize{2560, 1440};
    uint maxN = maxSize.count();
    auto& ctx = device.context();
    VkOptions v;
    v.config.preset = preset;
    v.validationScene = true;
    v.maxInferBatchSize = maxN;
    v.maxTrainBatchSize = maxN * 15 / 1000;
    std::cout << "Creating preset " << uint(preset) << std::endl;
    VkNdlSession s(ctx, v);
    device.upload(s, CpuNdlSession(v.config));
    auto g = buffer(ctx, maxN * sizeof(GBuffer)), out = buffer(ctx, maxN * sizeof(Pixel));
    auto samples = buffer(ctx, v.maxTrainBatchSize * sizeof(Sample));
    auto profiler = take(vk::VkTimestampProfiler::create(ctx, 7));
    const auto& net = s.network();
    auto light = scene::lighting(.5f);
    ensure(net.isFusedInferenceActive(), "No fused kernel");
    for (Extent e : {Extent{1920, 1080}, maxSize}) {
        auto batch = e.count() * 15 / 1000;
        device.submit([&](auto cmd) { s.recordGBuffer(cmd, e, g.slice()); });
        for (auto scale : {Resolution::Full, Resolution::Half, Resolution::Quarter}) {
            constexpr uint warmup = 5;
            std::array<Vector<double>, 5> measurements;
            for (uint frame = 0; frame < frames + warmup; frame++) {
                s.beginFrame(0);
                device.submit([&](auto cmd) {
                    profiler.reset(cmd, 7);
                    profiler.writeTimestamp(cmd, 0);
                    s.recordTrace(cmd, e, g.slice(), samples.slice(), {light, batch, frame});
                    profiler.writeTimestamp(cmd, 1);
                    s.recordTrain(cmd, samples.slice(), batch, 2);
                    profiler.writeTimestamp(cmd, 2);
                    VkRender r{e, g.slice(), out.slice(), light, scale};
                    r.profiler = &profiler;
                    r.firstQuery = 3;
                    s.recordRenderLighting(cmd, r);
                });
                auto ticks = take(profiler.readResults(7));
                if (frame >= warmup)
                    for (uint i = 0; i < 5; i++) {
                        uint k = i < 2 ? i : i + 1;
                        measurements[i].push_back(profiler.ticksToMs(ticks[k], ticks[k + 1]));
                    }
            }
            std::array<double, 5> sums{};
            for (uint i = 0; i < 5; ++i)
                sums[i] = median(measurements[i]);
            std::cout << (preset == Preset::Lite       ? "Lite"
                          : preset == Preset::Balanced ? "Balanced"
                                                       : "Ultra")
                      << "," << e.height << "," << uint(scale) << ","
                      << cynnl::executionBackendName(net.activeInferBackend()) << ","
                      << cynnl::executionBackendName(net.activeTrainBackend()) << "," << batch;
            for (double ms : sums)
                std::cout << "," << ms;
            std::cout << "," << sums[2] + sums[3] + sums[4] << std::endl;
        }
    }
}
int main(int argc, char** argv) try {
    std::string device;
    uint frames = 15, steps = 4096;
    bool timings = true, compare = false;
    std::filesystem::path dir, model, reflections;
    for (int i = 1; i < argc; ++i) {
        std::string_view k = argv[i];
        if (k == "--help") {
            std::cout << "cyndl-bench [--device substring] [--frames N] [--dump-images dir] [--images-only] "
                         "[--model file.cyndl] [--steps N] [--compare-pt]\n"
                         "cyndl-bench --device substring --reflections empty-dir\n";
            return 0;
        }
        if (k == "--compare-pt") {
            compare = true;
            continue;
        }
        if (k == "--images-only") {
            timings = false;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("Missing value");
        std::string_view val = argv[i];
        if (k == "--device")
            device = val;
        else if (k == "--dump-images")
            dir = val;
        else if (k == "--model")
            model = val;
        else if (k == "--reflections") {
            ensure(!val.empty(), "Missing reflections directory");
            reflections = val;
        } else if (k == "--frames" || k == "--steps") {
            uint& n = k == "--frames" ? frames : steps;
            auto [p, err] = std::from_chars(val.data(), val.data() + val.size(), n);
            ensure(err == std::errc{} && p == val.data() + val.size() && n && n < 1000000, "Invalid number");
        } else
            throw std::invalid_argument("Unknown option");
    }
    ensure(timings || !dir.empty(), "--images-only needs --dump-images");
    ensure(!compare || (timings && !model.empty() && dir.empty()),
           "--compare-pt requires --model and runs separately from image dumps");
    if (!reflections.empty()) {
        ensure(!device.empty() && argc == 5, "--reflections requires only --device and an empty directory");
        Headless d(device);
        compareReflections(d, reflections);
        return 0;
    }
    Headless d(device);
    std::cout << std::fixed << std::setprecision(5) << d.context().capabilities().deviceName
              << " frames=" << frames << std::endl;
    if (compare) {
        comparePathTracing(d, model, frames);
        return 0;
    }
    if (!dir.empty()) {
        std::filesystem::create_directories(dir);
        Lab lab(d, {480, 270});
        live(lab, true, dir);
        if (model.empty()) {
            model = dir / "balanced.cyndl";
            bakeScene(d, lab.size, steps, model);
        }
        conditioned(lab, model, dir);
    }
    if (timings) {
        std::cout << "preset,height,divisor,infer,train,paths,trace_ms,train2_ms,pack_ms,infer_ms,compose_ms,"
                     "lighting_ms\n";
        for (auto preset : {Preset::Balanced, Preset::Lite, Preset::Ultra})
            measure(d, preset, frames);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
