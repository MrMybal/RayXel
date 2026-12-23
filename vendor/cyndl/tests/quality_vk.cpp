// SPDX-License-Identifier: MIT
#include "../tools/lab.hpp"
#include <cyndl/quality_vk.hpp>
#include <set>
using namespace lab;
static void upload(Headless& device, VkQualitySession& session, const QualityModel& cpu) {
    const auto& ctx = device.context();
    session.beginFrame();
    for (uint j = 0; j < session.config().count(); ++j) {
        auto staging = buffer(ctx, session.network(j).uploadStagingBytes(), true);
        void* data = nullptr;
        ensure(ctx.table().vkMapMemory(ctx.device(), staging.memory(), 0, VK_WHOLE_SIZE, 0, &data) ==
                   VK_SUCCESS,
               "Map failed");
        device.submit([&](auto cmd) { session.recordUpload(cmd, cpu, j, {staging.slice(), data}); });
        ctx.table().vkUnmapMemory(ctx.device(), staging.memory());
    }
}
void quality(Headless& device, bool split, bool guided = false) {
    const auto& ctx = device.context();
    QualityConfig cfg;
    cfg.separate = split;
    cfg.guided = guided;
    cfg.stableDiffuse = guided;
    cfg.base.preset = Preset::Lite;
    cfg.base.emaDecay = .95f;
    const Extent e{49, 27};
    const uint n = e.count(), batch = 128;
    Vector<QualitySurface> g(n);
    Vector<QualitySample> samples;
    for (uint i = 0; i < n; ++i) {
        auto& a = g[i];
        a.g.depth = 1.f;
        a.g.normal = a.g.view = {0, 0, 1};
        a.g.position = {float(i % 49) / 25 - 1, float(i / 49) / 14 - 1, 0};
        a.g.roughness = .15f;
        a.f0 = {.04f, .04f, .04f};
        a.material = i % 49 < 24 ? 1 : 2;
        if (!i)
            a.material = 3;
        if (a.material == 1)
            a.kd = {.4f, .7f, .6f};
        else {
            a.kt = {1, 1, 1};
            a.transmission = 1;
        }
        samples.push_back({i, {a.kd, {.02f, .01f, .03f}, a.kt * .4f}});
    }
    g.back().g.emissive = {501, 340, 126};
    g.back().g.depth = 0;
    QualityModel cpu(cfg);
    Vector<Vec3> direct(guided ? batch : 0, {.12f, .21f, .18f});
    Vector<IndirectGuide> guides(guided ? n : 0, {{.1f, .3f, .5f}, .65f});
    for (int k = 0; k < 40; ++k)
        cpu.train(g, {samples.data(), batch}, direct);
    const auto ref = cpu.infer(g, guides);
    Image expected(n);
    for (uint i = 0; i < n; ++i)
        expected[i].litHDR = composite(g[i], ref[i]);
    VkQualitySession s(ctx, cfg, n, batch * 2);
    upload(device, s, cpu);
    auto surface = buffer(ctx, n * sizeof(QualitySurface), true);
    auto targets = buffer(ctx, batch * sizeof(QualitySample), true);
    auto hdr = buffer(ctx, n * sizeof(Pixel), true);
    auto r = buffer(ctx, n * sizeof(Radiance), true);
    auto count = buffer(ctx, 4, true);
    auto indices = buffer(ctx, batch * 4, true);
    check(surface.uploadHost(g.data(), surface.size()));
    QualityFrame frame{e,    surface.slice(), targets.slice(), hdr.slice(), r.slice(), Resolution::Full, 0, 2,
                       false};
    auto measure = buffer(ctx, batch * sizeof(Vec3), true);
    auto incident = buffer(ctx, n * sizeof(IndirectGuide), true);
    if (guided) {
        check(measure.uploadHost(direct.data(), measure.size()));
        check(incident.uploadHost(guides.data(), incident.size()));
        frame.directDiffuse = measure.slice();
        frame.indirectGuide = incident.slice();
    }
    auto render = [&]() {
        s.beginFrame();
        device.submit([&](auto cmd) {
            s.recordLighting(cmd, frame);
            ctx.barrierAllComputeTransfer(cmd);
            auto view = s.inferenceCount();
            VkBufferCopy copy{view.offset, 0, 4};
            ctx.table().vkCmdCopyBuffer(cmd, view.buffer, count.handle(), 1, &copy);
            ctx.barrierToHost(cmd);
        });
        return read<Pixel>(hdr);
    };
    auto full = render();
    auto error = rmse(expected, full, false);
    std::cout << "heads=" << cfg.count() << " full HDR RMSE=" << error << std::endl;
    ensure(error < .01, "CPU Vulkan parity");
    ensure(rmse(full, render(), false) < 1e-6, "Frozen weights");
    {
        // Traced samples that agree with the prediction change nothing. A scene
        // three times brighter than predicted is followed, with frozen weights.
        const auto lobes = read<Radiance>(r);
        Vector<QualitySample> exact(n), bright(n);
        for (uint i = 0; i < n; ++i) {
            exact[i] = {i, lobes[i]};
            bright[i] = {i, {lobes[i].diffuse * 3.f, lobes[i].specular * 3.f, lobes[i].transmitted * 3.f}};
        }
        // One sample per pixel, then fewer, gathered in cells of 4x4 and, for the last, 8x8 pixels.
        auto dense = buffer(ctx, n * sizeof(QualitySample), true);
        auto level = [&](const Image& image) {
            double sum = 0;
            for (uint i = 0; i < n; ++i)
                if (g[i].material == 1)
                    sum += image[i].litHDR.y;
            return sum;
        };
        frame.samples = dense.slice();
        for (uint spacing : {1u, 3u, 10u, 20u}) {
            // 7919 has no factor in common with the pixel count: unique pixels all over the image.
            Vector<QualitySample> picked(n / spacing);
            auto pick = [&](const Vector<QualitySample>& from) {
                for (uint i = 0; i < picked.size(); ++i)
                    picked[i] = from[uint(i * 7919ull % n)];
                check(dense.uploadHost(picked.data(), picked.size() * sizeof(QualitySample)));
            };
            frame.correction = uint(picked.size());
            s.resetHistory();
            pick(exact);
            const auto same = render();
            std::cout << "correction 1/" << spacing << ": agreeing samples " << level(same) / level(full);
            ensure(std::abs(level(same) / level(full) - 1) < .02 && rmse(same, full, false) < .02 * level(full) / n,
                   "Correction of a right prediction");
            s.resetHistory();
            pick(bright);
            const auto followed = render();
            std::cout << ", three times brighter " << level(followed) / level(full) << std::endl;
            ensure(std::abs(level(followed) / level(full) - 3) < .3, "Correction of a wrong prediction");
            const auto kept = read<Radiance>(r);
            for (uint i = 0; i < n; ++i) {
                Vec3 d = kept[i].diffuse - lobes[i].diffuse, t = kept[i].transmitted - lobes[i].transmitted;
                ensure(dot(d, d) + dot(t, t) < 1e-12f, "Correction changed the radiance");
            }
        }
        if (guided) {
            // A predicted highlight that the samples do not find is taken away
            // without turning its dark surroundings black.
            auto lit = guides;
            const auto bright = [](uint i) { return i % 49 >= 9 && i % 49 < 17; };
            for (uint i = 0; i < n; ++i)
                lit[i] = {bright(i) ? Vec3{100, 100, 100} : Vec3{.1f, .3f, .5f}, 1};
            check(incident.uploadHost(lit.data(), incident.size()));
            frame.correction = 0;
            s.resetHistory();
            render();
            const auto high = read<Radiance>(r);
            Vector<QualitySample> picked(n / 10);
            for (uint i = 0; i < picked.size(); ++i) {
                const uint k = uint(i * 7919ull % n);
                picked[i] = {k, high[k]};
                if (bright(k))
                    picked[i].light.diffuse = high[k].diffuse * .01f;
            }
            check(dense.uploadHost(picked.data(), picked.size() * sizeof(QualitySample)));
            frame.correction = uint(picked.size());
            s.resetHistory();
            const auto image = render();
            float left = 1;
            for (uint i = 0; i < n; ++i)
                if (g[i].material == 1 && !bright(i))
                    left = std::min(left, image[i].litHDR.y / composite(g[i], high[i]).y);
            std::cout << "missed highlight: its surroundings keep at least " << left << " of their light" << std::endl;
            ensure(left > .05f, "Correction subtracted a highlight from its surroundings");
            check(incident.uploadHost(guides.data(), incident.size()));
        }
        frame.samples = targets.slice();
        frame.correction = 0;
        s.resetHistory();
        ensure(rmse(full, render(), false) < 1e-6, "Correction changed the model");
    }
    // Timings are those of the previous frame, read by beginFrame.
    s.setProfiling(true);
    render();
    ensure(s.timings().total() == 0, "Timings before any profiled frame");
    render();
    const auto spent = s.timings();
    std::cout << "stages ms: pack=" << spent.pack << " infer=" << spent.infer << " resolve=" << spent.resolve
              << " train=" << spent.train << std::endl;
    // Frozen weights: the training stage is two timestamps with no pass between them.
    ensure(spent.resolve > 0 && spent.pack > 0 && spent.infer > 0 && spent.train < spent.resolve &&
               spent.total() < 1000,
           "GPU stage timings");
    s.setProfiling(false);
    ensure(s.timings().total() == 0, "Timings after profiling");
    if (guided) {
        // A changed view may have zero motion at the centre of rotation.
        // Its sharp lobes must not retain an incompatible highlight.
        frame.temporal = true;
        for (auto& a : g)
            a.g.view = {.6f, 0, .8f};
        check(surface.uploadHost(g.data(), surface.size()));
        render();
        const auto rotated = read<Radiance>(r);
        s.resetHistory();
        render();
        const auto fresh = read<Radiance>(r);
        for (uint i = 0; i < n; ++i) {
            Vec3 ds = rotated[i].specular - fresh[i].specular;
            Vec3 dt = rotated[i].transmitted - fresh[i].transmitted;
            ensure(dot(ds, ds) + dot(dt, dt) < 1e-10f, "Stale angular history");
        }
        for (auto& a : g)
            a.g.view = {0, 0, 1};
        check(surface.uploadHost(g.data(), surface.size()));
        s.resetHistory();
        frame.temporal = false;
        frame.indirectGuide = {};
        auto off = render();
        ensure(rmse(off, full, false) > 1e-6, "No guide contribution");
        frame.indirectGuide = incident.slice();
        ensure(rmse(render(), full, false) < 1e-6, "Guide toggle changed the model");
        auto filtered = buffer(ctx, n * sizeof(Pixel), true);
        Vector<ReflectionGuide> tracking(reduced(e, Resolution::Half).count(), {1.f/49.f, 0, 1, 1});
        auto hits = buffer(ctx, tracking.size() * sizeof(ReflectionGuide), true);
        check(hits.uploadHost(tracking.data(), hits.size()));
        frame.temporal = true;
        frame.reconstructed = filtered.slice();
        frame.reflections = hits.slice();
        s.resetHistory();
        auto raw = render();
        ensure(rmse(read<Pixel>(filtered), raw, false) < 1e-5, "Dirty first reconstruction");
        render();
        ensure(std::isfinite(rmse(read<Pixel>(filtered), raw, false)), "Invalid tracking output");
        for (auto& sample : tracking)
            sample.deltaU = std::numeric_limits<float>::quiet_NaN();
        check(hits.uploadHost(tracking.data(), hits.size()));
        render();
        ensure(std::isfinite(rmse(read<Pixel>(filtered), raw, false)), "Invalid reflection fallback");
        frame.reflections = frame.reconstructed = {};
        frame.temporal = false;
        s.resetHistory();
        auto screen = buffer(ctx, n * sizeof(Pixel), true);
        frame.screenOutput = screen.slice();
        frame.pixelSpread = .025f;
        // The entire synthetic receiver is flat. No horizon should darken
        // it, including its last row and column (both dimensions are odd).
        for (auto mask : {1u, 2u, 3u}) {
            frame.gtao = (mask & 1u) != 0;
            frame.ssgi = (mask & 2u) != 0;
            auto base = render();
            ensure(rmse(read<Pixel>(screen), base, false) < 1e-6, "Flat screen-space self-shadowing");
            ensure(rmse(full, base, false) < 1e-6, "Screen effects changed the reference");
        }
        frame.gtao = frame.ssgi = false;
        frame.screenOutput = {};
        s.resetHistory();
    }
    for (auto res : {Resolution::Half, Resolution::Quarter}) {
        frame.scale = res;
        auto low = render();
        auto num = read<uint>(count)[0];
        auto fallback = num - reduced(e, res).count();
        std::cout << "scale=" << uint(res) << " exact fallback=" << fallback << "/" << n << std::endl;
        ensure(num <= n && num > reduced(e, res).count(), "Compact fallback count");
        Vec3 delta = low[0].litHDR - full[0].litHDR;
        ensure(dot(delta, delta) < 1e-5f && low.back().litHDR.x == 501, "Isolated material or emission");
    }
    s.beginFrame();
    device.submit([&](auto cmd) {
        s.recordSelect(cmd, e, surface.slice(), indices.slice(), batch, 5, true);
        ctx.barrierToHost(cmd);
    });
    auto ids = read<uint>(indices);
    ensure(std::set<uint>(ids.begin(), ids.end()).size() == batch, "Duplicate picks");
    Vector<QualitySample> train;
    for (auto i : ids) {
        ensure(i < n, "Index out of range");
        train.push_back(samples[i]);
    }
    check(targets.uploadHost(train.data(), targets.size()));
    frame.scale = Resolution::Full;
    frame.temporal = true;
    frame.cameraMoving = true;
    frame.points = batch;
    s.resetHistory();
    auto after = render();
    auto shift = rmse(full, after, false);
    ensure(std::isfinite(shift) && shift > 0, "Training failed");
    for (uint j = 0; j < cfg.count(); ++j) {
        auto state = take(s.network(j).readTrainState(device.host().queue(), device.host().commandPool()));
        ensure(state.mlpStep >= 2 && state.lastStepApplied && state.skippedSteps == 0 &&
                   state.lastSampleCount == batch,
               "Training update skipped");
    }
    frame.cameraMoving = false;
    frame.points = 0;
    // Same weights and surfaces, only the movement flag and train count
    // changed. A switch between raw and averaged weights would pop here.
    s.resetHistory();
    ensure(rmse(after, render(), false) < 1e-6, "Lighting changed when camera stopped");
    for (auto& a : g) {
        a.instance++;
        a.motionX = .65f / 49;
        a.g.position.x += .1f;
    }
    check(surface.uploadHost(g.data(), surface.size()));
    auto changed = render();
    s.resetHistory();
    ensure(rmse(changed, render(), false) < 1e-6, "History leaked across instances");
    // Two batches of stable anchors after sixteen warm-up frames. No
    // additional paths are present in the input buffer.
    for (auto& a : g)
        a.motionX = 0;
    check(surface.uploadHost(g.data(), surface.size()));
    frame.points = batch;
    for (uint k = 0; k < 18; ++k)
        render();
    frame.cameraMoving = true;
    auto verifyBatch = [&](uint expectedCount) {
        auto current = render();
        ensure(std::isfinite(rmse(current, full, false)), "Nonfinite orbit image");
        for (uint j = 0; j < cfg.count(); ++j) {
            auto state =
                take(s.network(j).readTrainState(device.host().queue(), device.host().commandPool()));
            ensure(state.lastStepApplied && state.skippedSteps == 0 && state.lastSampleCount == expectedCount,
                   "Unexpected camera replay batch");
        }
    };
    verifyBatch(batch + batch / 2);
    // Examples of the former lighting are not replayed, and the surfaces stay known.
    frame.lightingChange = 1.f;
    verifyBatch(batch);
    frame.lightingChange = 0.f;
    // The predictions are not saved again before the model has followed.
    verifyBatch(batch);
    for (float invalid : {-.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        frame.lightingChange = invalid;
        bool refused = false;
        try {
            render();
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        ensure(refused, "Invalid lighting change accepted");
    }
    frame.lightingChange = 0.f;
    s.resetHistory();
    verifyBatch(batch);
    std::cout << "camera replay: " << batch << " -> " << (batch + batch / 2) << " -> " << batch << std::endl;
    // More samples than training points, as traced for the correction. The
    // selection may exceed the training capacity, and a step still takes one batch.
    const uint wide = n / 2;
    auto many = buffer(ctx, wide * 4, true);
    s.beginFrame();
    device.submit([&](auto cmd) {
        s.recordSelect(cmd, e, surface.slice(), many.slice(), wide, 7, true);
        ctx.barrierToHost(cmd);
    });
    auto picked = read<uint>(many);
    ensure(wide > batch * 2 && std::set<uint>(picked.begin(), picked.end()).size() == wide,
           "Duplicate picks beyond the batch");
    Vector<QualitySample> traced;
    for (auto i : picked) {
        ensure(i < n, "Index out of range");
        traced.push_back(samples[i]);
    }
    auto wideSamples = buffer(ctx, wide * sizeof(QualitySample), true);
    auto wideDirect = buffer(ctx, wide * sizeof(Vec3), true);
    check(wideSamples.uploadHost(traced.data(), wideSamples.size()));
    check(wideDirect.uploadHost(Vector<Vec3>(wide, {.12f, .21f, .18f}).data(), wideDirect.size()));
    frame.samples = wideSamples.slice();
    if (guided)
        frame.directDiffuse = wideDirect.slice();
    frame.cameraMoving = false;
    frame.correction = wide;
    s.resetHistory();
    verifyBatch(batch);
    std::cout << "training on " << batch << " of " << wide << " samples" << std::endl;
}
QualityConfig guidedConfig() {
    QualityConfig cfg;
    cfg.separate = cfg.guided = cfg.stableDiffuse = true;
    cfg.base.emaDecay = .95f;
    return cfg;
}
// A diffuse wall that fills the view, and its light for a lamp of power 1.
struct Wall {
    Extent size;
    Vector<QualitySurface> surfaces;
    Vector<float> light;
    explicit Wall(Extent e) : size(e), surfaces(e.count()), light(e.count()) {
        for (uint i = 0; i < e.count(); ++i) {
            const float x = 1.9f * (float(i % e.width) / e.width - .5f),
                        y = 1.9f * (float(i / e.width) / e.height - .5f);
            auto& a = surfaces[i];
            a.g.position = {x, y, 0};
            a.g.depth = 1;
            a.g.normal = a.g.view = {0, 0, 1};
            a.g.roughness = .8f;
            a.kd = {.5f, .5f, .5f};
            a.f0 = {.04f, .04f, .04f};
            a.material = a.instance = 1;
            light[i] = .25f + .2f * std::sin(3 * x) * std::cos(2 * y);
        }
    }
    // One path per pixel is as noisy as this: an exponential law.
    QualitySample trace(uint pixel, float power, uint& seed) const {
        seed = seed * 1664525u + 1013904223u;
        const float v = -std::log((float(seed >> 8) + .5f) / 16777216.f) * power * light[pixel];
        return {pixel, {{v, v, v}, {}, {}}};
    }
};
// The share of a surface that keeps its history, at 1080 lines with a field of view
// of 60 degrees: an object that crosses the view, and a floor seen at a low angle
// from a camera that moves forward.
void history(Headless& device) {
    const auto& ctx = device.context();
    auto cfg = guidedConfig();
    cfg.base.preset = Preset::Lite;
    const Extent size{64, 1080};
    const uint n = size.count();
    const float focal = 540.f / std::tan(3.14159265f / 6);
    VkQualitySession s(ctx, cfg, n, 64);
    upload(device, s, QualityModel(cfg));
    auto surface = buffer(ctx, n * sizeof(QualitySurface), true);
    auto displacement = buffer(ctx, n * sizeof(Vec3), true);
    auto hdr = buffer(ctx, n * sizeof(Pixel), true), rebuilt = buffer(ctx, n * sizeof(Pixel), true);
    auto lobes = buffer(ctx, n * sizeof(Radiance), true);
    auto picks = buffer(ctx, 64 * 4, true);
    QualityFrame frame{size, surface.slice(), {}, hdr.slice(), lobes.slice(), Resolution::Full, 0};
    frame.reconstructed = rebuilt.slice();
    Vector<QualitySurface> g(n);
    Vector<Vec3> moved(n);
    // The network reads the coat and the history does not compare it: the
    // prediction changes, and what remains of the last one shows.
    const auto render = [&](float coat) {
        for (auto& a : g)
            a.coat = coat;
        check(surface.uploadHost(g.data(), surface.size()));
        check(displacement.uploadHost(moved.data(), displacement.size()));
        s.beginFrame();
        device.submit([&](auto cmd) {
            s.recordSelect(cmd, size, surface.slice(), picks.slice(), 64, 1, true, frame.displacement);
            s.recordLighting(cmd, frame);
            ctx.barrierToHost(cmd);
        });
        return read<Pixel>(rebuilt);
    };
    // The same view in both frames, from a camera that advances by `eye`. Each
    // surface is found `shift` pixels away in the last one.
    const auto kept = [&](auto&& shift, Vec3 eye = {}) {
        for (uint i = 0; i < n; ++i) {
            const auto by = shift(i);
            g[i].motionX = by.first / size.width;
            g[i].motionY = by.second / size.height;
        }
        s.resetHistory();
        const auto last = render(0);
        for (auto& a : g)
            a.g.position = a.g.position + eye;
        const auto now = render(1);
        s.resetHistory();
        const auto fresh = render(1);
        uint seen = 0, found = 0;
        for (uint i = 0; i < n; ++i) {
            const auto by = shift(i);
            const float x = std::round(float(i % size.width) + by.first),
                        y = std::round(float(i / size.width) + by.second);
            if (g[i].g.depth <= 0 || x < 0 || y < 0 || x >= size.width || y >= size.height)
                continue;
            const uint from = uint(y) * size.width + uint(x);
            if (g[from].g.depth <= 0)
                continue;
            const Vec3 change = last[from].litHDR - fresh[i].litHDR, rest = now[i].litHDR - fresh[i].litHDR;
            ensure(dot(change, change) > 1e-8f, "The prediction did not change");
            ++seen;
            // Even a kept history weighs less when the surface moves fast.
            found += dot(rest, change) > .1f * dot(change, change);
        }
        ensure(seen > n / 100, "Nothing to compare");
        return double(found) / seen;
    };
    const auto ray = [&](uint i) {
        return Vec3{(float(i % size.width) + .5f - size.width * .5f) / focal,
                    (540.f - .5f - float(i / size.width)) / focal, 1};
    };
    for (auto& a : g) {
        a.g.roughness = .8f;
        a.kd = {.5f, .5f, .5f};
        a.f0 = {.04f, .04f, .04f};
        a.material = a.instance = 1;
    }
    double worst = 1, wrong = 0;
    const std::pair<float, float> objects[] = {{2.f, .5f}, {2.f, 3.f},   {5.f, .5f},
                                               {5.f, 1.f}, {10.f, 1.5f}, {10.f, 3.f}};
    for (auto [distance, speed] : objects) {
        const float step = speed / 60;
        for (uint i = 0; i < n; ++i) {
            g[i].g.position = ray(i) * distance;
            g[i].g.depth = distance;
            g[i].g.normal = {0, 0, -1};
            g[i].g.view = normalize(ray(i) * -1.f);
            moved[i] = {step, 0, 0};
        }
        const auto across = [&](uint) { return std::pair{-step / distance * focal, 0.f}; };
        frame.displacement = displacement.slice();
        const double with = kept(across);
        frame.displacement = {};
        const double without = kept(across);
        // Another point of the object, with no motion to tell.
        const double jump = [&] {
            for (auto& m : moved)
                m = {6 * distance / focal, 0, 0};
            frame.displacement = displacement.slice();
            return kept([](uint) { return std::pair{0.f, 0.f}; });
        }();
        std::cout << "object at " << distance << " m, " << speed << " m/s: history kept " << 100 * with
                  << " %, without its displacement " << 100 * without << " %, for another point "
                  << 100 * jump << " %" << std::endl;
        worst = std::min(worst, with);
        wrong = std::max(wrong, jump);
    }
    frame.displacement = {};
    const float height = 1.7f, forward = .08f;
    for (uint i = 0; i < n; ++i) {
        const auto r = ray(i);
        const float z = height / std::max(-r.y, 1e-6f);
        g[i].g.position = r * z;
        g[i].g.depth = z >= 15 && z <= 40 ? z : 0;
        g[i].g.normal = {0, 1, 0};
        g[i].g.view = normalize(r * -1.f);
    }
    // The camera advances over a floor that looks the same: seen from the last
    // position, each point is a little further.
    const double floor = kept(
        [&](uint i) {
            const auto r = ray(i);
            const float z = height / std::max(-r.y, 1e-6f), scale = z / (z + forward) - 1;
            return std::pair{r.x * focal * scale, -r.y * focal * scale};
        },
        {0, 0, forward});
    std::cout << "floor from 15 to 40 m, camera at 4.8 m/s: history kept " << 100 * floor << " %" << std::endl;
    ensure(worst > .95 && floor > .95, "A surface lost its history");
    ensure(wrong == 0, "History of another point");
}
// The buffers of a session follow what its frames evaluate, and what they keep
// between two frames is precise enough to settle on the prediction.
void memory(Headless& device) {
    const auto& ctx = device.context();
    auto cfg = guidedConfig();
    cfg.base.preset = Preset::Lite;
    const QualityModel model(cfg);
    const auto frame = [&](VkQualitySession& s, const QualityFrame& f) {
        s.beginFrame();
        device.submit([&](auto cmd) {
            s.recordLighting(cmd, f);
            ctx.barrierToHost(cmd);
        });
    };
    struct Outputs {
        vk::GpuBuffer surface, hdr, lobes, rebuilt;
        Outputs(const vk::VkContext& c, const Vector<QualitySurface>& g)
            : surface(buffer(c, g.size() * sizeof(QualitySurface), true)),
              hdr(buffer(c, g.size() * sizeof(Pixel), true)), lobes(buffer(c, g.size() * sizeof(Radiance), true)),
              rebuilt(buffer(c, g.size() * sizeof(Pixel), true)) {
            check(surface.uploadHost(g.data(), surface.size()));
        }
        QualityFrame at(Extent size, Resolution scale) const {
            QualityFrame f{size, surface.slice(), {}, hdr.slice(), lobes.slice(), scale, 0};
            f.reconstructed = rebuilt.slice();
            return f;
        }
    };
    for (auto [scale, most] : {std::pair{Resolution::Full, 245}, {Resolution::Half, 180}, {Resolution::Quarter, 160}}) {
        double bytes[2];
        const Extent sizes[2] = {{512, 512}, {1024, 512}};
        for (uint k = 0; k < 2; ++k) {
            const Wall wall(sizes[k]);
            VkQualitySession s(ctx, cfg, sizes[k].count(), 64);
            upload(device, s, model);
            const Outputs out(ctx, wall.surfaces);
            frame(s, out.at(sizes[k], scale));
            bytes[k] = double(s.deviceBytes());
        }
        const double each = (bytes[1] - bytes[0]) / (sizes[1].count() - sizes[0].count());
        std::cout << "memory at 1/" << uint(scale) << ": " << each << " bytes per pixel" << std::endl;
        ensure(each < most, "The session takes too much memory");
    }
    // Every pixel is of another material than its neighbours: at Half, all of them
    // need their own prediction, more than the first frame has room for.
    const Extent size{512, 256};
    const uint n = size.count();
    Wall wall(size);
    for (uint i = 0; i < n; ++i)
        wall.surfaces[i].material = i % 3 + (i / size.width) % 3 * 3;
    const Outputs out(ctx, wall.surfaces);
    VkQualitySession s(ctx, cfg, n, 64);
    upload(device, s, model);
    auto f = out.at(size, Resolution::Full);
    f.temporal = false;
    f.reconstructed = {};
    frame(s, f);
    const auto full = read<Pixel>(out.hdr);
    VkQualitySession half(ctx, cfg, n, 64);
    upload(device, half, model);
    f.scale = Resolution::Half;
    frame(half, f);
    const auto first = read<Pixel>(out.hdr);
    frame(half, f);
    const auto second = read<Pixel>(out.hdr);
    float worst = 1;
    for (uint i = 0; i < n; ++i)
        worst = std::min(worst, first[i].litHDR.y / full[i].litHDR.y);
    std::cout << "a prediction for each pixel: first frame at least " << worst << " of the light, then error "
              << rmse(second, full, false) << std::endl;
    ensure(worst > .5f && rmse(second, full, false) < 1e-5, "Pixels beyond the inference buffers");
    // The coat changes the prediction. What was kept of the former one must go.
    const Wall plain(size);
    auto coated = plain.surfaces;
    for (auto& a : coated)
        a.coat = 1;
    const Outputs before(ctx, plain.surfaces), after(ctx, coated);
    half.resetHistory();
    frame(half, before.at(size, Resolution::Half));
    for (uint k = 0; k < 200; ++k)
        frame(half, after.at(size, Resolution::Half));
    const auto settled = read<Pixel>(after.rebuilt);
    half.resetHistory();
    frame(half, after.at(size, Resolution::Half));
    const auto fresh = read<Pixel>(after.rebuilt);
    double drift = 0;
    float most = 0;
    for (uint i = 0; i < n; ++i) {
        const float d = settled[i].litHDR.y / fresh[i].litHDR.y - 1;
        drift += d / n;
        most = std::max(most, std::abs(d));
    }
    std::cout << "after 200 frames, " << 100 * drift << " % from the prediction, at most " << 100 * most << " %"
              << std::endl;
    ensure(std::abs(drift) < .001 && most < .002f, "The history does not settle");
}
// One frame with values that are not finite, in the surfaces then in the samples.
// Nothing of them may stay in the history, the examples or the weights.
void finite(Headless& device) {
    const auto& ctx = device.context();
    auto cfg = guidedConfig();
    cfg.base.preset = Preset::Lite;
    const Wall wall({64, 64});
    const uint n = wall.size.count(), points = 256;
    const float bad = std::numeric_limits<float>::quiet_NaN();
    auto surface = buffer(ctx, n * sizeof(QualitySurface), true);
    auto samples = buffer(ctx, points * sizeof(QualitySample), true);
    auto direct = buffer(ctx, points * sizeof(Vec3), true);
    auto hdr = buffer(ctx, n * sizeof(Pixel), true), rebuilt = buffer(ctx, n * sizeof(Pixel), true);
    auto lobes = buffer(ctx, n * sizeof(Radiance), true);
    QualityFrame frame{wall.size,     surface.slice(), samples.slice(), hdr.slice(),
                       lobes.slice(), Resolution::Half, 0};
    frame.reconstructed = rebuilt.slice();
    // The view slides by a third of a pixel: each pixel blends four of the last frame.
    auto clean = wall.surfaces;
    for (auto& a : clean)
        a.motionX = .33f / wall.size.width;
    auto broken = clean;
    using Field = float& (*)(QualitySurface&);
    const std::pair<const char*, Field> fields[] = {
        {"kd", [](auto& a) -> float& { return a.kd.x; }},
        {"f0", [](auto& a) -> float& { return a.f0.y; }},
        {"ior", [](auto& a) -> float& { return a.ior; }},
        {"coat", [](auto& a) -> float& { return a.coat; }},
        {"subsurface", [](auto& a) -> float& { return a.subsurface; }},
        {"metallic", [](auto& a) -> float& { return a.g.metallic; }},
        {"roughness", [](auto& a) -> float& { return a.g.roughness; }},
        {"position", [](auto& a) -> float& { return a.g.position.z; }},
        {"normal", [](auto& a) -> float& { return a.g.normal.x; }},
        {"view", [](auto& a) -> float& { return a.g.view.y; }}};
    const auto place = [](uint k) { return (8 + k / 4 * 16) * 64 + 8 + k % 4 * 16; };
    for (uint k = 0; k < std::size(fields); ++k)
        fields[k].second(broken[place(k)]) = bad;
    const auto render = [&](VkQualitySession& s, const Vector<QualitySurface>& g) {
        check(surface.uploadHost(g.data(), surface.size()));
        s.beginFrame();
        device.submit([&](auto cmd) {
            s.recordLighting(cmd, frame);
            ctx.barrierToHost(cmd);
        });
        return std::pair{read<Pixel>(hdr), read<Pixel>(rebuilt)};
    };
    VkQualitySession s(ctx, cfg, n, points * 2);
    upload(device, s, QualityModel(cfg));
    render(s, clean);
    const auto want = render(s, clean);
    const auto wrong = render(s, broken);
    ensure(!std::isfinite(wrong.first[place(0)].litHDR.x), "The broken surface was not seen");
    for (int k = 0; k < 3; ++k)
        render(s, clean);
    const auto got = render(s, clean);
    bool healed = true;
    for (uint k = 0; k < std::size(fields); ++k) {
        float worst = 0;
        for (int y = -6; y <= 6; ++y)
            for (int x = -6; x <= 6; ++x) {
                const uint i = uint(int(place(k)) + y * 64 + x);
                for (auto [a, b] : {std::pair{got.first[i], want.first[i]}, {got.second[i], want.second[i]}}) {
                    const float d = std::abs(a.litHDR.y / b.litHDR.y - 1);
                    worst = std::max(worst, std::isfinite(d) ? d : 1e9f);
                }
            }
        std::cout << fields[k].first << " not finite: four frames later, " << 100 * worst << " % off" << std::endl;
        healed &= worst < .01f;
    }
    // The same in the samples, once the session saves examples and replays them.
    uint seed = 5;
    frame.points = points;
    frame.directDiffuse = direct.slice();
    frame.cameraMoving = true;
    for (int k = 0; k < 90; ++k) {
        Vector<QualitySample> traced(points);
        Vector<Vec3> measured(points);
        for (uint i = 0; i < points; ++i) {
            traced[i] = wall.trace(uint((i + 37 * k) * 7919ull % n), 1, seed);
            measured[i] = traced[i].light.diffuse;
        }
        if (k == 30) {
            for (uint i = 0; i < std::size(fields); ++i)
                traced[i].pixel = place(i);
            for (uint i = 20; i < 60; ++i)
                (i % 3 == 0 ? traced[i].light.diffuse.x : i % 3 == 1 ? traced[i].light.specular.y : measured[i].z) = bad;
        }
        check(samples.uploadHost(traced.data(), samples.size()));
        check(direct.uploadHost(measured.data(), direct.size()));
        render(s, k == 30 ? broken : clean);
    }
    uint skipped = 0;
    for (uint j = 0; j < cfg.count(); ++j)
        skipped += take(s.network(j).readTrainState(device.host().queue(), device.host().commandPool())).skippedSteps;
    double level = 0, truth = 0;
    const auto last = read<Pixel>(rebuilt);
    for (uint i = 0; i < n; ++i) {
        level += last[i].litHDR.y;
        truth += wall.light[i];
    }
    std::cout << "after samples that are not finite: " << skipped << " training steps lost, level " << level / truth
              << std::endl;
    ensure(healed, "A value that is not finite stayed in the history");
    ensure(!skipped && std::abs(level / truth - 1) < .15, "A value that is not finite stopped the training");
}
// The lamp changes at once while the camera moves. The image must follow the
// samples of the frame, not the examples and the samples of the former light.
void lighting(Headless& device) {
    const auto& ctx = device.context();
    const auto cfg = guidedConfig();
    const Wall wall({128, 128});
    const uint n = wall.size.count(), points = 1024;
    auto surface = buffer(ctx, n * sizeof(QualitySurface), true);
    auto samples = buffer(ctx, points * sizeof(QualitySample), true);
    auto direct = buffer(ctx, points * sizeof(Vec3), true);
    auto hdr = buffer(ctx, n * sizeof(Pixel), true), rebuilt = buffer(ctx, n * sizeof(Pixel), true);
    auto lobes = buffer(ctx, n * sizeof(Radiance), true);
    check(surface.uploadHost(wall.surfaces.data(), surface.size()));
    QualityFrame frame{wall.size,
                       surface.slice(),
                       samples.slice(),
                       hdr.slice(),
                       lobes.slice(),
                       Resolution::Half,
                       points,
                       2,
                       true,
                       true};
    frame.directDiffuse = direct.slice();
    frame.reconstructed = rebuilt.slice();
    frame.correction = points;
    const QualityModel start(cfg);
    for (float power : {4.f, .25f}) {
        VkQualitySession s(ctx, cfg, n, points * 2);
        upload(device, s, start);
        uint seed = 7;
        const int warm = 60;
        for (int k = 0; k < warm + 15; ++k) {
            const float now = k < warm ? 1.f : power;
            Vector<QualitySample> traced(points);
            Vector<Vec3> measured(points);
            for (uint i = 0; i < points; ++i) {
                seed = seed * 1664525u + 1013904223u;
                traced[i] = wall.trace(i * (n / points) + (seed >> 8) % (n / points), now, seed);
                measured[i] = traced[i].light.diffuse;
            }
            check(samples.uploadHost(traced.data(), samples.size()));
            check(direct.uploadHost(measured.data(), direct.size()));
            frame.lightingChange = k == warm ? 1.f : 0.f;
            s.beginFrame();
            device.submit([&](auto cmd) {
                s.recordLighting(cmd, frame);
                ctx.barrierToHost(cmd);
            });
            const int after = k - warm + 1;
            if (after != 1 && after != 5 && after != 15)
                continue;
            std::cout << "light x" << power << " frame " << after << ":";
            for (auto* image : {&hdr, &rebuilt}) {
                const auto pixels = read<Pixel>(*image);
                double level = 0, error = 0, truth = 0;
                for (uint i = 0; i < n; ++i) {
                    level += pixels[i].litHDR.y;
                    error += std::abs(pixels[i].litHDR.y - now * wall.light[i]);
                    truth += now * wall.light[i];
                }
                std::cout << (image == &hdr ? " raw" : ", reconstructed") << " level " << level / truth
                          << " error " << error / truth;
                ensure(std::abs(level / truth - 1) < .12 && error / truth < .2,
                       "The image kept the former light");
            }
            std::cout << std::endl;
        }
    }
}
// Record and submit frames while the earlier ones still wait on the GPU: the
// images must be those of frames that complete one after the other.
Vector<Image> play(Headless& device, const Wall& wall, uint slots, bool hold) {
    const auto& ctx = device.context();
    const auto& api = ctx.table();
    const auto cfg = guidedConfig();
    const uint n = wall.size.count(), points = 256, frames = 12;
    VkQualitySession s(ctx, cfg, n, points * 2, {}, slots);
    ensure(s.frameSlots() == slots, "Frame slot count");
    upload(device, s, QualityModel(cfg));
    s.setProfiling(true);
    auto surface = buffer(ctx, n * sizeof(QualitySurface), true);
    check(surface.uploadHost(wall.surfaces.data(), surface.size()));
    struct Shot {
        vk::GpuBuffer samples, direct, hdr, lobes, rebuilt, picks;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };
    Vector<Shot> shots(frames);
    uint seed = 11;
    auto ok = [](VkResult r) { ensure(r == VK_SUCCESS, "Vulkan call failed"); };
    for (uint k = 0; k < frames; ++k) {
        auto& f = shots[k];
        const uint traced = k % 3 == 2 ? n / 8 : points;
        Vector<QualitySample> samples(traced);
        Vector<Vec3> direct(traced);
        for (uint i = 0; i < traced; ++i) {
            samples[i] = wall.trace(uint(i * 7919ull % n), k < 7 ? 1.f : 3.f, seed);
            direct[i] = samples[i].light.diffuse;
        }
        f.samples = buffer(ctx, traced * sizeof(QualitySample), true);
        f.direct = buffer(ctx, traced * sizeof(Vec3), true);
        f.hdr = buffer(ctx, n * sizeof(Pixel), true);
        f.lobes = buffer(ctx, n * sizeof(Radiance), true);
        f.rebuilt = buffer(ctx, n * sizeof(Pixel), true);
        f.picks = buffer(ctx, points * 4, true);
        check(f.samples.uploadHost(samples.data(), f.samples.size()));
        check(f.direct.uploadHost(direct.data(), f.direct.size()));
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = device.host().commandPool();
        info.commandBufferCount = 1;
        ok(api.vkAllocateCommandBuffers(ctx.device(), &info, &f.cmd));
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        ok(api.vkCreateFence(ctx.device(), &fence, nullptr, &f.fence));
    }
    auto ballast = buffer(ctx, hold ? 64u << 20 : 4u);
    uint pending = 0, most = 0;
    for (uint k = 0; k < frames; ++k) {
        auto& f = shots[k];
        const uint slot = k % slots;
        s.beginFrame(slot);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ok(api.vkBeginCommandBuffer(f.cmd, &begin));
        // The first frame of a group starts with work that outlasts the recording
        // of the others, tens of milliseconds, so that they queue behind it.
        for (uint fill = 0; hold && slot == 0 && fill < 400; ++fill) {
            api.vkCmdFillBuffer(f.cmd, ballast.handle(), 0, VK_WHOLE_SIZE, fill);
            ctx.barrierAllComputeTransfer(f.cmd);
        }
        s.recordSelect(f.cmd, wall.size, surface.slice(), f.picks.slice(), points, k, true);
        QualityFrame frame{wall.size,
                           surface.slice(),
                           f.samples.slice(),
                           f.hdr.slice(),
                           f.lobes.slice(),
                           Resolution::Half,
                           points,
                           2,
                           true,
                           k > 4};
        frame.directDiffuse = f.direct.slice();
        frame.reconstructed = f.rebuilt.slice();
        // A few samples go to cells of 8 x 8 pixels. The next frame has cells of
        // 4 x 4, whose larger buffers replace those that this one still reads.
        frame.correction = k % 3 == 0 ? 40 : uint(f.samples.size() / sizeof(QualitySample));
        frame.lightingChange = k == 7 ? 1.f : 0.f;
        s.recordLighting(f.cmd, frame);
        ctx.barrierToHost(f.cmd);
        ok(api.vkEndCommandBuffer(f.cmd));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &f.cmd;
        ok(api.vkQueueSubmit(device.host().queue(), 1, &submit, f.fence));
        ++pending;
        if (hold && slot + 1 < slots && k + 1 < frames)
            continue;
        uint unfinished = 0;
        for (uint j = k + 1 - pending; j <= k; ++j)
            unfinished += api.vkGetFenceStatus(ctx.device(), shots[j].fence) == VK_NOT_READY;
        most = std::max(most, unfinished);
        for (uint j = k + 1 - pending; j <= k; ++j)
            ok(api.vkWaitForFences(ctx.device(), 1, &shots[j].fence, VK_TRUE, 10'000'000'000ull));
        pending = 0;
    }
    ensure(!hold || most == slots, "The frames did not overlap");
    s.beginFrame(0);
    const double spent = s.timings().total();
    ensure(spent > 0 && spent < 1000, "GPU stage timings of a slot");
    std::cout << slots << " slots, " << (hold ? most : 1u) << " frames in flight, " << spent << " ms"
              << std::endl;
    Vector<Image> images;
    for (auto& f : shots) {
        images.push_back(read<Pixel>(f.hdr));
        images.push_back(read<Pixel>(f.rebuilt));
        api.vkDestroyFence(ctx.device(), f.fence, nullptr);
        api.vkFreeCommandBuffers(ctx.device(), device.host().commandPool(), 1, &f.cmd);
    }
    if (device.host().validationErrorCount())
        throw std::runtime_error(device.host().lastValidationError());
    return images;
}
void inFlight(Headless& device) {
    const Wall wall({96, 64});
    const auto serial = play(device, wall, 1, false), again = play(device, wall, 1, false);
    const auto queued = play(device, wall, 3, true);
    double noise = 0, worst = 0;
    for (size_t i = 0; i < serial.size(); ++i) {
        noise = std::max(noise, rmse(serial[i], again[i], false));
        worst = std::max(worst, rmse(serial[i], queued[i], false));
    }
    std::cout << "difference between two serial runs " << noise << ", with the queued run " << worst
              << std::endl;
    // Two runs of the same training already differ in the last bits on a GPU.
    ensure(noise < 2e-3 && worst < 2e-3, "Frames in flight changed the images");
    VkQualitySession s(device.context(), guidedConfig(), 64, 64, {}, 2);
    bool refused = false;
    try {
        s.beginFrame(2);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    ensure(refused, "Invalid frame slot accepted");
}
// Compare the synthetic fixture or a complete 96 x 96 RayXel training view.
void offline(Headless& device, const char* snapshot, const char* block, const char* boundsFile) {
    const auto& ctx = device.context();
    QualityConfig cfg;
    cfg.base.emaDecay = .985f;
    cfg.separate = cfg.guided = cfg.stableDiffuse = true;
    if (boundsFile) {
        std::ifstream bounds(boundsFile);
        auto& b = cfg.base.bounds;
        ensure(bool(bounds >> b.lo.x >> b.lo.y >> b.lo.z >> b.hi.x >> b.hi.y >> b.hi.z), "Invalid bounds");
    }
    const Extent size = boundsFile ? Extent{96, 96} : Extent{16, 8};
    const uint n = size.count();
    Vector<QualitySurface> g(n);
    Vector<QualitySample> samples(n);
    Vector<Vec3> direct(n);
    std::ifstream in(block, std::ios::binary);
    std::set<uint> pixels;
    for (uint i = 0; i < n; ++i) {
        QualitySurface surface{};
        in.read(reinterpret_cast<char*>(&surface), sizeof(surface));
        in.read(reinterpret_cast<char*>(&samples[i]), sizeof(QualitySample));
        in.read(reinterpret_cast<char*>(&direct[i]), sizeof(Vec3));
        const auto id = samples[i].pixel;
        ensure(in && id < n && pixels.insert(id).second, "Invalid Game view");
        g[id] = surface;
    }
    ensure(in.peek() == std::char_traits<char>::eof(), "Unexpected point count");
    auto surface = buffer(ctx, n * sizeof(QualitySurface), true);
    auto targets = buffer(ctx, n * sizeof(QualitySample), true);
    auto measure = buffer(ctx, n * sizeof(Vec3), true);
    auto hdr = buffer(ctx, n * sizeof(Pixel), true);
    auto r = buffer(ctx, n * sizeof(Radiance), true);
    check(surface.uploadHost(g.data(), surface.size()));
    check(targets.uploadHost(samples.data(), targets.size()));
    check(measure.uploadHost(direct.data(), measure.size()));
    QualityFrame frame{size, surface.slice(), targets.slice(), hdr.slice(), r.slice(), Resolution::Full, 0, 1,
                       false};
    frame.directDiffuse = measure.slice();
    auto hybrid = QualityModel::loadHybrid(snapshot, cfg);
    VkQualitySession session(ctx, hybrid.config(), n, n);
    auto render = [&]() {
        session.beginFrame();
        device.submit([&](auto cmd) {
            session.recordLighting(cmd, frame);
            ctx.barrierToHost(cmd);
        });
        return read<Pixel>(hdr);
    };
    auto fixed = QualityModel::load(snapshot, session.config());
    upload(device, session, fixed);
    const auto expected = fixed.infer(g);
    const auto first = render();
    ensure(rmse(first, render(), false) == 0., "Frozen inference changed");
    double peak = 0, sum = 0, scaled = 0;
    for (uint i = 0; i < n; ++i) {
        auto ref = composite(g[i], expected[i]);
        auto d = first[i].litHDR - ref;
        for (auto [err, value] : {std::pair{d.x, ref.x}, {d.y, ref.y}, {d.z, ref.z}}) {
            double e = std::abs(err);
            ensure(std::isfinite(e), "Invalid Vulkan output");
            peak = std::max(peak, e);
            sum += e;
            scaled = std::max(scaled, e / (1 + std::abs(value)));
        }
    }
    std::cout << "v5 Vulkan HDR max=" << peak << " mean=" << sum / (3 * n) << " max/(1+|ref|)=" << scaled
              << std::endl;
    ensure(scaled < .02, "Vulkan offline snapshot mismatch");
    upload(device, session, hybrid);
    ensure(rmse(first, render(), false) == 0., "Hybrid initialization changed");
    frame.points = n;
    auto changed = rmse(first, render(), false);
    ensure(std::isfinite(changed) && changed > 0, "Hybrid did not learn");
    std::cout << "Hybrid step HDR RMSE vs frozen=" << changed << std::endl;
}
int main(int argc, char** argv) try {
    ensure(argc >= 2 && argc <= 5 && argv[1][0],
           "Specify device filter [light | frames | history | memory | finite | snapshot.cyndl train.bin [bounds.txt]]");
    Headless device(argv[1]);
    std::cout << device.context().capabilities().deviceName << std::endl;
    if (argc >= 4) {
        offline(device, argv[2], argv[3], argc == 5 ? argv[4] : nullptr);
        return 0;
    }
    if (argc == 3) {
        const std::string part = argv[2];
        const std::pair<std::string_view, void (*)(Headless&)> parts[] = {
            {"light", lighting}, {"frames", inFlight}, {"history", history}, {"memory", memory}, {"finite", finite}};
        const auto* found = std::ranges::find(parts, part, [](const auto& p) { return p.first; });
        ensure(found != std::end(parts), "Unknown test");
        found->second(device);
        std::cout << "OK" << std::endl;
        return 0;
    }
    quality(device, false);
    quality(device, true);
    quality(device, true, true);
    std::cout << "OK" << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
