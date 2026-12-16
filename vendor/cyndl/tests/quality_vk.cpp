// SPDX-License-Identifier: MIT
#include "../tools/lab.hpp"
#include <cyndl/quality_vk.hpp>
#include <set>
using namespace lab;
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
    s.beginFrame();
    for (uint j = 0; j < cfg.count(); j++) {
        auto staging = buffer(ctx, s.network(j).uploadStagingBytes(), true);
        void* data = nullptr;
        ensure(ctx.table().vkMapMemory(ctx.device(), staging.memory(), 0, VK_WHOLE_SIZE, 0, &data) ==
                   VK_SUCCESS,
               "Map failed");
        device.submit([&](auto cmd) { s.recordUpload(cmd, cpu, j, {staging.slice(), data}); });
        ctx.table().vkUnmapMemory(ctx.device(), staging.memory());
    }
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
    s.resetHistory();
    verifyBatch(batch);
    std::cout << "camera replay: " << batch << " -> " << (batch + batch / 2) << " -> " << batch << std::endl;
}
int main(int argc, char** argv) try {
    ensure(argc == 2 && argv[1][0], "Specify a Vulkan device name filter");
    Headless device(argv[1]);
    std::cout << device.context().capabilities().deviceName << std::endl;
    quality(device, false);
    quality(device, true);
    quality(device, true, true);
    std::cout << "OK" << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
