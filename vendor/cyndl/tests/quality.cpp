// SPDX-License-Identifier: MIT
#include <cyndl/quality.hpp>
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>
using namespace cyndl;
namespace {
#include "shared.h"
#include "quality.h"
} // namespace
void test(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
// Which surfaces the pixel nearest to their former place shows again, at 1080
// lines with a field of view of 60 degrees.
void samePlace() {
    const float focal = 540.f / std::tan(3.14159265f / 6);
    for (float distance : {2.f, 5.f, 10.f})
        for (float speed : {.5f, 1.f, 1.5f, 3.f}) {
            // An object that crosses the view. Its point is at x, was at x - step.
            const float step = speed / 60, tolerance = 2.5f * distance / 1080;
            const float pixels = std::round(step / distance * focal);
            const Vec3 seen{-pixels * distance / focal, 0, 0}, view{0, 0, -1};
            test(qSamePlace(Vec3{-step, 0, 0} - seen, view, view, tolerance), "Moved object not found again");
            test(!qSamePlace(Vec3{-step, 0, 4 * tolerance} - seen, view, view, tolerance), "Another depth accepted");
            test(!qSamePlace(Vec3{-step + 2 * tolerance, 0, 0} - seen, view, view, tolerance),
                 "Another point accepted");
        }
    // A floor 1.7 m below a camera that moves forward by 8 cm.
    for (uint row = 582; row < 646; ++row) {
        const float z = 1.7f * focal / (float(row) + .5f - 540);
        const float last = std::round(1.7f * focal / (z + .08f) - .5f) + .5f;
        const Vec3 d{0, 0, z + .08f - 1.7f * focal / last};
        test(qSamePlace(d, {0, 1, 0}, normalize({0, 1.7f, -z}), 2.5f * z / 1080), "Fixed floor not found again");
    }
}
float fromHalf(uint h) {
    return h < 0x400u ? float(h) / 16777216.f : std::bit_cast<float>((h + 0x1c000u) << 13);
}
// The history is kept on 48 bytes.
void packing() {
    for (float v = 1e-7f; v < 65504; v *= 1.0137f)
        test(std::abs(fromHalf(qHalf(v)) - v) <= std::max(v / 2048, 3e-8f), "Half float");
    test(qHalf(0) == 0 && qHalf(-1) == 0 && fromHalf(qHalf(1e9f)) == 65504 && fromHalf(qHalf(1)) == 1, "Half range");
    for (float target : {.7301f, 3.f, 1e-5f, 0.f})
        for (float start : {1.f, 0.f, 50.f}) {
            float kept = start;
            for (int k = 0; k < 2000; ++k)
                kept = fromHalf(qSettled(target + (kept - target) * .94f, kept, target));
            test(kept == fromHalf(qHalf(target)), "The blend stops before its target");
        }
    for (int i = 0; i < 4000; ++i) {
        const float z = 1 - 2 * (float(i) + .5f) / 4000, r = std::sqrt(1 - z * z), a = 2.39996323f * float(i);
        const Vec3 v{r * std::cos(a), r * std::sin(a), z}, e = qUnpackUnit(qPackUnit(v)) - v;
        test(dot(e, e) < 1e-8f && qPackUnit(v) != 0xffffffffu, "Unit vector");
    }
    for (Vec3 v : {Vec3{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}) {
        const Vec3 e = qUnpackUnit(qPackUnit(v)) - v;
        test(dot(e, e) == 0, "Axis");
    }
    test(qSurfaceIds(3, 7) != qSurfaceIds(7, 3) && qSurfaceIds(3, 65536 + 7) != qSurfaceIds(3, 7), "Surface numbers");
}
int main() try {
    samePlace();
    packing();
    {
        QualitySurface surface{};
        surface.g.depth = 1;
        surface.g.view = surface.g.normal = {0, 0, 1};
        surface.kd = {.5f, .5f, .5f};
        const Vec3 direct{2, 2, 2}, indirect{4, 4, 4};
        const IndirectGuide bright{{8, 8, 8}, 1};
        test(guidedDiffuse(surface, direct, indirect, {}).x == 3, "Missing guide");
        test(guidedDiffuse(surface, direct, indirect, bright).x == 5, "Direct counted twice");
        test(guidedDiffuse(surface, direct, indirect, {bright.incident, .5f}).x == 4, "Guide blend");
        surface.transmission = 1;
        test(guidedDiffuse(surface, direct, indirect, bright).x == 3, "Glass used diffuse guide");
        surface.transmission = 0;
        QualityConfig c;
        c.base.preset = Preset::Lite;
        c.guided = c.separate = true;
        QualityModel game(c);
        test(game.network(0).outputDim() == 6 && game.network(1).outputDim() == 6, "Guided heads");
        Vector<QualitySurface> g(64, surface);
        Vector<QualitySample> samples(64, {0, {{3, 3, 3}, {}, {}}});
        Vector<Vec3> measured(64, {1, 1, 1});
        Vector<IndirectGuide> probes(64, bright);
        bool rejected = false;
        try {
            game.train(g, samples);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        test(rejected, "Missing direct measurements accepted");
        for (int step = 0; step < 60; ++step)
            test(std::isfinite(game.train(g, samples, measured)), "Nonfinite guided loss");
        auto neural = game.infer(g);
        auto guided = game.infer(g, probes);
        test(std::abs(neural[0].diffuse.x - 3) < .6f && std::abs(guided[0].diffuse.x - 5) < .5f,
             "Direct and indirect learning");
        auto path = std::filesystem::temp_directory_path() /
                    ("cyndl-guided-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        game.save(path);
        auto restored = QualityModel::load(path, c);
        test(std::abs(restored.infer(g, probes)[0].diffuse.x - guided[0].diffuse.x) < .03f, "Guided snapshot");
        auto faster = c;
        faster.base.emaDecay = .5f;
        test(QualityModel::load(path, faster).config().base.emaDecay == .5f, "Snapshot locked the EMA decay");
        test(QualityModel::snapshotBounds(path) == c.base.bounds, "Snapshot bounds");
        auto part = path;
        part += ".part";
        test(!std::filesystem::exists(part), "Temporary snapshot left behind");
        std::string why;
        try {
            QualityModel::load(part, c);
        } catch (const std::invalid_argument& e) {
            why = e.what();
        }
        test(why == "Cannot open quality weights", "Missing snapshot reported as incompatible");
        c.guided = false;
        rejected = false;
        try {
            QualityModel::load(path, c);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        std::filesystem::remove(path);
        test(rejected, "Guided weights accepted as legacy split");
        c.guided = c.stableDiffuse = true;
        QualityModel stable(c);
        for (int step = 0; step < 32; ++step)
            stable.train(g, samples, measured);
        g[1].g.view = {.6f, 0, .8f};
        auto views = stable.infer(g);
        Vec3 drift = views[0].diffuse - views[1].diffuse;
        test(dot(drift, drift) < 1e-12f && views[0].diffuse.x > .1f, "View-dependent diffuse");
        stable.save(path);
        auto loaded = QualityModel::load(path, c);
        test(loaded.config().stableDiffuse, "Stable diffuse snapshot");
        c.stableDiffuse = false;
        rejected = false;
        try {
            QualityModel::load(path, c);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        std::filesystem::remove(path);
        test(rejected, "View-independent weights accepted as v4");
    }
    {
        // A dark view. The first prediction is far too bright and the optimizer
        // overshoots below the target. With the Softplus gradient the output
        // stayed at zero. It must come back.
        QualitySurface surface{};
        surface.g.depth = 1;
        surface.g.view = surface.g.normal = {0, 0, 1};
        surface.kd = {.5f, .5f, .5f};
        QualityConfig c;
        c.guided = c.separate = c.stableDiffuse = true;
        QualityModel dark(c);
        Vector<QualitySurface> g(256, surface);
        for (uint i = 0; i < g.size(); ++i)
            g[i].g.position = {float(i % 16) / 8 - 1, float(i / 16) / 8 - 1, 0};
        Vector<QualitySample> samples(g.size());
        for (uint i = 0; i < g.size(); ++i)
            samples[i] = {i, {{.01f, .01f, .01f}, {}, {}}};
        Vector<Vec3> measured(g.size(), {});
        for (int step = 0; step < 240; ++step)
            dark.train(g, samples, measured);
        test(std::abs(dark.infer(g)[100].diffuse.x - .01f) < .002f, "Dark view went black");
    }
    QualitySurface s{};
    s.g.depth = 1;
    s.g.view = s.g.normal = {0, 0, 1};
    s.g.emissive = {.2f, .4f, .7f};
    s.kd = {0, .0001f, .5f};
    s.kt = {.94f, 0, .8f};
    s.f0 = {.04f, .04f, .04f};
    s.ior = 1.52f;
    s.transmission = 1;
    s.coat = .6f;
    s.subsurface = .4f;
    Radiance original{{20, 30, 40}, {200, 400, 900}, {300, .8f, 1}};
    for (bool logHDR : {false, true}) {
        auto y = encodeTarget(s, original, logHDR);
        auto e = composite(s, decodeTarget(s, y, logHDR)) - composite(s, original);
        test(dot(e, e) < 1e-5f, "HDR energy lost");
    }
    for (uint seed : {17u, 42u, 97u})
        for (bool separate : {false, true}) {
            QualityConfig c;
            c.seed = seed;
            c.separate = separate;
            c.base.preset = Preset::Lite;
            auto p = packQuality(c, s);
            test(p[11] == .76f && p[12] == 1 && p[13] == .6f && p[14] == .4f, "Material inputs");
            Vector<QualitySurface> g(64, s);
            Vector<QualitySample> samples;
            for (uint i = 0; i < 64; i++) {
                g[i].g.position.x = float(i) / 32 - 1;
                g[i].kt = {1, 1, 1};
                g[i].kd = {};
                samples.push_back({i, {{}, {.02f, .02f, .02f}, {.4f, .2f, .1f}}});
            }
            QualityModel model(c);
            auto error = [&](const QualityModel& m) {
                auto img = m.infer(g);
                double sum = 0;
                for (uint i = 0; i < 64; i++) {
                    auto e = composite(g[i], img[i]) - composite(g[i], samples[i].light);
                    sum += dot(e, e);
                }
                return sum;
            };
            auto before = error(model);
            for (int i = 0; i < 60; ++i)
                test(std::isfinite(model.train(g, samples)), "Loss");
            auto after = error(model);
            test(after < before, "Glass convergence");
            const auto path =
                std::filesystem::temp_directory_path() /
                ("cyndl-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                 ".cyndl");
            model.save(path);
            auto frozen = QualityModel::load(path, c);
            test(frozen.frozen() && std::abs(error(frozen) - after) < .01, "v3 roundtrip");
            bool rejected = false;
            try {
                frozen.train(g, samples);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            test(rejected, "Snapshot unexpectedly trainable");
            rejected = false;
            try {
                c.logHDR = false;
                QualityModel::load(path, c);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            test(rejected, "Wrong HDR transfer accepted");
            c.logHDR = true;
            {
                std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
                f.seekg(-6, std::ios::end);
                int b = f.get();
                f.seekp(-6, std::ios::end);
                f.put(char(b ^ 1));
                test(bool(f), "Corruption fixture");
            }
            rejected = false;
            try {
                QualityModel::load(path, c);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            test(rejected, "Bad CRC accepted");
            std::filesystem::remove(path);
            std::cout << "seed=" << seed << " two networks=" << separate << " SSE " << before << " -> "
                      << after << std::endl;
        }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
