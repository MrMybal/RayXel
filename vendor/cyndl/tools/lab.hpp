// SPDX-License-Identifier: MIT
#pragma once
#include <cyndl/headless.hpp>
#include <cyndl/scene.hpp>
#include <cyndl/bake.hpp>
#include "../src/checked.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>

namespace lab {
using namespace cyndl;
using namespace cyndl::detail;
using Image = Vector<Pixel>;
inline void ensure(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline float mapped(float f) {
    return std::sqrt(std::max(f, 0.f) / (1.f + std::max(f, 0.f)));
}
inline Vec3 tone(Vec3 v) {
    ensure(std::isfinite(dot(v, v)), "NaN or Inf");
    return {mapped(v.x), mapped(v.y), mapped(v.z)};
}
inline double rmse(const Image& a, const Image& b, bool tonemap = true) {
    ensure(a.size() == b.size() && !a.empty(), "Mismatched images");
    double total = 0;
    for (size_t i = 0; i < a.size(); i++) {
        auto x = a[i].litHDR, y = b[i].litHDR;
        Vec3 d = tonemap ? tone(x) - tone(y) : x - y;
        total += dot(d, d);
    }
    return std::sqrt(total / (3 * a.size()));
}
inline void dump(std::filesystem::path dir, std::string name, Extent e, const Image& image) {
    if (dir.empty())
        return;
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / (name + ".ppm"), std::ios::binary);
    out << "P6\n" << e.width << ' ' << e.height << "\n255\n";
    for (auto p : image) {
        auto c = tone(p.litHDR);
        for (float f : {c.x, c.y, c.z})
            out.put(char(std::lround(255 * f)));
    }
    out.close();
    ensure(bool(out), "Cannot write image");
}
template <class T> Vector<T> read(const vk::GpuBuffer& b) {
    Vector<T> result(b.size() / sizeof(T));
    check(b.downloadHost(result.data(), b.size()));
    return result;
}
struct Lab {
    Headless& device;
    const vk::VkContext& ctx;
    Extent size;
    uint n, batch;
    vk::GpuBuffer g, out, split, samples;
    Lab(Headless& d, Extent e)
        : device(d), ctx(d.context()), size(e), n(e.count()), batch((n * 15u + 500) / 1000),
          g(buffer(ctx, n * sizeof(GBuffer), true)), out(buffer(ctx, n * sizeof(Pixel), true)),
          split(buffer(ctx, n * sizeof(Lobes), true)), samples(buffer(ctx, batch * sizeof(Sample))) {}
    VkOptions options(Config cfg) const {
        VkOptions v;
        v.config = cfg;
        v.maxInferBatchSize = n;
        v.maxTrainBatchSize = batch;
        v.validationScene = true;
        return v;
    }
    void prepare(VkNdlSession& s, const CpuNdlSession& model) {
        device.upload(s, model);
        device.submit([&](auto cmd) {
            s.recordGBuffer(cmd, size, g.slice());
            ctx.barrierToHost(cmd);
        });
    }
    Image reference(VkNdlSession& s, LightCond light) {
        s.beginFrame(0);
        device.submit([&](auto cmd) {
            s.recordReference(cmd, size, g.slice(), out.slice(), light);
            ctx.barrierToHost(cmd);
        });
        return read<Pixel>(out);
    }
    Image render(VkNdlSession& s, LightCond light, Resolution res = Resolution::Full,
                 InferPath path = InferPath::Batch) {
        s.beginFrame(0);
        device.submit([&](auto cmd) {
            VkRender r{size, g.slice(), out.slice(), light, res, split.slice()};
            r.path = path;
            s.recordRenderLighting(cmd, r);
            ctx.barrierToHost(cmd);
        });
        return read<Pixel>(out);
    }
    Image advance(VkNdlSession& s, LightCond light, uint frame) {
        s.beginFrame(0);
        device.submit([&](auto cmd) {
            s.recordTrace(cmd, size, g.slice(), samples.slice(), {light, batch, frame});
            s.recordTrain(cmd, samples.slice(), batch, 2);
            s.recordRenderLighting(cmd,
                                   {size, g.slice(), out.slice(), light, Resolution::Full, split.slice()});
            ctx.barrierToHost(cmd);
        });
        return read<Pixel>(out);
    }
};
// Contrast across adjacent floor texels, away from geometry silhouettes.
inline double checker(const Image& img, const Vector<GBuffer>& g, Extent size) {
    double sum = 0;
    uint pairs = 0;
    for (uint i = 1; i < size.count(); i++) {
        if (i % size.width && g[i].normal.y > .99f && g[i - 1].normal.y > .99f &&
            std::abs(g[i].albedo.x - g[i - 1].albedo.x) > .7f) {
            sum += std::abs(tone(img[i].litHDR).y - tone(img[i - 1].litHDR).y);
            pairs++;
        }
    }
    ensure(pairs > 0, "No checkerboard");
    return sum / pairs;
}
struct LiveStats {
    double first = 0, stable = 0, jump = 0, finalError = 0, flicker = 0;
};
inline LiveStats live(Lab& lab, bool ema, const std::filesystem::path& dir = {}) {
    Config cfg{Preset::Balanced};
    cfg.ema = ema;
    VkNdlSession s(lab.ctx, lab.options(cfg));
    lab.prepare(s, CpuNdlSession(cfg));
    auto g = read<GBuffer>(lab.g);
    auto noon = scene::lighting(.5f), evening = scene::lighting(.695f, 1.f);
    auto gt = lab.reference(s, noon), changed = lab.reference(s, evening);
    Image albedo;
    for (auto p : g)
        albedo.push_back({p.albedo});
    dump(dir, "gbuffer_albedo", lab.size, albedo);
    dump(dir, "gt_pt_noon", lab.size, gt);
    dump(dir, "gt_pt_dynamic", lab.size, changed);
    Image prev;
    LiveStats stats;
    std::cout << "online EMA=" << ema << " paths=" << lab.batch << "/" << lab.n
              << " 8 bounces, reference 256 spp\n";
    for (uint i = 1; i <= 45; i++) {
        auto img = lab.advance(s, i <= 30 ? noon : evening, i);
        double error = rmse(img, i <= 30 ? gt : changed);
        if (i == 1 || i == 5 || i == 15 || i == 30 || i == 31 || i == 35 || i == 45)
            std::cout << "frame " << i << " RMSE " << error << std::endl;
        if (i == 1)
            stats.first = error;
        if (i > 20 && i <= 30)
            stats.flicker += rmse(img, prev) / 10;
        if (i == 30) {
            stats.stable = error;
            dump(dir, "cyndl_online_f30_full", lab.size, img);
            auto b = read<Lobes>(lab.split);
            Image pair;
            for (uint j = 0; j < lab.n; j++) {
                if (j % lab.size.width == 0)
                    for (uint x = 0; x < lab.size.width; x++)
                        pair.push_back({b[j + x].diffuseIncident});
                pair.push_back({b[j].specularRadiance});
            }
            dump(dir, "diffuse_vs_specular_split", {lab.size.width * 2, lab.size.height}, pair);
            auto q = lab.render(s, noon, Resolution::Quarter);
            dump(dir, "cyndl_online_f30_quarter", lab.size, q);
            double a = checker(img, g, lab.size), c = checker(q, g, lab.size);
            std::cout << "checker full=" << a << " quarter=" << c << " quarter RMSE=" << rmse(q, gt)
                      << std::endl;
            ensure(c > .7 * a && a > .03, "Checker contrast lost");
        }
        if (i == 31)
            stats.jump = error;
        if (i == 45) {
            stats.finalError = error;
            dump(dir, "cyndl_online_dynamic_f45", lab.size, img);
        }
        prev = std::move(img);
    }
    std::cout << "temporal RMS (frames 21-30) " << stats.flicker << std::endl;
    return stats;
}
inline void conditioned(Lab& lab, const std::filesystem::path& file, const std::filesystem::path& dir = {}) {
    auto model = CpuNdlSession::load(file);
    auto v = lab.options(model.config());
    v.training = false;
    VkNdlSession s(lab.ctx, v);
    lab.prepare(s, model);
    ensure(s.network().weightsFrozen(), "Expected frozen weights");
    const auto surfaces = read<GBuffer>(lab.g);
    Image prev, prevGT;
    double sum = 0, wrong = 0;
    std::array<double, 3> agreement{};
    for (auto [time, lamp, name] :
         {std::tuple{.34375f, 0.f, "sunrise"}, std::tuple{.46875f, 0.f, "day"},
          std::tuple{.65625f, 0.f, "sunset"}, std::tuple{.65625f, 1.f, "lamp_on"}}) {
        auto light = scene::lighting(time, lamp);
        auto img = lab.render(s, light); // no tracing on this submission
        auto gt = lab.reference(s, light);
        auto error = rmse(img, gt);
        std::cout << name << " 0-RT RMSE=" << error;
        ensure(error < .15, "Baked image differs too much from the 256 spp reference");
        if (!prev.empty()) {
            double delta = rmse(prev, img);
            std::cout << " predicted change=" << delta << " reference change=" << rmse(prevGT, gt);
            ensure(delta > .005, "Condition ignored");
            sum += error;
            wrong += rmse(prev, gt);
            // Compare the direction of changes at the metal, on back-facing
            // diffuse surfaces (indirect only with the lamp off), and elsewhere.
            if (!lamp) {
                for (uint i = 0; i < lab.n; ++i) {
                    const auto& g = surfaces[i];
                    if (g.depth <= 0)
                        continue;
                    uint region = g.metallic > .5f ? 0 : dot(g.normal, light.sunDir) <= 0 ? 1 : 2;
                    auto deltaGT = tone(gt[i].litHDR) - tone(prevGT[i].litHDR);
                    auto deltaNDL = tone(img[i].litHDR) - tone(prev[i].litHDR);
                    agreement[region] += dot(deltaGT, deltaNDL);
                }
            }
        }
        std::cout << std::endl;
        dump(dir, std::string("cyndl_baked_") + name + "_0rt", lab.size, img);
        dump(dir, std::string("gt_pt_") + name, lab.size, gt);
        prev = std::move(img);
        prevGT = std::move(gt);
    }
    ensure(sum < wrong, "Lighting transitions do not improve error");
    for (double score : agreement)
        ensure(score > 0, "Inconsistent metal, GI or directional lighting transition");
}
inline void bakeScene(Headless& d, Extent size, uint steps, const std::filesystem::path& file) {
    BakeOptions opt;
    opt.backend = Backend::Gpu;
    opt.device = d.context().capabilities().deviceName;
    opt.steps = steps;
    opt.size = size;
    opt.batch = 4096;
    opt.spp = 2;
    auto b = d.bakeScene(opt);
    b.model.save(file);
    auto bytes = std::filesystem::file_size(file);
    std::cout << "bake " << b.device << " steps=" << steps << " loss=" << b.lastLoss << " bytes=" << bytes
              << std::endl;
    ensure(bytes < 4000000, "Oversized bake");
}
} // namespace lab
