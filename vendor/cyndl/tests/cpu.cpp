// SPDX-License-Identifier: MIT
#include <cyndl/bake.hpp>
#include <cyndl/scene.hpp>
#include <iostream>
#include <fstream>
#include <limits>
using namespace cyndl;
void check(bool v, const char* why) {
    if (!v)
        throw std::runtime_error(why);
}
float mse(const Frame& f, const Vector<Pixel>& ref) {
    double sum = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        Vec3 e = f.pixels[i].litHDR - ref[i].litHDR;
        check(std::isfinite(dot(e, e)), "nonfinite radiance");
        sum += dot(e, e);
    }
    return float(sum / (3 * ref.size()));
}
int main() try {
    Config cfg;
    GBuffer mirror;
    mirror.normal = {0, 1, 0};
    mirror.view = {.6f, .8f, 0};
    const auto v = pack(cfg, mirror, {});
    cfg.direction = DirectionEncoding::Reflection;
    auto r = pack(cfg, mirror, {});
    check(v[3] == .6f && r[3] == -.6f && r[4] == .8f && r[5] == 0, "direction convention");
    r[3] = v[3];
    check(v == r, "only direction may change");
    for (Mode mode : {Mode::OnlineLive, Mode::BakedConditioned}) {
        cfg.mode = mode;
        CpuNdlSession modelR(cfg);
        check(modelR.network().inputDim() == (mode == Mode::OnlineLive ? 11 : 19), "dimensions");
        modelR.save("reflection.cyndl");
        auto restored = CpuNdlSession::load("reflection.cyndl", cfg);
        check(restored.config() == cfg && restored.weightsFrozen(), "v2 round trip");
        Config expected = cfg;
        expected.direction = DirectionEncoding::View;
        bool mismatch = false;
        try {
            CpuNdlSession::load("reflection.cyndl", expected);
        } catch (const std::invalid_argument&) {
            mismatch = true;
        }
        check(mismatch, "incompatible direction");
        // Change just the direction tag and repair the CRC so the header
        // validation, not a damaged checksum, must reject the file.
        std::ifstream input("reflection.cyndl", std::ios::binary | std::ios::ate);
        Vector<uint8_t> bytes(static_cast<size_t>(input.tellg()));
        input.seekg(0);
        input.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
        input.close();
        check(bytes.size() >= 64 && bytes[4] == 2 && bytes[56] == 1, "v2 tag layout");
        bytes[56] = 2;
        uint crc = cynnl::crc32({bytes.data(), bytes.size() - 4});
        for (uint i = 0; i < 4; i++)
            bytes[bytes.size() - 4 + i] = uint8_t(crc >> (8 * i));
        std::ofstream output("reflection.cyndl", std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        output.close();
        bool unknown = false;
        try {
            CpuNdlSession::load("reflection.cyndl");
        } catch (const std::runtime_error&) {
            unknown = true;
        }
        check(unknown, "unknown direction with valid CRC");
    }
    std::filesystem::remove("reflection.cyndl");
    for (float roughness : {.02f, .08f, .2f, .5f}) {
        scene::ReflectionView view{roughness, .6f, 123};
        auto a = scene::gbuffer({48, 48}, view);
        view.cameraX = -.6f;
        auto b = scene::gbuffer({48, 48}, view);
        bool panel = false, sphere = false;
        for (const auto& hit : a)
            if (hit.metallic > 0) {
                check(hit.roughness == roughness, "roughness sweep");
                panel |= hit.position.x < 0 && hit.normal.z == 1.f;
                sphere |= hit.position.x > 0;
            }
        check(panel && sphere && a[0].view != b[0].view, "reflection scene and camera");
        auto target = scene::traceReflection(b[1200], scene::lighting(0, 1), 1200, 2, 6, view);
        check(std::isfinite(target.specularRadiance.x), "reflection trace");
    }
    GBuffer p{{}, 1, {0, 1, 0}, .06f, {0, 1, 0}, 0, {.5f, .2f, .3f}, {.1f, 0, 0}};
    Lobes l{{2, 1, 1}, {5, 1, 1}};
    check(std::abs(compose(p, l).litHDR.x - 1.3f) < 1e-6f, "composition");
    p.metallic = 1;
    check(std::abs(compose(p, l, .08f).litHDR.x - 2.6f) < 1e-6f && compose(p, l, .08f).mirror == 1, "metal");
    p.view = {1, 0, 0};
    check(fresnel(p).z == 1, "grazing");
    const SunMask mask{{{1, 1, 1}, {2, 1, 1}}, 0};
    auto masked = reconstruct({1, 1}, {&p, 1}, {&l, 1}, {Resolution::Full, true, .08f, {&mask, 1}});
    check(masked.split[0].diffuseIncident.x == 1 && masked.split[0].specularRadiance.x == 3 &&
              masked.pixels[0].mirror == 1,
          "solar visibility and mirror classification");
    Config exterior;
    exterior.contract = true;
    auto outside = p;
    outside.position = {100, 100, 100};
    auto pos = pack(exterior, outside, {});
    check(pos[0] > .5f && pos[0] < 1.f, "outdoor contraction");
    Vector<GBuffer> edge(7, p);
    edge[6].roughness = 1;
    Vector<Lobes> low{l, {}};
    auto filt = reconstruct({7, 1}, edge, low, {Resolution::Quarter, true});
    check(filt.split[4].specularRadiance.x > 4.9f && std::abs(filt.split[4].diffuseIncident.x - 1) < 1e-6f,
          "dual bilateral");
    edge[6].depth = 8;
    auto depthEdge = reconstruct({7, 1}, edge, low, {Resolution::Quarter, true});
    check(depthEdge.split[4].diffuseIncident.x > 1.99f, "depth discontinuity");
    edge[6].depth = 1;
    edge[6].normal = {1, 0, 0};
    auto normalEdge = reconstruct({7, 1}, edge, low, {Resolution::Quarter, true});
    check(normalEdge.split[4].diffuseIncident.x > 1.97f, "normal discontinuity");
    // An object thinner than the gap between the low-resolution points, in front of
    // the sky: its pixels may find no surface among their four points.
    {
        const Extent view{64, 48};
        const CpuNdlSession session({Preset::Lite});
        const GBuffer pole{{}, 5, {0, 0, 1}, .5f, {0, 0, 1}, 0, {.5f, .5f, .5f}};
        for (auto r : {Resolution::Half, Resolution::Quarter})
            for (uint width : {1u, 2u, 3u}) {
                uint pixels = 0, dark = 0;
                for (uint first = 8; first < 16; ++first) {
                    Vector<GBuffer> sky(view.count());
                    for (uint i = 0; i < view.count(); ++i)
                        if (i % view.width - first < width)
                            sky[i] = pole;
                    const auto full = session.renderLighting(view, sky, {}, {});
                    const auto low = session.renderLighting(view, sky, {}, {r});
                    for (uint i = 0; i < view.count(); ++i)
                        if (sky[i].depth > 0) {
                            ++pixels;
                            dark += low.pixels[i].litHDR.x < .5f * full.pixels[i].litHDR.x;
                        }
                }
                std::cout << "pole of " << width << " px at 1/" << uint(r) << ": " << 100 * dark / pixels
                          << " % dark" << std::endl;
                check(!dark, "thin object against the sky");
            }
    }
    p.depth = 0;
    check(compose(p, l).litHDR == p.emissive, "background");
    for (auto preset : {Preset::Lite, Preset::Balanced, Preset::Ultra}) {
        CpuNdlSession s({preset});
        check(s.network().encodedDim() % 16 == 0 && s.network().outputDim() == 6, "layout");
    }
    Extent size{48, 27};
    auto g = scene::gbuffer(size);
    auto reference = [&](LightCond light) {
        Vector<Pixel> ref;
        for (uint i = 0; i < size.count(); ++i)
            ref.push_back(compose(g[i], scene::trace(g[i], light, i, 64, 6)));
        return ref;
    };
    auto noon = scene::lighting(.5f);
    auto ref = reference(noon);
    CpuNdlSession live({Preset::Lite});
    Sample nonFinite{};
    nonFinite.target.diffuseIncident.x = std::numeric_limits<float>::infinity();
    bool invalid = false;
    try {
        live.train({&nonFinite, 1});
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    check(invalid, "nonfinite target accepted");
    float first = mse(live.renderLighting(size, g, noon), ref);
    for (uint i = 0; i < 90; ++i)
        check(std::isfinite(live.train(scene::samples(g, noon, 384, i, 2, 6))), "loss");
    float last = mse(live.renderLighting(size, g, noon), ref);
    std::cout << "online MSE " << first << " -> " << last << std::endl;
    check(last < first * .8f, "online convergence");
    BakeOptions o;
    o.config.preset = Preset::Lite;
    o.backend = Backend::Cpu;
    o.size = size;
    o.batch = 512;
    o.steps = 220;
    auto model = bake(o).model;
    auto unseen = scene::lighting(.46875f, 1);
    auto gt = reference(unseen);
    auto predicted = model.renderLighting(size, g, unseen);
    float err = mse(predicted, gt);
    float init = mse(CpuNdlSession(o.config).renderLighting(size, g, unseen), gt);
    float wrong = mse(model.renderLighting(size, g, scene::lighting(.03125f)), gt);
    std::cout << "held-out MSE " << init << " -> " << err << " wrong light " << wrong << std::endl;
    check(err < init && err < wrong, "conditioned interpolation");
    model.save("roundtrip.cyndl");
    {
        std::ifstream old("roundtrip.cyndl", std::ios::binary);
        old.seekg(4);
        check(old.get() == 1, "v1 writer");
    }
    auto loaded = CpuNdlSession::load("roundtrip.cyndl");
    check(loaded.config().direction == DirectionEncoding::View, "v1 direction");
    check(loaded.weightsFrozen() && mse(loaded.renderLighting(size, g, unseen), predicted.pixels) < .00001f,
          "round trip");
    for (auto r : {Resolution::Half, Resolution::Quarter})
        mse(loaded.renderLighting(size, g, unseen, {r, true}), gt);
    bool rejected = false;
    try {
        loaded.train(scene::samples(g, noon, 2, 0));
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected, "frozen model");
    std::fstream stream("roundtrip.cyndl", std::ios::in | std::ios::out | std::ios::binary);
    stream.seekg(60);
    int old = stream.get();
    stream.seekp(60);
    stream.put(char(old ^ 1));
    stream.close();
    rejected = false;
    try {
        CpuNdlSession::load("roundtrip.cyndl");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "CRC");
    std::filesystem::resize_file("roundtrip.cyndl", 32);
    rejected = false;
    try {
        CpuNdlSession::load("roundtrip.cyndl");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "truncated header");
    std::filesystem::remove("roundtrip.cyndl");
    // A folder has the name of the snapshot, so the rename fails. The save must say so, although
    // the removal of the partial file that follows succeeds.
    std::filesystem::create_directories("occupied.cyndl/kept");
    rejected = false;
    try {
        loaded.save("occupied.cyndl");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "failed save reported");
    check(!std::filesystem::exists("occupied.cyndl.part"), "partial file removed");
    check(std::filesystem::is_directory("occupied.cyndl/kept"), "existing target intact");
    std::filesystem::remove_all("occupied.cyndl");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
