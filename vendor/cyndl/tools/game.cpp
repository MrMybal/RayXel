// SPDX-License-Identifier: MIT
#include <cyndl/game_points.hpp>
#include <bit>
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
using namespace cyndl;
namespace fs = std::filesystem;
#include "shared.h"
#include "quality.h"
constexpr char magic[8] = "CYGBv1";

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
QualityConfig config(Bounds bounds = {}) {
    QualityConfig cfg;
    cfg.base.bounds = bounds;
    cfg.base.emaDecay = .985f;
    cfg.guided = cfg.stableDiffuse = cfg.separate = true;
    return cfg;
}
template <class T> void write(std::ostream& out, const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
    require(bool(out), "Write failed");
}
void saveSeed(const fs::path& path, const QualityModel& model) {
    std::ofstream out(path, std::ios::binary);
    write(out, magic);
    write(out, model.config().base.bounds);
    for (uint j = 0; j < 2; ++j) {
        const auto& net = model.network(j);
        for (auto v : {std::span(net.encMasterParams()), std::span(net.mlpMasterParams())})
            out.write(reinterpret_cast<const char*>(v.data()), v.size_bytes());
    }
    out.close();
    require(bool(out), "Cannot write seed");
}
QualityModel readWeights(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    char tag[8];
    Bounds bounds;
    in.read(tag, sizeof(tag));
    in.read(reinterpret_cast<char*>(&bounds), sizeof(bounds));
    require(in && !std::memcmp(magic, tag, 8), "Expected CYGBv1 weights");
    QualityModel model(config(bounds));
    for (uint j = 0; j < 2; ++j) {
        auto& net = model.network(j);
        for (auto v : {std::span(net.encMasterParams()), std::span(net.mlpMasterParams())}) {
            in.read(reinterpret_cast<char*>(v.data()), v.size_bytes());
            require(in && std::all_of(v.begin(), v.end(),
                                      [](float f) { return std::isfinite(f) && std::abs(f) <= 65504.f; }),
                    "Truncated or invalid weights");
        }
        net.encEmaParams() = net.encMasterParams();
        net.mlpEmaParams() = net.mlpMasterParams();
        net.syncDerivedWeights();
    }
    require(in.peek() == EOF, "Unexpected parameter count");
    return model;
}
GamePoint makePoint(uint i) {
    GamePoint p{};
    auto& a = p.surface;
    auto& g = a.g;
    const auto kind = i % 8;
    g.position = {float(i % 16) * .4f - 3, float((i / 16) % 8) * .5f, float(i % 11) * .7f - 3};
    g.depth = kind == 7 ? 0.f : 5.f - g.position.z;
    g.normal = normalize({.08f * float(kind), .03f * float(i % 5), 1.f});
    g.view = normalize(Vec3{0, 2, 5} - g.position);
    g.roughness = float(i % 13) / 12;
    g.metallic = kind == 1;
    g.albedo = {.65f, .4f, .3f};
    g.emissive = kind == 7 ? rgb(11) : Vec3{};
    a.kd = kind == 1 || kind == 2 ? Vec3{} : g.albedo;
    if (kind == 5)
        a.kd = {0, .0001f, .3f};
    a.f0 = kind == 1 ? g.albedo : rgb(.04f);
    a.transmission = kind == 2;
    a.ior = kind == 2 ? 1.52f : 1.45f;
    a.kt = kind == 2 ? Vec3{.95f, .9f, .85f} : Vec3{};
    a.coat = kind == 6 ? .6f : 0;
    a.subsurface = kind == 6 ? .25f : 0;
    a.material = kind;
    a.instance = 100 + i / 8;
    a.motionX = .002f * float(i % 3);
    a.motionY = -.002f;
    p.sample.pixel = (i * 37) % 128;
    if (g.depth > 0) {
        p.direct = a.kd * (kind == 3 ? 0.f : kind == 4 ? 18.f : 1.4f);
        auto& l = p.sample.light;
        l.diffuse = p.direct + a.kd * .25f;
        if (kind == 5)
            l.diffuse.x = .012f;
        l.specular = a.f0 * (kind == 4 ? 128.f : .2f + g.roughness);
        l.transmitted = a.kt * 3.5f;
    }
    return p;
}
void fixture(const fs::path& dir) {
    fs::create_directories(dir);
    auto cfg = config();
    QualityModel model(cfg);
    saveSeed(dir / "seed.bin", model);
    std::ofstream points(dir / "train.bin", std::ios::binary), truth(dir / "reference.bin", std::ios::binary);
    std::ofstream manifest(dir / "manifest.json");
    manifest << R"({
  "format":"CyNDL-Game-1", "scene":"synthetic-v1", "bounds":[-3,0,-3,3,4,4],
  "position":"world", "motion":"prevUV-curUV", "primaryEmission":false,
  "sun":[0,0,1,1,1,1], "views":[
    {"id":"fixture","trajectory":"synthetic","split":"train","size":[16,8],"spp":1,
     "camera":[0,2,5,0,0,-1,0,1,0,60],"blocks":["train.bin"]}
  ]
})";
    Vector<QualitySurface> image(128);
    Vector<QualitySample> samples;
    Vector<Vec3> direct;
    for (uint i = 0; i < 128; i++) {
        const auto p = makePoint(i);
        image[p.sample.pixel] = p.surface;
        samples.push_back(p.sample);
        direct.push_back(p.direct);
        auto& s = p.surface;
        auto& l = p.sample.light;
        auto x = packQuality(cfg, s);
        write(truth, x);
        auto labels = qLabels(s, l, true);
        auto indirect = s.g.depth > 0 ? qSeparateDiffuse(s, l.diffuse, p.direct, true, labels) : rgb(-1);
        write(truth, labels.diffuse);
        write(truth, indirect);
        write(truth, labels.specular);
        write(truth, labels.transmitted);
        for (uint j = 0; j < 2; ++j) {
            auto& net = model.network(j);
            std::array<float, 48> encoded;
            std::array<float, 6> raw;
            require(net.encoding().outputDim() == 48, "Encoding layout changed");
            net.encoding().forward(x, net.encMasterParams(), encoded, 1);
            net.infer(x, raw, 1);
            write(truth, encoded);
            write(truth, raw);
            auto t = std::bit_cast<std::array<float, 6>>(j ? std::array{labels.specular, labels.transmitted}
                                                           : std::array{labels.diffuse, indirect});
            for (uint k = 0; k < 6; k++)
                // The PyTorch trainer keeps the plain gradient, and this is its reference.
                write(truth, qGradient(raw[k], t[k], true, false));
        }
        write(truth, model.infer({&s, 1})[0]);
    }
    writeGameBlock(points, image, samples, direct);
    manifest.close();
    points.close();
    truth.close();
    require(manifest && points && truth, "Failed to write fixture");
    std::cout << "128 Game Balanced reference points\n";
}
void convert(const fs::path& weights, const fs::path& dest, const fs::path& block) {
    auto model = readWeights(weights);
    auto cfg = model.config();
    std::ifstream in(block, std::ios::binary | std::ios::ate);
    const auto bytes = std::streamoff(in.tellg());
    require(bytes > 0 && bytes % sizeof(GamePoint) == 0 && bytes <= 65536 * sizeof(GamePoint),
            "Invalid sample block");
    Vector<GamePoint> points(bytes / sizeof(GamePoint));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(points.data()), bytes);
    require(bool(in), "Missing sample data");
    Vector<QualitySurface> g;
    for (const auto& p : points)
        g.push_back(p.surface);
    model.save(dest);
    auto fixed = QualityModel::load(dest, cfg);
    auto before = model.infer(g), after = fixed.infer(g);
    auto predictions = dest;
    predictions += ".pred";
    std::ofstream out(predictions, std::ios::binary);
    double total = 0, peak = 0, scaled = 0;
    for (size_t i = 0; i < g.size(); i++) {
        write(out, after[i]);
        auto a = std::bit_cast<std::array<float, 9>>(before[i]);
        auto b = std::bit_cast<std::array<float, 9>>(after[i]);
        for (int k = 0; k < 9; k++) {
            double diff = std::abs(a[k] - b[k]);
            require(std::isfinite(diff), "Invalid HDR");
            peak = std::max(peak, diff);
            total += diff;
            scaled = std::max(scaled, diff / (1 + std::abs(a[k])));
        }
    }
    out.close();
    require(bool(out), "Cannot write predictions");
    std::cout << "FP32 -> v5 HDR max=" << peak << " mean=" << total / (9 * g.size())
              << " max/(1+|ref|)=" << scaled << '\n';
    require(scaled < .01, "Half snapshot drift");
    // Test the optimizer on observable lobes even if the user's first block
    // contains only sky or metal. The .pred file above always uses that block.
    Vector<QualitySurface> probe(128);
    Vector<QualitySample> samples;
    Vector<Vec3> direct;
    for (uint i = 0; i < probe.size(); ++i) {
        auto p = makePoint(i);
        auto& pos = p.surface.g.position;
        pos = cfg.base.bounds.lo + unitBox(pos, Bounds{}, false) * (cfg.base.bounds.hi - cfg.base.bounds.lo);
        probe[p.sample.pixel] = p.surface;
        samples.push_back(p.sample);
        direct.push_back(p.direct);
    }
    auto hybrid = QualityModel::loadHybrid(dest, cfg);
    bool rejected = false;
    try {
        fixed.train(probe, samples, direct);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && fixed.frozen() && !hybrid.frozen(), "Incorrect freeze state");
    require(!hybrid.config().emaWarmup && hybrid.config().mlpRate == QualityModel::hybridMlpRate &&
                hybrid.config().gridRate == QualityModel::hybridGridRate && !hybrid.config().rawGradient,
            "Hybrid must retain the pre-trained EMA and MLP");
    require(std::isfinite(hybrid.train(probe, samples, direct)), "Hybrid training failed");
    for (uint j = 0; j < 2; j++) {
        auto& f = fixed.network(j);
        auto& h = hybrid.network(j);
        require(f.mlpMasterParams() == f.mlpEmaParams() && f.encMasterParams() == f.encEmaParams(),
                "Frozen weights changed");
        // Hybrid adapts the grids. The shared MLP keeps its pre-trained weights.
        require(h.encMasterParams() != f.encMasterParams(), "No Hybrid update");
        require(h.mlpMasterParams() == f.mlpMasterParams(), "Hybrid changed the shared MLP");
    }
    auto again = fixed.infer(g);
    require(!std::memcmp(again.data(), after.data(), g.size() * sizeof(Radiance)), "Frozen output changed");
    // A decoder start keeps the MLPs alone, whatever the bounds of the new scene.
    auto elsewhere = cfg;
    const auto extent = cfg.base.bounds.hi - cfg.base.bounds.lo;
    elsewhere.base.bounds = {cfg.base.bounds.lo - extent, cfg.base.bounds.hi + extent * 2.f};
    auto decoder = QualityModel::loadDecoder(dest, elsewhere);
    const QualityModel cold(elsewhere);
    require(!decoder.frozen() && decoder.config() == elsewhere, "Decoder configuration");
    for (uint j = 0; j < 2; j++) {
        auto& d = decoder.network(j);
        require(d.mlpMasterParams() == fixed.network(j).mlpMasterParams() &&
                    d.mlpEmaParams() == d.mlpMasterParams() &&
                    d.encMasterParams() == cold.network(j).encMasterParams(),
                "Decoder must keep the MLPs and start the grids untrained");
    }
    require(std::isfinite(decoder.train(probe, samples, direct)), "Decoder training failed");
    std::cout << "v5 frozen unchanged, Hybrid updated both grids, decoder starts untrained grids\n";
}
} // namespace
int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "fixture")
        fixture(argv[2]);
    else if (argc == 5 && std::string_view(argv[1]) == "convert")
        convert(argv[2], argv[3], argv[4]);
    else
        throw std::invalid_argument("cyndl-game fixture DIR | convert WEIGHTS OUTPUT.cyndl BLOCK");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
