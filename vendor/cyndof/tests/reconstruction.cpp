#include <cyndof/train/trainer.hpp>
#include <iostream>
#include <cstring>
#include <fstream>
#include <random>
using namespace cyndof;
#define CHECK(v)                                                                                             \
    do {                                                                                                     \
        if (!(v))                                                                                            \
            throw std::runtime_error(#v);                                                                    \
    } while (false)
template <class F> void reject(F fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("accepted invalid");
}
// A save must never write into the file it replaces: an interruption would leave neither the old model nor
// the new one. A second link to the old file shows what happens to it.
void replacing(const std::filesystem::path &dir) {
    namespace fs = std::filesystem;
    const auto file = dir / "kept.cnd", link = dir / "old.cnd", capture = dir / "kept.cnf", shot = dir / "old.cnf";
    auto first = makeNetwork(), second = makeNetwork();
    second.mlpMasterParams()[0] += 1;
    saveModel(file, Mode::Realtime, first);
    fs::create_hard_link(file, link);
    saveModel(file, Mode::Realtime, second);
    CHECK(loadModel(link, Mode::Realtime).mlpMasterParams() == first.mlpMasterParams());
    CHECK(loadModel(file, Mode::Realtime).mlpMasterParams() == second.mlpMasterParams());
    auto a = miniature(4, 1, 1, 1), b = miniature(4, 2, 1, 1);
    writeCapture(capture, a);
    fs::create_hard_link(capture, shot);
    writeCapture(capture, b);
    CHECK(readCapture(shot).frame.frame == 1 && readCapture(capture).frame.frame == 2);
    // A save that fails leaves the previous file and no temporary one.
    fs::create_directory(dir / "folder.cnd");
    reject([&] { saveModel(dir / "folder.cnd", Mode::Realtime, first); });
    reject([&] { saveModel(dir / "missing" / "a.cnd", Mode::Realtime, first); });
    CHECK(std::distance(fs::directory_iterator(dir), {}) == 5);
}
int main() try {
    // Each run has its own directory, so that two runs at once do not share files.
    const auto dir = std::filesystem::temp_directory_path() / ("cyndof-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir / "replace");
    std::filesystem::current_path(dir);
    struct Clean {
        std::filesystem::path dir;
        ~Clean() {
            std::error_code ec;
            std::filesystem::current_path(dir.parent_path(), ec);
            std::filesystem::remove_all(dir, ec);
        }
    } clean{dir};
    replacing(dir / "replace");
    CpuSession s;
    for (auto [w, h] : {std::pair{1u, 1u}, {17u, 11u}, {127u, 73u}}) {
        std::vector<Guide> g(w * h, Guide{4});
        std::vector<RGB> c(w * h, {.5f, .5f, .5f});
        Inputs in{{w, h}, {2, .25f}, Mode::Realtime, g, c};
        auto r = s.process(in);
        for (auto x : r.hdr)
            CHECK(std::abs(x.r - .5f) < 1e-5f);
        in.lens.aperture = 0;
        CHECK(!std::memcmp(s.process(in).hdr.data(), c.data(), c.size() * 12));
        in.lens.aperture = .2f;
        in.frame.outputWidth = w * 2;
        CHECK(s.process(in).hdr.size() == 2 * w * h);
    }
    auto a = miniature(4, 1, 4, 64);
    for (U j = 1; j < 4; ++j)
        CHECK(a.samples[j].lens.x != a.samples[0].lens.x || a.samples[j].lens.y != a.samples[0].lens.y);
    writeCapture("roundtrip.cnf", a);
    auto b = readCapture("roundtrip.cnf");
    std::ofstream("roundtrip.cnf", std::ios::app) << "bad";
    reject([] { readCapture("roundtrip.cnf"); });
    auto invalid = b.inputs(Mode::Sampled);
    invalid.frame.width = 0;
    reject([&] { s.process(invalid); });
    invalid.frame.width = UINT32_MAX;
    reject([&] { s.process(invalid); });
    CHECK(!std::memcmp(a.samples.data(), b.samples.data(), a.samples.size() * 40));
    auto in = b.inputs(Mode::Sampled);
    auto raw = prepare(in).raw;
    CHECK(!std::memcmp(raw.data(), a.raw.data(), raw.size() * 12));
    auto out = s.process(in);
    saveModel("pt.cnd", Mode::Sampled, makeNetwork());
    CpuSession normal, permuted;
    CHECK(normal.load("pt.cnd", Mode::Sampled) && permuted.load("pt.cnd", Mode::Sampled));
    for (U t = 0; t < 6; t++) {
        auto shot = miniature(2, t, 4, 32);
        auto ref = normal.process(shot.inputs(Mode::Sampled), true);
        for (U i = 0; i < shot.samples.size(); i += 4)
            std::reverse(shot.samples.begin() + i, shot.samples.begin() + i + 4);
        auto rev = permuted.process(shot.inputs(Mode::Sampled), true);
        for (U i = 0; i < rev.hdr.size(); i++) {
            auto d = ref.hdr[i] - rev.hdr[i];
            CHECK(std::max({std::abs(d.r), std::abs(d.g), std::abs(d.b)}) < 2e-5f);
            CHECK(std::abs(ref.debug[i].history - rev.debug[i].history) < 1e-5f);
        }
    }
    for (U i = 0; i < b.samples.size(); i += 4)
        std::reverse(b.samples.begin() + i, b.samples.begin() + i + 4);
    auto v = s.process(in);
    for (U i = 0; i < raw.size(); ++i)
        CHECK(std::abs(out.hdr[i].r - v.hdr[i].r) < 1e-5f);
    b.samples[0].weight = 0;
    reject([&] { s.process(in); });
    b.samples[0].weight = 1;
    b.samples[0].index = b.samples[1].index;
    reject([&] { s.process(in); });
    b.samples[0].index = 3;
    b.samples[0].rgb.r = NAN;
    reject([&] { s.process(in); });
    in.samples = {};
    reject([&] { s.process(in); });
    auto rt = a.inputs(Mode::Realtime);
    auto first = s.process(rt, true);
    rt.frame.frame++;
    auto next = s.process(rt, true);
    U accept = 0;
    for (auto d : next.debug)
        accept += d.history > 0;
    CHECK(accept > 0);
    rt.frame.cut = true;
    rt.frame.frame++;
    for (auto d : s.process(rt, true).debug)
        CHECK(d.history == 0);
    rt.frame.strict = true;
    reject([&] { s.process(rt); });
    auto net = makeNetwork();
    saveModel("tiny.cnd", Mode::Realtime, net);
    CHECK(!s.load("tiny.cnd", Mode::Sampled) && s.load("tiny.cnd", Mode::Realtime));
    auto changed = s.process(rt);
    CHECK(changed.neural && std::memcmp(first.hdr.data(), changed.hdr.data(), raw.size() * 12));
    std::ofstream("tiny.cnd", std::ios::app) << "bad";
    CHECK(!s.load("tiny.cnd", Mode::Realtime));
    Example e{};
    e.target = {.5f, .1f, 2};
    e.k[0] = {{2, 1, 1}, {1, 2, 4}, {.1f, 1, .4f}, {1, .1f, .2f}, .6f, .7f, {}};
    Prediction p{.2f, .4f, -.2f}, g{}, scratch{};
    gradient(e, p, g);
    for (U i = 0; i < 3; i++) {
        auto q = p;
        q[i] += .001f;
        float plus = gradient(e, q, scratch);
        q[i] -= .002f;
        CHECK(std::abs((plus - gradient(e, q, scratch)) / .002f - g[i]) < .0002f);
    }
    std::vector<Guide> guides(41 * 41, Guide{4});
    std::vector<RGB> color(41 * 41);
    Inputs r{{41, 41}, {2, 1}, Mode::Realtime, guides, color};
    for (float intensity : {3.f, 32.f, 500.f}) {
        color[840] = {intensity, 0, 0};
        auto image = s.process(r);
        float energy = 0, radius = 0;
        for (int i = 0; i < 1681; i++) {
            energy += image.hdr[i].r;
            if (image.hdr[i].r > 0)
                radius = std::max(radius, std::hypot(float(i % 41 - 20), float(i / 41 - 20)));
        }
        std::cout << "energy " << energy / intensity << " radius " << radius << "\n";
        CHECK(std::abs(energy / intensity - 1) < .02f && std::abs(radius - r.lens.coc(4, 41)) < 1);
    }
    color[840] = {0, 1, 0};
    guides[840].z = 1;
    r.lens.focus = 4;
    CHECK(s.process(r, true).debug[841].coverage > 0);
    r.lens.focus = 1;
    color[841] = {70, 0, 0};
    CHECK(s.process(r).hdr[840].r == 0);
    // The blurred wire covers pixel 841. Its motion and ID are independent of
    // the background sampled at that pixel.
    for (auto &guide : guides) {
        guide.reliable = true;
        guide.id = U(guide.z);
    }
    auto second = [&](float focus) {
        r.lens.focus = focus;
        r.frame.cut = true;
        r.frame.frame++;
        s.process(r);
        r.frame.cut = false;
        r.frame.frame++;
        return s.process(r, true).debug[841];
    };
    auto focused = second(4);
    CHECK(focused.coc == 0 && focused.nearHistory > 0 && !focused.farHistory);
    auto both = second(3.5f);
    CHECK(both.coc > .5f && both.nearHistory > 0 && both.farHistory > 0);
    guides[840].motion = {1, 0};
    r.frame.frame++;
    auto far = s.process(r, true).debug[841];
    CHECK(!far.nearHistory && far.farHistory > 0);
    guides[840].motion = {};
    guides[841].id++;
    r.frame.frame++;
    CHECK(s.process(r, true).debug[841].history == 0);
    r.frame.exposure = 2;
    for (auto &pixel : color)
        pixel = pixel * 2;
    r.frame.frame++;
    auto brighter = s.process(r, true);
    CHECK(brighter.debug[841].history > 0);
    CHECK(!s.process(r, true).debug[841].history);
    r.frame.frame++;
    r.frame.outputWidth = 37;
    CHECK(!s.process(r, true).debug[841].history);
    r.frame.frame++;
    r.lens.focus = .5f;
    CHECK(!s.process(r, true).debug[841].history);
    r.mode = Mode::Off;
    CHECK(!std::memcmp(s.process(r).hdr.data(), color.data(), color.size() * sizeof(RGB)));
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
