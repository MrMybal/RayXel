#include <cyndof/core/session.hpp>
#include <iostream>
using namespace cyndof;
#define CHECK(v)                                                                                             \
    do {                                                                                                     \
        if (!(v))                                                                                            \
            throw std::runtime_error(#v);                                                                    \
    } while (false)
constexpr U w = 64, h = 40, n = w * h;
struct Pan {
    Mode mode;
    float z;
    Vec2 speed;
    const char *model;
};
// A fine texture slides at a constant speed with exact motion vectors. Returns what the history changes in
// the last image, in percent of the contrast of the texture.
float panError(Pan pan) {
    CpuSession with, without;
    if (pan.model)
        CHECK(with.load(pan.model, pan.mode) && without.load(pan.model, pan.mode));
    std::vector<RGB> sharp(n);
    std::vector<LensSample> samples(n);
    std::vector<Guide> guides(n, Guide{pan.z, {-pan.speed.x / w, -pan.speed.y / h}, 1, {}, true});
    Inputs in{{w, h}, {2, .1f, 1.05f}, pan.mode, guides, sharp, samples, 1};
    double error = 0, contrast = 0, history = 0;
    for (U t = 0; t < 30; ++t) {
        for (U i = 0; i < n; ++i) {
            float x = i % w - pan.speed.x * t, y = i / w - pan.speed.y * t;
            float v = .5f + .15f * (std::sin(1.0471976f * x) + std::sin(1.0471976f * y));
            sharp[i] = {v, v, v};
            samples[i] = {sharp[i], pan.z, {.5f, .5f}, {}, 0, 1};
        }
        in.frame.frame = t;
        in.frame.temporal = true;
        auto a = with.process(in, true);
        in.frame.temporal = false;
        auto b = without.process(in);
        if (t == 29)
            for (U y = 12; y < h - 12; ++y)
                for (U x = 16; x < w - 16; ++x) {
                    U i = y * w + x;
                    error += std::pow(a.hdr[i].r - b.hdr[i].r, 2);
                    contrast += std::pow(sharp[i].r - .5f, 2);
                    history += a.debug[i].history;
                }
    }
    float percent = float(100 * std::sqrt(error / contrast));
    std::cout << (pan.mode == Mode::Sampled ? "sampled  " : "realtime ") << (pan.model ? "neural   " : "analytic ")
              << "radius " << in.lens.coc(pan.z, h) << " px, " << pan.speed.x << " x " << pan.speed.y
              << " px per frame: " << percent << " %, mean history " << history / ((h - 24) * (w - 32)) << "\n";
    return percent;
}
// Two flat surfaces side by side. The history of one must not take the colour of the other.
void edge() {
    CpuSession s;
    std::vector<RGB> sharp(n);
    std::vector<LensSample> samples(n);
    std::vector<Guide> guides(n);
    Inputs in{{w, h}, {2, .1f, 1.05f}, Mode::Sampled, guides, sharp, samples, 1};
    for (U t = 0; t < 12; ++t) {
        for (U i = 0; i < n; ++i) {
            bool left = i % w < 20 + .4f * t;
            float v = left ? 1.f : 1.3f;
            guides[i] = {2, {-.4f / w, 0}, left ? 1u : 2u, {}, true};
            samples[i] = {{v, v, v}, 2, {.5f, .5f}, {}, 0, 1};
        }
        in.frame.frame = t;
        auto out = s.process(in, true);
        for (U i = 0; i < n; ++i)
            CHECK(std::abs(out.hdr[i].r - samples[i].rgb.r) < 1e-5f);
        CHECK(!t || out.debug[20 * w + 40].history > .1f);
    }
}
int main() try {
    const char *rt = CYNDOF_MODELS "/rt.cnd", *pt = CYNDOF_MODELS "/pt.cnd";
    bool ok = true;
    for (Vec2 speed : {Vec2{0, 0}, {1, 0}, {.2f, 0}, {.4f, 0}, {.3f, -.45f}}) {
        // In focus there is nothing to filter: Realtime returns its input.
        for (auto model : {(const char *)nullptr, rt})
            ok &= panError({Mode::Realtime, 2, speed, model}) < .01f;
        ok &= panError({Mode::Realtime, 2.9f, speed, rt}) < 3;
        for (auto model : {(const char *)nullptr, pt})
            ok &= panError({Mode::Sampled, 2, speed, model}) < 3;
    }
    CHECK(ok);
    edge();
    std::cout << "history OK\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
