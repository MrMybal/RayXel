#include <cyndof/core/session.hpp>
#include <cynnl/core/thread_pool.hpp>
#include <chrono>
#include <cstring>
#include <iostream>
using namespace cyndof;
#define CHECK(v)                                                                                             \
    do {                                                                                                     \
        if (!(v))                                                                                            \
            throw std::runtime_error(#v);                                                                    \
    } while (false)
struct Image {
    U w, h;
    std::vector<RGB> sharp;
    std::vector<Guide> guides;
    Inputs inputs(LensParams lens) const { return {{w, h}, lens, Mode::Realtime, guides, sharp}; }
};
// Near, sharp and far objects, sky, missing depth and bright points, also on the borders.
Image objects(U w, U h) {
    Image a{w, h};
    for (U i = 0; i < w * h; ++i) {
        int x = i % w, y = i / w;
        float v = .01f * (i * 37 % 101);
        bool nearObject = std::hypot(x - w * .3f, y - h * .5f) < h * .2f || x == int(w) - 3;
        float z = nearObject             ? 1.f + .004f * y
                  : (x / 11 + y / 9) % 4 == 0 ? 2.f
                  : (x / 11 + y / 9) % 7 == 1 ? INFINITY
                  : (x / 11 + y / 9) % 7 == 2 ? 0.f
                                              : 5.f + .01f * x;
        a.guides.push_back({z, {}, U(z), {}, true});
        a.sharp.push_back(i % 401 == 0 ? RGB{40, 30, 20} : RGB{v, .3f, .2f});
    }
    return a;
}
// The filter as written in the contract, one neighbour after the other over the whole cap.
void reference(const Image &a, const LensParams &lens) {
    auto p = prepare(a.inputs(lens));
    const int w = a.w, h = a.h, r = int(std::ceil(lens.cap + .5f));
    const float area = lens.blades ? .5f * lens.blades * std::sin(6.2831853f / lens.blades) : 3.14159265f;
    for (int i = 0; i < w * h; ++i) {
        const int x = i % w, y = i / w;
        const float c = p.coc[i];
        RGB base = a.sharp[i], alt = base, fg = base, hard{}, soft{}, near{};
        float hw = 0, sw = 0, nw = 0;
        if (a.guides[i].z)
            for (int v = std::max(0, y - r); v <= std::min(h - 1, y + r); ++v)
                for (int u = std::max(0, x - r); u <= std::min(w - 1, x + r); ++u) {
                    const int q = v * w + u;
                    const float b = p.coc[q], d = std::hypot(float(u - x), float(v - y));
                    // In front of the focus the image of the aperture is turned by half a turn.
                    const int side = b < -.5f && lens.blades % 2 ? -1 : 1;
                    const float shape =
                        lens.blades && q != i ? lens.support(std::atan2(float(side * (v - y)), float(side * (u - x)))) : 1;
                    if (b < -.5f) {
                        const float wt = sat(-b * shape - d + .5f) / std::max(1.f, area * b * b);
                        near = near + a.sharp[q] * wt;
                        nw += wt;
                    } else if (std::abs(c) > .5f && a.guides[q].z && b >= c - .5f) {
                        const float delta = std::abs(c) * shape - d, wt = sat(delta + .5f);
                        soft = soft + a.sharp[q] * wt;
                        sw += wt;
                        if (delta >= 0)
                            hard = hard + a.sharp[q], hw += 1;
                    }
                }
        if (hw)
            base = hard / hw;
        if (sw)
            alt = soft / sw;
        if (nw)
            fg = near / nw;
        float coverage = sat(nw);
        if (c < -.5f && !sw)
            base = alt = fg, coverage = 1;
        const auto &k = p.kernels[i];
        CHECK(!std::memcmp(&k.base, &base, 12) && !std::memcmp(&k.alternate, &alt, 12) &&
              !std::memcmp(&k.foreground, &fg, 12) && k.coverage == coverage);
    }
}
// A bright point out of focus draws the aperture, turned by half a turn in front of the focus. Compares the
// filter with rays through LensParams::sample.
bool orientation() {
    constexpr int w = 96, h = 64;
    bool ok = true;
    for (U blades : {0u, 4u, 5u, 6u, 7u})
        for (float z : {1.f, INFINITY}) {
            LensParams lens{2, .36f, 1.05f, 12, blades, .2f};
            Image a{w, h, std::vector<RGB>(w * h), std::vector<Guide>(w * h, Guide{z})};
            a.sharp[32 * w + 48] = {1000, 1000, 1000};
            auto out = CpuSession().process(a.inputs(lens));
            const float radius = lens.coc(z, h);
            std::vector<float> rays(w * h);
            for (int j = 0; j < 200000; ++j) { // the pixel p sees the point p + uv * radius
                auto uv = lens.sample(std::fmod(j * .61803398875f, 1.f), (j + .5f) / 200000);
                rays[int(32.5f - uv.y * radius) * w + int(48.5f - uv.x * radius)] += 1;
            }
            float most = 0, mostRays = 0;
            for (int i = 0; i < w * h; ++i)
                most = std::max(most, out.hdr[i].r), mostRays = std::max(mostRays, rays[i]);
            float both = 0, any = 0;
            for (int i = 0; i < w * h; ++i) {
                bool x = out.hdr[i].r > .3f * most, y = rays[i] > .3f * mostRays;
                both += x && y, any += x || y;
            }
            std::cout << blades << " blades, radius " << radius << " px: overlap with the rays " << both / any << "\n";
            ok &= both / any > .92f;
        }
    return ok;
}
// Three images with history: the number of threads must not change a single bit.
void threads(Mode mode, const char *model) {
    std::vector<RGB> expected;
    for (U count : {1u, 8u}) {
        cynnl::setThreadCount(count);
        CpuSession s;
        CHECK(s.load(model, mode));
        std::vector<RGB> all;
        for (U t = 0; t < 3; ++t) {
            auto a = objects(97, 61);
            std::vector<LensSample> samples;
            for (U i = 0; i < a.guides.size(); ++i) {
                a.guides[i].motion = {.3f / a.w, 0};
                for (U j = 0; j < 2; ++j)
                    samples.push_back({a.sharp[i] * (.8f + .1f * float((i + t + j) % 5)),
                                       a.guides[i].z ? a.guides[i].z : 3, {.5f, .5f}, {.5f, .1f * j}, j, 1});
            }
            auto in = a.inputs({2, .3f, 1.05f, 9});
            in.mode = mode;
            in.samples = samples;
            in.spp = 2;
            in.frame.frame = t;
            auto out = s.process(in, true);
            U history = 0;
            for (auto &d : out.debug)
                history += d.history > 0;
            CHECK(!t || history > 1000);
            all.insert(all.end(), out.hdr.begin(), out.hdr.end());
        }
        CHECK(count == 1 || !std::memcmp(all.data(), expected.data(), all.size() * sizeof(RGB)));
        expected = std::move(all);
    }
}
double milliseconds(const Image &a, const LensParams &lens) {
    double best = INFINITY;
    for (int i = 0; i < 3; ++i) {
        auto start = std::chrono::steady_clock::now();
        prepare(a.inputs(lens));
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    return best;
}
int main() try {
    const bool oriented = orientation();
    auto small = objects(97, 61);
    for (U threads : {1u, 8u}) {
        cynnl::setThreadCount(threads);
        for (U blades : {0u, 5u, 6u})
            for (float cap : {3.f, 12.f})
                reference(small, {2, .045f * cap, 1.05f, cap, blades, .4f});
    }
    threads(Mode::Realtime, CYNDOF_MODELS "/rt.cnd");
    threads(Mode::Sampled, CYNDOF_MODELS "/pt.cnd");
    // The image of the audit: columns at 1 and 8 m.
    Image a{640, 360};
    for (U i = 0; i < a.w * a.h; ++i) {
        a.sharp.push_back({(i * 37 % 101) * .01f, .3f, .2f});
        a.guides.push_back({(i % a.w) / 160 % 2 ? 1.f : 8.f, {}, 1, {}, true});
    }
    LensParams lens{2, .03f, 1.05f, 12};
    cynnl::setThreadCount(1);
    const double disk = milliseconds(a, lens);
    lens.blades = 6;
    const double blades = milliseconds(a, lens);
    cynnl::setThreadCount(8);
    const double parallel = milliseconds(a, lens);
    std::cout << "640x360: disk " << disk << " ms, 6 blades " << blades << " ms, 8 threads " << parallel << " ms\n";
    CHECK(blades < 2 * disk);
    CHECK(oriented);
    std::cout << "filter OK\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
