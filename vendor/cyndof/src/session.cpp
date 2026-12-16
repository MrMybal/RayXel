#include <cyndof/core/session.hpp>
#include <fstream>
#include <numeric>
namespace cyndof {
namespace {
void require(bool ok, const char *msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
float compressed(RGB x) { return std::log1p(std::max(0.f, x.mean())) * .25f; }
float sigmoid(float x) { return 1 / (1 + std::exp(-std::clamp(x, -30.f, 30.f))); }
struct Tile {
    float lo = 0, hi = 0;
};
RGB clampColor(RGB a, RGB lo, RGB hi) {
    return {std::clamp(a.r, lo.r, hi.r), std::clamp(a.g, lo.g, hi.g), std::clamp(a.b, lo.b, hi.b)};
}
bool compatible(const Guide &a, const Guide &b) {
    if (!a.reliable || !b.reliable || !a.z || !b.z || a.id != b.id)
        return false;
    if (a.z != b.z && !(std::isfinite(a.z + b.z) && std::abs(a.z - b.z) < .03f * a.z))
        return false;
    auto u = a.normal, v = b.normal;
    return (u.r == 0 && u.g == 0 && u.b == 0 && v.r == 0 && v.g == 0 && v.b == 0) ||
           u.r * v.r + u.g * v.g + u.b * v.b > .9f;
}
} // namespace
Decoded decode(const Kernel &k, Prediction p) {
    const float a = k.coverage;
    float alpha = a + a * (1 - a) * (2 * sigmoid(p[1]) - 1);
    float t = k.historyLimit * sigmoid(p[2]);
    return {mix(mix(mix(k.base, k.alternate, sigmoid(p[0])), k.foreground, alpha), k.history, t), alpha, t};
}

Prepared prepare(const Inputs &in) {
    auto f = in.frame;
    const int w = f.width, h = f.height;
    require(in.mode == Mode::Off || in.mode == Mode::Realtime || in.mode == Mode::Sampled, "unknown mode");
    const bool pt = in.mode == Mode::Sampled;
    U spp = pt ? in.spp : 1;
    require(w > 0 && h > 0 && w <= 16384 && h <= 16384 && (spp == 1 || spp == 2 || spp == 4), "grid/spp");
    const U n = w * h;
    require(n <= 8400000u / spp && f.exposure > 0 && std::isfinite(f.exposure), "memory or exposure");
    require((in.guides.empty() || in.guides.size() == n) &&
                (pt ? in.samples.size() == n * spp : in.sharp.size() == n),
            "input length");
    require(in.mode != Mode::Realtime || !in.guides.empty() || !in.lens.aperture, "missing depth");
    const auto lens = in.lens;
    (void)lens.scale(h);
    Prepared p;
    p.raw.resize(n);
    p.coc.resize(n);
    const int tw = (w + 7) / 8, th = (h + 7) / 8;
    std::vector<Tile> tiles(tw * th);
    for (U i = 0; i < n; ++i) {
        float z = in.guides.empty() ? 0 : in.guides[i].z;
        require(z >= 0, "depth");
        if (pt) {
            RGB sum{};
            float weight = 0, inv = 0;
            for (U j = 0; j < spp; ++j) {
                auto &s = in.samples[i * spp + j];
                for (U k = 0; k < j; ++k)
                    require(s.index != in.samples[i * spp + k].index, "duplicate index");
                require(s.z > 0 && s.rgb.valid() && s.weight > 0 && std::isfinite(s.weight) &&
                            s.lens.x * s.lens.x + s.lens.y * s.lens.y <= 1.0001f && s.subpixel.x >= 0 &&
                            s.subpixel.x <= 1 && s.subpixel.y >= 0 && s.subpixel.y <= 1,
                        "invalid lens sample");
                sum = sum + s.rgb * s.weight;
                weight += s.weight;
                inv += s.weight / s.z;
            }
            require(std::isfinite(weight), "weight");
            p.raw[i] = sum / weight;
            if (!z)
                z = inv ? weight / inv : INFINITY;
        } else
            p.raw[i] = in.sharp[i];
        require(p.raw[i].valid(), "nonfinite HDR");
        float c = p.coc[i] = z ? lens.coc(z, h) : 0;
        auto &t = tiles[(i / w / 8) * tw + i % w / 8];
        t.lo = std::min(t.lo, c);
        t.hi = std::max(t.hi, c);
    }
    if (!lens.aperture || in.mode == Mode::Off)
        return p;
    p.kernels.resize(n * spp);
    if (!pt)
        p.sources.resize(n);
    const int reach = int(std::ceil((lens.cap + .5f) / 8));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            U i = y * w + x;
            float c = p.coc[i];
            auto raw = p.raw[i];
            RGB base = raw, alt = raw, fg = raw;
            float a = 0, contrast = 0;
            U nearSource = UINT32_MAX, farSource = i;
            if (!pt && in.guides[i].z) {
                float radius = std::abs(c);
                for (int j = std::max(0, y / 8 - reach); j <= std::min(th - 1, y / 8 + reach); ++j)
                    for (int l = std::max(0, x / 8 - reach); l <= std::min(tw - 1, x / 8 + reach); ++l)
                        radius = std::max(radius, -tiles[j * tw + l].lo);
                if (radius > .5f) {
                    int r = int(std::ceil(radius + .5f));
                    RGB hard{}, soft{}, near{};
                    float hw = 0, sw = 0, nw = 0;
                    float nearBest = 0, farBest = 0;
                    for (int v = std::max(0, y - r); v <= std::min(h - 1, y + r); ++v)
                        for (int u = std::max(0, x - r); u <= std::min(w - 1, x + r); ++u) {
                            int q = v * w + u;
                            float b = p.coc[q];
                            float d = std::hypot(float(u - x), float(v - y));
                            float shape =
                                lens.blades ? lens.support(std::atan2(float(v - y), float(u - x))) : 1;
                            if (b < -.5f) {
                                float area = lens.blades
                                                 ? .5f * lens.blades * std::sin(6.2831853f / lens.blades)
                                                 : 3.14159265f;
                                float wt = sat(-b * shape - d + .5f) / std::max(1.f, area * b * b);
                                near = near + p.raw[q] * wt;
                                nw += wt;
                                if (wt > nearBest) {
                                    nearBest = wt;
                                    nearSource = q;
                                }
                            } else if (std::abs(c) > .5f && in.guides[q].z && b >= c - .5f) {
                                float delta = std::abs(c) * shape - d;
                                float wt = sat(delta + .5f);
                                soft = soft + p.raw[q] * wt;
                                sw += wt;
                                if (c < -.5f && wt > farBest) {
                                    farBest = wt;
                                    farSource = q;
                                }
                                if (delta >= 0) {
                                    hard = hard + p.raw[q];
                                    hw += 1;
                                }
                            }
                        }
                    if (hw)
                        base = hard / hw;
                    if (sw)
                        alt = soft / sw;
                    if (nw)
                        fg = near / nw;
                    a = sat(nw);
                    if (c < -.5f && !sw) {
                        base = alt = fg;
                        a = 1;
                    }
                    contrast = std::abs(compressed(fg) - compressed(alt));
                }
            }
            if (!pt)
                p.sources[i] = {nearSource, a == 1 ? UINT32_MAX : farSource};
            if (pt) {
                RGB sum{};
                float wt = 0;
                for (int v = std::max(0, y - 1); v <= std::min(y + 1, h - 1); ++v)
                    for (int u = std::max(0, x - 1); u <= std::min(x + 1, w - 1); ++u) {
                        auto b = p.raw[v * w + u];
                        sum = sum + b;
                        wt++;
                        contrast = std::max(contrast, std::abs(compressed(raw) - compressed(b)));
                    }
                alt = sum / wt;
                fg = raw;
            }
            for (U j = 0; j < spp; ++j) {
                float lensR = 0, sc = c;
                if (pt) {
                    auto s = in.samples[i * spp + j];
                    base = s.rgb;
                    sc = lens.coc(s.z, h);
                    lensR = std::hypot(s.lens.x, s.lens.y);
                    // Reliable sharp samples do not spread. Defocused samples can borrow the local mean.
                    a = 1 - sat(std::abs(sc) * 2);
                }
                auto &k = p.kernels[i * spp + j];
                k = {base,
                     alt,
                     fg,
                     {},
                     a,
                     0,
                     {sc / 8, compressed(base), compressed(alt), compressed(fg), contrast, a, lensR,
                      spp * .25f}};
            }
        }
    return p;
}

void CpuSession::reset() {
    prior = Mode::Off;
    history.clear();
    guide.clear();
    radius.clear();
}
bool CpuSession::load(const std::filesystem::path &path, Mode m) {
    reset();
    model = Mode::Off;
    net.reset();
    try {
        net = loadModel(path, m);
        model = m;
        reason = "loaded";
        return true;
    } catch (const std::exception &e) {
        reason = e.what();
        return false;
    }
}
Outputs CpuSession::process(const Inputs &in, bool diagnostics) {
    auto p = prepare(in);
    auto f = in.frame;
    int w = f.width, h = f.height;
    U n = w * h, spp = in.mode == Mode::Sampled ? in.spp : 1;
    Outputs o;
    if (p.kernels.empty()) {
        reset();
        o.hdr = std::move(p.raw);
        o.status = "identity";
        return o;
    }
    const U ow = f.outputWidth ? f.outputWidth : w, oh = f.outputHeight ? f.outputHeight : h;
    require(ow <= 16384 && oh <= 16384 && ow * oh <= 8400000, "output size");
    bool neural = net && in.mode == model;
    require(!f.strict || neural, "required model unavailable");
    o.neural = neural;
    o.status = neural ? "CyNNL FP32" : net ? "analytic: wrong mode" : "analytic: " + reason;
    bool same = last.view == f.view && prior == in.mode && last.width == f.width && last.height == f.height &&
                last.outputWidth == f.outputWidth && last.outputHeight == f.outputHeight &&
                optics.verticalFov == in.lens.verticalFov && optics.blades == in.lens.blades &&
                optics.rotation == in.lens.rotation && optics.cap == in.lens.cap && lastSpp == spp;
    bool temporal = same && !f.cut && f.temporal && last.temporal && last.frame + 1 == f.frame &&
                    guide.size() == n && in.guides.size() == n;
    std::vector<float> x, y(n * spp * 3);
    if (neural) {
        x.reserve(n * spp * 8);
        for (auto &k : p.kernels)
            x.insert(x.end(), k.features.begin(), k.features.end());
        net->infer(x, y, n * spp, false);
    }
    if (diagnostics)
        o.debug.resize(n);
    o.hdr.resize(n);

    const bool pt = in.mode == Mode::Sampled;
    const U planes = pt ? 1u : 2u;
    std::vector<Layer> spatial(n * planes);
    std::vector<float> coverage(n), confidence(n);
    for (U i = 0; i < n; ++i) {
        if (!pt) {
            const auto &k = p.kernels[i];
            spatial[i] = {k.foreground, p.sources[i][0]};
            spatial[n + i] = {mix(k.base, k.alternate, sigmoid(y[3 * i])), p.sources[i][1]};
            coverage[i] = decode(k, {y[3 * i], y[3 * i + 1], y[3 * i + 2]}).alpha;
            confidence[i] = sigmoid(y[3 * i + 2]);
            continue;
        }
        // A sample may already mix several surfaces. Reproject only the symmetric
        // estimate, never a guide chosen by sample order.
        float weight = 0;
        spatial[i].source = i;
        for (U j = i * spp; j < (i + 1) * spp; ++j) {
            const auto &k = p.kernels[j];
            auto z = decode(k, {y[3 * j], y[3 * j + 1], y[3 * j + 2]});
            float a = in.samples[j].weight;
            spatial[i].rgb = spatial[i].rgb + z.rgb * a;
            coverage[i] += z.alpha * a;
            confidence[i] += sigmoid(y[3 * j + 2]) * a;
            weight += a;
        }
        spatial[i].rgb = spatial[i].rgb / weight;
        coverage[i] /= weight;
        confidence[i] /= weight;
    }
    auto reproject = [&](U i, const Guide &g) -> U {
        float u = i % w + .5f + g.motion.x * w + f.previousJitter.x - f.jitter.x;
        float v = i / w + .5f + g.motion.y * h + f.previousJitter.y - f.jitter.y;
        return u >= 0 && v >= 0 && u < w && v < h ? U(v) * w + U(u) : n;
    };
    auto stable = [&](U now, U old) {
        if (now >= n || old >= n || !compatible(in.guides[now], guide[old]))
            return false;
        float c = p.coc[now], b = radius[old];
        return b * c >= 0 && std::abs(c - b) < 1;
    };
    auto next = spatial;
    for (U i = 0; i < n; ++i) {
        float accepted[2]{};
        // Reject newly uncovered pixels before evaluating their separate layers.
        if (temporal && stable(i, reproject(i, in.guides[i]))) {
            for (U plane = 0; plane < planes; ++plane) {
                U base = plane * n;
                auto [now, src] = spatial[base + i];
                if (src >= n)
                    continue;
                U q = reproject(i, in.guides[src]);
                if (q >= n)
                    continue;
                auto [old, prev] = history[base + q];
                if (!stable(src, prev))
                    continue;
                old = old * (f.exposure / last.exposure);
                float d = std::abs(compressed(now) - compressed(old));
                if (!old.valid() || !(d < .16f))
                    continue;
                RGB lo = now, hi = now;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        U r = std::clamp(int(i / w) + dy, 0, h - 1) * w +
                              std::clamp(int(i % w) + dx, 0, w - 1);
                        auto [val, other] = spatial[base + r];
                        if (other >= n || !compatible(in.guides[src], in.guides[other]))
                            continue;
                        lo = {std::min(lo.r, val.r), std::min(lo.g, val.g), std::min(lo.b, val.b)};
                        hi = {std::max(hi.r, val.r), std::max(hi.g, val.g), std::max(hi.b, val.b)};
                    }
                float t = .8f * (1 - std::abs(p.coc[src] - radius[prev])) * (1 - d / .16f) * confidence[i];
                accepted[plane] = t;
                next[base + i].rgb = mix(now, clampColor(old, lo, hi), t);
            }
        }
        float a = coverage[i];
        o.hdr[i] = pt ? next[i].rgb : mix(next[n + i].rgb, next[i].rgb, a);
        require(o.hdr[i].valid(), "nonfinite result");
        if (diagnostics) {
            float t = pt ? accepted[0] : a * accepted[0] + (1 - a) * accepted[1];
            o.debug[i] = {p.coc[i], a, t, confidence[i], spp, pt ? 0.f : accepted[0], accepted[1]};
        }
    }
    if (!same || last.frame != f.frame || f.cut) {
        last = f;
        prior = in.mode;
        optics = in.lens;
        lastSpp = spp;
        guide.assign(in.guides.begin(), in.guides.end());
        radius = std::move(p.coc);
        history = std::move(next);
    }
    o.persistentBytes =
        guide.capacity() * sizeof(Guide) + history.capacity() * sizeof(Layer) + radius.capacity() * 4;
    o.temporaryBytes =
        n * (sizeof(RGB) + 12 + 2 * planes * sizeof(Layer)) + p.sources.size() * sizeof(std::array<U, 2>) +
        p.kernels.size() * sizeof(Kernel) + 4 * (x.capacity() + y.capacity());
    if (ow != w || oh != h) {
        auto src = std::move(o.hdr);
        o.hdr.resize(ow * oh);
        for (U i = 0; i < ow * oh; ++i)
            o.hdr[i] = src[(i / ow * h / oh) * w + (i % ow) * w / ow];
    }
    return o;
}
} // namespace cyndof
