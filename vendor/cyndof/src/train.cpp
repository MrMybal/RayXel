#include <cyndof/train/trainer.hpp>
#include <random>
#include <fstream>
#include <iostream>
namespace cyndof {
namespace {
RGB logRGB(RGB a) { return {std::log1p(a.r), std::log1p(a.g), std::log1p(a.b)}; }
float dot(RGB a, RGB b) { return a.r * b.r + a.g * b.g + a.b * b.b; }
float sig(float a) { return 1 / (1 + std::exp(-std::clamp(a, -30.f, 30.f))); }
} // namespace
float gradient(const Example &e, std::span<const float> pred, std::span<float> grad, Loss l) {
    RGB rgb{};
    for (U j = 0; j < e.count; ++j)
        rgb = rgb + decode(e.k[j], {pred[3 * j], pred[3 * j + 1], pred[3 * j + 2]}).rgb;
    rgb = rgb / float(e.count);
    float total = 0;
    auto channel = [&](float v, float target, float prev) {
        float err = std::log1p(v) - std::log1p(target);
        auto term = [&](float x, float weight) {
            float len = std::sqrt(x * x + 1e-6f);
            total += (len - .001f) * weight;
            return weight * x / len;
        };
        float a = term(err, l.log + l.edge * e.edge);
        if (e.k[0].historyLimit > 0)
            a += term(err - prev, l.temporal);
        return (a / (1 + v) + term(v - target, l.linear / (1 + target))) / (3 * e.count);
    };
    RGB d{channel(rgb.r, e.target.r, e.previousResidual.r), channel(rgb.g, e.target.g, e.previousResidual.g),
          channel(rgb.b, e.target.b, e.previousResidual.b)};
    for (U j = 0; j < e.count; ++j) {
        auto &k = e.k[j];
        float x = sig(pred[3 * j]), y = sig(pred[3 * j + 1]), z = sig(pred[3 * j + 2]);
        float a = k.coverage, alpha = a + a * (1 - a) * (2 * y - 1), t = z * k.historyLimit;
        RGB b = mix(k.base, k.alternate, x);
        grad[j * 3] = dot(d, k.alternate - k.base) * (1 - alpha) * (1 - t) * x * (1 - x);
        grad[j * 3 + 1] = dot(d, k.foreground - b) * 2 * a * (1 - a) * (1 - t) * y * (1 - y);
        grad[j * 3 + 2] = dot(d, k.history - mix(b, k.foreground, alpha)) * k.historyLimit * z * (1 - z);
    }
    return total / 3;
}
std::vector<Example> examples(Mode mode, U first, U end) {
    std::vector<Example> out;
    for (U s = first; s < end; ++s)
        for (U spp : {1u, 2u, 4u}) {
            if (mode == Mode::Realtime && spp != 1)
                continue;
            std::vector<RGB> previous, target;
            std::vector<Guide> guide;
            CpuSession analytic;
            for (U t = 0; t < 6; t++) {
                auto a = miniature(s, t, spp, 128);
                auto in = a.inputs(mode);
                auto p = prepare(in);
                auto current = analytic.process(in, true);
                for (U y = 8; y < 40; ++y)
                    for (U x = 8; x < 40; ++x) {
                        U i = y * 48 + x;
                        Example e;
                        e.count = spp;
                        e.target = a.target[i];
                        e.edge = a.guide[i - 1].id != a.guide[i + 1].id;
                        for (U j = 0; j < spp; ++j)
                            e.k[j] = p.kernels[i * spp + j];
                        if (t && current.debug[i].history > 0) {
                            U q = i + U(std::round(a.guide[i].motion.x * 48));
                            e.previousResidual = logRGB(previous[q]) - logRGB(target[q]);
                            for (U j = 0; j < spp; ++j) {
                                e.k[j].history = previous[q];
                                e.k[j].historyLimit = current.debug[i].history * 2;
                            }
                        }
                        out.push_back(e);
                    }
                previous = std::move(current.hdr);
                target = std::move(a.target);
            }
        }
    return out;
}
namespace {
float step(cynnl::CpuNetwork &net, std::span<const Example> batch, Loss loss, bool update) {
    std::vector<float> x;
    for (auto &e : batch)
        for (U j = 0; j < e.count; ++j)
            x.insert(x.end(), e.k[j].features.begin(), e.k[j].features.end());
    U n = U(x.size() / 8);
    std::vector<float> p(3 * n), g(3 * n);
    net.infer(x, p, n, false);
    float value = 0;
    U offset = 0;
    for (auto &e : batch) {
        value += gradient(e, std::span(p).subspan(offset, 3 * e.count),
                          std::span(g).subspan(offset, 3 * e.count), loss);
        offset += 3 * e.count;
    }
    value /= batch.size();
    if (update) {
        auto r = net.trainStepFromOutputGrad(x, g, n, 0, 1.f / batch.size(), value);
        if (!r)
            throw std::runtime_error(r.status().message);
    }
    return value;
}
} // namespace
void train(const std::filesystem::path &path, Mode m) {
    auto data = examples(m, 0, 3), val = examples(m, 3, 4);
    std::ofstream report(path.string() + ".csv", std::ios::binary);
    report << "variant,width,steps,validation_loss\n";
    float best = INFINITY;
    for (int variant = 0; variant < 6; ++variant) {
        U width = variant == 1 ? 32 : 16;
        auto net = makeNetwork(width);
        Loss l;
        if (variant == 2)
            l.linear = 0;
        if (variant == 3)
            l.edge = 0;
        if (variant == 4)
            l.temporal = 0;
        if (variant == 5)
            l.log = 0;
        std::mt19937 rng(902);
        std::vector<Example> batch(96);
        for (U i = 1; i <= 180; ++i) {
            for (auto &e : batch)
                e = data[rng() % data.size()];
            auto weights = l;
            if (i <= 90) {
                weights.temporal = 0;
                for (auto &e : batch)
                    for (U j = 0; j < e.count; ++j)
                        e.k[j].historyLimit = 0;
            }
            step(net, batch, weights, true);
            if (i % 90 == 0) {
                float error = step(net, val, {}, false);
                report << variant << "," << width << "," << i << "," << error << "\n";
                if (variant <= 1 && error < best) {
                    best = error;
                    saveModel(path, m, net);
                }
            }
        }
    }
    auto check = loadModel(path, m);
    std::cout << path << " width " << check.config().mlp.hiddenWidth << " validation "
              << step(check, val, {}, false) << "\n";
    auto overfit = makeNetwork();
    std::vector<Example> tiny;
    for (auto &e : data)
        if (e.edge && tiny.size() < 24)
            tiny.push_back(e);
    float initial = step(overfit, tiny, {}, false);
    for (U i = 0; i < 80; i++)
        step(overfit, tiny, {}, true);
    std::cout << "tiny loss " << initial << " -> " << step(overfit, tiny, {}, false) << "\n";
}
} // namespace cyndof
