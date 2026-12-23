// SPDX-License-Identifier: MIT
#include <cyndl/core.hpp>
#include <cynnl/version.hpp>
#include <stdexcept>

static_assert(CYNNL_VERSION >= 400 && CYNNL_VERSION < 500, "CyNDL requires CyNNL 0.4.x");
namespace cyndl {
namespace {
#include "shared.h"
template <class T> T checked(cynnl::Result<T> r) {
    if (!r)
        throw std::runtime_error(r.status().message);
    return std::move(r).value();
}
uint anchor(uint i, Extent low, Extent full, uint s) {
    return std::min(full.height - 1, i / low.width * s + s / 2) * full.width +
           std::min(full.width - 1, i % low.width * s + s / 2);
}
void put(float* f, Vec3 v) {
    f[0] = v.x;
    f[1] = v.y;
    f[2] = v.z;
}
bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
} // namespace
uint Extent::count() const {
    if (!width || !height || width > 65535 || height > 65535 || uint64_t(width) * height > 0x7fffffffu)
        throw std::invalid_argument("Invalid image dimensions");
    return width * height;
}
Extent reduced(Extent size, Resolution scale) {
    size.count();
    uint s = uint(scale);
    if (s != 1 && s != 2 && s != 4)
        throw std::invalid_argument("Unknown resolution");
    return {(size.width + s - 1) / s, (size.height + s - 1) / s};
}
cynnl::NetworkConfig networkConfig(const Config& c) {
    using E = cynnl::EncodingConfig;
    Vec3 d = c.bounds.hi - c.bounds.lo;
    if (!finite(c.bounds.lo) || !finite(d) || std::min({d.x, d.y, d.z}) <= 0 || uint(c.preset) > 2 ||
        uint(c.mode) > 1 || uint(c.direction) > 1 || !(c.emaDecay >= 0 && c.emaDecay < 1))
        throw std::invalid_argument("Invalid CyNDL configuration");
    bool lite = c.preset == Preset::Lite, ultra = c.preset == Preset::Ultra;
    bool cond = c.mode == Mode::BakedConditioned;
    uint p = uint(c.preset);
    std::vector<cynnl::EncodingSlice> slices{
        {0, E::makeHashGrid3D(8 + 2 * p, 2, 8, 1.5f, 13 + p)},
        {3, E::makeSphericalHarmonics(lite ? 2 : 3)},
        {6, lite ? E::makeIdentity(3) : E::makeSphericalHarmonics(ultra ? 3 : 2)},
        {9, E::makeOneBlob(1, ultra ? 8 : 4)},
        {10, E::makeIdentity(cond ? 9 : 1)}};
    cynnl::NetworkConfig n;
    n.encoding = E::makeComposite(cond ? 19 : 11, std::move(slices), true);
    n.mlp.hiddenWidth = lite ? 32 : 64;
    n.mlp.hiddenLayers = 2 + p;
    n.mlp.outputDim = 6;
    n.mlp.outputActivation = cynnl::Activation::Softplus;
    n.mlp.outputLayerInitScale = .4f;
    n.optimizer.learningRate = cond ? .004f : .009f;
    n.optimizer.encodingLearningRate = .02f;
    n.optimizer.epsilon = 1e-8f;
    n.optimizer.lossScale = 32;
    n.loss = cynnl::LossType::RelativeL2;
    n.lossEpsilon = .08f;
    n.ema = {c.ema, c.emaDecay, true};
    return n;
}
std::array<float, 19> pack(const Config& c, const GBuffer& g, const LightCond& l) {
    Vec3 p = unitBox(g.position, c.bounds, c.contract);
    auto direction = lightingDirection(g, uint(c.direction));
    return {p.x,
            p.y,
            p.z,
            direction.x,
            direction.y,
            direction.z,
            g.normal.x,
            g.normal.y,
            g.normal.z,
            saturate(g.roughness),
            saturate(g.metallic),
            l.sunDir.x,
            l.sunDir.y,
            l.sunDir.z,
            l.timeOfDay,
            l.lamps[0],
            l.lamps[1],
            l.lamps[2],
            l.lamps[3]};
}
Vec3 fresnel(const GBuffer& g) {
    return schlick(g);
}
Pixel compose(const GBuffer& g, Lobes b, float t) {
    return shade(g, b, t);
}

namespace {
// Calls use(index, weights) for the four low-resolution points around pixel i.
template <class F>
void aroundPixel(uint i, Extent size, Extent ls, uint s, std::span<const GBuffer> g, F&& use) {
    float x = (float(i % size.width) - s / 2) / s, y = (float(i / size.width) - s / 2) / s;
    int ix = int(floor(x)), iy = int(floor(y));
    for (int j = 0; j < 4; ++j) {
        int u = ix + (j & 1), v = iy + (j >> 1);
        uint k = std::clamp(v, 0, int(ls.height) - 1) * ls.width + std::clamp(u, 0, int(ls.width) - 1);
        float area = (1 - abs(x - u)) * (1 - abs(y - v));
        use(k, bilateralWeights(g[i], g[anchor(k, ls, size, s)], area));
    }
}
} // namespace
Vector<uint> thinPixels(Extent size, std::span<const GBuffer> g, Resolution scale) {
    const Extent ls = reduced(size, scale);
    const uint n = size.count(), s = uint(scale);
    if (g.size() != n)
        throw std::invalid_argument("G-buffer size mismatch");
    Vector<uint> list;
    if (s == 1)
        return list;
    Vector<uint8_t> thin(n);
    cynnl::parallelFor(n, [&](uint begin, uint end, uint) {
        for (uint i = begin; i < end; ++i)
            if (g[i].depth > 0) {
                float sum = 0;
                aroundPixel(i, size, ls, s, g, [&](uint, Vec3 w) { sum += w.x; });
                thin[i] = unanchored(sum);
            }
    });
    for (uint i = 0; i < n; ++i)
        if (thin[i])
            list.push_back(i);
    return list;
}
namespace {
Frame composeFrame(Extent size, std::span<const GBuffer> g, std::span<const Lobes> low,
                   std::span<const uint> thin, const RenderOptions& opt) {
    Extent ls = reduced(size, opt.resolution);
    uint n = size.count(), s = uint(opt.resolution);
    if (g.size() != n || low.size() != ls.count() + thin.size() ||
        (!opt.hybridDirectSunMask.empty() && opt.hybridDirectSunMask.size() != n))
        throw std::invalid_argument("Invalid reconstruction buffers");
    Frame result;
    result.pixels.resize(n);
    if (opt.split)
        result.split.resize(n);
    cynnl::parallelFor(n, [&](uint begin, uint end, uint) {
        for (uint i = begin; i < end; ++i) {
            Lobes b{};
            if (g[i].depth > 0) {
                if (s == 1)
                    b = low[i];
                else {
                    float sumD = 0, sumS = 0;
                    aroundPixel(i, size, ls, s, g, [&](uint k, Vec3 w) {
                        b.diffuseIncident = b.diffuseIncident + low[k].diffuseIncident * w.x;
                        b.specularRadiance = b.specularRadiance + low[k].specularRadiance * w.y;
                        sumD += w.x;
                        sumS += w.y;
                    });
                    if (unanchored(sumD))
                        b = low[ls.count() + (std::lower_bound(thin.begin(), thin.end(), i) - thin.begin())];
                    else {
                        b.diffuseIncident = b.diffuseIncident / max(sumD, 1e-12f);
                        b.specularRadiance = b.specularRadiance / max(sumS, 1e-12f);
                    }
                }
                if (!opt.hybridDirectSunMask.empty())
                    b = correctSun(b, opt.hybridDirectSunMask[i]);
            }
            if (opt.split)
                result.split[i] = b;
            result.pixels[i] = shade(g[i], b, opt.mirrorRoughnessThreshold);
        }
    });
    return result;
}
} // namespace
Frame reconstruct(Extent size, std::span<const GBuffer> g, std::span<const Lobes> low,
                  const RenderOptions& opt) {
    return composeFrame(size, g, low, thinPixels(size, g, opt.resolution), opt);
}
CpuNdlSession::CpuNdlSession(Config c)
    : cfg_(c), net_(checked(cynnl::CpuNetwork::create(networkConfig(c)))) {}
float CpuNdlSession::train(std::span<const Sample> batch) {
    if (frozen_)
        throw std::logic_error("Weights are frozen");
    if (batch.empty() || batch.size() > UINT32_MAX)
        throw std::invalid_argument("Invalid batch");
    uint d = net_.inputDim();
    Vector<float> x(batch.size() * d), y(batch.size() * 6);
    for (size_t i = 0; i < batch.size(); ++i) {
        auto a = pack(cfg_, batch[i].surface, batch[i].light);
        const auto& target = batch[i].target;
        if (!finite(target.diffuseIncident) || !finite(target.specularRadiance) ||
            !std::all_of(a.begin(), a.begin() + d, [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("Non-finite training sample");
        std::copy_n(a.data(), d, x.data() + i * d);
        put(y.data() + i * 6, batch[i].target.diffuseIncident);
        put(y.data() + i * 6 + 3, batch[i].target.specularRadiance);
    }
    return checked(net_.tryTrainStep(x, y, uint(batch.size())));
}
Frame CpuNdlSession::renderLighting(Extent size, std::span<const GBuffer> g, const LightCond& l,
                                    const RenderOptions& opt) const {
    Extent ls = reduced(size, opt.resolution);
    const auto thin = thinPixels(size, g, opt.resolution);
    const uint d = net_.inputDim(), points = ls.count(), n = points + uint(thin.size());
    Vector<Lobes> low(n);
    auto ws = checked(cynnl::CpuInferWorkspace::create(net_, std::min(n, 8192u)));
    auto st = net_.inferChunked(
        [&](uint64_t first, uint count, std::span<float> x) {
            for (uint i = 0; i < count; ++i) {
                const uint k = uint(first) + i;
                const uint pixel = k < points ? anchor(k, ls, size, uint(opt.resolution)) : thin[k - points];
                auto a = pack(cfg_, g[pixel], l);
                std::copy_n(a.data(), d, x.data() + i * d);
            }
        },
        [&](uint64_t first, uint count, std::span<const float> y) {
            for (uint i = 0; i < count; ++i) {
                auto p = y.data() + i * 6;
                low[first + i] = {{p[0], p[1], p[2]}, {p[3], p[4], p[5]}};
            }
        },
        n, ws, cfg_.ema);
    if (!st)
        throw std::runtime_error(st.message);
    return composeFrame(size, g, low, thin, opt);
}
} // namespace cyndl
