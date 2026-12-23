// SPDX-License-Identifier: MIT
#include <cyndl/quality.hpp>
#include "files.hpp"
#include <bit>
#include <fstream>
#include <stdexcept>
namespace cyndl {
namespace {
#include "shared.h"
#include "quality.h"
bool finite(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
void require(bool ok, const char* why) {
    if (!ok)
        throw std::invalid_argument(why);
}
std::array<float, 9> flatten(Radiance a) {
    return std::bit_cast<std::array<float, 9>>(a);
}
} // namespace
cynnl::NetworkConfig qualityNetwork(const QualityConfig& c, uint i) {
    require(i < c.count() && c.base.mode == Mode::OnlineLive, "Quality requires an OnlineLive configuration");
    auto n = networkConfig(c.base);
    require(!c.guided || c.separate, "Guided lighting requires split networks");
    require(!c.stableDiffuse || c.guided, "Stable diffuse requires guided lighting");
    n.encoding.inputDim = 15;
    n.encoding.slices.back().config = cynnl::EncodingConfig::makeIdentity(5);
    // Both networks share a packed input. Omit only the spherical harmonics
    // of the view in the diffuse network, including during replay and inference.
    if (c.stableDiffuse && i == 0)
        n.encoding.slices.erase(n.encoding.slices.begin() + 1);
    n.mlp.outputDim = c.separate ? (i == 0 && !c.guided ? 3 : 6) : 9;
    n.loss = cynnl::LossType::External;
    n.optimizer.learningRate = c.mlpRate;
    n.optimizer.encodingLearningRate = c.gridRate;
    n.ema.biasCorrectedWarmup = c.emaWarmup;
    n.seed = c.seed + uint64_t(i);
    return n;
}
std::array<float, 15> packQuality(const QualityConfig& c, const QualitySurface& s) {
    auto p = pack(c.base, s.g, {});
    std::array<float, 15> x;
    std::copy_n(p.begin(), 11, x.begin());
    x[11] = s.ior * .5f;
    x[12] = s.transmission;
    x[13] = s.coat;
    x[14] = s.subsurface;
    return x;
}
Radiance encodeTarget(const QualitySurface& s, Radiance a, bool logHDR) {
    return qTarget(s, a, logHDR);
}
Radiance decodeTarget(const QualitySurface& s, Radiance a, bool logHDR) {
    return qModulate(s, qDecodeLobes(a, logHDR));
}
Vec3 composite(const QualitySurface& s, Radiance a) {
    return s.g.emissive + qSum(a);
}
Vec3 guidedDiffuse(const QualitySurface& s, Vec3 direct, Vec3 indirect, IndirectGuide guide) {
    if (s.g.depth <= 0)
        return {};
    if (!finite(guide.incident) || !std::isfinite(guide.confidence))
        guide = {};
    return qGuidedDiffuse(s, direct, indirect, guide);
}
QualityModel::QualityModel(QualityConfig cfg) : cfg_(cfg) {
    for (uint i = 0; i < cfg.count(); ++i) {
        auto r = cynnl::CpuNetwork::create(qualityNetwork(cfg, i));
        if (!r)
            throw std::runtime_error(r.status().message);
        networks_.push_back(std::move(r).value());
    }
}
float QualityModel::train(std::span<const QualitySurface> g, std::span<const QualitySample> samples,
                          std::span<const Vec3> directDiffuse) {
    require(!frozen_ && !samples.empty() && samples.size() <= UINT32_MAX, "Frozen model or invalid batch");
    require(directDiffuse.size() == (cfg_.guided ? samples.size() : 0), "Wrong direct diffuse sample count");
    Vector<float> x, y[2];
    for (auto& a : samples) {
        require(a.pixel < g.size(), "Invalid training pixel");
        const auto& s = g[a.pixel];
        auto input = packQuality(cfg_, s);
        for (float f : input)
            require(std::isfinite(f), "Nonfinite input");
        for (float f : flatten(a.light))
            require(std::isfinite(f), "Nonfinite radiance");
        x.insert(x.end(), input.begin(), input.end());
        auto labels = qLabels(s, a.light, cfg_.logHDR);
        Vec3 indirect{};
        if (cfg_.guided) {
            const auto direct = directDiffuse[&a - samples.data()];
            require(finite(direct), "Nonfinite direct lighting");
            indirect = s.g.depth > 0 ? qSeparateDiffuse(s, a.light.diffuse, direct, cfg_.logHDR, labels)
                                     : rgb(-1.f);
            require(finite(indirect), "Nonfinite indirect target");
        }
        auto t = flatten(labels);
        for (float f : t)
            require(std::isfinite(f), "Nonfinite target");
        for (uint k = 0; k < 9; ++k)
            y[cfg_.separate && k >= 3].push_back(t[k]);
        if (cfg_.guided)
            y[0].insert(y[0].end(), {indirect.x, indirect.y, indirect.z});
    }
    float loss = 0;
    for (uint j = 0; j < cfg_.count(); ++j) {
        Vector<float> grad(y[j].size());
        networks_[j].infer(x, grad, uint(samples.size()), false);
        float squared = 0;
        for (size_t k = 0; k < grad.size(); ++k) {
            float t = y[j][k], z = grad[k];
            if (t >= 0)
                squared += (t - z) * (t - z);
            grad[k] = qGradient(z, t, cfg_.logHDR, cfg_.rawGradient) / float(grad.size());
        }
        auto r = networks_[j].trainStepFromOutputGrad(x, grad, uint(samples.size()), 0, 1.f,
                                                      squared / float(grad.size()));
        if (!r)
            throw std::runtime_error(r.status().message);
        loss += r.value();
    }
    return loss / cfg_.count();
}
Vector<Radiance> QualityModel::infer(std::span<const QualitySurface> g, std::span<const IndirectGuide> guide) const {
    require(!g.empty() && g.size() <= UINT32_MAX, "Invalid inference size");
    require(guide.empty() || (cfg_.guided && guide.size() == g.size()), "Wrong indirect guide count");
    Vector<float> x, y[2];
    for (auto& s : g) {
        auto a = packQuality(cfg_, s);
        x.insert(x.end(), a.begin(), a.end());
    }
    for (uint j = 0; j < cfg_.count(); ++j) {
        y[j].resize(g.size() * networks_[j].outputDim());
        networks_[j].infer(x, y[j], uint(g.size()), cfg_.base.ema);
    }
    Vector<Radiance> result(g.size());
    for (size_t i = 0; i < g.size(); ++i) {
        std::array<float, 9> t;
        std::copy_n(y[0].data() + i * networks_[0].outputDim(), networks_[0].outputDim(), t.begin());
        if (cfg_.separate)
            std::copy_n(y[1].data() + i * 6, 6, t.begin() + 3);
        auto r = qDecodeLobes(std::bit_cast<Radiance>(t), cfg_.logHDR);
        result[i] = qModulate(g[i], r);
        if (cfg_.guided) {
            auto k = i * 6 + 3;
            auto indirect = qDecode({y[0][k], y[0][k + 1], y[0][k + 2]}, cfg_.logHDR);
            result[i].diffuse = guidedDiffuse(g[i], r.diffuse, indirect, guide.empty() ? IndirectGuide{} : guide[i]);
        }
    }
    return result;
}
// Versions 3 (quality), 4 (guided) and 5 (stable diffuse) are inference snapshots.
namespace {
using Bytes = Vector<uint8_t>;
Bytes header(const QualityConfig& cfg) {
    Bytes b;
    auto word = [&](uint v) {
        for (int i = 0; i < 4; i++)
            b.push_back(uint8_t(v >> (8 * i)));
    };
    word(0x4c444e43);
    word(cfg.stableDiffuse ? 5 : cfg.guided ? 4 : 3);
    word(uint(cfg.base.preset));
    word(uint(cfg.base.mode));
    word(uint(cfg.base.contract) | (uint(cfg.base.ema) << 1) | (uint(cfg.separate) << 2) |
         (uint(cfg.logHDR) << 3));
    auto bounds = cfg.base.bounds;
    for (auto f :
         {bounds.lo.x, bounds.lo.y, bounds.lo.z, bounds.hi.x, bounds.hi.y, bounds.hi.z, cfg.base.emaDecay})
        word(std::bit_cast<uint>(f));
    word(uint(cfg.base.direction));
    word(cfg.seed);
    return b;
}
} // namespace
void QualityModel::save(const std::filesystem::path& path) const {
    auto bytes = header(cfg_);
    auto weights = [&](const auto& values) {
        for (float v : values) {
            auto h = cynnl::floatToHalfBits(v);
            require(std::isfinite(cynnl::halfBitsToFloat(h)), "Nonfinite weights");
            bytes.push_back(uint8_t(h));
            bytes.push_back(uint8_t(h >> 8));
        }
    };
    for (auto& n : networks_) {
        weights(cfg_.base.ema ? n.encEmaParams() : n.encMasterParams());
        weights(cfg_.base.ema ? n.mlpEmaParams() : n.mlpMasterParams());
    }
    auto crc = cynnl::crc32(bytes);
    for (int i = 0; i < 4; ++i)
        bytes.push_back(uint8_t(crc >> (8 * i)));
    require(detail::writeAtomic(path, bytes), "Cannot save quality weights");
}
QualityModel QualityModel::load(const std::filesystem::path& path, const QualityConfig& expected) {
    QualityModel q(expected);
    auto h = header(expected);
    size_t i = h.size(), len = i + 4;
    for (auto& n : q.networks_)
        len += 2 * (n.encMasterParams().size() + n.mlpMasterParams().size());
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(in.is_open(), "Cannot open quality weights");
    require(in.tellg() == std::streamoff(len), "Incompatible quality file length");
    Bytes b(len);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(b.data()), len);
    // The EMA decay only drives later training. It keeps its place in the header
    // for older readers, and any expected value loads.
    const size_t decay = 44;
    require(bool(in) && std::equal(h.begin(), h.begin() + decay, b.begin()) &&
                std::equal(h.begin() + decay + 4, h.end(), b.begin() + decay + 4),
            "Incompatible quality header");
    uint crc = cynnl::crc32({b.data(), len - 4});
    for (uint k = 0; k < 4; k++)
        require(b[len - 4 + k] == uint8_t(crc >> (8 * k)), "Quality CRC");
    auto weights = [&](auto& values) {
        for (float& v : values) {
            v = cynnl::halfBitsToFloat(uint16_t(b[i] | (uint(b[i + 1]) << 8)));
            i += 2;
            require(std::isfinite(v), "Nonfinite quality weight");
        }
    };
    for (auto& n : q.networks_) {
        weights(n.encMasterParams());
        weights(n.mlpMasterParams());
        n.encEmaParams() = n.encMasterParams();
        n.mlpEmaParams() = n.mlpMasterParams();
        n.syncDerivedWeights();
    }
    q.frozen_ = true;
    return q;
}
Bounds QualityModel::snapshotBounds(const std::filesystem::path& path) {
    std::array<uint8_t, 44> bytes{};
    std::ifstream in(path, std::ios::binary);
    require(in.is_open(), "Cannot open quality weights");
    in.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
    auto word = [&](uint i) {
        return bytes[4 * i] | uint(bytes[4 * i + 1]) << 8 | uint(bytes[4 * i + 2]) << 16 | uint(bytes[4 * i + 3]) << 24;
    };
    require(bool(in) && word(0) == 0x4c444e43 && word(1) >= 3 && word(1) <= 5, "Incompatible quality header");
    std::array<float, 6> b;
    for (uint i = 0; i < 6; ++i)
        b[i] = std::bit_cast<float>(word(5 + i));
    return {{b[0], b[1], b[2]}, {b[3], b[4], b[5]}};
}
QualityModel QualityModel::loadHybrid(const std::filesystem::path& path, const QualityConfig& expected,
                                      float mlpRate, float gridRate) {
    auto cfg = expected;
    // A trained EMA should not be 9/11 overwritten by the first fresh Adam step.
    cfg.emaWarmup = false;
    cfg.mlpRate = mlpRate;
    cfg.gridRate = gridRate;
    // The grids start from trained values. The plain gradient measured better there.
    cfg.rawGradient = false;
    auto model = load(path, cfg);
    model.frozen_ = false;
    return model;
}
QualityModel QualityModel::loadDecoder(const std::filesystem::path& path, const QualityConfig& expected) {
    auto source = expected;
    source.base.bounds = snapshotBounds(path);
    const auto trained = load(path, source);
    QualityModel model(expected);
    for (uint k = 0; k < expected.count(); ++k) {
        auto& n = model.networks_[k];
        n.mlpMasterParams() = trained.networks_[k].mlpMasterParams();
        n.mlpEmaParams() = n.mlpMasterParams();
        n.syncDerivedWeights();
    }
    return model;
}
} // namespace cyndl
