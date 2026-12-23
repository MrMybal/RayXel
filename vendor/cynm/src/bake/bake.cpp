// SPDX-License-Identifier: MIT
#include "cynm/bake/bake.hpp"
namespace cynm {
namespace {
// Incident directions come from the guide; lobe samples that leave the hemisphere carry no BRDF
// value, so they are redrawn (a cosine sample after 8 misses keeps the loop bounded).
SurfaceSample randomSample(cynnl::Rng &r, const Guide &g) {
    SurfaceSample s;
    s.uv = {r.nextUniform01(), r.nextUniform01()};
    s.lod = 3 * r.nextUniform01();
    s.wo = cosineHemisphere({r.nextUniform01(), r.nextUniform01()});
    for (int attempt = 0; attempt < 8; attempt++) {
        auto v = sampleGuide(g, s.wo, r.nextUniform01(), {r.nextUniform01(), r.nextUniform01()});
        if (v.aboveSurface && v.wi.z > 0) {
            s.wi = v.wi;
            return s;
        }
    }
    s.wi = cosineHemisphere({r.nextUniform01(), r.nextUniform01()});
    return s;
}
// What the network learns at `s`: 14 packed parameters (Mode 1) or the BRDF divided by its envelope
// (Mode 2), not clamped: above 1, the envelope is too low. False when Mode 1 has no parameters.
bool target(const MaterialSource &ref, MaterialMode mode, const Guide &envelope, const SurfaceSample &s,
            float *out) {
    if (mode == MaterialMode::NeuralParametric) {
        const auto p = ref.evaluateParameters(s.uv, s.lod, s.wo);
        if (!p)
            return false;
        const auto packed = packParameters(*p);
        std::copy(packed.begin(), packed.end(), out);
        return true;
    }
    const float e = evalEnvelope(envelope, s.wi, s.wo);
    const Vec3 m = e > 0 ? ref.evaluate(s) / e : Vec3{};
    out[0] = m.x;
    out[1] = m.y;
    out[2] = m.z;
    return true;
}
float psnr(double mse, double peak) {
    return float(10 * std::log10(std::max(peak * peak, 1e-12) / std::max(mse, 1e-12)));
}
// QualityReport::detail. Draws from a generator of its own: the other measures keep their samples.
void measureDetail(QualityReport &q, const MaterialAsset &a, const MaterialSource &ref, uint64_t seed) {
    constexpr uint32_t points = 2048, views = 4;
    const uint32_t id = inputDimension(a.mode), od = outputDimension(a.mode);
    std::vector<float> inputs(size_t(points) * id), outputs(size_t(points) * od), targets(outputs.size());
    cynnl::Rng rng(seed);
    double error = 0, variance = 0; // summed over the output channels, averaged over uv and views
    for (uint32_t view = 0; view < views; view++) {
        SurfaceSample s = randomSample(rng, a.samplingGuide);
        s.lod = 0;
        for (uint32_t i = 0; i < points; i++) {
            s.uv = {rng.nextUniform01(), rng.nextUniform01()};
            const auto f = makeFeatures(a.mode, s);
            std::copy_n(f.begin(), id, inputs.begin() + size_t(i) * id);
            if (!target(ref, a.mode, a.guide, s, targets.data() + size_t(i) * od))
                return;
        }
        a.network.infer(inputs, outputs, points);
        for (uint32_t j = 0; j < od; j++) {
            double sum = 0, squares = 0, errorSum = 0, errorSquares = 0;
            for (uint32_t i = 0; i < points; i++) {
                const double t = targets[size_t(i) * od + j], e = saturate(outputs[size_t(i) * od + j]) - t;
                sum += t;
                squares += t * t;
                errorSum += e;
                errorSquares += e * e;
            }
            variance += (squares / points - (sum / points) * (sum / points)) / views;
            error += (errorSquares / points - (errorSum / points) * (errorSum / points)) / views;
        }
    }
    // Below a standard deviation of 0.001 (a quarter of an 8-bit step) there is no detail to reproduce.
    q.detail = variance > 1e-6 ? float(1 - error / variance) : 1.f;
    q.detailSamples = points * views;
}
// The BRDF of a material on directions that cover every roughness, for the two fits below.
struct Observation {
    SurfaceSample s;
    Vec3 value;
    float weight; // of an estimate of the integral of f cos(theta) over wi, averaged over uv, lod and wo
};
std::vector<Observation> observe(const MaterialSource &ref, uint64_t seed) {
    constexpr uint32_t count = 4096;
    constexpr Guide lobes[] = {{.05f, .12f, 0, .2f}, {.05f, .25f, 0, .2f}, {.05f, .45f, 0, .2f}, {.05f, .75f, 0, .2f}};
    std::vector<Observation> data;
    data.reserve(count);
    cynnl::Rng rng(seed);
    for (uint32_t i = 0; i < count; i++) {
        SurfaceSample s;
        s.uv = {rng.nextUniform01(), rng.nextUniform01()};
        s.lod = 3 * rng.nextUniform01();
        s.wo = cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()});
        const auto wi = sampleGuide(lobes[i % 4], s.wo, rng.nextUniform01(), {rng.nextUniform01(), rng.nextUniform01()});
        if (!wi.aboveSurface || wi.wi.z <= 0)
            continue;
        s.wi = wi.wi;
        float pdf = 0;
        for (const Guide &g : lobes)
            pdf += guidePdf(g, s.wi, s.wo) / 4;
        data.push_back({s, ref.evaluate(s), s.wi.z / (pdf * count)});
    }
    return data;
}
std::array<float, 3> channels(Vec3 v) {
    return {v.x, v.y, v.z};
}
// How far the modulation f / envelope is from a constant color, and how much of it is above 1, which is
// lost: the closer the envelope is to the shape of the BRDF, the less the network has to learn.
double envelopeCost(const std::vector<Observation> &data, const Guide &g) {
    double sum = 0, first[3] = {}, second[3] = {}, above = 0;
    for (const auto &x : data) {
        const float e = evalEnvelope(g, x.s.wi, x.s.wo);
        const double w = double(x.weight) * e;
        sum += w;
        const auto f = channels(x.value);
        for (int j = 0; j < 3; j++) {
            const double m = f[j] / e, kept = std::min(m, 1.);
            first[j] += w * kept;
            second[j] += w * kept * kept;
            above += w * (m - kept) * (m - kept);
        }
    }
    double cost = above;
    for (int j = 0; j < 3; j++)
        cost += second[j] - first[j] * first[j] / sum;
    return cost;
}
// A coarse grid, then random steps that shrink, on the four values at once: they depend on each other.
Guide fitEnvelope(const std::vector<Observation> &data, uint64_t seed) {
    Guide best{1, .4f, 0, .2f};
    if (data.empty())
        return best;
    double bestCost = envelopeCost(data, best);
    auto keep = [&](Guide g) {
        g = sanitize(g);
        const double cost = envelopeCost(data, g);
        if (cost < bestCost) {
            bestCost = cost;
            best = g;
        }
    };
    for (float diffuse : {.8f, .6f, .45f, .3f, .2f, .1f, .05f})
        for (float rough : {.12f, .2f, .3f, .4f, .55f, .75f, 1.f})
            for (float coat : {0.f, .1f, .25f})
                for (float coatRough : {.12f, .2f, .35f})
                    if (coat > 0 || coatRough == .2f)
                        keep({diffuse, rough, coat, coatRough});
    cynnl::Rng rng(seed);
    constexpr int steps = 1000;
    for (int i = 0; i < steps; i++) {
        const float size = .4f * std::pow(.03f, float(i) / steps);
        auto step = [&] { return size * (2 * rng.nextUniform01() - 1); };
        Guide g = best;
        g.diffuseWeight *= 1 + step();
        g.specRoughness *= 1 + step();
        g.coatWeight += .5f * step();
        g.coatRoughness *= 1 + step();
        keep(g);
    }
    return best;
}
// Analytic fallback of a material that only has a BRDF. evalPbr is affine in the albedo: for each
// metallic and roughness, the best albedo is a linear least squares fit.
PbrParameters fitFallback(const std::vector<Observation> &data, const Guide &envelope) {
    PbrParameters best;
    double bestError = 1e300;
    for (float metallic : {0.f, 1.f})
        for (float rough : {.15f, .25f, .35f, .5f, .7f, .9f}) {
            PbrParameters black, white;
            black.metallic = white.metallic = metallic;
            black.roughnessX = black.roughnessY = white.roughnessX = white.roughnessY = rough;
            black.albedo = Vec3(0);
            white.albedo = Vec3(1);
            double fb[3] = {}, ff[3] = {}, bb = 0;
            for (const auto &x : data) {
                const float base = evalPbr(black, x.s.wi, x.s.wo).x, slope = evalPbr(white, x.s.wi, x.s.wo).x - base;
                const double w = x.weight / evalEnvelope(envelope, x.s.wi, x.s.wo);
                const auto f = channels(x.value);
                bb += w * slope * slope;
                for (int j = 0; j < 3; j++) {
                    fb[j] += w * slope * (f[j] - base);
                    ff[j] += w * (f[j] - base) * (f[j] - base);
                }
            }
            double error = 0;
            float albedo[3];
            for (int j = 0; j < 3; j++) {
                const double a = std::clamp(bb > 0 ? fb[j] / bb : 0., 0., 1.);
                albedo[j] = float(a);
                error += ff[j] - 2 * a * fb[j] + a * a * bb;
            }
            if (error < bestError) {
                bestError = error;
                best = white;
                best.albedo = {albedo[0], albedo[1], albedo[2]};
            }
        }
    return best;
}
} // namespace
QualityReport measureQuality(const MaterialAsset &a, const MaterialSource &ref, uint32_t samples,
                             uint64_t seed) {
    QualityReport q;
    q.validationSamples = samples;
    if (samples == 0)
        return q;
    CpuNeuralMaterial m(a);
    cynnl::Rng rng(seed);
    double mse = 0, rel = 0;
    // PSNR uses a unit peak on bounded quantities: the packed parameters in Mode 1, the [0,1] modulation
    // (BRDF divided by its fixed envelope) in Mode 2. Raw BRDF values have heavy specular tails, so their
    // MSE and observed peak both drifted with the validation sample count. Relative MSE stays on the BRDF.
    constexpr double peak = 1;
    for (uint32_t i = 0; i < samples; i++) {
        auto s = randomSample(rng, a.samplingGuide);
        if (a.mode == MaterialMode::NeuralParametric) {
            std::array<float, 14> t;
            if (!target(ref, a.mode, a.guide, s, t.data()))
                return {}; // nothing to compare with: validationSamples = 0
            auto p = packParameters(m.evalParametric(s.uv, s.lod, s.wo));
            for (size_t j = 0; j < p.size(); j++) {
                double e = p[j] - t[j];
                mse += e * e / 14;
                rel += e * e / (.01 + t[j] * t[j]) / 14;
            }
        } else {
            Vec3 t = ref.evaluate(s), v = m.evalBrdf(s), e = v - t;
            // Both in units of the asset's envelope: what the reference has above it counts as an error.
            const float envelope = evalEnvelope(a.guide, s.wi, s.wo);
            if (envelope > 0) {
                Vec3 em = v * (1 / envelope) - t * (1 / envelope);
                mse += dot(em, em) / 3;
            }
            rel += dot(e, e) / (.01 + dot(t, t));
            std::swap(s.wi, s.wo);
            q.maxReciprocityError = std::max(q.maxReciprocityError, maxComponent(abs(v - m.evalBrdf(s))));
        }
    }
    q.psnr = psnr(mse / samples, peak);
    q.relativeMse = float(rel / samples);
    // Importance-sampled furnace over independent UV/LoD/outgoing configurations.
    for (uint32_t j = 0; j < 12; j++) {
        SurfaceSample s = randomSample(rng, a.samplingGuide);
        Vec3 energy{};
        constexpr uint32_t n = 2048;
        for (uint32_t i = 0; i < n; i++) {
            auto v = sampleGuide(a.samplingGuide, s.wo, rng.nextUniform01(),
                                 {rng.nextUniform01(), rng.nextUniform01()});
            if (v.aboveSurface && v.pdf > 0) {
                s.wi = v.wi;
                energy = energy + m.evalBrdf(s) * (s.wi.z / (v.pdf * n));
            }
        }
        q.maxDirectionalAlbedo = std::max(q.maxDirectionalAlbedo, maxComponent(energy));
    }
    measureDetail(q, a, ref, seed + 1);
    return q;
}
Guide fitEnvelope(const MaterialSource &ref, uint64_t seed) {
    const auto given = ref.envelope();
    return given ? sanitize(*given) : fitEnvelope(observe(ref, seed), seed);
}
static Guide fitSamplingGuide(const MaterialSource &ref, const Guide &envelope, uint64_t seed) {
    // Minimize an independent MC estimate of integral |f cos(theta)|^2 / p.
    // The conservative BRDF envelope is fixed; this affects variance only.
    struct Event {
        SurfaceSample s;
        float magnitude;
    };
    std::vector<Event> data;
    data.reserve(1024);
    cynnl::Rng rng(seed);
    for (uint32_t i = 0; i < 1024; i++) {
        SurfaceSample s = randomSample(rng, envelope);
        s.wi = cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()});
        Vec3 value = ref.evaluate(s);
        data.push_back({s, dot(value, value) * s.wi.z * pi});
    }
    Guide best = envelope;
    double bestScore = 1e300;
    for (float diffuse : {.1f, .2f, .4f, .6f, .8f})
        for (float coat : {0.f, .1f, .2f})
            for (float scale : {.8f, 1.f, 1.25f}) {
                Guide g = sanitize({diffuse, envelope.specRoughness * scale, coat, envelope.coatRoughness});
                double score = 0;
                for (auto &x : data)
                    score += x.magnitude / std::max(1e-8f, guidePdf(g, x.s.wi, x.s.wo));
                if (score < bestScore) {
                    bestScore = score;
                    best = g;
                }
            }
    return best;
}
Guide fitSamplingGuide(const MaterialSource &ref, uint64_t seed) {
    return fitSamplingGuide(ref, fitEnvelope(ref, seed), seed);
}
Result<MaterialAsset> distill(const MaterialSource &ref, const BakeOptions &o, TrainingBackend *gpu) {
    if (o.batchSize == 0 || o.batchSize > 65536 || o.validationSamples == 0 ||
        o.validationSamples > 1000000 || uint32_t(o.profile) > 2 ||
        (o.mode != MaterialMode::NeuralBrdf && o.mode != MaterialMode::NeuralParametric))
        return Status::error(StatusCode::InvalidArgument, "Invalid bake configuration");
    bool useGpu = o.backend == BakeBackend::Gpu || (o.backend == BakeBackend::Auto && gpu);
    if (useGpu && !gpu)
        return Status::error(StatusCode::Unsupported,
                             "GPU backend unavailable; provide a TrainingBackend or select cpu");
    const uint32_t grid = o.gridResolution ? o.gridResolution : ref.gridResolution();
    if (!validGridResolution(grid))
        return Status::error(StatusCode::InvalidArgument, "The grid resolution must be a multiple of 8 from 16 to 1024");
    // As many samples per cell whatever the resolution.
    const uint32_t steps = o.steps ? o.steps : std::max(500u, 500 * grid / 64 * grid / 64);
    const bool hasParameters = ref.evaluateParameters({.5f, .5f}, 0, {0, 0, 1}).has_value();
    if (o.mode == MaterialMode::NeuralParametric && !hasParameters)
        return Status::error(StatusCode::Unsupported,
                             "NeuralParametric needs a material with evaluateParameters; use NeuralBrdf");
    const auto notFinite = [] {
        return Status::error(StatusCode::InvalidArgument, "The material returned a value that is not finite");
    };
    auto created = cynnl::CpuNetwork::create(networkConfig(o.mode, o.profile, o.seed, o.qat, grid));
    if (!created)
        return created.status();
    MaterialAsset a;
    a.mode = o.mode;
    a.profile = o.profile;
    a.network = std::move(created.value());
    a.guide = fitEnvelope(ref, o.seed + 17);
    a.samplingGuide = fitSamplingGuide(ref, a.guide, o.seed + 9);
    cynnl::Rng rng(o.seed);
    if (hasParameters) {
        // Fit a stable material fallback by averaging a stratified UV/LoD/view set.
        std::array<float, 14> avg{}, v{};
        for (int i = 0; i < 256; i++) {
            auto s = randomSample(rng, a.guide);
            if (!target(ref, MaterialMode::NeuralParametric, a.guide, s, v.data()))
                return Status::error(StatusCode::InvalidArgument, "evaluateParameters gave no value for some uv");
            for (size_t j = 0; j < v.size(); j++)
                avg[j] += v[j] / 256;
        }
        a.fallback = unpackParameters(avg.data());
    } else
        a.fallback = fitFallback(observe(ref, o.seed + 17), a.guide);
    float initial = measureQuality(a, ref, o.validationSamples, o.seed + 1).psnr;
    if (useGpu) {
        auto st = gpu->begin(a.network, o.batchSize);
        if (!st)
            return st;
    }
    std::vector<float> inputs(size_t(o.batchSize) * inputDimension(o.mode)),
        targets(size_t(o.batchSize) * outputDimension(o.mode));
    float loss = 0;
    for (uint32_t step = 0; step < steps; step++) {
        for (uint32_t i = 0; i < o.batchSize; i++) {
            auto s = randomSample(rng, a.samplingGuide);
            auto f = makeFeatures(o.mode, s);
            std::copy_n(f.begin(), inputDimension(o.mode),
                        inputs.begin() + size_t(i) * inputDimension(o.mode));
            const uint32_t od = outputDimension(o.mode);
            float *t = targets.data() + size_t(i) * od;
            if (!target(ref, o.mode, a.guide, s, t))
                return Status::error(StatusCode::InvalidArgument, "evaluateParameters gave no value for some uv");
            for (uint32_t j = 0; j < od; j++) {
                if (!std::isfinite(t[j]))
                    return notFinite();
                t[j] = saturate(t[j]); // both modes decode to [0, 1]
            }
        }
        if (useGpu) {
            auto st = gpu->step(inputs, targets, o.batchSize);
            if (!st)
                return st;
        } else
            loss = a.network.trainStep(inputs, targets, o.batchSize);
        if (!std::isfinite(loss))
            return Status::error(StatusCode::OutOfRange, "Non-finite training loss");
    }
    if (useGpu) {
        auto st = gpu->finish(a.network);
        if (!st)
            return st;
        loss = gpu->lastLoss();
        if (!std::isfinite(loss))
            return Status::error(StatusCode::OutOfRange, "Non-finite GPU training loss");
    }
    a.network.syncDerivedWeights();
    a.quality = measureQuality(a, ref, o.validationSamples, o.seed + 1);
    a.quality.initialPsnr = initial;
    a.quality.finalLoss = loss;
    if (!std::isfinite(a.quality.psnr) || !std::isfinite(a.quality.detail) || !std::isfinite(a.quality.relativeMse))
        return notFinite();
    return a;
}
} // namespace cynm
