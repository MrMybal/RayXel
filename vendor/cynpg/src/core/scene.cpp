// SPDX-License-Identifier: MIT
#include <cynnl/core/thread_pool.hpp>
#include <cynpg/core/scene.hpp>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace cynpg::scene {
namespace {
constexpr float rayEpsilon = 1e-4f;
constexpr float lightArea = .3f; // x=.35, y=[1.6,1.9], z=[-.5,.5]
Vec3 lightPoint(Rng& rng) {
    float u = rng.uniform(), v = rng.uniform();
    return {.35f, 1.6f + .3f * u, -.5f + v};
}
float lightPdf(Vec3 p, Vec3 wi, float distance) {
    return wi.x < 0 && p.x > .35f ? distance * distance / (lightArea * (-wi.x)) : 0;
}
Vec3 directLight(const DoorScene& scene, const Hit& hit, const VmfMixture* guide, float alpha,
                 Rng& rng) {
    Vec3 target = lightPoint(rng);
    if (scene.analyticLight)
        target = {.35f, 1.75f, 0};
    Vec3 delta = target - hit.position;
    float dist = std::sqrt(dot(delta, delta));
    Vec3 wi = delta / dist;
    const float cos = std::max(0.f, dot(hit.normal, wi));
    const float pLight = lightPdf(hit.position, wi, dist);
    if (cos <= 0 || pLight <= 0)
        return {};
    auto occ = intersect(scene, hit.position + hit.normal * rayEpsilon, wi);
    if (!occ.light || occ.distance < dist - 2 * rayEpsilon)
        return {};
    if (scene.analyticLight)
        return hit.albedo * scene.emission * (cos * (-wi.x) / (float(pi) * dist * dist));
    float p = cosineHemispherePdf(hit.normal, wi);
    if (guide) {
        // The alpha that cynpgSampleGuidedMis uses, or the two halves of the MIS disagree on the
        // density.
        alpha = defensiveAlpha(alpha);
        p = (1 - alpha) * p + alpha * float(cynpgEvalVmfMixturePdf(*guide, wi));
    }
    return hit.albedo * scene.emission * (cos / float(pi) / (pLight + p));
}
Vec3 trace(const DoorScene& scene, Vec3 origin, Vec3 direction, Rng& rng, uint32_t depth,
           float previousPdf, Vec3 previousPosition, const VmfMixture* guide, float alpha,
           TrainingSample* sample) {
    const Hit hit = intersect(scene, origin, direction);
    if (!hit.found)
        return {};
    if (hit.light) {
        if (direction.x >= 0 || scene.analyticLight)
            return {}; // emitter faces +X
        const float pl = depth ? lightPdf(previousPosition, direction,
                                          std::sqrt(dot(hit.position - previousPosition,
                                                        hit.position - previousPosition)))
                               : 0;
        return scene.emission * (depth ? previousPdf / (previousPdf + pl) : 1.f);
    }
    const Vec3 direct = directLight(scene, hit, guide, alpha, rng);
    const float survival = depth >= 3 ? .8f : 1.f;
    if (rng.uniform() > survival)
        return direct;
    DirectionSample s =
        guide ? cynpgSampleGuidedMis(
                    *guide, [&](Rng& r) { return sampleCosineHemisphere(hit.normal, r); },
                    [&](Vec3 d) { return cosineHemispherePdf(hit.normal, d); }, alpha, rng)
              : sampleCosineHemisphere(hit.normal, rng);
    Vec3 li{};
    const float cos = std::max(0.f, dot(hit.normal, s.direction));
    if (cos > 0 && s.pdf > 0)
        li = trace(scene, hit.position + hit.normal * rayEpsilon, s.direction, rng, depth + 1,
                   s.pdf, hit.position, nullptr, alpha, nullptr);
    if (sample)
        *sample = {{hit.position, 0, hit.normal, 1}, s.direction, s.pdf, li, {}};
    return direct + hit.albedo * li * (cos / (float(pi) * s.pdf * survival));
}
} // namespace
Hit intersect(const DoorScene& s, Vec3 o, Vec3 d) {
    Hit best;
    auto plane = [&](uint32_t axis, float value, Vec3 n, Vec3 color, bool partition, bool light) {
        const float da = axis == 0   ? d.x
                         : axis == 1 ? d.y
                                     : d.z,
                    oa = axis == 0   ? o.x
                         : axis == 1 ? o.y
                                     : o.z;
        if (std::abs(da) < 1e-8f)
            return;
        const float t = (value - oa) / da;
        if (t <= rayEpsilon * .5f || t >= best.distance)
            return;
        const Vec3 p = o + d * t;
        if (p.x < -2.00001f || p.x > 2.00001f || p.y < -.00001f || p.y > 2.00001f ||
            p.z < -1.00001f || p.z > 1.00001f)
            return;
        if (partition && p.y > s.doorBottom && p.y < s.doorTop &&
            std::abs(p.z - s.doorCenter) < s.doorWidth * .5f)
            return;
        if (light && (p.y < 1.6f || p.y > 1.9f || std::abs(p.z) > .5f))
            return;
        if (partition || light)
            n = da > 0 ? Vec3{-1, 0, 0} : Vec3{1, 0, 0};
        if (p.x < 0 || (partition && da > 0))
            color = color * .25f;
        best = {p, n, color, t, light, true};
    };
    plane(0, -2, {1, 0, 0}, {.7f, .25f, .2f}, false, false);
    plane(0, 2, {-1, 0, 0}, {.72f, .72f, .72f}, false, false);
    plane(1, 0, {0, 1, 0}, {.65f, .65f, .65f}, false, false);
    plane(1, 2, {0, -1, 0}, {.7f, .7f, .7f}, false, false);
    plane(2, -1, {0, 0, 1}, {.65f, .68f, .75f}, false, false);
    plane(2, 1, {0, 0, -1}, {.65f, .68f, .75f}, false, false);
    plane(0, 0, {}, {.7f, .7f, .7f}, true, false);
    plane(0, .35f, {}, {}, false, true);
    return best;
}
GuideQuery cameraQuery(const DoorScene& s, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    Vec3 eye{-.35f, 1, .75f}, forward = normalize({-1, -.15f, -.35f}),
                              right = normalize(cross(forward, {0, 1, 0})),
                              up = cross(right, forward);
    const float sx = (2 * (x + .5f) / w - 1) * .65f * float(w) / h,
                sy = (1 - 2 * (y + .5f) / h) * .65f;
    auto hit = intersect(s, eye, normalize(forward + right * sx + up * sy));
    return {hit.position, 0, hit.normal, 1};
}
std::vector<GuideQuery> cameraQueries(const DoorScene& s, uint32_t w, uint32_t h) {
    std::vector<GuideQuery> q(size_t(w) * h);
    cynnl::parallelFor(
        uint32_t(q.size()),
        [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t i = begin; i < end; ++i)
                q[i] = cameraQuery(s, i % w, i / w, w, h);
        },
        256);
    return q;
}
RenderResult render(const DoorScene& s, const RenderConfig& c, std::span<const VmfMixture> guides,
                    uint32_t cap) {
    if (!c.width || !c.height || !c.spp ||
        (!guides.empty() && guides.size() != size_t(c.width) * c.height))
        throw std::invalid_argument("invalid render dimensions or guide count");
    RenderResult r;
    r.image = {c.width, c.height, std::vector<Vec3>(size_t(c.width) * c.height)};
    const auto queries = cameraQueries(s, c.width, c.height);
    r.samples.resize(std::min<size_t>(cap, queries.size()));
    // Pixels are independent (one decorrelated RNG stream each, identical to the GPU kernel), so
    // the result does not depend on the thread count or the partitioning.
    auto pixel = [&](uint32_t i) {
        Rng rng(Rng::streamSeed(i, c.seed));
        Vec3 sum{};
        const auto& q = queries[i];
        const VmfMixture* g = guides.empty() ? nullptr : &guides[i];
        // The camera is deterministic, so the exact first surface is reused.
        for (uint32_t j = 0; j < c.spp; ++j) {
            Vec3 origin = q.position + q.normal * rayEpsilon, direction = -q.normal;
            // Reconstruct the first hit from the other side of a tiny normal offset.
            TrainingSample sample;
            Vec3 value = trace(s, origin, direction, rng, 0, 0, {}, g, c.alpha,
                               i < r.samples.size() && j == 0 ? &sample : nullptr);
            sum = sum + value;
            if (i < r.samples.size() && j == 0)
                r.samples[i] = sample;
        }
        r.image.pixels[i] = sum / float(c.spp);
    };
    cynnl::parallelFor(
        uint32_t(queries.size()),
        [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t i = begin; i < end; ++i)
                pixel(i);
        },
        16);
    return r;
}
double relativeMse(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.pixels.size() != b.pixels.size())
        throw std::invalid_argument("image dimensions differ");
    double e = 0, energy = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i) {
        Vec3 d = a.pixels[i] - b.pixels[i];
        e += dot(d, d);
        energy += dot(b.pixels[i], b.pixels[i]);
    }
    return e / std::max(energy, 1e-30);
}
double psnr(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.pixels.size() != b.pixels.size() ||
        a.pixels.empty())
        throw std::invalid_argument("PSNR requires nonempty images with matching dimensions");
    double peak = 0;
    for (auto p : b.pixels)
        peak = std::max({peak, double(p.x), double(p.y), double(p.z)});
    double e = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i) {
        auto d = a.pixels[i] - b.pixels[i];
        e += dot(d, d);
    }
    return 10 *
           std::log10(std::max(peak * peak, 1e-30) / std::max(e / (3 * a.pixels.size()), 1e-30));
}
void writePpm(const std::filesystem::path& path, const Image& image, float exposure) {
    if (image.pixels.size() != size_t(image.width) * image.height)
        throw std::invalid_argument("PPM image size does not match its dimensions");
    std::vector<unsigned char> bytes(image.pixels.size() * 3);
    for (size_t i = 0; i < image.pixels.size(); ++i) {
        const Vec3 p = image.pixels[i];
        const float rgb[3] = {p.x, p.y, p.z};
        for (size_t k = 0; k < 3; ++k) {
            float c = std::max(0.f, rgb[k] * exposure); // NaN -> 0
            c = c / (1 + c);                            // Reinhard, then gamma 2.2
            bytes[3 * i + k] = static_cast<unsigned char>(
                std::clamp(std::pow(c, 1 / 2.2f) * 255 + .5f, 0.f, 255.f));
        }
    }
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot create PPM");
    out << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    if (!out)
        throw std::runtime_error("failed writing PPM");
}
} // namespace cynpg::scene
