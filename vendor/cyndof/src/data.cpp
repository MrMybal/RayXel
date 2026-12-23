#include <cyndof/train/data.hpp>
#include "files.hpp"
#include <bit>
namespace cyndof {
namespace {
U hash(U v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}
float rnd(U v) { return (hash(v) >> 8) * 0x1p-24f; }
struct Ray {
    RGB rgb;
    float z;
};
Ray trace(float x, float y, float shift, float tilt, U scene, float rn, float rf, Vec2 uv) {
    float xf = x + shift + uv.x * rn + tilt * (y - 24);
    float yf = y + uv.y * rn;
    if (std::abs(xf - 22 - scene % 4) < .8f + .17f * (scene % 3) ||
        (xf > 12 && xf < 16 && yf > 13 && yf < 32) ||
        (scene % 2 && std::abs(yf - 24) < .65f && xf > 24 && xf < 38))
        return {{.16f, .42f, .29f}, 1};
    float u = x + shift * .2f + rf * uv.x, v = y + rf * uv.y;
    RGB bg{.032f, .046f, .075f};
    for (int k = 0; k < 6; k++) {
        float dx = u - (11 + 5 * k + scene % 3), dy = v - (13 + (7 * k + 3 * scene) % 22);
        if (dx * dx + dy * dy < 1.6f + (scene % 3) * .65f)
            return {(k % 2 ? RGB{17, 8, 2} : RGB{3, 11, 23}) * (1 + scene * .09f), 5};
    }
    return {bg, 5};
}
} // namespace
Capture miniature(U scene, U frame, U spp, U ref, U seed) {
    if (!(spp == 1 || spp == 2 || spp == 4) || !ref || ref > 1024)
        throw std::invalid_argument("miniature");
    constexpr U w = 48, h = 48, n = w * h;
    Capture a;
    a.frame = {w, h, scene, frame};
    a.scene = scene;
    a.seed = seed;
    a.spp = spp;
    a.lens = {frame < 3 ? 1.f : frame == 3 ? 1.55f : 5.f, .122f + .012f * scene, 1.05f, 7};
    float shift = std::min(frame, 3u) * (.44f + .065f * scene), tilt = (float(scene % 3) - 1) * .056f;
    float rn = a.lens.coc(1, h), rf = a.lens.coc(5, h);
    for (U i = 0; i < n; ++i) {
        float x = i % w + .5f, y = i / w + .5f;
        auto at = [&](Vec2 uv) { return trace(x, y, shift, tilt, scene, rn, rf, uv); };
        auto center = at({});
        float mv = frame > 0 && frame <= 3 ? (.44f + .065f * scene) / center.z / w : 0;
        a.guide.push_back({center.z, {mv, 0}, U(center.z), {}, true});
        a.sharp.push_back(center.rgb);
        RGB mean{};
        for (U j = 0; j < spp; ++j) {
            U key = seed + hash(i + frame * n + scene * 32 * n) + j * 2;
            auto uv = a.lens.sample(rnd(key), rnd(key + 1));
            auto r = at(uv);
            mean = mean + r.rgb;
            a.samples.push_back({r.rgb, r.z, {.5f, .5f}, uv, j, 1});
        }
        a.raw.push_back(mean / float(spp));
        RGB sum{};
        float a0 = rnd(seed ^ hash(i + 41001)), b0 = rnd(seed ^ hash(i + 95031));
        for (U j = 0; j < ref; ++j) {
            float phi = j * .61803398875f + a0;
            sum = sum + at(a.lens.sample(phi - std::floor(phi), (j + b0) / ref)).rgb;
        }
        a.target.push_back(sum / float(ref));
    }
    return a;
}
// Packed little endian capture. Planes have lengths derived from the validated dimensions.
struct Header {
    U magic = 0x31464e43, w, h, view, frame, spp, scene, seed, bounces, flags;
    float exposure;
    LensParams lens;
    Vec2 jitter, previous;
};
static_assert(sizeof(Header) == 84 && std::endian::native == std::endian::little);
void writeCapture(const std::filesystem::path &path, const Capture &a) {
    auto f = a.frame;
    U n = f.width * f.height;
    Header h{0x31464e43, f.width,
             f.height,   f.view,
             f.frame,    a.spp,
             a.scene,    a.seed,
             a.bounces,  U(!a.sharp.empty()) | 2u * U(!a.target.empty()) | 4u * U(!a.guide.empty()),
             f.exposure, a.lens,
             f.jitter,   f.previousJitter};
    if (!n || f.width > 16384 || f.height > 16384 || (a.spp != 1 && a.spp != 2 && a.spp != 4) ||
        n > 8400000 / a.spp || a.raw.size() != n || a.samples.size() != size_t(n) * a.spp ||
        (!a.sharp.empty() && a.sharp.size() != n) || (!a.target.empty() && a.target.size() != n) ||
        (!a.guide.empty() && a.guide.size() != n))
        throw std::invalid_argument("capture size");
    detail::replaceFile(path, "capture", [&](std::ofstream &out) {
        auto put = [&](auto &v) {
            if (v.size())
                out.write((const char *)v.data(), v.size() * sizeof(v[0]));
        };
        out.write((char *)&h, sizeof h);
        put(a.raw);
        put(a.samples);
        put(a.sharp);
        put(a.target);
        for (auto g : a.guide) {
            const float row[] = {g.z,        g.motion.x, g.motion.y, std::bit_cast<float>(g.id),
                                 g.normal.r, g.normal.g, g.normal.b, float(g.reliable)};
            out.write((const char *)row, 32);
        }
    });
}
Capture readCapture(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    Header h{};
    if (!in.read((char *)&h, sizeof h) || h.magic != 0x31464e43 || !h.w || !h.h || h.w > 16384 ||
        h.h > 16384 || (h.spp != 1 && h.spp != 2 && h.spp != 4) || h.w * h.h > 8400000 / h.spp || h.flags > 7)
        throw std::runtime_error("capture header");
    U n = h.w * h.h;
    Capture a;
    a.frame = {h.w, h.h, h.view, h.frame, h.exposure, h.jitter, h.previous};
    a.lens = h.lens;
    a.scene = h.scene;
    a.spp = h.spp;
    a.seed = h.seed;
    a.bounces = h.bounces;
    auto get = [&](auto &v, U count) {
        v.resize(count);
        in.read((char *)v.data(), count * sizeof(v[0]));
    };
    get(a.raw, n);
    get(a.samples, n * h.spp);
    if (h.flags & 1)
        get(a.sharp, n);
    if (h.flags & 2)
        get(a.target, n);
    if (h.flags & 4)
        for (U i = 0; i < n; ++i) {
            float row[8]{};
            in.read((char *)row, sizeof row);
            a.guide.push_back(
                {row[0], {row[1], row[2]}, std::bit_cast<U>(row[3]), {row[4], row[5], row[6]}, row[7] != 0});
        }
    if (!in || in.peek() != EOF)
        throw std::runtime_error("capture length");
    return a;
}
} // namespace cyndof
