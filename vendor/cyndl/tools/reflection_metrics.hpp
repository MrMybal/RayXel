// SPDX-License-Identifier: MIT
#pragma once
#include "lab.hpp"

namespace lab::reflection {
// RGB8 PNG with uncompressed deflate blocks. Identical transfer to lab::dump.
inline void png(const std::filesystem::path& path, Extent e, const Image& data) {
    using Bytes = Vector<uint8_t>;
    ensure(data.size() == e.count(), "Image size");
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("\x89PNG\r\n\x1a\n", 8);
    auto be = [](Bytes& b, uint n) {
        for (int i = 24; i >= 0; i -= 8)
            b.push_back(uint8_t(n >> i));
    };
    auto chunk = [&](const char* name, const Bytes& body) {
        Bytes c;
        be(c, uint(body.size()));
        c.insert(c.end(), name, name + 4);
        c.insert(c.end(), body.begin(), body.end());
        be(c, cynnl::crc32({c.data() + 4, c.size() - 4}));
        out.write(reinterpret_cast<const char*>(c.data()), c.size());
    };
    Bytes h;
    be(h, e.width);
    be(h, e.height);
    h.insert(h.end(), {8, 2, 0, 0, 0});
    chunk("IHDR", h);
    Bytes raw;
    raw.reserve(e.count() * 3 + e.height);
    for (uint i = 0; i < data.size(); ++i) {
        if (i % e.width == 0)
            raw.push_back(0);
        auto c = tone(data[i].litHDR);
        for (float f : {c.x, c.y, c.z})
            raw.push_back(uint8_t(std::lround(255 * f)));
    }
    Bytes z{0x78, 0x01};
    uint a = 1, b = 0;
    for (size_t offset = 0; offset < raw.size();) {
        uint length = uint(std::min<size_t>(65535, raw.size() - offset));
        z.insert(z.end(), {uint8_t(offset + length == raw.size()), uint8_t(length), uint8_t(length >> 8),
                           uint8_t(~length), uint8_t((~length) >> 8)});
        for (uint i = 0; i < length; ++i) {
            auto v = raw[offset++];
            z.push_back(v);
            a = (a + v) % 65521u;
            b = (b + a) % 65521u;
        }
    }
    be(z, (b << 16) | a);
    chunk("IDAT", z);
    chunk("IEND", {});
    out.close();
}

struct Position {
    double x = 0, y = 0;
};
struct Stats {
    double rmse = 0, local = 0, p95 = 0;
    Position peak;
};
struct Region {
    const char* name;
    Vector<uint> pixels, local;
    Stats reference;
    static float luminance(const Pixel& p) {
        float y = dot(p.litHDR, {.2126f, .7152f, .0722f});
        ensure(std::isfinite(y), "Non-finite luminance");
        return y;
    }
    Stats measure(const Image& image, const Image& gt, uint width) const {
        Stats stats;
        Vector<float> luma;
        luma.reserve(pixels.size());
        auto error = [&](uint i) {
            auto d = image[i].litHDR - gt[i].litHDR;
            double e = dot(d, d);
            ensure(std::isfinite(e), "Non-finite HDR error");
            return e;
        };
        for (auto i : pixels) {
            stats.rmse += error(i);
            luma.push_back(luminance(image[i]));
        }
        stats.rmse = std::sqrt(stats.rmse / (3. * pixels.size()));
        auto index = pixels[std::max_element(luma.begin(), luma.end()) - luma.begin()];
        stats.peak = {double(index % width), double(index / width)};
        auto p = luma.begin() + ((luma.size() * 95 + 99) / 100 - 1);
        std::nth_element(luma.begin(), p, luma.end());
        stats.p95 = *p;
        for (auto i : local)
            stats.local += error(i);
        if (!local.empty())
            stats.local = std::sqrt(stats.local / (3. * local.size()));
        return stats;
    }
};
// Rebuild masks from current primary hits; never reuse screen rectangles.
inline std::array<Region, 3> regions(const Vector<GBuffer>& g, const Image& gt, uint width) {
    std::array<Region, 3> masks{{{"sphere"}, {"panel"}, {"walls"}}};
    for (uint i = 0; i < g.size(); ++i) {
        const auto& s = g[i];
        if (s.depth <= 0)
            continue;
        if (s.metallic > .5f) {
            if (s.position.x > 0)
                masks[0].pixels.push_back(i);
            else if (s.normal.z > .999f)
                masks[1].pixels.push_back(i);
        } else if (std::abs(s.position.x) > 2.99f || s.position.z < -2.99f)
            masks[2].pixels.push_back(i);
    }
    for (auto& mask : masks) {
        ensure(!mask.pixels.empty(), "Missing validation region");
        mask.reference = mask.measure(gt, gt, width);
        auto peak = mask.reference.peak;
        for (uint i : mask.pixels) {
            double dx = double(i % width) - peak.x, dy = double(i / width) - peak.y;
            if (dx * dx + dy * dy <= 64)
                mask.local.push_back(i);
        }
    }
    return masks;
}
} // namespace lab::reflection
