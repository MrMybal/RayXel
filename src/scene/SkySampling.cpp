#include "rayxel/scene/Lights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>

namespace rayxel::scene {
namespace {

// The table stays small next to the picture: a sun of half a degree still covers a cell of its own.
constexpr u32 kMaxColumns = 1024u, kMaxRows = 512u;
// Standard deviation of the sky, relative to its mean, that is worth a shadow ray per path vertex. Measured:
// 0.17 (a plain gradient) loses a quarter of the efficiency, 0.39 (a wide dim glow) doubles it.
constexpr f64 kMinContrast = 0.25;

std::array<f32, 65536> makeHalfTable() {
    std::array<f32, 65536> table{};
    for (u32 h = 0; h < 32768u; ++h) { // negative values, infinities and NaN bring no light
        const u32 exponent = h >> 10u, mantissa = h & 1023u;
        if (exponent == 31u) continue;
        table[h] = std::ldexp(f32(exponent ? 1024u + mantissa : mantissa), int(std::max(exponent, 1u)) - 25);
    }
    return table;
}

// Texels of a cell and its two neighbours, weighted by what bilinear filtering spreads over the cell.
template <class Get>
f32 filteredSum(u32 first, u32 last, Get get) { // first <= last, get accepts first - 1 and last + 1
    f32 sum = 0.0f;
    for (u32 i = first; i <= last; ++i) sum += get(i64(i));
    return sum + 0.125f * (get(i64(first) - 1) + get(i64(last) + 1) - get(i64(first)) - get(i64(last)));
}

} // namespace

std::shared_ptr<const SkySampling> makeSkySampling(std::span<const u8> rgba16f, u32 width, u32 height) {
    if (width == 0u || height == 0u || rgba16f.size() / 8u / width < height) return nullptr;
    static const auto half = makeHalfTable();
    auto sky = std::make_shared<SkySampling>();
    const u32 columns = sky->columns = std::min(width, kMaxColumns);
    const u32 rows = sky->rows = std::min(height, kMaxRows);

    std::vector<f32> luminance(width), lines(std::size_t(columns) * height);
    for (u32 y = 0; y < height; ++y) {
        const u8* texel = rgba16f.data() + std::size_t(y) * width * 8u;
        for (u32 x = 0; x < width; ++x, texel += 8) {
            u16 rgb[3];
            std::memcpy(rgb, texel, sizeof(rgb));
            luminance[x] = 0.2126f * half[rgb[0]] + 0.7152f * half[rgb[1]] + 0.0722f * half[rgb[2]];
        }
        for (u32 c = 0; c < columns; ++c)
            lines[std::size_t(y) * columns + c] =
                filteredSum(u32(u64(c) * width / columns), u32(u64(c + 1u) * width / columns) - 1u,
                            [&](i64 x) { return luminance[std::size_t((x + width) % width)]; });
    }

    const std::size_t count = std::size_t(columns) * rows;
    std::vector<f64> weight(count);
    std::vector<f64> steradians(rows); // of one cell of each row
    f64 total = 0.0;
    for (u32 r = 0; r < rows; ++r) {
        const u32 first = u32(u64(r) * height / rows), last = u32(u64(r + 1u) * height / rows) - 1u;
        steradians[r] = 2.0 * std::numbers::pi / columns *
                        (std::cos(std::numbers::pi * r / rows) - std::cos(std::numbers::pi * (r + 1u) / rows));
        for (u32 c = 0; c < columns; ++c) {
            const f32 sum = filteredSum(first, last, [&](i64 y) {
                return lines[std::size_t(std::clamp<i64>(y, 0, i64(height) - 1)) * columns + c];
            });
            const u32 texels = (last - first + 1u) * (u32(u64(c + 1u) * width / columns) - u32(u64(c) * width / columns));
            total += (weight[std::size_t(r) * columns + c] = std::max(0.0f, sum) / texels) * steradians[r];
        }
    }

    // The rays that leave the surfaces already find the average sky well. Aim only at what exceeds it:
    // both kinds of samples are weighted together, so nothing is lost.
    const f64 mean = total / (4.0 * std::numbers::pi);
    f64 excess = 0.0, variance = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const f64 above = weight[i] - mean, solid = steradians[i / columns];
        variance += above * above * solid;
        excess += (weight[i] = std::max(0.0, above) * solid);
    }
    variance /= 4.0 * std::numbers::pi;
    if (!(excess > 0.0 && variance > kMinContrast * kMinContrast * mean * mean)) return nullptr;

    // Alias table: one cell in constant time, whatever the size.
    sky->cells.resize(count);
    std::vector<u32> small, large;
    u32 brightest = 0u;
    for (std::size_t i = 0; i < count; ++i) {
        sky->cells[i].pdf = f32(weight[i] / (excess * steradians[i / columns]));
        if (weight[i] > weight[brightest]) brightest = u32(i);
        weight[i] *= f64(count) / excess;
        (weight[i] < 1.0 ? small : large).push_back(u32(i));
    }
    while (!small.empty() && !large.empty()) {
        const u32 low = small.back(), high = large.back();
        small.pop_back();
        sky->cells[low].keep = f32(weight[low]);
        sky->cells[low].alias = high;
        weight[high] -= 1.0 - weight[low];
        if (weight[high] < 1.0) {
            large.pop_back();
            small.push_back(high);
        }
    }
    for (u32 i : small) // left by rounding: full cells, or empty ones that must never be drawn
        if (!(sky->cells[i].pdf > 0.0f)) sky->cells[i].keep = 0.0f, sky->cells[i].alias = brightest;
    return sky;
}

} // namespace rayxel::scene
