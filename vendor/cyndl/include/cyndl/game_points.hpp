// SPDX-License-Identifier: MIT
#pragma once
#include "quality.hpp"
#include <bit>
#include <cstddef>
#include <ostream>
#include <stdexcept>

namespace cyndl {
// CyNDL-Game-1, little endian, one record per measured sample.
// The image pixel is not the sample ordinal, even when both counts coincide.
struct GamePoint {
    QualitySurface surface;
    QualitySample sample;
    Vec3 direct;
};
static_assert(std::is_trivially_copyable_v<GamePoint> && sizeof(GamePoint) == 192 &&
              offsetof(GamePoint, sample) == 140 && offsetof(GamePoint, direct) == 180);

inline void writeGameBlock(std::ostream& out, std::span<const QualitySurface> image,
                           std::span<const QualitySample> samples, std::span<const Vec3> direct) {
    static_assert(std::endian::native == std::endian::little);
    if (samples.empty() || samples.size() > 65536 || direct.size() != samples.size())
        throw std::invalid_argument("Invalid Game block or direct count");
    for (auto& sample : samples)
        if (sample.pixel >= image.size())
            throw std::invalid_argument("Invalid Game pixel");
    for (size_t i = 0; i < samples.size(); ++i) {
        const GamePoint point{image[samples[i].pixel], samples[i], direct[i]};
        out.write(reinterpret_cast<const char*>(&point), sizeof(point));
    }
    if (!out)
        throw std::runtime_error("Cannot write Game block");
}
} // namespace cyndl
