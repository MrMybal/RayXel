#pragma once
#include <cyndof/core/session.hpp>
namespace cyndof {
struct Capture {
    FrameDesc frame;
    LensParams lens;
    U spp = 0, scene = 0, seed = 0, bounces = 1;
    std::vector<Guide> guide;
    std::vector<RGB> sharp, target, raw;
    std::vector<LensSample> samples;
    Inputs inputs(Mode m) const { return {frame, lens, m, guide, sharp, samples, spp}; }
};
Capture miniature(U scene, U frame, U spp, U reference = 256, U seed = 711);
void writeCapture(const std::filesystem::path &, const Capture &);
Capture readCapture(const std::filesystem::path &);
} // namespace cyndof
