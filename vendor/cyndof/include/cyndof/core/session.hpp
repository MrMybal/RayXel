#pragma once
#include "optics.hpp"
#include <cynnl/core/network.hpp>
#include <array>
#include <span>
#include <optional>

namespace cyndof {
enum class Mode : U { Off, Realtime, Sampled };
struct FrameDesc {
    U width = 0, height = 0, view = 0, frame = 0;
    float exposure = 1;
    Vec2 jitter{}, previousJitter{};
    bool cut = false, temporal = true, strict = false;
    U outputWidth = 0, outputHeight = 0;
};
struct Guide {
    float z = 0; // 0 unavailable, +inf sky
    Vec2 motion{};
    U id = 0;
    RGB normal{};
    bool reliable = false;
};
struct LensSample {
    RGB rgb{};
    float z = 0;
    Vec2 subpixel{}, lens{};
    U index = 0;
    float weight = 1; // statistical weight, radiance already divided by sampling PDF
};
static_assert(sizeof(LensSample) == 40);
struct Inputs {
    FrameDesc frame;
    LensParams lens;
    Mode mode = Mode::Realtime;
    std::span<const Guide> guides;
    std::span<const RGB> sharp;
    std::span<const LensSample> samples; // packed pixel-major, fixed count
    U spp = 0;
};
struct Debug {
    float coc = 0, coverage = 0, history = 0, confidence = 0;
    U count = 0;
    float nearHistory = 0, farHistory = 0;
};
struct Outputs {
    std::vector<RGB> hdr;
    std::vector<Debug> debug;
    bool neural = false;
    std::string status;
    size_t persistentBytes = 0, temporaryBytes = 0;
};
using Features = std::array<float, 8>;
using Prediction = std::array<float, 3>;
struct Kernel {
    RGB base, alternate, foreground, history;
    float coverage, historyLimit;
    Features features;
};
struct Decoded {
    RGB rgb;
    float alpha, temporal;
};
Decoded decode(const Kernel &, Prediction);
struct Prepared {
    std::vector<Kernel> kernels;
    std::vector<RGB> raw;
    std::vector<float> coc;
    // Dominant source on each side of the focal plane, UINT32_MAX means no support.
    std::vector<std::array<U, 2>> sources;
};
Prepared prepare(const Inputs &);
cynnl::CpuNetwork makeNetwork(U width = 16);
void saveModel(const std::filesystem::path &, Mode, const cynnl::CpuNetwork &);
cynnl::CpuNetwork loadModel(const std::filesystem::path &, Mode);
class CpuSession {
    std::optional<cynnl::CpuNetwork> net;
    Mode model = Mode::Off, prior = Mode::Off;
    std::string reason = "analytic";
    FrameDesc last{};
    LensParams optics{};
    U lastSpp = 0;
    std::vector<Guide> guide;
    struct Layer {
        RGB rgb{};
        U source = UINT32_MAX;
    };
    std::vector<Layer> history;
    std::vector<float> radius;

  public:
    bool load(const std::filesystem::path &, Mode);
    Mode active() const { return model; }
    void reset();
    Outputs process(const Inputs &, bool diagnostics = false);
};
} // namespace cyndof
