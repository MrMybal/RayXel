// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/container.hpp"
namespace cynm {
enum class BakeBackend { Auto, Cpu, Gpu };
struct BakeOptions {
    MaterialMode mode = MaterialMode::NeuralBrdf;
    Profile profile = Profile::Tiny;
    BakeBackend backend = BakeBackend::Auto;
    // steps = 0: 500 for a grid of 64 cells or less, then in proportion to the number of cells (8 000 for
    // 256). With fewer samples (steps x batchSize) per cell, a fine grid stays empty and detail is lost.
    uint32_t steps = 0, batchSize = 128, validationSamples = 256;
    uint64_t seed = 42;
    bool qat = false;
    // Cells per uv period of the finest grid level (see standardGridResolution), a multiple of 8 from 16
    // to 1024. 0: the one the material asks for, MaterialSource::gridResolution(). Each doubling takes four
    // times the memory and the bake time, for about the same evaluation time.
    uint32_t gridResolution = 0;
};
// Optional borrowed accelerator. No Vulkan types are exposed in this CPU header.
class TrainingBackend {
  public:
    virtual ~TrainingBackend() = default;
    virtual Status begin(const cynnl::CpuNetwork &, uint32_t maxBatch) = 0;
    virtual Status step(std::span<const float>, std::span<const float>, uint32_t) = 0;
    virtual Status finish(cynnl::CpuNetwork &) = 0;
    virtual float lastLoss() const { return 0; }
};
QualityReport measureQuality(const MaterialAsset &, const MaterialSource &, uint32_t samples = 256,
                             uint64_t seed = 1234);
// MaterialSource::envelope(), or the envelope that fits evaluate() best: what rises above it is lost.
Guide fitEnvelope(const MaterialSource &, uint64_t seed = 42);
Guide fitSamplingGuide(const MaterialSource &, uint64_t seed = 42);
// Bakes one of the ReferenceMaterial or the host's own MaterialSource. NeuralParametric needs
// MaterialSource::evaluateParameters (Unsupported without it); a source that returns a value that is
// not finite is refused (InvalidArgument).
Result<MaterialAsset> distill(const MaterialSource &, const BakeOptions & = {},
                              TrainingBackend *gpu = nullptr);
} // namespace cynm
