// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyncc/core/records.hpp"
#include "cyncc/core/types.hpp"
#include "cynnl/core/config.hpp"

#include <cstdint>

namespace cyncc {

// Scalable quality / performance presets for CyNCC:
//   Ultra    : HashGrid3D(12L x 2F, base=16, T=2^15) + SH2(n) -> MLP 3x64
//   Balanced : HashGrid3D(10L x 2F, base=16, T=2^14) + SH2(n) -> MLP 2x32
//   Lite     : HashGrid3D( 8L x 2F, base=16, T=2^13) + Id3(n) -> MLP 2x16
enum class NccPreset : uint8_t {
    Ultra = 0,
    Balanced = 1,
    Lite = 2
};

[[nodiscard]] const char* presetName(NccPreset preset) noexcept;

// Configuration of the multi-scale spatial hash-grid photon density estimator
// and explicit negative sampler (ResolveCausticTargets).
struct NccDensityConfig {
    // Slots of the fine and coarse (2x) hash tables, powers of two. makePresetConfig() sizes them for its
    // box with recommendedTableSize(): do the same after a change of the box or of fineCellSize.
    uint32_t fineTableSize = 65536u;
    uint32_t coarseTableSize = 32768u;
    float fineCellSize = 0.025f;           // Fine voxel size in scene units (r_eff = s / sqrt(pi))
    uint32_t minFinePhotons = 4u;          // Below this count, blend smoothly toward 2x coarse cell
    float maxIrradianceClamp = 64.0f;      // Anti-firefly clamp on estimated E_hat (per channel)
    uint32_t maxTrainSamples = 65536u;     // Pool capacity written by ResolveCausticTargets
    uint32_t targetNegativeSamples = 8192u;// Target count of explicit zero-irradiance negative samples
    uint32_t boundaryNegativesPerCell = 2u;// Empty tangent-plane neighbor samples per occupied caustic cell
    float negativeTargetFloor = 0.0f;      // Exact 0.0 for linear output; e.g. 3e-4 if using Softplus/SafeExp
};

struct NccConfig {
    NccPreset preset = NccPreset::Balanced;
    NccSpaceParams space{};
    NccDensityConfig density{};

    // HashGrid3D encoding overrides (populated from preset by makePresetConfig)
    uint32_t hashLevels = 10u;
    uint32_t hashFeaturesPerLevel = 2u;
    uint32_t hashBaseResolution = 16u;
    float hashPerLevelScale = 1.44f;
    uint32_t log2HashmapSize = 14u; // T = 2^log2HashmapSize
    bool useSphericalHarmonicsNormal = true; // true: SH2(n) (4 dims), false: Id3(n) (3 dims)

    // MLP overrides
    uint32_t hiddenLayers = 2u;
    uint32_t hiddenWidth = 32u;
    cynnl::Activation hiddenActivation = cynnl::Activation::LeakyReLU; // Prevents dying neurons on moving caustics
    cynnl::Activation outputActivation = cynnl::Activation::Softplus;  // Smooth HDR output with <1e-3 zero floor (SafeExp also supported)
    float softplusBeta = 1.0f;       // Used when outputActivation == Softplus
    float safeExpMaxLog = 6.0f;      // Used when outputActivation == SafeExp
    float outputLayerInitScale = 0.25f;

    // Online training hyperparameters (CyNNL 0.4.0 RelativeL2 + Adam + EMA)
    cynnl::LossType lossType = cynnl::LossType::RelativeL2;
    float lossEpsilon = 1e-2f;
    float learningRate = 1.5e-2f;
    float encodingLearningRate = 2.0e-2f;
    float weightDecay = 1e-6f;
    float adamBeta1 = 0.85f;
    float adamBeta2 = 0.88f;         // Responsive online Adam moments for dynamic caustics & water waves
    bool useEma = true;
    float emaDecay = 0.90f;          // Responsive EMA for moving waves/objects without flicker
    bool emaBiasCorrectedWarmup = true;

    uint32_t trainBatchSize = 16384u; // Samples per CyNNL train step
    uint32_t trainStepsPerFrame = 2u; // 1 to 2 steps/frame online
    uint64_t seed = 1337ull;
};

[[nodiscard]] NccConfig makePresetConfig(NccPreset preset, const NccSpaceParams& space = {}) noexcept;
// Slots of a photon hash table with cells of `cellSize` (coarse table: twice fineCellSize) that is at most
// 60 % full when the largest face of the box is lit everywhere. From 32768 to 262144: a power of two.
[[nodiscard]] uint32_t recommendedTableSize(const NccSpaceParams& space, float cellSize) noexcept;
[[nodiscard]] Status validateNccConfig(const NccConfig& cfg);
[[nodiscard]] cynnl::NetworkConfig buildNetworkConfig(const NccConfig& cfg);

} // namespace cyncc
