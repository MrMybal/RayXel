// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/types.hpp"

#include "cynnl/core/config.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>

namespace cybssrdf {

// 96-byte POD metadata stored inside .cybssrdf files.
struct CybssrdfMetadata {
    uint32_t featureDim = kFeatureDim;
    uint32_t outputDim = kOutputDim;
    uint32_t numLobes = kNumLobes;
    uint32_t trainSteps = 0u;

    DecodeConstants decode{};

    float finalLoss = 0.0f;
    float finalNll = 0.0f;
    float finalFrontRelL2 = 0.0f;
    float finalBackRelL2 = 0.0f;

    OpticalParams referenceMaterial{};            // information only, not used by the evaluation
    float unitsPerMeter = kDefaultUnitsPerMeter;  // unit of referenceMaterial; 0 in older files, read as metres
    uint32_t reserved[3] = {};
};
static_assert(sizeof(CybssrdfMetadata) == 96, "CybssrdfMetadata must be 96 bytes");

// Builds the canonical CyNNL 0.4.0 NetworkConfig for a given ModelPreset.
// Uses Identity(16) encoding, SiLU hidden activation, linear output head (dim 16), LossType::External
// (for host-supplied NLL + RelativeL2 + energy gradients via split forward/backward).
[[nodiscard]] cynnl::NetworkConfig makePresetNetworkConfig(ModelPreset preset,
                                                           uint64_t seed = 42ull,
                                                           float learningRate = 3e-3f) noexcept;

// Accepts the networks every backend can evaluate: Identity encoding of the 16 features, hidden width 16, 32
// or 48, 16 outputs. The inline Slang evaluator works in 48-wide arrays and would write past them otherwise.
// BssrdfModel::fromNetwork, deserializeModel and vk::VkBssrdfSession::create apply it.
[[nodiscard]] Status validateBssrdfNetwork(const cynnl::NetworkConfig& cfg);

// Owns a trained (or freshly initialized) CyBSSRDF neural model + metadata.
class BssrdfModel {
public:
    BssrdfModel() = default;

    [[nodiscard]] static Result<BssrdfModel> create(ModelPreset preset,
                                                    MaterialPreset material = MaterialPreset::Universal,
                                                    uint64_t seed = 42ull,
                                                    float learningRate = 3e-3f);

    [[nodiscard]] static Result<BssrdfModel> fromNetwork(cynnl::CpuNetwork network,
                                                         ModelPreset preset,
                                                         MaterialPreset material,
                                                         const CybssrdfMetadata& metadata);

    [[nodiscard]] bool valid() const noexcept { return hasNetwork_; }
    [[nodiscard]] ModelPreset preset() const noexcept { return preset_; }
    [[nodiscard]] MaterialPreset material() const noexcept { return material_; }
    [[nodiscard]] const CybssrdfMetadata& metadata() const noexcept { return metadata_; }
    [[nodiscard]] CybssrdfMetadata& metadata() noexcept { return metadata_; }

    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return network_; }
    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return network_; }

private:
    bool hasNetwork_ = false;
    ModelPreset preset_ = ModelPreset::Balanced;
    MaterialPreset material_ = MaterialPreset::Universal;
    CybssrdfMetadata metadata_{};
    cynnl::CpuNetwork network_;
};

} // namespace cybssrdf
