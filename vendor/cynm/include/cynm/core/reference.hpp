// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/bsdf.hpp"
#include <cstdint>
#include <optional>
#include <string_view>
namespace cynm {
enum class ReferenceKind : unsigned { CarPaint, Velvet, BrushedMetal, WovenCloth };
struct SurfaceSample {
    Vec2 uv{};
    float lod = 0;
    Vec3 wi{0, 0, 1}, wo{0, 0, 1};
};
// Resolution of the grid that holds a material's pattern: cells per uv period of the finest of its four
// levels, each twice as fine as the one before. Count four cells for each repeat of the finest pattern
// that must be kept: with two or less, the network only learns the average of that pattern.
inline constexpr uint32_t standardGridResolution = 64; // smooth materials: a file of 0.1 MB
inline constexpr uint32_t fineGridResolution = 256;    // flakes, threads: a file of 1.4 MB
// What distill() learns from: a material of the host's own, or one of the references below.
//
// evaluate() is all a material needs. It gives the BRDF f(wi, wo), without the cosine, at s.uv in
// [0, 1) (one period: the baked material repeats, so opposite edges must match), s.lod in [0, 3] (the
// appearance averaged over a footprint of 2^lod / 512 of the period; return the same value for every
// lod if the material has no filtering) and unit directions s.wi, s.wo in the tangent frame, both
// above the surface. Values must be finite. Only called from the thread that calls the baker.
//
// NeuralBrdf stores a reciprocal BRDF: from one that is not, it learns the average of f(wi, wo) and
// f(wo, wi).
class MaterialSource {
  public:
    virtual ~MaterialSource() = default;
    virtual Vec3 evaluate(const SurfaceSample &s) const = 0;
    // The material as PBR parameters (see evalPbr): what NeuralParametric learns, which needs it for
    // every uv, lod and wo. The analytic fallback is their average; without them it is fitted on
    // evaluate().
    virtual std::optional<PbrParameters> evaluateParameters(Vec2 /*uv*/, float /*lod*/, Vec3 /*wo*/) const {
        return std::nullopt;
    }
    // The energy envelope of NeuralBrdf, which the network can only lower: a guide whose
    // evalEnvelope() is above evaluate() everywhere. Fitted on evaluate() when not given.
    virtual std::optional<Guide> envelope() const { return std::nullopt; }
    // The grid this material needs, unless BakeOptions::gridResolution gives another one.
    virtual uint32_t gridResolution() const { return standardGridResolution; }

  protected:
    MaterialSource() = default;
    MaterialSource(const MaterialSource &) = default;
    MaterialSource &operator=(const MaterialSource &) = default;
};
class ReferenceMaterial final : public MaterialSource {
  public:
    explicit ReferenceMaterial(ReferenceKind kind = ReferenceKind::CarPaint) : kind_(kind) {}
    ReferenceKind kind() const { return kind_; }
    std::string_view name() const;
    PbrParameters parameters(Vec2 uv, float lod, Vec3 wo) const;
    Vec3 modulation(const SurfaceSample &) const;
    Vec3 brdf(const SurfaceSample &) const;
    Guide guide() const;
    Vec3 evaluate(const SurfaceSample &s) const override { return brdf(s); }
    std::optional<PbrParameters> evaluateParameters(Vec2 uv, float lod, Vec3 wo) const override {
        return parameters(uv, lod, wo);
    }
    std::optional<Guide> envelope() const override { return guide(); }
    // Fine for the materials whose pattern is lost otherwise (48 and 64 repeats per uv period).
    uint32_t gridResolution() const override;

  private:
    ReferenceKind kind_;
};
// Analytic Gaussian footprint filtering (LoD=0..3, including fractional LoD).
float filteredBand(float coordinate, float frequency, float lod);
} // namespace cynm
