// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynrc/core/types.hpp"

#include <cstddef>
#include <cstdint>

namespace cynrc {

// ---------------------------------------------------------------------------
// Spatial normalization mode (matches shaders/public/cynrc.slang)
// ---------------------------------------------------------------------------
enum class SpaceMappingMode : uint32_t {
    AabbLinear = 0u,
    SphericalContraction = 1u,
    LogContraction = 2u
};

// Bit flags for NrcQuery::flags
constexpr uint32_t kNrcQueryFlagValid     = 1u << 0;
constexpr uint32_t kNrcQueryFlagSkipDemod = 1u << 1;

// Bit flags for NrcTrainVertex::flags
constexpr uint32_t kNrcVertexFlagValid     = 1u << 0;
constexpr uint32_t kNrcVertexFlagTerminal  = 1u << 1;
constexpr uint32_t kNrcVertexFlagSkipDemod = 1u << 2;

// Bit flags for NrcTrainRecord::flags
constexpr uint32_t kNrcRecordFlagHasBootstrap = 1u << 0;

// Bit flags for NrcSpaceParams::radiometryFlags
constexpr uint32_t kNrcSpaceFlagFactorize    = 1u << 0;
constexpr uint32_t kNrcSpaceFlagIndirectOnly = 1u << 1;

// ---------------------------------------------------------------------------
// High-level surface sample (CPU convenience representation)
// ---------------------------------------------------------------------------
struct NrcSurfaceSample {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 viewDir{0.0f, 1.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float roughness = 1.0f;
    Vec3 diffuseAlbedo{0.5f, 0.5f, 0.5f};
    Vec3 specularAlbedo{0.0f, 0.0f, 0.0f};
};

// ---------------------------------------------------------------------------
// Shared CPU/GPU std430 structures (16-byte aligned, bit-exact with Slang)
// ---------------------------------------------------------------------------
struct alignas(16) NrcSpaceParams {
    float aabbMin[3] = {-1.0f, -1.0f, -1.0f};
    uint32_t mappingMode = static_cast<uint32_t>(SpaceMappingMode::AabbLinear);

    float aabbMax[3] = {1.0f, 1.0f, 1.0f};
    float contractionRadius = 1.0f;

    float demodEpsilon = 1e-2f;
    float maxTrainRadiance = 100.0f;
    float spreadTerminationC = 0.01f;
    uint32_t radiometryFlags = kNrcSpaceFlagFactorize;
};
static_assert(sizeof(NrcSpaceParams) == 48, "NrcSpaceParams must be 48 bytes (3 x float4)");
static_assert(offsetof(NrcSpaceParams, mappingMode) == 12);
static_assert(offsetof(NrcSpaceParams, aabbMax) == 16);
static_assert(offsetof(NrcSpaceParams, demodEpsilon) == 32);

struct alignas(16) NrcQuery {
    float position[3] = {0.0f, 0.0f, 0.0f};
    float roughness = 1.0f;

    float viewDir[3] = {0.0f, 1.0f, 0.0f};
    uint32_t pixelIndex = 0u;

    float normal[3] = {0.0f, 1.0f, 0.0f};
    uint32_t flags = kNrcQueryFlagValid;

    float diffuseAlbedo[3] = {0.5f, 0.5f, 0.5f};
    float pad0 = 0.0f;

    float specularAlbedo[3] = {0.0f, 0.0f, 0.0f};
    float pad1 = 0.0f;

    float throughput[3] = {1.0f, 1.0f, 1.0f};
    float pad2 = 0.0f;
};
static_assert(sizeof(NrcQuery) == 96, "NrcQuery must be 96 bytes (6 x float4)");
static_assert(offsetof(NrcQuery, viewDir) == 16);
static_assert(offsetof(NrcQuery, normal) == 32);
static_assert(offsetof(NrcQuery, diffuseAlbedo) == 48);
static_assert(offsetof(NrcQuery, specularAlbedo) == 64);
static_assert(offsetof(NrcQuery, throughput) == 80);

struct alignas(16) NrcTrainVertex {
    float position[3] = {0.0f, 0.0f, 0.0f};
    float roughness = 1.0f;

    float viewDir[3] = {0.0f, 1.0f, 0.0f};
    uint32_t flags = kNrcVertexFlagValid;

    float normal[3] = {0.0f, 1.0f, 0.0f};
    float pad0 = 0.0f;

    float diffuseAlbedo[3] = {0.5f, 0.5f, 0.5f};
    float pad1 = 0.0f;

    float specularAlbedo[3] = {0.0f, 0.0f, 0.0f};
    float pad2 = 0.0f;

    // Direct / emitted scattered radiance leaving this vertex toward previous vertex
    float directRadiance[3] = {0.0f, 0.0f, 0.0f};
    float pad3 = 0.0f;

    // Local single-bounce throughput weight w_i = f_r * |cos theta| / pdf toward v_{i+1}
    float bounceThroughput[3] = {0.0f, 0.0f, 0.0f};
    float pad4 = 0.0f;
};
static_assert(sizeof(NrcTrainVertex) == 112, "NrcTrainVertex must be 112 bytes (7 x float4)");
static_assert(offsetof(NrcTrainVertex, directRadiance) == 80);
static_assert(offsetof(NrcTrainVertex, bounceThroughput) == 96);

struct alignas(16) NrcTrainRecord {
    uint32_t vertexOffset = 0u;
    uint32_t vertexCount = 0u;
    uint32_t terminalVertex = kInvalidIndex;
    uint32_t flags = 0u;
};
static_assert(sizeof(NrcTrainRecord) == 16, "NrcTrainRecord must be 16 bytes (1 x uint4)");

} // namespace cynrc
