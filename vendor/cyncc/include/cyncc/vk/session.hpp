// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Vulkan 1.3/1.4 Neural Caustics Cache session (cyncc::vk), built on cynnl::vk::VkNetwork (0.4.0).
// Non-owning, non-blocking per-frame record* API following Cyngine conventions.

#pragma once

#include "cyncc/core/config.hpp"
#include "cyncc/core/cpu_session.hpp"
#include "cyncc/core/records.hpp"
#include "cyncc/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"
#include "cynnl/vk/shader_source.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cyncc::vk {

enum class RasterCausticsResolution : uint8_t {
    Full    = 1u,
    Half    = 2u,
    Quarter = 4u
};

struct VkNccCreateInfo {
    NccConfig config;
    uint32_t maxPhotons = 131072u;        // Capacity of NccPhotonHit buffer per frame (32k..131k+)
    uint32_t maxQueries = 262144u;        // Capacity of NccQuery buffer (Mode 1 Wavefront)
    uint32_t maxNegatives = 32768u;       // Capacity of explicit NccNegativeSample buffer
    uint32_t maxRasterWidth = 2560u;      // Max G-Buffer width (Mode 3 Raster Caustics, 1440p ready)
    uint32_t maxRasterHeight = 1440u;     // Max G-Buffer height (Mode 3 Raster Caustics)
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;

    uint32_t maxFramesInFlight = 0u;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    const cynnl::vk::IShaderBinarySource* shaderSource = nullptr;
    bool deviceAddressBuffers = false;    // Enables NccDeviceData & BDA inline eval
    bool deterministicTraining = false;
};

struct RasterCausticsInputs {
    cynnl::vk::BufferSlice gbufferPosRough;     // float4[W*H] : xyz = worldPos, w = roughness
    cynnl::vk::BufferSlice gbufferNormalValid;  // float4[W*H] : xyz = normal,   w = validMask (>0 for diffuse receiver)
    cynnl::vk::BufferSlice gbufferAlbedoDepth;  // float4[W*H] : xyz = albedo,   w = linearDepth (>0)
    uint32_t width = 0u;
    uint32_t height = 0u;
    RasterCausticsResolution resolution = RasterCausticsResolution::Full;
    float bilateralDepthSigma = 0.05f;
    float bilateralNormalPower = 32.0f;
    bool additiveComposite = false;             // false: overwrite outBuf, true: add to outBuf
};

struct InlineWeightBuffers {
    cynnl::vk::BufferSlice desc;            // One CynnlInlineEvalDesc
    cynnl::vk::InlineInferBindings network; // Live CyNNL buffers (zero copy)
    bool useEma = true;
    bool coopVecLive = false;
    bool valid = false;
};

// Mirror of Slang struct NccDeviceData (shaders/public/cyncc.slang), 336 bytes (scalar & std430 identical).
struct NccDeviceData {
    cynnl::vk::InlineEvalDesc desc;          // offset 0,   size 128
    NccSpaceParams space;                    // offset 128, size 48
    uint32_t maxPhotons = 0u;                // offset 176
    uint32_t maxQueries = 0u;                // offset 180
    uint32_t maxNegatives = 0u;              // offset 184
    uint32_t flags = 0u;                     // offset 188
    cynnl::vk::InlineInferAddresses network; // offset 192, size 88
    VkDeviceAddress photons = 0u;            // offset 280
    VkDeviceAddress photonCount = 0u;        // offset 288
    VkDeviceAddress queries = 0u;            // offset 296
    VkDeviceAddress queryCount = 0u;         // offset 304
    VkDeviceAddress negatives = 0u;          // offset 312
    VkDeviceAddress negativeCount = 0u;      // offset 320
    uint64_t reserved = 0u;                  // offset 328 -> total 336
};
static_assert(sizeof(NccDeviceData) == 336, "NccDeviceData must match Slang struct (336 bytes)");
static_assert(offsetof(NccDeviceData, network) == 192 && offsetof(NccDeviceData, photons) == 280,
              "NccDeviceData offsets must match Slang struct");

// What the density estimation of one frame did: uint[8] in densityCountersBuffer(), written by
// recordResolveTargetsOnly() and recordTrain(). Copy it to a host buffer to read it.
struct NccDensityCounters {
    // The first four count what was found: only what the limits of NccDensityConfig allow is kept
    uint32_t trainSamples = 0u;
    uint32_t positiveCells = 0u;        // Fine cells that received photons
    uint32_t negativeSamples = 0u;
    uint32_t ringNegatives = 0u;        // Those right outside the lit cells
    uint32_t droppedFinePhotons = 0u;   // No free slot in a hash table: their light is lost, raise
    uint32_t droppedCoarsePhotons = 0u; // fineTableSize / coarseTableSize (see recommendedTableSize())
    uint32_t photonsOverCapacity = 0u;  // Deposited beyond VkNccCreateInfo::maxPhotons: not stored, but the
                                        // flux of the others is raised to make up for them
    uint32_t reserved = 0u;
};
static_assert(sizeof(NccDensityCounters) == 32);

// Synchronization. Every record* call starts with a barrier from all earlier commands to its own reads and
// writes: photons written by a ray tracing pass, or a frame still in flight, need no barrier of the host as
// long as they were submitted before, to the same queue. Its results are visible to compute shaders only:
// the host records the barrier before any other stage reads them. Work of another queue, and memory that is
// written while the commands run, stay with the host.
class VkNccSession {
public:
    VkNccSession();
    ~VkNccSession();

    VkNccSession(const VkNccSession&) = delete;
    VkNccSession& operator=(const VkNccSession&) = delete;
    VkNccSession(VkNccSession&&) noexcept;
    VkNccSession& operator=(VkNccSession&&) noexcept;

    static Result<VkNccSession> create(const cynnl::vk::VkContext& ctx, const VkNccCreateInfo& info);

    // -----------------------------------------------------------------------
    // 1. Frame Lifecycle & Engine-Accessible Buffers
    // -----------------------------------------------------------------------
    void beginFrame(uint32_t frameSlot) noexcept;

    // Resets GPU atomic counters (photonCount, queryCount, negativeCount) and updates NccDeviceData.
    void recordBeginFrame(VkCommandBuffer cmd);

    [[nodiscard]] cynnl::vk::BufferSlice photonBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice photonCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice queryBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice queryCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice negativeBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice negativeCountBuffer() const noexcept;

    // Intermediate resolved training pool (inspectable for parity tests)
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainInputsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainTargetsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice densityCountersBuffer() const noexcept; // One NccDensityCounters

    // -----------------------------------------------------------------------
    // 2. Online Density Estimation, Negative Sampling & Training
    //    AccumulatePhotons -> ResolveCausticTargets (+ negative sampling) ->
    //    [CyNNL GatherKernel -> CyNNL recordTrainStepIndirect] x steps
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr:
    //      tsBase+0: start of AccumulatePhotons
    //      tsBase+1: end of AccumulatePhotons / start of ResolveCausticTargets
    //      tsBase+2: end of ResolveCausticTargets / start of CyNNL Train
    //      tsBase+3: end of CyNNL Train
    // -----------------------------------------------------------------------
    Status recordResolveTargetsOnly(VkCommandBuffer cmd,
                                    cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                    uint32_t tsBaseIdx = 0u);

    Status recordTrain(VkCommandBuffer cmd,
                       uint32_t stepsOverride = 0u,
                       cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                       uint32_t tsBaseIdx = 0u);

    void setWeightsFrozen(bool frozen) noexcept;
    [[nodiscard]] bool weightsFrozen() const noexcept;

    // -----------------------------------------------------------------------
    // 3. Mode 1 — Wavefront Batched Indirect (AABB-culled)
    //    PrepareQueries (AABB cull) -> CyNNL recordInferIndirect -> CompositeQueries
    //    Adds to the RGB of each pixel. Several queries of one pixel need useAtomicAccum = true: without it
    //    the pass reads the pixel and writes it back, and only the last of them is kept.
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    Status recordQueryIndirect(VkCommandBuffer cmd,
                               cynnl::vk::BufferSlice hdrFramebuffer, // float4[maxPixels]
                               uint32_t maxPixels,
                               bool useEma = true,
                               bool useAtomicAccum = false,
                               cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                               uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 4. Mode 2 — Inline Slang (`import cyncc;` / `import cyncc_coopvec;`)
    // -----------------------------------------------------------------------
    [[nodiscard]] InlineWeightBuffers inlineWeights(bool useEma = true) const noexcept;

    // Built-in Mode 2 inline evaluation shader (supports bound buffers or BDA, FP16 or CoopVec).
    Status recordInlineEval(VkCommandBuffer cmd,
                            cynnl::vk::BufferSlice queriesBuf, // NccQuery[sampleCount]
                            cynnl::vk::BufferSlice outRadBuf,  // float4[sampleCount]
                            uint32_t sampleCount,
                            bool preferCoopVec = false,
                            bool useBda = false,
                            bool useEma = true,
                            cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                            uint32_t tsBaseIdx = 0u);

    [[nodiscard]] Result<NccDeviceData> deviceData(bool useEma = true) const;
    // NccDeviceData on the device, updated by recordBeginFrame(): one for the averaged weights (EMA), one for
    // the weights being trained. They are the same when NccConfig::useEma is false.
    [[nodiscard]] VkDeviceAddress deviceDataAddress(bool useEma = true) const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice deviceDataBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] bool deviceAddressBuffersEnabled() const noexcept;

    // -----------------------------------------------------------------------
    // 5. Mode 3 — Raster Caustics (Full / Half / Quarter G-Buffer + Bilateral Upsample)
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    Status recordRasterCaustics(VkCommandBuffer cmd,
                                const RasterCausticsInputs& gbuf,
                                cynnl::vk::BufferSlice causticOut, // float4[W*H]
                                bool useEma = true,
                                cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 6. Non-Blocking StagingRange Transfers, Reset & Synchronous Helpers
    // -----------------------------------------------------------------------
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    [[nodiscard]] uint64_t downloadStagingBytes() const noexcept;

    Status recordUploadFromCpu(VkCommandBuffer cmd, const CpuNccSession& cpu, const cynnl::vk::StagingRange& staging);
    Status recordDownloadToCpu(VkCommandBuffer cmd, cynnl::vk::BufferSlice staging) const;
    // Both directions also hand over the space parameters (scene box): the weights depend on it.
    Status applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNccSession& cpu) const;
    Status recordResetCache(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging, uint64_t newSeed = 0ull);
    Status recordTrainStateReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const;
    Status recordLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const;

    // Synchronous convenience wrappers (outside frames: tests, tools, loading)
    Status uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNccSession& cpu);
    Status downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNccSession& cpu) const;
    Status resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed = 0ull);
    Result<float> readLastLoss(VkQueue queue, VkCommandPool pool) const;
    Result<uint64_t> readTotalTrainSteps(VkQueue queue, VkCommandPool pool) const;
    Result<cynnl::vk::VkNetwork::TrainState> readTrainState(VkQueue queue, VkCommandPool pool) const;

    void setSpaceParams(const NccSpaceParams& params) noexcept;

    // Inspection
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] const NccConfig& config() const noexcept;
    [[nodiscard]] const NccSpaceParams& spaceParams() const noexcept;
    [[nodiscard]] uint64_t frameIndex() const noexcept;
    [[nodiscard]] bool supportsInlineCoopVec() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeTrainBackend() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cyncc::vk
