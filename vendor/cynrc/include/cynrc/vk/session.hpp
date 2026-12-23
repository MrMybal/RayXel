// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Vulkan Neural Radiance Cache session (cynrc_vk), built on one cynnl::vk::VkNetwork.
//
// Conventions of the GPU inputs and outputs (the same in the CPU session and in the Slang modules):
//
//   Positions. Any unit and frame: CyNRC maps them into the cache through the scene box of NrcConfig
//   (NrcSpaceParams::aabbMin / aabbMax, SpaceMappingMode) and never assumes metres. Every position of
//   one frame (queries, training vertices, raster G-buffer, RasterGiInputs::cameraPos) and the box must
//   be in the same frame. A renderer that works in camera-relative coordinates (Cyveyl's path hooks:
//   centimetres, camera at the origin) gives the box relative to the camera too, every frame
//   (setSpaceParams with aabbMin / aabbMax minus the camera position, before recordBeginFrame), so a
//   world point keeps its cache cell when the camera moves. Cyngine's axes (X forward, Y right, Z up)
//   need no conversion: no axis is special.
//   Directions. Unit vectors in the axes of the positions; viewDir (wo) points from the surface towards
//   the previous path vertex (the camera for a primary hit); normals face the side the ray came from.
//   No handedness or up axis is assumed.
//   Radiance. Linear HDR in the renderer's own units (what its path tracer accumulates); outputs are in
//   the same units. maxTrainRadiance (NrcConfig) clamps targets and predictions in those units.
//   Reflectance. Linear diffuse / specular albedo in [0, 1], roughness in [0, 1].
//   Resolution. Queries and training records are counts of path vertices, not pixels; raster GI reads
//   W x H G-buffers row-major (top row first) and queries them at Full, Half or Quarter resolution.
//
// Nothing here submits work or waits on a queue except the functions marked "synchronous" (outside the
// frame: tools, tests, loading). Every per-frame operation has a record* form recorded into the host's
// command buffer. CyNRC creates no thread and no VkInstance / VkDevice / VkQueue.

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"
#include "cynnl/vk/shader_source.hpp"
#include "cynrc/core/config.hpp"
#include "cynrc/core/cpu_session.hpp"
#include "cynrc/core/records.hpp"
#include "cynrc/core/scene_change.hpp"
#include "cynrc/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cynrc::vk {

enum class RasterGiResolution : uint8_t {
    Full    = 1u,
    Half    = 2u,
    Quarter = 4u
};

// Modes a session records (VkNrcCreateInfo::modes). A mode left out costs nothing: its buffers are not
// allocated, its pipelines not built, its capacities neither checked nor used, and its record* function
// returns an error. Online training, inlineWeights() and the device data are always available: a host that
// evaluates the cache in its own shaders only needs no mode at all (0).
inline constexpr uint32_t kNrcModeQueries = 1u << 0u;    // Mode 1: recordResolveQueries
inline constexpr uint32_t kNrcModeInlineEval = 1u << 1u; // Mode 2: the built-in kernels of recordInlineEval
inline constexpr uint32_t kNrcModeRasterGi = 1u << 2u;   // Mode 3: recordRasterGi
inline constexpr uint32_t kNrcModeAll = kNrcModeQueries | kNrcModeInlineEval | kNrcModeRasterGi;

struct VkNrcCreateInfo {
    NrcConfig config;
    uint32_t modes = kNrcModeAll;         // kNrcMode* flags; with the default sizes, raster GI takes
                                          // 166 MB and the queries 45 MB of device memory
    uint32_t maxQueries = 262144u;        // Capacity of NrcQuery buffer (Mode 1 Wavefront PT)
    uint32_t maxTrainRecords = 32768u;    // Max training suffixes per frame (~2% of pixels)
    uint32_t maxTrainVertices = 65536u;   // Max training vertices per frame
    uint32_t maxRasterWidth = 1920u;      // Max G-Buffer width (Mode 3 Raster GI)
    uint32_t maxRasterHeight = 1080u;     // Max G-Buffer height (Mode 3 Raster GI)
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;

    // Frames the host keeps in flight. 0 = no explicit frames (descriptor sets recycled implicitly).
    // With N > 0, call beginFrame(slot) once per frame, after the frame that last used `slot` has
    // completed. Only matters without VK_KHR_push_descriptor.
    uint32_t maxFramesInFlight = 0u;
    // Pipeline cache for the session's kernels and its CyNNL network (VK_NULL_HANDLE = the
    // ExternalVkContext::pipelineCache of the context). Without a cache the CoopVec kernels take minutes
    // to compile on some drivers: keep one between runs and create sessions while loading.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;

    // v0.2: where the session's SPIR-V comes from (shader_source.hpp). nullptr: the context's
    // ExternalVkContext::shaderSource, then the embedded SPIR-V. Read during create() only.
    const cynnl::vk::IShaderBinarySource* shaderSource = nullptr;
    // v0.2: create the buffers a host shader reaches through device addresses (the network's inline
    // buffers, queries, training records and vertices, their counters, and the NrcDeviceData block) with
    // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: deviceData(), deviceDataAddress(). Needs
    // bufferDeviceAddress and shaderInt64 (cynnl::vk::HardwareCapabilities).
    bool deviceAddressBuffers = false;
    // v0.2: sum the training loss and MLP gradients in a fixed order (CyNNL deterministicReductions):
    // identical frames give bit-identical weights on one device. Costs one buffer of about
    // 64 x MLP parameters x 4 bytes and two small dispatches per step. The hash-grid encoding still
    // accumulates its gradients with atomics; use setWeightsFrozen for fully reproducible images.
    bool deterministicTraining = false;
};

struct RasterGiInputs {
    cynnl::vk::BufferSlice gbufferPosRough;     // float4[W*H] : xyz = position, w = roughness
    cynnl::vk::BufferSlice gbufferNormalValid;  // float4[W*H] : xyz = normal,   w = validMask (>0)
    cynnl::vk::BufferSlice gbufferDiffuseDepth; // float4[W*H] : xyz = kd,       w = linearDepth (> 0, any unit)
    cynnl::vk::BufferSlice gbufferSpecular;     // float4[W*H] : xyz = ks,       w = unused
    Vec3 cameraPos{0.0f, 0.0f, 0.0f};           // in the frame of the positions (0 when camera-relative)
    uint32_t width = 0u;
    uint32_t height = 0u;
    RasterGiResolution resolution = RasterGiResolution::Full;
    float bilateralDepthSigma = 0.05f;          // relative depth difference (unitless)
    float bilateralNormalPower = 32.0f;
};

// Buffers to bind in custom Mode 2 inline Slang shaders (`import cynrc;` / `import cynrc_coopvec;`).
// They are the live CyNNL buffers (zero copy, CyNNL inline contract): every recordTrain leaves them
// up to date, nothing has to be synchronized. Before reading them in the same queue after training,
// record a COMPUTE_SHADER / SHADER_STORAGE_WRITE -> <your stage> / SHADER_STORAGE_READ barrier.
struct InlineWeightBuffers {
    cynnl::vk::BufferSlice desc;             // one CynnlInlineEvalDesc (StructuredBuffer or ConstantBuffer)
    cynnl::vk::InlineInferBindings network;  // network buffers, indexed by cynnl::vk::InlineBinding;
                                             // network.forPath(InlinePath::Fp16 / CoopVec) gives the
                                             // evaluator order of cynrcEvalInlineFp16 / CoopVec
    bool useEma = true;
    bool coopVecLive = false;                // CoopVec buffers follow training (cynrcEvalInlineCoopVec usable)
    bool valid = false;
};

// Mirror of the Slang struct NrcDeviceData (cynrc.slang): everything a host shader needs to reach the
// session through device addresses. 336 bytes (16-byte aligned), the same in scalar and std430 layout.
struct NrcDeviceData {
    cynnl::vk::InlineEvalDesc desc;          // the cache network (EMA weights when enabled)
    NrcSpaceParams space;                    // spaceParams() when the block was written
    uint32_t maxQueries = 0u;                // 0 without kNrcModeQueries
    uint32_t maxTrainRecords = 0u;
    uint32_t maxTrainVertices = 0u;
    uint32_t flags = 0u;                     // reserved (0)
    cynnl::vk::InlineInferAddresses network; // network buffers for cynrcEvalInline
    VkDeviceAddress queries = 0u;            // NrcQuery[maxQueries]
    VkDeviceAddress queryCount = 0u;         // uint32_t
    VkDeviceAddress trainRecords = 0u;       // NrcTrainRecord[maxTrainRecords]
    VkDeviceAddress trainRecordCount = 0u;   // uint32_t
    VkDeviceAddress trainVertices = 0u;      // NrcTrainVertex[maxTrainVertices]
    VkDeviceAddress trainVertexCount = 0u;   // uint32_t
    uint64_t reserved = 0u;                  // 0; pads to the 16-byte alignment of NrcSpaceParams
};
static_assert(sizeof(NrcDeviceData) == 336, "NrcDeviceData must match the Slang struct (336 bytes)");
static_assert(offsetof(NrcDeviceData, network) == 192 && offsetof(NrcDeviceData, queries) == 280,
              "NrcDeviceData offsets must match the Slang struct");

// Non-owning Vulkan 1.3 Neural Radiance Cache session built on cynnl::vk::VkNetwork.
class VkNrcSession {
public:
    VkNrcSession();
    ~VkNrcSession();

    VkNrcSession(const VkNrcSession&) = delete;
    VkNrcSession& operator=(const VkNrcSession&) = delete;
    VkNrcSession(VkNrcSession&&) noexcept;
    VkNrcSession& operator=(VkNrcSession&&) noexcept;

    static Result<VkNrcSession> create(const cynnl::vk::VkContext& ctx, const VkNrcCreateInfo& info);

    // -----------------------------------------------------------------------
    // 1. Frame Lifecycle & Engine-Accessible Buffers
    // -----------------------------------------------------------------------
    // With VkNrcCreateInfo::maxFramesInFlight > 0: call once per frame, after the frame that last
    // used `frameSlot` has completed (forwards to the CyNNL network, gather kernel and descriptor arena).
    void beginFrame(uint32_t frameSlot) noexcept;

    // Resets GPU atomic counters (queryCount, trainRecordCount, trainVertexCount) to 0 and, with
    // deviceAddressBuffers, writes the NrcDeviceData block (current spaceParams()). Ends with a
    // transfer -> all-commands barrier, so host shaders of every stage see both.
    void recordBeginFrame(VkCommandBuffer cmd);

    // Buffers populated by the host engine's Path Tracer / RayGen using cynrc.slang helpers. Without
    // kNrcModeQueries, queryBuffer() is an empty slice and NrcDeviceData::maxQueries is 0, so
    // cynrcAppendQueryAt appends nothing.
    [[nodiscard]] cynnl::vk::BufferSlice queryBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice queryCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainRecordBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainRecordCountBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainVertexBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice trainVertexCountBuffer() const noexcept;

    // Intermediate resolved training buffers (inspectable for CPU/GPU parity verification)
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainInputsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainTargetsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice resolvedTrainCountBuffer() const noexcept;

    // Every record* below returns a Status: when it fails (invalid buffer slice, CyNNL refusal),
    // the command buffer may hold part of the frame and must not be submitted.

    // -----------------------------------------------------------------------
    // 2. Mode 1 — Wavefront Path Tracing (Batched Indirect)
    //    PrepareQueries -> CyNNL recordInferIndirect(EMA) -> CompositeQueries
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    Status recordResolveQueries(VkCommandBuffer cmd,
                                cynnl::vk::BufferSlice hdrFramebuffer, // float4[maxPixels]
                                uint32_t maxPixels,
                                bool useEma = true,
                                bool useAtomicAccum = true,
                                cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 3. Online Self-Training (Multi-Bounce Bootstrapping + Multi-Step Adam/EMA)
    //    PrepareBootstrap -> CyNNL InferIndirect(EMA) -> ResolveTrainingTargets
    //    -> [CyNNL GatherKernel -> CyNNL recordTrainStepIndirect] x steps
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    //    recordTrain bootstraps once the cache has applied config().bootstrapMinTrainSteps optimizer
    //    steps (decided on the GPU from the CyNNL train state); recordResolveTrainingOnly bootstraps
    //    whenever allowBootstrap is true. While the weights are frozen, recordTrain records only its
    //    timestamps.
    // -----------------------------------------------------------------------
    Status recordResolveTrainingOnly(VkCommandBuffer cmd,
                                     bool allowBootstrap,
                                     cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                     uint32_t tsBaseIdx = 0u);

    Status recordTrain(VkCommandBuffer cmd,
                       uint32_t stepsOverride = 0u,
                       cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                       uint32_t tsBaseIdx = 0u);

    // Tells the session that the lighting or the geometry changed (a lamp switched off, a door opened): the
    // next `frames` recordTrain calls react, so the cache forgets the old light in a few frames instead of
    // some tens (scene_change.hpp, same rule as CpuNrcSession). `intensity` in (0, 1]: 1 for a light
    // switched on or off, less for a small change. A reacting call runs more optimizer steps (at intensity
    // 1, 8 instead of the 2 of Ultra and Balanced or the 1 of Lite; 16 at most), and costs as much more; an
    // explicit stepsOverride is kept. The change is learnt from the training records of these frames: give
    // them the new light, and more suffixes where it changed if they can be aimed. A call during a reaction
    // extends it; frozen weights suspend it; a reset ends it; recordUploadFromCpu copies the one of the CPU
    // session. An invalid argument returns an error and does nothing.
    Status notifySceneChange(float intensity = 1.0f, uint32_t frames = 8u);
    [[nodiscard]] const NrcSceneReaction& sceneReaction() const noexcept;

    // v0.2 determinism: while frozen, recordTrain records no work and changes nothing (weights, EMA,
    // optimizer moments, train state, frame index), so every query returns the same radiance frame after
    // frame: the "inference only" mode an engine needs to compare images with a reference. Uploads and
    // resets still apply. Takes effect for command buffers recorded afterwards.
    void setWeightsFrozen(bool frozen) noexcept;
    [[nodiscard]] bool weightsFrozen() const noexcept;

    // -----------------------------------------------------------------------
    // 4. Mode 2 — Inline Slang (`import cynrc;` / `import cynrc_coopvec;`)
    // -----------------------------------------------------------------------
    [[nodiscard]] InlineWeightBuffers inlineWeights(bool useEma = true) const noexcept;

    // Dispatches the built-in Mode 2 inline evaluation shader (FP16, or CoopVec when preferCoopVec
    // and supportsInlineCoopVec()) on NrcQuery[] -> float4[]. Starts with a compute -> compute barrier.
    Status recordInlineEval(VkCommandBuffer cmd,
                            cynnl::vk::BufferSlice samplesBuf, // NrcQuery[sampleCount]
                            cynnl::vk::BufferSlice outRadBuf,  // float4[sampleCount]
                            uint32_t sampleCount,
                            bool preferCoopVec = false,
                            bool useEma = true);

    // v0.2: the session through device addresses (VkNrcCreateInfo::deviceAddressBuffers; fails
    // otherwise). deviceData(useEma) is the block for push constants or the host's own buffers;
    // deviceDataAddress() is the address of the session's copy (EMA weights when enabled), rewritten
    // by every recordBeginFrame: give it to Cyveyl (Renderer::setPathHookData, or inside the host's own
    // block) and read it with cynrcLoadDeviceData.
    [[nodiscard]] Result<NrcDeviceData> deviceData(bool useEma = true) const;
    [[nodiscard]] VkDeviceAddress deviceDataAddress() const noexcept; // 0 without deviceAddressBuffers
    [[nodiscard]] cynnl::vk::BufferSlice deviceDataBuffer() const noexcept;
    [[nodiscard]] bool deviceAddressBuffersEnabled() const noexcept;

    // -----------------------------------------------------------------------
    // 5. Mode 3 — Raster GI (G-Buffer Full / Half / Quarter + Edge-Aware Bilateral Upsample)
    //    Writes 4 timestamps at [tsBase .. tsBase+3] if profiler != nullptr.
    // -----------------------------------------------------------------------
    Status recordRasterGi(VkCommandBuffer cmd,
                          const RasterGiInputs& gbuf,
                          cynnl::vk::BufferSlice indirectGiOut, // float4[W*H]
                          bool useEma = true,
                          cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                          uint32_t tsBaseIdx = 0u);

    // -----------------------------------------------------------------------
    // 6. Transfers, reset and state (v0.2 record* forms: nothing submitted, nothing waited on)
    //    Staging ranges are owned by the host (cynnl::vk::StagingRange: HOST_VISIBLE, TRANSFER_SRC for
    //    uploads / TRANSFER_DST for downloads). CyNNL writes an upload range while recording: it must not
    //    be in use by the GPU then, and stays untouched by the host until the work completed.
    // -----------------------------------------------------------------------
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;   // recordUploadFromCpu, recordResetCache
    [[nodiscard]] uint64_t downloadStagingBytes() const noexcept; // recordDownloadToCpu

    // Weights, EMA, optimizer moments and step counters of `cpu` (the GPU train state follows the CPU
    // optimizer state). The space parameters, frame index and scene reaction of `cpu` apply at once on the
    // host.
    Status recordUploadFromCpu(VkCommandBuffer cmd, const CpuNrcSession& cpu, const cynnl::vk::StagingRange& staging);
    // Copies the network into `staging`; once the submission completed, applyDownloadToCpu.
    Status recordDownloadToCpu(VkCommandBuffer cmd, cynnl::vk::BufferSlice staging) const;
    Status applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNrcSession& cpu) const;
    // Re-initializes the cache network exactly like a fresh session with `newSeed` (0 = keep the seed of
    // the configuration): the known state an engine restarts from before comparing images. The frame
    // index restarts at 0 on the host.
    Status recordResetCache(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging, uint64_t newSeed = 0ull);
    // Copies the train state (cynnl::vk::VkNetwork::kTrainStateBytes) into `dst`; decode it with
    // cynnl::vk::VkNetwork::decodeTrainState once the submission completed.
    Status recordTrainStateReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const;
    // Non-blocking: copies the last loss (4 bytes, float) into `dst` (barriers included).
    Status recordLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const;

    // Synchronous forms (submit + wait on `queue`): loading, tools and tests, never inside a frame.
    Status uploadFromCpu(VkQueue queue, VkCommandPool pool, const CpuNrcSession& cpu);
    Status downloadToCpu(VkQueue queue, VkCommandPool pool, CpuNrcSession& cpu) const;
    Status resetCache(VkQueue queue, VkCommandPool pool, uint64_t newSeed = 0ull);
    Result<float> readLastLoss(VkQueue queue, VkCommandPool pool) const;
    // Optimizer steps applied by the cache (GPU counter: empty or non-finite steps are not counted).
    Result<uint64_t> readTotalTrainSteps(VkQueue queue, VkCommandPool pool) const;
    Result<cynnl::vk::VkNetwork::TrainState> readTrainState(VkQueue queue, VkCommandPool pool) const;

    // Applies to the command buffers recorded afterwards (recordBeginFrame rewrites NrcDeviceData).
    // Parameters that validateSpaceParams refuses (NaN, empty or inverted box...) return its error and
    // leave the session unchanged.
    Status setSpaceParams(const NrcSpaceParams& params);

    // Inspection
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] const NrcConfig& config() const noexcept;
    [[nodiscard]] const NrcSpaceParams& spaceParams() const noexcept;
    [[nodiscard]] uint32_t modes() const noexcept; // kNrcMode* flags of the session
    [[nodiscard]] uint64_t frameIndex() const noexcept;
    // True when recordInlineEval(preferCoopVec) / cynrcEvalInlineCoopVec can run: VK_NV_cooperative_vector,
    // a configuration the CoopVec evaluator accepts, and CoopVec buffers that follow training.
    [[nodiscard]] bool supportsInlineCoopVec() const noexcept;
    // The CyNNL backends the cache network runs on, for the host's logs (cynnl::executionBackendName).
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeTrainBackend() const noexcept;
    // DEVICE_LOCAL memory of the session: its own buffers plus the CyNNL network's.
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynrc::vk
