// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>
#include <cynpg/core/session.hpp>
#include <cynpg/vk/shader_source.hpp>

// Conventions (the same on the CPU, in the batched passes and inline): positions and
// NpgConfig::bounds are in the host's stable world frame and units (a host with camera-relative
// positions, such as Cyveyl's path hooks in centimetres, adds the camera position back before
// querying or training); normals and directions are unit world vectors; radiance is linear (no
// exposure, no tone mapping). CyNPG assumes no unit: only the bounds give the scale of the
// encoding.
//
// Nothing here creates a thread, submits work or waits on a queue, except initialize(),
// readStepCount() and downloadToCpu(): synchronous helpers for tools and tests, whose record* forms
// below are the ones to use inside a frame. The session never creates its own VkContext: it shares
// the host's (and its ExternalVkContext::allocationCallbacks and shaderSource).
namespace cynpg::vk {
using cynnl::vk::BufferSlice;
using cynnl::vk::StagingRange;
struct VkNpgCreateInfo {
    NpgConfig config{};
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
    // Frames the host keeps in flight. 0: descriptor sets are recycled implicitly (no beginFrame
    // needed, the default). N > 0: call beginFrame(slot) once per frame (see below). Only matters
    // when VK_KHR_push_descriptor is not enabled on the device.
    uint32_t maxFramesInFlight = 0;
    // Optional host pipeline cache for every CyNPG and CyNNL pipeline of the session (not owned).
    // VK_NULL_HANDLE: ExternalVkContext::pipelineCache.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    // Create the network buffers with device addresses (VkNetworkCreateInfo::deviceAddressBuffers)
    // and the session's InlineGuide buffer: inlineGuide() / inlineGuideAddress(), for a host shader
    // that reaches the guide through a device address. Needs bufferDeviceAddress and shaderInt64.
    bool deviceAddressBuffers = false;
    // Where CyNPG's programs come from (<cynpg/vk/shader_source.hpp>); nullptr: the context's
    // ExternalVkContext::shaderSource, then the embedded SPIR-V. Not owned; read during create()
    // only.
    const IShaderBinarySource* shaderSource = nullptr;
    // false: the guide is only evaluated in the host's own shaders (inlineBindings(),
    // inlineGuideAddress()). The session then keeps no scratch for batched queries
    // (maxInferBatchSize x (network inputs + outputs) FP32: about 159 MB for the default capacity),
    // maxInferBatchSize is not held against the device's buffer range, and recordQueryGuide and
    // recordQueryGuideIndirect return InvalidArgument. Training and inline queries do not change.
    bool batchedQueries = true;
};
// Everything an inline shader needs with bound buffers (cynpg.slang / cynpg_coopvec.slang): the
// CynnlInlineEvalDesc buffer, the network buffers of CynnlInlineBuffers, and the session's lobe
// count, kappaMax and scene bounds. Live views of the network: they follow training without copies.
// Every slice is valid: a buffer the network does not have (the CoopVec ones when it does not run
// on CoopVec) is replaced by a small placeholder, so a host binds all of them unconditionally.
struct InlineBindings {
    BufferSlice desc; // StructuredBuffer<CynnlInlineEvalDesc> (or ConstantBuffer), one element
    BufferSlice slices, gridLevels, encodingHalf, layers, weightsHalf; // FP16 path
    BufferSlice coopLayers, coopWeights, coopBiases;                   // CoopVec path
    uint32_t lobeCount = 0;
    float kappaMax = 0;
    Aabb bounds{}; // NpgConfig::bounds: lower/upper of cynpgEncodeInlineInput
    bool coopVecReady =
        false; // CYNNL_INLINE_FLAG_COOPVEC_READY: cynpg_coopvec takes the CoopVec path
    // Descriptor + the five FP16 buffers (CyNPG 0.1 order, cynpgQueryInlineFp16).
    [[nodiscard]] std::array<BufferSlice, 6> all() const {
        return {desc, slices, gridLevels, encodingHalf, layers, weightsHalf};
    }
    // The eight network buffers in the field order of the Slang struct CynnlInlineBuffers.
    [[nodiscard]] std::array<BufferSlice, 8> buffers() const {
        return {slices,      gridLevels, encodingHalf, layers,
                weightsHalf, coopLayers, coopWeights,  coopBiases};
    }
};
// The same through device addresses: mirrors the Slang struct CynpgInlineGuide (256 bytes,
// identical in scalar and std430 layout), read by cynpgLoadInlineGuide(address) +
// cynpgGuideInline().
struct InlineGuide {
    cynnl::vk::InlineEvalDesc desc{};
    Vec3 boundsLower{};
    uint32_t lobeCount = 0;
    Vec3 boundsUpper{};
    float kappaMax = 0;
    cynnl::vk::InlineInferAddresses network{};
    uint32_t reserved[2]{};
};
static_assert(sizeof(InlineGuide) == 256 && offsetof(InlineGuide, boundsLower) == 128 &&
                  offsetof(InlineGuide, boundsUpper) == 144 &&
                  offsetof(InlineGuide, network) == 160,
              "InlineGuide must match CynpgInlineGuide (cynpg.slang)");
class VkNpgSession {
  public:
    VkNpgSession();
    ~VkNpgSession();
    VkNpgSession(const VkNpgSession&) = delete;
    VkNpgSession& operator=(const VkNpgSession&) = delete;
    VkNpgSession(VkNpgSession&&) noexcept;
    VkNpgSession& operator=(VkNpgSession&&) noexcept;
    static cynnl::Result<VkNpgSession> create(const cynnl::vk::VkContext&,
                                              const VkNpgCreateInfo& info = {});
    // Synchronous bootstrap (tools and tests): uploads the initial network and waits. In a frame,
    // use recordInitialize instead.
    cynnl::Status initialize(VkQueue, VkCommandPool);

    // Record forms of the transfers (CyNNL 0.4): recorded into the host's command buffer, nothing
    // submitted or waited on, no Vulkan object created. Staging ranges belong to the host: an
    // upload staging range is HOST_VISIBLE with TRANSFER_SRC usage and `mapped` set (CyNPG writes
    // it while recording; it must not be in use by the GPU then), a download range HOST_VISIBLE
    // with TRANSFER_DST usage, read once the submission has completed.
    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    // CyNPG's initial network (makeInitialNetwork: weights, lobe biases, EMA, Adam moments and
    // train state) with NpgConfig::seed. The session accepts other record* calls once this one is
    // recorded (they must execute after it).
    cynnl::Status recordInitialize(VkCommandBuffer, const StagingRange& staging);
    // The same initial state with another seed: a known state, e.g. for frame fingerprints. The
    // state depends only on the configuration and `seed`.
    cynnl::Status recordReset(VkCommandBuffer, const StagingRange& staging, uint64_t seed);
    // Any compatible network (a trained model): weights, EMA, moments and train state.
    cynnl::Status recordUploadFromCpu(VkCommandBuffer, const cynnl::CpuNetwork&,
                                      const StagingRange& staging);
    [[nodiscard]] uint64_t downloadStagingBytes() const noexcept;
    cynnl::Status recordDownloadToCpu(VkCommandBuffer, BufferSlice staging) const;
    // After the submission of recordDownloadToCpu has completed: the staging bytes -> cpu.
    cynnl::Status applyDownloadToCpu(const void* staging, uint64_t bytes, cynnl::CpuNetwork&) const;
    // cynnl::vk::VkNetwork::kTrainStateBytes into dst, then decodeTrainState (step count, loss...).
    cynnl::Status recordTrainStateReadback(VkCommandBuffer, BufferSlice dst) const;
    [[nodiscard]] static cynnl::Result<cynnl::vk::VkNetwork::TrainState>
    decodeTrainState(const void* data, uint64_t bytes);
    // Frozen: recordTrainStep checks its arguments, then records nothing and returns success, so
    // weights, EMA, moments and train state stay exactly as they are and inference is reproducible
    // frame after frame. Uploads, recordInitialize and recordReset still apply.
    void setWeightsFrozen(bool frozen) noexcept;
    [[nodiscard]] bool weightsFrozen() const noexcept;

    // Every record* call returns a Status and records nothing when it fails. Calls on one queue
    // need no host barrier between them; the host's own passes that write the inputs (queries,
    // samples, counts) must be visible to compute, and the session ends with a compute->compute
    // barrier for the passes that read the lobes or the inline network buffers.
    cynnl::Status recordQueryGuide(VkCommandBuffer, BufferSlice queries, BufferSlice lobes,
                                   uint32_t count);
    cynnl::Status recordQueryGuideIndirect(VkCommandBuffer, BufferSlice queries, BufferSlice lobes,
                                           BufferSlice count, uint32_t maxCount = 0);
    // A step with zero samples (direct 0 or GPU count 0) or with non-finite gradients is skipped
    // on the GPU: weights, Adam moments, EMA and step counters do not change.
    cynnl::Status recordTrainStep(VkCommandBuffer, BufferSlice samples, uint32_t count);
    cynnl::Status recordTrainStep(VkCommandBuffer, BufferSlice samples, BufferSlice count,
                                  uint32_t maxCount = 0);
    // With maxFramesInFlight > 0: once per frame, after the frame that last used `slot` has
    // completed on the GPU. No-op otherwise.
    void beginFrame(uint32_t slot) noexcept;
    [[nodiscard]] InlineBindings inlineBindings(bool useEma = true) const;
    // Device-address form (VkNpgCreateInfo::deviceAddressBuffers; fails otherwise). The address of
    // the session's own copy (a 256-byte block per weight set, written at creation, never changed)
    // is what a host passes to a shader that only receives one address (Cyveyl's hostData); 0
    // without deviceAddressBuffers.
    [[nodiscard]] cynnl::Result<InlineGuide> inlineGuide(bool useEma = true) const;
    [[nodiscard]] VkDeviceAddress inlineGuideAddress(bool useEma = true) const noexcept;
    // False for a default-constructed or moved-from session. Every call is safe on such a session:
    // record*/initialize/read* return InvalidArgument, the buffer accessors return empty slices,
    // and network()/config() return an empty network / the default configuration.
    [[nodiscard]] bool valid() const noexcept { return impl_ != nullptr; }
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const;
    [[nodiscard]] const NpgConfig& config() const;
    // dL/dOutput of the last recorded training step, FP32 [count][outputDim], batch-mean scaled.
    [[nodiscard]] BufferSlice outputGradientsBuffer() const;
    // Running mean of the training weights (NpgConfig::normalizeTrainingWeight; empty without it):
    // four floats, the accumulated mean, its normalization, the running mean the weights are
    // divided by, and the mean of the last batch. All zero after an initialization, an upload or a
    // reset.
    [[nodiscard]] BufferSlice weightMeanBuffer() const;
    // Network outputs of the last training forward (VkNetwork::trainOutputsBuffer()).
    [[nodiscard]] BufferSlice trainOutputsBuffer() const;
    // Synchronous (tools and tests): submit and wait. In a frame: recordTrainStateReadback and
    // recordDownloadToCpu.
    cynnl::Result<uint64_t> readStepCount(VkQueue, VkCommandPool) const;
    cynnl::Status downloadToCpu(VkQueue, VkCommandPool, cynnl::CpuNetwork&) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cynpg::vk
