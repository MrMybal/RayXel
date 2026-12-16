#pragma once

#include "rayxel/core/Status.h"
#include "rayxel/core/Types.h"
#include "rayxel/rhi/CommandList.h"
#include "rayxel/rhi/Device.h"
#include "rayxel/scene/Camera.h"

#include <memory>
#include <string>

namespace rayxel::neural {

struct NeuralSettings {
    // CyNRC — Neural Radiance Cache (terminates non-training paths at bounce >= nrcCacheBounce)
    bool enableNrc = false;
    bool trainNrc = true;
    u32 nrcCacheBounce = 1u;

    // CyNPG — Neural Path Guiding (vMF mixture + defensive MIS with OpenPBR BSDF, strictly unbiased)
    bool enableNpg = false;
    bool trainNpg = true;
    f32 npgGuideFraction = 0.5f;
    f32 npgMinRoughness = 0.08f;

    // CyNVC — Neural Visibility Cache (unbiased WRS/RIS light selection weighted by learned visibility)
    bool enableNvc = false;
    bool trainNvc = true;

    // CyNCC — Neural Caustics Cache (photon tracing L->S+->D + neural density cache)
    bool enableNcc = false;
    bool trainNcc = true;
    u32 nccPhotonsPerStep = 65536u;

    // CyBSSRDF — Neural Shape-Adaptive Subsurface Scattering (on materials with sssWeight > 0)
    bool enableBssrdf = false;
    bool bssrdfBurleyFallback = false;

    // CyNKP — Neural Kernel Prediction Denoiser (Mode 2: Diffuse + Specular + A-Trous)
    bool enableNkp = false;
    bool nkpUpscale = false; // CyNKP joint mode, trace at ceil(output / 2) on each axis
    bool nkpAnalyticalFallback = false;
    bool nkpFast = false; // Preserve the neural temporal filter, skip the spatial refinement.

    // Cy3DGNE — 3D-Guided Neural HDR Enhancement
    bool enable3dgne = false;
    bool g3dUseNeuralModel = false; // false = scene-agnostic Analytical Contact AO/SSS polish; true = loaded .cy3dgne look model
    f32 g3dStructureIntensity = 0.65f;
    f32 g3dToneIntensity = 0.35f;

    // CyNFI — Neural Frame Interpolation (synthesizes intermediate frame t in (0, 1))
    bool enableNfi = false;
    f32 nfiFraction = 0.5f;

    // Online training controls
    u32 trainStride = 16u;     // 1 in N pixels traces a full unbiased training path
    bool freezeWeights = false; // Freeze online updates for deterministic accumulation / comparisons
};

struct PostProcessGpuAddresses {
    u64 interpolatedHdr = 0ull;
    u64 guideDepth = 0ull;
    u64 guideMotion = 0ull;
    u64 hdrInOut = 0ull;
    u64 diffDemod = 0ull;
    u64 specDemod = 0ull;
    u64 diffAlbedo = 0ull;
    u64 specAlbedo = 0ull;
    u64 emissive = 0ull;
    u64 depth = 0ull;
    u64 depthNorm = 0ull;
    u64 normalRough = 0ull;
    u64 normalMetallicView = 0ull;
    u64 motionUv = 0ull;
    u64 motionPx = 0ull;
    u64 materialClass = 0ull;
    u64 albedoRough = 0ull;
};

struct NeuralGpuAddresses {
    u64 cynrcData = 0ull;         // cynrc::vk::NrcDeviceData* (BDA)
    u64 nrcAccumBuf = 0ull;       // float4[numPixels] (written by CyNRC recordResolveQueries)
    u64 npgQueriesBuf = 0ull;     // CynpgQuery[numPixels]
    u64 npgLobesBuf = 0ull;       // CynpgLobe[numPixels * npgLobeCount]
    u64 npgTrainSamples = 0ull;   // CynpgTrainingSample[maxNpgTrainSamples]
    u64 npgTrainCount = 0ull;     // uint32_t[1]
    u64 nvcQueriesBuf = 0ull;     // CynvcQuery[numPixels]
    u64 nvcVisOutBuf = 0ull;      // float[numPixels * nvcClusterCount]
    u64 nvcTrainSamples = 0ull;   // CynvcTrainSample[maxNvcTrainSamples]
    u64 nvcTrainCount = 0ull;     // uint32_t[1]
    u64 trainHistoryBuf = 0ull;   // WavefrontTrainHistory[maxTrainPaths]
    u64 trainHistoryCount = 0ull; // uint32_t[1]
    u64 cynccData = 0ull;         // cyncc::vk::NccDeviceData* (BDA)
    u64 nccAccumBuf = 0ull;       // float4[numPixels] (written by CyNCC recordQueryIndirect)
    u64 bssrdfData = 0ull;        // RayXelBssrdfDeviceData* (BDA, 256 bytes)
    u32 npgLobeCount = 4u;
    u32 nvcClusterCount = 32u;
    u32 maxNpgTrainSamples = 16384u;
    u32 maxNvcTrainSamples = 32768u;
    u32 maxTrainPaths = 16384u;
    f32 nvcMinVisibility = 0.05f;
};

enum class NdlModel : u32 { Lite, Balanced, Ultra };

struct NdlSettings {
    static constexpr u32 maxPoints = 16384u;
    static constexpr u32 maxSpp = 32u;
    NdlModel model = NdlModel::Balanced;
    u32 profile = 0u; // classic, quality, split, game
    u32 seed = 42u;
    bool mixed = true, temporal = true, logHDR = true;
    bool grid = true; // Blend the guide without restarting training.
    bool gtao = false, ssgi = false;
    [[nodiscard]] bool screenLighting() const noexcept { return profile == 3 && (gtao || ssgi); }
    [[nodiscard]] const char* profileName() const {
        return profile == 3 ? "game" : profile == 2 ? "split" : profile == 1 ? "quality" : "classic";
    }
    u32 points = 0u; // unique training pixels per frame, 0 = automatic
    u32 spp = 1u;    // paths averaged per training pixel
    u32 steps = 2u;  // optimizer steps on that batch

    [[nodiscard]] bool valid() const {
        return profile <= 3u && model <= NdlModel::Ultra && points <= maxPoints && spp >= 1u && spp <= maxSpp &&
               (steps == 1u || steps == 2u);
    }
    [[nodiscard]] const char* modelName() const {
        switch (model) {
        case NdlModel::Lite: return "lite";
        case NdlModel::Balanced: return "balanced";
        case NdlModel::Ultra: return "ultra";
        }
        return "invalid";
    }
};

struct NdlBuffers {
    rhi::BufferHandle gbuffer{}, samples{}, hdr{}, lobes{};
    rhi::BufferHandle direct{}, guide{}, probes{};
    rhi::BufferHandle reflections{}, reconstructed{};
};

struct NeuralHubInfo {
    bool ndlReady = false;
    u64 ndlUpdates = 0;
    u64 ndlFrames = 0;
    bool available = false;
    std::string inferBackend;
    std::string trainBackend;
    u64 allocatedDeviceBytes = 0ull;
    bool nrcReady = false, npgReady = false, nvcReady = false, nccReady = false;
    bool bssrdfReady = false;
    bool nkpNeural = false;
    bool nfiNeural = false;
    bool g3dModelLoaded = false;
    bool hasCoopVec = false;
    bool hasCoopMat = false;
};

// Queries CyNNL's required Vulkan extensions & feature chain during Device creation.
// Must outlive the rhi::Device created with its callback().
class NeuralDeviceRequest {
public:
    // Wavefront batched inference/training uses VK_KHR_cooperative_matrix Tensor Cores by default
    // (sub-second pipeline creation). Set enableCoopVec=true with a disk pipelineCachePath for
    // inline VK_NV_cooperative_vector shaders.
    explicit NeuralDeviceRequest(bool enableCoopVec = false, bool enableCoopMat = true);
    ~NeuralDeviceRequest();

    NeuralDeviceRequest(const NeuralDeviceRequest&) = delete;
    NeuralDeviceRequest& operator=(const NeuralDeviceRequest&) = delete;

    [[nodiscard]] rhi::HostDeviceRequestCallback callback();
    [[nodiscard]] bool usable() const noexcept;

private:
    friend class NeuralHub;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Owns the shared CyNNL VkContext and the GPU sessions for CyNRC, CyNPG, and CyNVC,
// plus the Wavefront SoA exchange buffers. Creates NO VkDevice and NO threads.
class NeuralHub {
public:
    NeuralHub();
    ~NeuralHub();

    NeuralHub(const NeuralHub&) = delete;
    NeuralHub& operator=(const NeuralHub&) = delete;

    [[nodiscard]] Status initialize(rhi::Device& device, const NeuralDeviceRequest& request,
                                    scene::Vec3f sceneBoundsMin = {-1.5f, -0.5f, -1.5f},
                                    scene::Vec3f sceneBoundsMax = {1.5f, 2.5f, 1.5f});
    void shutdown();

    [[nodiscard]] bool isInitialized() const noexcept;
    [[nodiscard]] NeuralHubInfo info() const;

    // Online deferred lighting. The weights live across frames and camera moves.
    void resetNdl() noexcept;
    [[nodiscard]] Status ensureNdl(const void* scene, u64 contentVersion, u32 width, u32 height, u32 scale,
                                   const NdlSettings& cfg);
    [[nodiscard]] Status selectNdl(rhi::CommandList&, const NdlBuffers&, u32 width, u32 height, u32 points, bool moving, bool resetHistory = false);
    [[nodiscard]] Status recordNdl(rhi::CommandList& cmd, const NdlBuffers& buffers, u32 width, u32 height,
                                   u32 scale, u32 trainingSamples, u32 steps, float pixelSpread = 0.f);
    [[nodiscard]] Status ensurePixelCapacity(u32 numPixels);
    [[nodiscard]] Status ensureSessionsFor(const NeuralSettings& settings);
    [[nodiscard]] Status ensurePostSessionsFor(u32 width, u32 height, const NeuralSettings& settings);
    [[nodiscard]] Status setSceneBounds(scene::Vec3f boundsMin, scene::Vec3f boundsMax);
    [[nodiscard]] Status resetNetworks(u64 seed = 42ull);

    [[nodiscard]] NeuralGpuAddresses gpuAddresses() const noexcept;
    [[nodiscard]] bool hasInterpolatedFrame() const noexcept;
    [[nodiscard]] PostProcessGpuAddresses postProcessAddresses() const noexcept;
    [[nodiscard]] bool hasAnyPostProcess(const NeuralSettings& settings) const noexcept {
        return settings.enableNkp || settings.enable3dgne || settings.enableNfi;
    }

    // Recorded directly into RayXel's active Graphics/Compute CommandList:
    // 1. Before WavefrontGenerate: resets CyNRC counters/NrcDeviceData, clears nrcAccum/train counts.
    [[nodiscard]] Status recordBeginSample(rhi::CommandList& cmd, const NeuralSettings& settings,
                                           u32 numPixels);

    // 2. One contiguous slice of the hit queue. Keep inference scratch bounded even at 4K.
    static constexpr u32 bounceBatchSize = 1u << 20;
    [[nodiscard]] Status recordBounceQueries(rhi::CommandList& cmd,
                                             rhi::BufferHandle countersBuf,
                                             u64 surfaceHitCountOffset,
                                             u32 maxHits,
                                             const NeuralSettings& settings,
                                             u32 firstHit = 0);

    // 3. After Wavefront bounce loop & FinalizeTraining: resolves CyNRC queries -> nrcAccumBuf,
    //    and executes online training steps for CyNRC, CyNPG, and CyNVC.
    [[nodiscard]] Status recordResolveQueries(rhi::CommandList& cmd, u32 numPixels,
                                              const NeuralSettings& settings);
    [[nodiscard]] Status recordOnlineTraining(rhi::CommandList& cmd,
                                              const NeuralSettings& settings);

    // 4. After csWavefrontPackPostAovs: executes CyNKP -> Cy3DGNE -> CyNFI in sequence,
    //    leaving final reconstructed linear HDR in postProcessAddresses().hdrInOut.
    [[nodiscard]] Status recordPostProcess(rhi::CommandList& cmd, u32 width, u32 height,
                                           const NeuralSettings& settings, bool resetHistory,
                                           f32 jitterX = 0, f32 jitterY = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rayxel::neural
