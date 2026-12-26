#pragma once

#include <array>

#include "rayxel/core/Status.h"
#include "rayxel/core/Types.h"
#include "rayxel/neural/NeuralHub.h"
#include "rayxel/rhi/Device.h"
#include "rayxel/rhi/Resources.h"
#include "rayxel/rhi/Swapchain.h"
#include "rayxel/scene/Scene.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rayxel::render {

// Present the full render, keeping square pixels. Input uses the same rectangle.
[[nodiscard]] constexpr Rect2D fittedRenderArea(Extent2D frame, Extent2D window) noexcept {
    if (!frame.width || !frame.height || !window.width || !window.height) return {};
    const auto scaled = [](u32 value, u32 numerator, u32 denominator) {
        const auto size = (static_cast<u64>(value) * numerator + denominator / 2u) / denominator;
        return size ? static_cast<u32>(size) : 1u;
    };
    Extent2D area = window;
    if (static_cast<u64>(frame.width) * window.height > static_cast<u64>(frame.height) * window.width)
        area.height = scaled(window.width, frame.height, frame.width);
    else
        area.width = scaled(window.height, frame.width, frame.height);
    return {{static_cast<i32>((window.width - area.width) / 2u),
             static_cast<i32>((window.height - area.height) / 2u)}, area};
}

enum class RenderProfile : u32 {
    OfflineUnbiased = 0u,
    OfflineNeural = 1u,
    InteractiveViewport = 2u,
    RealtimePreview = 3u,
    NeuralDeferred = 4u,
};

enum class ToneMapOperator : u32 {
    AgX = 0u,
    ACES = 1u,
    Linear = 2u,
    Filmic = 3u,
};

enum class AovType : u32 {
    Combined = 0u,
    Albedo = 1u,
    Normal = 2u,
    Depth = 3u,
    Emission = 4u,
    Motion = 5u,
    Variance = 6u,
    Diffuse = 7u,
    Specular = 8u,
    Cryptomatte = 9u,
    DiffuseDirect = 10u,
    DiffuseIndirect = 11u,
    SpecularDirect = 12u,
    SpecularIndirect = 13u,
    DiffuseAlbedo = 14u,
    SpecularAlbedo = 15u,
    RawCombined = 16u,
};

struct RenderSettings {
    RenderProfile profile = RenderProfile::OfflineUnbiased;
    u32 width = 1280u;
    u32 height = 720u;
    u32 maxBounces = 8u;
    u32 samplesPerStep = 1u; // clamped to [1, 16]
    f32 fireflyClamp = 0.0f; // 0 = strictly unbiased
    bool stabilize = false; // average reconstructed static views, reset on motion
    bool randomWalkSss = false; // homogeneous diffusion for closed, opaque dielectrics
    f32 indirectClamp = 0.0f; // luminance limit per sample, excluding primary emission and direct lighting
    f32 adaptiveThreshold = 0.0f; // Welford relative stderr threshold (0 = disabled)
    u32 adaptiveMinSamples = 16u;
    bool enableRestirPt = false; // replay full paths instead of separate DI/GI
    neural::NdlSettings ndl{};
    u32 ndlScale = 2u; // CyNDL inference divisor per axis, 1, 2 or 4
    bool gpuTiming = false;
    bool dofTemporal = true, dofStrict = false, dofExport = false;
    u32 dofDebug = 0, dofBlades = 0;
    f32 dofCap = 7.f, dofRotation = 0;
    std::string dofModel;
    u32 ptCandidates = 1u; // fresh paths per primary sample, before temporal and spatial reuse
    bool ptMis = false;    // sample finite emitters with both BSDF and light strategies
    bool enableRestir = false;    // 1-SPP Realtime ReSTIR DI + GI (auto-enabled by RealtimePreview)
    ToneMapOperator toneMap = ToneMapOperator::AgX;
    AovType displayAov = AovType::Combined;
    f32 exposure = 1.0f;
    bool resetAccumulation = false;
    neural::NeuralSettings neural{};

    static constexpr u32 qualitySamples = 512u;
    [[nodiscard]] static RenderSettings highQuality() {
        RenderSettings result{};
        result.samplesPerStep = 8;
        result.maxBounces = 12;
        result.indirectClamp = 10.0f;
        result.randomWalkSss = true;
        return result;
    }
};

struct RenderStats {
    u32 accumulatedSamples = 0u;
    u32 frameIndex = 0u;
    u32 stableFrames = 0u;
    u32 ndlTrainingPaths = 0u; // zero while frozen
    u32 ndlTracedPaths = 0u; // for the training and the correction of the image, which goes on while frozen
    u32 ndlProbePaths = 0u;
    u32 ndlPoints = 0u; // configured batch after clipping to the image, even while frozen
    u64 ndlUpdates = 0u;
    u64 ndlFrames = 0u;
    bool ndlPretrained = false;
    u32 neuralMaterials = 0u; // CyNM networks evaluated by the last step
    f64 lastStepMs = 0.0;
    std::string dofStatus;
    f64 gpuDofMs = 0;
    f64 gpuStepMs = 0, gpuPathsMs = 0, gpuNdlMs = 0;
    u32 width = 0u;
    u32 height = 0u;
};

class RenderSession {
public:
    explicit RenderSession(rhi::Device& device);
    ~RenderSession();

    RenderSession(const RenderSession&) = delete;
    RenderSession& operator=(const RenderSession&) = delete;

    // Loads precompiled RayXel Wavefront & PostProcess SPIR-V shaders from `shaderDir`.
    [[nodiscard]] Status initialize(std::string_view shaderDir);
    void shutdown();

    // Attaches an optional NeuralHub (not owned) for CyNRC / CyNPG / CyNVC acceleration.
    void setNeuralHub(neural::NeuralHub* hub) noexcept { neuralHub_ = hub; }
    [[nodiscard]] neural::NeuralHub* neuralHub() const noexcept { return neuralHub_; }

    // Advances progressive path tracing by `settings.samplesPerStep` samples and resolves display AOV.
    [[nodiscard]] Status renderStep(scene::Scene& scene, const RenderSettings& settings);

    // Final-frame HDR filter. Repeated calls on the same frame are harmless.
    // The progressive accumulator, RawCombined and all guide AOVs stay intact.
    [[nodiscard]] static bool hasOidn() noexcept;
    [[nodiscard]] Status denoiseOidn(bool forceCpu = false, bool fast = false, bool rawNative = false);
    [[nodiscard]] std::string_view oidnBackend() const noexcept { return oidnBackend_; }

    // Presents the resolved display texture to a Swapchain (resizes/rebuilds present pipeline if needed).
    [[nodiscard]] bool hasInterpolatedFrame() const noexcept { return hasInterpolatedFrame_; }
    [[nodiscard]] Status presentInterpolatedToSwapchain(rhi::Swapchain& swapchain);
    // A positive split shows the raw trace on the left, without changing any saved image.
    [[nodiscard]] Status presentToSwapchain(rhi::Swapchain& swapchain, f32 rawSplit = 0.0f);

    // Resets progressive accumulation on next renderStep.
    void resetAccumulation() noexcept { forceReset_ = true; }

    // Shows the last rendered frame with another view, tone curve or exposure (RenderSettings::exposure).
    // Nothing is traced: a finished image stays finished.
    [[nodiscard]] Status setDisplay(AovType aov, ToneMapOperator toneMap, f32 exposure);

    [[nodiscard]] const RenderStats& stats() const noexcept { return stats_; }
    [[nodiscard]] rhi::TextureHandle displayTexture() const noexcept { return displayTex_; }
    [[nodiscard]] rhi::TextureHandle aovTexture(AovType aov) const noexcept;

    // CPU readbacks (waits for GPU idle on the session's last submission)
    [[nodiscard]] Status readDisplayRgba8(std::vector<u8>& outRgba8);
    [[nodiscard]] Status readDisplayRgba8(std::span<u8> outRgba8); // width * height * 4 bytes, e.g. shared memory
    [[nodiscard]] Status readInterpolatedRgba8(std::vector<u8>& outRgba8);
    [[nodiscard]] Status readAovRgba32f(AovType aov, std::vector<f32>& outRgba32f);
    [[nodiscard]] Status readAovRgba32f(AovType aov, std::span<f32> outRgba32f); // width * height * 4 values

    [[nodiscard]] Status exportLens(std::string_view path);
    // Built-in image export helpers (PPM 8-bit sRGB, Radiance HDR RGBE linear, Multi-layer OpenEXR + Cryptomatte)
    [[nodiscard]] Status saveDisplayPpm(const std::filesystem::path& filePath);
    [[nodiscard]] Status saveCombinedHdr(const std::filesystem::path& filePath);
    [[nodiscard]] Status saveMultiLayerExr(const std::filesystem::path& filePath);

private:
    [[nodiscard]] Status createResources();
    [[nodiscard]] Status readTextureRgba8(rhi::TextureHandle texture, std::vector<u8>& outRgba8);
    [[nodiscard]] Status readTextureRgba8(rhi::TextureHandle texture, std::span<u8> outRgba8);
    [[nodiscard]] Status readback(rhi::TextureHandle texture, Extent2D extent, void* dst, u64 bytes);
    [[nodiscard]] Status loadComputePipeline(std::string_view spvPath, std::string_view entry,
                                             std::string_view debugName,
                                             rhi::ShaderHandle& outShader,
                                             rhi::PipelineHandle& outPipeline);
    [[nodiscard]] Status ensurePipelines(bool wavefront, bool transport, bool sky, bool restir, bool restirDiGi, bool post);
    [[nodiscard]] Status ensureSurfacePipeline(bool materials, bool transport, bool sky);
    [[nodiscard]] Status ensureShadowQueue(bool both);
    [[nodiscard]] Status ensurePresentPipeline(rhi::Format swapchainFormat);
    [[nodiscard]] Status presentTexture(rhi::Swapchain& swapchain, rhi::TextureHandle source, f32 rawSplit = 0.0f);
    [[nodiscard]] Status ensureResolutionResources(u32 width, u32 height, bool upscale, bool restir, bool wavefront, u32 ndlPaths, bool quality, bool guided);
    void destroyResolutionResources();
    [[nodiscard]] Status publishOidn(const std::vector<f32>& rgba);
    [[nodiscard]] Status readRawAov(AovType aov, std::vector<f32>& out, bool beforeDof = false);
    [[nodiscard]] Status readRawAov(AovType aov, std::span<f32> out, bool beforeDof = false);

    struct DofPush {
        u32 src, depth, dst, width;
        u32 height, halfRes, history, tone;
        f32 tanY, invFocus, scale, exposure;
        u64 interpolated;
        u64 weights, samples, previous, current;
        u32 hidden, spp, debug, motion;
        f32 cap, rotation;
        u32 blades, temporal;
    };
    void recordDof(rhi::CommandList& cmd, const DofPush& pc);
    DofPush lastDof_{};
    rhi::BufferHandle lensBuf_{}, weightsBuf_{}, dofHist_[2]{};
    u64 lensBytes_ = 0;
    u32 hidden_ = 0, exportedSpp_ = 0, exportedBounces_ = 0;
    bool readable_ = false;
    std::string modelKey_;
    bool dofResolved_ = false;
    bool dofInitialized_ = false;
    scene::DofMode lastDofMode_ = scene::DofMode::Off;
    f32 lastFocus_ = 0, lastAperture_ = 0;
    rhi::ShaderHandle shDof_{};
    rhi::PipelineHandle pipeDof_{};
    rhi::TextureHandle dofHdrTex_{};

    rhi::Device& device_;
    std::string shaderDir_;
    bool initialized_ = false;
    bool created_ = false; // something to release, even after a failed initialize()

    // Shaders & Pipelines
    rhi::ShaderHandle shGen_{}, shPrepIsect_{}, shPrepShade_{}, shPrepShadow_{};
    rhi::ShaderHandle shIsect_{}, shShadeBg_{}, shShadow_{};
    rhi::ShaderHandle shShadeSurf_[2][2][2]{};  // [CyNM materials][neural transport][HDRI sampling]
    rhi::ShaderHandle shPrepNeural_{}, shFinalizeTrain_{}, shTraceCaustics_{};
    neural::NdlBuffers ndlBuffers_{};
    u32 ndlPathCapacity_ = 0u;
    bool ndlQuality_ = false;
    bool ndlHadMotion_ = false;
    rhi::BufferHandle ndlHistory_[2]{};
    u32 ndlPing_ = 0;
    u32 lastNdlScale_ = 0;
    neural::NdlSettings lastNdl_{};
    bool lastNdlFrozen_ = false;
    bool ndlProbesValid_ = false;
    rhi::ShaderHandle shNdlProbes_{}, shNdlGuide_{};
    rhi::PipelineHandle pipeNdlProbes_{}, pipeNdlGuide_{};
    rhi::ShaderHandle shNdlTrack_{};
    rhi::PipelineHandle pipeNdlTrack_{};
    rhi::QueryPoolHandle timingPool_{};
    rhi::ShaderHandle shNdlGbuffer_{}, shNdlTargets_{}, shNdlResolve_{};
    rhi::PipelineHandle pipeNdlGbuffer_{}, pipeNdlTargets_{}, pipeNdlResolve_{};
    rhi::ShaderHandle shAccum_{}, shPackPostAovs_{}, shResolvePostHdr_{}, shToneMap_{};
    rhi::ShaderHandle shRestirGbuf_{}, shRestirDiInit_{}, shRestirDiReuse_{};
    rhi::ShaderHandle shRestirGiInit_[2]{}, shRestirGiReuse_[2]{};   // [HDRI sampling]
    rhi::ShaderHandle shPtTemporal_[2][2]{}, shPtSpatial_[2][2]{};   // [directional lights only][HDRI sampling]
    rhi::ShaderHandle shPresentVs_{}, shPresentFs_{};

    rhi::PipelineHandle pipeGen_{}, pipePrepIsect_{}, pipePrepShade_{}, pipePrepShadow_{};
    rhi::PipelineHandle pipeIsect_{}, pipeShadeBg_{}, pipeShadow_{};
    rhi::PipelineHandle pipeShadeSurf_[2][2][2]{};
    rhi::PipelineHandle pipePrepNeural_{}, pipeFinalizeTrain_{}, pipeTraceCaustics_{};
    rhi::PipelineHandle pipeAccum_{}, pipePackPostAovs_{}, pipeResolvePostHdr_{}, pipeToneMap_{};
    rhi::PipelineHandle pipeRestirGbuf_{}, pipeRestirDiInit_{}, pipeRestirDiReuse_{};
    rhi::PipelineHandle pipeRestirGiInit_[2]{}, pipeRestirGiReuse_[2]{};
    rhi::PipelineHandle pipePtTemporal_[2][2]{}, pipePtSpatial_[2][2]{};
    rhi::PipelineHandle pipePresent_{};
    rhi::Format presentPipelineFormat_ = rhi::Format::Undefined;
    rhi::SamplerHandle linearSampler_{};

    // Resolution-dependent Wavefront SoA buffers & AOV textures
    u32 traceWidth_ = 0, traceHeight_ = 0;
    bool hasInterpolatedFrame_ = false;
    rhi::TextureHandle interpolatedDisplay_{};
    u32 allocWidth_ = 0u;
    u32 allocHeight_ = 0u;
    rhi::BufferHandle pathStatesBuf_{};
    rhi::BufferHandle activeQueueBuf_{};
    rhi::BufferHandle nextQueueBuf_{};
    rhi::BufferHandle missQueueBuf_{};
    rhi::BufferHandle hitQueueBuf_{};
    rhi::BufferHandle shadowQueueBuf_{};
    u64 queueCapacity_ = 0ull;       // paths in flight
    u64 shadowQueueCapacity_ = 0ull; // shadow rays per bounce
    rhi::BufferHandle countersBuf_{};
    rhi::BufferHandle paramsBuf_{};
    rhi::BufferHandle neuralParamsBuf_{};
    rhi::BufferHandle postParamsBuf_{};
    rhi::BufferHandle restirParamsBuf_{};
    rhi::BufferHandle readbackBuf_{};
    u64 readbackBytes_ = 0;

    // Primary surface G-Buffer & ReSTIR DI/GI spatiotemporal reservoir ping-pong buffers
    rhi::BufferHandle primarySurfBuf_[2]{};
    rhi::BufferHandle restirDiBuf_[3]{}; // [0]=prev, [1]=cur, [2]=out
    rhi::BufferHandle restirGiBuf_[3]{};
    rhi::BufferHandle restirDirectDiffBuf_{};
    rhi::BufferHandle restirDirectSpecBuf_{};
    u32 restirPing_ = 0u;
    bool restirHistoryValid_ = false;

    neural::NeuralHub* neuralHub_ = nullptr;
    u32 lastNeuralMask_ = 0u;
    bool lastUsedPostProcess_ = false;
    struct OidnState;
    std::shared_ptr<OidnState> oidnState_;
    bool oidnGpuFailed_ = false; // do not start a GPU device again for every frame
    std::string oidnBackend_;
    ToneMapOperator lastToneMap_ = ToneMapOperator::AgX;
    AovType lastDisplayAov_ = AovType::Combined;
    f32 lastExposure_ = 1.0f, lastCameraExposure_ = 1.0f;
    std::array<u32, 16> lastToneMapPass_{}; // push constants

    rhi::TextureHandle accumHdrTex_{};
    rhi::TextureHandle reconstructedHdrTex_{};
    rhi::TextureHandle aovAlbedoTex_{};
    rhi::TextureHandle aovNormalTex_{};
    rhi::TextureHandle aovEmissionTex_{};
    rhi::TextureHandle aovMotionTex_{};
    rhi::TextureHandle aovDiffuseTex_{};
    rhi::TextureHandle aovSpecularTex_{};
    // Contiguous AovType range Cryptomatte .. SpecularAlbedo
    rhi::TextureHandle productionTex_[7]{};
    rhi::TextureHandle varianceTex_{};
    rhi::TextureHandle displayTex_{};
    bool texturesInitialized_ = false;

    // Progressive state
    u32 lastMaxBounces_ = 0u;
    u32 lastPtCandidates_ = 1u, lastNrcBounce_ = 1u;
    bool lastPtMis_ = false;
    bool lastRandomWalkSss_ = false;
    f32 lastIndirectClamp_ = 0.0f;
    f32 lastFireflyClamp_ = 0.0f;
    u64 lastContentVersion_ = 0ull, lastWorldVersion_ = 0ull;
    u32 lastNdlTraced_ = 0u;
    u64 failedMaterials_ = 0ull; // content version whose CyNM networks could not be loaded
    bool contentEdited_ = false;
    const scene::Scene* lastScene_ = nullptr;
    u32 lastPostMask_ = 0u;
    u64 lastSceneVersion_ = 0ull;
    bool forceReset_ = true;
    RenderStats stats_{};
};

} // namespace rayxel::render
