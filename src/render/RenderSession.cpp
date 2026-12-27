#include "rayxel/render/RenderSession.h"

#include "rayxel/core/Log.h"
#include "rayxel/core/Version.h"
#include "rayxel/io/ExrWriter.h"

#include <algorithm>
#include <cyndl/core.hpp>
#include <cyndof/train/data.hpp>
#include <cstdio>
#include <cyndl/quality.hpp>
#include <cynkp/core/math.hpp>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

namespace rayxel::render {

namespace {
// Fixed world-space volume for Showcase and Cornell. Keep the screen paths
// first in the queue, so their random sequence is independent of the probes.
constexpr u32 kNdlDim = 6;
constexpr u32 kNdlProbes = kNdlDim * kNdlDim * kNdlDim;
constexpr u32 kNdlRays = 16;
constexpr u32 kNdlProbePaths = kNdlProbes * kNdlRays;

// Must match WavefrontCommon.slang exactly (scalar layout)
struct alignas(16) GpuPrimarySurface {
    f32 posAndDepth[4];
    f32 normalAndMatId[4];
    f32 diffAlbedoAndRough[4];
    f32 specAlbedoAndMeta[4];
    f32 emissionAndObjId[4];
    f32 geomNormalAndFlags[4];
};
static_assert(sizeof(GpuPrimarySurface) == 96, "GpuPrimarySurface size mismatch");

struct GpuWavefrontPathState {
    f32 radiance[3];
    u32 rngState;
    f32 throughput[3];
    u32 flags;
    f32 rayOrigin[3];
    f32 prevBsdfPdf;
    f32 rayDir[3];
    u32 bounce;
    f32 aovAlbedo[4];
    f32 aovNormal[4];
    f32 aovExtra[4];
    f32 aovMotion[2];
    u32 pixelIndex;
    u32 trainSlot;
    f32 diffRadiance[3];
    f32 primaryHitDist;
    f32 specRadiance[3];
    u32 primaryFlags;
    f32 primaryEmission[3];
    f32 padPath0;
    f32 directDiffuse[4];
    f32 directSpecular[4];
    f32 rayTMin;
};
static_assert(sizeof(GpuWavefrontPathState) == 212, "WavefrontPathState size mismatch");

struct alignas(16) GpuWavefrontHit {
    u32 pathIndex;
    u32 instanceIndex;
    u32 primitiveIndex;
    u32 frontFace;
    f32 bary[2];
    f32 tHit;
    u32 pad0;
};
static_assert(sizeof(GpuWavefrontHit) == 32, "WavefrontHit size mismatch");

struct alignas(16) GpuWavefrontShadowRay {
    f32 origin[3];
    f32 tMax;
    f32 dir[3];
    u32 pathIndex;
    f32 radiance[3];
    u32 trainSlot;
    f32 localDirect[3];
    u32 meta;
    f32 worldPos[3];
    f32 pad0;
    f32 diffuseRadiance[3];
    f32 pad1;
};
static_assert(sizeof(GpuWavefrontShadowRay) == 96, "WavefrontShadowRay size mismatch");

struct alignas(16) GpuReservoirDi {
    f32 samplePos[3];
    u32 lightIndex;
    f32 weightSum;
    f32 W;
    f32 M;
    u32 flags;
};
static_assert(sizeof(GpuReservoirDi) == 32);

struct alignas(16) GpuReservoirGi {
    f32 samplePos[3];
    f32 W;
    f32 sampleNormal[3];
    f32 M;
    f32 sampleRad[3];
    f32 weightSum;
    f32 directDelta[3];
    u32 flags;
};
static_assert(sizeof(GpuReservoirGi) == 64);

struct alignas(16) GpuWavefrontNeuralParams {
    u64 cynrcData;
    u64 nrcAccumBuf;
    u64 npgQueries;
    u64 npgLobes;
    u64 npgTrainSamples;
    u64 npgTrainCount;
    u64 nvcQueries;
    u64 nvcVisOut;
    u64 nvcTrainSamples;
    u64 nvcTrainCount;
    u64 trainHistory;
    u64 trainHistoryCount;
    u64 cynccData;
    u64 nccAccumBuf;
    u64 bssrdfData;

    f32 cameraWorld[3];
    u32 flags;
    u32 nrcCacheBounce;
    u32 trainStride;
    f32 npgGuideFraction;
    f32 npgMinRoughness;
    u32 npgLobeCount;
    u32 nvcClusterCount;
    u32 maxNpgTrainSamples;
    u32 maxNvcTrainSamples;
    u32 maxTrainPaths;
    f32 nvcMinVisibility;
    u32 frameSeed;
    u32 nccPhotonCount;
    u32 nccCasterCount;
    u32 queryBatchSize;
    f32 nccCasters[16][4];
};
static_assert(sizeof(GpuWavefrontNeuralParams) == 448, "WavefrontNeuralParams size mismatch");

struct alignas(16) GpuIndirectDispatchCmd {
    u32 x, y, z, pad;
};

// Every indirect neural count must satisfy minStorageBufferOffsetAlignment.
struct alignas(256) GpuWavefrontCounters {
    u32 surfaceHitCount;
    u32 activeRayCount;
    u32 nextRayCount;
    u32 missCount;
    u32 shadowRayCount;
    u32 shadowDispatchCount;
    u32 pad1;
    u32 pad2;
    GpuIndirectDispatchCmd intersectCmd;
    GpuIndirectDispatchCmd missCmd;
    GpuIndirectDispatchCmd surfaceCmd;
    GpuIndirectDispatchCmd shadowCmd;
};
static_assert(sizeof(GpuWavefrontCounters) == 256, "WavefrontCounters size mismatch");
static_assert(offsetof(GpuWavefrontCounters, surfaceHitCount) == 0);
static_assert(offsetof(GpuWavefrontCounters, intersectCmd) == 32);
static_assert(offsetof(GpuWavefrontCounters, missCmd) == 48);
static_assert(offsetof(GpuWavefrontCounters, surfaceCmd) == 64);
static_assert(offsetof(GpuWavefrontCounters, shadowCmd) == 80);

constexpr u32 kStraightSheets = 8u; // sheets a path may cross on top of its bounces

struct GpuWavefrontParams {
    u64 camera;
    u64 meshes;
    u64 instances;
    u64 materials;
    u64 lights;
    u64 environment;

    u64 pathStates;
    u64 activeQueue;
    u64 nextQueue;
    u64 missQueue;
    u64 hitQueue;
    u64 shadowQueue;
    u64 counters;
    u64 neural;
    u64 primarySurfaces;

    u32 width;
    u32 height;
    u32 lightCount;
    u32 tlasIndex;
    u32 maxBounces;
    u32 sampleIndex;
    u32 frameIndex;
    u32 bounceIndex;
    f32 fireflyClamp;
    u32 accumHdrIndex;
    u32 aovAlbedoIndex;
    u32 aovNormalIndex;
    u32 aovEmissionIndex;
    u32 aovMotionIndex;
    u32 varianceIndex;
    u32 flags;
    u32 aovDiffuseIndex;
    u32 aovSpecularIndex;
    f32 adaptiveThreshold;
    u32 adaptiveMinSamples;
    u32 hasMotion;
    u32 production[7];
    f32 jitterX, jitterY;
    f32 indirectClamp;
    u32 stableFrames;
    u64 ptReplay; // ReSTIR parameters when evaluating a batched candidate.
    u64 ndlGbuffer, ndlSamples, ndlHdr, ndlLobes;
    f32 ndlCameraWorld[3];
    u32 ndlCount;
    u64 ndlDirect, ndlGuide, ndlProbes;
    u32 ndlDim, ndlRays;
    // Classic ping-pong history, or Game reflection guide and reconstructed HDR.
    u64 ndlPrevious, ndlCurrent;
    u32 ndlResolvedIndex, ndlScreen;
    u32 lensFrame, areaLightCount;
    u64 lensSamples;
    u32 lensSpp, lensSlot;
    u64 neuralMaterials; // CyNM table, 0 = OpenPBR everywhere
    u64 skyShadowQueue; // second half of the shadow queue, for paths that sample both a light and the HDRI
};
static_assert(offsetof(GpuWavefrontParams, ptReplay) == 248);
static_assert(offsetof(GpuWavefrontParams, ndlCount) == 300);
static_assert(offsetof(GpuWavefrontParams, ndlDirect) == 304);
static_assert(offsetof(GpuWavefrontParams, ndlPrevious) == 336);
static_assert(offsetof(GpuWavefrontParams, neuralMaterials) == 384);
static_assert(sizeof(GpuWavefrontParams) == 400, "WavefrontParams size mismatch");

struct alignas(16) GpuPostAovParams {
    u64 camera;
    u64 primarySurfaces;
    u64 hdrInOut;
    u64 diffDemodOut;
    u64 specDemodOut;
    u64 diffAlbedoOut;
    u64 specAlbedoOut;
    u64 emissiveOut;
    u64 depthOut;
    u64 depthNormOut;
    u64 normalRoughOut;
    u64 normalMetallicViewOut;
    u64 motionUvOut;
    u64 motionPxOut;
    u64 materialClassOut;
    u64 albedoRoughOut;

    u32 width;
    u32 height;
    u32 accumHdrIndex;
    u32 aovAlbedoIndex;
    u32 aovNormalIndex;
    u32 aovEmissionIndex;
    u32 aovMotionIndex;
    u32 aovDiffuseIndex;
    u32 aovSpecularIndex;
    u32 outReconstructedHdrIndex;
    u32 outputWidth, outputHeight;
    u64 interpolatedHdr, guideDepth, guideMotion;
    u32 diffAlbedoIndex, specAlbedoIndex;
    u32 interpolatedIndex, toneMapOp;
    f32 exposure;
    u32 interpolate;
    u64 scene;
};
static_assert(sizeof(GpuPostAovParams) == 240);

struct alignas(16) GpuRestirParams {
    u64 camera;
    u64 meshes;
    u64 instances;
    u64 materials;
    u64 lights;
    u64 environment;

    u64 curSurfaces;
    u64 prevSurfaces;
    u64 prevDi;
    u64 curDi;
    u64 outDi;
    u64 prevGi;
    u64 curGi;
    u64 outGi;
    u64 directDiffBuf;
    u64 directSpecBuf;

    u32 width;
    u32 height;
    u32 lightCount;
    u32 tlasIndex;
    u32 frameIndex;
    u32 historyValid;
    f32 fireflyClamp;
    u32 accumHdrIndex;
    u32 aovAlbedoIndex;
    u32 aovNormalIndex;
    u32 aovEmissionIndex;
    u32 aovMotionIndex;
    u32 varianceIndex;
    u32 aovDiffuseIndex;
    u32 aovSpecularIndex;
    u32 hasMotion;
    u32 production[7];
    u32 maxBounces;
    f32 jitterX, jitterY;
    u32 upscale;
    u32 ptCandidates;
    u64 prevPt, curPt, outPt;
    u32 ptFlags;
    f32 indirectClamp;
    u32 areaLightCount;
    u32 straightSheets;
};
static_assert(offsetof(GpuRestirParams, prevPt) == 240);
static_assert(offsetof(GpuRestirParams, ptFlags) == 264);
static_assert(offsetof(GpuRestirParams, areaLightCount) == 272);
static_assert(sizeof(GpuRestirParams) == 288);

struct ToneMapPushConstants {
    u32 accumHdrIndex;
    u32 aovAlbedoIndex;
    u32 aovNormalIndex;
    u32 aovEmissionIndex;
    u32 aovMotionIndex;
    u32 varianceIndex;
    u32 aovDiffuseIndex;
    u32 aovSpecularIndex;
    u32 outDisplayIndex;
    u32 width;
    u32 height;
    u32 toneMapOp;
    u32 aovViewMode;
    f32 exposure;
    u32 upscale;
    u32 pad1;
};
static_assert(sizeof(ToneMapPushConstants) == 64);

struct PresentPushConstants {
    u32 displayTexIndex;
    u32 samplerIndex;
    u32 swapchainIsSrgb;
    u32 rawTexIndex;
    u32 splitX;
    u32 traceScale;
    u32 toneMapOp;
    f32 exposure;
};
static_assert(sizeof(PresentPushConstants) == 32);

Result<std::vector<u32>> readSpirvFile(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        return Result<std::vector<u32>>::error(StatusCode::NotFound,
                                               "Failed to open SPIR-V shader: " + pathText(path));
    }
    const std::streamsize byteSize = f.tellg();
    if (byteSize <= 0 || (byteSize % 4) != 0) {
        return Result<std::vector<u32>>::error(StatusCode::InvalidArgument,
                                               "Invalid SPIR-V file size: " + pathText(path));
    }
    std::vector<u32> words(static_cast<std::size_t>(byteSize / 4));
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(words.data()), byteSize);
    if (!f) {
        return Result<std::vector<u32>>::error(StatusCode::IoError,
                                               "Failed reading SPIR-V shader: " + pathText(path));
    }
    return std::move(words);
}

void addComputeToComputeAndIndirectBarrier(rhi::CommandList& cmd) {
    rhi::BarrierBatch b{};
    rhi::MemoryBarrierDesc mb{};
    mb.srcStage = rhi::PipelineStage::ComputeShader;
    mb.srcAccess = rhi::AccessFlags::ShaderWrite;
    mb.dstStage = rhi::PipelineStage::ComputeShader | rhi::PipelineStage::DrawIndirect;
    mb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite |
                   rhi::AccessFlags::IndirectCommandRead;
    b.memoryBarriers.push_back(mb);
    cmd.pipelineBarrier(b);
}

void floatRgbToRgbe(f32 r, f32 g, f32 b, u8 out[4]) noexcept {
    r = std::max(0.0f, std::isfinite(r) ? r : 0.0f);
    g = std::max(0.0f, std::isfinite(g) ? g : 0.0f);
    b = std::max(0.0f, std::isfinite(b) ? b : 0.0f);
    const f32 v = std::max({r, g, b});
    if (v < 1e-32f) {
        out[0] = out[1] = out[2] = out[3] = 0u;
        return;
    }
    int e = 0;
    const f32 m = std::frexp(v, &e) * 256.0f / v;
    out[0] = static_cast<u8>(std::clamp(r * m, 0.0f, 255.0f));
    out[1] = static_cast<u8>(std::clamp(g * m, 0.0f, 255.0f));
    out[2] = static_cast<u8>(std::clamp(b * m, 0.0f, 255.0f));
    out[3] = static_cast<u8>(std::clamp(e + 128, 0, 255));
}

} // namespace

RenderSession::RenderSession(rhi::Device& device) : device_(device) {}

RenderSession::~RenderSession() {
    shutdown();
}

Status RenderSession::loadComputePipeline(std::string_view spvPath, std::string_view entry,
                                          std::string_view debugName,
                                          rhi::ShaderHandle& outShader,
                                          rhi::PipelineHandle& outPipeline) {
    if (outPipeline.valid()) return Status::ok();
    auto spvRes = readSpirvFile(std::filesystem::path(shaderDir_) / std::filesystem::path(spvPath));
    if (!spvRes) return spvRes.status();

    rhi::ShaderDesc sd{};
    sd.stage = rhi::ShaderStage::Compute;
    sd.spirv = spvRes.value();
    sd.entryPoint = std::string(entry);
    sd.debugName = std::string(debugName) + ".Shader";
    auto shRes = device_.createShader(sd);
    if (!shRes) return shRes.status();

    rhi::ComputePipelineDesc pd{};
    pd.computeShader = shRes.value();
    pd.debugName = std::string(debugName);
    auto pRes = device_.createComputePipeline(pd);
    if (!pRes) {
        device_.destroyShader(shRes.value());
        return pRes.status();
    }
    outShader = shRes.value();
    outPipeline = pRes.value();
    return Status::ok();
}

Status RenderSession::initialize(std::string_view shaderDir) {
    shutdown();
    shaderDir_ = std::string(shaderDir);
    created_ = true;
    if (Status st = createResources(); !st) {
        shutdown(); // release what was created before the failure
        return st;
    }
    initialized_ = true;
    forceReset_ = true;
    return Status::ok();
}

// Pipelines of the passes that only some modes run. A mode compiles its own the first time it renders.
Status RenderSession::ensurePipelines(bool wavefront, bool transport, bool sky, bool restir, bool restirDiGi, bool post) {
    if (wavefront) {
        if (Status st = ensureSurfacePipeline(false, transport, sky); !st) return st;
    }
    if (transport) {
        if (Status st = loadComputePipeline("wavefront/WavefrontPrepNeuralQueries.cs.spv", "csWavefrontPrepNeuralQueries",
                                            "RayXel.WF.PrepNeural", shPrepNeural_, pipePrepNeural_); !st) return st;
        if (Status st = loadComputePipeline("wavefront/WavefrontFinalizeTraining.cs.spv", "csWavefrontFinalizeTraining",
                                            "RayXel.WF.FinalizeTrain", shFinalizeTrain_, pipeFinalizeTrain_); !st) return st;
        if (Status st = loadComputePipeline("wavefront/WavefrontTraceCausticPhotons.cs.spv", "csWavefrontTraceCausticPhotons",
                                            "RayXel.WF.TraceCaustics", shTraceCaustics_, pipeTraceCaustics_); !st) return st;
    }
    if (restir) {
        if (Status st = loadComputePipeline("realtime/RestirPrimaryGbuffer.cs.spv", "csRestirPrimaryGbuffer",
                                            "RayXel.ReSTIR.Primary", shRestirGbuf_, pipeRestirGbuf_); !st) return st;
    }
    if (restirDiGi) {
        if (Status st = loadComputePipeline("realtime/RestirDiInitial.cs.spv", "csRestirDiInitial",
                                            "RayXel.ReSTIR.DiInit", shRestirDiInit_, pipeRestirDiInit_); !st) return st;
        if (Status st = loadComputePipeline("realtime/RestirDiReuse.cs.spv", "csRestirDiReuse",
                                            "RayXel.ReSTIR.DiReuse", shRestirDiReuse_, pipeRestirDiReuse_); !st) return st;
        if (Status st = loadComputePipeline(sky ? "realtime/RestirGiInitialSky.cs.spv" : "realtime/RestirGiInitial.cs.spv",
                                            "csRestirGiInitial", "RayXel.ReSTIR.GiInit",
                                            shRestirGiInit_[sky], pipeRestirGiInit_[sky]); !st) return st;
        if (Status st = loadComputePipeline(sky ? "realtime/RestirGiReuseSky.cs.spv" : "realtime/RestirGiReuse.cs.spv",
                                            "csRestirGiReuse", "RayXel.ReSTIR.GiReuse",
                                            shRestirGiReuse_[sky], pipeRestirGiReuse_[sky]); !st) return st;
    }
    if (post) {
        if (Status st = loadComputePipeline("wavefront/WavefrontPackPostAovs.cs.spv", "csWavefrontPackPostAovs",
                                            "RayXel.Post.PackAovs", shPackPostAovs_, pipePackPostAovs_); !st) return st;
        if (Status st = loadComputePipeline("wavefront/WavefrontResolvePostHdr.cs.spv", "csWavefrontResolvePostHdr",
                                            "RayXel.Post.ResolveHdr", shResolvePostHdr_, pipeResolvePostHdr_); !st) return st;
    }
    return Status::ok();
}

Status RenderSession::ensureSurfacePipeline(bool materials, bool transport, bool sky) {
    const std::string spirv = std::string("wavefront/WavefrontShadeSurface") + (materials ? "Neural" : "") +
                              (transport ? "" : "Plain") + (sky ? "Sky" : "") + ".cs.spv";
    return loadComputePipeline(spirv, "csWavefrontShadeSurface", "RayXel.WF.ShadeSurf",
                               shShadeSurf_[materials][transport][sky], pipeShadeSurf_[materials][transport][sky]);
}

// Lights and an HDRI are sampled apart, each with its own shadow ray.
Status RenderSession::ensureShadowQueue(bool both) {
    const u64 rays = queueCapacity_ * (both ? 2u : 1u);
    if (rays <= shadowQueueCapacity_) return Status::ok();
    if (shadowQueueBuf_.valid()) device_.retireBuffer(shadowQueueBuf_);
    shadowQueueBuf_ = {};
    shadowQueueCapacity_ = 0ull;
    rhi::BufferDesc d{};
    d.size = rays * sizeof(GpuWavefrontShadowRay);
    d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst;
    d.memory = rhi::MemoryUsage::GpuOnly;
    d.registerBindless = false;
    d.debugName = "RayXel.WF.ShadowQueue";
    auto r = device_.createBuffer(d);
    if (!r) return r.status();
    shadowQueueBuf_ = r.value();
    shadowQueueCapacity_ = rays;
    return Status::ok();
}

Status RenderSession::createResources() {

    if (!device_.capabilities().hasRayQuery) {
        return Status::error(StatusCode::UnsupportedFeature,
                             "RayXel RenderSession requires VK_KHR_ray_query + VK_KHR_acceleration_structure");
    }

    if (Status st = loadComputePipeline("wavefront/WavefrontGenerate.cs.spv", "csWavefrontGenerate",
                                        "RayXel.WF.Generate", shGen_, pipeGen_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontPrepIntersect.cs.spv", "csPrepIntersect",
                                        "RayXel.WF.PrepIntersect", shPrepIsect_, pipePrepIsect_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontPrepShade.cs.spv", "csPrepShade",
                                        "RayXel.WF.PrepShade", shPrepShade_, pipePrepShade_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontPrepShadow.cs.spv", "csPrepShadow",
                                        "RayXel.WF.PrepShadow", shPrepShadow_, pipePrepShadow_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontIntersect.cs.spv", "csWavefrontIntersect",
                                        "RayXel.WF.Intersect", shIsect_, pipeIsect_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontShadeBackground.cs.spv", "csWavefrontShadeBackground",
                                        "RayXel.WF.ShadeBg", shShadeBg_, pipeShadeBg_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontShadow.cs.spv", "csWavefrontShadow",
                                        "RayXel.WF.Shadow", shShadow_, pipeShadow_); !st) return st;
    if (Status st = loadComputePipeline("wavefront/WavefrontAccumulate.cs.spv", "csWavefrontAccumulate",
                                        "RayXel.WF.Accum", shAccum_, pipeAccum_); !st) return st;
    if (Status st = loadComputePipeline("postprocess/ToneMapResolve.cs.spv", "csToneMapResolve",
                                        "RayXel.ToneMap", shToneMap_, pipeToneMap_); !st) return st;

    // Load PresentBlit shaders (graphics pipeline created lazily per swapchain format)
    {
        auto vsSpv = readSpirvFile(std::filesystem::path(shaderDir_) / "postprocess/PresentBlit.vs.spv");
        if (!vsSpv) return vsSpv.status();
        rhi::ShaderDesc sd{};
        sd.stage = rhi::ShaderStage::Vertex;
        sd.spirv = vsSpv.value();
        sd.entryPoint = "vsPresentBlit";
        sd.debugName = "RayXel.Present.VS";
        auto r = device_.createShader(sd);
        if (!r) return r.status();
        shPresentVs_ = r.value();
    }
    {
        auto fsSpv = readSpirvFile(std::filesystem::path(shaderDir_) / "postprocess/PresentBlit.fs.spv");
        if (!fsSpv) return fsSpv.status();
        rhi::ShaderDesc sd{};
        sd.stage = rhi::ShaderStage::Fragment;
        sd.spirv = fsSpv.value();
        sd.entryPoint = "fsPresentBlit";
        sd.debugName = "RayXel.Present.FS";
        auto r = device_.createShader(sd);
        if (!r) return r.status();
        shPresentFs_ = r.value();
    }

    rhi::SamplerDesc sampDesc{};
    sampDesc.minFilter = rhi::FilterMode::Linear;
    sampDesc.magFilter = rhi::FilterMode::Linear;
    sampDesc.debugName = "RayXel.LinearClamp";
    auto sampRes = device_.createSampler(sampDesc);
    if (!sampRes) return sampRes.status();
    linearSampler_ = sampRes.value();

    // Small persistent params buffer (host-visible or updated per bounce via Transfer/upload;
    // we allocate 2 slots per sample: even/odd bounce ping-pong so we can record all bounces in one cmdList!)
    rhi::BufferDesc pbDesc{};
    pbDesc.size = sizeof(GpuWavefrontParams) * 32ull; // up to 16 samples * 2 ping-pong slots
    pbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                   rhi::BufferUsage::ShaderDeviceAddress;
    pbDesc.memory = rhi::MemoryUsage::CpuToGpu;
    pbDesc.registerBindless = false;
    pbDesc.debugName = "RayXel.WF.ParamsRing";
    auto pbRes = device_.createBuffer(pbDesc);
    if (!pbRes) return pbRes.status();
    paramsBuf_ = pbRes.value();

    rhi::BufferDesc npbDesc{};
    npbDesc.size = sizeof(GpuWavefrontNeuralParams) * 16ull;
    npbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                    rhi::BufferUsage::ShaderDeviceAddress;
    npbDesc.memory = rhi::MemoryUsage::CpuToGpu;
    npbDesc.registerBindless = false;
    npbDesc.debugName = "RayXel.WF.NeuralParamsRing";
    auto npbRes = device_.createBuffer(npbDesc);
    if (!npbRes) return npbRes.status();
    neuralParamsBuf_ = npbRes.value();

    rhi::BufferDesc postPbDesc{};
    postPbDesc.size = sizeof(GpuPostAovParams);
    postPbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                       rhi::BufferUsage::ShaderDeviceAddress;
    postPbDesc.memory = rhi::MemoryUsage::CpuToGpu;
    postPbDesc.registerBindless = false;
    postPbDesc.debugName = "RayXel.Post.Params";
    auto postPbRes = device_.createBuffer(postPbDesc);
    if (!postPbRes) return postPbRes.status();
    postParamsBuf_ = postPbRes.value();

    rhi::BufferDesc restirPbDesc{};
    restirPbDesc.size = sizeof(GpuRestirParams);
    restirPbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                         rhi::BufferUsage::ShaderDeviceAddress;
    restirPbDesc.memory = rhi::MemoryUsage::CpuToGpu;
    restirPbDesc.registerBindless = false;
    restirPbDesc.debugName = "RayXel.ReSTIR.Params";
    auto restirPbRes = device_.createBuffer(restirPbDesc);
    if (!restirPbRes) return restirPbRes.status();
    restirParamsBuf_ = restirPbRes.value();
    return Status::ok();
}

void RenderSession::shutdown() {
    if (!created_) return;
    created_ = false;
    (void)device_.waitIdle();
    if (timingPool_.valid()) { device_.destroyQueryPool(timingPool_); timingPool_ = {}; }
    destroyResolutionResources();

    auto destroyPipe = [&](rhi::PipelineHandle& p) {
        if (p.valid()) { device_.destroyPipeline(p); p = {}; }
    };
    auto destroySh = [&](rhi::ShaderHandle& s) {
        if (s.valid()) { device_.destroyShader(s); s = {}; }
    };

    destroyPipe(pipeGen_); destroyPipe(pipePrepIsect_); destroyPipe(pipePrepShade_); destroyPipe(pipePrepShadow_);
    destroyPipe(pipeIsect_); destroyPipe(pipeShadeBg_); destroyPipe(pipeShadow_);
    for (auto& kind : pipeShadeSurf_) for (auto& row : kind) for (auto& pipe : row) destroyPipe(pipe);
    destroyPipe(pipePrepNeural_); destroyPipe(pipeFinalizeTrain_); destroyPipe(pipeTraceCaustics_);
    destroyPipe(pipeNdlGbuffer_); destroyPipe(pipeNdlTargets_); destroyPipe(pipeNdlResolve_);
    destroyPipe(pipeNdlProbes_); destroyPipe(pipeNdlGuide_);
    destroyPipe(pipeNdlTrack_);
    destroyPipe(pipeAccum_); destroyPipe(pipePackPostAovs_); destroyPipe(pipeResolvePostHdr_);
    destroyPipe(pipeRestirGbuf_); destroyPipe(pipeRestirDiInit_); destroyPipe(pipeRestirDiReuse_);
    for (auto& row : pipePtTemporal_) for (auto& pipe : row) destroyPipe(pipe);
    for (auto& row : pipePtSpatial_) for (auto& pipe : row) destroyPipe(pipe);
    for (auto& pipe : pipeRestirGiInit_) destroyPipe(pipe);
    for (auto& pipe : pipeRestirGiReuse_) destroyPipe(pipe);
    destroyPipe(pipeDof_);
    destroyPipe(pipeToneMap_); destroyPipe(pipePresent_);
    presentPipelineFormat_ = rhi::Format::Undefined;

    destroySh(shGen_); destroySh(shPrepIsect_); destroySh(shPrepShade_); destroySh(shPrepShadow_);
    destroySh(shIsect_); destroySh(shShadeBg_); destroySh(shShadow_);
    for (auto& kind : shShadeSurf_) for (auto& row : kind) for (auto& shader : row) destroySh(shader);
    destroySh(shPrepNeural_); destroySh(shFinalizeTrain_); destroySh(shTraceCaustics_);
    destroySh(shNdlGbuffer_); destroySh(shNdlTargets_); destroySh(shNdlResolve_);
    destroySh(shNdlProbes_); destroySh(shNdlGuide_);
    destroySh(shNdlTrack_);
    destroySh(shAccum_); destroySh(shPackPostAovs_); destroySh(shResolvePostHdr_);
    destroySh(shRestirGbuf_); destroySh(shRestirDiInit_); destroySh(shRestirDiReuse_);
    for (auto& row : shPtTemporal_) for (auto& shader : row) destroySh(shader);
    for (auto& row : shPtSpatial_) for (auto& shader : row) destroySh(shader);
    for (auto& shader : shRestirGiInit_) destroySh(shader);
    for (auto& shader : shRestirGiReuse_) destroySh(shader);
    destroySh(shDof_);
    destroySh(shToneMap_); destroySh(shPresentVs_); destroySh(shPresentFs_);

    if (linearSampler_.valid()) { device_.destroySampler(linearSampler_); linearSampler_ = {}; }
    if (paramsBuf_.valid()) { device_.destroyBuffer(paramsBuf_); paramsBuf_ = {}; }
    if (neuralParamsBuf_.valid()) { device_.destroyBuffer(neuralParamsBuf_); neuralParamsBuf_ = {}; }
    if (postParamsBuf_.valid()) { device_.destroyBuffer(postParamsBuf_); postParamsBuf_ = {}; }
    if (restirParamsBuf_.valid()) { device_.destroyBuffer(restirParamsBuf_); restirParamsBuf_ = {}; }
    if (readbackBuf_.valid()) { device_.destroyBuffer(readbackBuf_); readbackBuf_ = {}; readbackBytes_ = 0; }
    initialized_ = false;
}

void RenderSession::destroyResolutionResources() {
    oidnState_.reset();
    oidnBackend_.clear();
    auto killBuf = [&](rhi::BufferHandle& b) {
        if (b.valid()) { device_.destroyBuffer(b); b = {}; }
    };
    auto killTex = [&](rhi::TextureHandle& t) {
        if (t.valid()) { device_.destroyTexture(t); t = {}; }
    };

    killBuf(countersBuf_);
    for (auto& b : ndlHistory_) killBuf(b);
    ndlPing_ = 0;
    killBuf(ndlBuffers_.gbuffer); killBuf(ndlBuffers_.samples);
    killBuf(ndlBuffers_.hdr); killBuf(ndlBuffers_.lobes);
    killBuf(ndlBuffers_.direct); killBuf(ndlBuffers_.guide); killBuf(ndlBuffers_.probes);
    killBuf(ndlBuffers_.reflections); killBuf(ndlBuffers_.reconstructed);
    ndlProbesValid_ = false;
    killBuf(lensBuf_); killBuf(weightsBuf_);
    killBuf(dofHist_[0]); killBuf(dofHist_[1]);
    lensBytes_=0; hidden_=exportedSpp_=0; modelKey_.clear();
    killBuf(pathStatesBuf_);
    killBuf(activeQueueBuf_);
    killBuf(nextQueueBuf_);
    killBuf(missQueueBuf_);
    killBuf(hitQueueBuf_);
    killBuf(shadowQueueBuf_);
    queueCapacity_ = shadowQueueCapacity_ = 0ull;
    for (auto& b : primarySurfBuf_) killBuf(b);
    for (auto& b : restirDiBuf_) killBuf(b);
    for (auto& b : restirGiBuf_) killBuf(b);
    killBuf(restirDirectDiffBuf_);
    killBuf(restirDirectSpecBuf_);

    killTex(dofHdrTex_);
    dofInitialized_ = dofResolved_ = false;
    killTex(accumHdrTex_);
    killTex(reconstructedHdrTex_);
    killTex(aovAlbedoTex_);
    killTex(aovNormalTex_);
    killTex(aovEmissionTex_);
    killTex(aovMotionTex_);
    killTex(aovDiffuseTex_);
    killTex(aovSpecularTex_);
    for (auto& t : productionTex_) killTex(t);
    killTex(varianceTex_);
    killTex(displayTex_);
    killTex(interpolatedDisplay_);
    hasInterpolatedFrame_ = false;
    restirPing_ = 0u;

    ndlPathCapacity_ = 0u;
    allocWidth_ = 0u;
    allocHeight_ = 0u;
    texturesInitialized_ = false;
    restirHistoryValid_ = false;
}

Status RenderSession::ensureResolutionResources(u32 width, u32 height, bool upscale, bool restir, bool wavefront, u32 ndlPaths, bool quality, bool guided) {
    if (width == 0u || height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Render resolution must be > 0");
    }
    if (static_cast<u64>(width) * height > 0xffffffffull)
        return Status::error(StatusCode::InvalidArgument, "Too many pixels");
    const u32 tw = upscale ? (width + 1u) / 2u : width;
    const u32 th = upscale ? (height + 1u) / 2u : height;
    if (allocWidth_ == width && allocHeight_ == height && traceWidth_ == tw && traceHeight_ == th &&
        (ndlPaths != 0u) == ndlBuffers_.gbuffer.valid() && ndlPaths <= ndlPathCapacity_ && quality == ndlQuality_ &&
        guided == ndlBuffers_.probes.valid() &&
        restir == restirGiBuf_[0].valid() && wavefront == pathStatesBuf_.valid() && displayTex_.valid()) {
        return Status::ok();
    }

    (void)device_.waitIdle();
    destroyResolutionResources();

    traceWidth_ = tw;
    traceHeight_ = th;
    const u64 numPixels = static_cast<u64>(tw) * th;

    auto makeBuf = [&](u64 bytes, const char* name, rhi::BufferHandle& out,
                       rhi::BufferUsage extra = rhi::BufferUsage::None) -> Status {
        rhi::BufferDesc d{};
        d.size = bytes;
        d.usage = extra | rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress |
                  rhi::BufferUsage::TransferDst;
        d.memory = rhi::MemoryUsage::GpuOnly;
        d.registerBindless = false;
        d.debugName = name;
        auto r = device_.createBuffer(d);
        if (!r) return r.status();
        out = r.value();
        return Status::ok();
    };

    // Slot zero holds the global queue. csPrepShade writes one local count per batch after it.
    const u64 batches = 1 + (numPixels - 1) / neural::NeuralHub::bounceBatchSize;
    if (auto st = makeBuf((1 + batches) * sizeof(GpuWavefrontCounters), "RayXel.WF.Counters",
                          countersBuf_, rhi::BufferUsage::Indirect); !st) return st;
    if (Status st = makeBuf(numPixels * sizeof(GpuPrimarySurface), "RayXel.PrimarySurf.0", primarySurfBuf_[0]); !st) return st;
    if (restir) {
        if (Status st = makeBuf(numPixels * sizeof(GpuPrimarySurface), "RayXel.PrimarySurf.1", primarySurfBuf_[1]); !st) return st;
        if (Status st = makeBuf(numPixels * sizeof(GpuReservoirDi), "RayXel.ReSTIR.Di.0", restirDiBuf_[0]); !st) return st;
        if (Status st = makeBuf(numPixels * sizeof(GpuReservoirDi), "RayXel.ReSTIR.Di.1", restirDiBuf_[1]); !st) return st;
        if (Status st = makeBuf(numPixels * sizeof(GpuReservoirDi), "RayXel.ReSTIR.Di.2", restirDiBuf_[2]); !st) return st;
        if (Status st = makeBuf(numPixels * sizeof(GpuReservoirGi), "RayXel.ReSTIR.Gi.0", restirGiBuf_[0]); !st) return st;
        if (Status st = makeBuf(numPixels * sizeof(GpuReservoirGi), "RayXel.ReSTIR.Gi.1", restirGiBuf_[1]); !st) return st;
        if (Status st = makeBuf(numPixels * sizeof(GpuReservoirGi), "RayXel.ReSTIR.Gi.2", restirGiBuf_[2]); !st) return st;
        if (Status st = makeBuf(numPixels * 16ull, "RayXel.ReSTIR.DirectDiff", restirDirectDiffBuf_); !st) return st;
        if (Status st = makeBuf(numPixels * 16ull, "RayXel.ReSTIR.DirectSpec", restirDirectSpecBuf_); !st) return st;
    }
    if (ndlPaths) {
        if (auto st = makeBuf(numPixels * (quality ? sizeof(cyndl::QualitySurface) : sizeof(cyndl::GBuffer)), "RayXel.Ndl.Surface", ndlBuffers_.gbuffer); !st) return st;
        const u64 ndlTargets = std::min<u64>(ndlPaths, std::max<u64>(numPixels, neural::NdlSettings::maxPoints));
        if (auto st = makeBuf(ndlTargets * (quality ? sizeof(cyndl::QualitySample) : sizeof(cyndl::Sample)), "RayXel.Ndl.Samples", ndlBuffers_.samples); !st) return st;
        if (auto st = makeBuf(numPixels * sizeof(cyndl::Pixel), "RayXel.Ndl.HDR", ndlBuffers_.hdr); !st) return st;
        if (auto st = makeBuf(numPixels * (quality ? sizeof(cyndl::Radiance) : sizeof(cyndl::Lobes)), "RayXel.Ndl.Lobes", ndlBuffers_.lobes); !st) return st;
    }
    if (guided) {
        if (auto st = makeBuf(std::min<u64>(ndlPaths, std::max<u64>(numPixels, neural::NdlSettings::maxPoints)) * sizeof(cyndl::Vec3), "RayXel.Ndl.Direct", ndlBuffers_.direct); !st) return st;
        if (auto st = makeBuf(numPixels * sizeof(cyndl::IndirectGuide), "RayXel.Ndl.Guide", ndlBuffers_.guide); !st) return st;
        if (auto st = makeBuf(kNdlProbes * 6ull * 32, "RayXel.Ndl.Probes", ndlBuffers_.probes); !st) return st;
        const u64 blocks = ((tw + 1ull) / 2) * ((th + 1ull) / 2);
        if (auto st = makeBuf(blocks * sizeof(cyndl::ReflectionGuide), "RayXel.Ndl.Tracking", ndlBuffers_.reflections); !st) return st;
        if (auto st = makeBuf(numPixels * sizeof(cyndl::Pixel), "RayXel.Ndl.Filtered", ndlBuffers_.reconstructed); !st) return st;
    }
    // CyNDL now owns Game history, including the guided indirect component.
    if (ndlPaths && !quality) {
        for (auto& buffer : ndlHistory_) {
            if (auto st = makeBuf(numPixels * 32ull, "RayXel.Ndl.History", buffer); !st) return st;
        }
    }
    const u64 queueCapacity = ndlPaths ? ndlPaths + (guided ? kNdlProbePaths : 0u) : numPixels;
    if (wavefront) {
        if (Status st = makeBuf(queueCapacity * sizeof(GpuWavefrontPathState), "RayXel.WF.PathStates", pathStatesBuf_); !st) return st;
        if (Status st = makeBuf(queueCapacity * sizeof(u32), "RayXel.WF.QueueA", activeQueueBuf_); !st) return st;
        if (Status st = makeBuf(queueCapacity * sizeof(u32), "RayXel.WF.QueueB", nextQueueBuf_); !st) return st;
        if (Status st = makeBuf(queueCapacity * sizeof(u32), "RayXel.WF.MissQueue", missQueueBuf_); !st) return st;
        if (Status st = makeBuf(queueCapacity * sizeof(GpuWavefrontHit), "RayXel.WF.HitQueue", hitQueueBuf_); !st) return st;
        queueCapacity_ = queueCapacity;
    }

    auto makeTex = [&](rhi::Format fmt, const char* name, rhi::TextureHandle& out) -> Status {
        rhi::TextureDesc d{};
        const bool full = &out == &reconstructedHdrTex_ || &out == &displayTex_ || &out == &interpolatedDisplay_;
        d.extent = {full ? width : tw, full ? height : th, 1u};
        d.format = fmt;
        d.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                  rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
        d.registerBindless = true;
        d.debugName = name;
        auto r = device_.createTexture(d);
        if (!r) return r.status();
        out = r.value();
        return Status::ok();
    };

    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Combined", accumHdrTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Reconstructed", reconstructedHdrTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Albedo", aovAlbedoTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.NormalDepth", aovNormalTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Emission", aovEmissionTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Motion", aovMotionTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Diffuse", aovDiffuseTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Specular", aovSpecularTex_); !st) return st;
    const char* productionNames[] = {"CryptoObject00", "DiffuseDirect", "DiffuseIndirect", "SpecularDirect",
                                     "SpecularIndirect", "DiffuseAlbedo", "SpecularAlbedo"};
    for (u32 i = 0; i < std::size(productionTex_); ++i) {
        if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, productionNames[i], productionTex_[i]); !st) return st;
    }
    if (Status st = makeTex(rhi::Format::RGBA32_FLOAT, "RayXel.AOV.Variance", varianceTex_); !st) return st;
    if (Status st = makeTex(rhi::Format::RGBA8_UNORM, "RayXel.DisplayRGBA8", displayTex_); !st) return st;

    if (Status st = makeTex(rhi::Format::RGBA8_UNORM, "RayXel.NFI.Display", interpolatedDisplay_); !st) return st;
    ndlPathCapacity_ = ndlPaths;
    ndlQuality_ = quality;
    allocWidth_ = width;
    allocHeight_ = height;
    texturesInitialized_ = false;
    forceReset_ = true;
    return Status::ok();
}

Status RenderSession::ensurePresentPipeline(rhi::Format swapchainFormat) {
    if (pipePresent_.valid() && presentPipelineFormat_ == swapchainFormat) {
        return Status::ok();
    }
    if (pipePresent_.valid()) {
        (void)device_.waitIdle();
        device_.destroyPipeline(pipePresent_);
        pipePresent_ = {};
    }
    rhi::GraphicsPipelineDesc pd{};
    pd.vertexShader = shPresentVs_;
    pd.fragmentShader = shPresentFs_;
    pd.colorFormats = {swapchainFormat};
    pd.cullMode = rhi::CullMode::None;
    pd.depthTestEnable = false;
    pd.depthWriteEnable = false;
    pd.debugName = "RayXel.PresentBlit";
    auto r = device_.createGraphicsPipeline(pd);
    if (!r) return r.status();
    pipePresent_ = r.value();
    presentPipelineFormat_ = swapchainFormat;
    return Status::ok();
}

void RenderSession::recordDof(rhi::CommandList& cmd, const DofPush& pc) {
    static_assert(sizeof(DofPush) == 120);
    cmd.bindComputePipeline(pipeDof_);
    cmd.pushConstants(pc);
    cmd.dispatch((pc.width + 7) / 8, (pc.height + 7) / 8, 1);
    addComputeToComputeAndIndirectBarrier(cmd);
}

Status RenderSession::renderStep(scene::Scene& scene, const RenderSettings& settings) {
    if (!initialized_) {
        return Status::error(StatusCode::GraphInvalidState, "RenderSession::initialize() must be called first");
    }
    const auto t0 = std::chrono::steady_clock::now();

    const bool useRestir = settings.enableRestir || settings.enableRestirPt || settings.profile == RenderProfile::RealtimePreview;
    const auto& n = settings.neural;
    const bool transport = n.enableNrc || n.enableNpg || n.enableNvc || n.enableNcc || n.enableBssrdf;
    const bool batchedPt = settings.enableRestirPt && transport;
    const bool ndl = settings.profile == RenderProfile::NeuralDeferred;
    u32 ndlPaths = 0u;
    if (ndl) {
        if (!neuralHub_ || !neuralHub_->isInitialized())
            return Status::error(StatusCode::UnsupportedFeature, "CyNDL requires an initialized NeuralHub");
        if (transport || useRestir || n.enableNkp || n.nkpUpscale || settings.indirectClamp > 0 || settings.adaptiveThreshold > 0 ||
            settings.stabilize || !settings.ndl.valid() || (settings.ndlScale != 1 && settings.ndlScale != 2 && settings.ndlScale != 4))
            return Status::error(StatusCode::InvalidArgument, "CyNDL requires its own lighting pass and scale 1, 2 or 4");
        const u64 pixels = static_cast<u64>(settings.width) * settings.height;
        if (pixels > 65535ull * 128ull || settings.width > 65535u || settings.height > 65535u)
            return Status::error(StatusCode::InvalidArgument, "Image exceeds CyNDL dispatch limits");
        ndlPaths = settings.ndl.tracedPoints(pixels) * settings.ndl.spp;
        if (!pipeNdlGbuffer_.valid()) {
            if (auto st = loadComputePipeline("lighting/NdlGbuffer.cs.spv", "csNdlGbuffer",
                                              "RayXel.CyNDL.Gbuffer", shNdlGbuffer_, pipeNdlGbuffer_); !st) return st;
        }
        if (!pipeNdlTargets_.valid()) {
            if (auto st = loadComputePipeline("lighting/NdlTargets.cs.spv", "csNdlTargets",
                                              "RayXel.CyNDL.Targets", shNdlTargets_, pipeNdlTargets_); !st) return st;
        }
        if (!pipeNdlResolve_.valid()) {
            if (auto st = loadComputePipeline("lighting/NdlResolve.cs.spv", "csNdlResolve",
                                              "RayXel.CyNDL.Resolve", shNdlResolve_, pipeNdlResolve_); !st) return st;
        }
    }
    if (useRestir && !settings.enableRestirPt && transport)
        return Status::error(StatusCode::UnsupportedFeature, "Neural transport requires ReSTIR PT or Wavefront PT");
    if (batchedPt && (!neuralHub_ || !neuralHub_->isInitialized()))
        return Status::error(StatusCode::UnsupportedFeature, "Neural ReSTIR PT requires an initialized NeuralHub");
    if (settings.enableRestirPt && (settings.ptCandidates < 1u || settings.ptCandidates > 4u))
        return Status::error(StatusCode::InvalidArgument, "ReSTIR PT expects 1..4 fresh candidates");
    const bool upscale = settings.neural.nkpUpscale;
    if (settings.randomWalkSss && (settings.neural.enableBssrdf || (useRestir && !settings.enableRestirPt)))
        return Status::error(StatusCode::InvalidArgument, "Random walk SSS requires Wavefront or ReSTIR PT without CyBSSRDF");
    if ((upscale || settings.neural.nkpFast) && !settings.neural.enableNkp)
        return Status::error(StatusCode::InvalidArgument, "Joint upscale and fast NKP require CyNKP");
    if ((settings.neural.enableNkp || settings.neural.enable3dgne || settings.neural.enableNfi) &&
        (!neuralHub_ || !neuralHub_->isInitialized()))
        return Status::error(StatusCode::UnsupportedFeature, "Post-processing requires an initialized NeuralHub");
    if (static_cast<u32>(settings.displayAov) > static_cast<u32>(AovType::RawCombined))
        return Status::error(StatusCode::InvalidArgument, "Invalid AOV");
    const bool hasHub = neuralHub_ != nullptr && neuralHub_->isInitialized();
    const bool hasNeural = transport && hasHub;
    const bool hasPost = hasHub && neuralHub_->hasAnyPostProcess(settings.neural);
    const bool sky = scene.environment().hdriTexIndex != kInvalidBindlessIndex && scene.environment().hdriSampling;
    if (Status st = ensurePipelines(!useRestir || batchedPt, hasNeural, sky, useRestir && !batchedPt,
                                    useRestir && !settings.enableRestirPt, hasPost); !st) return st;
    const bool quality = ndl && settings.ndl.profile != 0;
    const bool guided = ndl && settings.ndl.profile == 3;
    if (guided && settings.ndl.temporal && !pipeNdlTrack_.valid()) {
        if (auto st = loadComputePipeline("lighting/NdlTrack.cs.spv", "csNdlTrack",
                                          "RayXel.CyNDL.Track", shNdlTrack_, pipeNdlTrack_); !st) return st;
    }
    if (guided && !pipeNdlProbes_.valid()) {
        if (auto st = loadComputePipeline("lighting/NdlProbes.cs.spv", "csNdlProbes",
                                          "RayXel.CyNDL.Probes", shNdlProbes_, pipeNdlProbes_); !st) return st;
    }
    if (guided && !pipeNdlGuide_.valid()) {
        if (auto st = loadComputePipeline("lighting/NdlGuide.cs.spv", "csNdlGuide",
                                          "RayXel.CyNDL.Guide", shNdlGuide_, pipeNdlGuide_); !st) return st;
    }
    if (Status st = ensureResolutionResources(settings.width, settings.height, upscale, useRestir, !useRestir || batchedPt, ndlPaths, quality, guided); !st) {
        return st;
    }
    if (Status st = ensureShadowQueue(sky && scene.lightCount() > 0u); !st) return st;

    const auto& camera = scene.camera();
    const bool requestRT=camera.dofMode==scene::DofMode::NeuralRealtime && camera.apertureRadius>0;
    const bool requestPT=camera.dofMode==scene::DofMode::NeuralPt && camera.apertureRadius>0;
    const bool physical = (camera.dofMode == scene::DofMode::Physical || requestPT) && camera.apertureRadius > 0;
    const bool eligible = !settings.dofBlades && !useRestir && !ndl && !upscale && !settings.adaptiveThreshold &&
        !settings.neural.enableNkp && !settings.neural.enableNfi && !settings.neural.enable3dgne &&
        (settings.samplesPerStep==1 || settings.samplesPerStep==2 || settings.samplesPerStep==4);
    if(settings.dofExport && (!eligible || !physical))
        return Status::error(StatusCode::InvalidArgument,"Need native Wavefront, physical lens and 1/2/4 samples");
    auto allocateDof=[&](rhi::BufferHandle& buf,u64 bytes,rhi::MemoryUsage memory)->Status{
        if(bytes>512ull*1024*1024)return Status::error(StatusCode::InvalidArgument,"CyNDOF buffer limit");
        rhi::BufferDesc d{};
        d.usage=rhi::BufferUsage::Storage | rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::TransferDst;
        d.memory=memory;d.size=bytes;d.registerBindless=false;d.debugName="RayXel.CyNDOF";
        auto b=device_.createBuffer(d);if(!b)return b.status();buf=b.value();return Status::ok();
    };
    bool neuralDof=false, modelChanged=false;
    std::string dofStatus;
    if(requestRT||requestPT){
        if(!std::isfinite(settings.dofCap)||settings.dofCap<=0||settings.dofCap>24||
           !std::isfinite(settings.dofRotation)||(settings.dofBlades&&(settings.dofBlades<3||settings.dofBlades>32))
           ||settings.dofDebug>7)return Status::error(StatusCode::InvalidArgument,"Invalid DOF settings");
        // Both standalone builds and packaged workers ship weights next to shaders/.
        auto dir = std::filesystem::path(shaderDir_);
        if (!dir.has_filename()) dir = dir.parent_path();
        const auto path = settings.dofModel.empty()
            ? (dir.parent_path() / "models" / (requestPT ? "pt.cnd" : "rt.cnd")).string()
            : settings.dofModel;
        auto key=(requestPT?"pt:":"rt:")+path;
        if(settings.dofExport && u64(settings.width)*settings.height*settings.samplesPerStep>8400000ull)
            return Status::error(StatusCode::InvalidArgument,"CyNDOF export exceeds CPU replay limit");
        if(requestPT&&!eligible)dofStatus="Physical fallback: need circular native Wavefront samples";
        else {
            if(modelKey_!=key){
                modelChanged=true;modelKey_=key;hidden_=0;
                try{
                    auto net=cyndof::loadModel(path,requestPT?cyndof::Mode::Sampled:cyndof::Mode::Realtime);
                    auto& data=net.mlpMasterParams();
                    if(!weightsBuf_.valid()){
                        if(auto st=allocateDof(weightsBuf_,8192,rhi::MemoryUsage::CpuToGpu);!st){modelKey_.clear();return st;}
                    }
                    if(auto st=device_.uploadBuffer(weightsBuf_,data.data(),data.size()*sizeof(float));!st){modelKey_.clear();return st;}
                    hidden_=net.config().mlp.hiddenWidth;
                }catch(const std::exception& e){std::fprintf(stderr,"[CyNDOF] %s: %s\n",path.c_str(),e.what());}
            }
            neuralDof=hidden_!=0;
            dofStatus=neuralDof?std::string(requestPT?"CyNDOF PT":"CyNDOF RT")+(settings.dofTemporal?" temporal":"")+(settings.dofModel.empty()?"":" custom"):(requestPT?"Physical fallback: invalid model":"Realtime fallback: invalid model");
        }
        if(!neuralDof&&settings.dofStrict)return Status::error(StatusCode::InvalidArgument,dofStatus);
    }
    if(!dofStatus.empty()&&stats_.dofStatus!=dofStatus)std::fprintf(stderr,"[CyNDOF] %s\n",dofStatus.c_str());
    stats_.dofStatus=dofStatus;
    const bool sampleDof=neuralDof&&requestPT;
    const bool capture=sampleDof||settings.dofExport;
    exportedSpp_=0;
    if(capture){
        const u64 bytes=u64(settings.width)*settings.height*settings.samplesPerStep*sizeof(cyndof::LensSample);
        if(!lensBuf_.valid()||lensBytes_!=bytes||readable_!=settings.dofExport){
            if(lensBuf_.valid()){device_.destroyBuffer(lensBuf_);lensBuf_={};}
            lensBytes_=bytes;readable_=settings.dofExport;
            if(auto st=allocateDof(lensBuf_,bytes,readable_?rhi::MemoryUsage::GpuToCpu:rhi::MemoryUsage::GpuOnly);!st)return st;
        }
    }
    if(neuralDof&&settings.dofTemporal)for(auto& buf:dofHist_)if(!buf.valid()){
        if(auto st=allocateDof(buf,u64(settings.width)*settings.height*32,rhi::MemoryUsage::GpuOnly);!st)return st;
    }
    const bool realtimeDof = requestRT || (camera.dofMode == scene::DofMode::Realtime && camera.apertureRadius > 0);
    const bool lensChanged = camera.dofMode != lastDofMode_ || camera.focusDistance != lastFocus_ ||
                             camera.apertureRadius != lastAperture_;
    bool sceneChanged = false;
    auto bindRes = scene.syncToGpu(settings.width, settings.height, &sceneChanged);
    if (!bindRes) return bindRes.status();
    const scene::GpuSceneBindings& sb = bindRes.value();
    const bool sun = sb.simpleDirectional;
    auto& temporalPipe = pipePtTemporal_[sun][sky];
    auto& spatialPipe = pipePtSpatial_[sun][sky];
    if (settings.enableRestirPt && !batchedPt) {
        const std::string end = sky ? "Sky.cs.spv" : ".cs.spv";
        if (!temporalPipe.valid()) {
            auto st = loadComputePipeline((sun ? "realtime/RestirPtSunTemporal" : "realtime/RestirPtInitialTemporal") + end,
                "csRestirPtInitialTemporal", "RayXel.ReSTIR.PtTemporal", shPtTemporal_[sun][sky], temporalPipe);
            if (!st) return st;
        }
        if (!spatialPipe.valid()) {
            auto st = loadComputePipeline((sun ? "realtime/RestirPtSunSpatial" : "realtime/RestirPtSpatialResample") + end,
                "csRestirPtSpatialResample", "RayXel.ReSTIR.PtSpatial", shPtSpatial_[sun][sky], spatialPipe);
            if (!st) return st;
        }
    }

    const u32 maxBounces = std::clamp(settings.maxBounces, 1u, 32u);
    // Coverage and particle sheets take a vertex of the path, not a bounce.
    const u32 pathVertices = maxBounces + (sb.straightSheets ? kStraightSheets : 0u);
    const u32 samplesPerStep = (useRestir || ndl) ? 1u : std::clamp(settings.samplesPerStep, 1u, 16u);
    const u32 numPixels = traceWidth_ * traceHeight_;
    const auto jitter = upscale ? cynkp::haltonJitter2D(stats_.frameIndex) : cynkp::Vec2{};

    // One output sample, up to 7 serial path evaluations. Reuse the same queues
    // and inference buffers for each fresh, temporal and spatial candidate.
    // The correction also traces paths while the weights are frozen.
    const u32 ndlTrain = n.freezeWeights && !settings.ndl.corrected() ? 0u : ndlPaths;
    const u32 probePaths = guided && ndlTrain && !n.freezeWeights ? kNdlProbePaths : 0u;
    const u32 ndlPoints = ndlTrain ? ndlTrain / settings.ndl.spp : 0u;
    const u32 ndlLearned = n.freezeWeights ? 0u
        : std::min(ndlPoints, settings.ndl.trainingPoints(static_cast<u64>(settings.width) * settings.height));
    u32 ndlFrame = 0;
    const u32 pathBatches = batchedPt ? settings.ptCandidates + 3u : samplesPerStep;
    if (ndl) {
        if (auto st = neuralHub_->ensureNdl(&scene, sb.worldVersion, settings.width, settings.height,
                                             settings.ndlScale, settings.ndl); !st) return st;
        ndlFrame = static_cast<u32>(neuralHub_->info().ndlTraced);
    }
    u32 neuralMask = 0u;
    if (hasNeural) {
        if (settings.neural.enableNrc) neuralMask |= (1u << 0u);
        if (settings.neural.enableNrc && settings.neural.trainNrc && !settings.neural.freezeWeights) neuralMask |= (1u << 1u);
        if (settings.neural.enableNpg) neuralMask |= (1u << 2u);
        if (settings.neural.enableNpg && settings.neural.trainNpg && !settings.neural.freezeWeights) neuralMask |= (1u << 3u);
        if (settings.neural.enableNvc) neuralMask |= (1u << 4u);
        if (settings.neural.enableNvc && settings.neural.trainNvc && !settings.neural.freezeWeights) neuralMask |= (1u << 5u);
        if (settings.neural.enableNcc) neuralMask |= (1u << 6u);
        if (settings.neural.enableNcc && settings.neural.trainNcc && !settings.neural.freezeWeights) neuralMask |= (1u << 7u);
        if (settings.neural.enableBssrdf) neuralMask |= (1u << 8u);
        if (settings.neural.enableBssrdf && settings.neural.bssrdfBurleyFallback) neuralMask |= (1u << 9u);
        if (Status st = neuralHub_->ensureSessionsFor(settings.neural); !st) return st;
        if (Status st = neuralHub_->ensurePixelCapacity(numPixels, settings.neural); !st) return st;
    }

    // CyNM networks shade in the wavefront kernel only. ReSTIR and CyNDL use the analytic fallback.
    u64 neuralMaterials = 0ull;
    const auto materialNets = scene.neuralMaterials();
    if (!materialNets.empty() && n.enableMaterials && !ndl && !useRestir && neuralHub_ &&
        neuralHub_->isInitialized() && failedMaterials_ != sb.contentVersion) {
        Status st = ensureSurfacePipeline(true, hasNeural, sky);
        if (st) {
            auto table = neuralHub_->ensureMaterials(materialNets);
            if (table) neuralMaterials = table.value();
            else st = table.status();
        }
        if (!st) {
            // A missing network must not stop the render: these materials keep their OpenPBR look.
            detail::log(LogLevel::Warning, "CyNM materials disabled: %s", st.message.c_str());
            failedMaterials_ = sb.contentVersion;
        }
    }
    if (neuralMaterials) neuralMask |= (1u << 13u);

    if (ndl) neuralMask |= (1u << 12u);
    if (useRestir) neuralMask |= (1u << 10u);
    if (settings.enableRestirPt) neuralMask |= (1u << 11u);
    const u32 postMask = (settings.neural.nkpFast << 7u) | (settings.stabilize << 6u) |
                         settings.neural.enableNkp | (settings.neural.enable3dgne << 1u) |
                         (settings.neural.enableNfi << 2u) | (upscale << 3u) |
                         (settings.neural.g3dUseNeuralModel << 4u) | (settings.neural.nkpAnalyticalFallback << 5u);
    if (hasPost) {
        if (Status st = neuralHub_->ensurePostSessionsFor(settings.width, settings.height, settings.neural); !st) {
            return st;
        }
    }

    // Camera motion restarts progressive samples, but keeps reprojection history.
    const bool contentEdited = lastScene_ == &scene && sb.contentVersion != lastContentVersion_;
    const bool otherReset = lensChanged || forceReset_ || settings.resetAccumulation || lastScene_ != &scene ||
                              (settings.enableRestirPt && (settings.ptCandidates != lastPtCandidates_ || settings.ptMis != lastPtMis_)) ||
                              (settings.neural.enableNrc && settings.neural.nrcCacheBounce != lastNrcBounce_) ||
                              sb.worldVersion != lastWorldVersion_ || maxBounces != lastMaxBounces_ ||
                              std::abs(settings.fireflyClamp - lastFireflyClamp_) > 1e-6f ||
                              settings.randomWalkSss != lastRandomWalkSss_ ||
                              settings.indirectClamp != lastIndirectClamp_ || neuralMask != lastNeuralMask_;
    const bool resetHistory = otherReset || contentEdited;
    const bool reuseProbes = guided && ndlProbesValid_ && ndlFrame != 0 && !forceReset_ &&
                             lastScene_ == &scene && sb.contentVersion == lastContentVersion_ &&
                             maxBounces == lastMaxBounces_ && settings.randomWalkSss == lastRandomWalkSss_;
    const bool ndlResolveTemporal = ndl && settings.ndl.temporal && (!quality || guided);
    const bool ndlScreen = ndl && settings.ndl.screenLighting();
    // CyNDL Game follows an edit through QualityFrame::lightingChange, which keeps its surface history.
    const bool resetNdlHistory = ndl && ((guided ? otherReset : resetHistory) || ndlFrame != lastNdlTraced_ ||
        settings.ndlScale != lastNdlScale_ || settings.ndl.temporal != lastNdl_.temporal ||
        settings.ndl.profile != lastNdl_.profile || settings.ndl.model != lastNdl_.model ||
        (guided && (settings.ndl.grid != lastNdl_.grid || settings.ndl.correction != lastNdl_.correction)) ||
        n.freezeWeights != lastNdlFrozen_);
    // A lens change invalidates temporal history. The Game reconstruction
    // also runs a spatial filter, so present the raw first frame while priming it.
    const bool ndlProcessed = ndlScreen || (ndlResolveTemporal && (!guided || !resetNdlHistory));
    const bool screenChanged = guided && (settings.ndl.gtao != lastNdl_.gtao || settings.ndl.ssgi != lastNdl_.ssgi);
    const bool resetPostHist = resetHistory || resetNdlHistory || screenChanged || postMask != lastPostMask_ || !lastUsedPostProcess_;
    // A stationary preview can integrate the reconstructed HDR while ReSTIR
    // remains at exactly one path per input pixel. Never mix views or OIDN output.
    const bool stabilize = settings.stabilize && settings.neural.enableNkp &&
                           !settings.neural.enableNfi && (upscale || useRestir);
    const bool clearStatic = resetPostHist || sceneChanged || lastSceneVersion_ != sb.sceneVersion ||
                             sb.hasMotion || !oidnBackend_.empty();
    const u32 stableFrames = !stabilize ? 0u : clearStatic ? 1u : std::min(stats_.stableFrames + 1u, 64u);
    // Wavefront integrates the lens in its own accumulator. Single-frame paths
    // use an independent display history, leaving the radiance and guide AOVs intact.
    const bool integrateLens = physical && !stabilize && (ndl || useRestir || upscale);
    const bool resolveDof = realtimeDof || integrateLens || sampleDof;
    DofPush dof{};
    if (resolveDof) {
        if (!pipeDof_.valid()) {
            if (auto st = loadComputePipeline("postprocess/DepthOfField.cs.spv", "csDepthOfField",
                                              "RayXel.DepthOfField", shDof_, pipeDof_); !st) return st;
        }
        if (!dofHdrTex_.valid()) {
            rhi::TextureDesc d{};
            d.extent = {settings.width,settings.height,1u};
            d.format = rhi::Format::RGBA32_FLOAT;
            d.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferSrc;
            d.registerBindless = true;
            d.debugName = "RayXel.DOF.HDR";
            auto tex = device_.createTexture(d);
            if (!tex) return tex.status();
            dofHdrTex_ = tex.value();
        }
        auto ti = device_.textureInfo(dofHdrTex_);
        if (!ti) return ti.status();
        dof.dst = ti.value().bindlessStorageIndex;
        dof.width = settings.width;
        dof.height = settings.height;
        dof.halfRes = upscale;
        dof.tanY = std::tan(std::clamp(camera.verticalFovDeg,1.f,175.f) * (3.141592654f/360.f));
        dof.invFocus = 1.f / std::max(camera.focusDistance, .01f);
        dof.scale = camera.apertureRadius * float(settings.height) / (2.f * dof.tanY);
        dof.tone = static_cast<u32>(settings.toneMap);
        dof.exposure = settings.exposure * camera.exposure;
        if(neuralDof){
            dof.weights=device_.getBufferDeviceAddress(weightsBuf_);dof.hidden=hidden_;
            dof.cap=settings.dofCap;dof.debug=settings.dofDebug;
            dof.blades=requestPT?0:settings.dofBlades;dof.rotation=settings.dofRotation;
            if(sampleDof){dof.samples=device_.getBufferDeviceAddress(lensBuf_);dof.spp=samplesPerStep;}
            if(settings.dofTemporal){
                dof.current=device_.getBufferDeviceAddress(dofHist_[stats_.frameIndex%2]);
                if(!resetHistory&&!modelChanged&&lastDof_.current&&lastDof_.current!=dof.current&&lastDof_.tanY==dof.tanY&&
                    lastDof_.cap==dof.cap&&lastDof_.blades==dof.blades&&lastDof_.rotation==dof.rotation&&
                    !screenChanged&&postMask==lastPostMask_&&lastDof_.spp==dof.spp){
                    dof.previous=lastDof_.current;dof.temporal=1;
                }
            }
        }
        if (integrateLens) {
            const bool restart = !dofResolved_ || resetHistory || sceneChanged || sb.hasMotion ||
                lastSceneVersion_ != sb.sceneVersion || resetNdlHistory || screenChanged ||
                postMask != lastPostMask_ || !oidnBackend_.empty();
            dof.history = restart ? 1u : std::min(lastDof_.history + 1u, ndl ? 24u : 128u);
        }
    }
    // Continuous motion is a series of small changes; a single edit may be a lamp switched on.
    const f32 lightingChange = !contentEdited ? 0.0f : contentEdited_ ? 0.25f : 1.0f;
    if (contentEdited && hasNeural) {
        if (Status st = neuralHub_->notifySceneChange(lightingChange); !st) return st;
    }
    if (resetHistory) restirHistoryValid_ = false;
    if (capture || resetHistory || sceneChanged || lastSceneVersion_ != sb.sceneVersion || useRestir || upscale || ndl)
        stats_.accumulatedSamples = 0u;
    hasInterpolatedFrame_ = false;
    forceReset_ = true; // Retry failed submissions with fresh histories.

    auto tiHdr = device_.textureInfo(accumHdrTex_);
    auto tiRecon = device_.textureInfo(reconstructedHdrTex_);
    auto tiAlb = device_.textureInfo(aovAlbedoTex_);
    auto tiNrm = device_.textureInfo(aovNormalTex_);
    auto tiEm = device_.textureInfo(aovEmissionTex_);
    auto tiMot = device_.textureInfo(aovMotionTex_);
    auto tiDiff = device_.textureInfo(aovDiffuseTex_);
    auto tiSpec = device_.textureInfo(aovSpecularTex_);
    auto tiVar = device_.textureInfo(varianceTex_);
    auto tiDisp = device_.textureInfo(displayTex_);
    auto tiInterp = device_.textureInfo(interpolatedDisplay_);
    if (!tiInterp) return tiInterp.status();
    if (!tiHdr || !tiRecon || !tiAlb || !tiNrm || !tiEm || !tiMot || !tiDiff || !tiSpec || !tiVar || !tiDisp) {
        return Status::error(StatusCode::InternalError, "Failed to query AOV texture info");
    }

    u32 production[7]{};
    for (u32 i = 0; i < std::size(production); ++i) {
        auto info = device_.textureInfo(productionTex_[i]);
        if (!info) return info.status();
        production[i] = info.value().bindlessStorageIndex;
    }
    const u32 curSurfSlot = restirPing_ & 1u;
    const u32 prevSurfSlot = curSurfSlot ^ 1u;
    const u64 curPrimarySurfAddr = device_.getBufferDeviceAddress(primarySurfBuf_[curSurfSlot]);
    const u64 prevPrimarySurfAddr = device_.getBufferDeviceAddress(primarySurfBuf_[prevSurfSlot]);

    const u64 pathStatesAddr = device_.getBufferDeviceAddress(pathStatesBuf_);
    const u64 queueAAddr = device_.getBufferDeviceAddress(activeQueueBuf_);
    const u64 queueBAddr = device_.getBufferDeviceAddress(nextQueueBuf_);
    const u64 missAddr = device_.getBufferDeviceAddress(missQueueBuf_);
    const u64 hitAddr = device_.getBufferDeviceAddress(hitQueueBuf_);
    const u64 shadowAddr = device_.getBufferDeviceAddress(shadowQueueBuf_);
    const u64 countersAddr = device_.getBufferDeviceAddress(countersBuf_);
    const u64 paramsBaseAddr = device_.getBufferDeviceAddress(paramsBuf_);
    const u64 neuralParamsBaseAddr = device_.getBufferDeviceAddress(neuralParamsBuf_);

    neural::NeuralGpuAddresses nAddr{};
    if (hasNeural) {
        nAddr = neuralHub_->gpuAddresses();
        auto nMapRes = device_.mapBuffer(neuralParamsBuf_);
        if (!nMapRes) return nMapRes.status();
        auto* nArr = static_cast<GpuWavefrontNeuralParams*>(nMapRes.value());
        const auto& camPos = scene.camera().position;
        const auto casters = settings.neural.enableNcc
                                 ? scene.collectSpecularCasterSpheresCamRel(16u)
                                 : std::vector<scene::Vec4f>{};
        for (u32 s = 0u; s < pathBatches; ++s) {
            GpuWavefrontNeuralParams np{};
            np.cynrcData = nAddr.cynrcData;
            np.nrcAccumBuf = nAddr.nrcAccumBuf;
            np.npgQueries = nAddr.npgQueriesBuf;
            np.npgLobes = nAddr.npgLobesBuf;
            np.npgTrainSamples = nAddr.npgTrainSamples;
            np.npgTrainCount = nAddr.npgTrainCount;
            np.nvcQueries = nAddr.nvcQueriesBuf;
            np.nvcVisOut = nAddr.nvcVisOutBuf;
            np.nvcTrainSamples = nAddr.nvcTrainSamples;
            np.nvcTrainCount = nAddr.nvcTrainCount;
            np.trainHistory = nAddr.trainHistoryBuf;
            np.trainHistoryCount = nAddr.trainHistoryCount;
            np.cynccData = nAddr.cynccData;
            np.nccAccumBuf = nAddr.nccAccumBuf;
            np.bssrdfData = nAddr.bssrdfData;
            np.cameraWorld[0] = static_cast<f32>(camPos.x);
            np.cameraWorld[1] = static_cast<f32>(camPos.y);
            np.cameraWorld[2] = static_cast<f32>(camPos.z);
            // Train once on fresh paths, never on importance-selected replays.
            constexpr u32 trainBits = (1u << 1u) | (1u << 3u) | (1u << 5u) | (1u << 7u);
            np.flags = (batchedPt && s != 0u) ? neuralMask & ~trainBits : neuralMask;
            np.nrcCacheBounce = settings.neural.nrcCacheBounce;
            np.trainStride = std::max(settings.neural.trainStride, 1u);
            np.npgGuideFraction = settings.neural.npgGuideFraction;
            np.npgMinRoughness = settings.neural.npgMinRoughness;
            np.npgLobeCount = nAddr.npgLobeCount;
            np.nvcClusterCount = nAddr.nvcClusterCount;
            np.maxNpgTrainSamples = nAddr.maxNpgTrainSamples;
            np.maxNvcTrainSamples = nAddr.maxNvcTrainSamples;
            np.maxTrainPaths = nAddr.maxTrainPaths;
            np.nvcMinVisibility = nAddr.nvcMinVisibility;
            np.frameSeed = stats_.frameIndex * 16u + s + 1u;
            np.nccPhotonCount = std::clamp(settings.neural.nccPhotonsPerStep, 1024u, 131072u);
            np.nccCasterCount = static_cast<u32>(casters.size());
            np.queryBatchSize = (n.enableNpg || n.enableNvc) ? neural::NeuralHub::bounceBatchSize : 0u;
            for (u32 c = 0u; c < np.nccCasterCount; ++c) {
                np.nccCasters[c][0] = casters[c].x;
                np.nccCasters[c][1] = casters[c].y;
                np.nccCasters[c][2] = casters[c].z;
                np.nccCasters[c][3] = casters[c].w;
            }
            nArr[s] = np;
        }
        device_.unmapBuffer(neuralParamsBuf_);
    }

    // Write 2 ping-pong GpuWavefrontParams per sample in the CpuToGpu params ring
    auto mapRes = device_.mapBuffer(paramsBuf_);
    if (!mapRes) return mapRes.status();
    auto* paramsArr = static_cast<GpuWavefrontParams*>(mapRes.value());

    for (u32 s = 0u; s < pathBatches; ++s) {
        const u64 nPtr = hasNeural ? (neuralParamsBaseAddr + static_cast<u64>(s) * sizeof(GpuWavefrontNeuralParams)) : 0ull;
        for (u32 parity = 0u; parity < 2u; ++parity) {
            GpuWavefrontParams p{};
            p.camera = sb.cameraAddr;
            p.meshes = sb.meshesAddr;
            p.instances = sb.instancesAddr;
            p.materials = sb.materialsAddr;
            p.lights = sb.lightsAddr;
            p.environment = sb.envAddr;
            p.pathStates = pathStatesAddr;
            p.activeQueue = (parity == 0u) ? queueAAddr : queueBAddr;
            p.nextQueue = (parity == 0u) ? queueBAddr : queueAAddr;
            p.missQueue = missAddr;
            p.hitQueue = hitAddr;
            p.shadowQueue = shadowAddr;
            p.counters = countersAddr;
            p.neural = nPtr;
            p.primarySurfaces = curPrimarySurfAddr;
            p.width = traceWidth_;
            p.height = traceHeight_;
            p.lightCount = sb.lightCount;
            p.areaLightCount = sb.areaLightCount;
            p.tlasIndex = sb.tlasBindlessIndex;
            p.maxBounces = maxBounces;
            p.sampleIndex = batchedPt ? s : stats_.accumulatedSamples + s;
            p.ptReplay = batchedPt ? device_.getBufferDeviceAddress(restirParamsBuf_) : 0ull;
            if (ndl) {
                p.ndlGbuffer = device_.getBufferDeviceAddress(ndlBuffers_.gbuffer);
                p.ndlSamples = device_.getBufferDeviceAddress(ndlBuffers_.samples);
                p.ndlHdr = device_.getBufferDeviceAddress(ndlBuffers_.hdr);
                p.ndlLobes = device_.getBufferDeviceAddress(ndlBuffers_.lobes);
                const auto& cam = scene.camera().position;
                p.ndlCameraWorld[0] = static_cast<f32>(cam.x);
                p.ndlCameraWorld[1] = static_cast<f32>(cam.y);
                p.ndlCameraWorld[2] = static_cast<f32>(cam.z);
                p.ndlCount = ndlTrain;
                if (ndlResolveTemporal) {
                    if (guided) {
                        p.ndlPrevious = device_.getBufferDeviceAddress(ndlBuffers_.reflections);
                        if (ndlProcessed)
                            p.ndlCurrent = device_.getBufferDeviceAddress(ndlBuffers_.reconstructed);
                    } else {
                        if (!resetNdlHistory)
                            p.ndlPrevious = device_.getBufferDeviceAddress(ndlHistory_[ndlPing_]);
                        p.ndlCurrent = device_.getBufferDeviceAddress(ndlHistory_[ndlPing_ ^ 1u]);
                    }
                }
                p.ndlScreen = ndlScreen ? 1u : 0u;
                if (ndlProcessed) p.ndlResolvedIndex = tiRecon.value().bindlessStorageIndex;
                if (guided) {
                    p.ndlDirect = device_.getBufferDeviceAddress(ndlBuffers_.direct);
                    p.ndlGuide = device_.getBufferDeviceAddress(ndlBuffers_.guide);
                    p.ndlProbes = device_.getBufferDeviceAddress(ndlBuffers_.probes);
                    p.ndlDim = kNdlDim;
                    p.ndlRays = probePaths ? kNdlRays : 0u;
                }
                p.sampleIndex = ndlFrame;
            }
            p.neuralMaterials = neuralMaterials;
            p.skyShadowQueue = shadowAddr + queueCapacity_ * sizeof(GpuWavefrontShadowRay);
            p.frameIndex = ndl ? ndlFrame : stats_.frameIndex;
            p.lensFrame = stats_.frameIndex;
            if(capture){
                p.lensSamples=device_.getBufferDeviceAddress(lensBuf_);
                p.lensSpp=samplesPerStep;p.lensSlot=s;
            }
            p.bounceIndex = parity;
            p.fireflyClamp = settings.fireflyClamp;
            p.indirectClamp = settings.indirectClamp;
            p.stableFrames = stableFrames;
            p.accumHdrIndex = tiHdr.value().bindlessStorageIndex;
            p.aovAlbedoIndex = tiAlb.value().bindlessStorageIndex;
            p.aovNormalIndex = tiNrm.value().bindlessStorageIndex;
            p.aovEmissionIndex = tiEm.value().bindlessStorageIndex;
            p.aovMotionIndex = tiMot.value().bindlessStorageIndex;
            p.varianceIndex = tiVar.value().bindlessStorageIndex;
            p.flags = (upscale ? 1u : 0u) | (settings.randomWalkSss ? 2u : 0u) |
                      (batchedPt && settings.ptMis ? 4u : 0u) |
                      (ndl ? (settings.ndl.spp - 1u) << 8u : 0u) | (quality ? 1u << 13u : 0u) |
                      (reuseProbes ? 1u << 14u : 0u);
            p.jitterX = jitter.x;
            p.jitterY = jitter.y;
            p.aovDiffuseIndex = tiDiff.value().bindlessStorageIndex;
            p.aovSpecularIndex = tiSpec.value().bindlessStorageIndex;
            p.adaptiveThreshold = batchedPt ? 0.f : settings.adaptiveThreshold;
            p.adaptiveMinSamples = settings.adaptiveMinSamples;
            p.hasMotion = sb.hasMotion;
            std::copy_n(production, 7, p.production);
            paramsArr[s * 2u + parity] = p;
        }
    }
    device_.unmapBuffer(paramsBuf_);

    if (useRestir) {
        auto rMap = device_.mapBuffer(restirParamsBuf_);
        if (!rMap) return rMap.status();
        GpuRestirParams rp{};
        rp.camera = sb.cameraAddr;
        rp.meshes = sb.meshesAddr;
        rp.instances = sb.instancesAddr;
        rp.materials = sb.materialsAddr;
        rp.lights = sb.lightsAddr;
        rp.environment = sb.envAddr;
        rp.curSurfaces = curPrimarySurfAddr;
        rp.prevSurfaces = prevPrimarySurfAddr;
        rp.prevDi = device_.getBufferDeviceAddress(restirDiBuf_[prevSurfSlot]);
        rp.curDi = device_.getBufferDeviceAddress(restirDiBuf_[2u]);
        rp.outDi = device_.getBufferDeviceAddress(restirDiBuf_[curSurfSlot]);
        rp.prevGi = device_.getBufferDeviceAddress(restirGiBuf_[prevSurfSlot]);
        rp.curGi = device_.getBufferDeviceAddress(restirGiBuf_[2u]);
        rp.outGi = device_.getBufferDeviceAddress(restirGiBuf_[curSurfSlot]);
        rp.prevPt = rp.prevGi;
        rp.curPt = rp.curGi;
        rp.outPt = rp.outGi;
        rp.directDiffBuf = device_.getBufferDeviceAddress(restirDirectDiffBuf_);
        rp.directSpecBuf = device_.getBufferDeviceAddress(restirDirectSpecBuf_);
        rp.width = traceWidth_;
        rp.height = traceHeight_;
        rp.lightCount = sb.lightCount;
        rp.areaLightCount = sb.areaLightCount;
        rp.straightSheets = sb.straightSheets ? kStraightSheets : 0u;
        rp.tlasIndex = sb.tlasBindlessIndex;
        rp.frameIndex = stats_.frameIndex;
        rp.historyValid = restirHistoryValid_ ? 1u : 0u;
        rp.fireflyClamp = settings.fireflyClamp;
        rp.accumHdrIndex = tiHdr.value().bindlessStorageIndex;
        rp.aovAlbedoIndex = tiAlb.value().bindlessStorageIndex;
        rp.aovNormalIndex = tiNrm.value().bindlessStorageIndex;
        rp.aovEmissionIndex = tiEm.value().bindlessStorageIndex;
        rp.aovMotionIndex = tiMot.value().bindlessStorageIndex;
        rp.varianceIndex = tiVar.value().bindlessStorageIndex;
        rp.aovDiffuseIndex = tiDiff.value().bindlessStorageIndex;
        rp.aovSpecularIndex = tiSpec.value().bindlessStorageIndex;
        rp.hasMotion = sb.hasMotion;
        rp.upscale = upscale;
        rp.jitterX = jitter.x;
        rp.jitterY = jitter.y;
        rp.maxBounces = maxBounces;
        rp.ptCandidates = settings.ptCandidates;
        rp.ptFlags = settings.ptMis | (settings.randomWalkSss << 1u);
        rp.indirectClamp = settings.indirectClamp;
        std::copy_n(production, 7, rp.production);
        std::memcpy(rMap.value(), &rp, sizeof(rp));
        device_.unmapBuffer(restirParamsBuf_);
    }

    if (hasPost) {
        const auto pa = neuralHub_->postProcessAddresses();
        auto pMap = device_.mapBuffer(postParamsBuf_);
        if (!pMap) return pMap.status();
        GpuPostAovParams pp{};
        pp.scene = paramsBaseAddr;
        pp.camera = sb.cameraAddr;
        pp.primarySurfaces = curPrimarySurfAddr;
        pp.hdrInOut = pa.hdrInOut;
        pp.diffDemodOut = pa.diffDemod;
        pp.specDemodOut = pa.specDemod;
        pp.diffAlbedoOut = pa.diffAlbedo;
        pp.specAlbedoOut = pa.specAlbedo;
        pp.emissiveOut = pa.emissive;
        pp.depthOut = pa.depth;
        pp.depthNormOut = pa.depthNorm;
        pp.normalRoughOut = pa.normalRough;
        pp.normalMetallicViewOut = pa.normalMetallicView;
        pp.motionUvOut = pa.motionUv;
        pp.motionPxOut = pa.motionPx;
        pp.materialClassOut = pa.materialClass;
        pp.albedoRoughOut = pa.albedoRough;
        pp.width = traceWidth_;
        pp.height = traceHeight_;
        pp.accumHdrIndex = ndlProcessed ? tiRecon.value().bindlessStorageIndex
                                             : tiHdr.value().bindlessStorageIndex;
        pp.aovAlbedoIndex = tiAlb.value().bindlessStorageIndex;
        pp.aovNormalIndex = tiNrm.value().bindlessStorageIndex;
        pp.aovEmissionIndex = tiEm.value().bindlessStorageIndex;
        pp.aovMotionIndex = tiMot.value().bindlessStorageIndex;
        pp.aovDiffuseIndex = tiDiff.value().bindlessStorageIndex;
        pp.aovSpecularIndex = tiSpec.value().bindlessStorageIndex;
        pp.outputWidth = settings.width;
        pp.outputHeight = settings.height;
        pp.interpolatedHdr = pa.interpolatedHdr;
        pp.guideDepth = pa.guideDepth;
        pp.guideMotion = pa.guideMotion;
        pp.diffAlbedoIndex = production[5];
        pp.specAlbedoIndex = production[6];
        pp.interpolatedIndex = tiInterp.value().bindlessStorageIndex;
        pp.toneMapOp = static_cast<u32>(settings.toneMap);
        pp.exposure = settings.exposure * scene.camera().exposure;
        pp.interpolate = !realtimeDof && settings.neural.enableNfi && !resetPostHist && settings.displayAov == AovType::Combined;
        pp.outReconstructedHdrIndex = tiRecon.value().bindlessStorageIndex;
        std::memcpy(pMap.value(), &pp, sizeof(pp));
        device_.unmapBuffer(postParamsBuf_);
    }

    auto cmdRes = device_.beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) return cmdRes.status();
    auto cmd = cmdRes.takeValue();

    // Transition all AOV + display textures to General layout
    {
        rhi::BarrierBatch b{};
        const rhi::TextureLayout oldLay =
            texturesInitialized_ ? rhi::TextureLayout::General : rhi::TextureLayout::Undefined;
        std::vector<rhi::TextureHandle> allTex = {
            accumHdrTex_, reconstructedHdrTex_, aovAlbedoTex_, aovNormalTex_, aovEmissionTex_,
            aovMotionTex_, aovDiffuseTex_, aovSpecularTex_, varianceTex_, displayTex_, interpolatedDisplay_,
        };
        if (dofHdrTex_.valid()) allTex.push_back(dofHdrTex_);
        allTex.insert(allTex.end(), std::begin(productionTex_), std::end(productionTex_));
        for (const auto& t : allTex) {
            rhi::TextureBarrierDesc tb{};
            tb.texture = t;
            tb.srcStage = rhi::PipelineStage::AllCommands;
            tb.srcAccess = texturesInitialized_ ? (rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite)
                                                : rhi::AccessFlags::None;
            tb.dstStage = rhi::PipelineStage::ComputeShader;
            tb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
            tb.oldLayout = oldLay;
            if (t == dofHdrTex_ && !dofInitialized_) {
                tb.oldLayout = rhi::TextureLayout::Undefined;
                tb.srcAccess = rhi::AccessFlags::None;
            }
            tb.newLayout = rhi::TextureLayout::General;
            b.textureBarriers.push_back(tb);
        }
        cmd->pipelineBarrier(b);
    }

    const u32 gx8 = (traceWidth_ + 7u) / 8u;
    const u32 gy8 = (traceHeight_ + 7u) / 8u;
    if (settings.gpuTiming) {
        if (!timingPool_.valid()) {
            auto pool = device_.createTimestampQueryPool(8);
            if (!pool) return pool.status();
            timingPool_ = pool.takeValue();
        }
        cmd->resetQueryPool(timingPool_, 0, 8);
    }
    auto stamp = [&](u32 id) {
        if (settings.gpuTiming) cmd->writeTimestamp(timingPool_, rhi::PipelineStage::AllCommands, id);
    };
    stamp(0);
    if (quality) {
        if (physical || resetHistory || sceneChanged || lastSceneVersion_ != sb.sceneVersion || sb.hasMotion || ndlHadMotion_ ||
            (guided && ndlResolveTemporal && !lastNdl_.temporal)) {
            cmd->bindComputePipeline(pipeNdlGbuffer_);
            cmd->pushConstants(paramsBaseAddr);
            cmd->dispatch(gx8, gy8, 1u);
            addComputeToComputeAndIndirectBarrier(*cmd);
            if (guided && ndlResolveTemporal) {
                cmd->bindComputePipeline(pipeNdlTrack_);
                cmd->pushConstants(paramsBaseAddr);
                cmd->dispatch((settings.width + 15u) / 16u, (settings.height + 15u) / 16u, 1u);
                addComputeToComputeAndIndirectBarrier(*cmd);
            }
        }
        if (auto st = neuralHub_->selectNdl(*cmd, ndlBuffers_, settings.width, settings.height, ndlPoints, sb.hasMotion, resetNdlHistory); !st)
            return st;
        addComputeToComputeAndIndirectBarrier(*cmd);
    }
    stamp(1);
    const u32 outX = (settings.width + 7u) / 8u;
    const u32 outY = (settings.height + 7u) / 8u;

    if (useRestir && !batchedPt) {
        const u64 rAddr = device_.getBufferDeviceAddress(restirParamsBuf_);
        auto runRestir = [&](rhi::PipelineHandle pipe) {
            cmd->bindComputePipeline(pipe);
            cmd->pushConstants(rAddr);
            cmd->dispatch(gx8, gy8, 1u);
            addComputeToComputeAndIndirectBarrier(*cmd);
        };
        runRestir(pipeRestirGbuf_);
        if (settings.enableRestirPt) {
            runRestir(temporalPipe);
            runRestir(spatialPipe);
        } else {
            runRestir(pipeRestirDiInit_);
            runRestir(pipeRestirDiReuse_);
            runRestir(pipeRestirGiInit_[sky]);
            runRestir(pipeRestirGiReuse_[sky]);
        }
    } else if (!ndl || ndlTrain) {
        for (u32 s = 0u; s < pathBatches; ++s) {
            if (batchedPt && s == settings.ptCandidates && !restirHistoryValid_) continue;
            const bool trainBatch = !batchedPt || s == 0u;
            const u64 pEven = paramsBaseAddr + static_cast<u64>(s * 2u + 0u) * sizeof(GpuWavefrontParams);
            const u64 pOdd  = paramsBaseAddr + static_cast<u64>(s * 2u + 1u) * sizeof(GpuWavefrontParams);

            // Reset wavefront queue counters before Generate (supports Adaptive Sampling early skip)
            cmd->fillBuffer(countersBuf_, 0ull, 32ull, 0u);
            {
                rhi::BarrierBatch b{};
                rhi::MemoryBarrierDesc mb{};
                mb.srcStage = rhi::PipelineStage::Transfer | rhi::PipelineStage::ComputeShader;
                mb.srcAccess = rhi::AccessFlags::TransferWrite | rhi::AccessFlags::ShaderWrite;
                mb.dstStage = rhi::PipelineStage::ComputeShader;
                mb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
                b.memoryBarriers.push_back(mb);
                cmd->pipelineBarrier(b);
            }

            if (hasNeural) {
                if (Status st = neuralHub_->recordBeginSample(*cmd, settings.neural, numPixels); !st) return st;
                if (trainBatch && (neuralMask & (1u << 7u)) != 0u) {
                    // CyNCC Photon Tracing pass (L -> S+ -> D caustic photon deposits)
                    const u32 nPhotons = std::clamp(settings.neural.nccPhotonsPerStep, 1024u, 131072u);
                    cmd->bindComputePipeline(pipeTraceCaustics_);
                    cmd->pushConstants(pEven);
                    cmd->dispatch((nPhotons + 63u) / 64u, 1u, 1u);
                    addComputeToComputeAndIndirectBarrier(*cmd);
                }
            }

            // 1. Generate primary camera rays into QueueA (parity 0)
            cmd->bindComputePipeline(pipeGen_);
            cmd->pushConstants(pEven);
            if (ndl) cmd->dispatch((ndlTrain + probePaths + 63u) / 64u, 1u, 1u);
            else cmd->dispatch(gx8, gy8, 1u);
            addComputeToComputeAndIndirectBarrier(*cmd);

            // Prep Intersect indirect args & reset miss/hit/shadow/next counters
            cmd->bindComputePipeline(pipePrepIsect_);
            cmd->pushConstants(pEven);
            cmd->dispatch(1u, 1u, 1u);
            addComputeToComputeAndIndirectBarrier(*cmd);

            // 2. Wavefront Bounce Loop
            for (u32 bounce = 0u; bounce < pathVertices; ++bounce) {
                const u64 pCur = ((bounce & 1u) == 0u) ? pEven : pOdd;

                // Intersect active rays -> missQueue + hitQueue
                cmd->bindComputePipeline(pipeIsect_);
                cmd->pushConstants(pCur);
                cmd->dispatchIndirect(countersBuf_, offsetof(GpuWavefrontCounters, intersectCmd));
                addComputeToComputeAndIndirectBarrier(*cmd);

                // Prep Shade indirect args
                cmd->bindComputePipeline(pipePrepShade_);
                cmd->pushConstants(pCur);
                cmd->dispatch(1u, 1u, 1u);
                addComputeToComputeAndIndirectBarrier(*cmd);

                // Optional batched neural bounce queries (CyNPG & CyNVC via CyNNL CoopVec/CoopMat)
                if (hasNeural && (settings.neural.enableNpg || settings.neural.enableNvc)) {
                    cmd->bindComputePipeline(pipePrepNeural_);
                    cmd->pushConstants(pCur);
                    cmd->dispatchIndirect(countersBuf_, offsetof(GpuWavefrontCounters, surfaceCmd));
                    addComputeToComputeAndIndirectBarrier(*cmd);

                    constexpr u32 batchSize = neural::NeuralHub::bounceBatchSize;
                    for (u32 first = 0; first < numPixels; ) {
                        const u32 count = std::min(batchSize, numPixels - first);
                        const u64 countOffset = (1 + first / batchSize) * sizeof(GpuWavefrontCounters);
                        if (auto st = neuralHub_->recordBounceQueries(*cmd, countersBuf_, countOffset,
                                                                      count, settings.neural, first); !st)
                            return st;
                        first += count;
                    }
                    addComputeToComputeAndIndirectBarrier(*cmd);
                }

                // Shade Background (misses) & Shade Surface (hits -> NEE shadow rays + nextQueue)
                cmd->bindComputePipeline(pipeShadeBg_);
                cmd->pushConstants(pCur);
                cmd->dispatchIndirect(countersBuf_, offsetof(GpuWavefrontCounters, missCmd));

                cmd->bindComputePipeline(pipeShadeSurf_[neuralMaterials != 0ull][hasNeural][sky]);
                cmd->pushConstants(pCur);
                cmd->dispatchIndirect(countersBuf_, offsetof(GpuWavefrontCounters, surfaceCmd));
                addComputeToComputeAndIndirectBarrier(*cmd);

                // Prep Shadow indirect args, and those of the next Intersect with activeRayCount = nextRayCount
                cmd->bindComputePipeline(pipePrepShadow_);
                cmd->pushConstants(pCur);
                cmd->dispatch(1u, 1u, 1u);
                addComputeToComputeAndIndirectBarrier(*cmd);

                // Shadow rays (NEE visibility -> adds direct radiance to pathStates)
                cmd->bindComputePipeline(pipeShadow_);
                cmd->pushConstants(pCur);
                cmd->dispatchIndirect(countersBuf_, offsetof(GpuWavefrontCounters, shadowCmd));
                // No barrier: the next Intersect reads the rays of the paths, and Shadow only writes their light.
            }
            addComputeToComputeAndIndirectBarrier(*cmd);

            // Sparse paths supply CyNDL targets only. They are never accumulated into the display.
            if (ndl) continue;

            // 2b. Resolve batched CyNRC & CyNCC queries -> nrcAccumBuf / nccAccumBuf
            if (hasNeural && (settings.neural.enableNrc || settings.neural.enableNcc)) {
                if (Status st = neuralHub_->recordResolveQueries(*cmd, numPixels, settings.neural); !st) {
                    return st;
                }
            }

            // 3. Accumulate HDR + AOVs + Welford variance
            cmd->bindComputePipeline(pipeAccum_);
            cmd->pushConstants(pEven);
            cmd->dispatch(gx8, gy8, 1u);
            addComputeToComputeAndIndirectBarrier(*cmd);

            // 3b. Finalize training paths & execute online GPU training (CyNRC / CyNPG / CyNVC / CyNCC)
            if (trainBatch && hasNeural && !settings.neural.freezeWeights) {
                if ((neuralMask & ((1u << 1u) | (1u << 3u))) != 0u) {
                    cmd->bindComputePipeline(pipeFinalizeTrain_);
                    cmd->pushConstants(pEven);
                    cmd->dispatch((nAddr.maxTrainPaths + 63u) / 64u, 1u, 1u);
                    addComputeToComputeAndIndirectBarrier(*cmd);
                }
                if (Status st = neuralHub_->recordOnlineTraining(*cmd, settings.neural); !st) {
                    return st;
                }
                addComputeToComputeAndIndirectBarrier(*cmd);
            }
        }
    }

    stamp(2);
    if (ndl) {
        auto dispatchNdl = [&](rhi::PipelineHandle pipeline, u32 x, u32 y) {
            cmd->bindComputePipeline(pipeline);
            cmd->pushConstants(paramsBaseAddr);
            cmd->dispatch(x, y, 1u);
            addComputeToComputeAndIndirectBarrier(*cmd);
        };
        // The pinhole G-buffer is stable across learning updates on a static view.
        if (!quality && (physical || resetHistory || sceneChanged || lastSceneVersion_ != sb.sceneVersion || sb.hasMotion || ndlHadMotion_))
            dispatchNdl(pipeNdlGbuffer_, gx8, gy8);
        if (ndlPoints) dispatchNdl(pipeNdlTargets_, (ndlPoints + 63u) / 64u, 1u);
        if (probePaths) dispatchNdl(pipeNdlProbes_, kNdlProbes, 1u);
        if (guided && settings.ndl.grid) dispatchNdl(pipeNdlGuide_, gx8, gy8);
        stamp(3);
        const float spread = ndlScreen ? 2.f * std::tan(std::clamp(scene.camera().verticalFovDeg, 1.f, 175.f)
                                                       * (3.141592654f / 360.f)) / float(settings.height) : 0.f;
        if (auto st = neuralHub_->recordNdl(*cmd, ndlBuffers_, settings.width, settings.height,
                                             settings.ndlScale, ndlPoints, ndlLearned, settings.ndl.steps, spread,
                                             lightingChange); !st) return st;
        addComputeToComputeAndIndirectBarrier(*cmd);
        stamp(4);
        dispatchNdl(pipeNdlResolve_, gx8, gy8);
    }

    // 3c. Optional Neural Post-Processing (CyNKP Denoiser -> Cy3DGNE Enhancer -> CyNFI Frame Interp)
    if (hasPost) {
        const u64 postAddr = device_.getBufferDeviceAddress(postParamsBuf_);
        cmd->bindComputePipeline(pipePackPostAovs_);
        cmd->pushConstants(postAddr);
        cmd->dispatch(outX, outY, 1u);
        addComputeToComputeAndIndirectBarrier(*cmd);

        const neural::PostProcessView view{sb.camera, settings.exposure * scene.camera().exposure,
                                           jitter.x, jitter.y, resetPostHist};
        if (Status st = neuralHub_->recordPostProcess(*cmd, settings.width, settings.height,
                                                      settings.neural, view); !st) {
            return st;
        }
        addComputeToComputeAndIndirectBarrier(*cmd);

        cmd->bindComputePipeline(pipeResolvePostHdr_);
        cmd->pushConstants(postAddr);
        cmd->dispatch(outX, outY, 1u);
        addComputeToComputeAndIndirectBarrier(*cmd);
    }

    // 4. ToneMap & AOV display resolve -> displayTex_ (RGBA8_UNORM sRGB)
    {
        ToneMapPushConstants tpc{};
        tpc.accumHdrIndex = (hasPost || ndlProcessed) ? tiRecon.value().bindlessStorageIndex
                                                            : tiHdr.value().bindlessStorageIndex;
        stamp(6);
        if (resolveDof) {
            dof.motion=tiMot.value().bindlessStorageIndex;
            dof.src = tpc.accumHdrIndex;
            dof.depth = tiNrm.value().bindlessStorageIndex;
            recordDof(*cmd, dof);
            tpc.accumHdrIndex = dof.dst;
            if (realtimeDof && settings.neural.enableNfi && !resetPostHist && settings.displayAov == AovType::Combined) {
                auto mid = dof;
                mid.previous=mid.current=0;mid.temporal=0;
                mid.interpolated = neuralHub_->postProcessAddresses().interpolatedHdr;
                mid.dst = tiInterp.value().bindlessStorageIndex;
                if (mid.interpolated) recordDof(*cmd, mid);
            }
        }
        stamp(7);
        tpc.aovAlbedoIndex = tiAlb.value().bindlessStorageIndex;
        tpc.aovNormalIndex = tiNrm.value().bindlessStorageIndex;
        tpc.aovEmissionIndex = tiEm.value().bindlessStorageIndex;
        tpc.aovMotionIndex = tiMot.value().bindlessStorageIndex;
        tpc.varianceIndex = tiVar.value().bindlessStorageIndex;
        tpc.aovDiffuseIndex = tiDiff.value().bindlessStorageIndex;
        tpc.aovSpecularIndex = tiSpec.value().bindlessStorageIndex;
        tpc.outDisplayIndex = tiDisp.value().bindlessStorageIndex;
        tpc.width = settings.width;
        tpc.height = settings.height;
        tpc.toneMapOp = static_cast<u32>(settings.toneMap);
        tpc.aovViewMode = static_cast<u32>(settings.displayAov);
        if (tpc.aovViewMode >= 9u && tpc.aovViewMode <= 16u) {
            tpc.accumHdrIndex = tpc.aovViewMode == 16u ? tiHdr.value().bindlessStorageIndex
                                                      : production[tpc.aovViewMode - 9u];
        }
        tpc.exposure = settings.exposure * scene.camera().exposure;
        tpc.upscale = upscale;
        tpc.pad1 = 0u;
        lastToneMapPass_ = std::bit_cast<decltype(lastToneMapPass_)>(tpc);

        cmd->bindComputePipeline(pipeToneMap_);
        cmd->pushConstants(tpc);
        cmd->dispatch(outX, outY, 1u);
    }

    if (!ndl) { stamp(3); stamp(4); }
    stamp(5);
    if (Status st = device_.submitAndWait(std::move(cmd)); !st) {
        return st;
    }

    // A rejected mod can discard the command list before submission. Only a
    // submitted transition establishes General layout for a subsequent retry.
    texturesInitialized_ = true;
    ndlHadMotion_ = ndl && sb.hasMotion;
    if (ndlResolveTemporal && !guided) ndlPing_ ^= 1u;
    lastNdl_ = settings.ndl;
    lastNdlScale_ = settings.ndlScale;
    lastNdlFrozen_ = n.freezeWeights;
    ndlProbesValid_ = reuseProbes || probePaths != 0u;
    if(settings.dofExport&&!resolveDof)dof.tanY=std::tan(camera.verticalFovDeg*.00872664626f);
    if(settings.dofExport){exportedSpp_=samplesPerStep;exportedBounces_=maxBounces;}
    stats_.gpuDofMs = stats_.gpuStepMs = stats_.gpuPathsMs = stats_.gpuNdlMs = 0;
    if (settings.gpuTiming) {
        auto result = device_.resolveTimestampQueries(timingPool_, 0, 8);
        if (!result) return result.status();
        const auto& t = result.value();
        const auto period = device_.capabilities().timestampPeriodNs * 1.e-6;
        if (t.size() != 8 || std::find(t.begin(), t.end(), rhi::kUnavailableTimestamp) != t.end())
            return Status::error(StatusCode::InternalError, "Missing GPU timestamp");
        stats_.gpuStepMs = (t[5]-t[0])*period;
        stats_.gpuPathsMs = (t[2]-t[1])*period;
        if(resolveDof)stats_.gpuDofMs=(t[7]-t[6])*period;
        stats_.gpuNdlMs = (t[4]-t[3])*period;
    }
    device_.collectGarbage();

    const auto t1 = std::chrono::steady_clock::now();
    forceReset_ = false;
    if (useRestir) restirPing_ ^= 1u;
    restirHistoryValid_ = useRestir;
    lastMaxBounces_ = maxBounces;
    lastPtCandidates_ = settings.ptCandidates;
    lastPtMis_ = settings.ptMis;
    lastNrcBounce_ = settings.neural.nrcCacheBounce;
    lastFireflyClamp_ = settings.fireflyClamp;
    lastIndirectClamp_ = settings.indirectClamp;
    lastRandomWalkSss_ = settings.randomWalkSss;
    lastScene_ = &scene;
    lastContentVersion_ = sb.contentVersion;
    lastWorldVersion_ = sb.worldVersion;
    contentEdited_ = contentEdited;
    stats_.neuralMaterials = neuralMaterials ? static_cast<u32>(materialNets.size()) : 0u;
    lastSceneVersion_ = sb.sceneVersion;
    lastNeuralMask_ = neuralMask;
    lastPostMask_ = postMask;
    dofInitialized_ = dofHdrTex_.valid();
    dofResolved_ = resolveDof;
    lastDof_ = dof;
    lastDofMode_ = camera.dofMode;
    lastFocus_ = camera.focusDistance;
    lastAperture_ = camera.apertureRadius;
    lastUsedPostProcess_ = hasPost || ndlProcessed;
    oidnBackend_.clear();
    lastCameraExposure_ = scene.camera().exposure;
    lastExposure_ = settings.exposure * lastCameraExposure_;
    lastToneMap_ = settings.toneMap;
    lastDisplayAov_ = settings.displayAov;
    hasInterpolatedFrame_ = hasPost && !resetPostHist && settings.displayAov == AovType::Combined &&
                            neuralHub_->hasInterpolatedFrame();
    stats_.ndlTracedPaths = ndlTrain;
    stats_.ndlTrainingPaths = n.freezeWeights ? 0u : ndlTrain;
    stats_.ndlProbePaths = probePaths;
    stats_.ndlPoints = ndl ? settings.ndl.trainingPoints(static_cast<u64>(settings.width) * settings.height) : 0u;
    const auto ndlInfo = ndl ? neuralHub_->info() : neural::NeuralHubInfo{};
    stats_.ndlUpdates = ndlInfo.ndlUpdates;
    stats_.ndlFrames = ndlInfo.ndlFrames;
    stats_.ndlPretrained = ndlInfo.ndlPretrained;
    lastNdlTraced_ = static_cast<u32>(ndlInfo.ndlTraced);
    stats_.stableFrames = stableFrames;
    stats_.accumulatedSamples += samplesPerStep;
    stats_.frameIndex += 1u;
    stats_.lastStepMs = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    stats_.width = settings.width;
    stats_.height = settings.height;
    return Status::ok();
}

Status RenderSession::exportLens(std::string_view path) {
    if(!exportedSpp_||!readable_||!lensBuf_.valid())return Status::error(StatusCode::InvalidArgument,"Lens capture not enabled");
    cyndof::Capture a;
    a.frame={stats_.width,stats_.height,0,stats_.frameIndex-1};a.spp=exportedSpp_;a.bounces=exportedBounces_;
    a.lens={lastFocus_,lastAperture_,2*std::atan(lastDof_.tanY),lastDof_.cap>0?lastDof_.cap:7.f};
    a.samples.resize(lensBytes_/sizeof(cyndof::LensSample));
    if(auto st=device_.readBuffer(lensBuf_,a.samples.data(),lensBytes_);!st)return st;
    std::vector<f32> rgba;
    if(auto st=readRawAov(AovType::RawCombined,rgba);!st)return st;
    for(size_t i=0;i<rgba.size();i+=4)a.raw.push_back({rgba[i],rgba[i+1],rgba[i+2]});
    try{cyndof::writeCapture(std::string(path),a);}
    catch(const std::exception& e){return Status::error(StatusCode::IoError,e.what());}
    return Status::ok();
}

Status RenderSession::publishOidn(const std::vector<f32>& rgba) {
    rhi::TextureMipUpload mip{};
    mip.data = {reinterpret_cast<const u8*>(rgba.data()), rgba.size() * sizeof(f32)};
    if (auto st = device_.uploadTextureMips(reconstructedHdrTex_, {&mip, 1}, rhi::TextureLayout::General); !st)
        return st;
    if (lastDisplayAov_ != AovType::Combined && !dofResolved_) return Status::ok();

    // Reuse the exact display transform of the last frame. HDR exports stay linear.
    auto src = device_.textureInfo(reconstructedHdrTex_);
    auto dst = device_.textureInfo(displayTex_);
    if (!src) return src.status();
    if (!dst) return dst.status();
    auto list = device_.beginCommandList(rhi::QueueType::Graphics);
    if (!list) return list.status();
    auto cmd = list.takeValue();
    ToneMapPushConstants tpc{};
    tpc.accumHdrIndex = src.value().bindlessStorageIndex;
    if (dofResolved_) {
        auto dof = lastDof_;
        dof.current=dof.previous=0;dof.temporal=0;
        dof.src = tpc.accumHdrIndex;
        if (dof.history) dof.history = 1;
        recordDof(*cmd, dof);
        tpc.accumHdrIndex = dof.dst;
        if (lastDisplayAov_ != AovType::Combined) return device_.submitAndWait(std::move(cmd));
    }
    tpc.outDisplayIndex = dst.value().bindlessStorageIndex;
    tpc.width = allocWidth_;
    tpc.height = allocHeight_;
    tpc.toneMapOp = static_cast<u32>(lastToneMap_);
    tpc.exposure = lastExposure_;
    cmd->bindComputePipeline(pipeToneMap_);
    cmd->pushConstants(tpc);
    cmd->dispatch((allocWidth_ + 7) / 8, (allocHeight_ + 7) / 8, 1);
    return device_.submitAndWait(std::move(cmd));
}

Status RenderSession::setDisplay(AovType aov, ToneMapOperator toneMap, f32 exposure) {
    if (!stats_.accumulatedSamples || !displayTex_.valid())
        return Status::error(StatusCode::GraphInvalidState, "Nothing rendered to display");
    if (static_cast<u32>(aov) > static_cast<u32>(AovType::RawCombined) ||
        static_cast<u32>(toneMap) > static_cast<u32>(ToneMapOperator::Filmic) || !std::isfinite(exposure) || exposure < 0.0f)
        return Status::error(StatusCode::InvalidArgument, "Invalid display view, tone mapping or exposure");
    auto src = device_.textureInfo(aovTexture(aov));
    if (!src) return src.status();
    auto tpc = std::bit_cast<ToneMapPushConstants>(lastToneMapPass_);
    // The other views have an index of their own in the pass.
    if (aov == AovType::Combined || aov >= AovType::Cryptomatte) tpc.accumHdrIndex = src.value().bindlessStorageIndex;
    tpc.aovViewMode = static_cast<u32>(aov);
    tpc.toneMapOp = static_cast<u32>(toneMap);
    tpc.exposure = exposure * lastCameraExposure_;
    auto list = device_.beginCommandList(rhi::QueueType::Graphics);
    if (!list) return list.status();
    auto cmd = list.takeValue();
    cmd->bindComputePipeline(pipeToneMap_);
    cmd->pushConstants(tpc);
    cmd->dispatch((allocWidth_ + 7) / 8, (allocHeight_ + 7) / 8, 1);
    if (auto st = device_.submitAndWait(std::move(cmd)); !st) return st;
    lastDisplayAov_ = aov;
    lastToneMap_ = toneMap;
    lastExposure_ = tpc.exposure;
    hasInterpolatedFrame_ = false;
    return Status::ok();
}

Status RenderSession::presentToSwapchain(rhi::Swapchain& swapchain, f32 rawSplit) {
    return presentTexture(swapchain, displayTex_, lastDisplayAov_ == AovType::Combined ? rawSplit : 0.0f);
}

Status RenderSession::presentInterpolatedToSwapchain(rhi::Swapchain& swapchain) {
    if (!hasInterpolatedFrame_)
        return Status::error(StatusCode::GraphInvalidState, "No intermediate frame available");
    return presentTexture(swapchain, interpolatedDisplay_);
}

Status RenderSession::presentTexture(rhi::Swapchain& swapchain, rhi::TextureHandle source, f32 rawSplit) {
    if (!initialized_ || !source.valid()) {
        return Status::error(StatusCode::GraphInvalidState, "Nothing rendered to present");
    }
    if (Status st = ensurePresentPipeline(swapchain.format()); !st) {
        return st;
    }

    const Extent2D ext = swapchain.extent();
    const auto view = fittedRenderArea({allocWidth_, allocHeight_}, ext);
    PresentPushConstants ppc{};
    if (rawSplit > 0.0f) {
        auto raw = device_.textureInfo(accumHdrTex_);
        if (!raw) return raw.status();
        ppc.rawTexIndex = raw.value().bindlessSampledIndex;
        ppc.splitX = static_cast<u32>(view.offset.x) +
                     std::max(1u, static_cast<u32>(std::min(rawSplit, 1.0f) * view.extent.width));
        ppc.traceScale = traceWidth_ != allocWidth_ || traceHeight_ != allocHeight_ ? 2u : 1u;
        ppc.toneMapOp = static_cast<u32>(lastToneMap_);
        ppc.exposure = lastExposure_;
    }
    // Before the acquire: an image that is acquired and never presented is lost to the swapchain.
    auto tiDisp = device_.textureInfo(source);
    if (!tiDisp) return tiDisp.status();
    auto cmdRes = device_.beginCommandList(rhi::QueueType::Graphics);
    if (!cmdRes) return cmdRes.status();
    auto cmd = cmdRes.takeValue();

    auto acqRes = swapchain.acquireNextImage();
    if (!acqRes) return acqRes.status();
    const rhi::AcquiredImage acq = acqRes.value();

    // Transition source General -> ShaderReadOnly and swapchain Undefined -> ColorAttachment
    {
        rhi::BarrierBatch b{};
        rhi::TextureBarrierDesc tbSrc{};
        tbSrc.texture = source;
        tbSrc.srcStage = rhi::PipelineStage::ComputeShader;
        tbSrc.srcAccess = rhi::AccessFlags::ShaderWrite;
        tbSrc.dstStage = rhi::PipelineStage::FragmentShader;
        tbSrc.dstAccess = rhi::AccessFlags::ShaderRead;
        tbSrc.oldLayout = rhi::TextureLayout::General;
        tbSrc.newLayout = rhi::TextureLayout::ShaderReadOnly;
        b.textureBarriers.push_back(tbSrc);
        if (ppc.splitX) {
            tbSrc.texture = accumHdrTex_;
            b.textureBarriers.push_back(tbSrc);
        }

        rhi::TextureBarrierDesc tbDst{};
        tbDst.texture = acq.texture;
        // Chains with the semaphore of the acquire: the transition must not start before it.
        tbDst.srcStage = rhi::PipelineStage::ColorAttachmentOutput;
        tbDst.srcAccess = rhi::AccessFlags::None;
        tbDst.dstStage = rhi::PipelineStage::ColorAttachmentOutput;
        tbDst.dstAccess = rhi::AccessFlags::ColorAttachmentWrite;
        tbDst.oldLayout = rhi::TextureLayout::Undefined;
        tbDst.newLayout = rhi::TextureLayout::ColorAttachment;
        b.textureBarriers.push_back(tbDst);
        cmd->pipelineBarrier(b);
    }

    rhi::RenderingInfo ri{};
    ri.renderArea = {{0, 0}, {ext.width, ext.height}};
    rhi::RenderingAttachment att{};
    att.texture = acq.texture;
    att.layout = rhi::TextureLayout::ColorAttachment;
    att.loadOp = view.extent == ext ? rhi::LoadOp::DontCare : rhi::LoadOp::Clear;
    att.storeOp = rhi::StoreOp::Store;
    ri.colorAttachments.push_back(att);

    cmd->beginRendering(ri);
    cmd->setViewport({static_cast<f32>(view.offset.x), static_cast<f32>(view.offset.y),
                      static_cast<f32>(view.extent.width), static_cast<f32>(view.extent.height), 0.0f, 1.0f});
    cmd->setScissor(view);
    cmd->bindGraphicsPipeline(pipePresent_);

    ppc.displayTexIndex = tiDisp.value().bindlessSampledIndex;
    ppc.samplerIndex = device_.getSamplerBindlessIndex(linearSampler_);
    ppc.swapchainIsSrgb =
        (swapchain.format() == rhi::Format::BGRA8_SRGB || swapchain.format() == rhi::Format::RGBA8_SRGB) ? 1u : 0u;
    cmd->pushConstants(ppc);
    cmd->draw(3u, 1u, 0u, 0u);
    cmd->endRendering();

    // Transition source back to General and swapchain ColorAttachment -> PresentSrc
    {
        rhi::BarrierBatch b{};
        rhi::TextureBarrierDesc tbSrc{};
        tbSrc.texture = source;
        tbSrc.srcStage = rhi::PipelineStage::FragmentShader;
        tbSrc.srcAccess = rhi::AccessFlags::ShaderRead;
        tbSrc.dstStage = rhi::PipelineStage::ComputeShader;
        tbSrc.dstAccess = rhi::AccessFlags::ShaderWrite;
        tbSrc.oldLayout = rhi::TextureLayout::ShaderReadOnly;
        tbSrc.newLayout = rhi::TextureLayout::General;
        b.textureBarriers.push_back(tbSrc);
        if (ppc.splitX) {
            tbSrc.texture = accumHdrTex_;
            tbSrc.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
            b.textureBarriers.push_back(tbSrc);
        }

        rhi::TextureBarrierDesc tbDst{};
        tbDst.texture = acq.texture;
        tbDst.srcStage = rhi::PipelineStage::ColorAttachmentOutput;
        tbDst.srcAccess = rhi::AccessFlags::ColorAttachmentWrite;
        tbDst.dstStage = rhi::PipelineStage::BottomOfPipe;
        tbDst.dstAccess = rhi::AccessFlags::None;
        tbDst.oldLayout = rhi::TextureLayout::ColorAttachment;
        tbDst.newLayout = rhi::TextureLayout::PresentSrc;
        b.textureBarriers.push_back(tbDst);
        cmd->pipelineBarrier(b);
    }

    // Nothing on the CPU depends on this copy: the next step waits for the queue anyway.
    if (auto submitted = device_.submit(std::move(cmd)); !submitted) return submitted.status();
    return swapchain.present(acq.imageIndex);
}

rhi::TextureHandle RenderSession::aovTexture(AovType aov) const noexcept {
    switch (aov) {
        case AovType::Combined:    return dofResolved_ ? dofHdrTex_ : (lastUsedPostProcess_ || !oidnBackend_.empty()) ? reconstructedHdrTex_ : accumHdrTex_;
        case AovType::Albedo:      return aovAlbedoTex_;
        case AovType::Normal:      return aovNormalTex_;
        case AovType::Depth:       return aovNormalTex_;
        case AovType::Emission:    return aovEmissionTex_;
        case AovType::Motion:      return aovMotionTex_;
        case AovType::Variance:    return varianceTex_;
        case AovType::Diffuse:     return aovDiffuseTex_;
        case AovType::Specular:    return aovSpecularTex_;
        case AovType::RawCombined: return accumHdrTex_;
        case AovType::Cryptomatte:
        case AovType::DiffuseDirect:
        case AovType::DiffuseIndirect:
        case AovType::SpecularDirect:
        case AovType::SpecularIndirect:
        case AovType::DiffuseAlbedo:
        case AovType::SpecularAlbedo:
            return productionTex_[static_cast<u32>(aov) - static_cast<u32>(AovType::Cryptomatte)];
    }
    return {};
}

Status RenderSession::readDisplayRgba8(std::vector<u8>& outRgba8) {
    return readTextureRgba8(displayTex_, outRgba8);
}

Status RenderSession::readInterpolatedRgba8(std::vector<u8>& outRgba8) {
    if (!hasInterpolatedFrame_)
        return Status::error(StatusCode::GraphInvalidState, "No interpolated frame available");
    return readTextureRgba8(interpolatedDisplay_, outRgba8);
}

Status RenderSession::readDisplayRgba8(std::span<u8> outRgba8) { return readTextureRgba8(displayTex_, outRgba8); }

Status RenderSession::readTextureRgba8(rhi::TextureHandle texture, std::vector<u8>& outRgba8) {
    outRgba8.resize(static_cast<std::size_t>(allocWidth_) * allocHeight_ * 4u);
    return readTextureRgba8(texture, std::span<u8>(outRgba8));
}

Status RenderSession::readTextureRgba8(rhi::TextureHandle texture, std::span<u8> outRgba8) {
    if (!texture.valid() || allocWidth_ == 0u || allocHeight_ == 0u)
        return Status::error(StatusCode::GraphInvalidState, "No rendered display texture");
    if (outRgba8.size() != static_cast<std::size_t>(allocWidth_) * allocHeight_ * 4u)
        return Status::error(StatusCode::InvalidArgument, "Display buffer of the wrong size");
    return readback(texture, {allocWidth_, allocHeight_}, outRgba8.data(), outRgba8.size());
}

// Copies a General-layout texture to the CPU through a buffer kept between calls.
Status RenderSession::readback(rhi::TextureHandle texture, Extent2D extent, void* dst, u64 bytes) {
    if (readbackBytes_ < bytes) {
        if (readbackBuf_.valid()) device_.destroyBuffer(readbackBuf_);
        readbackBuf_ = {};
        readbackBytes_ = 0;
        rhi::BufferDesc desc{};
        desc.size = bytes;
        desc.usage = rhi::BufferUsage::TransferDst;
        desc.memory = rhi::MemoryUsage::GpuToCpu;
        desc.registerBindless = false;
        desc.debugName = "RayXel.Readback";
        auto created = device_.createBuffer(desc);
        if (!created) return created.status();
        readbackBuf_ = created.value();
        readbackBytes_ = bytes;
    }
    auto list = device_.beginCommandList(rhi::QueueType::Graphics);
    if (!list) return list.status();
    auto cmd = list.takeValue();

    rhi::TextureBarrierDesc tb{};
    tb.texture = texture;
    tb.srcStage = rhi::PipelineStage::ComputeShader;
    tb.srcAccess = rhi::AccessFlags::ShaderWrite;
    tb.dstStage = rhi::PipelineStage::Transfer;
    tb.dstAccess = rhi::AccessFlags::TransferRead;
    tb.oldLayout = rhi::TextureLayout::General;
    tb.newLayout = rhi::TextureLayout::TransferSrc;
    rhi::BarrierBatch toCopy{};
    toCopy.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(toCopy);

    rhi::BufferTextureCopyRegion region{};
    region.textureExtent = {extent.width, extent.height, 1u};
    cmd->copyTextureToBuffer(texture, rhi::TextureLayout::TransferSrc, readbackBuf_, region);

    std::swap(tb.srcStage, tb.dstStage);
    std::swap(tb.oldLayout, tb.newLayout);
    tb.srcAccess = rhi::AccessFlags::TransferRead;
    tb.dstAccess = rhi::AccessFlags::ShaderRead | rhi::AccessFlags::ShaderWrite;
    rhi::BarrierBatch toShader{};
    toShader.textureBarriers.push_back(tb);
    cmd->pipelineBarrier(toShader);

    if (Status st = device_.submitAndWait(std::move(cmd)); !st) return st;
    return device_.readBuffer(readbackBuf_, dst, bytes);
}

// Neighbouring pixels mostly show the same object: hash its name once per run.
static f32 cryptomatteId(u32 id, u32& lastId, f32& lastHash) {
    if (id != lastId) {
        lastId = id;
        lastHash = io::cryptomatteIdFloat(id);
    }
    return lastHash;
}

Status RenderSession::readAovRgba32f(AovType aov, std::vector<f32>& outRgba32f) {
    outRgba32f.resize(static_cast<std::size_t>(allocWidth_) * allocHeight_ * 4u);
    return readAovRgba32f(aov, std::span<f32>(outRgba32f));
}

Status RenderSession::readAovRgba32f(AovType aov, std::span<f32> outRgba32f) {
    if (auto st = readRawAov(aov, outRgba32f); !st) return st;
    if (aov == AovType::Cryptomatte) {
        u32 lastId[2] = {};
        f32 lastHash[2] = {};
        for (std::size_t i = 0; i < outRgba32f.size(); i += 2)
            outRgba32f[i] = cryptomatteId(std::bit_cast<u32>(outRgba32f[i]), lastId[i / 2 % 2], lastHash[i / 2 % 2]);
    } else if (aov == AovType::Depth) {
        for (std::size_t i = 0; i < outRgba32f.size(); i += 4)
            outRgba32f[i] = outRgba32f[i+1] = outRgba32f[i+2] = outRgba32f[i+3];
    }
    return Status::ok();
}

Status RenderSession::readRawAov(AovType aov, std::vector<f32>& outRgba32f, bool beforeDof) {
    outRgba32f.resize(static_cast<std::size_t>(allocWidth_) * allocHeight_ * 4u);
    return readRawAov(aov, std::span<f32>(outRgba32f), beforeDof);
}

Status RenderSession::readRawAov(AovType aov, std::span<f32> out, bool beforeDof) {
    const auto tex = beforeDof && aov == AovType::Combined && dofResolved_ && !lastDof_.history
        ? (lastUsedPostProcess_ ? reconstructedHdrTex_ : accumHdrTex_) : aovTexture(aov);
    if (!tex.valid() || allocWidth_ == 0u || allocHeight_ == 0u)
        return Status::error(StatusCode::GraphInvalidState, "No rendered AOV texture");
    if (out.size() != static_cast<std::size_t>(allocWidth_) * allocHeight_ * 4u)
        return Status::error(StatusCode::InvalidArgument, "AOV buffer of the wrong size");
    const bool full = (aov == AovType::Combined && (dofResolved_ || lastUsedPostProcess_ || !oidnBackend_.empty()));
    const u32 w = full ? allocWidth_ : traceWidth_;
    const u32 h = full ? allocHeight_ : traceHeight_;
    if (Status st = readback(tex, {w, h}, out.data(), static_cast<u64>(w) * h * 4u * sizeof(f32)); !st) return st;
    if (w != allocWidth_ || h != allocHeight_) {
        // Replicate a half-resolution pass in place, from the end: a pixel never lands on one still to read.
        for (std::size_t y = allocHeight_; y-- > 0u;)
            for (std::size_t x = allocWidth_; x-- > 0u;) {
                const std::size_t src = (y / 2u * w + x / 2u) * 4u, dst = (y * allocWidth_ + x) * 4u;
                for (std::size_t c = 0u; c < 4u; ++c) out[dst + c] = out[src + c];
            }
    }
    return Status::ok();
}

Status RenderSession::saveDisplayPpm(const std::filesystem::path& filePath) {
    std::vector<u8> rgba;
    if (Status st = readDisplayRgba8(rgba); !st) return st;

    std::ofstream out(filePath, std::ios::binary);
    if (!out) return Status::error(StatusCode::IoError, "Failed to open PPM output");
    out << "P6\n" << allocWidth_ << ' ' << allocHeight_ << "\n255\n";
    std::vector<u8> rgb(static_cast<std::size_t>(allocWidth_) * allocHeight_ * 3u);
    const std::size_t n = static_cast<std::size_t>(allocWidth_) * allocHeight_;
    for (std::size_t i = 0u; i < n; ++i) {
        rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return out ? Status::ok() : Status::error(StatusCode::IoError, "Failed writing PPM output");
}

Status RenderSession::saveCombinedHdr(const std::filesystem::path& filePath) {
    std::vector<f32> rgba;
    if (Status st = readAovRgba32f(AovType::Combined, rgba); !st) return st;

    std::ofstream out(filePath, std::ios::binary);
    if (!out) return Status::error(StatusCode::IoError, "Failed to open HDR output");
    out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " << allocHeight_ << " +X " << allocWidth_ << "\n";
    const std::size_t n = static_cast<std::size_t>(allocWidth_) * allocHeight_;
    std::vector<u8> rgbe(n * 4u);
    for (std::size_t i = 0u; i < n; ++i) {
        floatRgbToRgbe(rgba[i * 4u + 0u], rgba[i * 4u + 1u], rgba[i * 4u + 2u], &rgbe[i * 4u]);
    }
    out.write(reinterpret_cast<const char*>(rgbe.data()), static_cast<std::streamsize>(rgbe.size()));
    return out ? Status::ok() : Status::error(StatusCode::IoError, "Failed writing HDR output");
}

Status RenderSession::saveMultiLayerExr(const std::filesystem::path& filePath) {
    if (allocWidth_ == 0u || allocHeight_ == 0u) {
        return Status::error(StatusCode::GraphInvalidState, "No rendered frame to export as EXR");
    }
    std::vector<f32> comb, alb, nrm, em, mot, diff, spec, var;
    if (Status st = readAovRgba32f(AovType::Combined, comb); !st) return st;
    if (Status st = readAovRgba32f(AovType::Albedo, alb); !st) return st;
    if (Status st = readAovRgba32f(AovType::Normal, nrm); !st) return st;
    if (Status st = readAovRgba32f(AovType::Emission, em); !st) return st;
    if (Status st = readAovRgba32f(AovType::Motion, mot); !st) return st;
    if (Status st = readAovRgba32f(AovType::Diffuse, diff); !st) return st;
    if (Status st = readAovRgba32f(AovType::Specular, spec); !st) return st;
    if (Status st = readAovRgba32f(AovType::Variance, var); !st) return st;

    const std::size_t n = static_cast<std::size_t>(allocWidth_) * allocHeight_;
    io::ExrImage img{};
    img.width = allocWidth_;
    img.height = allocHeight_;

    auto addChan = [&](const char* name, const std::vector<f32>& src, u32 comp) {
        io::ExrChannel ch{};
        ch.name = name;
        ch.pixels.resize(n);
        for (std::size_t i = 0u; i < n; ++i) {
            ch.pixels[i] = src[i * 4u + comp];
        }
        img.channels.push_back(std::move(ch));
    };

    addChan("R", comb, 0u);
    addChan("G", comb, 1u);
    addChan("B", comb, 2u);
    addChan("Albedo.R", alb, 0u);
    addChan("Albedo.G", alb, 1u);
    addChan("Albedo.B", alb, 2u);
    addChan("Normal.X", nrm, 0u);
    addChan("Normal.Y", nrm, 1u);
    addChan("Normal.Z", nrm, 2u);
    addChan("Depth.Z", nrm, 3u);
    addChan("Diffuse.R", diff, 0u);
    addChan("Diffuse.G", diff, 1u);
    addChan("Diffuse.B", diff, 2u);
    addChan("Specular.R", spec, 0u);
    addChan("Specular.G", spec, 1u);
    addChan("Specular.B", spec, 2u);
    addChan("Emission.R", em, 0u);
    addChan("Emission.G", em, 1u);
    addChan("Emission.B", em, 2u);
    addChan("Motion.X", mot, 0u);
    addChan("Motion.Y", mot, 1u);
    addChan("Variance.V", var, 3u);

    addChan("SampleCount.V", var, 2u);
    std::vector<f32> layer;
    auto addRgb = [&](const std::string& name, const std::vector<f32>& src) {
        addChan((name + ".R").c_str(), src, 0u);
        addChan((name + ".G").c_str(), src, 1u);
        addChan((name + ".B").c_str(), src, 2u);
    };
    if (auto st = readRawAov(AovType::RawCombined, layer); !st) return st;
    addRgb("RawCombined", layer);
    for (bool glossy : {false, true}) {
        const std::string prefix = glossy ? "Specular" : "Diffuse";
        std::vector<f32> factor;
        if (auto st = readRawAov(glossy ? AovType::SpecularAlbedo : AovType::DiffuseAlbedo, factor); !st)
            return st;
        addRgb(prefix + "Albedo", factor);
        for (bool direct : {true, false}) {
            const auto type = glossy ? (direct ? AovType::SpecularDirect : AovType::SpecularIndirect)
                                     : (direct ? AovType::DiffuseDirect : AovType::DiffuseIndirect);
            if (auto st = readRawAov(type, layer); !st) return st;
            const auto name = prefix + (direct ? "Direct" : "Indirect");
            addRgb(name, layer);
            for (std::size_t i = 0; i < layer.size(); ++i)
                layer[i] /= std::max(factor[i], 0.02f);
            addRgb(name + "Demod", layer);
        }
    }

    if (auto st = readRawAov(AovType::Cryptomatte, layer); !st) return st;
    std::set<u32> uniqueIds;
    u32 lastId[2] = {};
    f32 lastHash[2] = {};
    for (std::size_t i = 0; i < layer.size(); i += 2) {
        const u32 id = std::bit_cast<u32>(layer[i]);
        if (id && id != lastId[i / 2 % 2]) uniqueIds.insert(id);
        layer[i] = cryptomatteId(id, lastId[i / 2 % 2], lastHash[i / 2 % 2]);
    }
    addRgb("CryptoObject00", layer);
    addChan("CryptoObject00.A", layer, 3u);

    std::vector<u32> idVec(uniqueIds.begin(), uniqueIds.end());
    img.stringAttributes.push_back({"writer", std::string("RayXel ") + versionString()});
    img.stringAttributes.push_back({"cryptomatte/3ae39a5/name", "CryptoObject"});
    img.stringAttributes.push_back({"cryptomatte/3ae39a5/hash", "MurmurHash3_32"});
    img.stringAttributes.push_back({"cryptomatte/3ae39a5/conversion", "uint32_to_float32"});
    img.stringAttributes.push_back({"cryptomatte/3ae39a5/manifest", io::cryptomatteManifestJson(idVec)});

    return io::writeExrFile(filePath, img);
}

} // namespace rayxel::render
