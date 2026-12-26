#include "rayxel/c_api.h"

#include "rayxel/RayXel.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct RxContext_T {
    std::unique_ptr<rayxel::neural::NeuralDeviceRequest> neuralReq;
    std::unique_ptr<rayxel::rhi::Device> device;
    std::unique_ptr<rayxel::neural::NeuralHub> neuralHub;
    std::string shaderDir;
};

struct RxScene_T {
    RxContext ctx = nullptr;
    std::unique_ptr<rayxel::scene::Scene> scene;
    std::vector<rayxel::scene::MeshHandle> meshes;
    std::vector<rayxel::scene::MaterialHandle> materials;
    std::vector<rayxel::scene::InstanceHandle> instances;
    std::vector<rayxel::scene::LightHandle> lights;
};

struct RxSession_T {
    RxContext ctx = nullptr;
    std::unique_ptr<rayxel::render::RenderSession> session;
};

namespace {

RxStatus mapStatus(const rayxel::Status& st) noexcept {
    if (st.isOk()) return RX_OK;
    switch (st.code) {
        case rayxel::StatusCode::InvalidArgument:
        case rayxel::StatusCode::OutOfBounds:
            return RX_ERR_INVALID_ARG;
        case rayxel::StatusCode::UnsupportedFeature:
            return RX_ERR_UNSUPPORTED;
        case rayxel::StatusCode::IoError:
        case rayxel::StatusCode::NotFound:
            return RX_ERR_IO;
        default:
            return RX_ERR_RUNTIME;
    }
}

template <class T>
bool isFinite3(const T* v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

bool isInvertible(const float* m) noexcept {
    for (int i = 0; i < 16; ++i)
        if (!std::isfinite(m[i])) return false;
    const auto at = [m](int i) { return static_cast<double>(m[i]); };
    const double det = at(0) * (at(5) * at(10) - at(6) * at(9)) - at(4) * (at(1) * at(10) - at(2) * at(9)) +
                       at(8) * (at(1) * at(6) - at(2) * at(5));
    return std::isfinite(det) && det != 0.0;
}

} // namespace

// No C++ exception may cross the C boundary: the caller could not catch it.
#define RX_GUARDED catch (const std::bad_alloc&) { return RX_ERR_RUNTIME; } \
                   catch (...) { return RX_ERR_RUNTIME; }

extern "C" {

uint32_t rxGetApiVersion(void) { return RX_C_API_VERSION; }
const char* rxGetVersionString(void) { return rayxel::versionString(); }

RxStatus rxCreateContext(const RxContextDesc* desc, RxContext* outCtx) try {
    if (!desc || !outCtx) return RX_ERR_INVALID_ARG;
    if (desc->apiVersion != 0u && desc->apiVersion != RX_C_API_VERSION) return RX_ERR_INVALID_ARG;

    auto neuralReq = std::make_unique<rayxel::neural::NeuralDeviceRequest>();

    rayxel::rhi::DeviceDesc dd{};
    dd.applicationName = "RayXel";
    dd.enableValidation = (desc->enableValidation != 0);
    dd.headless = (desc->headless != 0);
    dd.preferredDeviceIndex = desc->preferredDeviceIndex;
    dd.hostDeviceRequest = neuralReq->callback();

    auto devRes = rayxel::rhi::createVulkanDevice(dd);
    if (!devRes) return mapStatus(devRes.status());

    auto* c = new RxContext_T();
    c->neuralReq = std::move(neuralReq);
    c->device = devRes.takeValue();
    c->shaderDir = desc->shaderDir ? desc->shaderDir : "shaders";
    if (c->neuralReq->usable()) {
        auto hub = std::make_unique<rayxel::neural::NeuralHub>();
        if (hub->initialize(*c->device, *c->neuralReq)) {
            c->neuralHub = std::move(hub);
        }
    }
    *outCtx = c;
    return RX_OK;
} RX_GUARDED

void rxDestroyContext(RxContext ctx) {
    if (!ctx) return;
    if (ctx->device) (void)ctx->device->waitIdle();
    ctx->neuralHub.reset();
    ctx->device.reset();
    ctx->neuralReq.reset();
    delete ctx;
}

const char* rxContextGetDeviceName(RxContext ctx) {
    if (!ctx || !ctx->device) return "";
    return ctx->device->capabilities().deviceName.c_str();
}

uint64_t rxContextGetValidationErrorCount(RxContext ctx) {
    if (!ctx || !ctx->device) return 0ull;
    return ctx->device->validationErrorCount();
}

RxStatus rxContextSetSceneBounds(RxContext ctx, const float boundsMin[3], const float boundsMax[3]) try {
    if (!ctx || !boundsMin || !boundsMax || !isFinite3(boundsMin) || !isFinite3(boundsMax) ||
        !(boundsMin[0] < boundsMax[0]) || !(boundsMin[1] < boundsMax[1]) || !(boundsMin[2] < boundsMax[2]))
        return RX_ERR_INVALID_ARG;
    if (!ctx->neuralHub) return RX_OK;
    return mapStatus(ctx->neuralHub->setSceneBounds({boundsMin[0], boundsMin[1], boundsMin[2]},
                                                    {boundsMax[0], boundsMax[1], boundsMax[2]}));
} RX_GUARDED

RxStatus rxCreateScene(RxContext ctx, RxScene* outScene) try {
    if (!ctx || !ctx->device || !outScene) return RX_ERR_INVALID_ARG;
    auto* s = new RxScene_T();
    s->ctx = ctx;
    s->scene = std::make_unique<rayxel::scene::Scene>(*ctx->device);
    *outScene = s;
    return RX_OK;
} RX_GUARDED

void rxDestroyScene(RxScene scene) {
    delete scene;
}

RxStatus rxScenePopulateCornellBox(RxScene scene) try {
    if (!scene || !scene->scene) return RX_ERR_INVALID_ARG;
    return mapStatus(rayxel::scene::populateCornellBoxScene(*scene->scene));
} RX_GUARDED

RxStatus rxSceneAddMesh(RxScene scene, const RxVertex* vertices, uint32_t vertexCount,
                        const uint32_t* indices, uint32_t indexCount,
                        const char* debugName, RxHandle* outMesh) try {
    if (!scene || !scene->scene || !vertices || !indices || !outMesh) return RX_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < vertexCount; ++i)
        if (!isFinite3(&vertices[i].px) || !isFinite3(&vertices[i].nx)) return RX_ERR_INVALID_ARG;
    rayxel::scene::MeshDesc md{};
    md.debugName = debugName ? debugName : "Mesh";
    md.vertices.resize(vertexCount);
    static_assert(sizeof(RxVertex) == sizeof(rayxel::scene::GpuVertex));
    std::memcpy(md.vertices.data(), vertices, static_cast<std::size_t>(vertexCount) * sizeof(RxVertex));
    md.indices.assign(indices, indices + indexCount);

    auto r = scene->scene->addMesh(md);
    if (!r) return mapStatus(r.status());
    const RxHandle id = static_cast<RxHandle>(scene->meshes.size());
    scene->meshes.push_back(r.value());
    *outMesh = id;
    return RX_OK;
} RX_GUARDED

RxStatus rxSceneAddMaterial(RxScene scene, const RxMaterialDesc* desc, RxHandle* outMaterial) try {
    if (!scene || !scene->scene || !desc || !outMaterial) return RX_ERR_INVALID_ARG;
    rayxel::scene::MaterialDesc md{};
    md.baseColor = {desc->baseColor[0], desc->baseColor[1], desc->baseColor[2]};
    md.baseWeight = desc->baseWeight;
    md.metallic = desc->metallic;
    md.roughness = desc->roughness;
    md.ior = desc->ior > 1.0f ? desc->ior : 1.5f;
    md.anisotropy = desc->anisotropy;
    md.diffuseRoughness = desc->diffuseRoughness;
    md.transmissionWeight = desc->transmissionWeight;
    md.transmissionColor = {desc->transmissionColor[0], desc->transmissionColor[1], desc->transmissionColor[2]};
    md.coatWeight = desc->coatWeight;
    md.coatRoughness = desc->coatRoughness;
    md.emissionColor = {desc->emissionColor[0], desc->emissionColor[1], desc->emissionColor[2]};
    md.emissionStrength = desc->emissionStrength;

    auto r = scene->scene->addMaterial(md);
    if (!r) return mapStatus(r.status());
    const RxHandle id = static_cast<RxHandle>(scene->materials.size());
    scene->materials.push_back(r.value());
    *outMaterial = id;
    return RX_OK;
} RX_GUARDED

RxStatus rxSceneAddInstance(RxScene scene, RxHandle mesh, RxHandle material,
                            const float* colMajorMat4, uint32_t objectId,
                            RxHandle* outInstance) try {
    if (!scene || !scene->scene || mesh >= scene->meshes.size() ||
        (material != RX_INVALID_HANDLE && material >= scene->materials.size()) ||
        (colMajorMat4 && !isInvertible(colMajorMat4))) return RX_ERR_INVALID_ARG;
    rayxel::scene::InstanceDesc id{};
    id.mesh = scene->meshes[mesh];
    if (material != RX_INVALID_HANDLE) id.material = scene->materials[material];
    if (colMajorMat4) {
        std::memcpy(id.transform.m.data(), colMajorMat4, 16u * sizeof(float));
    }
    id.objectId = objectId;

    auto r = scene->scene->addInstance(id);
    if (!r) return mapStatus(r.status());
    const RxHandle handle = static_cast<RxHandle>(scene->instances.size());
    scene->instances.push_back(r.value());
    if (outInstance) *outInstance = handle;
    return RX_OK;
} RX_GUARDED

RxStatus rxSceneAddLight(RxScene scene, const RxLightDesc* desc, RxHandle* outLight) try {
    if (!scene || !scene->scene || !desc || static_cast<unsigned>(desc->type) > RX_LIGHT_SPOT ||
        !isFinite3(desc->position) || !isFinite3(desc->direction) || !isFinite3(desc->tangent) ||
        !isFinite3(desc->color) || !std::isfinite(desc->intensity) || !std::isfinite(desc->radius) ||
        !std::isfinite(desc->width) || !std::isfinite(desc->height))
        return RX_ERR_INVALID_ARG;
    rayxel::scene::LightDesc ld{};
    ld.type = static_cast<rayxel::scene::LightType>(desc->type);
    ld.position = {desc->position[0], desc->position[1], desc->position[2]};
    ld.direction = {desc->direction[0], desc->direction[1], desc->direction[2]};
    ld.tangent = {desc->tangent[0], desc->tangent[1], desc->tangent[2]};
    ld.color = {desc->color[0], desc->color[1], desc->color[2]};
    ld.intensity = desc->intensity;
    ld.radius = desc->radius;
    ld.width = desc->width;
    ld.height = desc->height;
    ld.twoSided = (desc->twoSided != 0);

    auto r = scene->scene->addLight(ld);
    if (!r) return mapStatus(r.status());
    const RxHandle handle = static_cast<RxHandle>(scene->lights.size());
    scene->lights.push_back(r.value());
    if (outLight) *outLight = handle;
    return RX_OK;
} RX_GUARDED

RxStatus rxSceneSetDof(RxScene scene, RxDofMode mode, float apertureRadius, float focusDistance) try {
    if (!scene || !scene->scene || static_cast<unsigned>(mode) > RX_DOF_NEURAL_PT ||
        !std::isfinite(apertureRadius) || apertureRadius < 0 ||
        !std::isfinite(focusDistance) || focusDistance < .01f) return RX_ERR_INVALID_ARG;
    auto cam = scene->scene->camera();
    cam.dofMode = static_cast<rayxel::scene::DofMode>(mode);
    cam.apertureRadius = apertureRadius;
    cam.focusDistance = focusDistance;
    scene->scene->setCamera(cam);
    return RX_OK;
} RX_GUARDED

RxStatus rxSceneSetCamera(RxScene scene, const RxCameraDesc* desc) try {
    if (!scene || !scene->scene || !desc || !isFinite3(desc->position) || !isFinite3(desc->target) ||
        !isFinite3(desc->up) || !(desc->verticalFovDeg > 0.0f && desc->verticalFovDeg < 180.0f) ||
        !std::isfinite(desc->apertureRadius) || desc->apertureRadius < 0.0f)
        return RX_ERR_INVALID_ARG;
    rayxel::scene::CameraDesc cd{};
    cd.dofMode = scene->scene->camera().dofMode; // chosen by rxSceneSetDof
    cd.position = {desc->position[0], desc->position[1], desc->position[2]};
    cd.target = {desc->target[0], desc->target[1], desc->target[2]};
    cd.up = {desc->up[0], desc->up[1], desc->up[2]};
    cd.verticalFovDeg = desc->verticalFovDeg;
    cd.apertureRadius = desc->apertureRadius;
    cd.focusDistance = desc->focusDistance > 0.0f ? desc->focusDistance : 3.0f;
    cd.exposure = desc->exposure > 0.0f ? desc->exposure : 1.0f;
    scene->scene->setCamera(cd);
    return RX_OK;
} RX_GUARDED

RxStatus rxCreateSession(RxContext ctx, RxSession* outSession) try {
    if (!ctx || !ctx->device || !outSession) return RX_ERR_INVALID_ARG;
    auto sess = std::make_unique<rayxel::render::RenderSession>(*ctx->device);
    if (auto st = sess->initialize(ctx->shaderDir); !st) {
        return mapStatus(st);
    }
    if (ctx->neuralHub) {
        sess->setNeuralHub(ctx->neuralHub.get());
    }
    auto* s = new RxSession_T();
    s->ctx = ctx;
    s->session = std::move(sess);
    *outSession = s;
    return RX_OK;
} RX_GUARDED

void rxDestroySession(RxSession session) {
    delete session;
}

static RxStatus renderStep(RxSession session, RxScene scene, const RxRenderSettings* settings,
                           uint32_t ndlScale, RxRenderStats* outStats) {
    if (!session || !session->session || !scene || !scene->scene || session->ctx != scene->ctx || !settings ||
        static_cast<unsigned>(settings->toneMap) > RX_TONEMAP_FILMIC ||
        static_cast<unsigned>(settings->displayAov) > RX_AOV_RAW_COMBINED) return RX_ERR_INVALID_ARG;
    rayxel::render::RenderSettings rs{};
    rs.width = settings->width;
    rs.height = settings->height;
    rs.maxBounces = settings->maxBounces > 0u ? settings->maxBounces : 8u;
    rs.samplesPerStep = settings->samplesPerStep > 0u ? settings->samplesPerStep : 1u;
    rs.fireflyClamp = settings->fireflyClamp;
    rs.toneMap = static_cast<rayxel::render::ToneMapOperator>(settings->toneMap);
    rs.displayAov = static_cast<rayxel::render::AovType>(settings->displayAov);
    rs.exposure = settings->exposure > 0.0f ? settings->exposure : 1.0f;
    rs.resetAccumulation = (settings->resetAccumulation != 0);
    rs.neural.enableNrc = (settings->enableNrc != 0);
    rs.neural.enableNpg = (settings->enableNpg != 0);
    rs.neural.enableNvc = (settings->enableNvc != 0);
    rs.neural.enableNcc = (settings->enableNcc != 0);
    rs.neural.enableBssrdf = (settings->enableBssrdf != 0);
    rs.neural.enableNkp = (settings->enableNkp != 0);
    rs.neural.enable3dgne = (settings->enable3dgne != 0);
    rs.neural.nkpUpscale = settings->enableNkp == RX_NKP_UPSCALE_2X || settings->enableNkp == RX_NKP_UPSCALE_2X_FAST;
    rs.neural.nkpFast = settings->enableNkp == RX_NKP_NATIVE_FAST || settings->enableNkp == RX_NKP_UPSCALE_2X_FAST;
    rs.neural.g3dUseNeuralModel = settings->enable3dgne == RX_3DGNE_MODEL;
    rs.enableRestirPt = settings->enableRestir == RX_RESTIR_PT;
    rs.neural.enableNfi = (settings->enableNfi != 0);
    rs.enableRestir = (settings->enableRestir != 0);
    if (ndlScale) {
        rs.profile = rayxel::render::RenderProfile::NeuralDeferred;
        rs.ndlScale = ndlScale;
        rs.randomWalkSss = true;
    } else if (rs.enableRestir) rs.profile = rayxel::render::RenderProfile::RealtimePreview;
    else if (rs.neural.enableNkp) rs.profile = rayxel::render::RenderProfile::OfflineNeural;
    rs.adaptiveThreshold = settings->adaptiveThreshold;
    rs.neural.freezeWeights = (settings->freezeNeuralWeights != 0);

    auto st = session->session->renderStep(*scene->scene, rs);
    if (!st) return mapStatus(st);
    if (outStats) {
        const auto& s = session->session->stats();
        outStats->accumulatedSamples = s.accumulatedSamples;
        outStats->frameIndex = s.frameIndex;
        outStats->lastStepMs = s.lastStepMs;
        outStats->width = s.width;
        outStats->height = s.height;
    }
    return RX_OK;
}

RxStatus rxSessionRenderStep(RxSession session, RxScene scene, const RxRenderSettings* settings,
                             RxRenderStats* outStats) try {
    return renderStep(session, scene, settings, 0, outStats);
} RX_GUARDED

RxStatus rxSessionRenderCyNdlStep(RxSession session, RxScene scene, const RxRenderSettings* settings,
                                  uint32_t inferenceScale, RxRenderStats* outStats) try {
    if (inferenceScale != 1 && inferenceScale != 2 && inferenceScale != 4) return RX_ERR_INVALID_ARG;
    return renderStep(session, scene, settings, inferenceScale, outStats);
} RX_GUARDED

RxStatus rxSessionReadDisplayRgba8(RxSession session, uint8_t* dstBuffer, size_t dstBytes) try {
    if (!session || !session->session || !dstBuffer) return RX_ERR_INVALID_ARG;
    std::vector<rayxel::u8> tmp;
    if (auto st = session->session->readDisplayRgba8(tmp); !st) return mapStatus(st);
    if (dstBytes < tmp.size()) return RX_ERR_INVALID_ARG;
    std::memcpy(dstBuffer, tmp.data(), tmp.size());
    return RX_OK;
} RX_GUARDED

RxStatus rxSessionReadAovRgba32f(RxSession session, RxAovType aov, float* dstBuffer, size_t dstFloats) try {
    if (!session || !session->session || !dstBuffer ||
        static_cast<unsigned>(aov) > RX_AOV_RAW_COMBINED) return RX_ERR_INVALID_ARG;
    std::vector<rayxel::f32> tmp;
    if (auto st = session->session->readAovRgba32f(static_cast<rayxel::render::AovType>(aov), tmp); !st) {
        return mapStatus(st);
    }
    if (dstFloats < tmp.size()) return RX_ERR_INVALID_ARG;
    std::memcpy(dstBuffer, tmp.data(), tmp.size() * sizeof(float));
    return RX_OK;
} RX_GUARDED

RxStatus rxSessionDenoiseOidn(RxSession session, uint32_t forceCpu) try {
    if (!session || !session->session) return RX_ERR_INVALID_ARG;
    return mapStatus(session->session->denoiseOidn(forceCpu != 0));
} RX_GUARDED

RxStatus rxSessionDenoiseOidnFast(RxSession session, uint32_t forceCpu) try {
    if (!session || !session->session) return RX_ERR_INVALID_ARG;
    return mapStatus(session->session->denoiseOidn(forceCpu != 0, true));
} RX_GUARDED

RxStatus rxSessionSavePpm(RxSession session, const char* filePath) try {
    if (!session || !session->session || !filePath) return RX_ERR_INVALID_ARG;
    return mapStatus(session->session->saveDisplayPpm(filePath));
} RX_GUARDED

RxStatus rxSessionSaveHdr(RxSession session, const char* filePath) try {
    if (!session || !session->session || !filePath) return RX_ERR_INVALID_ARG;
    return mapStatus(session->session->saveCombinedHdr(filePath));
} RX_GUARDED

RxStatus rxSessionSaveExr(RxSession session, const char* filePath) try {
    if (!session || !session->session || !filePath) return RX_ERR_INVALID_ARG;
    return mapStatus(session->session->saveMultiLayerExr(filePath));
} RX_GUARDED

} // extern "C"
