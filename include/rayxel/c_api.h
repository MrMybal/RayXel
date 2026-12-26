#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(RAYXEL_SHARED_BUILD)
#define RX_API __declspec(dllexport)
#elif defined(_WIN32) && defined(RAYXEL_SHARED_IMPORT)
#define RX_API __declspec(dllimport)
#else
#define RX_API
#endif

#define RX_C_API_VERSION 1u

typedef struct RxContext_T* RxContext;
typedef struct RxScene_T* RxScene;
typedef struct RxSession_T* RxSession;

typedef int32_t RxStatus;
#define RX_OK 0
#define RX_ERR_INVALID_ARG -1
#define RX_ERR_UNSUPPORTED -2
#define RX_ERR_RUNTIME -3
#define RX_ERR_IO -4

typedef uint32_t RxHandle;
#define RX_INVALID_HANDLE 0xFFFFFFFFu

typedef enum RxToneMapOp {
    RX_TONEMAP_AGX = 0,
    RX_TONEMAP_ACES = 1,
    RX_TONEMAP_LINEAR = 2,
    RX_TONEMAP_FILMIC = 3,
} RxToneMapOp;

typedef enum RxAovType {
    RX_AOV_COMBINED = 0,
    RX_AOV_ALBEDO = 1,
    RX_AOV_NORMAL = 2,
    RX_AOV_DEPTH = 3,
    RX_AOV_EMISSION = 4,
    RX_AOV_MOTION = 5,
    RX_AOV_VARIANCE = 6,
    RX_AOV_DIFFUSE = 7,
    RX_AOV_SPECULAR = 8,
    RX_AOV_CRYPTOMATTE = 9,
    RX_AOV_DIFFUSE_DIRECT = 10,
    RX_AOV_DIFFUSE_INDIRECT = 11,
    RX_AOV_SPECULAR_DIRECT = 12,
    RX_AOV_SPECULAR_INDIRECT = 13,
    RX_AOV_DIFFUSE_ALBEDO = 14,
    RX_AOV_SPECULAR_ALBEDO = 15,
    RX_AOV_RAW_COMBINED = 16,
} RxAovType;

typedef enum RxLightType {
    RX_LIGHT_DIRECTIONAL = 0,
    RX_LIGHT_POINT = 1,
    RX_LIGHT_AREA_RECT = 2,
    RX_LIGHT_SPOT = 3,
} RxLightType;

typedef struct RxContextDesc {
    uint32_t apiVersion;
    int32_t enableValidation;
    int32_t headless;
    int32_t preferredDeviceIndex; // -1 = automatic
    const char* shaderDir;        // path containing compiled .spv shaders
} RxContextDesc;

typedef struct RxVertex {
    float px, py, pz, u;
    float nx, ny, nz, v;
    float tx, ty, tz, tw;
} RxVertex;

typedef struct RxMaterialDesc {
    float baseColor[3];
    float baseWeight;
    float metallic;
    float roughness;
    float ior;
    float anisotropy;
    float diffuseRoughness;
    float transmissionWeight;
    float transmissionColor[3];
    float coatWeight;
    float coatRoughness;
    float emissionColor[3];
    float emissionStrength;
} RxMaterialDesc;

typedef struct RxLightDesc {
    RxLightType type;
    double position[3];
    float direction[3];
    float tangent[3];
    float color[3];
    float intensity;
    float radius;
    float width;
    float height;
    int32_t twoSided;
} RxLightDesc;

typedef struct RxCameraDesc {
    double position[3];
    double target[3];
    float up[3];
    float verticalFovDeg;
    float apertureRadius;
    float focusDistance;
    float exposure;
} RxCameraDesc;

// Mode 1 retains the original boolean behavior and struct layout.
#define RX_RESTIR_DI_GI 1
#define RX_RESTIR_PT 2
#define RX_NKP_NATIVE 1
#define RX_NKP_UPSCALE_2X 2
#define RX_NKP_NATIVE_FAST 3
#define RX_NKP_UPSCALE_2X_FAST 4
#define RX_3DGNE_ANALYTICAL 1
#define RX_3DGNE_MODEL 2

typedef struct RxRenderSettings {
    uint32_t width;
    uint32_t height;
    uint32_t maxBounces;
    uint32_t samplesPerStep;
    float fireflyClamp;
    RxToneMapOp toneMap;
    RxAovType displayAov;
    float exposure;
    int32_t resetAccumulation;
    int32_t enableNrc;
    int32_t enableNpg;
    int32_t enableNvc;
    int32_t enableNcc;
    int32_t enableBssrdf;
    int32_t enableNkp;    // 0 or RX_NKP_* (native or 2x, regular or fast)
    int32_t enable3dgne; // 0, RX_3DGNE_ANALYTICAL or RX_3DGNE_MODEL
    int32_t enableNfi;
    int32_t enableRestir; // 0, RX_RESTIR_DI_GI or RX_RESTIR_PT
    float adaptiveThreshold;
    int32_t freezeNeuralWeights;
} RxRenderSettings;

typedef struct RxRenderStats {
    uint32_t accumulatedSamples;
    uint32_t frameIndex;
    double lastStepMs;
    uint32_t width;
    uint32_t height;
} RxRenderStats;

RX_API uint32_t rxGetApiVersion(void);
RX_API const char* rxGetVersionString(void);

RX_API RxStatus rxCreateContext(const RxContextDesc* desc, RxContext* outCtx);
RX_API void rxDestroyContext(RxContext ctx);
RX_API const char* rxContextGetDeviceName(RxContext ctx);
RX_API uint64_t rxContextGetValidationErrorCount(RxContext ctx);
// World box, in metres, that the lighting networks cover. The default only fits a room of 3 m: set it after
// loading a larger scene. The networks start again.
RX_API RxStatus rxContextSetSceneBounds(RxContext ctx, const float boundsMin[3], const float boundsMax[3]);

RX_API RxStatus rxCreateScene(RxContext ctx, RxScene* outScene);
RX_API void rxDestroyScene(RxScene scene);
RX_API RxStatus rxScenePopulateCornellBox(RxScene scene);

RX_API RxStatus rxSceneAddMesh(RxScene scene, const RxVertex* vertices, uint32_t vertexCount,
                               const uint32_t* indices, uint32_t indexCount,
                               const char* debugName, RxHandle* outMesh);
RX_API RxStatus rxSceneAddMaterial(RxScene scene, const RxMaterialDesc* desc, RxHandle* outMaterial);
RX_API RxStatus rxSceneAddInstance(RxScene scene, RxHandle mesh, RxHandle material,
                                   const float* colMajorMat4, uint32_t objectId,
                                   RxHandle* outInstance);
RX_API RxStatus rxSceneAddLight(RxScene scene, const RxLightDesc* desc, RxHandle* outLight);
typedef enum RxDofMode { RX_DOF_OFF = 0, RX_DOF_PHYSICAL = 1, RX_DOF_REALTIME = 2, RX_DOF_NEURAL_REALTIME = 3, RX_DOF_NEURAL_PT = 4 } RxDofMode;
// Call after rxSceneSetCamera. Both distances are in metres.
RX_API RxStatus rxSceneSetDof(RxScene scene, RxDofMode mode, float apertureRadius, float focusDistance);
RX_API RxStatus rxSceneSetCamera(RxScene scene, const RxCameraDesc* desc);

RX_API RxStatus rxCreateSession(RxContext ctx, RxSession* outSession);
RX_API void rxDestroySession(RxSession session);
RX_API RxStatus rxSessionRenderStep(RxSession session, RxScene scene, const RxRenderSettings* settings,
                                    RxRenderStats* outStats);
// CyNDL OnlineLive performs one update frame (or inference only when frozen).
// inferenceScale is 1, 2 or 4. Set enableRestir and other transport modules to zero.
RX_API RxStatus rxSessionRenderCyNdlStep(RxSession session, RxScene scene, const RxRenderSettings* settings,
                                         uint32_t inferenceScale, RxRenderStats* outStats);
RX_API RxStatus rxSessionReadDisplayRgba8(RxSession session, uint8_t* dstBuffer, size_t dstBytes);
// Output dimensions always match RxRenderSettings. Crypto RGBA = (hash, weight) x 2.
// RawCombined = Emission + Diffuse + Specular. CyNDL has no direct/indirect breakdown.
RX_API RxStatus rxSessionReadAovRgba32f(RxSession session, RxAovType aov, float* dstBuffer, size_t dstFloats);
// Optional final pass after rxSessionRenderStep. Set forceCpu to 0 for automatic device selection.
RX_API RxStatus rxSessionDenoiseOidn(RxSession session, uint32_t forceCpu);
RX_API RxStatus rxSessionDenoiseOidnFast(RxSession session, uint32_t forceCpu);
RX_API RxStatus rxSessionSavePpm(RxSession session, const char* filePath);
RX_API RxStatus rxSessionSaveHdr(RxSession session, const char* filePath);
RX_API RxStatus rxSessionSaveExr(RxSession session, const char* filePath);

#ifdef __cplusplus
}
#endif
