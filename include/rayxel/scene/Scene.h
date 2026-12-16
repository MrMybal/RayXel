#pragma once

#include "rayxel/core/Status.h"
#include "rayxel/core/Types.h"
#include "rayxel/rhi/Device.h"
#include "rayxel/rhi/Resources.h"
#include "rayxel/scene/Camera.h"
#include "rayxel/scene/Lights.h"
#include "rayxel/scene/Material.h"

#include <span>
#include <string>
#include <vector>

namespace rayxel::scene {

struct MeshTag {};
struct MaterialTag {};
struct InstanceTag {};
struct LightTag {};
struct TextureTag {};

using MeshHandle = Handle<MeshTag>;
using MaterialHandle = Handle<MaterialTag>;
using InstanceHandle = Handle<InstanceTag>;
using LightHandle = Handle<LightTag>;

// Interleaved vertex (48 bytes, matches RayXelScene.slang GpuVertex).
// Position is at byte offset 0 so BLAS can read VK_FORMAT_R32G32B32_SFLOAT with stride 48.
struct alignas(16) GpuVertex {
    f32 px = 0.0f;
    f32 py = 0.0f;
    f32 pz = 0.0f;
    f32 u = 0.0f;

    f32 nx = 0.0f;
    f32 ny = 1.0f;
    f32 nz = 0.0f;
    f32 v = 0.0f;

    f32 tx = 0.0f;
    f32 ty = 0.0f;
    f32 tz = 0.0f;
    f32 tw = 0.0f; // 0 = no explicit vertex tangent (compute from UVs/Duff)
};
static_assert(sizeof(GpuVertex) == 48, "GpuVertex must be 48 bytes");

// GPU mesh descriptor (32 bytes, matches RayXelScene.slang GpuMesh).
struct alignas(16) GpuMesh {
    u64 verticesAddr = 0ull;       // GpuVertex*
    u64 indicesAddr = 0ull;        // u32* (3 per triangle)
    u64 triMaterialsAddr = 0ull;   // optional u32* per-triangle material index (0 = use instance material)
    u32 vertexCount = 0u;
    u32 triangleCount = 0u;
};
static_assert(sizeof(GpuMesh) == 32, "GpuMesh must be 32 bytes");

// GPU instance descriptor (208 bytes, matches RayXelScene.slang GpuInstance).
struct alignas(16) GpuInstance {
    Mat4f modelMatrix{};      // local -> camera-relative world (metres)
    Mat4f invModelMatrix{};   // camera-relative world -> local
    Mat4f prevModelMatrix{};  // previous frame local -> previous camera-relative world (motion vectors)
    u32 meshIndex = 0u;
    u32 materialIndex = 0u;
    u32 objectId = 0u;        // Cryptomatte / picking ID
    u32 flags = 0u;           // visibility & material flags
};
static_assert(sizeof(GpuInstance) == 208, "GpuInstance must be 208 bytes");

struct MeshDesc {
    std::vector<GpuVertex> vertices;
    std::vector<u32> indices;          // 3 * triangleCount
    std::vector<u32> triangleMaterials; // optional: empty or triangleCount entries
    bool opaque = true;
    std::string debugName = "Mesh";
};

struct InstanceDesc {
    MeshHandle mesh{};
    MaterialHandle material{};
    Mat4f transform = Mat4f::identity(); // local -> world (metres)
    Vec3d worldTranslationOffset{0.0, 0.0, 0.0}; // optional high-precision LWC offset added to transform translation
    u32 objectId = 0u;
    u8 visibilityMask = 0xFFu;
    bool forceOpaque = true;
};

struct GpuSceneBindings {
    u64 cameraAddr = 0ull;
    u64 meshesAddr = 0ull;
    u64 instancesAddr = 0ull;
    u64 materialsAddr = 0ull;
    u64 lightsAddr = 0ull;
    u64 envAddr = 0ull;
    u32 meshCount = 0u;
    u32 instanceCount = 0u;
    u32 materialCount = 0u;
    u32 lightCount = 0u;
    u32 tlasBindlessIndex = kInvalidBindlessIndex;
    u64 sceneVersion = 0ull;
    u64 contentVersion = 0ull;
    bool hasMotion = false;
};

class Scene {
public:
    explicit Scene(rhi::Device& device);
    ~Scene();

    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    [[nodiscard]] Result<MeshHandle> addMesh(const MeshDesc& desc);
    [[nodiscard]] Result<MaterialHandle> addMaterial(const MaterialDesc& desc);
    [[nodiscard]] Status updateMaterial(MaterialHandle handle, const MaterialDesc& desc);

    [[nodiscard]] Result<InstanceHandle> addInstance(const InstanceDesc& desc);
    [[nodiscard]] Status updateInstanceTransform(InstanceHandle handle, const Mat4f& transform,
                                                 Vec3d worldOffset = {0.0, 0.0, 0.0});

    [[nodiscard]] Result<LightHandle> addLight(const LightDesc& desc);
    [[nodiscard]] Status updateLight(LightHandle handle, const LightDesc& desc);
    void clearLights();

    void setEnvironment(const EnvironmentDesc& desc);
    [[nodiscard]] const EnvironmentDesc& environment() const noexcept { return envDesc_; }

    void setCamera(const CameraDesc& desc);
    [[nodiscard]] const CameraDesc& camera() const noexcept { return cameraDesc_; }

    void clear();

    // Incrementally uploads dirty meshes/materials/lights/instances and rebuilds TLAS if needed.
    // Returns true in *sceneChangedOut if anything affecting progressive accumulation changed.
    [[nodiscard]] Result<GpuSceneBindings> syncToGpu(u32 renderWidth, u32 renderHeight,
                                                     bool* sceneChangedOut = nullptr);

    [[nodiscard]] u32 meshCount() const noexcept { return static_cast<u32>(meshes_.size()); }
    [[nodiscard]] u32 materialCount() const noexcept { return static_cast<u32>(materials_.size()); }
    [[nodiscard]] u32 instanceCount() const noexcept { return static_cast<u32>(instances_.size()); }
    [[nodiscard]] u32 lightCount() const noexcept { return static_cast<u32>(lights_.size()); }
    [[nodiscard]] u64 version() const noexcept { return sceneVersion_; }

    // Bounding spheres (camera-relative xyz, radius w) of specular caustic casters
    // (transmissive dielectrics or mirror metals) for CyNCC photon cone targeting.
    [[nodiscard]] std::vector<Vec4f> collectSpecularCasterSpheresCamRel(u32 maxCount = 16u) const;

private:
    struct MeshEntry {
        rhi::BufferHandle vertexBuf{};
        rhi::BufferHandle indexBuf{};
        rhi::BufferHandle triMatBuf{};
        rhi::AccelerationStructureHandle blas{};
        u32 vertexCount = 0u;
        u32 triangleCount = 0u;
        Vec3f localCenter{0.0f, 0.0f, 0.0f};
        f32 localRadius = 0.0f;
        bool opaque = true;
        u32 generation = 1u;
    };

    struct InstanceEntry {
        InstanceDesc desc{};
        Mat4f prevCamRelModel{};
        bool hasPrevModel = false;
        u32 generation = 1u;
    };

    [[nodiscard]] Status ensureStorageBuffer(rhi::BufferHandle& handle, u64& capacityBytes,
                                             u64 requiredBytes, const char* debugName);

    rhi::Device& device_;

    std::vector<MeshEntry> meshes_;
    std::vector<GpuMaterial> materials_;
    std::vector<InstanceEntry> instances_;
    std::vector<LightDesc> lights_;

    EnvironmentDesc envDesc_{};
    CameraDesc cameraDesc_{};
    CameraDesc prevCameraDesc_{};
    bool hasPrevCamera_ = false;
    u32 lastWidth_ = 0u;
    u32 lastHeight_ = 0u;

    rhi::BufferHandle cameraBuf_{};
    rhi::BufferHandle envBuf_{};
    rhi::BufferHandle meshesBuf_{};
    u64 meshesBufCap_ = 0ull;
    rhi::BufferHandle instancesBuf_{};
    u64 instancesBufCap_ = 0ull;
    rhi::BufferHandle materialsBuf_{};
    u64 materialsBufCap_ = 0ull;
    rhi::BufferHandle lightsBuf_{};
    u64 lightsBufCap_ = 0ull;
    rhi::AccelerationStructureHandle tlas_{};

    bool meshesDirty_ = true;
    bool materialsDirty_ = true;
    bool instancesDirty_ = true;
    bool lightsDirty_ = true;
    bool envDirty_ = true;
    bool cameraDirty_ = true;
    u64 sceneVersion_ = 1ull;
    u64 contentVersion_ = 0ull;
};

} // namespace rayxel::scene
