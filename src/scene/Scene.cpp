#include "rayxel/scene/Scene.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace rayxel::scene {

namespace {

bool nearlyEqualCamera(const CameraDesc& a, const CameraDesc& b) noexcept {
    auto eqf = [](f32 x, f32 y) { return std::abs(x - y) < 1e-6f; };
    auto eqd = [](f64 x, f64 y) { return std::abs(x - y) < 1e-7; };
    return eqd(a.position.x, b.position.x) && eqd(a.position.y, b.position.y) && eqd(a.position.z, b.position.z) &&
           eqd(a.target.x, b.target.x) && eqd(a.target.y, b.target.y) && eqd(a.target.z, b.target.z) &&
           eqf(a.up.x, b.up.x) && eqf(a.up.y, b.up.y) && eqf(a.up.z, b.up.z) &&
           eqf(a.verticalFovDeg, b.verticalFovDeg) && a.dofMode == b.dofMode && eqf(a.apertureRadius, b.apertureRadius) &&
           eqf(a.focusDistance, b.focusDistance) && eqf(a.nearClip, b.nearClip) &&
           eqf(a.farClip, b.farClip) && eqf(a.exposure, b.exposure);
}

f32 u32AsFloat(u32 v) noexcept {
    f32 out = 0.0f;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

// Sessions compare versions to know whether their history still applies. A number that restarts
// at zero could match a scene destroyed earlier at the same address.
u64 nextWorldVersion() noexcept {
    static std::atomic<u64> counter{0};
    return ++counter << 32u;
}

// Objects keep moving away from where the TLAS was built: refits alone slow the rays down for good.
constexpr u32 kMaxTlasRefits = 64u;

} // namespace

Scene::Scene(rhi::Device& device) : device_(device) {
    worldVersion_ = contentVersion_ = nextWorldVersion();
    // Default material slot 0 so scenes always have a valid fallback material.
    materials_.push_back(toGpuMaterial(MaterialDesc{}));
}

Scene::~Scene() {
    clear();
    if (cameraBuf_.valid()) device_.destroyBuffer(cameraBuf_);
    if (envBuf_.valid()) device_.destroyBuffer(envBuf_);
    if (skyBuf_.valid()) device_.destroyBuffer(skyBuf_);
    if (meshesBuf_.valid()) device_.destroyBuffer(meshesBuf_);
    if (instancesBuf_.valid()) device_.destroyBuffer(instancesBuf_);
    if (materialsBuf_.valid()) device_.destroyBuffer(materialsBuf_);
    if (lightsBuf_.valid()) device_.destroyBuffer(lightsBuf_);
    if (tlas_.valid()) device_.destroyAccelerationStructure(tlas_);
}

void Scene::retireMesh(const MeshEntry& m) {
    if (m.blas.valid()) device_.retireAccelerationStructure(m.blas);
    if (m.vertexBuf.valid()) device_.retireBuffer(m.vertexBuf);
    if (m.indexBuf.valid()) device_.retireBuffer(m.indexBuf);
    if (m.triMatBuf.valid()) device_.retireBuffer(m.triMatBuf);
    bvhStats_.blasBuildBytes -= m.sizes.buildBytes;
    bvhStats_.blasResidentBytes -= m.sizes.residentBytes;
}

void Scene::clear() {
    for (const auto& m : meshes_) retireMesh(m);
    bvhStats_ = {};
    hasPrevCamera_ = resetCameraMotion_ = resetInstanceMotion_ = false;
    builtInstanceCount_ = 0;
    meshes_.clear();
    instances_.clear();
    lights_.clear();
    materials_.clear();
    neuralMaterials_.clear();
    materials_.push_back(toGpuMaterial(MaterialDesc{}));
    worldVersion_ = contentVersion_ = nextWorldVersion();
    if (tlas_.valid()) {
        device_.retireAccelerationStructure(tlas_);
        tlas_ = {};
    }
    meshesDirty_ = true;
    materialsDirty_ = true;
    instancesDirty_ = true;
    lightsDirty_ = true;
    envDirty_ = true;
    ++sceneVersion_;
}

// Cutouts and sheets decide in the shader whether a ray stops, so their triangles cannot be opaque.
static bool testsCandidates(const GpuMaterial& m) { return (m.surfaceFlags & (2u | 8u)) != 0u; }

Status Scene::uploadMesh(const MeshDesc& desc, MeshEntry& entry) {
    if (desc.vertices.empty() || desc.indices.size() < 3u || (desc.indices.size() % 3u) != 0u) {
        return Status::error(StatusCode::InvalidArgument,
                                         "MeshDesc requires non-empty vertices and 3*N indices");
    }
    if (*std::max_element(desc.indices.begin(), desc.indices.end()) >= desc.vertices.size())
        return Status::error(StatusCode::OutOfBounds, "MeshDesc index past the last vertex");
    const u32 triCount = static_cast<u32>(desc.indices.size() / 3u);
    if (!desc.triangleMaterials.empty() && desc.triangleMaterials.size() != triCount) {
        return Status::error(StatusCode::InvalidArgument,
                                         "triangleMaterials size must be 0 or triangleCount");
    }

    rhi::BufferDesc vbDesc{};
    vbDesc.size = static_cast<u64>(desc.vertices.size()) * sizeof(GpuVertex);
    vbDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                   rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::AccelerationStructureBuildInput;
    vbDesc.memory = rhi::MemoryUsage::GpuOnly;
    vbDesc.registerBindless = false;
    vbDesc.debugName = desc.debugName + ".VB";
    auto vbRes = device_.createBuffer(vbDesc);
    if (!vbRes) return vbRes.status();

    rhi::BufferDesc ibDesc{};
    ibDesc.size = static_cast<u64>(desc.indices.size()) * sizeof(u32);
    ibDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                   rhi::BufferUsage::ShaderDeviceAddress | rhi::BufferUsage::AccelerationStructureBuildInput;
    ibDesc.memory = rhi::MemoryUsage::GpuOnly;
    ibDesc.registerBindless = false;
    ibDesc.debugName = desc.debugName + ".IB";
    auto ibRes = device_.createBuffer(ibDesc);
    if (!ibRes) {
        device_.destroyBuffer(vbRes.value());
        return ibRes.status();
    }

    rhi::BufferHandle triMatBuf{};
    const u64 triMatBytes = static_cast<u64>(desc.triangleMaterials.size()) * sizeof(u32);
    if (triMatBytes != 0ull) {
        rhi::BufferDesc tmDesc{};
        tmDesc.size = triMatBytes;
        tmDesc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                       rhi::BufferUsage::ShaderDeviceAddress;
        tmDesc.memory = rhi::MemoryUsage::GpuOnly;
        tmDesc.registerBindless = false;
        tmDesc.debugName = desc.debugName + ".TriMat";
        auto tmRes = device_.createBuffer(tmDesc);
        if (!tmRes) {
            device_.destroyBuffer(vbRes.value());
            device_.destroyBuffer(ibRes.value());
            return tmRes.status();
        }
        triMatBuf = tmRes.value();
    }
    rhi::BlasGeometryInput geo{};
    geo.vertexBuffer = vbRes.value();
    geo.vertexOffset = 0ull;
    geo.vertexCount = static_cast<u32>(desc.vertices.size());
    geo.vertexStride = static_cast<u32>(sizeof(GpuVertex));
    geo.indexBuffer = ibRes.value();
    geo.indexOffset = 0ull;
    geo.triangleCount = triCount;
    geo.opaque = desc.opaque;

    rhi::BlasDesc blasDesc{};
    blasDesc.geometries.push_back(geo);
    blasDesc.preferFastTrace = true;
    blasDesc.debugName = desc.debugName + ".BLAS";
    blasDesc.uploads = {{vbRes.value(), 0ull, desc.vertices.data(), vbDesc.size},
                        {ibRes.value(), 0ull, desc.indices.data(), ibDesc.size}};
    if (triMatBuf.valid()) blasDesc.uploads.push_back({triMatBuf, 0ull, desc.triangleMaterials.data(), triMatBytes});
    // Avoid a second submit for tiny meshes, and for the ones a host replaces again and again.
    blasDesc.compact = triCount >= 2048u && !entry.animated;
    rhi::BlasBuildStats sizes{};
    auto blasRes = device_.createBlas(blasDesc, &sizes);
    if (!blasRes) {
        // The submission may still run when its wait failed: retire what it uses.
        device_.retireBuffer(vbRes.value());
        device_.retireBuffer(ibRes.value());
        if (triMatBuf.valid()) device_.retireBuffer(triMatBuf);
        return blasRes.status();
    }

    Vec3f bmin{desc.vertices[0].px, desc.vertices[0].py, desc.vertices[0].pz};
    Vec3f bmax = bmin;
    for (const auto& v : desc.vertices) {
        bmin.x = std::min(bmin.x, v.px); bmin.y = std::min(bmin.y, v.py); bmin.z = std::min(bmin.z, v.pz);
        bmax.x = std::max(bmax.x, v.px); bmax.y = std::max(bmax.y, v.py); bmax.z = std::max(bmax.z, v.pz);
    }
    const Vec3f bCenter{(bmin.x + bmax.x) * 0.5f, (bmin.y + bmax.y) * 0.5f, (bmin.z + bmax.z) * 0.5f};
    f32 maxR2 = 0.0f;
    for (const auto& v : desc.vertices) {
        const f32 dx = v.px - bCenter.x;
        const f32 dy = v.py - bCenter.y;
        const f32 dz = v.pz - bCenter.z;
        maxR2 = std::max(maxR2, dx * dx + dy * dy + dz * dz);
    }

    entry.vertexBuf = vbRes.value();
    entry.indexBuf = ibRes.value();
    entry.triMatBuf = triMatBuf;
    entry.blas = blasRes.value();
    entry.sizes = sizes;
    bvhStats_.blasBuildBytes += sizes.buildBytes;
    bvhStats_.blasResidentBytes += sizes.residentBytes;
    entry.vertexCount = static_cast<u32>(desc.vertices.size());
    entry.triangleCount = triCount;
    entry.localCenter = bCenter;
    entry.localRadius = std::sqrt(maxR2);
    entry.opaque = desc.opaque;
    entry.materials = desc.triangleMaterials;
    std::sort(entry.materials.begin(), entry.materials.end());
    entry.materials.erase(std::unique(entry.materials.begin(), entry.materials.end()), entry.materials.end());
    return Status::ok();
}

Status Scene::replaceMesh(MeshHandle handle, const MeshDesc& desc) {
    if (!handle.valid() || handle.index >= meshes_.size() ||
        meshes_[handle.index].generation != handle.generation) {
        return Status::error(StatusCode::InvalidArgument, "Invalid mesh for replacement");
    }
    auto& old = meshes_[handle.index];
    MeshEntry replacement{};
    replacement.animated = old.replaced;
    replacement.replaced = true;
    if (auto st = uploadMesh(desc, replacement); !st) return st;
    retireMesh(old);
    replacement.generation = handle.generation;
    old = replacement;
    meshesDirty_ = instancesDirty_ = true;
    ++sceneVersion_;
    return Status::ok();
}

Result<MeshHandle> Scene::addMesh(const MeshDesc& desc) {
    MeshEntry entry{};
    if (auto st = uploadMesh(desc, entry); !st) return st;
    const u32 index = static_cast<u32>(meshes_.size());
    meshes_.push_back(entry);
    meshesDirty_ = true;
    ++sceneVersion_;
    return MeshHandle{index, entry.generation};
}

Result<MaterialHandle> Scene::addMaterial(const MaterialDesc& desc) {
    const u32 index = static_cast<u32>(materials_.size());
    materials_.push_back(toGpuMaterial(desc));
    materialsDirty_ = true;
    ++sceneVersion_;
    return MaterialHandle{index, 1u};
}

Status Scene::updateMaterial(MaterialHandle handle, const MaterialDesc& desc) {
    if (!handle.valid() || handle.index >= materials_.size()) {
        return Status::error(StatusCode::OutOfBounds, "Invalid MaterialHandle");
    }
    // A host may push every material on every frame. Identical ones must not restart the image.
    const GpuMaterial next = toGpuMaterial(desc);
    if (std::memcmp(&materials_[handle.index], &next, sizeof(next)) == 0) return Status::ok();
    if (testsCandidates(materials_[handle.index]) != testsCandidates(next)) instancesDirty_ = true;
    materials_[handle.index] = next;
    materialsDirty_ = true;
    ++sceneVersion_;
    return Status::ok();
}

Result<u16> Scene::addNeuralMaterial(const NeuralMaterialDesc& desc) {
    if (desc.asset.empty() || !std::isfinite(desc.tiling) || desc.tiling <= 0.0f)
        return Result<u16>::error(StatusCode::InvalidArgument, "Neural material needs an asset and a positive tiling");
    const auto found = std::find(neuralMaterials_.begin(), neuralMaterials_.end(), desc);
    if (found != neuralMaterials_.end()) return static_cast<u16>(found - neuralMaterials_.begin() + 1);
    if (neuralMaterials_.size() >= 0xFFFFu)
        return Result<u16>::error(StatusCode::OutOfBounds, "Too many neural materials");
    neuralMaterials_.push_back(desc);
    materialsDirty_ = true;
    ++sceneVersion_;
    return static_cast<u16>(neuralMaterials_.size());
}

Result<InstanceHandle> Scene::addInstance(const InstanceDesc& desc) {
    if (!desc.mesh.valid() || desc.mesh.index >= meshes_.size()) {
        return Result<InstanceHandle>::error(StatusCode::InvalidArgument, "Invalid MeshHandle in InstanceDesc");
    }
    if (desc.material.valid() && desc.material.index >= materials_.size()) {
        return Result<InstanceHandle>::error(StatusCode::InvalidArgument, "Invalid MaterialHandle in InstanceDesc");
    }
    InstanceEntry entry{};
    entry.desc = desc;
    if (!entry.desc.material.valid()) {
        entry.desc.material = MaterialHandle{0u, 1u};
    }
    if (entry.desc.objectId == 0u) {
        entry.desc.objectId = static_cast<u32>(instances_.size() + 1u);
    }
    const u32 index = static_cast<u32>(instances_.size());
    instances_.push_back(entry);
    instancesDirty_ = true;
    ++sceneVersion_;
    return InstanceHandle{index, entry.generation};
}

Status Scene::updateInstanceTransform(InstanceHandle handle, const Mat4f& transform, Vec3d worldOffset) {
    if (!handle.valid() || handle.index >= instances_.size()) {
        return Status::error(StatusCode::OutOfBounds, "Invalid InstanceHandle");
    }
    auto& desc = instances_[handle.index].desc;
    const auto& prev = desc.worldTranslationOffset;
    if (desc.transform.m == transform.m && prev.x == worldOffset.x &&
        prev.y == worldOffset.y && prev.z == worldOffset.z) return Status::ok();
    desc.transform = transform;
    desc.worldTranslationOffset = worldOffset;
    instancesDirty_ = true;
    ++sceneVersion_;
    return Status::ok();
}

Status Scene::setInstanceVisibility(InstanceHandle handle, u8 mask) {
    if (!handle.valid() || handle.index >= instances_.size() ||
        instances_[handle.index].generation != handle.generation) {
        return Status::error(StatusCode::OutOfBounds, "Invalid InstanceHandle");
    }
    auto& visibility = instances_[handle.index].desc.visibilityMask;
    if (visibility != mask) {
        visibility = mask;
        instancesDirty_ = true;
        ++sceneVersion_;
    }
    return Status::ok();
}

Result<LightHandle> Scene::addLight(const LightDesc& desc) {
    const u32 index = static_cast<u32>(lights_.size());
    lights_.push_back(desc);
    lightsDirty_ = true;
    ++sceneVersion_;
    return LightHandle{index, 1u};
}

Status Scene::updateLight(LightHandle handle, const LightDesc& desc) {
    if (!handle.valid() || handle.index >= lights_.size()) {
        return Status::error(StatusCode::OutOfBounds, "Invalid LightHandle");
    }
    if (lights_[handle.index] == desc) return Status::ok();
    lights_[handle.index] = desc;
    lightsDirty_ = true;
    ++sceneVersion_;
    return Status::ok();
}

void Scene::clearLights() {
    lights_.clear();
    lightsDirty_ = true;
    ++sceneVersion_;
}

void Scene::setEnvironment(const EnvironmentDesc& desc) {
    envDesc_ = desc;
    envDirty_ = true;
    ++sceneVersion_;
}

void Scene::setCamera(const CameraDesc& desc) {
    if (!hasPrevCamera_ || !nearlyEqualCamera(cameraDesc_, desc)) {
        cameraDesc_ = desc;
        cameraDirty_ = true;
        ++cameraEdits_;
    }
}

Status Scene::ensureStorageBuffer(rhi::BufferHandle& handle, u64& capacityBytes, u64 requiredBytes,
                                  const char* debugName, rhi::MemoryUsage memory) {
    const u64 minBytes = std::max<u64>(requiredBytes, 64ull);
    if (handle.valid() && capacityBytes >= minBytes) {
        return Status::ok();
    }
    if (handle.valid()) {
        device_.retireBuffer(handle);
        handle = {};
        capacityBytes = 0ull;
    }
    rhi::BufferDesc desc{};
    desc.size = minBytes;
    desc.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                 rhi::BufferUsage::ShaderDeviceAddress;
    desc.memory = memory;
    desc.registerBindless = false;
    desc.debugName = debugName;
    auto res = device_.createBuffer(desc);
    if (!res) return res.status();
    handle = res.value();
    capacityBytes = minBytes;
    return Status::ok();
}

Result<GpuSceneBindings> Scene::syncToGpu(u32 renderWidth, u32 renderHeight, bool* sceneChangedOut) {
    const bool sizeChanged = (renderWidth != lastWidth_ || renderHeight != lastHeight_);
    // Compare with what was last rendered: a host may set the camera in several steps per frame.
    const bool cameraMoved = !hasPrevCamera_ || (cameraDirty_ && !nearlyEqualCamera(prevCameraDesc_, cameraDesc_));
    const bool contentChanged = meshesDirty_ || materialsDirty_ || instancesDirty_ ||
                                lightsDirty_ || envDirty_ || !tlas_.valid();
    const bool hasMotion = hasPrevCamera_ && (cameraMoved || instancesDirty_);
    const bool anyChange = cameraMoved || contentChanged;

    if (sceneChangedOut != nullptr) {
        *sceneChangedOut = anyChange;
    }

    // Keep an origin close to the camera without moving the entire BVH every frame.
    // Subtract in double precision before casting, even for large world coordinates.
    const auto& eye = cameraDesc_.position;
    const bool rebase = hasPrevCamera_ && std::max({std::abs(eye.x - tlasOrigin_.x),
        std::abs(eye.y - tlasOrigin_.y), std::abs(eye.z - tlasOrigin_.z)}) > 64.0;
    const Vec3d origin = (!hasPrevCamera_ || rebase) ? eye : tlasOrigin_;

    // 1. Camera buffer
    if (!cameraBuf_.valid()) {
        rhi::BufferDesc d{};
        d.size = sizeof(GpuCamera);
        d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                  rhi::BufferUsage::ShaderDeviceAddress;
        d.memory = rhi::MemoryUsage::CpuToGpu;
        d.registerBindless = false;
        d.debugName = "RayXel.Camera";
        auto r = device_.createBuffer(d);
        if (!r) return r.status();
        cameraBuf_ = r.value();
    }
    const CameraDesc prevCam = hasPrevCamera_ ? prevCameraDesc_ : cameraDesc_;
    if (cameraMoved || sizeChanged || resetCameraMotion_) {
        GpuCamera gpuCam = buildGpuCamera(cameraDesc_, prevCam, renderWidth, renderHeight);
        const auto relative = [](Vec3d pos, Vec3d base, f32 w) -> Vec4f {
            return {static_cast<f32>(pos.x-base.x), static_cast<f32>(pos.y-base.y),
                    static_cast<f32>(pos.z-base.z), w};
        };
        gpuCam.originAndNear = relative(eye, origin, gpuCam.originAndNear.w);
        gpuCam.prevOrigin = relative(prevCam.position, hasPrevCamera_ ? tlasOrigin_ : origin, 0.0f);
        gpuCamera_ = gpuCam;
        if (Status st = device_.uploadBuffer(cameraBuf_, &gpuCam, sizeof(gpuCam)); !st) {
            return st;
        }
    }

    // 2. Environment buffer
    if (!envBuf_.valid()) {
        rhi::BufferDesc d{};
        d.size = sizeof(GpuEnvironment);
        d.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst |
                  rhi::BufferUsage::ShaderDeviceAddress;
        d.memory = rhi::MemoryUsage::CpuToGpu; // follows the camera with a cloud layer
        d.registerBindless = false;
        d.debugName = "RayXel.Environment";
        auto r = device_.createBuffer(d);
        if (!r) return r.status();
        envBuf_ = r.value();
    }
    if (envDirty_ || (cameraMoved && envDesc_.cloudThickness>0)) {
        GpuEnvironment gpuEnv{};
        gpuEnv.zenithAndIntensity = {envDesc_.zenithColor.x, envDesc_.zenithColor.y,
                                     envDesc_.zenithColor.z, envDesc_.intensity};
        gpuEnv.horizonAndRot = {envDesc_.horizonColor.x, envDesc_.horizonColor.y,
                                envDesc_.horizonColor.z, envDesc_.rotationRad};
        gpuEnv.groundAndPad = {envDesc_.groundColor.x, envDesc_.groundColor.y,
                               envDesc_.groundColor.z, 0.0f};
        gpuEnv.hdriTexIndex = envDesc_.hdriTexIndex;
        gpuEnv.hdriSamplerIndex = envDesc_.hdriSamplerIndex;
        if (envDesc_.hdriTexIndex != kInvalidBindlessIndex) {
            const auto& tint = envDesc_.hdriLightingScale;
            gpuEnv.groundAndPad = {tint.x, tint.y, tint.z, 0.0f};
            // For a captured sky the gradient colors are unused. Store the
            // layer geometry and camera-relative capture position there.
            if (envDesc_.cloudThickness>0) {
                const auto& c=envDesc_.capturePosition;
                gpuEnv.flags=1u;
                gpuEnv.zenithAndIntensity={envDesc_.cloudBase,envDesc_.cloudThickness,
                    envDesc_.cloudShadowStrength,envDesc_.intensity};
                gpuEnv.horizonAndRot={float(c.x-eye.x),float(c.y-eye.y),float(c.z-eye.z),envDesc_.rotationRad};
            }
            if (const auto& sky = envDesc_.hdriSampling) {
                if (sky != skyUploaded_) {
                    const u64 bytes = sky->cells.size() * sizeof(GpuSkyCell);
                    skyUploaded_.reset();
                    if (Status st = ensureStorageBuffer(skyBuf_, skyBufCap_, bytes, "RayXel.Sky", rhi::MemoryUsage::GpuOnly); !st)
                        return st;
                    if (Status st = device_.uploadBuffer(skyBuf_, sky->cells.data(), bytes); !st) return st;
                    skyUploaded_ = sky;
                }
                gpuEnv.skyCells = device_.getBufferDeviceAddress(skyBuf_);
                gpuEnv.skyColumns = sky->columns;
                gpuEnv.skyRows = sky->rows;
            }
        }
        if (Status st = device_.uploadBuffer(envBuf_, &gpuEnv, sizeof(gpuEnv)); !st) {
            return st;
        }
        envDirty_ = false;
    }

    // 3. Mesh table
    if (meshesDirty_ || !meshesBuf_.valid()) {
        std::vector<GpuMesh> gpuMeshes;
        gpuMeshes.reserve(std::max<std::size_t>(meshes_.size(), 1u));
        for (const auto& m : meshes_) {
            // The shaders index the material table with these values. The materials may come after the mesh.
            if (!m.materials.empty() && m.materials.back() >= materials_.size())
                return Status::error(StatusCode::OutOfBounds, "triangleMaterials refers to a material that does not exist");
            GpuMesh gm{};
            gm.verticesAddr = device_.getBufferDeviceAddress(m.vertexBuf);
            gm.indicesAddr = device_.getBufferDeviceAddress(m.indexBuf);
            gm.triMaterialsAddr = m.triMatBuf.valid() ? device_.getBufferDeviceAddress(m.triMatBuf) : 0ull;
            gm.vertexCount = m.vertexCount;
            gm.triangleCount = m.triangleCount;
            gpuMeshes.push_back(gm);
        }
        if (gpuMeshes.empty()) gpuMeshes.push_back(GpuMesh{});
        const u64 bytes = static_cast<u64>(gpuMeshes.size()) * sizeof(GpuMesh);
        if (Status st = ensureStorageBuffer(meshesBuf_, meshesBufCap_, bytes, "RayXel.Meshes"); !st) {
            return st;
        }
        if (Status st = device_.uploadBuffer(meshesBuf_, gpuMeshes.data(), bytes); !st) {
            return st;
        }
        meshesDirty_ = false;
    }

    // 4. Material table
    if (materialsDirty_ || !materialsBuf_.valid()) {
        const u64 bytes = static_cast<u64>(materials_.size()) * sizeof(GpuMaterial);
        if (Status st = ensureStorageBuffer(materialsBuf_, materialsBufCap_, bytes, "RayXel.Materials"); !st) {
            return st;
        }
        if (Status st = device_.uploadBuffer(materialsBuf_, materials_.data(), bytes); !st) {
            return st;
        }
        unlayered_ = std::all_of(materials_.begin(), materials_.end(), [](const GpuMaterial& m) {
            return m.diffuseAndSubsurface.z == 0 && m.absorptionAndThinFilm.w == 0 &&
                   m.thinFilmParams.z == 0 && m.fuzzColorWeight.w == 0;
        });
        straightSheets_ = std::any_of(materials_.begin(), materials_.end(),
                                      [](const GpuMaterial& m) { return (m.surfaceFlags & 8u) != 0u; });
        materialsDirty_ = false;
    }

    // 5. Lights (camera-relative positions in metres)
    if (lightsDirty_) {
        directionalOnly_ = std::all_of(lights_.begin(), lights_.end(),
            [](const LightDesc& l) { return l.type == LightType::Directional; });
        areaLightCount_ = 0;
        for (u32 i = 0; i < lights_.size(); ++i) {
            const LightDesc& l = lights_[i];
            if (l.type == LightType::AreaRect || (l.type == LightType::Point && l.radius > 1e-4f)) areaLightCount_ = i + 1;
        }
    }
    const bool needLightTranslation = cameraMoved && !directionalOnly_;
    if (lightsDirty_ || needLightTranslation || !lightsBuf_.valid()) {
        std::vector<GpuLight> gpuLights;
        gpuLights.reserve(std::max<std::size_t>(lights_.size(), 1u));
        for (const auto& l : lights_) {
            GpuLight gl{};
            const Vec3f camRel{
                static_cast<f32>(l.position.x - cameraDesc_.position.x),
                static_cast<f32>(l.position.y - cameraDesc_.position.y),
                static_cast<f32>(l.position.z - cameraDesc_.position.z),
            };
            const Vec3f dir = normalize(l.direction);
            Vec3f tan = l.tangent - dir * dot(dir, l.tangent);
            if (length(tan) < 1e-5f) {
                const Vec3f fallback = (std::abs(dir.y) < 0.9f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
                tan = normalize(cross(fallback, dir));
            } else {
                tan = normalize(tan);
            }
            const Vec3f bitan = normalize(cross(dir, tan));

            gl.posAndType = {camRel.x, camRel.y, camRel.z, u32AsFloat(static_cast<u32>(l.type))};
            gl.dirAndRadius = {dir.x, dir.y, dir.z, l.radius};
            gl.colorAndIntensity = {l.color.x, l.color.y, l.color.z, l.intensity};
            gl.tangentAndWidth = {tan.x, tan.y, tan.z, l.width};
            gl.bitangentAndHeight = {bitan.x, bitan.y, bitan.z, l.height};
            gl.extra = {l.spotInnerCos, l.spotOuterCos, l.twoSided ? 1.0f : 0.0f,
                        static_cast<f32>(l.lightGroup)};
            const float r = l.attenuationRadius;
            gl.transport = {l.indirectScale, r > 0.f ? 1.f / (r * r) : 0.f,
                            l.castShadows ? 1.f : 0.f, l.visibleToCamera ? 1.f : 0.f};
            gpuLights.push_back(gl);
        }
        if (gpuLights.empty()) gpuLights.push_back(GpuLight{});
        const u64 bytes = static_cast<u64>(gpuLights.size()) * sizeof(GpuLight);
        // Small and camera-relative, so rewritten on every move. Host-visible memory spares a
        // submission that the CPU would wait for. The GPU is idle: every step waits for its frame.
        if (Status st = ensureStorageBuffer(lightsBuf_, lightsBufCap_, bytes, "RayXel.Lights",
                                            rhi::MemoryUsage::CpuToGpu); !st) {
            return st;
        }
        if (Status st = device_.uploadBuffer(lightsBuf_, gpuLights.data(), bytes); !st) {
            return st;
        }
        lightsDirty_ = false;
    }

    // 6. Geometry, including off-screen occluders, remains resident across camera moves.
    const bool updateBvh = instancesDirty_ || rebase || !tlas_.valid();
    if (updateBvh || resetInstanceMotion_ || !instancesBuf_.valid()) {
        std::vector<GpuInstance> gpuInsts;
        gpuInsts.reserve(std::max<std::size_t>(instances_.size(), 1u));

        rhi::TlasDesc tlasDesc{};
        tlasDesc.debugName = "RayXel.TLAS";
        tlasDesc.allowUpdate = true;
        if (updateBvh) tlasDesc.instances.reserve(instances_.size());

        for (u32 i = 0u; i < static_cast<u32>(instances_.size()); ++i) {
            auto& entry = instances_[i];
            Mat4f model = entry.desc.transform;
            const f64 tx = static_cast<f64>(model.m[12]) + entry.desc.worldTranslationOffset.x - origin.x;
            const f64 ty = static_cast<f64>(model.m[13]) + entry.desc.worldTranslationOffset.y - origin.y;
            const f64 tz = static_cast<f64>(model.m[14]) + entry.desc.worldTranslationOffset.z - origin.z;
            model.m[12] = static_cast<f32>(tx);
            model.m[13] = static_cast<f32>(ty);
            model.m[14] = static_cast<f32>(tz);

            GpuInstance gi{};
            gi.modelMatrix = model;
            gi.invModelMatrix = invertMat4(model);
            gi.prevModelMatrix = entry.hasPrevModel ? entry.prevModel : model;
            gi.meshIndex = entry.desc.mesh.index;
            gi.materialIndex = entry.desc.material.index;
            gi.objectId = entry.desc.objectId;
            gi.flags = static_cast<u32>(entry.desc.visibilityMask);
            gpuInsts.push_back(gi);

            if (!updateBvh) continue;

            rhi::TlasInstanceDesc ti{};
            // Column-major Mat4f -> 3x4 row-major Vulkan matrix
            ti.transformRowMajor = {
                model.m[0], model.m[4], model.m[8],  model.m[12],
                model.m[1], model.m[5], model.m[9],  model.m[13],
                model.m[2], model.m[6], model.m[10], model.m[14],
            };
            ti.instanceCustomIndex = i;
            ti.mask = entry.desc.visibilityMask;
            const bool opaque = meshes_[entry.desc.mesh.index].opaque;
            ti.forceNoOpaque = opaque && anyMaterial(entry.desc, testsCandidates);
            ti.forceOpaque = entry.desc.forceOpaque && opaque;
            ti.blas = meshes_[entry.desc.mesh.index].blas;
            tlasDesc.instances.push_back(ti);
        }

        if (gpuInsts.empty()) gpuInsts.push_back(GpuInstance{});
        const u64 bytes = static_cast<u64>(gpuInsts.size()) * sizeof(GpuInstance);
        if (Status st = ensureStorageBuffer(instancesBuf_, instancesBufCap_, bytes, "RayXel.Instances"); !st) {
            return st;
        }
        if (Status st = device_.uploadBuffer(instancesBuf_, gpuInsts.data(), bytes); !st) {
            return st;
        }

        if (updateBvh) {
            if (tlas_.valid() && builtInstanceCount_ == instances_.size() && !instances_.empty() &&
                refitsSinceBuild_ < kMaxTlasRefits) {
                if (Status st = device_.refitTlas(tlas_, tlasDesc); !st) return st;
                ++bvhStats_.refits;
                ++refitsSinceBuild_;
            } else {
                auto tlasRes = device_.createTlas(tlasDesc);
                if (!tlasRes) return tlasRes.status();
                if (tlas_.valid()) device_.retireAccelerationStructure(tlas_);
                tlas_ = tlasRes.value();
                builtInstanceCount_ = static_cast<u32>(instances_.size());
                refitsSinceBuild_ = 0;
                ++bvhStats_.builds;
            }
            for (std::size_t i = 0; i < instances_.size(); ++i) {
                instances_[i].prevModel = gpuInsts[i].modelMatrix;
                instances_[i].hasPrevModel = true;
            }
        }
        instancesDirty_ = false;
    }
    if (!updateBvh) ++bvhStats_.reuses;
    if (rebase) ++bvhStats_.rebases;
    // Once motion stops, publish one final zero-velocity history without a refit.
    resetInstanceMotion_ = updateBvh && hasPrevCamera_;
    resetCameraMotion_ = cameraMoved && hasPrevCamera_;
    tlasOrigin_ = origin;
    prevCameraDesc_ = cameraDesc_;
    hasPrevCamera_ = true;
    cameraDirty_ = false;
    lastWidth_ = renderWidth;
    lastHeight_ = renderHeight;

    GpuSceneBindings bindings{};
    bindings.cameraAddr = device_.getBufferDeviceAddress(cameraBuf_);
    bindings.meshesAddr = device_.getBufferDeviceAddress(meshesBuf_);
    bindings.instancesAddr = device_.getBufferDeviceAddress(instancesBuf_);
    bindings.materialsAddr = device_.getBufferDeviceAddress(materialsBuf_);
    bindings.lightsAddr = device_.getBufferDeviceAddress(lightsBuf_);
    bindings.envAddr = device_.getBufferDeviceAddress(envBuf_);
    bindings.meshCount = static_cast<u32>(meshes_.size());
    bindings.instanceCount = static_cast<u32>(instances_.size());
    bindings.materialCount = static_cast<u32>(materials_.size());
    bindings.lightCount = static_cast<u32>(lights_.size());
    bindings.areaLightCount = areaLightCount_;
    bindings.straightSheets = straightSheets_;
    bindings.tlasBindlessIndex = device_.getAccelerationStructureBindlessIndex(tlas_);
    if (contentChanged) ++contentVersion_;
    if (cameraMoved) ++cameraSyncs_;
    bindings.sceneVersion = sceneVersion_ + cameraSyncs_;
    bindings.contentVersion = contentVersion_;
    bindings.worldVersion = worldVersion_;
    bindings.camera = gpuCamera_;
    bindings.hasMotion = hasMotion;
    bindings.simpleDirectional = directionalOnly_ && unlayered_;
    return bindings;
}

std::vector<Vec4f> Scene::collectSpecularCasterSpheresCamRel(u32 maxCount) const {
    std::vector<Vec4f> out;
    out.reserve(std::min<std::size_t>(instances_.size(), maxCount));
    const Vec3d& camPos = cameraDesc_.position;

    for (const auto& inst : instances_) {
        if (out.size() >= maxCount) break;
        if (!inst.desc.mesh.valid() || inst.desc.mesh.index >= meshes_.size()) continue;
        const bool isSpecularCaster = anyMaterial(inst.desc, [](const GpuMaterial& mat) {
            if (mat.surfaceFlags & 8u) return false; // light crosses sheets without bending
            const f32 metallic = mat.baseParams.x;
            const f32 roughness = mat.baseParams.y;
            const f32 transW = mat.diffuseAndSubsurface.y;
            return transW > 0.3f || (metallic > 0.8f && roughness < 0.06f);
        });
        if (!isSpecularCaster) continue;

        const MeshEntry& mesh = meshes_[inst.desc.mesh.index];
        const Mat4f& m = inst.desc.transform;
        const Vec3f& c = mesh.localCenter;
        const f64 wx = static_cast<f64>(m.m[0] * c.x + m.m[4] * c.y + m.m[8] * c.z + m.m[12]) +
                       inst.desc.worldTranslationOffset.x;
        const f64 wy = static_cast<f64>(m.m[1] * c.x + m.m[5] * c.y + m.m[9] * c.z + m.m[13]) +
                       inst.desc.worldTranslationOffset.y;
        const f64 wz = static_cast<f64>(m.m[2] * c.x + m.m[6] * c.y + m.m[10] * c.z + m.m[14]) +
                       inst.desc.worldTranslationOffset.z;

        const f32 sx = std::sqrt(m.m[0] * m.m[0] + m.m[1] * m.m[1] + m.m[2] * m.m[2]);
        const f32 sy = std::sqrt(m.m[4] * m.m[4] + m.m[5] * m.m[5] + m.m[6] * m.m[6]);
        const f32 sz = std::sqrt(m.m[8] * m.m[8] + m.m[9] * m.m[9] + m.m[10] * m.m[10]);
        const f32 maxScale = std::max({sx, sy, sz, 1e-4f});

        out.push_back(Vec4f{
            static_cast<f32>(wx - camPos.x),
            static_cast<f32>(wy - camPos.y),
            static_cast<f32>(wz - camPos.z),
            std::max(mesh.localRadius * maxScale, 0.01f),
        });
    }
    return out;
}

} // namespace rayxel::scene
