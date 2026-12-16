// RayXel's isolated GPU host. Each editor owns one mapping per active view.
// Scene geometry crosses the process boundary once. Only the camera and
// completed pixels travel through shared memory during interactive rendering.
#include "rayxel/RayXel.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace {
using namespace rayxel;
using namespace rayxel::scene;
using namespace rayxel::render;
using namespace std::chrono;
namespace fs = std::filesystem;
struct Control {
    volatile LONG state, stop; // host writes 1, worker publishes 2 (frame) or -1 (error)
    u32 width, height, mode, target, bounces, flags;
    u32 linear, points, scale, spp, parent, frame, samples, save;
    float camera[11]; // position, forward, up, vertical FOV, exposure
    float ms, totalMs;
    u32 model, steps, reserved;
    char message[368];
    u32 dof;
    float aperture, focus;
    u32 dofOptions; // low 3 bits: PT spp, bit 3 disables temporal reconstruction
};
static_assert(sizeof(Control) == 512 && offsetof(Control, camera) == 64 && offsetof(Control, dof) == 496);
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(const Status& s) { if (!s) throw std::runtime_error(s.message); }
template<class T> T take(Result<T> r) {
    if (!r) throw std::runtime_error(r.status().message);
    return r.takeValue();
}

struct Reader {
    std::ifstream in;
    explicit Reader(const fs::path& path) : in(path, std::ios::binary) {
        require(in.good() && get<u32>() == 0x32445852u, "Invalid RayXel scene version");
    }
    void bytes(void* ptr, size_t count) {
        require(bool(in.read(static_cast<char*>(ptr), static_cast<std::streamsize>(count))), "Incomplete scene");
    }
    template<class T> T get() { T v{}; bytes(&v,sizeof(v)); return v; }
    float scalar() {
        auto x = get<float>();
        require(std::isfinite(x), "Non-finite scene value");
        return x;
    }
    Vec3f vec() { return {scalar(), scalar(), scalar()}; }
    Vec3d pos() { return {scalar(), scalar(), scalar()}; }
};
struct Bounds {
    Vec3f lo{1e30f,1e30f,1e30f}, hi{-1e30f,-1e30f,-1e30f};
    void add(Vec3f v) {
        lo = {std::min(lo.x,v.x),std::min(lo.y,v.y),std::min(lo.z,v.z)};
        hi = {std::max(hi.x,v.x),std::max(hi.y,v.y),std::max(hi.z,v.z)};
    }
    void include(const Bounds& b, const Mat4f& m) {
        for (u32 i=0; i<8; ++i) {
            Vec3f v{i&1 ? b.hi.x:b.lo.x,i&2 ? b.hi.y:b.lo.y,i&4 ? b.hi.z:b.lo.z};
            const auto& a = m.m;
            add({v.x*a[0]+v.y*a[4]+v.z*a[8]+a[12], v.x*a[1]+v.y*a[5]+v.z*a[9]+a[13],
                 v.x*a[2]+v.y*a[6]+v.z*a[10]+a[14]});
        }
    }
};

struct Textures {
    rhi::Device& device;
    rhi::SamplerHandle sampler{};
    std::vector<rhi::TextureHandle> maps;
    ~Textures() {
        for (auto handle : maps) device.destroyTexture(handle);
        if (sampler.valid()) device.destroySampler(sampler);
    }
    void add(Reader& reader) {
        const auto w=reader.get<u32>(), h=reader.get<u32>(), srgb=reader.get<u32>();
        require(w && h && w<=8192 && h<=8192, "Invalid texture dimensions");
        std::vector<u8> rgba(size_t(w)*h*4);
        reader.bytes(rgba.data(),rgba.size());
        if (!sampler.valid()) {
            rhi::SamplerDesc desc{};
            desc.addressU=desc.addressV=rhi::SamplerAddressMode::Repeat;
            sampler=take(device.createSampler(desc));
        }
        rhi::TextureDesc texture{};
        texture.extent={w,h,1};
        texture.format=srgb ? rhi::Format::RGBA8_SRGB : rhi::Format::RGBA8_UNORM;
        texture.usage=rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
        maps.push_back(take(device.createTexture(texture)));
        rhi::TextureMipUpload mip{};
        mip.data=rgba;
        check(device.uploadTextureMips(maps.back(),{&mip,1}));
    }
    void bind(MaterialDesc& m, u32 index) {
        if (index==0xffffffffu) return;
        require(index<maps.size(),"Unknown image reference");
        m.samplerIndex=device.getSamplerBindlessIndex(sampler);
        m.albedoTexIndex=take(device.textureInfo(maps[index])).bindlessSampledIndex;
    }
};

Bounds load(Scene& scene, Textures& textures, const fs::path& path) {
    Reader r(path);
    std::vector<std::pair<MeshHandle, Bounds>> meshes;
    Bounds world;
    u32 instances = 0;
    while (auto op = r.get<u32>()) {
        if (op == 1) {
            auto nv = r.get<u32>(), ni = r.get<u32>();
            require(nv >= 3 && nv <= 32000000 && ni && ni <= 96000000 && ni%3 == 0, "Invalid mesh size");
            MeshDesc mesh;
            Bounds local;
            mesh.vertices.resize(nv);
            // Chunks keep peak memory bounded on scanned or subdivided assets.
            std::array<float, 8*1024> chunk;
            for (u32 at=0; at<nv;) {
                u32 batch = std::min(nv-at,1024u);
                r.bytes(chunk.data(),batch*32u);
                for (u32 j=0; j<batch; ++j) {
                    const float* p = &chunk[8*j];
                    for (int k=0;k<8;++k) require(std::isfinite(p[k]),"Invalid mesh coordinates");
                    auto& v=mesh.vertices[at++];
                    v.px=p[0]; v.py=p[1]; v.pz=p[2]; v.nx=p[3]; v.ny=p[4]; v.nz=p[5]; v.u=p[6]; v.v=p[7];
                    local.add({v.px,v.py,v.pz});
                }
            }
            mesh.indices.resize(ni);
            r.bytes(mesh.indices.data(),ni*sizeof(u32));
            for (u32 i:mesh.indices) require(i<nv,"Mesh index out of bounds");
            meshes.emplace_back(take(scene.addMesh(mesh)),local);
        } else if (op == 2) {
            InstanceDesc obj;
            auto id = r.get<u32>();
            require(id<meshes.size(),"Unknown mesh");
            obj.mesh=meshes[id].first;
            obj.objectId=r.get<u32>();
            for (auto& f:obj.transform.m) f=r.scalar();
            world.include(meshes[id].second,obj.transform);
            MaterialDesc m;
            m.baseColor=r.vec(); m.metallic=r.scalar(); m.roughness=r.scalar();
            m.ior=r.scalar(); m.transmissionWeight=r.scalar(); m.coatWeight=r.scalar();
            m.emissionColor=r.vec(); m.emissionStrength=1; m.coatRoughness=r.scalar();
            textures.bind(m,r.get<u32>());
            obj.material=take(scene.addMaterial(m));
            take(scene.addInstance(obj));
            ++instances;
        } else if (op == 3) {
            LightDesc l;
            auto type=r.get<u32>();
            require(type<=3,"Invalid light type");
            l.type=static_cast<LightType>(type);
            l.position=r.pos(); l.direction=r.vec(); l.tangent=r.vec(); l.color=r.vec();
            l.intensity=r.scalar(); l.radius=r.scalar(); l.width=r.scalar(); l.height=r.scalar();
            l.spotInnerCos=r.scalar(); l.spotOuterCos=r.scalar();
            take(scene.addLight(l));
        } else if (op == 4) {
            EnvironmentDesc e;
            e.zenithColor=e.horizonColor=e.groundColor=r.vec();
            scene.setEnvironment(e);
        } else if (op == 5) {
            textures.add(r);
        } else throw std::runtime_error("Unknown RayXel scene record");
    }
    require(instances>0,"No visible triangle meshes in the scene");
    world.lo=world.lo-Vec3f{.01f,.01f,.01f};
    world.hi=world.hi+Vec3f{.01f,.01f,.01f};
    return world;
}

void runWorker(Control& c, HANDLE parent, const fs::path& job) {
    const auto w=c.width,h=c.height;
    const auto bytes=size_t(w)*h*4*(c.linear ? sizeof(float):1);
    MEMORY_BASIC_INFORMATION region{};
    require(w && h && w<=16384 && h<=16384 && size_t(w)*h<=65535ull*128ull &&
            VirtualQuery(&c,&region,sizeof(region)) && region.RegionSize>=bytes+sizeof(c), "Invalid render extent or mapping");
    require(c.mode<=6 && c.target>0 && c.target<=100000 && c.bounces>0 && c.bounces<=32, "Invalid render mode");
    const auto mode=c.mode;
    auto preset=take(RenderMode::preset(mode==0?"progressive":mode==1?"realtime":mode==2?"realtime-pt":"cyndl"));
    auto& settings=preset.settings;
    settings.width=w; settings.height=h; settings.maxBounces=c.bounces;
    settings.neural.enable3dgne=(c.flags&4u)!=0;
    if (mode>=3) {
        settings.ndl.profile=mode-3;
        settings.ndl.temporal=(c.flags&2u)!=0;
        settings.ndl.grid=(c.flags&8u)!=0;
        settings.ndl.points=c.points; settings.ndl.spp=c.spp; settings.ndlScale=c.scale;
        settings.ndl.steps=c.steps; settings.ndl.model=static_cast<neural::NdlModel>(c.model);
    } else if (mode) {
        settings.neural.nkpUpscale=!(c.flags&16u);
        settings.neural.nkpFast=(c.flags&32u)!=0;
    }
    check(preset.validate());
    neural::NeuralDeviceRequest req;
    rhi::DeviceDesc dd{};
    dd.applicationName="RayXel DCC";
    dd.headless=true;
    dd.enableValidation=GetEnvironmentVariableW(L"RAYXEL_DCC_VALIDATE",nullptr,0)>0;
    dd.pipelineCachePath.clear();
    dd.hostDeviceRequest=req.callback();
    auto device=take(rhi::createVulkanDevice(dd));
    Textures textures{*device,{},{}};
    Scene scene(*device);
    const auto bounds=load(scene,textures,job/"scene.rxs");
    neural::NeuralHub hub;
    if (mode || settings.neural.enable3dgne) {
        require(req.usable(),"CyNNL unavailable on the active Vulkan GPU");
        check(hub.initialize(*device,req,bounds.lo,bounds.hi));
    }
    RenderSession session(*device);
    check(session.initialize("shaders"));
    if (hub.isInitialized()) session.setNeuralHub(&hub);
    std::snprintf(c.message,sizeof(c.message),"%s",device->capabilities().deviceName.c_str());
    std::array<float,10> previous{};
    u32 lastMode=0, lastOptics=0;
    float lastAperture=0, lastFocus=0;
    std::vector<u8> rgba;
    std::vector<float> hdr;
    auto* out=reinterpret_cast<unsigned char*>(&c)+sizeof(c);
    while (!InterlockedCompareExchange(&c.stop,0,0) && WaitForSingleObject(parent,0)==WAIT_TIMEOUT) {
        if (InterlockedCompareExchange(&c.state,0,0)!=1) { Sleep(2); continue; }
        if (c.save) {
            check(session.saveMultiLayerExr((job/"RayXel.exr").string()));
            c.save=0;
        } else {
            auto start=steady_clock::now();
            auto* p=c.camera;
            require(c.dof<=4 && (!c.dof || (c.aperture>0 && std::isfinite(c.aperture) &&
                    c.focus>=.01f && std::isfinite(c.focus))),"Invalid depth of field settings");
            const bool ptLens=c.dof==4;
            const u32 lensSpp=std::max(1u,c.dofOptions&7u);
            require(!ptLens || (!mode && (lensSpp==1 || lensSpp==2 || lensSpp==4)),
                    "CyNDOF PT requires Wavefront and 1, 2 or 4 samples per frame");
            settings.dofStrict=c.dof>=3;
            settings.dofTemporal=!(c.dofOptions&8u);
            settings.resetAccumulation=lastOptics!=c.dofOptions;
            if (!std::equal(previous.begin(),previous.end(),p) || lastMode!=c.dof || lastOptics!=c.dofOptions ||
                lastAperture!=c.aperture || lastFocus!=c.focus) {
                lastMode=c.dof; lastOptics=c.dofOptions; lastAperture=c.aperture; lastFocus=c.focus;
                std::copy_n(p,10,previous.begin());
                c.frame=0; c.totalMs=0;
            }
            CameraDesc cam;
            cam.position={p[0],p[1],p[2]};
            cam.target={double(p[0])+p[3],double(p[1])+p[4],double(p[2])+p[5]};
            cam.up={p[6],p[7],p[8]}; cam.verticalFovDeg=p[9];
            cam.dofMode=static_cast<DofMode>(c.dof);
            cam.apertureRadius=c.dof ? c.aperture : 0;
            cam.focusDistance=c.dof ? c.focus : 3.f;
            settings.exposure=p[10];
            scene.setCamera(cam);
            const u32 count=mode?1u:std::min(4u,c.target-std::min(c.frame,c.target-1u));
            // PT reconstruction consumes a fresh lens batch on each frame.
            settings.samplesPerStep=ptLens ? lensSpp : count;
            check(session.renderStep(scene,settings));
            c.frame+=ptLens ? 1u : count;
            std::snprintf(c.message,sizeof(c.message),"%s%s%s",device->capabilities().deviceName.c_str(),
                          c.dof>=3?" / ":"",session.stats().dofStatus.c_str());
            if (!ptLens && mode==0 && (c.flags&1u) && c.frame==c.target) check(session.denoiseOidn(false));
            c.samples=session.stats().accumulatedSamples;
            c.ms=duration<float,std::milli>(steady_clock::now()-start).count();
            c.totalMs+=c.ms;
            if (c.linear) {
                check(session.readAovRgba32f(AovType::Combined,hdr));
                require(hdr.size()==size_t(w)*h*4,"Unexpected HDR dimensions");
                std::memcpy(out,hdr.data(),bytes);
            } else {
                check(session.readDisplayRgba8(rgba));
                require(rgba.size()==bytes,"Unexpected display dimensions");
                std::memcpy(out,rgba.data(),bytes);
            }
            require(device->validationErrorCount()==0,"Vulkan validation failed");
        }
        InterlockedExchange(&c.state,2);
    }
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc!=3) return 2;
    HANDLE map=OpenFileMappingW(FILE_MAP_ALL_ACCESS,FALSE,argv[1]);
    if (!map) return 3;
    auto* c=static_cast<Control*>(MapViewOfFile(map,FILE_MAP_ALL_ACCESS,0,0,0));
    if (!c) { CloseHandle(map); return 4; }
    HANDLE parent=OpenProcess(SYNCHRONIZE,FALSE,c->parent);
    int rc=0;
    try {
        require(parent!=nullptr,"Editor process not found");
        runWorker(*c,parent,argv[2]);
    } catch (const std::exception& e) {
        std::snprintf(c->message,sizeof(c->message),"%s",e.what());
        InterlockedExchange(&c->state,-1);
        rc=1;
    }
    if (parent) CloseHandle(parent);
    UnmapViewOfFile(c);
    CloseHandle(map);
    return rc;
}
