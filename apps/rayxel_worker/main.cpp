// RayXel's isolated GPU host. Each editor owns one mapping per active view.
// A snapshot initializes the scene. The host can reuse the pixel buffer for
// incremental RXD3 edits while the worker is idle.
#include "rayxel/RayXel.hpp"
#include "../RxsScene.h"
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
using rayxel::app::rxs::check;
using rayxel::app::rxs::require;
using rayxel::app::rxs::take;
using rayxel::app::rxs::Textures;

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
    // Editor display choice is independent of the scene-linear EXR.
    if (c.flags&128u) settings.toneMap=ToneMapOperator::Filmic;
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
    // Shared by the workers next to this executable. Without it, every opened view compiles all pipelines.
    try {
        wchar_t exe[32768]{};
        if (GetModuleFileNameW(nullptr,exe,u32(std::size(exe)))<std::size(exe))
            dd.pipelineCachePath=fs::path(exe).replace_filename("rayxel_worker.vkcache").string();
    } catch (const std::exception&) {} // a path outside the ANSI code page: no cache
    dd.hostDeviceRequest=req.callback();
    auto device=take(rhi::createVulkanDevice(dd));
    Textures textures{*device};
    Scene scene(*device);
    rayxel::app::rxs::LiveScene live;
    auto bounds=rayxel::app::rxs::load(scene,textures,job/"scene.rxs",nullptr,&live);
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
    // Sleep(2) lasts up to 15 ms at the default timer rate. This timer keeps its promise.
    struct Timer { HANDLE h; ~Timer() { if (h) CloseHandle(h); } } timer{
        CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,TIMER_ALL_ACCESS)};
    auto idle=[&] {
        LARGE_INTEGER due{}; due.QuadPart=-5000; // 0.5 ms
        if (timer.h && SetWaitableTimer(timer.h,&due,0,nullptr,nullptr,FALSE)) WaitForSingleObject(timer.h,10);
        else Sleep(1);
    };
    // Follow edits which leave the volume the networks were set up for.
    auto grow=[&](const rayxel::app::rxs::Bounds& edit) {
        if (!hub.isInitialized() || edit.lo.x>edit.hi.x) return;
        const auto inside=[&](Vec3f v) { return v.x>=bounds.lo.x && v.y>=bounds.lo.y && v.z>=bounds.lo.z &&
                                                v.x<=bounds.hi.x && v.y<=bounds.hi.y && v.z<=bounds.hi.z; };
        if (inside(edit.lo) && inside(edit.hi)) return;
        bounds.add(edit.lo); bounds.add(edit.hi);
        // The networks start again: leave some room, so that dragging an object does not do it every frame.
        const Vec3f margin=(bounds.hi-bounds.lo)*.25f;
        bounds.lo=bounds.lo-margin; bounds.hi=bounds.hi+margin;
        check(hub.setSceneBounds(bounds.lo,bounds.hi));
    };
    auto* out=reinterpret_cast<unsigned char*>(&c)+sizeof(c);
    while (!InterlockedCompareExchange(&c.stop,0,0) && WaitForSingleObject(parent,0)==WAIT_TIMEOUT) {
        if (InterlockedCompareExchange(&c.state,0,0)!=1) { idle(); continue; }
        if (c.save==1) {
            // A full disk or a locked file must not cost the converged image: the editor reads save==2 and the message.
            const auto saved=session.saveMultiLayerExr(job/"RayXel.exr");
            if (!saved) std::snprintf(c.message,sizeof(c.message),"%s",saved.message.c_str());
            c.save=saved ? 0u : 2u;
        } else {
            auto start=steady_clock::now();
            // The editor relinquishes the pixel buffer before it publishes state 1.
            const bool updated=(c.flags&64u) && c.reserved;
            if (updated) {
                if (c.reserved==0xffffffffu) {
                    const auto path=job/"update.rxd";
                    rayxel::app::rxs::Reader update(path,0x33445852u);
                    grow(rayxel::app::rxs::records(scene,textures,update,live,nullptr,true));
                } else {
                    MEMORY_BASIC_INFORMATION region{};
                    require(VirtualQuery(&c,&region,sizeof(region)) && region.BaseAddress==&c &&
                            c.reserved<=64u*1024*1024 && sizeof(c)+c.reserved<=region.RegionSize,
                            "Invalid scene update size");
                    rayxel::app::rxs::Reader update(std::span<const u8>(out,c.reserved));
                    grow(rayxel::app::rxs::records(scene,textures,update,live,nullptr,true));
                }
                c.reserved=0;
            }
            auto* p=c.camera;
            require(c.dof<=4 && (!c.dof || (c.aperture>0 && std::isfinite(c.aperture) &&
                    c.focus>=.01f && std::isfinite(c.focus))),"Invalid depth of field settings");
            const bool ptLens=c.dof==4;
            const u32 lensSpp=std::max(1u,c.dofOptions&7u);
            require(!ptLens || (!mode && (lensSpp==1 || lensSpp==2 || lensSpp==4)),
                    "CyNDOF PT requires Wavefront and 1, 2 or 4 samples per frame");
            settings.dofStrict=c.dof>=3;
            settings.dofTemporal=!(c.dofOptions&8u);
            // An edit restarts the accumulation by itself, and CyNDL Game keeps its history across it.
            settings.resetAccumulation=lastOptics!=c.dofOptions;
            if (updated || !std::equal(previous.begin(),previous.end(),p) || lastMode!=c.dof || lastOptics!=c.dofOptions ||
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
            // An exposure-only refresh at convergence still needs the final OIDN pass.
            c.frame=std::min(c.target,c.frame+(ptLens ? 1u : count));
            std::snprintf(c.message,sizeof(c.message),"%s%s%s",device->capabilities().deviceName.c_str(),
                          c.dof>=3?" / ":"",session.stats().dofStatus.c_str());
            if (!ptLens && mode==0 && (c.flags&1u) && c.frame==c.target)
                if (const auto st=session.denoiseOidn(false); !st) // the raw image stays valid
                    std::snprintf(c.message,sizeof(c.message),"%s / OIDN: %s",device->capabilities().deviceName.c_str(),st.message.c_str());
            c.samples=session.stats().accumulatedSamples;
            c.ms=duration<float,std::milli>(steady_clock::now()-start).count();
            c.totalMs+=c.ms;
            // Straight into the memory shared with the editor.
            if (c.linear) check(session.readAovRgba32f(AovType::Combined,std::span(reinterpret_cast<float*>(out),bytes/sizeof(float))));
            else check(session.readDisplayRgba8(std::span(out,bytes)));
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
