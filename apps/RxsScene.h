#pragma once
// Shared RXS2 streaming reader for the editor worker and the interactive sandbox.
#include "rayxel/RayXel.hpp"
#include "RxsGeometry.h"
#include <array>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace rayxel::app::rxs {
inline void check(const Status& s) { if (!s) throw std::runtime_error(s.message); }
template<class T> T take(Result<T> r) {
    if (!r) throw std::runtime_error(r.status().message);
    return r.takeValue();
}

struct Textures {
    rhi::Device& device;
    rhi::SamplerHandle sampler{};
    rhi::SamplerHandle skySampler{};
    rhi::TextureHandle sky{};
    u32 skyWidth=0;
    std::vector<rhi::TextureHandle> maps;
    std::unordered_set<u32> tiles;
    explicit Textures(rhi::Device& dev) : device(dev) {}
    Textures(const Textures&) = delete;
    Textures& operator=(const Textures&) = delete;
    ~Textures() {
        for (auto handle : maps) device.destroyTexture(handle);
        if (sampler.valid()) device.destroySampler(sampler);
        if (sky.valid()) device.destroyTexture(sky);
        if (skySampler.valid()) device.destroySampler(skySampler);
    }
    // RXS2 record 9 is a linear lat-long environment. It has its own sampler
    // and does not change the indices of material maps in the stream. Records 22 and 25
    // add an Unreal sky to it, record 26 the strength and rotation of a Blender World.
    EnvironmentDesc readSky(Reader& reader) {
        const auto w=reader.get<u32>(), h=reader.get<u32>();
        require(w && h && w<=4096 && h<=2048 && w==2*h, "Invalid sky map");
        std::vector<u8> rgba16(size_t(w)*h*8);
        reader.bytes(rgba16.data(),rgba16.size());
        rhi::SamplerDesc desc{};
        desc.addressU=rhi::SamplerAddressMode::Repeat;
        desc.addressV=rhi::SamplerAddressMode::ClampToEdge;
        if (!skySampler.valid()) skySampler=take(device.createSampler(desc));
        if (sky.valid() && skyWidth!=w) { device.destroyTexture(sky); sky={}; }
        skyWidth=w;
        rhi::TextureDesc texture{};
        texture.extent={w,h,1};
        texture.format=rhi::Format::RGBA16_FLOAT;
        texture.usage=rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
        if (!sky.valid()) sky=take(device.createTexture(texture));
        rhi::TextureMipUpload mip{};
        mip.data=rgba16;
        check(device.uploadTextureMips(sky,{&mip,1}));
        EnvironmentDesc env;
        env.hdriTexIndex=take(device.textureInfo(sky)).bindlessSampledIndex;
        env.hdriSamplerIndex=device.getSamplerBindlessIndex(skySampler);
        env.hdriSampling=makeSkySampling(rgba16,w,h);
        return env;
    }
    void add(Reader& reader,bool tile=false) {
        const auto w=reader.get<u32>(), h=reader.get<u32>(), srgb=reader.get<u32>();
        require(w && h && w<=8192 && h<=8192, "Invalid texture dimensions");
        std::vector<u8> rgba(size_t(w)*h*4);
        reader.bytes(rgba.data(),rgba.size());
        addPixels(w,h,srgb,rgba,tile);
    }
    void addPixels(u32 w,u32 h,u32 srgb,const std::vector<u8>& rgba,bool tile=false,bool hdr=false) {
        if (!sampler.valid()) {
            rhi::SamplerDesc desc{};
            desc.addressU=desc.addressV=rhi::SamplerAddressMode::Repeat;
            sampler=take(device.createSampler(desc));
        }
        rhi::TextureDesc texture{};
        texture.extent={w,h,1};
        texture.format=hdr ? rhi::Format::RGBA16_FLOAT : srgb ? rhi::Format::RGBA8_SRGB : rhi::Format::RGBA8_UNORM;
        texture.usage=rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
        // Op 23 carries a repeating, square landscape tile. Generate its mip
        // chain once here so scene sync still transfers just the original.
        require(!tile || (w==h && (w&(w-1))==0), "Expected power-of-two terrain tile");
        if (tile) for (u32 size=w;size>1;size/=2) ++texture.mipLevels;
        maps.push_back(take(device.createTexture(texture)));
        if (tile) tiles.insert(static_cast<u32>(maps.size()-1));
        std::vector<rhi::TextureMipUpload> levels(texture.mipLevels);
        std::vector<std::vector<u8>> data(texture.mipLevels-1);
        levels[0].data=rgba;
        std::array<float,256> decoded[2]; // plain and sRGB bytes
        for (u32 i=0;i<256;++i) {
            const float v=i/255.f;
            decoded[0][i]=v;
            decoded[1][i]=v<=.04045f ? v/12.92f : std::pow((v+.055f)/1.055f,2.4f);
        }
        for (u32 level=1;level<texture.mipLevels;++level) {
            const u32 n=w>>level;
            const auto src=levels[level-1].data;
            auto& dst=data[level-1];
            dst.resize(size_t(n)*n*4);
            for (u32 y=0;y<n;++y) for (u32 x=0;x<n;++x) for(u32 c=0;c<4;++c) {
                const bool color=srgb && c<3;
                float sum=0;
                for (u32 dy=0;dy<2;++dy) for(u32 dx=0;dx<2;++dx)
                    sum+=decoded[color][src[((2*y+dy)*2*n+2*x+dx)*4+c]];
                float v=sum*.25f;
                if (color) v=v<=.0031308f ? 12.92f*v : 1.055f*std::pow(v,1.f/2.4f)-.055f;
                dst[(y*n+x)*4+c]=static_cast<u8>(v*255.f+.5f);
            }
            levels[level].mipLevel=level;
            levels[level].data=dst;
        }
        check(device.uploadTextureMips(maps.back(),levels));
    }
    u32 textureIndex(MaterialDesc& m, u32 index) {
        if (index==0xffffffffu) return index;
        require(index<maps.size(),"Unknown image reference");
        if (tiles.contains(index)) m.filteredTile=true;
        m.samplerIndex=device.getSamplerBindlessIndex(sampler);
        return take(device.textureInfo(maps[index])).bindlessSampledIndex;
    }
};

// Optional LODs are separate from regular RXS assets. Each shared mesh
// follows its closest placement, so distant shadow casters never disappear.
struct GeometryStream {
    struct Placement { Vec3f center; float radius; };
    struct Page {
        MeshHandle mesh{};
        u64 original = 0, reduced = 0;
        std::vector<Placement> placements;
        bool detailed = false;
    };
    Reader source, lod;
    u64 nextMesh;
    std::vector<Page> pages;
    u32 switches = 0;

    explicit GeometryStream(const fs::path& path) : source(path), lod(lodFile(path), kLodMagic) {
        require(lod.get<u64>() == fs::file_size(path) &&
                lod.get<i64>() == fs::last_write_time(path).time_since_epoch().count(),
                "Outdated LOD file. Run rayxel_lod again.");
        nextMesh = lod.get<u64>();
    }

    MeshDesc initial(Reader& file, bool opaque, Bounds& bounds) {
        auto& page = pages.emplace_back();
        const auto offset = static_cast<u64>(file.in.tellg());
        if (!nextMesh || offset != nextMesh) return readMesh(file, opaque, bounds);
        require(opaque, "LOD references an alpha mesh");
        page.original = offset;
        skipMesh(file);
        bounds.lo = lod.vec();
        bounds.hi = lod.vec();
        page.reduced = static_cast<u64>(lod.in.tellg());
        Bounds ignored;
        auto desc = readMesh(lod, true, ignored);
        nextMesh = lod.get<u64>();
        return desc;
    }

    void place(u32 id, const InstanceDesc& obj, const Bounds& local) {
        auto& page = pages[id];
        if (!page.reduced) return;
        page.mesh = obj.mesh;
        Bounds box;
        box.include(local, obj.transform);
        page.placements.push_back({(box.lo + box.hi) * .5f, length(box.hi - box.lo) * .5f});
    }

    Status update(Scene& scene, bool initialLoad = false) {
        try {
            const auto eye = scene.camera().position;
            for (auto& page : pages) {
                if (!page.mesh.valid()) continue;
                // Separate thresholds suppress rapid switching near the boundary.
                bool full = false;
                for (auto& inst : page.placements) {
                    const double x = eye.x - inst.center.x, y = eye.y - inst.center.y, z = eye.z - inst.center.z;
                    const double range = inst.radius * (page.detailed ? 8.0 : 6.0);
                    if (x*x + y*y + z*z <= range*range) { full = true; break; }
                }
                if (full == page.detailed) continue;
                Reader& file = full ? source : lod;
                file.seek(full ? page.original : page.reduced);
                Bounds ignored;
                auto mesh = readMesh(file, true, ignored);
                if (auto st = scene.replaceMesh(page.mesh, mesh); !st) return st;
                page.detailed = full;
                ++switches;
                if (!initialLoad) break; // At most one synchronous replacement per frame.
            }
            return Status::ok();
        } catch (const std::exception& e) {
            return Status::error(StatusCode::IoError, e.what());
        }
    }
};

struct LiveScene {
    struct Binding { InstanceHandle instance; MaterialHandle material; bool masked; u8 mask; u32 mesh; bool visible=true; };
    std::vector<std::pair<MeshHandle, Bounds>> meshes;
    std::unordered_map<u32,std::vector<Binding>> objects;
    // Keep topology only for deforming meshes, never for terrain/static geometry.
    std::unordered_map<u32,MeshDesc> deforming;
};

inline MaterialDesc readSurface(Reader& r, Textures& textures, bool masked, bool extended=true) {
    MaterialDesc m;
    m.baseColor=r.vec(); m.metallic=r.scalar(); m.roughness=r.scalar();
    m.ior=r.scalar(); m.transmissionWeight=r.scalar(); m.coatWeight=r.scalar();
    m.emissionColor=r.vec(); m.emissionStrength=1; m.coatRoughness=r.scalar();
    m.albedoTexIndex=textures.textureIndex(m,r.get<u32>());
    if (m.transmissionWeight>0) m.transmissionColor=m.baseColor;
    if (extended) {
        m.alphaMasked=masked;
        m.normalTexIndex=textures.textureIndex(m,r.get<u32>());
        m.ormTexIndex=textures.textureIndex(m,r.get<u32>());
    }
    return m;
}

// Extra flags on RXS2 record 20 and RXD3 material changes. A blended UE
// surface has coverage, but no absorbing interior or refractive interface.
inline void applySurfaceOptions(MaterialDesc& m, u32 flags) {
    require(flags<=63 && (!(flags&4u) || (flags&2u)), "Invalid surface options");
    m.transmissionFromAlpha=(flags&1u)!=0;
    if (flags&2u) {
        m.straightTransmission=true;
        m.singleSidedTransmission=(flags&4u)!=0;
        m.specularWeight=0;
        m.metallic=0;
        m.transmissionColor={1,1,1};
    }
}

// RXD3 reuses RXS2 records for additions. IDs and texture indices remain stable
// for the lifetime of the worker. A malformed batch terminates this job.
inline Bounds records(Scene& scene, Textures& textures, Reader& r, LiveScene& live,
                      GeometryStream* stream, bool delta) {
    auto& meshes=live.meshes;
    Bounds world;
    u32 instances = 0;
    while (auto op = r.get<u32>()) {
        if (op==18) {
            require(!stream,"Dynamic mesh cannot use the static LOD stream");
            const auto key=static_cast<u32>(meshes.size());
            const bool opaque=r.get<u32>()!=0;
            Bounds local;
            auto& desc=live.deforming[key];
            desc=readMesh(r,opaque,local);
            meshes.emplace_back(take(scene.addMesh(desc)),local);
        } else if (delta && op==19) {
            const auto id=r.get<u32>();
            auto& mesh=meshes.at(id);
            auto& desc=live.deforming.at(id);
            require(r.get<u32>()==desc.vertices.size(),"Skin topology changed");
            mesh.second={};
            for (auto& v:desc.vertices) {
                v.px=r.scalar(); v.py=r.scalar(); v.pz=r.scalar();
                v.nx=r.scalar(); v.ny=r.scalar(); v.nz=r.scalar();
                mesh.second.add({v.px,v.py,v.pz});
            }
            check(scene.replaceMesh(mesh.first,desc));
        } else if (op == 1 || op == 7) {
            Bounds local;
            auto mesh = stream ? stream->initial(r, op != 7, local) : readMesh(r, op != 7, local);
            meshes.emplace_back(take(scene.addMesh(mesh)),local);
        } else if (op == 2 || op == 6 || op == 8 || op == 15 || op == 17 || op == 20) {
            const u32 options=op==20 ? r.get<u32>() : op==17 ? 11u : u32(op==15);
            InstanceDesc obj;
            auto id = r.get<u32>();
            require(id<meshes.size(),"Unknown mesh");
            obj.mesh=meshes[id].first;
            obj.objectId=r.get<u32>();
            for (auto& f:obj.transform.m) f=r.scalar();
            world.include(meshes[id].second,obj.transform);
            if (stream) stream->place(id, obj, meshes[id].second);
            auto m=readSurface(r,textures,op==8 || (options&16u),op!=2);
            if (options&32u) m.emissiveTexIndex=textures.textureIndex(m,r.get<u32>());
            applySurfaceOptions(m,options);
            if (op==17) {
                m.particleSprite=true;
                m.transmissionColor={1,1,1};
            }
            // Bit 7 is reserved for camera and bounce rays. Shadow rays
            // use the lower seven bits and skip non-shadow-casting sections.
            obj.visibilityMask=(options&8u) ? 0x80u:0xffu;
            obj.forceOpaque=!m.alphaMasked;
            obj.material=take(scene.addMaterial(m));
            const auto handle=take(scene.addInstance(obj));
            live.objects[obj.objectId].push_back({handle,obj.material,m.alphaMasked,obj.visibilityMask,id});
            ++instances;
        } else if (op == 3 || op == 21) {
            LightDesc l;
            auto type=r.get<u32>();
            require(type<=3,"Invalid light type");
            l.type=static_cast<LightType>(type);
            l.position=r.pos(); l.direction=r.vec(); l.tangent=r.vec(); l.color=r.vec();
            l.intensity=r.scalar(); l.radius=r.scalar(); l.width=r.scalar(); l.height=r.scalar();
            l.spotInnerCos=r.scalar(); l.spotOuterCos=r.scalar();
            if (op == 21) {
                l.indirectScale=r.scalar();
                l.attenuationRadius=r.scalar();
                const u32 flags=r.get<u32>();
                l.castShadows=(flags&1u)!=0;
                l.visibleToCamera=(flags&2u)!=0;
                require(l.indirectScale>=0 && l.attenuationRadius>=0,"Invalid light falloff");
            }
            take(scene.addLight(l));
        } else if (op == 4) {
            EnvironmentDesc e;
            e.zenithColor=e.horizonColor=e.groundColor=r.vec();
            scene.setEnvironment(e);
        } else if (op == 5 || op == 23) {
            textures.add(r,op==23);
        } else if (op == 9 || op == 22 || op == 25 || op == 26) {
            auto env=textures.readSky(r);
            if (op==26) {
                env.intensity=r.scalar(); env.rotationRad=r.scalar();
                require(env.intensity>=0,"Invalid sky strength");
            } else if (op!=9) env.hdriLightingScale=r.vec();
            if (op==25) {
                env.capturePosition=r.vec();
                env.cloudBase=r.scalar(); env.cloudThickness=r.scalar(); env.cloudShadowStrength=r.scalar();
                require(env.cloudThickness>0 && env.cloudShadowStrength>=0 && env.cloudShadowStrength<=1,
                        "Invalid captured cloud layer");
            }
            scene.setEnvironment(env);
        } else if (delta && op==10) {
            const auto& group=live.objects.at(r.get<u32>());
            Mat4f transform;
            for (auto& f:transform.m) f=r.scalar();
            for (const auto& b:group) {
                check(scene.updateInstanceTransform(b.instance,transform));
                world.include(meshes[b.mesh].second,transform);
            }
        } else if (delta && op==11) {
            auto& mesh=meshes.at(r.get<u32>());
            const bool opaque=r.get<u32>()!=0;
            check(scene.replaceMesh(mesh.first,readMesh(r,opaque,mesh.second)));
        } else if (delta && op==12) {
            auto& group=live.objects.at(r.get<u32>());
            const bool visible=r.get<u32>()!=0;
            for (auto& b:group) {
                b.visible=visible;
                check(scene.setInstanceVisibility(b.instance,visible ? b.mask : 0));
            }
        } else if (delta && op==13) {
            scene.clearLights();
        } else if (delta && op==14) {
            auto& group=live.objects.at(r.get<u32>());
            auto& b=group.at(r.get<u32>());
            const auto mapped=r.get<u32>();
            auto m=readSurface(r,textures,b.masked);
            if (mapped&32u) m.emissiveTexIndex=textures.textureIndex(m,r.get<u32>());
            applySurfaceOptions(m,mapped);
            b.mask=(mapped&8u) ? 0x80u:0xffu;
            if (b.visible) check(scene.setInstanceVisibility(b.instance,b.mask));
            check(scene.updateMaterial(b.material,m));
        } else if (op==24) {
            // Animated Niagara quads. Three half-float texels per segment store
            // both HDR endpoint colors and the renderer UV range / blend flags.
            const auto meshId=r.get<u32>(), atlas=r.get<u32>(), count=r.get<u32>(), kind=r.get<u32>();
            const bool initial=meshId==meshes.size(), ribbon=(kind&1u)!=0;
            require(!stream && kind<=1 && count && count<=16384 && (initial ? atlas==textures.maps.size() :
                    delta && meshId<meshes.size() && atlas<textures.maps.size()),"Invalid Niagara batch");
            MeshDesc batch;
            Bounds local;
            batch.vertices.reserve(count*4);
            batch.indices.reserve(count*6);
            constexpr u32 rows=64;
            std::vector<u8> pixels(256*rows*3*8);
            for (u32 i=0;i<count;++i) {
                Vec3f p[4];
                if (ribbon) {
                    for (auto& v:p) v=r.vec();
                } else {
                    const auto center=r.vec(), right=r.vec(), up=r.vec();
                    p[0]=center-right+up; p[1]=center+right+up;
                    p[2]=center+right-up; p[3]=center-right-up;
                }
                auto* a=pixels.data()+8*i;
                auto* b=a+256*rows*8;
                r.bytes(a,8);
                if (ribbon) r.bytes(b,8); else std::copy_n(a,8,b);
                r.bytes(b+256*rows*8,8);
                const auto n=cross(p[3]-p[0],p[1]-p[0]);
                const auto normal=length(n)>1.e-12f ? normalize(n) : Vec3f{0,0,1};
                for (u32 j=0;j<4;++j) {
                    local.add(p[j]);
                    auto& v=batch.vertices.emplace_back();
                    v.px=p[j].x; v.py=p[j].y; v.pz=p[j].z;
                    v.nx=normal.x; v.ny=normal.y; v.nz=normal.z;
                    v.u=float(i%256)+((j==1 || j==2) ? .999f:.001f);
                    v.v=float(i/256)+(j>=2 ? .999f:.001f);
                }
                batch.indices.insert(batch.indices.end(),{4*i,4*i+3,4*i+1,4*i+1,4*i+3,4*i+2});
            }
            // Stable dimensions across topology changes keep bindless indices alive.
            if (initial) {
                textures.addPixels(256,192,0,pixels,false,true);
                meshes.emplace_back(take(scene.addMesh(batch)),local);
            } else {
                const auto handle=textures.maps.at(atlas);
                const auto info=take(textures.device.textureInfo(handle));
                require(info.extent.width==256 && info.extent.height==192 &&
                        info.format==rhi::Format::RGBA16_FLOAT,"Invalid Niagara atlas");
                rhi::TextureMipUpload mip{};
                mip.data=pixels;
                check(textures.device.uploadTextureMips(handle,{&mip,1}));
                check(scene.replaceMesh(meshes[meshId].first,batch));
                meshes[meshId].second=local;
            }
        } else if (op==16) {
            // One packed record per sprite. Expand locally, keeping the
            // material, texture and mesh IDs even as particle counts change.
            const auto meshId=r.get<u32>(), atlas=r.get<u32>(), count=r.get<u32>();
            const bool initial=meshId==meshes.size();
            require(!stream && count && count<=16384 && (initial ? atlas==textures.maps.size() :
                    delta && meshId<meshes.size() && atlas<textures.maps.size()),"Invalid sprite batch");
            MeshDesc batch;
            Bounds local;
            batch.vertices.reserve(count*8);
            batch.indices.reserve(count*18);
            std::vector<u8> pixels(256*64*4);
            for (u32 i=0;i<count;++i) {
                const auto center=r.vec(), right=r.vec(), up=r.vec(), normal=r.vec();
                r.bytes(pixels.data()+i*4,4);
                for (u32 j=0;j<8;++j) {
                    constexpr float k=.70710678f;
                    constexpr float cs[]={1,k,0,-k,-1,-k,0,k};
                    auto p=center+right*cs[j]+up*cs[(j+6)%8];
                    local.add(p);
                    auto& v=batch.vertices.emplace_back();
                    v.px=p.x; v.py=p.y; v.pz=p.z;
                    v.nx=normal.x; v.ny=normal.y; v.nz=normal.z;
                    // Integer tile = particle ID, fraction = local sprite UV.
                    v.u=float(i%256)+.5f+.499f*cs[j];
                    v.v=float(i/256)+.5f+.499f*cs[(j+6)%8];
                }
                for (u32 j=1;j<7;++j)
                    batch.indices.insert(batch.indices.end(),{8*i,8*i+j,8*i+j+1});
            }
            if (initial) {
                textures.addPixels(256,64,0,pixels);
                meshes.emplace_back(take(scene.addMesh(batch)),local);
            } else {
                const auto handle=textures.maps.at(atlas);
                const auto info=take(textures.device.textureInfo(handle));
                require(info.extent.width==256 && info.extent.height==64 &&
                        info.format==rhi::Format::RGBA8_UNORM,"Invalid particle atlas");
                rhi::TextureMipUpload mip{};
                mip.data=pixels;
                check(textures.device.uploadTextureMips(handle,{&mip,1}));
                check(scene.replaceMesh(meshes[meshId].first,batch));
                meshes[meshId].second=local;
            }
        } else throw std::runtime_error("Unknown RayXel scene record");
    }
    if (delta) {
        require(r.data.empty() && (!r.in.is_open() || r.in.peek()==EOF),"Trailing scene update data");
        return world;
    }
    require(!stream || !stream->nextMesh, "Unmatched LOD record");
    require(instances>0,"No visible triangle meshes in the scene");
    world.lo=world.lo-Vec3f{.01f,.01f,.01f};
    world.hi=world.hi+Vec3f{.01f,.01f,.01f};
    return world;
}

inline Bounds load(Scene& scene, Textures& textures, const fs::path& path,
                   GeometryStream* stream=nullptr, LiveScene* live=nullptr) {
    Reader r(path);
    LiveScene scratch;
    return records(scene,textures,r,live ? *live : scratch,stream,false);
}
} // namespace rayxel::app::rxs
