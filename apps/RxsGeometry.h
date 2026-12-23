#pragma once
#include "rayxel/scene/Scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace rayxel::app::rxs {
using namespace rayxel::scene;
namespace fs = std::filesystem;
constexpr u32 kLodMagic = 0x314C5852u; // RXL1
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Reader {
    std::ifstream in;
    explicit Reader(const fs::path& path, u32 magic = 0x32445852u) : in(path, std::ios::binary) {
        require(in.good() && get<u32>() == magic, "Invalid RayXel scene version");
    }
    std::span<const u8> data;
    explicit Reader(std::span<const u8> bytes) : data(bytes) {
        require(get<u32>() == 0x33445852u, "Invalid RayXel update");
    }
    void bytes(void* ptr, size_t count) {
        if (data.data()) {
            require(count<=data.size(), "Incomplete scene update");
            std::memcpy(ptr,data.data(),count);
            data=data.subspan(count);
            return;
        }
        require(bool(in.read(static_cast<char*>(ptr), static_cast<std::streamsize>(count))), "Incomplete scene");
    }
    template<class T> T get() { T v{}; bytes(&v,sizeof(v)); return v; }
    void skip(u64 count) {
        require(bool(in.seekg(static_cast<std::streamoff>(count), std::ios::cur)), "Invalid scene offset");
    }
    void seek(u64 offset) {
        require(bool(in.seekg(static_cast<std::streamoff>(offset))), "Invalid mesh offset");
    }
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

inline MeshDesc readMesh(Reader& r, bool opaque, Bounds& local) {
    auto nv = r.get<u32>(), ni = r.get<u32>();
    require(nv >= 3 && nv <= 32000000 && ni && ni <= 96000000 && ni%3 == 0, "Invalid mesh size");
    MeshDesc mesh;
    mesh.opaque = opaque; // Cutout meshes require non-opaque ray queries.
    local = {};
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
    return mesh;
}

inline void skipMesh(Reader& r) {
    const auto nv = r.get<u32>(), ni = r.get<u32>();
    require(nv >= 3 && nv <= 32000000 && ni && ni <= 96000000 && ni%3 == 0, "Invalid mesh size");
    r.skip(32ull*nv + 4ull*ni);
}

inline fs::path lodFile(fs::path path) {
    path += ".rxl";
    return path;
}

} // namespace rayxel::app::rxs
