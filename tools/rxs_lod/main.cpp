// Optional offline sidecar. The runtime has no meshoptimizer dependency.
#include "RxsGeometry.h"
#include <meshoptimizer.h>
#include <cstdio>

using namespace rayxel;
using namespace rayxel::app::rxs;

static void bake(const fs::path& path) {
    Reader in(path);
    auto output = lodFile(path);
    std::ofstream out(output, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto write = [&out](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
    write(kLodMagic);
    write(u64(fs::file_size(path)));
    write(i64(fs::last_write_time(path).time_since_epoch().count()));
    u32 count = 0;
    while (auto op = in.get<u32>()) {
        if (op == 1) {
            const u64 offset = static_cast<u64>(in.in.tellg());
            Bounds bounds;
            auto mesh = readMesh(in, true, bounds);
            auto& v = mesh.vertices;
            auto& idx = mesh.indices;
            if (idx.size() < 2048 * 3) continue;
            std::vector<u32> low(idx.size());
            // GpuVertex stores U, normal XYZ and V contiguously.
            const float weights[] = {.2f, .06f, .06f, .06f, .2f};
            size_t n = meshopt_simplifyWithAttributes(low.data(), idx.data(), idx.size(),
                &v[0].px, v.size(), sizeof(GpuVertex), &v[0].u, sizeof(GpuVertex), weights, 5,
                nullptr, idx.size() / 3, 0.006f,
                meshopt_SimplifyLockBorder | meshopt_SimplifyPermissive, nullptr);
            if (n < 3 || n > idx.size() * 4 / 5) continue;
            std::vector<GpuVertex> verts(v.size());
            size_t nv = meshopt_optimizeVertexFetch(verts.data(), low.data(), n,
                                                    v.data(), v.size(), sizeof(GpuVertex));
            write(offset);
            write(bounds.lo);
            write(bounds.hi);
            write(u32(nv));
            write(u32(n));
            for (size_t j = 0; j < nv; ++j) {
                auto& p = verts[j];
                write(std::array<float,8>{p.px,p.py,p.pz,p.nx,p.ny,p.nz,p.u,p.v});
            }
            out.write(reinterpret_cast<const char*>(low.data()), n * sizeof(u32));
            ++count;
        } else if (op == 7) skipMesh(in); // keep alpha cutouts intact
        else if (op == 2) in.skip(124);
        else if (op == 6 || op == 8) in.skip(132);
        else if (op == 3) in.skip(76);
        else if (op == 4) in.skip(12);
        else if (op == 5) {
            auto w = in.get<u32>(), h = in.get<u32>();
            require(w && h && w <= 8192 && h <= 8192, "Invalid texture size");
            in.skip(4 + 4ull*w*h);
        } else throw std::runtime_error("Unknown RXS record");
    }
    write(u64(0));
    out.close();
    std::printf("%s: %u reduced meshes\n", output.string().c_str(), count);
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    try {
        for (int i = 1; i < argc; ++i) bake(argv[i]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
