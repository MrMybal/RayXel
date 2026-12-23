// SPDX-License-Identifier: MIT
// Optional local inspection. Compile with RayXel/apps and RayXel/include on the include path.
#include "RxsGeometry.h"
#include <iostream>
#include <iomanip>

using namespace rayxel::app::rxs;
using rayxel::u32;
int main(int argc, char** argv) try {
    require(argc == 2, "Expected a RayXel RXS2 scene");
    Reader r(argv[1]);
    std::vector<Bounds> meshes;
    Bounds world;
    unsigned instances = 0, lights = 0, emissive = 0;
    std::cout << std::setprecision(9);
    auto print = [](Vec3f p) { std::cout << p.x << " " << p.y << " " << p.z << " "; };
    while (auto op = r.get<u32>()) {
        if (op == 1 || op == 7) {
            readMesh(r, op != 7, meshes.emplace_back());
        } else if (op == 2 || op == 6 || op == 8) {
            auto id = r.get<u32>();
            r.skip(4);
            Mat4f transform;
            for (float& x : transform.m)
                x = r.scalar();
            world.include(meshes.at(id), transform);
            ++instances;
            r.skip(8 * 4);
            auto emission = r.vec();
            if (emission.x || emission.y || emission.z)
                ++emissive;
            r.skip(op == 2 ? 8 : 16);
        } else if (op == 3) {
            ++lights;
            std::cout << "light type " << r.get<u32>() << " direction ";
            r.skip(12);
            print(r.vec());
            r.skip(12);
            std::cout << "RGB ";
            print(r.vec());
            std::cout << "intensity " << r.scalar() << " radius " << r.scalar() << '\n';
            r.skip(16);
        } else if (op == 4) {
            std::cout << "environment ";
            print(r.vec());
            std::cout << '\n';
        } else if (op == 5) {
            auto w = r.get<u32>(), h = r.get<u32>();
            r.skip(4 + 4ull * w * h);
        } else {
            throw std::runtime_error("Unknown RXS record");
        }
    }
    require(instances > 0, "Empty scene");
    std::cout << "instances " << instances << " lights " << lights << " emissive " << emissive << "\nbounds ";
    print(world.lo - Vec3f{.01f, .01f, .01f});
    print(world.hi + Vec3f{.01f, .01f, .01f});
    std::cout << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
