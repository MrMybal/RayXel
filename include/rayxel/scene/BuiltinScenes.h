#pragma once

#include "rayxel/core/Status.h"
#include "rayxel/scene/Scene.h"

namespace rayxel::scene {

[[nodiscard]] MeshDesc makeQuadMesh(Vec3f center, Vec3f uVec, Vec3f vVec, Vec3f normal,
                                    std::string name = "Quad");
[[nodiscard]] MeshDesc makeBoxMesh(Vec3f halfExtents, std::string name = "Box");
[[nodiscard]] MeshDesc makeUvSphereMesh(f32 radius, u32 segments = 48u, u32 rings = 24u,
                                        std::string name = "Sphere");

// Populates a physically calibrated 2m x 2m x 2m Cornell Box in metres:
// - Matte red left wall, matte green right wall, matte warm-white floor/ceiling/back wall
// - Tall rotated metallic gold box, short matte/coat box, clear Beer-Lambert glass sphere
// - Warm overhead AreaRect light + emissive ceiling fixture
[[nodiscard]] Status populateCornellBoxScene(Scene& scene);

// Cornell Box + Translucent Wax/Jade SSS sphere + focused overhead light for CyNCC caustics & CyBSSRDF showcase
[[nodiscard]] Status populateNeuralShowcaseScene(Scene& scene);

} // namespace rayxel::scene
