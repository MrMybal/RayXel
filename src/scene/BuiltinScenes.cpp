#include "rayxel/scene/BuiltinScenes.h"

#include <cmath>
#include <utility>

namespace rayxel::scene {

namespace {

constexpr f32 kPi = 3.14159265358979323846f;

Mat4f makeTransform(Vec3f translation, f32 yawRad, Vec3f scale = {1.0f, 1.0f, 1.0f}) noexcept {
    const f32 c = std::cos(yawRad);
    const f32 s = std::sin(yawRad);
    Mat4f m{};
    m.m[0] = c * scale.x;
    m.m[2] = -s * scale.x;
    m.m[5] = scale.y;
    m.m[8] = s * scale.z;
    m.m[10] = c * scale.z;
    m.m[12] = translation.x;
    m.m[13] = translation.y;
    m.m[14] = translation.z;
    return m;
}

void appendQuad(MeshDesc& dst, Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3, Vec3f n) {
    const u32 base = static_cast<u32>(dst.vertices.size());
    Vec3f t = normalize(p1 - p0);
    auto pushV = [&](Vec3f p, f32 u, f32 v) {
        GpuVertex gv{};
        gv.px = p.x; gv.py = p.y; gv.pz = p.z; gv.u = u;
        gv.nx = n.x; gv.ny = n.y; gv.nz = n.z; gv.v = v;
        gv.tx = t.x; gv.ty = t.y; gv.tz = t.z; gv.tw = 1.0f;
        dst.vertices.push_back(gv);
    };
    pushV(p0, 0.0f, 0.0f);
    pushV(p1, 1.0f, 0.0f);
    pushV(p2, 1.0f, 1.0f);
    pushV(p3, 0.0f, 1.0f);
    dst.indices.push_back(base + 0u);
    dst.indices.push_back(base + 1u);
    dst.indices.push_back(base + 2u);
    dst.indices.push_back(base + 0u);
    dst.indices.push_back(base + 2u);
    dst.indices.push_back(base + 3u);
}

} // namespace

MeshDesc makeQuadMesh(Vec3f center, Vec3f uVec, Vec3f vVec, Vec3f normal, std::string name) {
    MeshDesc m{};
    m.debugName = std::move(name);
    const Vec3f n = normalize(normal);
    const Vec3f p0 = center - uVec - vVec;
    const Vec3f p1 = center + uVec - vVec;
    const Vec3f p2 = center + uVec + vVec;
    const Vec3f p3 = center - uVec + vVec;
    appendQuad(m, p0, p1, p2, p3, n);
    // Keep the requested UVs but orient the triangles like the shading normal.
    // Back-facing walls otherwise use the inside of a dielectric at grazing angles.
    if (dot(cross(uVec, vVec), n) < 0.0f) {
        std::swap(m.indices[1], m.indices[2]);
        std::swap(m.indices[4], m.indices[5]);
        for (auto& vertex : m.vertices) vertex.tw = -1.0f;
    }
    return m;
}

MeshDesc makeBoxMesh(Vec3f h, std::string name) {
    MeshDesc m{};
    m.debugName = std::move(name);
    // +Z front
    appendQuad(m, {-h.x, -h.y, +h.z}, {+h.x, -h.y, +h.z}, {+h.x, +h.y, +h.z}, {-h.x, +h.y, +h.z}, {0, 0, 1});
    // -Z back
    appendQuad(m, {+h.x, -h.y, -h.z}, {-h.x, -h.y, -h.z}, {-h.x, +h.y, -h.z}, {+h.x, +h.y, -h.z}, {0, 0, -1});
    // +X right
    appendQuad(m, {+h.x, -h.y, +h.z}, {+h.x, -h.y, -h.z}, {+h.x, +h.y, -h.z}, {+h.x, +h.y, +h.z}, {1, 0, 0});
    // -X left
    appendQuad(m, {-h.x, -h.y, -h.z}, {-h.x, -h.y, +h.z}, {-h.x, +h.y, +h.z}, {-h.x, +h.y, -h.z}, {-1, 0, 0});
    // +Y top
    appendQuad(m, {-h.x, +h.y, +h.z}, {+h.x, +h.y, +h.z}, {+h.x, +h.y, -h.z}, {-h.x, +h.y, -h.z}, {0, 1, 0});
    // -Y bottom
    appendQuad(m, {-h.x, -h.y, -h.z}, {+h.x, -h.y, -h.z}, {+h.x, -h.y, +h.z}, {-h.x, -h.y, +h.z}, {0, -1, 0});
    return m;
}

MeshDesc makeUvSphereMesh(f32 radius, u32 segments, u32 rings, std::string name) {
    MeshDesc m{};
    m.debugName = std::move(name);
    for (u32 r = 0u; r <= rings; ++r) {
        const f32 v = static_cast<f32>(r) / static_cast<f32>(rings);
        const f32 theta = v * kPi;
        const f32 sinT = std::sin(theta);
        const f32 cosT = std::cos(theta);
        for (u32 s = 0u; s <= segments; ++s) {
            const f32 u = static_cast<f32>(s) / static_cast<f32>(segments);
            const f32 phi = u * 2.0f * kPi;
            const f32 sinP = std::sin(phi);
            const f32 cosP = std::cos(phi);
            const Vec3f n{sinT * cosP, cosT, sinT * sinP};
            const Vec3f t = normalize(Vec3f{-sinP, 0.0f, cosP});
            GpuVertex gv{};
            gv.px = n.x * radius; gv.py = n.y * radius; gv.pz = n.z * radius; gv.u = u;
            gv.nx = n.x; gv.ny = n.y; gv.nz = n.z; gv.v = v;
            gv.tx = t.x; gv.ty = t.y; gv.tz = t.z; gv.tw = 1.0f;
            m.vertices.push_back(gv);
        }
    }
    const u32 stride = segments + 1u;
    for (u32 r = 0u; r < rings; ++r) {
        for (u32 s = 0u; s < segments; ++s) {
            const u32 i0 = r * stride + s;
            const u32 i1 = i0 + 1u;
            const u32 i2 = i0 + stride;
            const u32 i3 = i2 + 1u;
            if (r > 0u) {
                m.indices.push_back(i0);
                m.indices.push_back(i1);
                m.indices.push_back(i2);
            }
            if (r + 1u < rings) {
                m.indices.push_back(i1);
                m.indices.push_back(i3);
                m.indices.push_back(i2);
            }
        }
    }
    return m;
}

Status populateCornellBoxScene(Scene& scene) {
    scene.clear();

    // Materials (OpenPBR)
    MaterialDesc whiteDesc{};
    whiteDesc.baseColor = {0.73f, 0.72f, 0.70f};
    whiteDesc.roughness = 0.85f;
    whiteDesc.specularWeight = 0.25f;
    auto matWhite = scene.addMaterial(whiteDesc);
    if (!matWhite) return matWhite.status();

    MaterialDesc redDesc{};
    redDesc.baseColor = {0.65f, 0.065f, 0.05f};
    redDesc.roughness = 0.85f;
    redDesc.specularWeight = 0.2f;
    auto matRed = scene.addMaterial(redDesc);
    if (!matRed) return matRed.status();

    MaterialDesc greenDesc{};
    greenDesc.baseColor = {0.12f, 0.45f, 0.15f};
    greenDesc.roughness = 0.85f;
    greenDesc.specularWeight = 0.2f;
    auto matGreen = scene.addMaterial(greenDesc);
    if (!matGreen) return matGreen.status();

    MaterialDesc goldDesc{};
    goldDesc.baseColor = {0.95f, 0.76f, 0.36f};
    goldDesc.metallic = 1.0f;
    goldDesc.roughness = 0.16f;
    auto matGold = scene.addMaterial(goldDesc);
    if (!matGold) return matGold.status();

    MaterialDesc ceramicDesc{};
    ceramicDesc.baseColor = {0.20f, 0.38f, 0.65f};
    ceramicDesc.roughness = 0.45f;
    ceramicDesc.coatWeight = 1.0f;
    ceramicDesc.coatRoughness = 0.06f;
    auto matCeramic = scene.addMaterial(ceramicDesc);
    if (!matCeramic) return matCeramic.status();

    MaterialDesc glassDesc{};
    glassDesc.baseColor = {1.0f, 1.0f, 1.0f};
    glassDesc.roughness = 0.02f;
    glassDesc.ior = 1.52f;
    glassDesc.transmissionWeight = 1.0f;
    glassDesc.transmissionColor = {0.92f, 0.98f, 0.96f};
    auto matGlass = scene.addMaterial(glassDesc);
    if (!matGlass) return matGlass.status();

    MaterialDesc lightPanelDesc{};
    lightPanelDesc.baseColor = {1.0f, 1.0f, 1.0f};
    lightPanelDesc.roughness = 1.0f;
    lightPanelDesc.emissionColor = {1.0f, 0.92f, 0.78f};
    lightPanelDesc.emissionStrength = 18.0f;
    auto matLightPanel = scene.addMaterial(lightPanelDesc);
    if (!matLightPanel) return matLightPanel.status();

    // Room bounds: X in [-1, 1], Y in [0, 2], Z in [-1, 1] (metres)
    auto addWall = [&](Vec3f c, Vec3f u, Vec3f v, Vec3f n, MaterialHandle mat, const char* name) -> Status {
        auto mesh = scene.addMesh(makeQuadMesh(c, u, v, n, name));
        if (!mesh) return mesh.status();
        InstanceDesc inst{};
        inst.mesh = mesh.value();
        inst.material = mat;
        auto res = scene.addInstance(inst);
        return res ? Status::ok() : res.status();
    };

    if (Status st = addWall({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, matWhite.value(), "Floor"); !st) return st;
    if (Status st = addWall({0.0f, 2.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f}, matWhite.value(), "Ceiling"); !st) return st;
    if (Status st = addWall({0.0f, 1.0f, -1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, matWhite.value(), "BackWall"); !st) return st;
    if (Status st = addWall({-1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, matRed.value(), "LeftWall"); !st) return st;
    if (Status st = addWall({1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, matGreen.value(), "RightWall"); !st) return st;
    (void)matLightPanel;

    // Tall brushed-gold metallic box (left-back)
    auto tallBox = scene.addMesh(makeBoxMesh({0.30f, 0.60f, 0.30f}, "TallBox"));
    if (!tallBox) return tallBox.status();
    {
        InstanceDesc inst{};
        inst.mesh = tallBox.value();
        inst.material = matGold.value();
        inst.transform = makeTransform({-0.36f, 0.60f, -0.32f}, 0.34f);
        if (auto r = scene.addInstance(inst); !r) return r.status();
    }

    // Short clearcoat ceramic box (right-front)
    auto shortBox = scene.addMesh(makeBoxMesh({0.28f, 0.28f, 0.28f}, "ShortBox"));
    if (!shortBox) return shortBox.status();
    {
        InstanceDesc inst{};
        inst.mesh = shortBox.value();
        inst.material = matCeramic.value();
        inst.transform = makeTransform({0.38f, 0.28f, 0.20f}, -0.32f);
        if (auto r = scene.addInstance(inst); !r) return r.status();
    }

    // Dielectric glass sphere sitting on top of the short box
    auto sphere = scene.addMesh(makeUvSphereMesh(0.24f, 64u, 32u, "GlassSphere"));
    if (!sphere) return sphere.status();
    {
        InstanceDesc inst{};
        inst.mesh = sphere.value();
        inst.material = matGlass.value();
        inst.transform = makeTransform({0.38f, 0.80f, 0.20f}, 0.0f);
        if (auto r = scene.addInstance(inst); !r) return r.status();
    }

    // Overhead AreaRect Light matching the ceiling lamp fixture
    LightDesc areaLight{};
    areaLight.type = LightType::AreaRect;
    areaLight.position = {0.0, 1.985, 0.0};
    areaLight.direction = {0.0f, -1.0f, 0.0f};
    areaLight.tangent = {1.0f, 0.0f, 0.0f};
    areaLight.color = {1.0f, 0.92f, 0.78f};
    areaLight.intensity = 18.0f;
    areaLight.width = 0.64f;
    areaLight.height = 0.64f;
    if (auto r = scene.addLight(areaLight); !r) return r.status();

    // Dark neutral studio environment outside the box
    EnvironmentDesc env{};
    env.zenithColor = {0.02f, 0.025f, 0.035f};
    env.horizonColor = {0.03f, 0.03f, 0.035f};
    env.groundColor = {0.01f, 0.01f, 0.01f};
    env.intensity = 1.0f;
    scene.setEnvironment(env);

    // Classic Cornell Box front camera
    CameraDesc cam{};
    cam.position = {0.0, 1.0, 3.35};
    cam.target = {0.0, 0.96, 0.0};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.verticalFovDeg = 39.0f;
    cam.exposure = 1.0f;
    scene.setCamera(cam);

    return Status::ok();
}

Status populateNeuralShowcaseScene(Scene& scene) {
    if (Status st = populateCornellBoxScene(scene); !st) return st;

    // Add a warm backlit Candle-Wax / Jade SSS sphere on the floor in front-left
    MaterialDesc sssWaxDesc{};
    sssWaxDesc.baseColor = {0.92f, 0.56f, 0.34f};
    sssWaxDesc.roughness = 0.25f;
    sssWaxDesc.ior = 1.44f;
    sssWaxDesc.specularWeight = 0.6f;
    sssWaxDesc.sssWeight = 0.90f;
    sssWaxDesc.sssRadiusMeters = 0.045f;
    sssWaxDesc.transmissionColor = {1.0f, 0.58f, 0.28f}; // Chromatic MFP tint (warm red/amber scattering)
    auto matWax = scene.addMaterial(sssWaxDesc);
    if (!matWax) return matWax.status();

    auto sssSphere = scene.addMesh(makeUvSphereMesh(0.20f, 64u, 32u, "WaxSssSphere"));
    if (!sssSphere) return sssSphere.status();
    {
        InstanceDesc inst{};
        inst.mesh = sssSphere.value();
        inst.material = matWax.value();
        inst.transform = makeTransform({-0.38f, 0.20f, 0.42f}, 0.0f);
        if (auto r = scene.addInstance(inst); !r) return r.status();
    }

    // Add a warm rim light behind the wax sphere to highlight CyBSSRDF backlit translucency
    LightDesc rimLight{};
    rimLight.type = LightType::Point;
    rimLight.position = {-0.40, 0.28, 0.08};
    rimLight.color = {1.0f, 0.88f, 0.72f};
    rimLight.intensity = 1.8f;
    rimLight.radius = 0.02f;
    if (auto r = scene.addLight(rimLight); !r) return r.status();

    return Status::ok();
}

} // namespace rayxel::scene
