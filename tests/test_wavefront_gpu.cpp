#include "rayxel/RayXel.hpp"
#include "rayxel/c_api.h"
#include "../apps/rayxel_sandbox/FrameMeter.h"
#include "../apps/RxsScene.h"

#include <tinyexr.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <map>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <string>
#include <limits>
#include <vector>
#include <cynm/core/container.hpp>

namespace {

int checkFail(const char* msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    return 1;
}

// Use a decoder independent from the renderer, including for C ABI exports.
bool verifyExr(const std::filesystem::path& path, int width, int height, bool adaptive, bool filtered = false) {
    struct Decoded {
        EXRHeader header{};
        EXRImage image{};
        const char* error = nullptr;
        ~Decoded() {
            if (error) {
                std::fprintf(stderr, "TinyEXR: %s\n", error);
                FreeEXRErrorMessage(error);
            }
            FreeEXRImage(&image);
            FreeEXRHeader(&header);
        }
    } data;
    EXRVersion version{};
    const auto file = path.string();
    if (ParseEXRVersionFromFile(&version, file.c_str()) != TINYEXR_SUCCESS ||
        ParseEXRHeaderFromFile(&data.header, &version, file.c_str(), &data.error) != TINYEXR_SUCCESS ||
        LoadEXRImageFromFile(&data.image, &data.header, file.c_str(), &data.error) != TINYEXR_SUCCESS ||
        data.image.width != width || data.image.height != height) return false;

    std::map<std::string, const float*> channels;
    for (int i = 0; i < data.header.num_channels; ++i) {
        if (data.header.pixel_types[i] != TINYEXR_PIXELTYPE_FLOAT) return false;
        channels[data.header.channels[i].name] = reinterpret_cast<const float*>(data.image.images[i]);
    }
    for (const char* name : {"Depth.Z", "Normal.Z", "Motion.X", "Motion.Y", "CryptoObject00.R",
                             "CryptoObject00.G", "CryptoObject00.B", "CryptoObject00.A",
                             "SampleCount.V", "Variance.V", "Albedo.R"}) {
        if (!channels.contains(name)) return false;
    }
    bool manifest = false;
    for (int i = 0; i < data.header.num_custom_attributes; ++i) {
        const auto& attr = data.header.custom_attributes[i];
        if (std::string(attr.name) == "cryptomatte/3ae39a5/manifest") {
            std::string json(reinterpret_cast<char*>(attr.value), attr.size);
            manifest = json.find("\"object_1\":\"cfd2598c\"") != std::string::npos;
        }
    }
    bool hashFound = false, edge = false, stopped = false, active = false;
    for (int i = 0; i < width * height; ++i) {
        hashFound |= std::bit_cast<uint32_t>(channels.at("CryptoObject00.R")[i]) == 0xcfd2598cu;
        const float a = channels.at("CryptoObject00.G")[i], b = channels.at("CryptoObject00.A")[i];
        if (!(a >= b && b >= 0.0f && a + b < 1.00001f)) return false;
        edge |= b > 0;
        const float n = channels.at("SampleCount.V")[i];
        if (adaptive && !(n >= 8 && n <= 24)) return false;
        stopped |= n < 24;
        active |= n == 24;
    }
    if (!manifest || !hashFound || !edge || (adaptive && !(stopped && active))) return false;
    bool different = false;
    for (const std::string c : {"R", "G", "B"}) {
        if (!channels.contains(c) || !channels.contains("Emission." + c)) return false;
        for (const std::string lobe : {"Diffuse", "Specular"}) {
            auto factor = channels[lobe + "Albedo." + c];
            auto total = channels[lobe + "." + c];
            auto direct = channels[lobe + "Direct." + c];
            auto indirect = channels[lobe + "Indirect." + c];
            auto dd = channels[lobe + "DirectDemod." + c];
            auto id = channels[lobe + "IndirectDemod." + c];
            if (!factor || !total || !direct || !indirect || !dd || !id) return false;
            for (int i = 0; i < width * height; ++i) {
                const float tol = 1e-4f * std::max(1.0f, total[i]);
                if (std::abs(total[i] - (direct[i] + indirect[i])) > tol ||
                    std::abs(total[i] - (dd[i] + id[i]) * std::max(factor[i], 0.02f)) > tol) return false;
            }
        }
        for (int i = 0; i < width * height; ++i) {
            float sum = channels.at("Diffuse." + c)[i] + channels.at("Specular." + c)[i] + channels.at("Emission." + c)[i];
            const float raw = channels.at("RawCombined." + c)[i];
            const float beauty = channels.at(c)[i];
            if (!std::isfinite(raw) || !std::isfinite(beauty) || beauty < 0 ||
                std::abs(sum - raw) > 1e-4f * std::max(1.0f, sum)) return false;
            different |= std::abs(raw - beauty) > 1e-5f;
        }
    }
    if (filtered != different) return false;
    std::printf("[EXR] %zu channels, mixed coverage, signed hashes, reconstruction and sample counts OK\n", channels.size());
    return true;
}

// Same scene at a large world offset. Translate the camera and the object by
// equal distances across an origin rebase to verify both spaces used by motion.
bool checkBvhReuse(rayxel::rhi::Device& device, const std::string& shaderDir) {
    using namespace rayxel;
    using app::rxs::take;
    scene::Scene world(device);
    scene::MeshDesc mesh;
    mesh.vertices = {{-6,-4,0,0,0,0,1,0}, {6,-4,0,1,0,0,1,0}, {0,8,0,.5f,0,0,1,1}};
    mesh.indices = {0,1,2};
    scene::InstanceDesc obj;
    obj.mesh = take(world.addMesh(mesh));
    obj.worldTranslationOffset.x = 1e9;
    const auto handle = take(world.addInstance(obj));
    auto cam = world.camera();
    cam.position = {1e9, 0, 3};
    cam.target = {1e9, 0, 0};
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    render::RenderSettings settings{};
    settings.width = settings.height = 32;
    settings.enableRestirPt = true;
    settings.maxBounces = 2;
    auto shift = [&](double delta) {
        cam.position.x += delta;
        cam.target.x += delta;
    };
    auto frame = [&](float expectedMotion) {
        world.setCamera(cam);
        if (!session.renderStep(world, settings)) return false;
        std::vector<float> pass;
        constexpr size_t center = 4 * (16 * 32 + 16);
        if (!session.readAovRgba32f(render::AovType::Normal, pass) ||
            pass.size() <= center + 2 || !(pass[center+2] > .95f)) return false;
        if (!session.readAovRgba32f(render::AovType::Motion, pass) ||
            pass.size() <= center || !(std::abs(pass[center] - expectedMotion) < .002f)) return false;
        return true;
    };
    const float motion = .1f / (6.0f * std::tan(20.0f * 3.14159265f / 180.f));
    if (!frame(0)) return false;
    const auto first = take(world.syncToGpu(32,32));
    shift(.1);
    if (!frame(motion)) return false;
    const auto moved = take(world.syncToGpu(64,32));
    if (moved.tlasBindlessIndex != first.tlasBindlessIndex || moved.contentVersion != first.contentVersion ||
        world.bvhStats().builds != 1 || world.bvhStats().refits != 0) return false;
    obj.worldTranslationOffset.x += .1;
    if (!world.updateInstanceTransform(handle, obj.transform, obj.worldTranslationOffset) || !frame(-motion))
        return false;
    shift(.1);
    if (!frame(motion) || !frame(0)) return false;
    shift(90);
    obj.worldTranslationOffset.x += 90;
    if (!world.updateInstanceTransform(handle, obj.transform, obj.worldTranslationOffset) || !frame(0) ||
        world.bvhStats().rebases != 1 || world.bvhStats().refits != 2) return false;
    if (!world.replaceMesh(obj.mesh, mesh) || !frame(0) || world.bvhStats().refits != 3) return false;
    scene::LightDesc point;
    point.type = scene::LightType::Point;
    take(world.addLight(point));
    take(world.addInstance(obj));
    const auto rebuilt = take(world.syncToGpu(32,32));
    if (rebuilt.simpleDirectional || world.bvhStats().builds != 2) return false;
    world.clear();
    const auto cleared = take(world.syncToGpu(32,32));
    return cleared.instanceCount == 0 && !cleared.hasMotion && world.bvhStats().builds == 1;
}

// A white BSDF with a green texture must produce green lighting, not just a
// green denoising guide. This reproduces the error on textured glTF / USD hits.
// Two contexts open at once, with and without validation. Each must keep working while the other
// lives and after it is gone, and leave nothing behind.
bool checkTwoContexts(const std::string& shaderDir) {
    using namespace rayxel;
    std::atomic<int> errors{0};
    auto open = [&](bool validation, neural::NeuralDeviceRequest& request) {
        rhi::DeviceDesc desc{};
        desc.hostDeviceRequest = request.callback();
        desc.applicationName = "RayXel two contexts";
        desc.enableValidation = validation;
        desc.headless = true;
        desc.validationCallback = [&errors](rhi::ValidationSeverity severity, std::string_view message) {
            if (severity != rhi::ValidationSeverity::Error) return;
            ++errors;
            std::fprintf(stderr, "[Contexts] %.*s\n", static_cast<int>(message.size()), message.data());
        };
        return rhi::createVulkanDevice(desc);
    };
    auto draws = [&](rhi::Device& device) {
        scene::Scene world(device);
        render::RenderSession session(device);
        render::RenderSettings settings{};
        settings.width = settings.height = 32;
        std::vector<f32> image;
        if (!scene::populateCornellBoxScene(world) || !session.initialize(shaderDir) ||
            !session.renderStep(world, settings) ||
            !session.readAovRgba32f(render::AovType::Combined, image)) return false;
        double sum = 0;
        for (f32 value : image) sum += value;
        return std::isfinite(sum) && sum > 32 * 32;
    };
    for (auto [first, second] : {std::pair{true, false}, {false, true}, {false, false}}) {
        std::printf("[Contexts] validation %d, then %d\n", first, second);
        std::fflush(stdout);
        neural::NeuralDeviceRequest requests[2];
        auto a = open(first, requests[0]);
        auto b = open(second, requests[1]);
        if (!a || !b) return false;
        auto one = a.takeValue(), two = b.takeValue();
        if (!draws(*one) || !draws(*two) || !draws(*one)) return false;
        if (first) {
            neural::NeuralHub hubs[2];
            if (!hubs[0].initialize(*one, requests[0]) || !hubs[1].initialize(*two, requests[1])) return false;
        }
        two.reset();
        if (!draws(*one)) return false;
        one.reset();
    }
    return errors == 0;
}

bool checkTexturedRestir(rayxel::rhi::Device& device, const std::string& shaderDir) {
    using namespace rayxel;
    using app::rxs::take;
    app::rxs::Textures resources(device);
    resources.sampler = take(device.createSampler({}));
    rhi::TextureDesc texture{};
    texture.extent = {1,1,1};
    texture.format = rhi::Format::RGBA8_UNORM;
    texture.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst;
    resources.maps.push_back(take(device.createTexture(texture)));
    const u8 green[] = {2, 240, 2, 255};
    rhi::TextureMipUpload mip{};
    mip.data = green;
    if (!device.uploadTextureMips(resources.maps.front(), {&mip,1})) return false;
    scene::Scene world(device);
    scene::MaterialDesc mat{};
    mat.baseColor = {1,1,1};
    mat.specularWeight = 0;
    mat.albedoTexIndex = resources.textureIndex(mat, 0);
    scene::MeshDesc mesh;
    mesh.vertices = {{-6,-4,0,0, 0,0,1,0}, {6,-4,0,1, 0,0,1,0}, {0,8,0,.5f, 0,0,1,1}};
    mesh.indices = {0,1,2};
    scene::InstanceDesc instance{};
    instance.mesh = take(world.addMesh(mesh));
    instance.material = take(world.addMaterial(mat));
    take(world.addInstance(instance));
    scene::LightDesc light{};
    light.type = scene::LightType::Directional;
    light.direction = {0,0,-1};
    light.color = {1,1,1};
    light.intensity = 2;
    take(world.addLight(light));
    scene::EnvironmentDesc sky{};
    sky.intensity = 0;
    world.setEnvironment(sky);
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    for (bool pt : {false,true}) {
        render::RenderSettings settings{};
        settings.width = settings.height = 32;
        settings.samplesPerStep = 1;
        settings.maxBounces = 2;
        settings.enableRestir = !pt;
        settings.enableRestirPt = pt;
        std::vector<float> hdr;
        if (!session.renderStep(world, settings) ||
            !session.readAovRgba32f(render::AovType::Combined, hdr)) return false;
        double r=0, g=0, b=0;
        for (size_t i=0; i<hdr.size(); i+=4) {
            r+=hdr[i]; g+=hdr[i+1]; b+=hdr[i+2];
        }
        std::printf("[Test] Textured ReSTIR %s RGB sum %.2f %.2f %.2f\n", pt?"PT":"DI/GI",r,g,b);
        if (!(g>1 && g>4*r && g>4*b)) return false;
    }
    return true;
}

// A plane under one directional light has no noise: the pixel is f(wi, wo) cos(wi) times the light.
// Compare the kernel's CyNM evaluation with the CPU network, then check the OpenPBR fallback.
bool checkNeuralMaterial(rayxel::rhi::Device& device, rayxel::neural::NeuralHub& hub, const std::string& shaderDir) {
    using namespace rayxel;
    using app::rxs::take;
    const auto file = std::filesystem::path(RAYXEL_MODELS_DIR) / "cynm/car-paint.cynm";
    auto asset = cynm::load(file);
    if (!asset.ok()) return false;
    const cynm::CpuNeuralMaterial cpu(asset.value());
    scene::Scene world(device);
    scene::MeshDesc mesh;
    mesh.vertices = {{-2,-2,0, 0, 0,0,1, 0, 1,0,0,1}, {2,-2,0, 1, 0,0,1, 0, 1,0,0,1},
                     {2,2,0, 1, 0,0,1, 1, 1,0,0,1}, {-2,2,0, 0, 0,0,1, 1, 1,0,0,1}};
    mesh.indices = {0,1,2, 0,2,3};
    scene::InstanceDesc item;
    item.mesh = take(world.addMesh(mesh));
    constexpr float tiling = .005f; // the jitter inside a pixel stays within a cell of the pattern
    item.material = take(neural::addNeuralMaterial(world, file.string(), tiling));
    take(world.addInstance(item));
    if (neural::addNeuralMaterial(world, "cynm/missing.cynm", 1.0f)) return false;
    scene::LightDesc light;
    light.type = scene::LightType::Directional;
    light.direction = scene::normalize({-.5f, -.3f, -.9f});
    light.color = {1,1,1};
    light.intensity = 2;
    light.radius = 0;
    take(world.addLight(light));
    scene::EnvironmentDesc sky;
    sky.intensity = 0;
    world.setEnvironment(sky);
    auto cam = world.camera();
    cam.position = {.4, -.3, 3};
    cam.target = {.4, -.3, 0};
    cam.verticalFovDeg = 40;
    world.setCamera(cam);
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    session.setNeuralHub(&hub);
    render::RenderSettings settings;
    settings.width = settings.height = 32;
    settings.maxBounces = 1;
    settings.samplesPerStep = 16; // average the jitter, the highlight is steep
    std::vector<float> net, fallback;
    for (int k = 0; k < 16; ++k)
        if (!session.renderStep(world, settings)) return false;
    if (session.stats().neuralMaterials != 1 || session.stats().accumulatedSamples != 256 ||
        !session.readAovRgba32f(render::AovType::Combined, net)) return false;
    settings.neural.enableMaterials = false;
    if (!session.renderStep(world, settings) || session.stats().neuralMaterials != 0 ||
        session.stats().accumulatedSamples != 16 ||
        !session.readAovRgba32f(render::AovType::Combined, fallback)) return false;
    const auto wi = light.direction * -1.0f;
    const float half = std::tan(20.f * 3.14159265f / 180.f);
    double worst = 0, mean = 0, difference = 0;
    for (int y = 0; y < 32; ++y) for (int x = 0; x < 32; ++x) {
        const float px = .4f + 3 * half * ((x + .5f) / 16 - 1), py = -.3f + 3 * half * (1 - (y + .5f) / 16);
        const auto wo = scene::normalize({.4f - px, -.3f - py, 3});
        // neuralMaterialLod() of the shader: texels of a 512 pattern under this pixel.
        const float distance = 3 / wo.z, pixel = 2 * half * distance / (32 * std::sqrt(wo.z));
        const float lod = std::clamp(std::log2(std::max(pixel * tiling / 4 * 512, 1.f)), 0.f, 3.f);
        const auto f = cpu.evalBrdf({{(px + 2) / 4 * tiling, (py + 2) / 4 * tiling}, lod,
                                     {wi.x, wi.y, wi.z}, {wo.x, wo.y, wo.z}});
        const float expected[] = {f.x, f.y, f.z};
        for (int c = 0; c < 3; ++c) {
            const float want = expected[c] * wi.z * light.intensity, got = net[(y * 32 + x) * 4 + c];
            worst = std::max(worst, double(std::abs(got - want) / std::max(want, .02f)));
            mean += std::abs(got - want) / std::max(want, .02f) / (32 * 32 * 3);
            difference += std::abs(got - fallback[(y * 32 + x) * 4 + c]);
        }
    }
    std::printf("[Test] CyNM kernel against the CPU network: relative error mean %.4f worst %.4f\n", mean, worst);
    return mean < .01 && worst < .04 && difference > 1; // the pixel jitter moves the texture lookup a little
}

// Every estimator integrates the same light. Compare the mean radiance of each one with plain path
// tracing in a scene that has all the light types, glass, an emissive object, a light without
// shadows and a sheet that lets part of the light through without bending it.
bool checkIntegrators(rayxel::rhi::Device& device, rayxel::neural::NeuralHub& hub, const std::string& shaderDir) {
    using namespace rayxel;
    using app::rxs::take;
    using Aov = render::AovType;
    constexpr u32 W = 160, H = 90;
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    session.setNeuralHub(&hub);
    if (!hub.setSceneBounds({-2.2f, -.2f, -2.2f}, {2.2f, 4.2f, 2.2f})) return false;
    auto build = [&](scene::Scene& world, float sheetTransmission) {
        auto add = [&](const scene::MeshDesc& mesh, const scene::MaterialDesc& mat, scene::Vec3d at) {
            scene::InstanceDesc item;
            item.mesh = take(world.addMesh(mesh));
            item.material = take(world.addMaterial(mat));
            item.worldTranslationOffset = at;
            take(world.addInstance(item));
        };
        scene::MaterialDesc matte;
        matte.baseColor = {.7f, .6f, .5f};
        matte.roughness = .8f;
        add(scene::makeQuadMesh({0,0,0}, {4,0,0}, {0,0,-4}, {0,1,0}), matte, {});
        matte.baseColor = {.4f, .6f, .8f};
        add(scene::makeQuadMesh({0,2,-2}, {4,0,0}, {0,4,0}, {0,0,1}), matte, {});
        scene::MaterialDesc glass;
        glass.roughness = .02f;
        glass.transmissionWeight = 1;
        glass.transmissionColor = {.9f, .6f, .3f};
        glass.baseColor = {1,1,1};
        add(scene::makeUvSphereMesh(.4f), glass, {-.9, .45, -.3});
        scene::MaterialDesc metal;
        metal.metallic = 1;
        metal.roughness = .25f;
        add(scene::makeUvSphereMesh(.4f), metal, {.9, .45, -.6});
        scene::MaterialDesc lamp;
        lamp.baseColor = {0,0,0};
        lamp.emissionColor = {3, 2, 1};
        lamp.emissionStrength = 1;
        add(scene::makeBoxMesh({.12f,.12f,.12f}), lamp, {.2, .3, .3});
        if (sheetTransmission > 0) {
            scene::MaterialDesc sheet;
            sheet.straightTransmission = true;
            sheet.specularWeight = 0;
            sheet.baseColor = {.3f, .3f, .3f};
            sheet.transmissionWeight = sheetTransmission;
            sheet.transmissionColor = {1,1,1};
            add(scene::makeQuadMesh({0,1.3f,0}, {3,0,0}, {0,0,-3}, {0,1,0}), sheet, {});
            add(scene::makeQuadMesh({0,1,1.2f}, {4,0,0}, {0,3,0}, {0,0,1}), sheet, {});
        }
        scene::LightDesc light;
        light.type = scene::LightType::AreaRect;
        light.position = {0, 2.2, 0};
        light.direction = {0, -1, 0};
        light.width = light.height = .7f;
        light.intensity = 6;
        take(world.addLight(light));
        light.type = scene::LightType::Point;
        light.position = {-1.2, 1.7, .4};
        light.radius = .15f;
        light.intensity = 1.5f;
        take(world.addLight(light));
        light.type = scene::LightType::Directional;
        light.direction = scene::normalize({.4f, -1, -.5f});
        light.radius = 0;
        light.intensity = .4f;
        take(world.addLight(light));
        light.type = scene::LightType::AreaRect;
        light.position = {1.5, 1.8, .5};
        light.direction = scene::normalize({-1, -.6f, -.4f});
        light.width = light.height = .5f;
        light.intensity = 2;
        light.castShadows = false;
        take(world.addLight(light));
        scene::EnvironmentDesc sky;
        sky.intensity = .15f;
        world.setEnvironment(sky);
        auto cam = world.camera();
        cam.position = {0, 1.1, 3.4};
        cam.target = {0, .8, 0};
        cam.verticalFovDeg = 45;
        world.setCamera(cam);
    };
    auto mean = [&](scene::Scene& world, render::RenderSettings s, u32 warmUp, u32 frames, bool progressive,
                    std::vector<double>& image) {
        s.width = W;
        s.height = H;
        image.assign(W * H * 3, 0);
        std::vector<float> pixels;
        for (u32 f = 0; f < warmUp + frames; ++f) {
            s.resetAccumulation = f == 0 || f == warmUp;
            if (progressive) s.neural.freezeWeights = f >= warmUp && warmUp;
            if (auto st = session.renderStep(world, s); !st) {
                std::fprintf(stderr, "%s\n", st.message.c_str());
                return -1.;
            }
            if (f < warmUp || (progressive && f + 1 < warmUp + frames)) continue;
            if (!session.readAovRgba32f(Aov::RawCombined, pixels)) return -1.;
            for (size_t i = 0; i < image.size(); ++i) image[i] += pixels[i / 3 * 4 + i % 3] / (progressive ? 1 : frames);
        }
        double sum = 0;
        for (double v : image) sum += v;
        return sum / double(image.size());
    };
    bool good = true;
    std::vector<double> reference, image;
    auto report = [&](const char* name, double value, double want, double limit) {
        double worst = 0; // 10 x 10 pixel blocks, against the noise and local errors that cancel out
        int at = 0;
        for (u32 by = 0; by < H / 10; ++by) for (u32 bx = 0; bx < W / 10; ++bx) {
            double a = 0, b = 0;
            for (u32 i = 0; i < 300; ++i) {
                const size_t j = ((by * 10 + i / 30) * W + bx * 10 + i % 30 / 3) * 3 + i % 3;
                a += image[j];
                b += reference[j];
            }
            if (std::abs(a / b - 1) > std::abs(worst)) worst = a / b - 1, at = int(by * 100 + bx);
        }
        const double error = value / want - 1;
        std::printf("[Test] %-28s mean %.5f, error %+.2f %% (limit %.1f), worst block %+.1f %% at %d\n", name, value,
                    100 * error, limit, 100 * worst, at);
        good &= value > 0 && std::abs(error) * 100 < limit;
    };
    for (float sheet : {0.f, 1.f, .6f}) {
        scene::Scene world(device);
        build(world, sheet);
        render::RenderSettings plain;
        plain.maxBounces = 6;
        plain.samplesPerStep = 16;
        if (sheet != 1) std::printf("[Test] Integrators, sheet transmission %.1f\n", sheet);
        if (sheet == 1) { // invisible sheets change nothing
            const double want = [&] { double v = 0; for (double p : reference) v += p; return v / double(reference.size()); }();
            report("transparent sheets", mean(world, plain, 0, 96, true, image), want, .6);
            continue;
        }
        const double want = mean(world, plain, 0, 256, true, reference);
        auto neural = plain;
        neural.neural.trainStride = 4;
        neural.neural.enableNvc = true;
        report("CyNVC light choice", mean(world, neural, 32, 96, true, image), want, .6);
        neural.neural.enableNvc = false;
        neural.neural.enableNpg = true;
        report("CyNPG guiding", mean(world, neural, 32, 96, true, image), want, .6);
        neural.neural.enableNpg = false;
        neural.neural.enableNrc = true;
        report("CyNRC cache", mean(world, neural, 160, 96, true, image), want, 5);
        neural.neural.enableNrc = false;
        neural.neural.enableNcc = true;
        report("CyNCC caustics", mean(world, neural, 160, 96, true, image), want, 5);
        auto replay = plain;
        replay.samplesPerStep = 1;
        replay.enableRestir = replay.enableRestirPt = replay.ptMis = true;
        report("ReSTIR PT", mean(world, replay, 16, 256, false, image), want, 2);
        plain.maxBounces = 2;
        const double direct = mean(world, plain, 0, 256, true, reference);
        replay.enableRestirPt = replay.ptMis = false;
        replay.maxBounces = 2;
        report("ReSTIR DI + GI", mean(world, replay, 16, 256, false, image), direct, 5);
        if (sheet == 0) {
            plain.maxBounces = 6;
            if (mean(world, plain, 0, 256, true, reference) < 0) return false;
        }
    }
    return good;
}

// An HDRI with a sun, found by chance or aimed at with its table. Both ways give the same image, whatever is in
// front of the sky, and the second one with much less noise. Parts 0 to 2: one scene each, 3: caches and guiding,
// 4 to 6: the ReSTIR modes in the three scenes.
bool checkSky(rayxel::rhi::Device& device, rayxel::neural::NeuralHub* hub, const std::string& shaderDir, int part = -1) {
    using namespace rayxel;
    using app::rxs::take;
    constexpr u32 W = 160, H = 90, skyW = 512, skyH = 256;
    const auto toHalf = [](float v) { // positive and in range
        int e = 0;
        const float m = std::frexp(v, &e);
        return v < 6.2e-5f ? u16(v * 16777216.f) : u16(((e + 14) << 10) + int((m * 2 - 1) * 1024));
    };
    const auto picture = [&](float sunRadius, float sunRadiance) {
        const auto sun = scene::normalize({.5f, .8f, .55f});
        std::vector<u8> stream(12 + skyW * skyH * 8);
        const u32 head[] = {0x33445852u, skyW, skyH};
        std::memcpy(stream.data(), head, sizeof(head));
        for (u32 y = 0; y < skyH; ++y) for (u32 x = 0; x < skyW; ++x) {
            const float theta = 3.14159265f * (y + .5f) / skyH, phi = 6.2831853f * ((x + .5f) / skyW - .5f);
            const scene::Vec3f d{std::cos(phi) * std::sin(theta), std::cos(theta), std::sin(phi) * std::sin(theta)};
            const float inside = scene::dot(d, sun) > std::cos(sunRadius) ? sunRadiance : 0;
            const float up = std::max(d.y, 0.f);
            const u16 texel[] = {toHalf(.5f - .3f * up + inside), toHalf(.5f - .2f * up + inside * .9f),
                                 toHalf(.6f + inside * .7f), toHalf(0.f)};
            std::memcpy(stream.data() + 12 + (size_t(y) * skyW + x) * 8, texel, 8);
        }
        return stream;
    };
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    if (hub) {
        session.setNeuralHub(hub);
        if (!hub->setSceneBounds({-2.2f, -.2f, -2.2f}, {2.2f, 4.2f, 2.2f})) return false;
    }
    const auto build = [&](scene::Scene& world, bool lamps) {
        auto add = [&](const scene::MeshDesc& mesh, const scene::MaterialDesc& mat, scene::Vec3d at) {
            scene::InstanceDesc item;
            item.mesh = take(world.addMesh(mesh));
            item.material = take(world.addMaterial(mat));
            item.worldTranslationOffset = at;
            take(world.addInstance(item));
        };
        scene::MaterialDesc matte;
        matte.baseColor = {.7f, .6f, .5f};
        matte.roughness = .8f;
        add(scene::makeQuadMesh({0,0,0}, {5,0,0}, {0,0,-5}, {0,1,0}), matte, {});
        matte.baseColor = {.4f, .6f, .8f};
        add(scene::makeBoxMesh({.3f,.7f,.3f}), matte, {.1, .7, -.9});
        scene::MaterialDesc glass;
        glass.roughness = .15f;
        glass.transmissionWeight = 1;
        glass.transmissionColor = glass.baseColor = {1,1,1};
        add(scene::makeUvSphereMesh(.4f), glass, {-.9, .45, -.3});
        scene::MaterialDesc metal;
        metal.metallic = 1;
        metal.roughness = .3f;
        add(scene::makeUvSphereMesh(.4f), metal, {.9, .45, -.6});
        if (lamps) {
            scene::MaterialDesc sheet;
            sheet.straightTransmission = true;
            sheet.specularWeight = 0;
            sheet.baseColor = {.3f, .3f, .3f};
            sheet.transmissionWeight = .6f;
            sheet.transmissionColor = {1,1,1};
            add(scene::makeQuadMesh({-.6f,1.3f,0}, {1.6f,0,0}, {0,0,-3}, {0,1,0}), sheet, {});
            scene::LightDesc light;
            light.type = scene::LightType::AreaRect; // hides the sun from a part of the floor
            light.position = {1.1, 1.9, .9};
            light.direction = {0, -1, 0};
            light.width = light.height = 1.1f;
            light.intensity = .8f;
            take(world.addLight(light));
            light.type = scene::LightType::Point;
            light.position = {-1.2, 1.7, .4};
            light.radius = .15f;
            take(world.addLight(light));
        }
        auto cam = world.camera();
        cam.position = {0, 1.3, 3.4};
        cam.target = {0, .6, 0};
        cam.verticalFovDeg = 45;
        world.setCamera(cam);
    };
    const auto mean = [&](scene::Scene& world, render::RenderSettings s, u32 warmUp, u32 frames, bool progressive,
                          std::vector<double>& image) {
        s.width = W;
        s.height = H;
        image.assign(W * H * 3, 0);
        std::vector<float> pixels;
        for (u32 f = 0; f < warmUp + frames; ++f) {
            s.resetAccumulation = f == 0 || f == warmUp;
            if (progressive) s.neural.freezeWeights = f >= warmUp && warmUp;
            if (auto st = session.renderStep(world, s); !st) {
                std::fprintf(stderr, "%s\n", st.message.c_str());
                return -1.;
            }
            if (f < warmUp || (progressive && f + 1 < warmUp + frames)) continue;
            if (!session.readAovRgba32f(render::AovType::RawCombined, pixels)) return -1.;
            for (size_t i = 0; i < image.size(); ++i) image[i] += pixels[i / 3 * 4 + i % 3] / (progressive ? 1 : frames);
        }
        double sum = 0;
        for (double v : image) sum += v;
        return sum / double(image.size());
    };
    // Root mean square distance to the reference, without its brightest hundredth, relative to the mean.
    const auto noise = [](const std::vector<double>& a, const std::vector<double>& b, double level) {
        std::vector<double> square(a.size());
        for (size_t i = 0; i < a.size(); ++i) square[i] = (a[i] - b[i]) * (a[i] - b[i]);
        std::sort(square.begin(), square.end());
        double sum = 0;
        for (size_t i = 0; i < square.size() * 99 / 100; ++i) sum += square[i];
        return 100 * std::sqrt(sum / double(square.size())) / level;
    };
    bool good = true;
    std::vector<double> chance, aimed, few;
    const auto report = [&](const char* name, double value, double want, double limit) {
        double worst = 0; // 10 x 10 pixel blocks
        int at = 0;
        for (u32 by = 0; by < H / 10; ++by) for (u32 bx = 0; bx < W / 10; ++bx) {
            double a = 0, b = 0;
            for (u32 i = 0; i < 300; ++i) {
                const size_t j = ((by * 10 + i / 30) * W + bx * 10 + i % 30 / 3) * 3 + i % 3;
                a += aimed[j];
                b += chance[j];
            }
            if (std::abs(a / b - 1) > std::abs(worst)) worst = a / b - 1, at = int(by * 100 + bx);
        }
        const double error = value / want - 1;
        std::printf("[Test] HDRI %-26s mean %.5f, error %+.2f %% (limit %.1f), worst block %+.1f %% at %d\n", name, value,
                    100 * error, limit, 100 * worst, at);
        good &= value > 0 && std::abs(error) * 100 < limit;
    };
    const char* names[] = {"sky alone", "sky, lamps and sheet", "sky with near clouds"};
    for (int kind = 0; kind < 3; ++kind) {
        if (part >= 0 && kind != (part == 3 ? 1 : part % 4)) continue;
        app::rxs::Textures resources(device);
        const auto stream = picture(.09f, 160); // wide enough for the paths that find it by chance to converge
        app::rxs::Reader reader{std::span<const u8>(stream)};
        auto sky = resources.readSky(reader);
        const auto table = sky.hdriSampling;
        if (!table) return false;
        sky.rotationRad = .4f;
        sky.hdriLightingScale = {1, .9f, .8f};
        if (kind == 2) sky.capturePosition = {2, .5f, 1}, sky.cloudBase = 3, sky.cloudThickness = 2;
        scene::Scene world(device);
        build(world, kind == 1);
        render::RenderSettings plain;
        plain.maxBounces = 4;
        plain.samplesPerStep = 16;
        const auto aim = [&](bool on) {
            sky.hdriSampling = on ? table : nullptr;
            world.setEnvironment(sky);
        };
        aim(false);
        const double want = mean(world, plain, 0, 384, true, chance);
        const auto compare = [&](const char* name, render::RenderSettings s2, u32 warmUp, bool progressive, double level) {
            aim(false);
            if (mean(world, s2, warmUp, 1, progressive, few) < 0) return false;
            const double before = noise(few, chance, level);
            aim(true);
            if (mean(world, s2, warmUp, 1, progressive, few) < 0) return false;
            const double after = noise(few, chance, level);
            std::printf("[Test] HDRI noise, %s: %.1f %% by chance, %.1f %% aimed\n", name, before, after);
            return after < .7 * before;
        };
        if (part < 3) {
            good &= compare("16 samples", plain, 0, true, want);
            report(names[kind], mean(world, plain, 0, 128, true, aimed), want, .6);
        }
        aim(true);
        if (hub && kind == 1 && (part < 0 || part == 3)) {
            auto neural = plain;
            neural.neural.trainStride = 4;
            neural.neural.enableNpg = true;
            report("CyNPG guiding", mean(world, neural, 32, 96, true, aimed), want, .8);
            neural.neural.enableNpg = false;
            neural.neural.enableNrc = true;
            report("CyNRC cache", mean(world, neural, 160, 96, true, aimed), want, 5);
            neural.neural.enableNrc = false;
            neural.neural.enableNcc = true;
            report("CyNCC caustics", mean(world, neural, 160, 96, true, aimed), want, 5);
        }
        if (part >= 0 && part < 4) continue;
        auto replay = plain;
        replay.samplesPerStep = 1;
        replay.enableRestir = replay.enableRestirPt = true;
        for (bool twoWay : {false, true}) {
            replay.ptMis = twoWay;
            report(twoWay ? "ReSTIR PT, two-way lights" : "ReSTIR PT", mean(world, replay, 16, 256, false, aimed), want, 2);
        }
        good &= compare("one frame of ReSTIR PT", replay, 16, false, want);
        plain.maxBounces = replay.maxBounces = 2;
        replay.enableRestirPt = replay.ptMis = false;
        aim(false);
        const double direct = mean(world, plain, 0, 384, true, chance);
        aim(true);
        // The bounce of this mode stops at the sheet: behind it, only the bright parts of the sky are found.
        report("ReSTIR DI + GI", mean(world, replay, 16, 256, false, aimed), direct, kind == 1 ? 8 : 3);
        good &= compare("one frame of ReSTIR DI + GI", replay, 16, false, direct);
    }
    // A sky with little contrast has no table, and neither has one whose pixels are missing.
    const auto gradient = picture(.7f, .3f), glow = picture(.7f, .8f);
    good &= !scene::makeSkySampling(std::span<const u8>(gradient).subspan(12), skyW, skyH);
    good &= !!scene::makeSkySampling(std::span<const u8>(glow).subspan(12), skyW, skyH);
    good &= !scene::makeSkySampling({}, skyW, skyH);
    return good;
}

// Triangle materials replace the one of the instance, also for the rays that test transparency. Half of a
// quad in front of a lit wall is a clear sheet: the light must reach the wall behind that half.
bool checkTriangleMaterials(rayxel::rhi::Device& device, const std::string& shaderDir) {
    using namespace rayxel;
    using app::rxs::take;
    scene::Scene world(device);
    scene::MaterialDesc matte, sheet;
    matte.baseColor = {.8f, .8f, .8f};
    sheet.straightTransmission = true;
    sheet.specularWeight = 0;
    sheet.transmissionWeight = 1;
    auto black = matte;
    black.baseColor = {0, 0, 0};
    black.specularWeight = 0;
    const auto wall = take(world.addMaterial(matte)), dark = take(world.addMaterial(black));
    const auto clear = take(world.addMaterial(sheet));
    scene::InstanceDesc item;
    item.mesh = take(world.addMesh(scene::makeQuadMesh({0,0,-1}, {8,0,0}, {0,8,0}, {0,0,1})));
    item.material = wall;
    take(world.addInstance(item));
    auto front = scene::makeQuadMesh({0,0,0}, {8,0,0}, {0,8,0}, {0,0,1});
    front.triangleMaterials = {dark.index, clear.index};
    item.mesh = take(world.addMesh(front));
    item.material = dark;
    take(world.addInstance(item));
    scene::LightDesc sun;
    sun.type = scene::LightType::Directional;
    sun.direction = {0, 0, -1};
    sun.color = {1, 1, 1};
    sun.intensity = 3;
    sun.radius = 0;
    take(world.addLight(sun));
    scene::EnvironmentDesc sky;
    sky.intensity = 0;
    world.setEnvironment(sky);
    auto cam = world.camera();
    cam.position = {0, 0, 3};
    cam.target = {0, 0, 0};
    world.setCamera(cam);
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    render::RenderSettings settings;
    settings.width = settings.height = 32;
    settings.maxBounces = 2;
    settings.samplesPerStep = 4;
    std::vector<float> pixels;
    if (!session.renderStep(world, settings) || !session.readAovRgba32f(render::AovType::RawCombined, pixels)) return false;
    int lit = 0;
    for (int i = 0; i < 32 * 32; ++i) lit += pixels[i * 4] > .2f;
    front.triangleMaterials = {dark.index, 99u}; // no such material
    const bool refused = !world.replaceMesh(item.mesh, front) || !world.syncToGpu(32, 32);
    std::printf("[Test] Triangle materials: %d of 1024 pixels lit through the sheet, missing material refused=%d\n", lit, refused);
    return lit > 400 && lit < 624 && refused;
}

// The light choice draws a few candidates and keeps one by its estimated contribution. The image of
// many lights must stay the sum of the images of each light alone, where nothing is chosen.
bool checkLightChoice(rayxel::rhi::Device& device, const std::string& shaderDir) {
    using namespace rayxel;
    using app::rxs::take;
    constexpr u32 W = 64, H = 64, kLights = 24;
    render::RenderSession session(device);
    if (!session.initialize(shaderDir)) return false;
    auto render = [&](u32 first, u32 count, u32 steps, std::vector<double>& image) {
        scene::Scene world(device);
        scene::MaterialDesc matte;
        matte.roughness = .5f;
        auto add = [&](const scene::MeshDesc& mesh) {
            scene::InstanceDesc item;
            item.mesh = take(world.addMesh(mesh));
            item.material = take(world.addMaterial(matte));
            take(world.addInstance(item));
        };
        add(scene::makeQuadMesh({0,0,0}, {6,0,0}, {0,0,-6}, {0,1,0}));
        add(scene::makeQuadMesh({0,1.5f,-3}, {6,0,0}, {0,3,0}, {0,0,1}));
        add(scene::makeQuadMesh({0,.4f,.6f}, {.8f,0,0}, {0,0,-.8f}, {0,1,0}));
        for (u32 i = first; i < first + count; ++i) {
            scene::LightDesc l;
            l.position = {-2.5 + (i % 6), .5 + (i % 4) * .4, -2.4 + (i / 6) * 1.3};
            l.color = {i % 3 == 0 ? 1.f : .4f, i % 3 == 1 ? 1.f : .4f, i % 3 == 2 ? 1.f : .4f};
            l.intensity = .05f + (i % 5) * .15f;
            l.direction = scene::normalize({.3f, i % 2 ? -1.f : 1.f, -.2f});
            const u32 kind = i % 5;
            if (kind == 0) l.type = scene::LightType::Point, l.radius = 0;
            if (kind == 1) l.type = scene::LightType::Point, l.radius = .12f;
            if (kind == 2) l.type = scene::LightType::Spot, l.radius = 0, l.direction = {0,-1,0}, l.spotInnerCos = .9f, l.spotOuterCos = .6f, l.attenuationRadius = 3;
            if (kind == 3) l.type = scene::LightType::AreaRect, l.width = .6f, l.height = .3f, l.intensity *= 4, l.twoSided = i % 2;
            if (kind == 4) l.type = scene::LightType::Directional, l.direction = scene::normalize({-.3f, -1.f, -.5f}), l.intensity *= .1f;
            l.visibleToCamera = false; // seen directly, a light hides the ones behind it
            take(world.addLight(l));
        }
        scene::EnvironmentDesc sky;
        sky.intensity = 0;
        world.setEnvironment(sky);
        auto cam = world.camera();
        cam.position = {0, 1.6, 4.5};
        cam.target = {0, .7, 0};
        cam.verticalFovDeg = 50;
        world.setCamera(cam);
        render::RenderSettings s;
        s.width = W;
        s.height = H;
        s.maxBounces = 1;
        s.samplesPerStep = 16;
        for (u32 k = 0; k < steps; ++k) {
            s.resetAccumulation = k == 0;
            if (!session.renderStep(world, s)) return false;
        }
        std::vector<float> pixels;
        if (!session.readAovRgba32f(render::AovType::RawCombined, pixels)) return false;
        image.resize(W * H * 3);
        for (size_t i = 0; i < image.size(); ++i) image[i] = pixels[i / 3 * 4 + i % 3];
        return true;
    };
    std::vector<double> sum(W * H * 3, 0), one, all, noisy;
    for (u32 i = 0; i < kLights; ++i) {
        if (!render(i, 1, 8, one)) return false;
        for (size_t k = 0; k < sum.size(); ++k) sum[k] += one[k];
    }
    if (!render(0, kLights, 128, all) || !render(0, kLights, 1, noisy)) return false;
    double want = 0, got = 0, square = 0, worst = 0;
    for (size_t k = 0; k < sum.size(); ++k) {
        want += sum[k];
        got += all[k];
        square += (noisy[k] - all[k]) * (noisy[k] - all[k]);
    }
    for (u32 b = 0; b < 64; ++b) { // 8 x 8 pixel blocks
        double a = 0, c = 0;
        for (u32 i = 0; i < 192; ++i) {
            const size_t k = ((b / 8 * 8 + i / 24) * W + b % 8 * 8 + i % 24 / 3) * 3 + i % 3;
            a += all[k];
            c += sum[k];
        }
        if (c > 0) worst = std::max(worst, std::abs(a / c - 1));
    }
    const double error = got / want - 1;
    std::printf("[Test] Light choice among %u: mean %.5f, error %+.2f %%, worst block %.1f %%, noise at 16 spp %.1f %%\n",
                kLights, got / double(sum.size()), 100 * error, 100 * worst,
                100 * std::sqrt(square / double(sum.size())) / (got / double(sum.size())));
    return std::abs(error) < .01 && worst < .05;
}

} // namespace

int main(int argc, char** argv) {
    using rayxel::render::fittedRenderArea;
    static_assert(fittedRenderArea({1920, 1080}, {640, 640}) == rayxel::Rect2D{{0, 140}, {640, 360}});
    static_assert(fittedRenderArea({2048, 2048}, {1280, 720}) == rayxel::Rect2D{{280, 0}, {720, 720}});
    static_assert(fittedRenderArea({3840, 2160}, {641, 481}) == rayxel::Rect2D{{0, 60}, {641, 361}});
    static_assert(fittedRenderArea({3840, 2160}, {1, 1}).extent == rayxel::Extent2D{1, 1});
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using rayxel::render::RenderMode;
    {
        using Meter = rayxel::app::FrameMeter;
        using namespace std::chrono;
        Meter meter;
        Meter::Clock::time_point start{};
        meter.present(start, 900.0, false);
        // 4 ms to render but 30 real frames per second. Five extra CyNFI
        // presentations in half a second bring the presented rate to 40.
        for (int i = 1; i <= 15; ++i)
            meter.present(start + microseconds(500000*i/15), 4.0, i % 3 == 0);
        if (meter.renderMs != 4 || meter.renderFps != 30 || meter.presentFps != 40)
            return checkFail("Render time, limiter or CyNFI presentation accounting");
        char label[96]{};
        meter.format(label, true, false, 0);
        if (std::string_view(label) != "4.00 ms | 40.0 FPS (30.0 rendus) | ")
            return checkFail("Unexpected CyNFI counters");
        meter.reset();
        meter.present(start + seconds(10), 3.0, false);
        meter.present(start + seconds(10) + milliseconds(500), 2.0, false);
        if (meter.renderMs != 2 || meter.renderFps != 2 || meter.presentFps != 2)
            return checkFail("Frame statistics leaked across pause or reset");
        meter.format(label, false, false, 0);
        if (*label) return checkFail("Hidden FPS display");
        meter.format(label, true, true, 127.5);
        if (std::string_view(label) != "127.5 ms total | 0 FPS | ")
            return checkFail("Final render should be idle");
        std::puts("[PASS] Frame time, presentation FPS, interpolation, pause and final render");
    }
    for (auto name : RenderMode::presets) {
        auto m = RenderMode::preset(name);
        if (!m || !m.value().validate()) return checkFail("Invalid built-in preset");
    }
    const auto modFile = std::filesystem::temp_directory_path() /
        ("rayxel_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".rxmod");
    auto mod = RenderMode::preset("realtime-pt").takeValue();
    mod.settings.neural.nkpFast = true;
    mod.settings.ptCandidates = 2u;
    mod.settings.ptMis = mod.settings.randomWalkSss = true;
    mod.settings.indirectClamp = 8.0f;
    if (!mod.saveMod(modFile) || mod.saveMod(modFile)) return checkFail("Mod creation or overwrite");
    auto loaded = RenderMode::loadMod(modFile);
    if (!loaded || loaded.value().pipeline() != mod.pipeline() || !loaded.value().settings.stabilize ||
        !loaded.value().settings.neural.nkpUpscale || !loaded.value().settings.neural.nkpFast)
        return checkFail("Fast CyNKP mod round trip");
    const auto& pt = loaded.value().settings;
    if (pt.ptCandidates != 2u || !pt.ptMis || !pt.randomWalkSss || pt.indirectClamp != 8.0f)
        return checkFail("ReSTIR PT quality settings did not round trip");
    std::ofstream(modFile) << "preset=realtime-pt\npt_candidates=2\npt_mis=1\nnrc_bounce=3\n"
                              "modules=nrc,npg,nvc,ncc,bssrdf,upscale,3dgne-model,nfi\n";
    loaded = RenderMode::loadMod(modFile);
    if (!loaded || loaded.value().pipeline() != rayxel::render::Pipeline::RestirPt)
        return checkFail("Neural PT mod");
    std::filesystem::remove(modFile);
    if (!loaded.value().saveMod(modFile)) return checkFail("Saving neural PT mod");
    loaded = RenderMode::loadMod(modFile);
    if (!loaded) return checkFail("Loading saved neural PT mod");
    auto hybrid = loaded.takeValue();
    const auto& transport = hybrid.settings.neural;
    auto allEnabled = [&]() {
        return transport.enableNrc && transport.enableNpg && transport.enableNvc &&
               transport.enableNcc && transport.enableBssrdf && transport.enableNkp &&
               transport.nkpUpscale && transport.enable3dgne && transport.enableNfi;
    };
    if (!allEnabled() || transport.nrcCacheBounce != 3u || !hybrid.settings.ptMis ||
        hybrid.settings.ptCandidates != 2u) return checkFail("Neural PT round trip");
    hybrid.selectPipeline(rayxel::render::Pipeline::Wavefront);
    hybrid.selectPipeline(rayxel::render::Pipeline::RestirPt);
    if (!hybrid.validate() || !allEnabled()) return checkFail("Switching to PT dropped neural transport");
    hybrid.selectPipeline(rayxel::render::Pipeline::RestirDiGi);
    if (!hybrid.validate() || transport.enableNrc || transport.enableNpg || transport.enableNvc ||
        transport.enableNcc || transport.enableBssrdf || !transport.enableNkp || !transport.enableNfi)
        return checkFail("DI/GI transport compatibility");
    for (auto bad : {"preset=realtime-pt\nmodules=walk,bssrdf", "preset=realtime-pt\npt_candidates=0", "preset=realtime-pt\npt_candidates=5",
                     "preset=realtime\npt_mis=1", "preset=realtime\nmodules=walk", "preset=neural\nnrc_bounce=0"}) {
        std::ofstream(modFile) << bad;
        if (RenderMode::loadMod(modFile)) return checkFail("Invalid PT or NRC option accepted");
    }
    std::ofstream(modFile) << "preset=neural\nnrc_bounce=4\nmodules=nrc,nkp,walk\n";
    loaded = RenderMode::loadMod(modFile);
    if (!loaded || loaded.value().settings.neural.nrcCacheBounce != 4u)
        return checkFail("NRC threshold reset by module list");
    std::filesystem::remove(modFile);
    if (!loaded.value().saveMod(modFile)) return checkFail("Saving NRC threshold");
    loaded = RenderMode::loadMod(modFile);
    if (!loaded || loaded.value().settings.neural.nrcCacheBounce != 4u)
        return checkFail("NRC threshold round trip");
    std::ofstream(modFile) << "preset=neural\nmodules=nkp,oidn-idle\n";
    loaded = RenderMode::loadMod(modFile);
    if (!loaded || !loaded.value().oidnIdle || loaded.value().oidn) return checkFail("Idle OIDN mod");
    std::filesystem::remove(modFile);
    if (!loaded.value().saveMod(modFile)) return checkFail("Saving idle OIDN mod");
    loaded = RenderMode::loadMod(modFile);
    if (!loaded || !loaded.value().oidnIdle) return checkFail("Idle OIDN round trip");
    for (auto bad : {"preset=neural\nmodules=upscale,oidn-idle", "preset=realtime-pt\nmodules=oidn-idle",
                     "preset=quality\nmodules=oidn-idle"}) {
        std::ofstream(modFile) << bad;
        if (RenderMode::loadMod(modFile)) return checkFail("Incompatible idle OIDN accepted");
    }
    if (rayxel::render::RenderSession::hasOidn()) {
        std::ofstream(modFile) << "preset=balanced\nmodules=oidn-fast,walk\n";
        loaded = RenderMode::loadMod(modFile);
        if (!loaded || !loaded.value().oidnFast || !loaded.value().oidn) return checkFail("Fast OIDN mod");
        std::filesystem::remove(modFile);
        if (!loaded.value().saveMod(modFile)) return checkFail("Saving fast OIDN mod");
        loaded = RenderMode::loadMod(modFile);
        if (!loaded || !loaded.value().oidnFast || !loaded.value().oidn) return checkFail("Fast OIDN round trip");
    }
    std::ofstream(modFile) << "preset=realtime\nmodules=nrc,nkp\n";
    if (RenderMode::loadMod(modFile)) return checkFail("Incompatible module accepted");
    std::filesystem::remove(modFile);
    {
        using rayxel::render::Pipeline;
        auto mode = RenderMode::preset("cyndl").takeValue();
        mode.settings.ndlScale = 4;
        mode.settings.ndl.model = rayxel::neural::NdlModel::Ultra;
        mode.settings.ndl.temporal = false;
        mode.settings.ndl.points = 2049;
        mode.settings.ndl.spp = 7;
        mode.settings.ndl.steps = 1;
        if (mode.pipeline() != Pipeline::CyNdl || !mode.saveMod(modFile))
            return checkFail("Saving CyNDL mode");
        loaded = RenderMode::loadMod(modFile);
        if (!loaded || loaded.value().pipeline() != Pipeline::CyNdl ||
            loaded.value().settings.ndlScale != 4 || !loaded.value().settings.randomWalkSss ||
            loaded.value().settings.ndl.model != rayxel::neural::NdlModel::Ultra ||
            loaded.value().settings.ndl.points != 2049 || loaded.value().settings.ndl.spp != 7 ||
            loaded.value().settings.ndl.temporal || loaded.value().settings.ndl.steps != 1)
            return checkFail("CyNDL mod round trip");
        for (auto bad : {"modules=nkp", "modules=nrc", "ndl_scale=3", "pt_mis=1", "ndl_spp=0",
                         "ndl_temporal=2", "ndl_spp=33", "ndl_points=16385", "ndl_spp=4.5", "ndl_steps=3", "ndl_model=unknown"}) {
            std::ofstream(modFile) << "preset=cyndl\n" << bad << "\n";
            if (RenderMode::loadMod(modFile)) return checkFail("Invalid CyNDL mod accepted");
        }
        std::filesystem::remove(modFile);
        mode = RenderMode::preset("realtime-pt").takeValue();
        mode.selectPipeline(Pipeline::CyNdl);
        if (!mode.validate() || mode.settings.neural.enableNkp || mode.settings.enableRestirPt)
            return checkFail("Switching from ReSTIR PT to CyNDL");
        mode.selectPipeline(Pipeline::Wavefront);
        if (!mode.validate() || mode.pipeline() != Pipeline::Wavefront)
            return checkFail("Leaving CyNDL");
    }
    if (argc == 2 && std::string_view(argv[1]) == "--modes-only") {
        std::puts("[PASS] Presets, CyNDL and fast denoiser mod round trips");
        return 0;
    }
    std::string shaderDir;
    if (argc == 3 && std::string_view(argv[2]) == "--integrators") {
        rayxel::rhi::DeviceDesc dd{};
        dd.headless = true;
        rayxel::neural::NeuralDeviceRequest request{};
        dd.hostDeviceRequest = request.callback();
        auto device = rayxel::rhi::createVulkanDevice(dd);
        if (!device) return 77;
        auto gpu = device.takeValue();
        rayxel::neural::NeuralHub hub;
        if (auto st = hub.initialize(*gpu, request, {-2.2f, -.2f, -2.2f}, {2.2f, 4.2f, 2.2f}); !st) return checkFail(st.message.c_str());
        return checkIntegrators(*gpu, hub, argv[1]) ? 0 : checkFail("Integrators disagree");
    }
    if (argc == 3 && std::string_view(argv[2]) == "--lights") {
        rayxel::rhi::DeviceDesc dd{};
        dd.headless = true;
        auto device = rayxel::rhi::createVulkanDevice(dd);
        if (!device) return 77;
        if (!checkTriangleMaterials(*device.value(), argv[1])) return checkFail("Triangle materials");
        return checkLightChoice(*device.value(), argv[1]) ? 0 : checkFail("Light choice");
    }
    if ((argc == 3 || argc == 4) && std::string_view(argv[2]) == "--sky") {
        rayxel::rhi::DeviceDesc dd{};
        dd.headless = true;
        rayxel::neural::NeuralDeviceRequest request{};
        dd.hostDeviceRequest = request.callback();
        auto device = rayxel::rhi::createVulkanDevice(dd);
        if (!device) return 77;
        auto gpu = device.takeValue();
        rayxel::neural::NeuralHub hub;
        if (auto st = hub.initialize(*gpu, request, {-2.2f, -.2f, -2.2f}, {2.2f, 4.2f, 2.2f}); !st) return checkFail(st.message.c_str());
        if (!checkSky(*gpu, &hub, argv[1], argc == 4 ? std::atoi(argv[3]) : -1)) return checkFail("HDRI sampling");
        std::printf("[Test] Validation=%s, %llu errors, %llu warnings\n", gpu->validationEnabled() ? "ON" : "OFF",
                    static_cast<unsigned long long>(gpu->validationErrorCount()),
                    static_cast<unsigned long long>(gpu->validationWarningCount()));
        return gpu->validationErrorCount() + gpu->validationWarningCount() == 0 ? 0 : checkFail("Validation");
    }
    if (argc == 3 && std::string_view(argv[2]) == "--contexts")
        return checkTwoContexts(argv[1]) ? 0 : checkFail("Two contexts");
    if (argc > 1) {
        shaderDir = argv[1];
    } else {
        std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
        shaderDir = std::filesystem::exists(exeDir / "shaders") ? (exeDir / "shaders").string() : "shaders";
    }

    // -------------------------------------------------------------------------
    // Test 1: C++ Wavefront Path Tracer + Cornell Box + All AOVs + 0 Validation Errors
    // -------------------------------------------------------------------------
    {
        rayxel::rhi::DeviceDesc dd{};
        dd.applicationName = "RayXel GPU Tests";
        dd.enableValidation = true;
        dd.headless = true;

        auto devRes = rayxel::rhi::createVulkanDevice(dd);
        if (!devRes) {
            std::fprintf(stderr, "Skipping GPU test: Vulkan device unavailable (%s)\n",
                         devRes.status().message.c_str());
            return 77;
        }
        auto device = devRes.takeValue();
        if (!device->capabilities().hasRayQuery) {
            std::fprintf(stderr, "Skipping GPU test: GPU lacks VK_KHR_ray_query\n");
            return 77;
        }

        std::printf("[Test] GPU: %s (Validation=%s)\n",
                    device->capabilities().deviceName.c_str(),
                    device->validationEnabled() ? "ON" : "OFF");
        if (!checkBvhReuse(*device, shaderDir)) return checkFail("TLAS reuse, refit or motion failed");
        if (!checkTriangleMaterials(*device, shaderDir)) return checkFail("Triangle materials");
        if (!checkTexturedRestir(*device, shaderDir)) return checkFail("ReSTIR ignored the primary albedo texture");

        rayxel::scene::Scene scene(*device);
        if (auto st = rayxel::scene::populateCornellBoxScene(scene); !st) {
            return checkFail(st.message.c_str());
        }

        rayxel::render::RenderSession session(*device);
        if (auto st = session.initialize(shaderDir); !st) {
            return checkFail(st.message.c_str());
        }

        rayxel::render::RenderSettings rs{};
        rs.width = 256u;
        rs.height = 256u;
        rs.maxBounces = 8u;
        rs.samplesPerStep = 8u;
        rs.fireflyClamp = 0.0f; // strictly unbiased

        for (int i = 0; i < 4; ++i) {
            if (auto st = session.renderStep(scene, rs); !st) {
                return checkFail(st.message.c_str());
            }
        }
        if (session.stats().accumulatedSamples != 32u) {
            return checkFail("Expected 32 accumulated samples");
        }

        // Verify Combined HDR AOV: finite, positive energy, left wall red > green, right wall green > red
        std::vector<rayxel::f32> hdr;
        if (auto st = session.readAovRgba32f(rayxel::render::AovType::Combined, hdr); !st) {
            return checkFail(st.message.c_str());
        }
        double meanLuma = 0.0;
        for (std::size_t i = 0u; i < 256u * 256u; ++i) {
            const float r = hdr[i * 4u + 0u];
            const float g = hdr[i * 4u + 1u];
            const float b = hdr[i * 4u + 2u];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || r < 0.0f || g < 0.0f || b < 0.0f) {
                return checkFail("Non-finite or negative radiance in Combined AOV");
            }
            meanLuma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
        meanLuma /= static_cast<double>(256u * 256u);
        std::printf("[Test] Cornell Box 32 spp mean linear luminance = %.4f\n", meanLuma);
        if (meanLuma < 0.05 || meanLuma > 50.0) {
            return checkFail("Cornell Box mean luminance out of expected physical range");
        }

        // Sample left red wall (x=28, y=128) and right green wall (x=228, y=128)
        auto sampleRegion = [&](rayxel::u32 x0, rayxel::u32 y0, float& r, float& g, float& b) {
            r = g = b = 0.0f;
            int cnt = 0;
            for (rayxel::u32 y = y0 - 4u; y <= y0 + 4u; ++y) {
                for (rayxel::u32 x = x0 - 4u; x <= x0 + 4u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 256u + x) * 4u;
                    r += hdr[idx + 0u];
                    g += hdr[idx + 1u];
                    b += hdr[idx + 2u];
                    ++cnt;
                }
            }
            r /= static_cast<float>(cnt);
            g /= static_cast<float>(cnt);
            b /= static_cast<float>(cnt);
        };

        float lr, lg, lb, rr, rg, rb;
        sampleRegion(28u, 128u, lr, lg, lb);
        sampleRegion(228u, 128u, rr, rg, rb);
        std::printf("[Test] Left wall RGB=(%.3f, %.3f, %.3f) | Right wall RGB=(%.3f, %.3f, %.3f)\n",
                    lr, lg, lb, rr, rg, rb);
        if (!(lr > lg * 2.0f && rg > rr * 1.5f)) {
            return checkFail("Cornell Box wall color signature failed");
        }

        // Verify Albedo, Normal/Depth, Variance AOVs are finite and populated
        std::vector<rayxel::f32> normalDepth;
        if (auto st = session.readAovRgba32f(rayxel::render::AovType::Normal, normalDepth); !st) {
            return checkFail(st.message.c_str());
        }
        const std::size_t center = (128u * 256u + 128u) * 4u;
        const float nLen = std::sqrt(normalDepth[center] * normalDepth[center] +
                                     normalDepth[center + 1u] * normalDepth[center + 1u] +
                                     normalDepth[center + 2u] * normalDepth[center + 2u]);
        const float centerDepth = normalDepth[center + 3u];
        std::printf("[Test] Center pixel |N|=%.3f depth=%.3f m\n", nLen, centerDepth);
        if (nLen < 0.9f || nLen > 1.1f || centerDepth < 1.0f || centerDepth > 6.0f) {
            return checkFail("Normal/Depth AOV sanity check failed");
        }

        if (device->validationErrorCount() > 0ull || device->validationWarningCount() > 0ull) {
            std::fprintf(stderr, "[FAIL] Vulkan validation: errors=%llu warnings=%llu\n",
                         static_cast<unsigned long long>(device->validationErrorCount()),
                         static_cast<unsigned long long>(device->validationWarningCount()));
            return 1;
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Pure C ABI (c_api.h) End-to-End Smoke Test
    // -------------------------------------------------------------------------
    {
        if (rxGetApiVersion() != RX_C_API_VERSION) return checkFail("C API version mismatch");

        RxContextDesc cdesc{};
        cdesc.apiVersion = RX_C_API_VERSION;
        cdesc.enableValidation = 1;
        cdesc.headless = 1;
        cdesc.preferredDeviceIndex = -1;
        cdesc.shaderDir = shaderDir.c_str();

        RxContext ctx = nullptr;
        if (rxCreateContext(&cdesc, &ctx) != RX_OK || !ctx) return checkFail("rxCreateContext failed");

        RxScene scene = nullptr;
        if (rxCreateScene(ctx, &scene) != RX_OK || !scene) return checkFail("rxCreateScene failed");
        if (rxScenePopulateCornellBox(scene) != RX_OK) return checkFail("rxScenePopulateCornellBox failed");

        RxSession sess = nullptr;
        if (rxCreateSession(ctx, &sess) != RX_OK || !sess) return checkFail("rxCreateSession failed");

        RxRenderSettings rs{};
        rs.width = 128u;
        rs.height = 128u;
        rs.maxBounces = 6u;
        rs.samplesPerStep = 4u;
        rs.toneMap = RX_TONEMAP_AGX;
        rs.displayAov = RX_AOV_COMBINED;
        rs.exposure = 1.0f;

        RxRenderStats stats{};
        if (rxSessionRenderStep(sess, scene, &rs, &stats) != RX_OK) return checkFail("rxSessionRenderStep failed");
        if (stats.accumulatedSamples != 4u) return checkFail("C API expected 4 spp");

        std::vector<uint8_t> rgba(128u * 128u * 4u, 0u);
        if (rxSessionReadDisplayRgba8(sess, rgba.data(), rgba.size()) != RX_OK) {
            return checkFail("rxSessionReadDisplayRgba8 failed");
        }
        uint64_t sum = 0ull;
        for (uint8_t b : rgba) sum += b;
        if (sum == 0ull) return checkFail("C API display image is completely black");

        // Bad input comes back as an error and never reaches the GPU.
        {
            RxScene bad = nullptr;
            RxHandle mesh = 0, item = 0;
            const float nan = std::numeric_limits<float>::quiet_NaN();
            RxVertex v[3]{};
            v[1].px = v[2].py = v[0].nz = v[1].nz = v[2].nz = 1;
            const uint32_t idx[]{0, 1, 2};
            float m[16]{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            RxLightDesc lamp{};
            lamp.type = RX_LIGHT_POINT;
            lamp.color[0] = lamp.intensity = 1;
            lamp.direction[1] = -1;
            if (rxCreateScene(ctx, &bad) != RX_OK || rxSceneAddMesh(bad, v, 3, idx, 3, "triangle", &mesh) != RX_OK ||
                rxSceneAddInstance(bad, mesh, RX_INVALID_HANDLE, m, 1, &item) != RX_OK ||
                rxSceneAddLight(bad, &lamp, &item) != RX_OK) return checkFail("C API small scene");
            v[1].px = nan;
            m[5] = 0; // flat
            lamp.intensity = nan;
            if (rxSceneAddMesh(bad, v, 3, idx, 3, "nan", &item) != RX_ERR_INVALID_ARG ||
                rxSceneAddInstance(bad, mesh, RX_INVALID_HANDLE, m, 1, &item) != RX_ERR_INVALID_ARG ||
                rxSceneAddLight(bad, &lamp, &item) != RX_ERR_INVALID_ARG)
                return checkFail("C API accepts numbers that are not finite or a flat instance");
            rxDestroyScene(bad);
            const float lo[]{-5, -1, -5}, hi[]{5, 4, 5};
            if (rxContextSetSceneBounds(ctx, lo, hi) != RX_OK || rxContextSetSceneBounds(ctx, hi, lo) != RX_ERR_INVALID_ARG)
                return checkFail("C API scene bounds");
            RxContext other = nullptr;
            if (rxCreateContext(&cdesc, &other) != RX_OK || rxCreateScene(other, &bad) != RX_OK ||
                rxSessionRenderStep(sess, bad, &rs, &stats) != RX_ERR_INVALID_ARG)
                return checkFail("C API renders the scene of another context");
            rxDestroyScene(bad);
            rxDestroyContext(other);
        }

        auto lensFrame = [&](RxDofMode mode, float radius, float focus, std::vector<float>& combined,
                             std::vector<float>& raw, std::vector<float>& depth) {
            combined.resize(128u*128u*4u);
            raw.resize(combined.size());
            depth.resize(combined.size());
            return rxSceneSetDof(scene,mode,radius,focus)==RX_OK &&
                rxSessionRenderStep(sess,scene,&rs,&stats)==RX_OK && stats.accumulatedSamples==4 &&
                rxSessionReadAovRgba32f(sess,RX_AOV_COMBINED,combined.data(),combined.size())==RX_OK &&
                rxSessionReadAovRgba32f(sess,RX_AOV_RAW_COMBINED,raw.data(),raw.size())==RX_OK &&
                rxSessionReadAovRgba32f(sess,RX_AOV_DEPTH,depth.data(),depth.size())==RX_OK;
        };
        std::vector<float> sharp, original, guide, blurred, raw, depth;
        if (rxSceneSetDof(scene,RX_DOF_PHYSICAL,-1,3)!=RX_ERR_INVALID_ARG ||
            rxSceneSetDof(scene,RX_DOF_REALTIME,.04f,0)!=RX_ERR_INVALID_ARG ||
            !lensFrame(RX_DOF_OFF,.04f,1.5f,sharp,original,guide) || sharp!=original ||
            !lensFrame(RX_DOF_REALTIME,.04f,1.5f,blurred,raw,depth) ||
            sharp==blurred || raw!=original || depth!=guide)
            return checkFail("Realtime DOF changes Combined only");
        auto previous = blurred;
        if (!lensFrame(RX_DOF_REALTIME,.04f,4.f,blurred,raw,depth) || previous==blurred ||
            raw!=original || depth!=guide)
            return checkFail("Realtime refocus or depth mismatch");
        if (rayxel::render::RenderSession::hasOidn()) {
            if (rxSessionDenoiseOidn(sess,1)!=RX_OK ||
                rxSessionReadAovRgba32f(sess,RX_AOV_RAW_COMBINED,raw.data(),raw.size())!=RX_OK || raw!=original)
                return checkFail("Realtime DOF and OIDN must preserve RawCombined");
        }
        if (!lensFrame(RX_DOF_PHYSICAL,.04f,4.f,blurred,raw,depth) || raw==original || raw!=blurred ||
            !lensFrame(RX_DOF_OFF,0,3.f,blurred,raw,depth) || sharp!=blurred || depth!=guide)
            return checkFail("Physical lens or DOF reset mismatch");
        std::printf("[DOF] Physical and Realtime camera changes passed\n");
        const auto cPath = std::filesystem::temp_directory_path() / "rayxel_c_api.exr";
        std::vector<float> pass(128u * 128u * 4u);
        if (rxSessionReadAovRgba32f(sess, RX_AOV_DIFFUSE_DIRECT, pass.data(), pass.size()) != RX_OK ||
            rxSessionSaveExr(sess, cPath.string().c_str()) != RX_OK || !verifyExr(cPath, 128, 128, false))
            return checkFail("C ABI AOV / EXR round trip");
        if (rayxel::render::RenderSession::hasOidn()) {
            if (rxSessionDenoiseOidn(sess, 1) != RX_OK ||
                rxSessionSaveExr(sess, cPath.string().c_str()) != RX_OK || !verifyExr(cPath, 128, 128, false, true))
                return checkFail("C ABI CPU OIDN / EXR round trip");
        } else if (rxSessionDenoiseOidn(sess, 0) != RX_ERR_UNSUPPORTED) {
            return checkFail("Expected disabled OIDN status");
        }
        std::filesystem::remove(cPath);

        if (rxSessionRenderCyNdlStep(sess, scene, &rs, 3, &stats) != RX_ERR_INVALID_ARG)
            return checkFail("C ABI accepted invalid CyNDL scale");
        const auto ndlStatus = rxSessionRenderCyNdlStep(sess, scene, &rs, 2, &stats);
        if ((ndlStatus != RX_OK && ndlStatus != RX_ERR_UNSUPPORTED) ||
            (ndlStatus == RX_OK && stats.accumulatedSamples != 1))
            return checkFail("C ABI CyNDL render");
        const uint64_t valErr = rxContextGetValidationErrorCount(ctx);
        rxDestroySession(sess);
        rxDestroyScene(scene);
        rxDestroyContext(ctx);
        if (valErr != 0ull) return checkFail("C API triggered Vulkan validation errors");
        if (!checkTwoContexts(shaderDir)) return checkFail("Two contexts");
        std::printf("[Test] Pure C ABI smoke test PASSED (128x128 @ 4 spp, 0 validation errors)\n");
    }

    // -------------------------------------------------------------------------
    // Test 3: Jalon 2 NeuralHub (CyNNL + CyNRC + CyNPG + CyNVC) Parity & Speed
    // -------------------------------------------------------------------------
    {
        rayxel::neural::NeuralDeviceRequest neuralReq{};
        rayxel::rhi::DeviceDesc dd{};
        dd.applicationName = "RayXel Neural GPU Tests";
        dd.enableValidation = true;
        dd.headless = true;
        dd.hostDeviceRequest = neuralReq.callback();

        auto devRes = rayxel::rhi::createVulkanDevice(dd);
        if (!devRes) return checkFail(devRes.status().message.c_str());
        auto device = devRes.takeValue();

        rayxel::neural::NeuralHub hub{};
        if (auto st = hub.initialize(*device, neuralReq, {-1.2f, -0.2f, -1.2f}, {1.2f, 2.2f, 1.2f}); !st) {
            return checkFail(st.message.c_str());
        }
        const auto info = hub.info();
        std::printf("[Test Neural] CyNNL active: infer=%s train=%s CoopVec=%d CoopMat=%d VRAM=%.1f MiB\n",
                    info.inferBackend.c_str(), info.trainBackend.c_str(),
                    info.hasCoopVec ? 1 : 0, info.hasCoopMat ? 1 : 0,
                    static_cast<double>(info.allocatedDeviceBytes) / (1024.0 * 1024.0));

        rayxel::scene::Scene scene(*device);
        if (auto st = rayxel::scene::populateCornellBoxScene(scene); !st) return checkFail(st.message.c_str());

        rayxel::render::RenderSession session(*device);
        if (auto st = session.initialize(shaderDir); !st) return checkFail(st.message.c_str());
        session.setNeuralHub(&hub);

        auto computePsnrAndMean = [](const std::vector<rayxel::f32>& ref,
                                     const std::vector<rayxel::f32>& img,
                                     double& outMeanLuma) -> double {
            double mse = 0.0;
            double lumaSum = 0.0;
            const std::size_t nPix = img.size() / 4u;
            for (std::size_t i = 0u; i < nPix; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const double a = std::clamp<double>(ref[i * 4u + c], 0.0, 2.0);
                    const double b = std::clamp<double>(img[i * 4u + c], 0.0, 2.0);
                    const double d = a - b;
                    mse += d * d;
                }
                lumaSum += 0.2126 * img[i * 4u + 0u] + 0.7152 * img[i * 4u + 1u] + 0.0722 * img[i * 4u + 2u];
            }
            mse /= static_cast<double>(nPix * 3u);
            outMeanLuma = lumaSum / static_cast<double>(nPix);
            return (mse > 1e-12) ? (10.0 * std::log10(4.0 / mse)) : 99.0;
        };

        auto renderBatch = [&](rayxel::render::RenderSettings rs, int steps, std::vector<rayxel::f32>& outHdr,
                               double& outMs) -> bool {
            outMs = 0.0;
            rs.resetAccumulation = true;
            for (int i = 0; i < steps; ++i) {
                if (auto st = session.renderStep(scene, rs); !st) {
                    std::fprintf(stderr, "[FAIL] renderStep: %s\n", st.message.c_str());
                    return false;
                }
                rs.resetAccumulation = false;
                outMs += session.stats().lastStepMs;
            }
            if (auto st = session.readAovRgba32f(rayxel::render::AovType::Combined, outHdr); !st) return false;
            for (float v : outHdr) {
                if (!std::isfinite(v) || v < 0.0f) return false;
            }
            return true;
        };

        rayxel::render::RenderSettings base{};
        base.width = 256u;
        base.height = 256u;
        base.maxBounces = 8u;
        base.samplesPerStep = 8u;

        // 1. Reference 64 spp unbiased
        std::vector<rayxel::f32> refHdr;
        double refMs = 0.0;
        if (!renderBatch(base, 8, refHdr, refMs)) return checkFail("Ref 64spp failed");

        // Compare both versions of exactly the same 1-spp sample, against the 64-spp reference.
        auto offline = base;
        offline.profile = rayxel::render::RenderProfile::OfflineNeural;
        offline.samplesPerStep = 1u;
        offline.neural.enableNkp = true;
        std::vector<float> raw1, clean1;
        double ms = 0, luma = 0;
        if (!renderBatch(offline, 1, clean1, ms) ||
            !session.readAovRgba32f(rayxel::render::AovType::RawCombined, raw1))
            return checkFail("Native CyNKP readback");
        double before = computePsnrAndMean(refHdr, raw1, luma);
        double after = computePsnrAndMean(refHdr, clean1, luma);
        std::printf("[CyNKP] Native 1 spp, PSNR %.2f -> %.2f dB (linear clipped at 2)\n", before, after);
        if (!hub.info().nkpNeural || after <= before) return checkFail("CyNKP did not improve 1 spp");

        if (session.hasOidn()) {
            using rayxel::render::AovType;
            std::vector<float> raw, filtered, unchanged;
            std::vector<rayxel::u8> displayBefore, displayAfter;
            auto cfg = base;
            cfg.samplesPerStep = 1;
            if (!renderBatch(cfg, 1, raw, ms) || !session.readDisplayRgba8(displayBefore))
                return checkFail("OIDN raw readback");
            if (auto st = session.denoiseOidn(); !st) return checkFail(st.message.c_str());
            if (!session.readAovRgba32f(AovType::Combined, filtered) || !session.readDisplayRgba8(displayAfter) ||
                displayBefore == displayAfter || !session.denoiseOidn() ||
                !session.readAovRgba32f(AovType::Combined, unchanged) || filtered != unchanged ||
                !session.readAovRgba32f(AovType::RawCombined, unchanged) || raw != unchanged)
                return checkFail("OIDN must update Combined only, once");
            before = computePsnrAndMean(refHdr, raw, luma);
            after = computePsnrAndMean(refHdr, filtered, luma);
            std::printf("[OIDN] %s 1 spp, PSNR %.2f -> %.2f dB (linear clipped at 2)\n",
                        session.oidnBackend().data(), before, after);
            if (!(after > before)) return checkFail("OIDN did not improve 1 spp");

            // Another view of the finished image: same samples, and back to the same pixels.
            auto shows = [&](AovType aov, float exposure) {
                std::vector<float> hdr;
                std::vector<rayxel::u8> shown;
                if (!session.setDisplay(aov, rayxel::render::ToneMapOperator::Linear, exposure) ||
                    !session.readAovRgba32f(aov, hdr) || !session.readDisplayRgba8(shown)) return false;
                for (size_t i = 0; i < shown.size(); ++i) {
                    if (i % 4 == 3) continue;
                    const float x = std::clamp(hdr[i] * (aov == AovType::Combined ? exposure : 1.f), 0.f, 1.f);
                    const float srgb = x <= .0031308f ? 12.92f * x : 1.055f * std::pow(x, 1 / 2.4f) - .055f;
                    if (std::abs(srgb * 255.f - shown[i]) > 1.01f) return false;
                }
                return true;
            };
            const auto samples = session.stats().accumulatedSamples;
            if (!shows(AovType::Combined, 2.f) || !shows(AovType::Albedo, 1.f) ||
                !session.setDisplay(cfg.displayAov, cfg.toneMap, cfg.exposure) || !session.readDisplayRgba8(displayBefore) ||
                displayBefore != displayAfter || session.stats().accumulatedSamples != samples ||
                session.setDisplay(AovType::Combined, cfg.toneMap, -1.f))
                return checkFail("setDisplay must only change the view");
            std::puts("[Display] View, tone mapping and exposure change without new samples");
            if (!session.renderStep(scene, cfg) || session.stats().accumulatedSamples != 2u ||
                !session.oidnBackend().empty() || !session.readAovRgba32f(AovType::Combined, unchanged))
                return checkFail("Continuing after OIDN");
            cfg.samplesPerStep = 2;
            if (!renderBatch(cfg, 1, raw, ms) || raw.size() != unchanged.size())
                return checkFail("OIDN progressive reference");
            for (size_t i = 0; i < raw.size(); ++i)
                if (std::abs(raw[i] - unchanged[i]) > 1e-5f) return checkFail("Accumulation changed after OIDN");
            if (!session.denoiseOidn(false, true) || !session.denoiseOidn(false, true) || session.denoiseOidn() ||
                !session.readAovRgba32f(AovType::Combined, filtered) || filtered == raw ||
                !session.readAovRgba32f(AovType::RawCombined, unchanged) || raw != unchanged)
                return checkFail("Fast OIDN must denoise once and preserve the original");
        }

        // 2. Unbiased 16 spp baseline
        std::vector<rayxel::f32> base16Hdr;
        double base16Ms = 0.0;
        if (!renderBatch(base, 2, base16Hdr, base16Ms)) return checkFail("Base 16spp failed");
        double base16Luma = 0.0;
        const double base16Psnr = computePsnrAndMean(refHdr, base16Hdr, base16Luma);

        // 3. CyNPG (Path Guiding — 16 warmup steps online, then 16 spp frozen unbiased eval)
        rayxel::render::RenderSettings npgWarm = base;
        npgWarm.samplesPerStep = 1u;
        npgWarm.neural.enableNpg = true;
        npgWarm.neural.trainNpg = true;
        npgWarm.neural.trainStride = 4u;
        std::vector<rayxel::f32> dummyHdr;
        double warmMs = 0.0;
        if (!renderBatch(npgWarm, 16, dummyHdr, warmMs)) return checkFail("CyNPG warmup failed");

        rayxel::render::RenderSettings npgEval = base;
        npgEval.neural.enableNpg = true;
        npgEval.neural.trainNpg = false;
        npgEval.neural.freezeWeights = true;
        std::vector<rayxel::f32> npg16Hdr;
        double npg16Ms = 0.0;
        if (!renderBatch(npgEval, 2, npg16Hdr, npg16Ms)) return checkFail("CyNPG 16spp failed");
        double npg16Luma = 0.0;
        const double npg16Psnr = computePsnrAndMean(refHdr, npg16Hdr, npg16Luma);

        // 4. CyNRC (Radiance Cache — 24 warmup steps online, then 16 spp frozen eval)
        rayxel::render::RenderSettings nrcWarm = base;
        nrcWarm.samplesPerStep = 1u;
        nrcWarm.neural.enableNrc = true;
        nrcWarm.neural.trainNrc = true;
        nrcWarm.neural.nrcCacheBounce = 1u;
        nrcWarm.neural.trainStride = 8u;
        if (!renderBatch(nrcWarm, 24, dummyHdr, warmMs)) return checkFail("CyNRC warmup failed");

        rayxel::render::RenderSettings nrcEval = base;
        nrcEval.neural.enableNrc = true;
        nrcEval.neural.trainNrc = false;
        nrcEval.neural.nrcCacheBounce = 1u;
        nrcEval.neural.freezeWeights = true;
        std::vector<rayxel::f32> nrc16Hdr;
        double nrc16Ms = 0.0;
        if (!renderBatch(nrcEval, 2, nrc16Hdr, nrc16Ms)) return checkFail("CyNRC 16spp failed");
        double nrc16Luma = 0.0;
        const double nrc16Psnr = computePsnrAndMean(refHdr, nrc16Hdr, nrc16Luma);

        // 5. CyNVC (Multi-light visibility cache — add 3 local lights + train + eval)
        for (int li = 0; li < 3; ++li) {
            rayxel::scene::LightDesc pl{};
            pl.type = rayxel::scene::LightType::Point;
            pl.position = {-0.6 + 0.6 * li, 1.5, -0.5 + 0.4 * li};
            pl.color = {1.0f, 0.9f, 0.8f};
            pl.intensity = 1.5f;
            pl.radius = 0.04f;
            if (!scene.addLight(pl)) return checkFail("Failed adding extra light for CyNVC test");
        }
        rayxel::render::RenderSettings nvcWarm = base;
        nvcWarm.samplesPerStep = 1u;
        nvcWarm.neural.enableNvc = true;
        nvcWarm.neural.trainNvc = true;
        nvcWarm.neural.trainStride = 4u;
        if (!renderBatch(nvcWarm, 12, dummyHdr, warmMs)) return checkFail("CyNVC warmup failed");

        rayxel::render::RenderSettings nvcEval = base;
        nvcEval.neural.enableNvc = true;
        nvcEval.neural.trainNvc = false;
        nvcEval.neural.freezeWeights = true;
        std::vector<rayxel::f32> nvc16Hdr;
        double nvc16Ms = 0.0;
        if (!renderBatch(nvcEval, 2, nvc16Hdr, nvc16Ms)) return checkFail("CyNVC 16spp failed");
        double nvc16Luma = 0.0;
        (void)computePsnrAndMean(nvc16Hdr, nvc16Hdr, nvc16Luma);

        std::printf("[Test Neural] 256x256 @ 16spp Results vs 64spp Ref:\n");
        std::printf("  Unbiased : PSNR=%.2f dB | luma=%.4f | %.2f ms\n", base16Psnr, base16Luma, base16Ms);
        std::printf("  CyNPG    : PSNR=%.2f dB | luma=%.4f | %.2f ms (unbiased MIS)\n", npg16Psnr, npg16Luma, npg16Ms);
        std::printf("  CyNRC    : PSNR=%.2f dB | luma=%.4f | %.2f ms (bounce>=1 cache)\n", nrc16Psnr, nrc16Luma, nrc16Ms);
        std::printf("  CyNVC    : multi-light luma=%.4f | %.2f ms (unbiased WRS)\n", nvc16Luma, nvc16Ms);

        if (std::abs(npg16Luma - base16Luma) > base16Luma * 0.15) {
            return checkFail("CyNPG mean luminance drifted too far from unbiased baseline");
        }
        if (nrc16Luma < base16Luma * 0.4 || nrc16Luma > base16Luma * 1.8) {
            return checkFail("CyNRC mean luminance out of expected physical range");
        }
        if (nvc16Luma < 0.2 || nvc16Luma > 20.0) {
            return checkFail("CyNVC multi-light luminance out of expected physical range");
        }
        if (device->validationErrorCount() > 0ull || device->validationWarningCount() > 0ull) {
            std::fprintf(stderr, "[FAIL] Neural Vulkan validation: errors=%llu warnings=%llu\n",
                         static_cast<unsigned long long>(device->validationErrorCount()),
                         static_cast<unsigned long long>(device->validationWarningCount()));
            return 1;
        }
        std::printf("[Test Neural] Jalon 2 NeuralHub (CyNNL+CyNPG+CyNRC+CyNVC) PASSED with 0 validation errors!\n");

        // ---------------------------------------------------------------------
        // Test 4: Jalon 2B — CyNCC (Neural Caustics Cache) + CyBSSRDF (Neural SSS)
        // ---------------------------------------------------------------------
        if (auto st = rayxel::scene::populateNeuralShowcaseScene(scene); !st) return checkFail(st.message.c_str());

        // A tight clamp must only affect indirect lobes. Compare the same
        // physical paths (including random-walk exits) in both renders.
        {
            using rayxel::render::AovType;
            auto hq = rayxel::render::RenderSettings::highQuality();
            hq.width = hq.height = 128;
            hq.indirectClamp = 0;
            std::vector<float> unbounded, limited, d, s, pass;
            if (!renderBatch(hq, 2, unbounded, ms) ||
                !session.readAovRgba32f(AovType::DiffuseDirect, d) ||
                !session.readAovRgba32f(AovType::SpecularDirect, s))
                return checkFail("Random walk render");
            hq.indirectClamp = 0.5f;
            if (!renderBatch(hq, 2, limited, ms) || limited == unbounded ||
                !session.readAovRgba32f(AovType::DiffuseDirect, pass) || pass != d ||
                !session.readAovRgba32f(AovType::SpecularDirect, pass) || pass != s)
                return checkFail("Indirect clamp changed direct lighting");
            for (size_t i = 0; i < limited.size(); ++i)
                if (limited[i] > unbounded[i] + 1e-4f * std::max(1.0f, unbounded[i]))
                    return checkFail("Indirect clamp added energy");
            if (session.hasOidn()) {
                for (int i = 0; i < 2; ++i) {
                    if (!session.renderStep(scene, hq) || !session.denoiseOidn())
                        return checkFail("Repeated high quality denoise");
                }
            }
        }

        rayxel::render::RenderSettings nccWarm = base;
        nccWarm.samplesPerStep = 1u;
        nccWarm.neural.enableNcc = true;
        nccWarm.neural.trainNcc = true;
        nccWarm.neural.nccPhotonsPerStep = 32768u;
        if (!renderBatch(nccWarm, 12, dummyHdr, warmMs)) return checkFail("CyNCC warmup failed");

        rayxel::render::RenderSettings nccEval = base;
        nccEval.neural.enableNcc = true;
        nccEval.neural.trainNcc = false;
        nccEval.neural.enableBssrdf = true;
        nccEval.neural.freezeWeights = true;
        std::vector<rayxel::f32> showcaseHdr;
        double showcaseMs = 0.0;
        if (!renderBatch(nccEval, 2, showcaseHdr, showcaseMs)) return checkFail("CyNCC + CyBSSRDF 16spp failed");
        double showcaseLuma = 0.0;
        (void)computePsnrAndMean(showcaseHdr, showcaseHdr, showcaseLuma);
        std::printf("[Test Neural 2B] Showcase (CyNCC + CyBSSRDF) 256x256 @ 16spp: luma=%.4f | %.2f ms\n",
                    showcaseLuma, showcaseMs);
        if (showcaseLuma < 0.15 || showcaseLuma > 25.0) {
            return checkFail("CyNCC + CyBSSRDF showcase luminance out of expected physical range");
        }
        if (device->validationErrorCount() > 0ull || device->validationWarningCount() > 0ull) {
            std::fprintf(stderr, "[FAIL] Jalon 2B Vulkan validation: errors=%llu warnings=%llu\n",
                         static_cast<unsigned long long>(device->validationErrorCount()),
                         static_cast<unsigned long long>(device->validationWarningCount()));
            return 1;
        }
        std::printf("[Test Neural 2B] Jalon 2B (CyNCC + CyBSSRDF) PASSED with 0 validation errors!\n");

        // ---------------------------------------------------------------------
        // Test 5: Jalon 3 — ReSTIR DI/GI + CyNKP + Cy3DGNE + CyNFI + Adaptive + EXR
        // ---------------------------------------------------------------------
        {
            // 5a. Adaptive sampling + Multi-layer EXR export (with Cryptomatte)
            rayxel::render::RenderSettings adaptCfg = base;
            adaptCfg.samplesPerStep = 4u;
            adaptCfg.adaptiveThreshold = 0.05f;
            adaptCfg.adaptiveMinSamples = 8u;
            std::vector<rayxel::f32> adaptHdr;
            double adaptMs = 0.0;
            if (!renderBatch(adaptCfg, 6, adaptHdr, adaptMs)) return checkFail("Adaptive sampling failed");
            double adaptLuma = 0.0;
            (void)computePsnrAndMean(adaptHdr, adaptHdr, adaptLuma);
            if (adaptLuma < 0.15 || adaptLuma > 25.0) return checkFail("Adaptive sampling luminance out of range");

            const std::filesystem::path exrPath = std::filesystem::temp_directory_path() / "rayxel_test_j3.exr";
            if (auto st = session.saveMultiLayerExr(exrPath.string()); !st) {
                return checkFail(("saveMultiLayerExr failed: " + st.message).c_str());
            }
            if (!verifyExr(exrPath, 256, 256, true)) return checkFail("Adaptive EXR round trip");
            std::filesystem::remove(exrPath);
            std::vector<float> beforeResume, afterResume;
            adaptCfg.adaptiveThreshold = 0;
            adaptCfg.samplesPerStep = 1;
            if (!session.readAovRgba32f(rayxel::render::AovType::Variance, beforeResume) ||
                !session.renderStep(scene, adaptCfg) ||
                !session.readAovRgba32f(rayxel::render::AovType::Variance, afterResume))
                return checkFail("Resuming adaptive sampling failed");
            for (std::size_t i = 2; i < beforeResume.size(); i += 4)
                if (afterResume[i] != beforeResume[i] + 1) return checkFail("Per-pixel sample count lost");

            // 5b. Realtime ReSTIR DI + GI + CyNKP Denoiser + Cy3DGNE + CyNFI (4 consecutive frames)
            rayxel::render::RenderSettings rtCfg{};
            rtCfg.width = 256u;
            rtCfg.height = 256u;
            rtCfg.maxBounces = 4u;
            rtCfg.samplesPerStep = 1u;
            rtCfg.fireflyClamp = 20.0f;
            rtCfg.enableRestir = true;
            rtCfg.neural.enableNkp = true;
            rtCfg.neural.enable3dgne = true;
            rtCfg.neural.enableNfi = true;

            double rtMs = 0.0;
            for (int f = 0; f < 4; ++f) {
                rtCfg.resetAccumulation = (f == 0);
                if (auto st = session.renderStep(scene, rtCfg); !st) {
                    return checkFail(("Jalon 3 ReSTIR+NKP+3DGNE+NFI failed: " + st.message).c_str());
                }
                if (session.hasInterpolatedFrame() != (f > 0)) return checkFail("NFI history transition");
                std::vector<rayxel::u8> intermediate;
                if (session.readInterpolatedRgba8(intermediate).isOk() != (f > 0) ||
                    (f > 0 && intermediate.size() != rtCfg.width * rtCfg.height * 4u))
                    return checkFail("NFI frame readback");
                rtMs += session.stats().lastStepMs;
            }
            std::vector<rayxel::f32> rtHdr;
            if (auto st = session.readAovRgba32f(rayxel::render::AovType::Combined, rtHdr); !st) {
                return checkFail("readAovRgba32f after Jalon 3 post-process failed");
            }
            double rtLuma = 0.0;
            (void)computePsnrAndMean(rtHdr, rtHdr, rtLuma);
            std::printf("[Test Jalon 3] ReSTIR DI/GI + CyNKP + Cy3DGNE + CyNFI (4 frames 256x256): luma=%.4f | %.2f ms/frame | EXR=OK\n",
                        rtLuma, rtMs * 0.25);
            if (!std::isfinite(rtLuma) || rtLuma < 0.1 || rtLuma > 30.0) {
                return checkFail("Jalon 3 ReSTIR+PostProcess luminance out of expected physical range");
            }
            // Force a mode transition, odd dimensions and a camera move. Static
            // frames after the move must not retain old motion or NFI reset flags.
            rtCfg.enableRestir = false;
            rtCfg.profile = rayxel::render::RenderProfile::InteractiveViewport;
            rtCfg.enableRestirPt = true;
            rtCfg.neural.nkpUpscale = true;
            rtCfg.neural.g3dUseNeuralModel = true;
            rtCfg.width = 257;
            rtCfg.height = 193;
            rtCfg.samplesPerStep = 4;
            using Aov = rayxel::render::AovType;
            std::vector<float> pass;
            for (int f = 0; f < 4; ++f) {
                if (f == 1) {
                    auto camera = scene.camera();
                    camera.position.x += 0.1;
                    scene.setCamera(camera);
                }
                if (f == 3) session.resetAccumulation();
                if (auto st = session.renderStep(scene, rtCfg); !st) return checkFail(st.message.c_str());
                if (session.stats().accumulatedSamples != 1 || session.hasInterpolatedFrame() != (f == 1 || f == 2))
                    return checkFail("PT history or sample accounting");
                if (!session.readAovRgba32f(Aov::Motion, pass) || pass.size() != 257 * 193 * 4)
                    return checkFail("Odd-resolution guide extent");
                float peak = 0;
                for (float v : pass) peak = std::max(peak, std::abs(v));
                if (!std::isfinite(peak) || (peak > 1e-4f) != (f == 1)) return checkFail("Camera motion");
                for (auto type : {Aov::RawCombined, Aov::Combined, Aov::DiffuseIndirect}) {
                    if (!session.readAovRgba32f(type, pass) || pass.size() != 257 * 193 * 4)
                        return checkFail("PT readback");
                    double energy = 0.0;
                    for (std::size_t i = 0; i < pass.size(); i += 4) {
                        energy += pass[i] + pass[i+1] + pass[i+2];
                    }
                    if (!std::isfinite(energy) || energy < 1.0 || energy > 30 * pass.size())
                        return checkFail("PT or joint reconstruction energy");
                }
            }
            auto preview = RenderMode::preset("realtime-pt").takeValue().settings;
            preview.width = 257;
            preview.height = 193;
            for (unsigned f = 0; f < 6; ++f) {
                if (f == 5) {
                    auto camera = scene.camera();
                    camera.position.x -= 0.1;
                    scene.setCamera(camera);
                }
                if (!session.renderStep(scene, preview) || session.stats().stableFrames != (f == 5 ? 1u : f+1u) ||
                    session.stats().accumulatedSamples != 1u || session.hasInterpolatedFrame())
                    return checkFail("Stationary preview history after camera or mode change");
            }
            preview.ptCandidates = 4u;
            preview.ptMis = preview.randomWalkSss = true;
            preview.indirectClamp = 8.f;
            if (!session.renderStep(scene, preview) || session.stats().stableFrames != 1u ||
                !session.renderStep(scene, preview) || session.stats().stableFrames != 2u ||
                !session.readAovRgba32f(Aov::Combined, pass))
                return checkFail("ReSTIR PT MIS and random walk history");
            for (const auto value : pass)
                if (!std::isfinite(value)) return checkFail("Non-finite ReSTIR PT output");
            auto moved = scene.camera();
            moved.position.y += 0.05;
            scene.setCamera(moved);
            if (!session.renderStep(scene, preview) || session.stats().stableFrames != 1u ||
                !session.renderStep(scene, preview) || session.stats().stableFrames != 2u)
                return checkFail("PT camera motion failed to restart accumulation");
            preview.ptCandidates = 3u;
            if (!session.renderStep(scene, preview) || session.stats().stableFrames != 1u)
                return checkFail("Changing PT candidate count retained stale history");
            for (bool fast : {true, false}) {
                preview.neural.nkpFast = fast;
                if (!session.renderStep(scene, preview) || session.stats().stableFrames != 1u ||
                    !hub.info().nkpNeural || !session.readAovRgba32f(Aov::Combined, pass))
                    return checkFail("CyNKP spatial filter switch must restart post history");
            }
            const auto backends = hub.info();
            if (!backends.nkpNeural || !backends.nfiNeural || !backends.g3dModelLoaded)
                return checkFail("Missing neural post model or unexpected fallback");

            // Exercise the neural evaluator on all three proposal sources,
            // including odd dimensions, frozen weights, AOVs and a return to inline PT.
            auto neuralPt = preview;
            neuralPt.width = 129u;
            neuralPt.height = 97u;
            neuralPt.ptCandidates = 2u;
            neuralPt.randomWalkSss = false;
            auto& nn = neuralPt.neural;
            nn.enableNrc = nn.enableNpg = nn.enableNvc = nn.enableNcc = nn.enableBssrdf = true;
            nn.nrcCacheBounce = 3u;
            for (unsigned frame = 0; frame < 5; ++frame) {
                if (frame == 2) nn.freezeWeights = true;
                if (frame == 4) {
                    auto cam = scene.camera();
                    cam.position.x += 0.02;
                    scene.setCamera(cam);
                }
                if (auto st = session.renderStep(scene, neuralPt); !st) return checkFail(st.message.c_str());
                if (session.stats().accumulatedSamples != 1u ||
                    session.stats().stableFrames != (frame % 2 + 1u))
                    return checkFail("Neural PT history or sample accounting");
                std::vector<float> raw, total;
                if (!session.readAovRgba32f(Aov::RawCombined, raw) || raw.size() != 129u*97u*4u)
                    return checkFail("Neural PT extent");
                total.resize(raw.size(), 0.0f);
                for (auto layer : {Aov::Emission, Aov::DiffuseDirect, Aov::SpecularDirect,
                                   Aov::DiffuseIndirect, Aov::SpecularIndirect}) {
                    if (!session.readAovRgba32f(layer, pass) || pass.size() != total.size())
                        return checkFail("Neural PT AOV");
                    for (size_t j = 0; j < total.size(); ++j) total[j] += pass[j];
                }
                double sum = 0;
                for (size_t j = 0; j < raw.size(); ++j) {
                    if (j % 4 == 3) continue;
                    if (!std::isfinite(raw[j]) || !std::isfinite(total[j]) ||
                        std::abs(total[j] - raw[j]) > 1e-3f * (1.0f + std::abs(raw[j])))
                        return checkFail("Neural PT AOV reconstruction");
                    sum += raw[j];
                }
                if (!(sum > 1.0 && sum < 30.0 * raw.size())) return checkFail("Neural PT energy");
            }
            nn.enableBssrdf = false;
            neuralPt.randomWalkSss = true;
            neuralPt.ptCandidates = 1u;
            neuralPt.stabilize = false;
            nn.enableNfi = nn.enable3dgne = nn.g3dUseNeuralModel = true;
            nn.nkpUpscale = false;
            if (!session.renderStep(scene, neuralPt) || session.hasInterpolatedFrame() ||
                !session.renderStep(scene, neuralPt) || !session.hasInterpolatedFrame())
                return checkFail("Neural PT native interpolation");
            // The following resize destroys the post sessions, so inspect
            // all three backends while they are actually requested.
            const auto replayBackends = hub.info();
            if (!replayBackends.nkpNeural || !replayBackends.nfiNeural || !replayBackends.g3dModelLoaded ||
                !replayBackends.nrcReady || !replayBackends.npgReady || !replayBackends.nvcReady ||
                !replayBackends.nccReady || !replayBackends.bssrdfReady)
                return checkFail("Neural PT module unavailable");
            // Switch from ReSTIR to native Wavefront above the 1M-query limit. An odd
            // extent exercises a partial last batch, then the return to a small viewport.
            auto guided = RenderMode::preset("progressive").takeValue().settings;
            guided.width = 1441;
            guided.height = 817;
            guided.maxBounces = 3;
            guided.samplesPerStep = 1;
            guided.neural.enableNpg = guided.neural.enableNvc = true;
            guided.neural.freezeWeights = true;
            if (auto st = session.renderStep(scene, guided); !st) return checkFail(st.message.c_str());
            if (!session.readAovRgba32f(Aov::Combined, pass) || pass.size() != guided.width * guided.height * 4u)
                return checkFail("Batched neural readback");
            double sumGuided = 0;
            for (std::size_t i = 0; i < pass.size(); i += 4)
                sumGuided += pass[i] + pass[i+1] + pass[i+2];
            if (!std::isfinite(sumGuided) || sumGuided < 1.0 || sumGuided > 30 * pass.size())
                return checkFail("Batched neural output");
            if (!session.renderStep(scene, preview) || session.stats().stableFrames != 1u)
                return checkFail("Returning to inline PT");
            std::puts("[Test] Neural ReSTIR PT: replay, motion, AOVs, training, CyNFI and pipeline switches OK");
            if (session.hasOidn()) {
                if (session.denoiseOidn(false, false, true)) return checkFail("Raw OIDN accepted upscaling");
                auto native = RenderMode::preset("neural").takeValue().settings;
                native.width = 257;
                native.height = 193;
                native.neural.nrcCacheBounce = 4u;
                if (!session.renderStep(scene, native) || !session.readAovRgba32f(Aov::RawCombined, pass) ||
                    !session.denoiseOidn(false, false, true) || session.hasInterpolatedFrame() ||
                    !session.denoiseOidn(false, false, true) || session.denoiseOidn())
                    return checkFail("Native OIDN input selection");
                std::vector<float> raw;
                if (!session.readAovRgba32f(Aov::RawCombined, raw) || raw != pass ||
                    !session.renderStep(scene, native) || !session.oidnBackend().empty())
                    return checkFail("Idle OIDN damaged the accumulated HDR or did not resume");
            }
            std::printf("[Test Jalon 3] PT / CyNKP 2x / camera / history OK\n");
            auto ndl = RenderMode::preset("cyndl").takeValue().settings;
            ndl.width = 129;
            ndl.height = 97;
            for (unsigned f = 1; f <= 3; ++f) {
                if (auto st = session.renderStep(scene, ndl); !st) return checkFail(st.message.c_str());
                if (session.stats().ndlTrainingPaths != 188u || session.stats().ndlUpdates != 2u * f ||
                    session.stats().accumulatedSamples != 1) return checkFail("CyNDL learning statistics");
            }
            ndl.neural.freezeWeights = true;
            auto nextCam = scene.camera();
            nextCam.position.x += 0.05;
            scene.setCamera(nextCam);
            for (auto scale : {1u, 4u}) {
                ndl.ndlScale = scale;
                if (!session.renderStep(scene, ndl) || session.stats().ndlTrainingPaths != 0 ||
                    session.stats().ndlUpdates != 6) return checkFail("CyNDL frozen camera / scale");
                std::vector<float> d, s, e;
                if (!session.readAovRgba32f(Aov::Combined, pass) || pass.size() != 129u * 97u * 4u ||
                    !session.readAovRgba32f(Aov::Diffuse, d) || !session.readAovRgba32f(Aov::Specular, s) ||
                    !session.readAovRgba32f(Aov::Emission, e)) return checkFail("CyNDL output AOVs");
                float energy = 0;
                for (size_t j = 0; j < pass.size(); ++j) {
                    if (j % 4 == 3) continue;
                    float sum = d[j] + s[j] + e[j];
                    if (!std::isfinite(sum) || !std::isfinite(pass[j]) || std::abs(sum - pass[j]) > 1e-3f)
                        return checkFail("CyNDL HDR composition");
                    energy += d[j] + s[j];
                }
                if (energy <= 0) return checkFail("CyNDL produced no lighting");
            }
            // Force a capacity increase while frozen, then reproduce the exact view.
            auto large = ndl;
            large.width = large.height = 513;
            large.ndlScale = 1;
            if (auto st = session.renderStep(scene, large); !st) return checkFail(st.message.c_str());
            std::vector<float> resized;
            if (!session.renderStep(scene, ndl) || session.stats().ndlUpdates != 6 ||
                !session.readAovRgba32f(Aov::Combined, resized) || pass != resized)
                return checkFail("CyNDL changed frozen weights on resize");
            ndl.neural.freezeWeights = false;
            ndl.ndl.points = 203;
            ndl.ndl.steps = 1;
            ndl.ndl.spp = 7;
            if (!session.renderStep(scene, ndl) || session.stats().ndlUpdates != 7 ||
                session.stats().ndlFrames != 4 || session.stats().ndlTrainingPaths != 203 * 7)
                return checkFail("Changing CyNDL batch in place");
            ndl.ndl.model = rayxel::neural::NdlModel::Lite;
            ndl.ndl.points = 16384;
            ndl.ndl.spp = 32;
            if (!session.renderStep(scene, ndl) || session.stats().ndlUpdates != 1 ||
                session.stats().ndlTrainingPaths != 129 * 97 * 32)
                return checkFail("CyNDL Lite, max spp and clamped training points");
            ndl.ndl.model = rayxel::neural::NdlModel::Ultra;
            ndl.ndl.spp = 2;
            ndl.ndl.steps = 2;
            ndl.ndl.points = 512;
            if (!session.renderStep(scene, ndl) || session.stats().ndlUpdates != 2 ||
                session.stats().ndlTrainingPaths != 1024 || !session.readAovRgba32f(Aov::Combined, pass))
                return checkFail("CyNDL Ultra model change");
            for (float v : pass) if (!std::isfinite(v)) return checkFail("Non-finite CyNDL Ultra image");
            if (!session.renderStep(scene, ndl) || session.stats().ndlUpdates != 4)
                return checkFail("CyNDL Ultra updates");
            hub.resetNdl();
            if (!session.renderStep(scene, ndl) || session.stats().ndlUpdates != 2 ||
                session.stats().ndlFrames != 1)
                return checkFail("Resetting CyNDL");
            // Growing the inference grid must preserve both heads and the training counters.
            for (auto profile : {1u, 2u}) {
                ndl.ndl.profile = profile;
                ndl.ndl.temporal = false;
                ndl.ndlScale = 2;
                ndl.neural.freezeWeights = false;
                if (!session.renderStep(scene, ndl)) return checkFail("Training CyNDL before resize");
                ndl.neural.freezeWeights = true;
                if (!session.renderStep(scene, ndl) || !session.readAovRgba32f(Aov::Combined, pass))
                    return checkFail("CyNDL reference before resize");
                large = ndl;
                large.width = 257;
                large.height = 145;
                if (auto st = session.renderStep(scene, large); !st) return checkFail(st.message.c_str());
                if (session.stats().width != 257 || session.stats().height != 145 || session.stats().ndlTrainingPaths ||
                    !session.renderStep(scene, ndl) || session.stats().ndlUpdates != 2 || session.stats().ndlFrames != 1 ||
                    !session.readAovRgba32f(Aov::Combined, resized) || pass != resized)
                    return checkFail("CyNDL Quality/Split changed frozen weights on resize");
            }
            std::puts("[Test] CyNDL Classic, Quality and Split preserve frozen output after resize");
            // Compare the same predictions before/after temporal resolve. Use
            // second differences to separate flicker from gradual learning.
            for (auto profile : {0u, 3u}) {
                auto temporal = RenderMode::preset("cyndl").takeValue().settings;
                temporal.width = 129;
                temporal.height = 97;
                temporal.ndl.profile = profile;
                temporal.ndl.points = 4096;
                temporal.ndl.temporal = true;
                std::vector<float> raw[3], resolved[3];
                double rawChange = 0, resolvedChange = 0;
                for (unsigned f = 0; f < 48; ++f) {
                    if (auto st = session.renderStep(scene, temporal); !st) return checkFail(st.message.c_str());
                    if (f < 24) continue;
                    const auto a = f % 3, b = (f + 2) % 3, c = (f + 1) % 3;
                    if (!session.readAovRgba32f(Aov::RawCombined, raw[a]) ||
                        !session.readAovRgba32f(Aov::Combined, resolved[a])) return checkFail("CyNDL temporal AOVs");
                    if (f < 26) continue;
                    for (size_t j = 0; j < raw[a].size(); ++j) {
                        if (j % 4 == 3) continue;
                        rawChange += std::abs(raw[a][j] - 2*raw[b][j] + raw[c][j]);
                        resolvedChange += std::abs(resolved[a][j] - 2*resolved[b][j] + resolved[c][j]);
                    }
                }
                std::printf("[Test] CyNDL %s fixed-view HDR second differences: raw %.6f resolved %.6f\n",
                            temporal.ndl.profileName(), rawChange, resolvedChange);
                if (!std::isfinite(rawChange) || !(resolvedChange < rawChange))
                    return checkFail("CyNDL temporal resolve did not reduce flicker");
                // Toggle both ways, reset, change scale, move, then stop. No
                // stale history, training restart or stale motion on a still view.
                for (unsigned k = 0; k < 6; ++k) {
                    temporal.ndl.temporal = k != 0;
                    temporal.resetAccumulation = k == 2;
                    if (k == 3) temporal.ndlScale = 1;
                    if (k == 4) {
                        auto cam = scene.camera();
                        cam.position.x += .015;
                        scene.setCamera(cam);
                    }
                    if (!session.renderStep(scene, temporal) || session.stats().ndlFrames != 49 + k ||
                        !session.readAovRgba32f(Aov::RawCombined, raw[0]) ||
                        !session.readAovRgba32f(Aov::Combined, resolved[0]) ||
                        !session.readAovRgba32f(Aov::Motion, pass)) return checkFail("CyNDL temporal switching");
                    bool motion = false;
                    for (size_t j = 0; j < pass.size(); ++j) {
                        if (j % 4 < 2 && std::abs(pass[j]) > 1e-6f) motion = true;
                        if (!std::isfinite(resolved[0][j]) || (k < 4 && raw[0][j] != resolved[0][j])) {
                            std::fprintf(stderr,"CyNDL %u switch %u component %zu raw %g resolved %g\n",
                                         profile,k,j,raw[0][j],resolved[0][j]);
                            return checkFail("Stale CyNDL temporal history");
                        }
                    }
                    if (motion != (k == 4)) return checkFail("Stale CyNDL motion vectors");
                }
            }
            // Warm start, correction, and edits of the scene that keep what was learned.
            {
                using rayxel::neural::NdlStart;
                auto game = RenderMode::preset("cyndl").takeValue().settings;
                game.width = 129;
                game.height = 97;
                game.ndl.profile = 3;
                game.ndl.start = NdlStart::Cold;
                if (!session.renderStep(scene, game) || session.stats().ndlPretrained ||
                    session.stats().ndlUpdates != 2) return checkFail("CyNDL cold start");
                game.ndl.start = NdlStart::Decoder;
                for (unsigned f = 1; f <= 3; ++f) {
                    if (auto st = session.renderStep(scene, game); !st) return checkFail(st.message.c_str());
                    if (!session.stats().ndlPretrained || session.stats().ndlFrames != f)
                        return checkFail("CyNDL decoder start");
                }
                for (rayxel::u32 correction : {1u, 16u, 4u}) {
                    game.ndl.correction = correction;
                    const auto traced = correction == 1 ? 188u : 129u * 97u / correction;
                    if (auto st = session.renderStep(scene, game); !st) return checkFail(st.message.c_str());
                    if (session.stats().ndlTrainingPaths != traced || session.stats().ndlPoints != 188u)
                        return checkFail("CyNDL correction samples");
                }
                game.neural.freezeWeights = true;
                for (unsigned f = 0; f < 2; ++f)
                    if (!session.renderStep(scene, game) || session.stats().ndlFrames != 6 ||
                        session.stats().ndlTrainingPaths || session.stats().ndlProbePaths ||
                        session.stats().ndlTracedPaths != 129u * 97u / 4u)
                        return checkFail("CyNDL correction with frozen weights");
                game.neural.freezeWeights = false;
                rayxel::scene::LightDesc lamp;
                lamp.type = rayxel::scene::LightType::Point;
                lamp.position = {0, 1.5f, .3f};
                lamp.intensity = 2;
                const auto added = scene.addLight(lamp);
                if (!added) return checkFail("Adding a light");
                for (unsigned f = 7; f <= 9; ++f) {
                    lamp.position.x += .05f;
                    if (f > 7 && !scene.updateLight(added.value(), lamp)) return checkFail("Moving a light");
                    if (auto st = session.renderStep(scene, game); !st) return checkFail(st.message.c_str());
                    if (session.stats().ndlFrames != f || !session.readAovRgba32f(Aov::Combined, pass))
                        return checkFail("Editing the scene restarted CyNDL");
                    for (float v : pass) if (!std::isfinite(v)) return checkFail("Non-finite CyNDL image after an edit");
                }
                // No weights for this scene: "trained" uses the decoder.
                game.ndl.start = NdlStart::Trained;
                if (!session.renderStep(scene, game) || !session.stats().ndlPretrained || session.stats().ndlFrames != 1)
                    return checkFail("CyNDL start without scene weights");
                std::puts("[Test] CyNDL cold / decoder start, corrections and scene edits OK");
            }
            if (!session.renderStep(scene, preview) || session.stats().ndlUpdates)
                return checkFail("Leaving CyNDL");
            if (!checkNeuralMaterial(*device, hub, shaderDir)) return checkFail("CyNM material parity");
            if (!checkLightChoice(*device, shaderDir)) return checkFail("Light choice");
            if (!checkSky(*device, &hub, shaderDir, 1)) return checkFail("HDRI sampling");
            if (!checkIntegrators(*device, hub, shaderDir)) return checkFail("Integrators disagree");
            std::puts("[Test] CyNDL Lite/Balanced/Ultra, multi-spp, batch, reset, freeze, camera, scale, AOVs and pipeline switches OK");
            if (device->validationErrorCount() > 0ull || device->validationWarningCount() > 0ull) {
                std::fprintf(stderr, "[FAIL] Jalon 3 Vulkan validation: errors=%llu warnings=%llu\n",
                             static_cast<unsigned long long>(device->validationErrorCount()),
                             static_cast<unsigned long long>(device->validationWarningCount()));
                return 1;
            }
            std::printf("[Test Jalon 3] PASSED with 0 validation errors!\n");
        }
    }

    std::printf("[PASS] All RayXel Milestone 1 + 2 + 2B + 3 GPU tests passed!\n");
    return 0;
}
