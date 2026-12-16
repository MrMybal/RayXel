#include "rayxel/RayXel.hpp"
#include "../DisplayPng.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using rayxel::render::RenderMode;
    RenderMode mode;
    bool selected = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg != "--preset" && arg != "--mod" && arg != "--quality") continue;
        if (selected || (arg != "--quality" && i + 1 >= argc)) {
            std::fprintf(stderr, "Specify one preset, --quality or --mod file.rxmod\n");
            return 1;
        }
        selected = true;
        auto found = arg == "--mod" ? RenderMode::loadMod(argv[++i])
                                    : RenderMode::preset(arg == "--quality" ? "quality" : argv[++i]);
        if (!found) {
            std::fprintf(stderr, "%s\n", found.status().message.c_str());
            return 1;
        }
        mode = found.takeValue();
    }
    const auto& preset = mode.settings;
    rayxel::u32 width = 1024u;
    rayxel::u32 height = 1024u;
    rayxel::u32 totalSpp = mode.samples;
    rayxel::u32 maxBounces = preset.maxBounces;
    rayxel::u32 warmupSteps = 0u, repeats = 0u;
    rayxel::i32 deviceIndex = -1;
    std::string requiredGpu;
    bool validation = true;
    bool gpuTiming = false;
    float indirectClamp = preset.indirectClamp;
    const bool quality = mode.finalFrame;
    const bool ndl = mode.pipeline() == rayxel::render::Pipeline::CyNdl;
    bool oidn = false, oidnCpu = false, skipOidn = false;
    bool oidnFast = mode.oidnFast;
    bool nkpFast = preset.neural.nkpFast;
    bool enableNrc = preset.neural.enableNrc;
    bool enableNpg = preset.neural.enableNpg;
    bool enableNvc = preset.neural.enableNvc;
    bool enableNcc = preset.neural.enableNcc;
    bool enableBssrdf = preset.neural.enableBssrdf;
    bool enableNkp = preset.neural.enableNkp;
    bool upscale = preset.neural.nkpUpscale;
    bool neuralLook = preset.neural.g3dUseNeuralModel;
    rayxel::u32 adaptiveMin = 16u;
    bool enable3dgne = preset.neural.enable3dgne;
    bool enableNfi = preset.neural.enableNfi;
    bool enableRestir = preset.enableRestir || preset.enableRestirPt;
    bool restirPt = preset.enableRestirPt;
    rayxel::f32 adaptiveThreshold = 0.0f;
    rayxel::render::AovType displayAov = rayxel::render::AovType::Combined;
    std::string exportDof;
    std::string sceneName = "cornell";
    std::string outPpm = "cornell_box.ppm";
    std::string outHdr = "cornell_box.hdr";
    std::string outExr, outPng;
    std::string shaderDir;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextVal = [&]() -> const char* {
            if (i + 1 >= argc || std::string_view(argv[i+1]).starts_with("--")) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--help") {
            std::puts("rayxel_cli [--scene cornell|showcase] [--width W --height H --spp N --bounces N]\n"
                      "  [--preset realtime|realtime-pt|progressive|neural|balanced|quality|cyndl | --mod file.rxmod]\n"
                      "  [--dof off|physical|realtime|neural-realtime|neural-pt --focus METRES --f-stop F] (24 mm sensor height)\n"
                      "  [--dof-debug 0..7 --dof-strict 0|1 --dof-temporal 0|1 --dof-model PATH --dof-cap PX]\n"
                      "  [--dof-export FILE --dof-blades 0|3..32 --dof-rotation RAD]\n"
                      "  [--quality] Native offline path tracing, 512 spp, 12 bounces, final OIDN\n"
                      "  [--nrc --npg --nvc --ncc --bssrdf | --neural] --neural selects all five transport modules for Wavefront or ReSTIR PT\n"
                      "  [--preset cyndl --frames N --ndl-scale 1|2|4 --ndl-model lite|balanced|ultra]\n"
                      "  [--ndl-profile classic|quality|split|game --ndl-grid 0|1 --ndl-log 0|1 --ndl-mixed 0|1 --ndl-temporal 0|1 --ndl-seed N] [--gpu-timing]\n"
                      "  [--ndl-gtao 0|1 --ndl-ssgi 0|1] screen effects for game\n"
                      "  [--require-gpu substring] [--gpu-timing uses one sample per PT step]\n"
                      "  [--ndl-spp 1..32 --ndl-points auto|1..16384 --ndl-steps 1|2] paths per point, training points and updates per frame\n"
                      "  [--warmup N] train for N steps, reset accumulation and freeze weights\n"
                      "  [--repeat N] benchmark quality mode N times after one warm-up\n"
                      "  [--clamp-indirect N] limit indirect luminance (default 10 in quality mode, 0 disables)\n"
                      "  [--oidn | --oidn-fast | --no-oidn] [--oidn-cpu] [--spp N --bounces N] override preset\n"
                      "  [--nkp-fast] enable temporal CyNKP without spatial refinement (also works with --upscale)\n"
                      "  [--restir | --restir-pt] [--nkp | --upscale] [--3dgne | --3dgne-model] [--nfi]\n"
                      "  [--adaptive threshold --adaptive-min N] [--aov 0..16]\n"
                      "  [--out file.ppm | --no-ppm] [--hdr file.hdr | --no-hdr] [--png file.png] [--exr file.exr]");
            return 0;
        }
        if (arg == "--quality") continue;
        if (arg == "--preset" || arg == "--mod") { ++i; continue; }
        else if (arg == "--clamp-indirect") {
            const char* text = nextVal();
            char* end = nullptr;
            indirectClamp = std::strtof(text, &end);
            if (end == text || *end || !std::isfinite(indirectClamp) || indirectClamp < 0) {
                std::fprintf(stderr, "Expected a finite nonnegative indirect clamp.\n");
                return 1;
            }
        }
        else if (arg == "--repeat") {
            repeats = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
            if (!repeats || repeats > 100) {
                std::fprintf(stderr, "Expected 1..100 repetitions.\n");
                return 1;
            }
        }
        else if (arg == "--oidn") { oidn = true; oidnFast = false; }
        else if (arg == "--oidn-fast") oidn = oidnFast = true;
        else if (arg == "--oidn-cpu") oidn = oidnCpu = true;
        else if (arg == "--no-oidn") skipOidn = true;
        else if (arg == "--width") width = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--height") height = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg.starts_with("--ndl-")) {
            if (auto st = mode.setNdlOption(std::string_view(arg).substr(6), nextVal()); !st) {
                std::fprintf(stderr, "%s\n", st.message.c_str()); return 1;
            }
        }
        else if (arg == "--spp" || (ndl && arg == "--frames")) totalSpp = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--bounces") maxBounces = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--warmup") warmupSteps = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--device") deviceIndex = static_cast<rayxel::i32>(std::strtol(nextVal(), nullptr, 10));
        else if (arg == "--no-validation") validation = false;
        else if (arg == "--gpu-timing") gpuTiming = true;
        else if (arg == "--require-gpu") requiredGpu = nextVal();
        else if (arg == "--nrc") enableNrc = true;
        else if (arg == "--npg") enableNpg = true;
        else if (arg == "--nvc") enableNvc = true;
        else if (arg == "--ncc") enableNcc = true;
        else if (arg == "--bssrdf") enableBssrdf = true;
        else if (arg == "--upscale") enableNkp = upscale = true;
        else if (arg == "--3dgne-model") enable3dgne = neuralLook = true;
        else if (arg == "--adaptive-min") adaptiveMin = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--nkp") { enableNkp = true; upscale = false; }
        else if (arg == "--nkp-fast") enableNkp = nkpFast = true;
        else if (arg == "--3dgne") enable3dgne = true;
        else if (arg == "--nfi") enableNfi = true;
        else if (arg == "--restir-pt") enableRestir = restirPt = true;
        else if (arg == "--restir") { enableRestir = true; restirPt = false; }
        else if (arg == "--adaptive") adaptiveThreshold = std::strtof(nextVal(), nullptr);
        else if (arg == "--aov") displayAov = static_cast<rayxel::render::AovType>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--neural") { enableNrc = enableNpg = enableNvc = enableNcc = enableBssrdf = true; }
        else if(arg=="--dof-export")exportDof=nextVal();
        else if(arg=="--dof"||arg=="--focus"||arg=="--f-stop"||arg.starts_with("--dof-")){
            auto key=arg.substr(2);std::replace(key.begin(),key.end(),'-','_');
            if(auto st=mode.setDofOption(key,nextVal());!st){std::fprintf(stderr,"%s\n",st.message.c_str());return 1;}
        }
        else if (arg == "--scene") sceneName = nextVal();
        else if (arg == "--out") outPpm = nextVal();
        else if (arg == "--hdr") outHdr = nextVal();
        else if (arg == "--png") outPng = nextVal();
        else if (arg == "--exr") outExr = nextVal();
        else if (arg == "--shaders") shaderDir = nextVal();
        else if (arg == "--no-hdr") outHdr.clear();
        else if (arg == "--no-ppm") outPpm.clear();
        else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    const bool transportModels = enableNrc || enableNpg || enableNvc || enableNcc || enableBssrdf;
    if (ndl && (enableRestir || transportModels || enableNkp || indirectClamp > 0 ||
                adaptiveThreshold > 0 || oidn || maxBounces < 1u || maxBounces > 32u)) {
        std::fprintf(stderr, "CyNDL requires 1..32 bounces and replaces PT, adaptive sampling, CyNKP and OIDN.\n");
        return 1;
    }
    if (enableRestir && !restirPt && transportModels) {
        std::fprintf(stderr, "Neural transport requires --restir-pt or Wavefront PT. DI/GI supports post-processing only.\n");
        return 1;
    }
    if (repeats && !quality) {
        std::fprintf(stderr, "--repeat requires --quality\n");
        return 1;
    }
    if (quality) {
        if (enableRestir || upscale) {
            std::fprintf(stderr, "--quality requires native progressive rendering without ReSTIR or upscaling.\n");
            return 1;
        }
    }
    if (oidn && skipOidn) {
        std::fprintf(stderr, "Conflicting OIDN switches.\n");
        return 1;
    }
    const bool idleOidn = mode.oidnIdle && !skipOidn && !upscale && !enableRestir;
    oidn = oidn || idleOidn || (mode.oidn && !skipOidn);
    if (oidn && !rayxel::render::RenderSession::hasOidn()) {
        std::fprintf(stderr, "OIDN unavailable in this build. Use --no-oidn or rebuild with RAYXEL_ENABLE_OIDN=ON.\n");
        return 1;
    }
    if (indirectClamp > 0 && enableRestir && !restirPt) {
        std::fprintf(stderr, "--clamp-indirect requires Wavefront or ReSTIR PT.\n");
        return 1;
    }
    if(mode.dof==4||!exportDof.empty()){
        if(!exportDof.empty()&&mode.dof!=4&&mode.dof!=1){std::fprintf(stderr,"Export needs a physical lens\n");return 1;}
        if(!ndl&&!enableRestir&&(enableNkp||enableNfi||enable3dgne||oidn||adaptiveThreshold>0||
            (totalSpp!=1&&totalSpp!=2&&totalSpp!=4))){
            std::fprintf(stderr,"Use native Wavefront, 1/2/4 spp without adaptive sampling or denoising\n");return 1;
        }
        if((ndl||enableRestir)&&(mode.settings.dofStrict||!exportDof.empty())){
            std::fprintf(stderr,"No complete lens samples for this pipeline\n");return 1;
        }
    }
    if (!width || !height || !maxBounces || maxBounces > 32 || !totalSpp || (sceneName != "cornell" && sceneName != "showcase") ||
        (adaptiveThreshold > 0 && (upscale || enableRestir))) {
        std::fprintf(stderr, "Invalid scene or dimensions, or adaptive sampling outside progressive mode. See --help.\n");
        return 1;
    }
    if (shaderDir.empty()) {
        std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
        shaderDir = std::filesystem::exists(exeDir / "shaders") ? (exeDir / "shaders").string() : "shaders";
    }

    rayxel::neural::NeuralDeviceRequest neuralReq{};
    rayxel::rhi::DeviceDesc dd{};
    dd.applicationName = "RayXel CLI";
    dd.pipelineCachePath = (std::filesystem::path(argv[0]).parent_path() / "rayxel_cli.vkcache").string();
    dd.enableValidation = validation;
    dd.headless = true;
    dd.preferredDeviceIndex = deviceIndex;
    dd.hostDeviceRequest = neuralReq.callback();

    auto devRes = rayxel::rhi::createVulkanDevice(dd);
    if (!devRes) {
        std::fprintf(stderr, "Failed to create Vulkan device: %s\n", devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();
    if (!requiredGpu.empty() && device->capabilities().deviceName.find(requiredGpu) == std::string::npos) {
        std::fprintf(stderr, "Required GPU unavailable, skipping render.\n");
        return 1;
    }

    rayxel::neural::NeuralHub neuralHub{};
    const bool wantNeural = ndl || enableNrc || enableNpg || enableNvc || enableNcc || enableBssrdf ||
                            enableNkp || enable3dgne || enableNfi;
    if (wantNeural && !neuralReq.usable()) {
        std::fprintf(stderr, "CyNNL unavailable on this device. Cannot run the requested neural passes.\n");
        return 1;
    }
    if (wantNeural) {
        if (auto st = neuralHub.initialize(*device, neuralReq, {-1.2f, -0.2f, -1.2f}, {1.2f, 2.2f, 1.2f}); !st) {
            std::fprintf(stderr, "NeuralHub init failed: %s\n", st.message.c_str());
            return 1;
        }
    }

    const auto nInfo = neuralHub.info();
    std::printf("[RayXel %s] GPU: %s (Vulkan %u.%u.%u, RayQuery=%s, Neural=%s infer=%s train=%s)\n",
                rayxel::versionString(),
                device->capabilities().deviceName.c_str(),
                device->capabilities().apiVersionMajor,
                device->capabilities().apiVersionMinor,
                device->capabilities().apiVersionPatch,
                device->capabilities().hasRayQuery ? "yes" : "no",
                nInfo.available ? "ON" : "OFF",
                nInfo.available ? nInfo.inferBackend.c_str() : "-",
                nInfo.available ? nInfo.trainBackend.c_str() : "-");

    rayxel::scene::Scene scene(*device);
    rayxel::Status sceneSt = (sceneName == "showcase")
        ? rayxel::scene::populateNeuralShowcaseScene(scene)
        : rayxel::scene::populateCornellBoxScene(scene);
    if (!sceneSt) {
        std::fprintf(stderr, "Failed to build scene: %s\n", sceneSt.message.c_str());
        return 1;
    }

    if (mode.dof) {
        auto camera = scene.camera();
        camera.dofMode = static_cast<rayxel::scene::DofMode>(mode.dof);
        camera.apertureRadius = .006f / (mode.fStop * std::tan(camera.verticalFovDeg * .00872664626f));
        camera.focusDistance = mode.focus;
        scene.setCamera(camera);
    }
    rayxel::render::RenderSession session(*device);
    if (auto st = session.initialize(shaderDir); !st) {
        std::fprintf(stderr, "Failed to init RenderSession (%s): %s\n",
                     shaderDir.c_str(), st.message.c_str());
        return 1;
    }
    if (neuralHub.isInitialized()) {
        session.setNeuralHub(&neuralHub);
    }

    auto rs = preset;
    rs.gpuTiming = gpuTiming;
    rs.dofExport=!exportDof.empty();
    if (selected) std::printf("[RayXel CLI] Mode %s\n", mode.name.c_str());
    rs.width = width;
    rs.height = height;
    rs.maxBounces = maxBounces;
    rs.indirectClamp = indirectClamp;
    rs.toneMap = rayxel::render::ToneMapOperator::AgX;
    rs.displayAov = displayAov;
    rs.adaptiveThreshold = adaptiveThreshold;
    if (enableRestir) rs.profile = rayxel::render::RenderProfile::RealtimePreview;
    else if (wantNeural && !ndl) rs.profile = rayxel::render::RenderProfile::OfflineNeural;
    rs.enableRestirPt = restirPt;
    if (restirPt) std::printf("[RayXel CLI] PT candidates=%u MIS=%d\n", rs.ptCandidates, rs.ptMis ? 1 : 0);
    if (restirPt && transportModels)
        std::puts("[RayXel CLI] Neural ReSTIR PT: batched path replay, one output sample per frame");
    if (enableNrc) std::printf("[RayXel CLI] NRC bounce=%u\n", rs.neural.nrcCacheBounce);
    rs.enableRestir = enableRestir;
    rs.adaptiveMinSamples = adaptiveMin;
    rs.neural.nkpUpscale = upscale;
    rs.neural.g3dUseNeuralModel = neuralLook;
    rs.neural.enableNrc = enableNrc;
    rs.neural.enableNpg = enableNpg;
    rs.neural.enableNvc = enableNvc;
    rs.neural.enableNcc = enableNcc;
    // A material can only use one subsurface integrator at a time.
    if (enableBssrdf) rs.randomWalkSss = false;
    rs.neural.enableBssrdf = enableBssrdf;
    rs.neural.enableNkp = enableNkp;
    rs.neural.nkpFast = nkpFast;
    if (nkpFast) std::puts("[RayXel CLI] CyNKP fast: temporal only, no A-Trous refinement");
    rs.neural.enable3dgne = enable3dgne;
    rs.neural.enableNfi = enableNfi;
    if (enableNfi) rs.stabilize = false;

    // Optional online warmup before resetting accumulation & freezing weights
    if (neuralHub.isInitialized() && warmupSteps > 0u) {
        rs.samplesPerStep = 1u;
        const auto start = std::chrono::steady_clock::now();
        rs.neural.freezeWeights = false;
        for (rayxel::u32 w = 0u; w < warmupSteps; ++w) {
            if (auto st = session.renderStep(scene, rs); !st) {
                std::fprintf(stderr, "warmup renderStep failed: %s\n", st.message.c_str());
                return 1;
            }
        }
        rs.resetAccumulation = true;
        rs.neural.freezeWeights = true;
        const double trainMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("[RayXel CLI] Model preparation and %u warmup steps %.2f ms (weights now frozen)\n",
                    warmupSteps, trainMs);
    }

    using Clock = std::chrono::steady_clock;
    for (rayxel::u32 run = 0; run <= repeats; ++run) {
        const bool warmup = repeats && run == 0;
        if (repeats) rs.resetAccumulation = true;
        const auto start = Clock::now();
        rayxel::u32 remaining = totalSpp;
        double totalMs = 0.0, firstMs = 0.0;
        rayxel::u32 steps = 0, interpolated = 0;
        std::vector<double> gpu[4];
        auto recordStep = [&]() {
            if (gpuTiming && (steps || totalSpp == 1 || mode.dof>=3)) {
                gpu[0].push_back(session.stats().gpuStepMs);
                gpu[1].push_back(session.stats().gpuPathsMs);
                gpu[2].push_back(session.stats().gpuNdlMs);
                gpu[3].push_back(session.stats().gpuDofMs);
            }
            if (steps++ == 0) firstMs = session.stats().lastStepMs;
            totalMs += session.stats().lastStepMs;
            if (session.hasInterpolatedFrame()) ++interpolated;
        };
        if (ndl || enableRestir || enableNkp || enableNfi) {
            // Frame-by-frame stepping so temporal history (ReSTIR / CyNKP / CyNFI) accumulates across frames
            for (rayxel::u32 f = 0u; f < remaining; ++f) {
                rs.samplesPerStep = 1u;
                if (auto st = session.renderStep(scene, rs); !st) {
                    std::fprintf(stderr, "renderStep failed: %s\n", st.message.c_str());
                    return 1;
                }
                rs.resetAccumulation = false;
                recordStep();
            }
        } else {
            while (remaining > 0u) {
                rs.samplesPerStep = gpuTiming && mode.dof!=4 && !rs.dofExport ? 1u : std::min(remaining, 8u);
                if (auto st = session.renderStep(scene, rs); !st) {
                    std::fprintf(stderr, "renderStep failed: %s\n", st.message.c_str());
                    return 1;
                }
                rs.resetAccumulation = false;
                recordStep();
                remaining -= rs.samplesPerStep;
            }
        }

        const auto traced = Clock::now();
        if (oidn) {
            if (auto st = session.denoiseOidn(oidnCpu, oidnFast, idleOidn); !st) {
                std::fprintf(stderr, "Final OIDN pass failed: %s\n", st.message.c_str());
                return 1;
            }
        }
        auto end = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start).count();
        const double oidnMs = oidn ? std::chrono::duration<double, std::milli>(end - traced).count() : 0.0;
        if (repeats) {
            std::printf("[Benchmark] %s=%u trace=%.2f oidn=%.2f total=%.2f ms\n",
                        warmup ? "warmup" : "run", run, ms - oidnMs, oidnMs, ms);
        }
        if (run < repeats) continue;
        if (oidn) {
            std::printf("[RayXel CLI] OIDN RT %s (%s, %s) %.2f ms including transfers\n", oidnFast ? "fast" : "high",
                        session.oidnBackend().data(), idleOidn ? "raw+albedo+normal" : upscale ? "color" : "color+albedo+normal", oidnMs);
        }
        if (ndl) {
            std::printf("[RayXel CLI] CyNDL OnlineLive %ux%u scale=1/%u updates=%llu training paths/frame=%u %s in %.2f ms\n",
                        width, height, rs.ndlScale, static_cast<unsigned long long>(session.stats().ndlUpdates),
                        session.stats().ndlTrainingPaths, rs.neural.freezeWeights ? "frozen" : "learning", totalMs);
            std::printf("[CyNDL] model=%s training frames=%llu points/frame=%u spp/point=%u steps/frame=%u bounces=%u\n",
                        rs.ndl.modelName(), static_cast<unsigned long long>(session.stats().ndlFrames),
                        session.stats().ndlPoints, rs.ndl.spp, rs.ndl.steps, rs.maxBounces);
            if (rs.ndl.profile == 3)
                std::printf("  CyNDL game: probe paths=%u/frame, grid blend=%d, GTAO=%d SSGI=%d\n",
                            session.stats().ndlProbePaths, int(rs.ndl.grid), int(rs.ndl.gtao), int(rs.ndl.ssgi));
            if (rs.ndl.profile)
                std::printf("  CyNDL %s, log=%d mixed=%d temporal=%d seed=%u\n", rs.ndl.profileName(),
                    int(rs.ndl.logHDR), int(rs.ndl.mixed), int(rs.ndl.temporal), rs.ndl.seed);
        } else std::printf("[RayXel CLI] Rendered %ux%u @ %u spp (%u bounces, NRC=%d NPG=%d NVC=%d NCC=%d CyBSSRDF=%d Walk=%d NKP=%d 3DGNE=%d NFI=%d ReSTIR=%s) in %.2f ms (%.2f ms/step)\n",
                    width, height, session.stats().accumulatedSamples, maxBounces,
                    enableNrc ? 1 : 0, enableNpg ? 1 : 0, enableNvc ? 1 : 0,
                    enableNcc ? 1 : 0, enableBssrdf ? 1 : 0, rs.randomWalkSss ? 1 : 0,
                    enableNkp ? 1 : 0, enable3dgne ? 1 : 0, enableNfi ? 1 : 0, restirPt ? "PT" : enableRestir ? "DI/GI" : "off",
                    totalMs, totalMs / steps);
        std::printf("[RayXel CLI] %u steps, first=%.2f ms, subsequent mean=%.2f ms, interpolated=%u, NKP scale=%ux\n",
                    steps, firstMs, steps > 1 ? (totalMs - firstMs) / (steps - 1) : 0.0, interpolated, upscale ? 2 : 1);
        if (!quality && (ndl || enableRestir || enableNkp || enableNfi) && steps > 1 && totalMs > firstMs) {
            const double frameMs = (totalMs - firstMs) / (steps - 1);
            std::printf("[RayXel CLI] Render %.2f ms/frame | %.1f FPS (compute only, first frame excluded)\n",
                        frameMs, 1000.0 / frameMs);
        }
        if (!gpu[0].empty()) {
            std::printf("[GPU] n=%zu neuralMiB=%.2f", gpu[0].size(), double(neuralHub.info().allocatedDeviceBytes)/1048576.);
            int j = 0;
            for (auto label : {"step", "paths", "ndl", "dof"}) {
                auto& times = gpu[j++];
                std::sort(times.begin(), times.end());
                std::printf(" %s_ms_p50_p95=%.4f,%.4f", label, times[(times.size()-1)/2], times[(95*times.size()-1)/100]);
            }
            std::puts("");
        }

        if (transportModels) {
            const auto info = neuralHub.info();
            auto active = [](bool enabled, bool ready) { return !enabled ? "off" : ready ? "ready" : "missing"; };
            std::printf("[RayXel CLI] CyNRC=%s CyNPG=%s CyNVC=%s CyNCC=%s CyBSSRDF=%s\n",
                        active(enableNrc, info.nrcReady), active(enableNpg, info.npgReady),
                        active(enableNvc, info.nvcReady), active(enableNcc, info.nccReady),
                        active(enableBssrdf, info.bssrdfReady));
        }
        if (enableNkp || enable3dgne || enableNfi) {
            const auto info = neuralHub.info();
            std::printf("[RayXel CLI] CyNKP=%s Cy3DGNE=%s CyNFI=%s\n",
                        !enableNkp ? "off" : info.nkpNeural ? "neural" : "analytical",
                        !enable3dgne ? "off" : (neuralLook && info.g3dModelLoaded) ? "model" : "analytical",
                        !enableNfi ? "off" : info.nfiNeural ? "neural" : "analytical");
        }
        if (indirectClamp > 0) std::printf("[RayXel CLI] Indirect clamp %.3f\n", indirectClamp);
    }
    if(!exportDof.empty()){
        if(auto st=session.exportLens(exportDof);!st){std::fprintf(stderr,"%s\n",st.message.c_str());return 1;}
    }
    if (!outPng.empty()) {
        if (!rayxel::app::saveDisplayPng(session, width, height, outPng)) {
            std::fprintf(stderr, "PNG export failed: %s\n", outPng.c_str());
            return 1;
        }
        std::printf("[RayXel CLI] Saved %s\n", outPng.c_str());
    }
    if (!outPpm.empty()) {
        if (auto st = session.saveDisplayPpm(outPpm); !st) {
            std::fprintf(stderr, "saveDisplayPpm failed: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("[RayXel CLI] Saved %s\n", outPpm.c_str());
    }
    if (!outHdr.empty()) {
        if (auto st = session.saveCombinedHdr(outHdr); !st) {
            std::fprintf(stderr, "saveCombinedHdr failed: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("[RayXel CLI] Saved %s\n", outHdr.c_str());
    }
    if (!outExr.empty()) {
        if (auto st = session.saveMultiLayerExr(outExr); !st) {
            std::fprintf(stderr, "saveMultiLayerExr failed: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("[RayXel CLI] Saved %s\n", outExr.c_str());
    }

    std::printf("[RayXel CLI] Validation=%s errors=%llu warnings=%llu\n", device->validationEnabled() ? "on" : "off",
                static_cast<unsigned long long>(device->validationErrorCount()),
                static_cast<unsigned long long>(device->validationWarningCount()));
    return (device->validationErrorCount() == 0ull) ? 0 : 2;
}
