// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/profiler.hpp"
#include "cynrc/core/cornell_scene.hpp"
#include "cynrc/vk/cornell_renderer.hpp"
#include "cynrc/vk/session.hpp"
#include "vk_test_harness.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace cynrc;
using namespace cynrc::vk;
using namespace cynrc::vk::test;

namespace {

const char* presetName(NrcPreset p) noexcept {
    switch (p) {
    case NrcPreset::Ultra:    return "Ultra (4x64 HG12)";
    case NrcPreset::Balanced: return "Balanced (3x64 HG10)";
    case NrcPreset::Lite:     return "Lite (2x32 TriWave)";
    }
    return "Unknown";
}

const char* backendName(cynnl::ExecutionBackend b) noexcept {
    switch (b) {
    case cynnl::ExecutionBackend::GpuFp16:    return "GpuFp16";
    case cynnl::ExecutionBackend::GpuDp4a:    return "GpuDp4a";
    case cynnl::ExecutionBackend::GpuCoopMat: return "GpuCoopMat";
    case cynnl::ExecutionBackend::GpuCoopVec: return "GpuCoopVec";
    default:                                  return "Other";
    }
}

double median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

// CyNNL 0.3: every record* returns a Status; a failed recording aborts the benchmark run.
bool checkRec(const cynnl::Status& st, const char* what) {
    if (!st.ok()) {
        std::cerr << what << " failed: " << st.message << '\n';
        return false;
    }
    return true;
}

void runPerfBenchmarks(VkTestHarness& h) {
    const auto& ctx = h.ctx();
    auto profRes = cynnl::vk::VkTimestampProfiler::create(ctx, 32u);
    if (!profRes.ok()) {
        std::cerr << "Failed to create VkTimestampProfiler: " << profRes.status().message << "\n";
        return;
    }
    auto& prof = profRes.value();

    struct ResDef { const char* label; uint32_t w; uint32_t h; };
    const std::array<ResDef, 2> resolutions = {{
        {"1080p", 1920u, 1080u},
        {"1440p", 2560u, 1440u}
    }};

    const std::array<NrcPreset, 3> presets = {NrcPreset::Ultra, NrcPreset::Balanced, NrcPreset::Lite};

    // Use a single 1440p Cornell renderer to generate realistic G-Buffer + Wavefront queries/suffixes
    constexpr uint32_t kMaxW = 2560u;
    constexpr uint32_t kMaxH = 1440u;
    auto ren1440Res = VkCornellRenderer::create(ctx, kMaxW, kMaxH);
    auto ren1080Res = VkCornellRenderer::create(ctx, 1920u, 1080u);
    if (!ren1440Res.ok() || !ren1080Res.ok()) {
        std::cerr << "Failed to create VkCornellRenderer for benchmarks\n";
        return;
    }
    auto& ren1440 = ren1440Res.value();
    auto& ren1080 = ren1080Res.value();
    CornellSceneParams scene{};

    std::cout << std::fixed << std::setprecision(3);

    // =========================================================================
    // 1. Mode 1 Wavefront PT Resolve (1080p & 1440p)
    // =========================================================================
    std::cout << "\n=== 1. Mode 1 Wavefront PT Resolve (PrepareQueries + CyNNL InferIndirect + Composite) ===\n";
    std::cout << std::left << std::setw(22) << "Preset"
              << std::setw(8) << "Res"
              << std::setw(12) << "Backend"
              << std::right << std::setw(10) << "Prep(ms)"
              << std::setw(11) << "Infer(ms)"
              << std::setw(11) << "Comp(ms)"
              << std::setw(11) << "Total(ms)" << "\n";
    std::cout << std::string(85, '-') << "\n";

    for (NrcPreset preset : presets) {
        NrcConfig cfg = NrcConfig::makePreset(preset, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
        cfg.trainBatchSize = 16384u;

        // Note: on RTX 3090 (CoopMat W64), CoopMat is fastest for 3x64/4x64 while CoopVec is fastest for 2x32;
        // default Auto lets CyNNL choose its best backend dynamically.
        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.maxQueries = kMaxW * kMaxH;
        vci.maxTrainRecords = 32768u;
        vci.maxTrainVertices = 65536u;
        vci.maxRasterWidth = kMaxW;
        vci.maxRasterHeight = kMaxH;

        auto sessRes = VkNrcSession::create(ctx, vci);
        if (!sessRes.ok()) {
            std::cerr << "VkNrcSession::create failed: " << sessRes.status().message << "\n";
            continue;
        }
        auto& sess = sessRes.value();
        (void)sess.resetCache(h.queue(), h.commandPool(), 42ull);

        for (const auto& r : resolutions) {
            VkCornellRenderer& ren = (r.w == 1920u) ? ren1080 : ren1440;
            // Populate realistic Cornell Box queries once (~75-85% of screen pixels hit diffuse bounce 1)
            if (!checkRec(h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
                sess.recordBeginFrame(cmd);
                return ren.recordPathTraceNrc(cmd, scene, sess, 1u, 1u, 50u, /*runTraining=*/true, /*forceFirstBounce=*/true, true);
            }), "recordPathTraceNrc")) return;

            std::vector<double> tPrep, tInfer, tComp, tTot;
            constexpr int kWarmup = 3;
            constexpr int kRuns = 7;
            for (int it = 0; it < kWarmup + kRuns; ++it) {
                if (!checkRec(h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
                    prof.reset(cmd, 8u);
                    return sess.recordResolveQueries(cmd, ren.hdrFramebuffer(), ren.pixelCount(),
                                                     /*useEma=*/true, /*useAtomicAccum=*/false, &prof, 0u);
                }), "recordResolveQueries")) return;
                if (it >= kWarmup) {
                    auto ts = prof.readResults(4u).value();
                    tPrep.push_back(prof.ticksToMs(ts[0], ts[1]));
                    tInfer.push_back(prof.ticksToMs(ts[1], ts[2]));
                    tComp.push_back(prof.ticksToMs(ts[2], ts[3]));
                    tTot.push_back(prof.ticksToMs(ts[0], ts[3]));
                }
            }

            std::cout << std::left << std::setw(22) << presetName(preset)
                      << std::setw(8) << r.label
                      << std::setw(12) << backendName(sess.network().activeInferBackend())
                      << std::right << std::setw(10) << median(tPrep)
                      << std::setw(11) << median(tInfer)
                      << std::setw(11) << median(tComp)
                      << std::setw(11) << median(tTot) << "\n";
        }
    }

    // =========================================================================
    // 2. Online Self-Training (Bootstrap + Resolve + 1 / 2 / 4 steps x 16384)
    // =========================================================================
    std::cout << "\n=== 2. Online Self-Training (Bootstrap + Resolve + CyNNL Train x 16384 samples) ===\n";
    std::cout << std::left << std::setw(22) << "Preset"
              << std::setw(11) << "Backend"
              << std::right << std::setw(10) << "Boot(ms)"
              << std::setw(12) << "Resolve(ms)"
              << std::setw(10) << "1stp(ms)"
              << std::setw(10) << "2stp(ms)"
              << std::setw(10) << "4stp(ms)" << "\n";
    std::cout << std::string(85, '-') << "\n";

    for (NrcPreset preset : presets) {
        NrcConfig cfg = NrcConfig::makePreset(preset, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
        cfg.trainBatchSize = 16384u;
        cfg.bootstrapMinTrainSteps = 0u; // Ensure bootstrap is always active during timing

        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.maxQueries = 1920u * 1080u;
        vci.maxTrainRecords = 32768u;
        vci.maxTrainVertices = 65536u;
        vci.maxRasterWidth = 64u;
        vci.maxRasterHeight = 64u;

        auto sess = VkNrcSession::create(ctx, vci).value();
        (void)sess.resetCache(h.queue(), h.commandPool(), 42ull);

        // Populate ~40k training suffixes (~65k vertices) from 1080p Cornell Box (2% = stride 50 -> ~41k suffixes)
        if (!checkRec(h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
            sess.recordBeginFrame(cmd);
            return ren1080.recordPathTraceNrc(cmd, scene, sess, 1u, 1u, 50u, true, true, true);
        }), "recordPathTraceNrc")) return;

        double medBoot = 0.0, medRes = 0.0;
        double medTot[3] = {0.0, 0.0, 0.0};
        const uint32_t stepCounts[3] = {1u, 2u, 4u};

        for (int si = 0; si < 3; ++si) {
            std::vector<double> vBoot, vRes, vTot;
            constexpr int kWarmup = 3;
            constexpr int kRuns = 7;
            for (int it = 0; it < kWarmup + kRuns; ++it) {
                if (!checkRec(h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
                    prof.reset(cmd, 8u);
                    return sess.recordTrain(cmd, stepCounts[si], &prof, 0u);
                }), "recordTrain")) return;
                if (it >= kWarmup) {
                    auto ts = prof.readResults(4u).value();
                    vBoot.push_back(prof.ticksToMs(ts[0], ts[1]));
                    vRes.push_back(prof.ticksToMs(ts[1], ts[2]));
                    vTot.push_back(prof.ticksToMs(ts[0], ts[3]));
                }
            }
            if (si == 0) {
                medBoot = median(vBoot);
                medRes = median(vRes);
            }
            medTot[si] = median(vTot);
        }

        std::cout << std::left << std::setw(22) << presetName(preset)
                  << std::setw(11) << backendName(sess.network().activeTrainBackend())
                  << std::right << std::setw(10) << medBoot
                  << std::setw(12) << medRes
                  << std::setw(10) << medTot[0]
                  << std::setw(10) << medTot[1]
                  << std::setw(10) << medTot[2] << "\n";
    }

    // =========================================================================
    // 3. Mode 3 Raster GI (Full vs Half+Bilateral vs Quarter+Bilateral @ 1080p & 1440p)
    // =========================================================================
    std::cout << "\n=== 3. Mode 3 Raster GI (Full-res vs Half+Bilateral vs Quarter+Bilateral) ===\n";
    std::cout << std::left << std::setw(22) << "Preset"
              << std::setw(8) << "Res"
              << std::setw(10) << "Mode"
              << std::right << std::setw(10) << "Pack(ms)"
              << std::setw(11) << "Infer(ms)"
              << std::setw(12) << "Upsmp(ms)"
              << std::setw(11) << "Total(ms)" << "\n";
    std::cout << std::string(84, '-') << "\n";

    // Pre-generate G-Buffers once
    if (!checkRec(h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
        if (auto st = ren1080.recordGenerateGBuffer(cmd, scene, 1u); !st.ok()) return st;
        return ren1440.recordGenerateGBuffer(cmd, scene, 1u);
    }), "recordGenerateGBuffer")) return;

    const std::array<std::pair<const char*, RasterGiResolution>, 3> giModes = {{
        {"Full",    RasterGiResolution::Full},
        {"Half",    RasterGiResolution::Half},
        {"Quarter", RasterGiResolution::Quarter}
    }};

    for (NrcPreset preset : presets) {
        NrcConfig cfg = NrcConfig::makePreset(preset, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
        VkNrcCreateInfo vci{};
        vci.config = cfg;
        vci.maxQueries = 65536u;
        vci.maxTrainRecords = 16384u;
        vci.maxTrainVertices = 32768u;
        vci.maxRasterWidth = kMaxW;
        vci.maxRasterHeight = kMaxH;

        auto sess = VkNrcSession::create(ctx, vci).value();
        (void)sess.resetCache(h.queue(), h.commandPool(), 42ull);

        for (const auto& r : resolutions) {
            VkCornellRenderer& ren = (r.w == 1920u) ? ren1080 : ren1440;
            for (const auto& [mLabel, mRes] : giModes) {
                std::vector<double> vPack, vInf, vUp, vTot;
                constexpr int kWarmup = 3;
                constexpr int kRuns = 7;
                const auto giIn = ren.rasterGiInputs(mRes);
                for (int it = 0; it < kWarmup + kRuns; ++it) {
                    if (!checkRec(h.recordAndSubmit([&](VkCommandBuffer cmd) -> cynnl::Status {
                        prof.reset(cmd, 8u);
                        return sess.recordRasterGi(cmd, giIn, ren.indirectGiBuffer(), true, &prof, 0u);
                    }), "recordRasterGi")) return;
                    if (it >= kWarmup) {
                        auto ts = prof.readResults(4u).value();
                        vPack.push_back(prof.ticksToMs(ts[0], ts[1]));
                        vInf.push_back(prof.ticksToMs(ts[1], ts[2]));
                        vUp.push_back(prof.ticksToMs(ts[2], ts[3]));
                        vTot.push_back(prof.ticksToMs(ts[0], ts[3]));
                    }
                }
                std::cout << std::left << std::setw(22) << presetName(preset)
                          << std::setw(8) << r.label
                          << std::setw(10) << mLabel
                          << std::right << std::setw(10) << median(vPack)
                          << std::setw(11) << median(vInf)
                          << std::setw(12) << median(vUp)
                          << std::setw(11) << median(vTot) << "\n";
            }
        }
    }
}

void runCornellDumpAndQuality(VkTestHarness& h, const std::filesystem::path& dumpDir, uint32_t res) {
    const auto& ctx = h.ctx();
    auto ren = VkCornellRenderer::create(ctx, res, res).value();

    CornellSceneParams sceneA{};
    CornellSceneParams sceneB{};
    sceneB.light.center = {0.38f, 0.998f, 0.25f};
    sceneB.light.emission = {2.0f, 10.5f, 18.0f};

    std::cout << "\n=== 4. Cornell Box GPU Quality & Visual Dump (" << res << "x" << res << ") ===\n";

    auto gtA = ren.renderReference(h.queue(), h.commandPool(), sceneA, 256u, 8u).value();
    auto oneBounce = ren.renderReference(h.queue(), h.commandPool(), sceneA, 256u, 1u).value();
    auto gtB = ren.renderReference(h.queue(), h.commandPool(), sceneB, 256u, 8u).value();
    auto gtInd = ren.renderReference(h.queue(), h.commandPool(), sceneA, 256u, 8u, true, true).value();

    // Total radiance cache for Wavefront PT
    NrcConfig cfg = NrcConfig::makePreset(NrcPreset::Balanced, {-1.05f, -1.05f, -1.05f}, {1.05f, 1.05f, 1.05f});
    cfg.emaDecay = 0.94f;
    cfg.trainStepsPerFrame = 2u;
    VkNrcCreateInfo vci{};
    vci.config = cfg;
    vci.maxQueries = res * res;
    vci.maxTrainRecords = 32768u;
    vci.maxTrainVertices = 65536u;
    vci.maxRasterWidth = res;
    vci.maxRasterHeight = res;
    auto sess = VkNrcSession::create(ctx, vci).value();
    (void)sess.resetCache(h.queue(), h.commandPool(), 42ull);

    for (uint32_t f = 1u; f <= 30u; ++f) {
        (void)ren.runNrcFrame(h.queue(), h.commandPool(), sceneA, sess, f, 1u, 24u, true, true, false, false);
    }
    auto nrcF30 = ren.runNrcFrame(h.queue(), h.commandPool(), sceneA, sess, 10030u, 16u, 24u, false, true, false, true).value();

    // Dynamic light shift at frame 30 -> frame 40
    for (uint32_t f = 31u; f <= 40u; ++f) {
        (void)ren.runNrcFrame(h.queue(), h.commandPool(), sceneB, sess, f, 1u, 24u, true, true, false, false);
    }
    auto nrcDynF40 = ren.runNrcFrame(h.queue(), h.commandPool(), sceneB, sess, 20040u, 16u, 24u, false, true, false, true).value();

    // Mode 3 Raster GI (dedicated indirect-only cache)
    NrcConfig giCfg = cfg;
    giCfg.cacheIndirectOnly = true;
    vci.config = giCfg;
    auto giSess = VkNrcSession::create(ctx, vci).value();
    (void)giSess.resetCache(h.queue(), h.commandPool(), 321ull);
    for (uint32_t f = 1u; f <= 25u; ++f) {
        (void)ren.runNrcFrame(h.queue(), h.commandPool(), sceneA, giSess, f, 1u, 24u, true, true, false, false);
    }
    auto giFullInd = ren.renderRasterGi(h.queue(), h.commandPool(), sceneA, giSess, RasterGiResolution::Full, true, false).value();
    auto giQuarterInd = ren.renderRasterGi(h.queue(), h.commandPool(), sceneA, giSess, RasterGiResolution::Quarter, true, false).value();
    auto giFullComp = ren.renderRasterGi(h.queue(), h.commandPool(), sceneA, giSess, RasterGiResolution::Full, true, true).value();
    auto giQuarterComp = ren.renderRasterGi(h.queue(), h.commandPool(), sceneA, giSess, RasterGiResolution::Quarter, true, true).value();

    const auto m1b = computeImageMetrics(oneBounce, gtA);
    const auto mNrc30 = computeImageMetrics(nrcF30, gtA);
    const auto mDyn40 = computeImageMetrics(nrcDynF40, gtB);
    const auto mGiFull = computeImageMetrics(giFullInd, gtInd);
    const auto mGiQuarter = computeImageMetrics(giQuarterInd, gtInd);

    std::cout << std::fixed << std::setprecision(3)
              << "  1-Bounce vs GT:              PSNR=" << m1b.psnrDb << " dB | RelMSE=" << m1b.relativeMse << "\n"
              << "  PT + CyNRC (Frame 30) vs GT: PSNR=" << mNrc30.psnrDb << " dB | RelMSE=" << mNrc30.relativeMse << "\n"
              << "  Dynamic Light (Frame 40):    PSNR=" << mDyn40.psnrDb << " dB | RelMSE=" << mDyn40.relativeMse << "\n"
              << "  Raster GI Full (Indirect):   PSNR=" << mGiFull.psnrDb << " dB | RelMSE=" << mGiFull.relativeMse << "\n"
              << "  Raster GI Quarter+Bilateral: PSNR=" << mGiQuarter.psnrDb << " dB | RelMSE=" << mGiQuarter.relativeMse << "\n";

    if (!dumpDir.empty()) {
        std::filesystem::create_directories(dumpDir);
        (void)writePpmImage(dumpDir / "gt.ppm", gtA, res, res);
        (void)writePpmImage(dumpDir / "1bounce.ppm", oneBounce, res, res);
        (void)writePpmImage(dumpDir / "nrc_frame30.ppm", nrcF30, res, res);
        (void)writePpmImage(dumpDir / "nrc_dynamic_frame40.ppm", nrcDynF40, res, res);
        (void)writePpmImage(dumpDir / "raster_gi.ppm", giFullComp, res, res);
        (void)writePpmImage(dumpDir / "raster_gi_quarter.ppm", giQuarterComp, res, res);
        (void)writePpmImage(dumpDir / "raster_gi_indirect_only.ppm", giFullInd, res, res);
        std::cout << "  Dumped PPM renders to: " << dumpDir.string() << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path dumpDir;
    bool runBench = true;
    bool runCornell = true;
    uint32_t cornellRes = 512u;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump-images" && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (arg == "--skip-bench") {
            runBench = false;
        } else if (arg == "--only-bench") {
            runCornell = false;
        } else if (arg == "--cornell-res" && i + 1 < argc) {
            cornellRes = static_cast<uint32_t>(std::max(64, std::atoi(argv[++i])));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: cynrc-bench [--dump-images <dir>] [--cornell-res <N>] [--only-bench] [--skip-bench]\n";
            return 0;
        }
    }

    auto& h = VkTestHarness::shared();
    if (!h.ok()) {
        std::cerr << "Vulkan initialization failed: " << h.initError() << "\n";
        return 1;
    }

    if (runBench) {
        runPerfBenchmarks(h);
    }
    if (runCornell) {
        runCornellDumpAndQuality(h, dumpDir, cornellRes);
    }
    return 0;
}
