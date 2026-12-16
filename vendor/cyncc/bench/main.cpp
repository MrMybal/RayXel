// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// CyNCC Vulkan Benchmark & Visual Validation Dumper (cyncc-bench)
//   - Breakdown ms/frame at 1080p & 1440p across Ultra / Balanced / Lite
//   - Query modes: Full / Quarter+Bilateral x CoopVec / CoopMat / DP4a / FP16 + Inline BDA
//   - --dump-images <dir>: renders & saves all 7 validation .ppm images + combined comparison

#include "cyncc/core/caustic_scene.hpp"
#include "cyncc/vk/scene_renderer.hpp"
#include "cyncc/vk/session.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace cyncc;
using namespace cyncc::vk;

namespace {

struct BenchRow {
    std::string label;
    double traceMs = 0.0;
    double accumMs = 0.0;
    double resolveMs = 0.0;
    double trainMs = 0.0;
    double queryMs = 0.0;
    double totalMs = 0.0;
    std::string inferBackend;
    std::string trainBackend;
};

BenchRow runPipelineBench(cynnl::vk::HeadlessHost& host,
                          VkCausticSceneRenderer& renderer,
                          VkPipelineCache pipelineCache,
                          cynnl::vk::BufferSlice hdrBuf,
                          NccPreset preset,
                          uint32_t width,
                          uint32_t height,
                          RasterCausticsResolution resMode,
                          cynnl::ExecutionBackend inferBackend,
                          cynnl::ExecutionBackend trainBackend,
                          uint32_t photonBudget,
                          uint32_t warmupIters,
                          uint32_t measureIters,
                          const std::string& label) {
    BenchRow row{};
    row.label = label;

    const auto& ctx = host.ctx();
    const CausticSceneParams scene = makeSceneParams(CausticScenePreset::AllCombined, 0.0f);
    NccConfig cfg = makePresetConfig(preset, makeSceneSpaceParams(scene));

    const uint32_t stride = static_cast<uint32_t>(resMode);
    VkNccCreateInfo ci{};
    ci.config = cfg;
    ci.maxPhotons = std::max(photonBudget, 65536u);
    ci.maxQueries = 65536u;
    ci.maxNegatives = 16384u;
    ci.maxRasterWidth = (width + stride - 1u) / stride;
    ci.maxRasterHeight = (height + stride - 1u) / stride;
    ci.inferBackend = inferBackend;
    ci.trainBackend = trainBackend;
    ci.pipelineCache = pipelineCache;
    ci.deviceAddressBuffers = ctx.capabilities().supportsBufferDeviceAddress && ctx.capabilities().supportsInt64;

    auto sessRes = VkNccSession::create(ctx, ci);
    if (!sessRes.ok()) {
        std::cerr << "  [skip] " << label << ": " << sessRes.status().message << "\n";
        return row;
    }
    VkNccSession& sess = sessRes.value();
    (void)sess.resetCache(host.queue(), host.commandPool());
    row.inferBackend = cynnl::executionBackendName(sess.activeInferBackend());
    row.trainBackend = cynnl::executionBackendName(sess.activeTrainBackend());

    auto profRes = cynnl::vk::VkTimestampProfiler::create(ctx, 16u);
    if (!profRes.ok()) return row;
    auto& prof = profRes.value();

    // Render G-Buffer once before timing (also seeds explicit negatives during warmup)
    (void)host.submitAndWait([&](VkCommandBuffer cmd) {
        sess.recordBeginFrame(cmd);
        (void)renderer.recordRenderGbuffer(cmd, scene, width, height,
                                           sess.negativeBuffer(), sess.negativeCountBuffer(), ci.maxNegatives, 1u);
    });

    const uint32_t kWarmup = warmupIters;
    const uint32_t kIters = measureIters;

    double sumTrace = 0.0, sumAccum = 0.0, sumResolve = 0.0, sumTrain = 0.0, sumQuery = 0.0;

    for (uint32_t it = 0u; it < kWarmup + kIters; ++it) {
        auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
            prof.reset(cmd, 12u);
            sess.recordBeginFrame(cmd);
            (void)renderer.recordRenderGbuffer(cmd, scene, width, height,
                                               sess.negativeBuffer(), sess.negativeCountBuffer(), ci.maxNegatives, 100u + it);

            // Timestamps [0..1]: TracePhotons (64k)
            (void)renderer.recordTracePhotons(cmd, scene, photonBudget, 200u + it,
                                              sess.photonBuffer(), sess.photonCountBuffer(), ci.maxPhotons,
                                              &prof, 0u, 1u);
            // Timestamps [2..5]: Accumulate [2..3], Resolve [3..4], CyNNL Train [4..5]
            (void)sess.recordTrain(cmd, 0u, &prof, 2u);

            // Timestamps [6..9]: Query (Mode 3 Raster Full or Quarter+Bilateral)
            auto ri = renderer.rasterInputs(width, height, resMode);
            ri.additiveComposite = false;
            (void)sess.recordRasterCaustics(cmd, ri, hdrBuf, /*useEma=*/true, &prof, 6u);
        });
        if (!st.ok()) {
            std::cerr << "  [error] " << label << ": " << st.message << "\n";
            return row;
        }
        if (it >= kWarmup) {
            auto ticks = prof.readResults(10u);
            if (ticks.ok()) {
                const auto& t = ticks.value();
                sumTrace   += prof.ticksToMs(t[0], t[1]);
                sumAccum   += prof.ticksToMs(t[2], t[3]);
                sumResolve += prof.ticksToMs(t[3], t[4]);
                sumTrain   += prof.ticksToMs(t[4], t[5]);
                sumQuery   += prof.ticksToMs(t[6], t[9]);
            }
        }
    }

    const double inv = 1.0 / static_cast<double>(kIters);
    row.traceMs   = sumTrace * inv;
    row.accumMs   = sumAccum * inv;
    row.resolveMs = sumResolve * inv;
    row.trainMs   = sumTrain * inv;
    row.queryMs   = sumQuery * inv;
    row.totalMs   = row.traceMs + row.accumMs + row.resolveMs + row.trainMs + row.queryMs;
    return row;
}

void printTableHeader(const std::string& title) {
    std::cout << "\n=== " << title << " ===\n";
    std::cout << std::left << std::setw(34) << "Configuration"
              << std::right << std::setw(9) << "Trace"
              << std::setw(9) << "Resolve"
              << std::setw(9) << "Train"
              << std::setw(9) << "Query"
              << std::setw(10) << "Total(ms)"
              << "  [Infer / Train]\n";
    std::cout << std::string(98, '-') << "\n" << std::flush;
}

void printRow(const BenchRow& r) {
    if (r.inferBackend.empty()) return;
    std::cout << std::left << std::setw(34) << r.label
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(9) << r.traceMs
              << std::setw(9) << (r.accumMs + r.resolveMs)
              << std::setw(9) << r.trainMs
              << std::setw(9) << r.queryMs
              << std::setw(10) << r.totalMs
              << "  [" << r.inferBackend << " / " << r.trainBackend << "]\n" << std::flush;
}

void dumpValidationImages(cynnl::vk::HeadlessHost& host, const std::filesystem::path& outDir) {
    std::filesystem::create_directories(outDir);
    const auto& ctx = host.ctx();
    constexpr uint32_t kW = 960u;
    constexpr uint32_t kH = 640u;
    constexpr uint32_t kPixels = kW * kH;
    constexpr uint32_t kPhotons = 65536u;

    auto rendererRes = VkCausticSceneRenderer::create(ctx, kW, kH);
    if (!rendererRes.ok()) {
        std::cerr << "dumpValidationImages: renderer create failed: " << rendererRes.status().message << "\n";
        return;
    }
    auto& renderer = rendererRes.value();

    auto hdrRes = cynnl::vk::GpuBuffer::create(
        ctx, VkDeviceSize(kPixels) * sizeof(Vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!hdrRes.ok()) return;
    auto& hdrBuf = hdrRes.value();

    std::vector<Vec3> imgGT, imgPt4, imgRaw64k, imgRgb;
    const CausticSceneParams combined = makeSceneParams(CausticScenePreset::AllCombined, 0.0f);

    std::cout << "\n=== Dumping Validation PPM Images (" << kW << "x" << kH << ") -> " << outDir.string() << " ===\n";

    // 1. gt_caustics_10M.ppm
    (void)renderer.renderLightTracingReference(host.queue(), host.commandPool(), combined, kW, kH, 10000000u, 11u, hdrBuf.slice());
    (void)renderer.downloadHdrImage(host.queue(), host.commandPool(), hdrBuf.slice(), kW, kH, imgGT);
    (void)writePpm(outDir / "gt_caustics_10M.ppm", kW, kH, imgGT, 1.15f);
    std::cout << "  wrote gt_caustics_10M.ppm\n";

    // 2. pt_4spp_no_caustics.ppm
    (void)host.submitAndWait([&](VkCommandBuffer cmd) {
        (void)renderer.recordPathTrace(cmd, combined, kW, kH, 4u, 22u, hdrBuf.slice());
    });
    (void)renderer.downloadHdrImage(host.queue(), host.commandPool(), hdrBuf.slice(), kW, kH, imgPt4);
    (void)writePpm(outDir / "pt_4spp_no_caustics.ppm", kW, kH, imgPt4, 1.15f);
    const auto mPt4 = computeImageMetrics(imgPt4, imgGT);
    std::cout << "  wrote pt_4spp_no_caustics.ppm (PSNR=" << std::fixed << std::setprecision(2)
              << mPt4.psnrDb << " dB, RelMSE=" << std::setprecision(4) << mPt4.relMse << ")\n";

    // 3. raw_photons_64k.ppm
    (void)renderer.renderLightTracingReference(host.queue(), host.commandPool(), combined, kW, kH, kPhotons, 33u, hdrBuf.slice());
    (void)renderer.downloadHdrImage(host.queue(), host.commandPool(), hdrBuf.slice(), kW, kH, imgRaw64k);
    (void)writePpm(outDir / "raw_photons_64k.ppm", kW, kH, imgRaw64k, 1.15f);
    const auto mRaw = computeImageMetrics(imgRaw64k, imgGT);
    std::cout << "  wrote raw_photons_64k.ppm     (PSNR=" << std::fixed << std::setprecision(2)
              << mRaw.psnrDb << " dB, RelMSE=" << std::setprecision(4) << mRaw.relMse << ")\n";

    // Helper: train CyNCC Ultra online for N frames on a scene preset and dump image
    auto trainAndDump = [&](const CausticSceneParams& sc, uint32_t frames, const std::string& filename,
                            const std::vector<Vec3>* refImg = nullptr) {
        NccConfig cfg = makePresetConfig(NccPreset::Ultra, makeSceneSpaceParams(sc));
        cfg.density.fineCellSize = 0.022f;
        cfg.density.targetNegativeSamples = 8192u;
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 2u;

        VkNccCreateInfo ci{};
        ci.config = cfg;
        ci.maxPhotons = 131072u;
        ci.maxQueries = kPixels;
        ci.maxNegatives = 16384u;
        ci.maxRasterWidth = kW;
        ci.maxRasterHeight = kH;

        auto sRes = VkNccSession::create(ctx, ci);
        if (!sRes.ok()) return;
        auto& sess = sRes.value();
        (void)sess.resetCache(host.queue(), host.commandPool());

        for (uint32_t f = 0u; f < frames; ++f) {
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                sess.recordBeginFrame(cmd);
                (void)renderer.recordRenderGbuffer(cmd, sc, kW, kH,
                                                   sess.negativeBuffer(), sess.negativeCountBuffer(), ci.maxNegatives, 100u + f);
                (void)renderer.recordTracePhotons(cmd, sc, kPhotons, 500u + f,
                                                  sess.photonBuffer(), sess.photonCountBuffer(), ci.maxPhotons);
                (void)sess.recordTrain(cmd);
            });
        }
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)renderer.recordRenderGbuffer(cmd, sc, kW, kH);
            (void)renderer.recordCopyDirectLight(cmd, kW, kH, hdrBuf.slice());
            auto ri = renderer.rasterInputs(kW, kH, RasterCausticsResolution::Full);
            ri.additiveComposite = true;
            (void)sess.recordRasterCaustics(cmd, ri, hdrBuf.slice(), /*useEma=*/true);
        });
        (void)renderer.downloadHdrImage(host.queue(), host.commandPool(), hdrBuf.slice(), kW, kH, imgRgb);
        (void)writePpm(outDir / filename, kW, kH, imgRgb, 1.15f);
        std::cout << "  wrote " << filename;
        if (refImg != nullptr) {
            const auto m = computeImageMetrics(imgRgb, *refImg);
            std::cout << " (PSNR=" << std::fixed << std::setprecision(2) << m.psnrDb
                      << " dB, RelMSE=" << std::setprecision(4) << m.relMse << ")";
        }
        std::cout << "\n";
    };

    // Combined CyNCC Online (30 frames) vs GT
    trainAndDump(combined, 30u, "cyncc_combined_30f.ppm", &imgGT);

    // 4. cyncc_glass_dispersion.ppm
    trainAndDump(makeSceneParams(CausticScenePreset::GlassSphere, 0.0f), 30u, "cyncc_glass_dispersion.ppm");

    // 5. cyncc_cardioid_ring.ppm
    trainAndDump(makeSceneParams(CausticScenePreset::GoldRing, 0.0f), 30u, "cyncc_cardioid_ring.ppm");

    // 6 & 7. cyncc_water_wave_t1.ppm & cyncc_water_wave_t2.ppm (continuous online wave animation!)
    {
        CausticSceneParams water = makeSceneParams(CausticScenePreset::WaterWaves, 0.0f);
        NccConfig cfg = makePresetConfig(NccPreset::Ultra, makeSceneSpaceParams(water));
        cfg.density.fineCellSize = 0.022f;
        cfg.density.targetNegativeSamples = 8192u;
        cfg.trainBatchSize = 16384u;
        cfg.trainStepsPerFrame = 2u;
        cfg.emaDecay = 0.88f; // Smooth + responsive on animated water waves

        VkNccCreateInfo ci{};
        ci.config = cfg;
        ci.maxPhotons = 131072u;
        ci.maxQueries = kPixels;
        ci.maxNegatives = 16384u;
        ci.maxRasterWidth = kW;
        ci.maxRasterHeight = kH;

        auto sRes = VkNccSession::create(ctx, ci);
        if (sRes.ok()) {
            auto& sess = sRes.value();
            (void)sess.resetCache(host.queue(), host.commandPool());
            // Converge at t1 = 0.0s (frames 1..25)
            for (uint32_t f = 0u; f < 25u; ++f) {
                (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                    sess.recordBeginFrame(cmd);
                    (void)renderer.recordRenderGbuffer(cmd, water, kW, kH,
                                                       sess.negativeBuffer(), sess.negativeCountBuffer(), ci.maxNegatives, 1000u + f);
                    (void)renderer.recordTracePhotons(cmd, water, kPhotons, 2000u + f,
                                                      sess.photonBuffer(), sess.photonCountBuffer(), ci.maxPhotons);
                    (void)sess.recordTrain(cmd);
                });
            }
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                (void)renderer.recordRenderGbuffer(cmd, water, kW, kH);
                (void)renderer.recordCopyDirectLight(cmd, kW, kH, hdrBuf.slice());
                auto ri = renderer.rasterInputs(kW, kH, RasterCausticsResolution::Full);
                ri.additiveComposite = true;
                (void)sess.recordRasterCaustics(cmd, ri, hdrBuf.slice(), /*useEma=*/true);
            });
            (void)renderer.downloadHdrImage(host.queue(), host.commandPool(), hdrBuf.slice(), kW, kH, imgRgb);
            (void)writePpm(outDir / "cyncc_water_wave_t1.ppm", kW, kH, imgRgb, 1.15f);
            std::cout << "  wrote cyncc_water_wave_t1.ppm (t=0.00s)\n";

            // Animate water continuously to t2 = 1.50s (15 frames)
            for (uint32_t f = 1u; f <= 15u; ++f) {
                water.time = static_cast<float>(f) * 0.10f;
                (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                    sess.recordBeginFrame(cmd);
                    (void)renderer.recordRenderGbuffer(cmd, water, kW, kH,
                                                       sess.negativeBuffer(), sess.negativeCountBuffer(), ci.maxNegatives, 3000u + f);
                    (void)renderer.recordTracePhotons(cmd, water, kPhotons, 4000u + f,
                                                      sess.photonBuffer(), sess.photonCountBuffer(), ci.maxPhotons);
                    (void)sess.recordTrain(cmd);
                });
            }
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                (void)renderer.recordRenderGbuffer(cmd, water, kW, kH);
                (void)renderer.recordCopyDirectLight(cmd, kW, kH, hdrBuf.slice());
                auto ri = renderer.rasterInputs(kW, kH, RasterCausticsResolution::Full);
                ri.additiveComposite = true;
                (void)sess.recordRasterCaustics(cmd, ri, hdrBuf.slice(), /*useEma=*/true);
            });
            (void)renderer.downloadHdrImage(host.queue(), host.commandPool(), hdrBuf.slice(), kW, kH, imgRgb);
            (void)writePpm(outDir / "cyncc_water_wave_t2.ppm", kW, kH, imgRgb, 1.15f);
            std::cout << "  wrote cyncc_water_wave_t2.ppm (t=1.50s)\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path dumpDir;
    std::string deviceFilter;
    bool skipBench = false;
    uint32_t warmupIters = 4u;
    uint32_t measureIters = 10u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-images") == 0 && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            deviceFilter = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-only") == 0) {
            skipBench = true;
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            measureIters = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        }
    }

    cynnl::vk::HeadlessHostOptions opt{};
    opt.deviceNameFilter = deviceFilter;
    opt.printDeviceSummary = true;
    auto hostRes = cynnl::vk::HeadlessHost::create(opt);
    if (!hostRes.ok()) {
        std::cerr << "Failed to create Vulkan headless host: " << hostRes.status().message << "\n";
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    const auto& caps = ctx.capabilities();

    std::cout << "CyNCC Benchmark — Device: " << caps.deviceName
              << " | Best Infer: " << cynnl::executionBackendName(caps.bestInferBackend)
              << " | Best Train: " << cynnl::executionBackendName(caps.bestTrainBackend) << "\n";

    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    {
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        (void)ctx.table().vkCreatePipelineCache(ctx.device(), &pcci, nullptr, &pipelineCache);
    }

    if (!skipBench) {
        constexpr uint32_t kMaxW = 2560u;
        constexpr uint32_t kMaxH = 1440u;
        constexpr uint32_t kPhotons = 65536u;

        auto rendererRes = VkCausticSceneRenderer::create(ctx, kMaxW, kMaxH);
        if (!rendererRes.ok()) {
            std::cerr << "Scene renderer failed: " << rendererRes.status().message << "\n";
            if (pipelineCache != VK_NULL_HANDLE) ctx.table().vkDestroyPipelineCache(ctx.device(), pipelineCache, nullptr);
            return 1;
        }
        auto& renderer = rendererRes.value();

        auto hdrRes = cynnl::vk::GpuBuffer::create(
            ctx, VkDeviceSize(kMaxW) * kMaxH * sizeof(Vec4),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!hdrRes.ok()) {
            if (pipelineCache != VK_NULL_HANDLE) ctx.table().vkDestroyPipelineCache(ctx.device(), pipelineCache, nullptr);
            return 1;
        }
        auto& hdrBuf = hdrRes.value();

        // 1. 1080p & 1440p Preset Matrix (Ultra / Balanced / Lite x Full / Quarter+Bilateral)
        const std::pair<uint32_t, uint32_t> resolutions[] = {{1920u, 1080u}, {2560u, 1440u}};
        for (const auto& [w, h] : resolutions) {
            printTableHeader(std::to_string(w) + "x" + std::to_string(h) + " (64k photons/frame, Auto best backends)");
            for (NccPreset preset : {NccPreset::Ultra, NccPreset::Balanced, NccPreset::Lite}) {
                for (auto resMode : {RasterCausticsResolution::Full, RasterCausticsResolution::Quarter}) {
                    std::string lbl = std::string(presetName(preset)) + " / " +
                                      (resMode == RasterCausticsResolution::Full ? "Full" : "Quarter+Bilat");
                    printRow(runPipelineBench(host, renderer, pipelineCache, hdrBuf.slice(), preset, w, h, resMode,
                                              cynnl::ExecutionBackend::Auto, cynnl::ExecutionBackend::Auto,
                                              kPhotons, warmupIters, measureIters, lbl));
                }
            }
        }

        // 2. 1080p Backend Comparison (Balanced Preset, Full & Quarter+Bilateral)
        printTableHeader("1080p Backend Comparison (Balanced, 64k photons/frame)");
        const cynnl::ExecutionBackend backends[] = {
            cynnl::ExecutionBackend::GpuCoopVec,
            cynnl::ExecutionBackend::GpuCoopMat,
            cynnl::ExecutionBackend::GpuDp4a,
            cynnl::ExecutionBackend::GpuFp16
        };
        for (auto b : backends) {
            if (b == cynnl::ExecutionBackend::GpuCoopVec && !caps.supportsCoopVec) continue;
            if (b == cynnl::ExecutionBackend::GpuCoopMat && !caps.canUseCoopMat16x16x16) continue;
            if (b == cynnl::ExecutionBackend::GpuDp4a && !caps.supportsDp4a) continue;
            for (auto resMode : {RasterCausticsResolution::Full, RasterCausticsResolution::Quarter}) {
                std::string lbl = std::string(cynnl::executionBackendName(b)) + " / " +
                                  (resMode == RasterCausticsResolution::Full ? "Full" : "Quarter+Bilat");
                printRow(runPipelineBench(host, renderer, pipelineCache, hdrBuf.slice(), NccPreset::Balanced, 1920u, 1080u, resMode,
                                          b, cynnl::ExecutionBackend::Auto, kPhotons, warmupIters, measureIters, lbl));
            }
        }
    }

    if (!dumpDir.empty()) {
        dumpValidationImages(host, dumpDir);
    }

    if (pipelineCache != VK_NULL_HANDLE) {
        ctx.table().vkDestroyPipelineCache(ctx.device(), pipelineCache, nullptr);
    }

    return 0;
}
