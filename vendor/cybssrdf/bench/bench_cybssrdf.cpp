// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/bake/baker.hpp"
#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/scene.hpp"
#include "cybssrdf/core/serializer.hpp"
#include "cybssrdf/core/session_cpu.hpp"

#if CYBSSRDF_HAS_VULKAN
#include "cybssrdf/vk/session_vk.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

void printUsage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --dump-images <dir>    Dump PPM comparisons (gt_random_walk, burley_dipole, cybssrdf_pt,\n"
        "                         cybssrdf_backlit_ear, error_vs_gt)\n"
#if CYBSSRDF_HAS_VULKAN
        "  --device <substring>   Select Vulkan GPU by name substring (e.g. '3090', 'AMD')\n"
        "  --bake-steps <N>       GPU baking steps per preset (default: 600)\n"
        "  --spp <N>              Samples per pixel for frame timing (default: 4)\n"
        "  --dump-width <N>       PPM dump width (default: 640, height = 9/16)\n"
        "  --skip-ultra           Skip Ultra (3x48) preset (faster on low-power iGPUs)\n",
#else
        "  --bake-steps <N>       CPU baking steps for Tiny (default and maximum: 120)\n"
        "  GPU options (--device, --spp, --dump-width, --skip-ultra) are ignored.\n",
#endif
        argv0);
}

#if CYBSSRDF_HAS_VULKAN
double median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    return vals[vals.size() / 2u];
}
#endif

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::filesystem::path dumpDir;
    uint32_t bakeSteps = 600u;
    // Both builds accept the same arguments, but only Vulkan uses these settings.
    [[maybe_unused]] std::string deviceFilter;
    [[maybe_unused]] uint32_t timingSpp = 4u;
    [[maybe_unused]] uint32_t dumpW = 640u;
    [[maybe_unused]] bool skipUltra = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--dump-images") {
            dumpDir = needVal("--dump-images");
        } else if (arg == "--device") {
            deviceFilter = needVal("--device");
        } else if (arg == "--bake-steps") {
            bakeSteps = static_cast<uint32_t>(std::strtoul(needVal("--bake-steps"), nullptr, 10));
        } else if (arg == "--spp") {
            timingSpp = static_cast<uint32_t>(std::strtoul(needVal("--spp"), nullptr, 10));
        } else if (arg == "--dump-width") {
            dumpW = static_cast<uint32_t>(std::strtoul(needVal("--dump-width"), nullptr, 10));
        } else if (arg == "--skip-ultra") {
            skipUltra = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

#if !CYBSSRDF_HAS_VULKAN
    std::printf("cybssrdf-bench (CPU-only build)\n");
    cybssrdf::BakeConfig cfg{};
    cfg.backend = cybssrdf::BakeBackend::Cpu;
    cfg.preset = cybssrdf::ModelPreset::Tiny;
    cfg.material = cybssrdf::MaterialPreset::Universal;
    cfg.steps = std::min(bakeSteps, 120u);
    cfg.batchSize = 256u;
    cfg.walksPerSample = 16u;
    auto br = cybssrdf::bakeCpu(cfg);
    if (!br.ok()) {
        std::fprintf(stderr, "CPU bake failed: %s\n", br.status().message.c_str());
        return 1;
    }
    std::printf("CPU bake: %.2f M walks/s, loss %.4f -> %.4f\n",
                br.value().stats.walksPerSecond * 1e-6, br.value().stats.initialLoss, br.value().stats.finalLoss);
    if (!dumpDir.empty()) {
        cybssrdf::SceneRenderParams rp{};
        rp.width = 256u;
        rp.height = 144u;
        rp.spp = 32u;
        std::vector<float> gt(rp.width * rp.height * 3u), bur(gt.size()), cy(gt.size()), ear(gt.size());
        cybssrdf::renderBacklitSceneCpu(rp, cybssrdf::SceneRenderMethod::RandomWalkGt, nullptr, gt);
        cybssrdf::renderBacklitSceneCpu(rp, cybssrdf::SceneRenderMethod::AnalyticalBurley, nullptr, bur);
        cybssrdf::renderBacklitSceneCpu(rp, cybssrdf::SceneRenderMethod::CyBssrdfMode1, &br.value().model, cy);
        rp.closeupEar = true;
        cybssrdf::renderBacklitSceneCpu(rp, cybssrdf::SceneRenderMethod::CyBssrdfMode1, &br.value().model, ear);
        (void)cybssrdf::writeHdrPpm(dumpDir / "gt_random_walk.ppm", gt, rp.width, rp.height);
        (void)cybssrdf::writeHdrPpm(dumpDir / "burley_dipole.ppm", bur, rp.width, rp.height);
        (void)cybssrdf::writeHdrPpm(dumpDir / "cybssrdf_pt.ppm", cy, rp.width, rp.height);
        (void)cybssrdf::writeHdrPpm(dumpDir / "cybssrdf_backlit_ear.ppm", ear, rp.width, rp.height);
        (void)cybssrdf::writeErrorHeatmapPpm(dumpDir / "error_vs_gt.ppm", gt, cy, rp.width, rp.height);
        std::printf("Wrote CPU PPM dumps to %s\n", dumpDir.string().c_str());
    }
    return 0;
#else
    cynnl::vk::HeadlessHostOptions hostOpts{};
    hostOpts.deviceNameFilter = deviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(hostOpts);
    if (!hostRes.ok()) {
        std::fprintf(stderr, "HeadlessHost::create failed: %s\n", hostRes.status().message.c_str());
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();
    const auto& caps = ctx.capabilities();

    std::printf("================================================================================\n");
    std::printf("CyBSSRDF GPU Benchmark — %s\n", caps.deviceName.c_str());
    std::printf("Vulkan %u.%u | CoopVec=%d CoopMat=%d DP4a=%d BDA=%d | timingSpp=%u\n",
                VK_API_VERSION_MAJOR(caps.apiVersion), VK_API_VERSION_MINOR(caps.apiVersion),
                caps.supportsCoopVec ? 1 : 0, caps.canUseCoopMat16x16x16 ? 1 : 0,
                caps.supportsDp4a ? 1 : 0, caps.supportsBufferDeviceAddress ? 1 : 0, timingSpp);
    std::printf("================================================================================\n\n");

    // 1. Bake presets (Tiny 2x16, Balanced 2x32, and optionally Ultra 3x48) on this GPU
    std::vector<cybssrdf::ModelPreset> presets = {
        cybssrdf::ModelPreset::Tiny,
        cybssrdf::ModelPreset::Balanced
    };
    if (!skipUltra) {
        presets.push_back(cybssrdf::ModelPreset::Ultra);
    }
    std::vector<cybssrdf::BssrdfModel> models(presets.size());

    std::printf("--- [1] GPU Baker (Split Forward/Backward on CyNNL 0.4.0, %u steps x 4096 x 32 walks) ---\n", bakeSteps);
    for (size_t pi = 0u; pi < presets.size(); ++pi) {
        cybssrdf::BakeConfig bc{};
        bc.backend = cybssrdf::BakeBackend::Gpu;
        bc.preset = presets[pi];
        bc.material = cybssrdf::MaterialPreset::Universal;
        bc.steps = bakeSteps;
        bc.batchSize = 4096u;
        bc.walksPerSample = 32u;
        bc.learningRate = (presets[pi] == cybssrdf::ModelPreset::Ultra) ? 3e-3f : 5e-3f;
        bc.seed = 2026ull + pi;
        bc.deviceFilter = caps.deviceName;
        auto br = cybssrdf::bakeGpu(bc);
        if (!br.ok()) {
            std::fprintf(stderr, "bakeGpu(%s) failed: %s\n",
                         cybssrdf::modelPresetName(presets[pi]), br.status().message.c_str());
            return 1;
        }
        const auto& st = br.value().stats;
        std::printf("  %-8s: %.2f M walks/s (%.2fs) | loss %.4f -> %.4f (front=%.4f back=%.4f)\n",
                    cybssrdf::modelPresetName(presets[pi]),
                    st.walksPerSecond * 1e-6, st.elapsedSeconds,
                    st.initialLoss, st.finalLoss,
                    st.finalBreakdown.frontRelL2, st.finalBreakdown.backRelL2);
        models[pi] = std::move(br.value().model);
    }
    std::printf("\n");

    auto prof = cynnl::vk::VkTimestampProfiler::create(ctx, 16u).value();

    // 2. 1080p & 1440p GPU frame timings (ms/frame):
    //    Random-Walk vs Analytical Burley vs CyBSSRDF (Tiny/Balanced/Ultra x CoopVec/CoopMat/DP4a/FP16)
    struct ResSpec { const char* label; uint32_t w; uint32_t h; };
    const std::array<ResSpec, 2> resolutions = {{
        {"1080p (1920x1080)", 1920u, 1080u},
        {"1440p (2560x1440)", 2560u, 1440u}
    }};

    for (const auto& res : resolutions) {
        const uint32_t nPix = res.w * res.h;
        std::printf("--- [2] Frame Timings @ %s (%u SPP, closeup backlit SSS workload) ---\n",
                    res.label, timingSpp);

        auto dImg = cynnl::vk::GpuBuffer::create(
            ctx, static_cast<VkDeviceSize>(nPix) * 3u * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto dMask = cynnl::vk::GpuBuffer::create(
            ctx, static_cast<VkDeviceSize>(nPix) * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto dFeats = cynnl::vk::GpuBuffer::create(
            ctx, static_cast<VkDeviceSize>(nPix) * cybssrdf::kFeatureDim * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto dRawOut = cynnl::vk::GpuBuffer::create(
            ctx, static_cast<VkDeviceSize>(nPix) * cybssrdf::kOutputDim * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

        cybssrdf::SceneRenderParams rp{};
        rp.width = res.w;
        rp.height = res.h;
        rp.spp = timingSpp;
        rp.seed = 42u;
        rp.closeupEar = true; // Dense SSS coverage (~60% active SSS pixels)

        // Baseline session for RW + Burley
        cybssrdf::vk::VkBssrdfSessionCreateInfo baseInfo{};
        baseInfo.backend = cybssrdf::Backend::GpuFp16;
        baseInfo.maxInferBatchSize = 262144u;
        auto baseSess = cybssrdf::vk::VkBssrdfSession::create(ctx, models[1], baseInfo).value();
        (void)baseSess.uploadWeightsSync(host.queue(), host.commandPool(), models[1]);

        auto measureSceneMs = [&](cybssrdf::vk::VkBssrdfSession& sess, uint32_t method, bool preferCv) -> double {
            // The random walk adds up one-sample submissions, short enough for the driver's time limit
            cybssrdf::SceneRenderParams p = rp;
            const uint32_t passes = (method == 0u) ? std::max(rp.spp, 1u) : 1u;
            p.spp = std::max(rp.spp, 1u) / passes;
            std::vector<double> samples;
            for (int iter = 0; iter < 6; ++iter) {
                double ms = 0.0;
                for (uint32_t pass = 0u; pass < passes; ++pass) {
                    p.seed = rp.seed + pass;
                    (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                        prof.reset(cmd, 2u);
                        prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                        (void)sess.recordRenderScene(cmd, dImg.slice(), dMask.slice(), p, method, {}, preferCv);
                        prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                    });
                    auto ticks = prof.readResults(2u).value();
                    ms += prof.ticksToMs(ticks[0], ticks[1]);
                }
                if (iter > 0) samples.push_back(ms);
            }
            return median(samples);
        };

        // Pre-pack pixel features once for pure batch MLP benchmarks (CoopVec/CoopMat/DP4a/FP16)
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)baseSess.recordRenderScene(cmd, dFeats.slice(), dMask.slice(), rp, 5u, {}, false);
        });

        const double msRw = measureSceneMs(baseSess, 0u, false);
        rp.maxRwBounces = 16u;
        const double msRw16 = measureSceneMs(baseSess, 0u, false);
        const double msBurley = measureSceneMs(baseSess, 1u, false);
        std::printf("  %-34s : %7.3f ms/frame  (1.00x baseline)\n", "Random-Walk (ground truth)", msRw);
        std::printf("  %-34s : %7.3f ms/frame  (%.2fx vs RW, loses light)\n", "Random-Walk cut at 16 bounces", msRw16, msRw / std::max(msRw16, 1e-6));
        std::printf("  %-34s : %7.3f ms/frame  (%.2fx vs RW)\n", "Analytical Burley (dipole)", msBurley, msRw / std::max(msBurley, 1e-6));

        const std::array<cybssrdf::Backend, 4> backends = {
            cybssrdf::Backend::GpuCoopVec,
            cybssrdf::Backend::GpuCoopMat,
            cybssrdf::Backend::GpuDp4a,
            cybssrdf::Backend::GpuFp16
        };

        for (size_t pi = 0u; pi < presets.size(); ++pi) {
            for (auto bk : backends) {
                if (bk == cybssrdf::Backend::GpuCoopVec && !caps.supportsCoopVec) continue;
                if (bk == cybssrdf::Backend::GpuCoopMat && !caps.canUseCoopMat16x16x16) continue;
                if (bk == cybssrdf::Backend::GpuDp4a && !caps.supportsDp4a) continue;
                // Ultra (3x48) does not have a CoopVec kernel (CyNNL CoopVec supports widths {16,32,64,128})
                if (presets[pi] == cybssrdf::ModelPreset::Ultra && bk == cybssrdf::Backend::GpuCoopVec) continue;

                cybssrdf::vk::VkBssrdfSessionCreateInfo sinfo{};
                sinfo.backend = bk;
                sinfo.maxInferBatchSize = nPix;
                auto sRes = cybssrdf::vk::VkBssrdfSession::create(ctx, models[pi], sinfo);
                if (!sRes.ok()) continue;
                auto& sess = sRes.value();
                (void)sess.uploadWeightsSync(host.queue(), host.commandPool(), models[pi]);

                // Measure pure CyNNL batch MLP inference (all pixels) + shading
                double msBatchMlp = 0.0;
                double msFullBatchFrame = 0.0;
                {
                    std::vector<double> mlpSamples, frameSamples;
                    for (int iter = 0; iter < 6; ++iter) {
                        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                            prof.reset(cmd, 4u);
                            prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                            (void)sess.recordInferBatch(cmd, dFeats.slice(), dRawOut.slice(), nPix);
                            ctx.barrierComputeToCompute(cmd);
                            prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                            (void)sess.recordRenderScene(cmd, dImg.slice(), dMask.slice(), rp, 4u, dRawOut.slice(), false);
                            prof.writeTimestamp(cmd, 2u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                        });
                        auto ticks = prof.readResults(3u).value();
                        if (iter > 0) {
                            mlpSamples.push_back(prof.ticksToMs(ticks[0], ticks[1]));
                            frameSamples.push_back(prof.ticksToMs(ticks[0], ticks[2]));
                        }
                    }
                    msBatchMlp = median(mlpSamples);
                    msFullBatchFrame = median(frameSamples);
                }

                // For CoopVec and FP16, also measure true single-pass inline cynnlEvalInline (BDA) Mode 1 & Mode 2!
                if (bk == cybssrdf::Backend::GpuCoopVec || bk == cybssrdf::Backend::GpuFp16) {
                    const bool isCv = (bk == cybssrdf::Backend::GpuCoopVec);
                    const double msInlineM1 = measureSceneMs(sess, 2u, isCv);
                    const double msInlineM2 = measureSceneMs(sess, 3u, isCv);
                    char label[64];
                    std::snprintf(label, sizeof(label), "CyBSSRDF %-8s x %-7s",
                                  cybssrdf::modelPresetName(presets[pi]), cybssrdf::backendName(bk));
                    std::printf("  %-34s : Inline M1=%6.3f ms (%5.2fx) | M2=%6.3f ms (%5.2fx) | Batch MLP=%6.3f ms\n",
                                label, msInlineM1, msRw / std::max(msInlineM1, 1e-6),
                                msInlineM2, msRw / std::max(msInlineM2, 1e-6), msBatchMlp);
                } else {
                    char label[64];
                    std::snprintf(label, sizeof(label), "CyBSSRDF %-8s x %-7s",
                                  cybssrdf::modelPresetName(presets[pi]), cybssrdf::backendName(bk));
                    std::printf("  %-34s : Batch+M1 =%6.3f ms (%5.2fx) | Batch MLP=%6.3f ms\n",
                                label, msFullBatchFrame, msRw / std::max(msFullBatchFrame, 1e-6), msBatchMlp);
                }
            }
        }
        std::printf("\n");
    }

    // 3. Quality validation & optional .ppm image dumps (Random-Walk 512 SPP GT vs Burley vs CyBSSRDF)
    {
        const uint32_t w = dumpW;
        const uint32_t h = (dumpW * 9u) / 16u;
        const size_t nPix = static_cast<size_t>(w) * h;
        const VkDeviceSize imgBytes = nPix * 3u * sizeof(float);
        const VkDeviceSize maskBytes = nPix * sizeof(uint32_t);

        auto imgBuf = cynnl::vk::GpuBuffer::create(
            ctx, imgBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        auto maskBuf = cynnl::vk::GpuBuffer::create(
            ctx, maskBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();

        cybssrdf::vk::VkBssrdfSessionCreateInfo sinfo{};
        sinfo.backend = cybssrdf::Backend::NeuralAuto;
        auto sessBal = cybssrdf::vk::VkBssrdfSession::create(ctx, models[1], sinfo).value();
        (void)sessBal.uploadWeightsSync(host.queue(), host.commandPool(), models[1]);

        auto renderImg = [&](cybssrdf::vk::VkBssrdfSession& sess, uint32_t method, uint32_t spp, bool closeup) {
            cybssrdf::SceneRenderParams rp{};
            rp.width = w;
            rp.height = h;
            rp.closeupEar = closeup;
            // The random walk averages several short submissions: a single one could exceed the
            // driver's time limit on an integrated GPU.
            const uint32_t passes = (method == 0u) ? std::max(spp / 8u, 1u) : 1u;
            rp.spp = spp / passes;
            std::vector<float> out(nPix * 3u, 0.0f), img(nPix * 3u);
            for (uint32_t pass = 0u; pass < passes; ++pass) {
                rp.seed = 1337u + pass;
                (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                    (void)sess.recordRenderScene(cmd, imgBuf.slice(), maskBuf.slice(), rp, method, {}, true);
                    ctx.barrierToHost(cmd);
                });
                (void)imgBuf.downloadHost(img.data(), imgBytes);
                for (size_t i = 0u; i < out.size(); ++i) {
                    out[i] += img[i] / static_cast<float>(passes);
                }
            }
            return out;
        };

        std::printf("--- [3] Visual Quality vs Random-Walk (512 SPP) Ground Truth (%ux%u) ---\n", w, h);
        const auto imgGt = renderImg(sessBal, 0u, 512u, false);
        std::vector<uint32_t> maskU32(nPix);
        (void)maskBuf.downloadHost(maskU32.data(), maskBytes);
        std::vector<uint8_t> maskU8(nPix);
        for (size_t i = 0u; i < nPix; ++i) maskU8[i] = static_cast<uint8_t>(maskU32[i] != 0u ? 1u : 0u);

        const auto imgBurley = renderImg(sessBal, 1u, 32u, false);
        const auto mBur = cybssrdf::computeImageMetrics(imgGt, imgBurley, w, h, maskU8);
        std::printf("  Analytical Burley  : PSNR=%5.2f dB  RelMSE=%.4f | Backlit PSNR=%5.2f dB  RelMSE=%.4f\n",
                    mBur.psnrDb, mBur.relMse, mBur.backlitPsnrDb, mBur.backlitRelMse);

        std::vector<float> imgCyBalPt;
        for (size_t pi = 0u; pi < presets.size(); ++pi) {
            cybssrdf::vk::VkBssrdfSessionCreateInfo piInfo{};
            piInfo.backend = (presets[pi] == cybssrdf::ModelPreset::Ultra)
                ? cybssrdf::Backend::GpuFp16 : cybssrdf::Backend::NeuralAuto;
            auto sess = cybssrdf::vk::VkBssrdfSession::create(ctx, models[pi], piInfo).value();
            (void)sess.uploadWeightsSync(host.queue(), host.commandPool(), models[pi]);

            const auto imgM1 = renderImg(sess, 2u, 32u, false);
            const auto m1 = cybssrdf::computeImageMetrics(imgGt, imgM1, w, h, maskU8);
            std::printf("  CyBSSRDF %-8s M1: PSNR=%5.2f dB  RelMSE=%.4f | Backlit PSNR=%5.2f dB  RelMSE=%.4f\n",
                        cybssrdf::modelPresetName(presets[pi]), m1.psnrDb, m1.relMse, m1.backlitPsnrDb, m1.backlitRelMse);

            if (pi == 1u) {
                imgCyBalPt = imgM1;
                const auto imgM2 = renderImg(sess, 3u, 1u, false);
                const auto m2 = cybssrdf::computeImageMetrics(imgGt, imgM2, w, h, maskU8);
                std::printf("  CyBSSRDF balanced M2: PSNR=%5.2f dB  RelMSE=%.4f | Backlit PSNR=%5.2f dB  RelMSE=%.4f\n",
                            m2.psnrDb, m2.relMse, m2.backlitPsnrDb, m2.backlitRelMse);
            }
        }

        if (!dumpDir.empty()) {
            const auto imgEar = renderImg(sessBal, 2u, 32u, true);
            (void)cybssrdf::writeHdrPpm(dumpDir / "gt_random_walk.ppm", imgGt, w, h, 0.9f);
            (void)cybssrdf::writeHdrPpm(dumpDir / "burley_dipole.ppm", imgBurley, w, h, 0.9f);
            (void)cybssrdf::writeHdrPpm(dumpDir / "cybssrdf_pt.ppm", imgCyBalPt, w, h, 0.9f);
            (void)cybssrdf::writeHdrPpm(dumpDir / "cybssrdf_backlit_ear.ppm", imgEar, w, h, 0.9f);
            (void)cybssrdf::writeErrorHeatmapPpm(dumpDir / "error_vs_gt.ppm", imgGt, imgCyBalPt, w, h, 2.5f);
            std::printf("\nDumped 5 PPM images to %s/\n", dumpDir.string().c_str());
        }
    }

    return 0;
#endif
}
