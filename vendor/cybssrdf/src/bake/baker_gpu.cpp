// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/bake/baker.hpp"

#include "cybssrdf/vk/random_walk_vk.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace cybssrdf {

Result<BakeResult> bakeGpu(const BakeConfig& cfg) {
    if (cfg.steps == 0u || cfg.batchSize == 0u || cfg.walksPerSample == 0u) {
        return Status::error(StatusCode::InvalidArgument, "bakeGpu: steps, batchSize, walksPerSample must be > 0");
    }

    cynnl::vk::HeadlessHostOptions hostOpts{};
    hostOpts.deviceNameFilter = cfg.deviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(hostOpts);
    if (!hostRes.ok()) {
        return hostRes.status();
    }
    auto& host = *hostRes.value();
    const auto& ctx = host.ctx();

    auto modelRes = BssrdfModel::create(cfg.preset, cfg.material, cfg.seed, cfg.learningRate);
    if (!modelRes.ok()) {
        return modelRes.status();
    }
    BssrdfModel model = std::move(modelRes.value());

    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = model.network().config();
    netInfo.maxBatchSize = cfg.batchSize;
    netInfo.maxInferBatchSize = cfg.batchSize;
    netInfo.maxTrainBatchSize = cfg.batchSize;
    netInfo.enableTraining = true;
    netInfo.inferBackend = cynnl::ExecutionBackend::Auto;
    netInfo.trainBackend = cynnl::ExecutionBackend::Auto;
    netInfo.enableFusedInference = true;

    auto vkNetRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!vkNetRes.ok()) {
        return vkNetRes.status();
    }
    auto vkNet = std::move(vkNetRes.value());

    // Upload initial deterministic CPU weights via non-blocking StagingRange
    {
        const uint64_t upBytes = vkNet.uploadStagingBytes();
        auto upBufRes = cynnl::vk::GpuBuffer::create(
            ctx, upBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!upBufRes.ok()) {
            return upBufRes.status();
        }
        auto& upBuf = upBufRes.value();
        void* mapped = nullptr;
        if (ctx.table().vkMapMemory(ctx.device(), upBuf.memory(), 0, upBytes, 0, &mapped) != VK_SUCCESS) {
            return Status::error(StatusCode::DeviceError, "bakeGpu: vkMapMemory failed");
        }
        cynnl::vk::StagingRange sr{upBuf.slice(), mapped};
        Status recSt = Status::success();
        auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
            recSt = vkNet.recordUploadFromCpu(cmd, model.network(), sr);
        });
        ctx.table().vkUnmapMemory(ctx.device(), upBuf.memory());
        if (!subSt.ok()) return subSt;
        if (!recSt.ok()) return recSt;
    }

    vk::SpirvLibrary spirvLib;
    const vk::IShaderBinarySource* shaderSrc = nullptr;
    if (!cfg.spirvDirectory.empty()) {
        if (auto lr = spirvLib.loadDirectory(cfg.spirvDirectory, /*requireAll=*/false); !lr.ok()) {
            return lr.status();
        }
        shaderSrc = &spirvLib;
    } else if (!vk::hasEmbeddedSpirv()) {
        if (auto lr = spirvLib.loadDirectory(CYBSSRDF_SPIRV_BUILD_DIR, /*requireAll=*/false); !lr.ok()) {
            return lr.status();
        }
        shaderSrc = &spirvLib;
    }

    auto rwGenRes = vk::VkRandomWalkGenerator::create(ctx, shaderSrc);
    if (!rwGenRes.ok()) {
        return rwGenRes.status();
    }
    auto rwGen = std::move(rwGenRes.value());

    auto lossGradRes = vk::VkBssrdfLossGradKernel::create(ctx, shaderSrc);
    if (!lossGradRes.ok()) {
        return lossGradRes.status();
    }
    auto lossGrad = std::move(lossGradRes.value());

    // Allocate device-local training buffers (zero CPU round-trip during training!)
    const VkDeviceSize featBytes = static_cast<VkDeviceSize>(cfg.batchSize) * kFeatureDim * sizeof(float);
    const VkDeviceSize tgtBytes = static_cast<VkDeviceSize>(cfg.batchSize) * sizeof(BssrdfTrainTarget);
    const VkDeviceSize gradBytes = static_cast<VkDeviceSize>(cfg.batchSize) * kOutputDim * sizeof(float);
    const VkDeviceSize lossBytes = static_cast<VkDeviceSize>(cfg.batchSize) * 4u * sizeof(float);

    auto featBufRes = cynnl::vk::GpuBuffer::create(ctx, featBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto tgtBufRes = cynnl::vk::GpuBuffer::create(ctx, tgtBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto gradBufRes = cynnl::vk::GpuBuffer::create(ctx, gradBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto lossBufRes = cynnl::vk::GpuBuffer::create(
        ctx, lossBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!featBufRes.ok()) return featBufRes.status();
    if (!tgtBufRes.ok()) return tgtBufRes.status();
    if (!gradBufRes.ok()) return gradBufRes.status();
    if (!lossBufRes.ok()) return lossBufRes.status();

    auto& featBuf = featBufRes.value();
    auto& tgtBuf = tgtBufRes.value();
    auto& gradBuf = gradBufRes.value();
    auto& lossBuf = lossBufRes.value();

    std::vector<float> lossHost(static_cast<size_t>(cfg.batchSize) * 4u);
    auto readMeanLoss = [&]() -> BssrdfLossBreakdown {
        (void)lossBuf.downloadHost(lossHost.data(), lossBytes);
        double sTot = 0.0, sNll = 0.0, sFront = 0.0, sBack = 0.0;
        for (uint32_t i = 0u; i < cfg.batchSize; ++i) {
            sTot += lossHost[i * 4u + 0u];
            sNll += lossHost[i * 4u + 1u];
            sFront += lossHost[i * 4u + 2u];
            sBack += lossHost[i * 4u + 3u];
        }
        const double inv = 1.0 / static_cast<double>(cfg.batchSize);
        BssrdfLossBreakdown bd{};
        bd.total = static_cast<float>(sTot * inv);
        bd.nll = static_cast<float>(sNll * inv);
        bd.frontRelL2 = static_cast<float>(sFront * inv);
        bd.backRelL2 = static_cast<float>(sBack * inv);
        return bd;
    };

    const auto tStart = std::chrono::steady_clock::now();
    float initialLoss = 0.0f;
    BssrdfLossBreakdown lastBreakdown{};

    // Several steps per command buffer keep the GPU busy. Their number follows the measured time: a fixed
    // one would let a slow GPU, or a costly configuration, exceed the driver's time limit (2 s on Windows).
    const uint32_t maxChunkSteps = (cfg.logInterval > 0u) ? std::min(cfg.logInterval, 16u) : 16u;
    constexpr double kTargetSubmitSeconds = 0.25;
    uint32_t chunkSteps = 1u; // step 0 also runs alone to capture the exact initialLoss
    uint32_t step = 0u;
    while (step < cfg.steps) {
        // Submissions stop at log intervals so that every report is printed
        const uint32_t toLog = (cfg.logInterval > 0u) ? cfg.logInterval - step % cfg.logInterval : cfg.steps;
        const uint32_t runCount = std::min({chunkSteps, toLog, cfg.steps - step});
        const auto tSubmit = std::chrono::steady_clock::now();
        Status recSt = Status::success();
        auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
            for (uint32_t k = 0u; k < runCount; ++k) {
                const uint32_t curStep = step + k;
                const uint64_t stepSeed = cfg.seed ^ (static_cast<uint64_t>(curStep + 1u) * 0x9e3779b97f4a7c15ull);

                // 1. GPU Random-Walk batch generation
                recSt = rwGen.recordGenerate(cmd, featBuf.slice(), tgtBuf.slice(),
                                             cfg.batchSize, cfg.walksPerSample,
                                             cfg.material, stepSeed, cfg.rwConfig);
                if (!recSt.ok()) return;
                ctx.barrierComputeToCompute(cmd);

                // 2. CyNNL 0.4.0 Split Forward
                recSt = vkNet.recordTrainForward(cmd, featBuf.slice(), {}, cfg.batchSize, 0u);
                if (!recSt.ok()) return;
                ctx.barrierComputeToCompute(cmd);

                // 3. Custom GPU Loss + exact dL/dOutput
                recSt = lossGrad.recordLossAndGrad(cmd, vkNet.trainOutputsBuffer(), tgtBuf.slice(),
                                                   gradBuf.slice(), lossBuf.slice(),
                                                   cfg.batchSize, cfg.lossWeights, model.metadata().decode);
                if (!recSt.ok()) return;
                ctx.barrierComputeToCompute(cmd);

                // 4. CyNNL 0.4.0 Split Backward + Adam + EMA + FP16/INT8/CoopVec weight sync
                recSt = vkNet.recordTrainBackward(cmd, featBuf.slice(), gradBuf.slice(), cfg.batchSize, 0u, 1.0f);
                if (!recSt.ok()) return;
                ctx.barrierComputeToCompute(cmd);
            }
            ctx.barrierToHost(cmd);
        });
        if (!subSt.ok()) return subSt;
        if (!recSt.ok()) return recSt;

        const double submitSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tSubmit).count();
        const double affordable = kTargetSubmitSeconds * runCount / std::max(submitSeconds, 1e-6);
        chunkSteps = static_cast<uint32_t>(std::clamp(affordable, 1.0, static_cast<double>(maxChunkSteps)));

        step += runCount;
        if (step == 1u) {
            lastBreakdown = readMeanLoss();
            initialLoss = lastBreakdown.total;
        } else if (step == cfg.steps || (cfg.logInterval > 0u && (step % cfg.logInterval) == 0u)) {
            lastBreakdown = readMeanLoss();
            if (cfg.logInterval > 0u) {
                std::printf("[bake-gpu] step %4u/%u  loss=%.5f (nll=%.4f front=%.4f back=%.4f)\n",
                            step, cfg.steps, lastBreakdown.total, lastBreakdown.nll,
                            lastBreakdown.frontRelL2, lastBreakdown.backRelL2);
            }
        }
    }

    const auto tEnd = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(tEnd - tStart).count();

    // Download trained weights to CPU via non-blocking StagingRange readback
    {
        const uint64_t dlBytes = vkNet.downloadStagingBytes();
        auto dlBufRes = cynnl::vk::GpuBuffer::create(
            ctx, dlBytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dlBufRes.ok()) {
            return dlBufRes.status();
        }
        auto& dlBuf = dlBufRes.value();
        Status recSt = Status::success();
        auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
            recSt = vkNet.recordDownloadToCpu(cmd, dlBuf.slice());
        });
        if (!subSt.ok()) return subSt;
        if (!recSt.ok()) return recSt;

        std::vector<uint8_t> stagingData(static_cast<size_t>(dlBytes));
        if (auto st = dlBuf.downloadHost(stagingData.data(), dlBytes); !st.ok()) {
            return st;
        }
        if (auto st = vkNet.applyDownloadToCpu(stagingData.data(), dlBytes, model.network()); !st.ok()) {
            return st;
        }
    }

    model.metadata().trainSteps = cfg.steps;
    model.metadata().finalLoss = lastBreakdown.total;
    model.metadata().finalNll = lastBreakdown.nll;
    model.metadata().finalFrontRelL2 = lastBreakdown.frontRelL2;
    model.metadata().finalBackRelL2 = lastBreakdown.backRelL2;

    BakeResult res{};
    res.model = std::move(model);
    res.stats.usedBackend = BakeBackend::Gpu;
    res.stats.deviceName = ctx.capabilities().deviceName;
    res.stats.stepsCompleted = cfg.steps;
    res.stats.totalWalksTraced = static_cast<uint64_t>(cfg.steps) * cfg.batchSize * cfg.walksPerSample;
    res.stats.elapsedSeconds = elapsed;
    res.stats.walksPerSecond = (elapsed > 1e-9) ? (static_cast<double>(res.stats.totalWalksTraced) / elapsed) : 0.0;
    res.stats.initialLoss = initialLoss;
    res.stats.finalLoss = lastBreakdown.total;
    res.stats.finalBreakdown = lastBreakdown;
    return res;
}

} // namespace cybssrdf
