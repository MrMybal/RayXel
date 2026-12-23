// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/train/distiller.hpp"
#include "cy3dgne/vk/session_vk.hpp"
#include "cy3dgne/vk/shader_programs.hpp"

#include "cynnl/vk/submit.hpp"

#include "distiller_common.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cy3dgne {

namespace {

struct StandaloneVkDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    uint32_t queueFamily = 0u;
    cynnl::vk::VkContext ctx{};

    StandaloneVkDevice() = default;
    StandaloneVkDevice(const StandaloneVkDevice&) = delete;
    StandaloneVkDevice& operator=(const StandaloneVkDevice&) = delete;

    StandaloneVkDevice(StandaloneVkDevice&& o) noexcept
        : instance(o.instance), phys(o.phys), device(o.device), queue(o.queue),
          cmdPool(o.cmdPool), queueFamily(o.queueFamily), ctx(std::move(o.ctx)) {
        o.instance = VK_NULL_HANDLE;
        o.phys = VK_NULL_HANDLE;
        o.device = VK_NULL_HANDLE;
        o.queue = VK_NULL_HANDLE;
        o.cmdPool = VK_NULL_HANDLE;
    }

    StandaloneVkDevice& operator=(StandaloneVkDevice&& o) noexcept {
        if (this != &o) {
            destroy();
            instance = o.instance; phys = o.phys; device = o.device;
            queue = o.queue; cmdPool = o.cmdPool; queueFamily = o.queueFamily;
            ctx = std::move(o.ctx);
            o.instance = VK_NULL_HANDLE; o.phys = VK_NULL_HANDLE;
            o.device = VK_NULL_HANDLE; o.queue = VK_NULL_HANDLE; o.cmdPool = VK_NULL_HANDLE;
        }
        return *this;
    }

    void destroy() noexcept {
        if (device != VK_NULL_HANDLE) {
            if (ctx.table().vkDeviceWaitIdle) ctx.table().vkDeviceWaitIdle(device);
            if (cmdPool != VK_NULL_HANDLE && ctx.table().vkDestroyCommandPool) {
                ctx.table().vkDestroyCommandPool(device, cmdPool, nullptr);
            }
            if (ctx.table().vkDestroyDevice) ctx.table().vkDestroyDevice(device, nullptr);
            cmdPool = VK_NULL_HANDLE;
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    ~StandaloneVkDevice() { destroy(); }

    static Result<StandaloneVkDevice> create(int32_t deviceIndex) {
        if (volkInitialize() != VK_SUCCESS) {
            return Status::error(StatusCode::Unsupported, "volkInitialize failed (no Vulkan loader)");
        }

        StandaloneVkDevice dev{};
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Cy3DGNE-Train";
        app.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &dev.instance) != VK_SUCCESS) {
            return Status::error(StatusCode::Unsupported, "vkCreateInstance failed");
        }
        volkLoadInstance(dev.instance);

        uint32_t pdCount = 0u;
        vkEnumeratePhysicalDevices(dev.instance, &pdCount, nullptr);
        if (pdCount == 0u) {
            return Status::error(StatusCode::Unsupported, "No Vulkan physical devices found");
        }
        std::vector<VkPhysicalDevice> pds(pdCount);
        vkEnumeratePhysicalDevices(dev.instance, &pdCount, pds.data());

        if (deviceIndex >= 0 && static_cast<uint32_t>(deviceIndex) < pdCount) {
            dev.phys = pds[static_cast<uint32_t>(deviceIndex)];
        } else {
            dev.phys = pds[0];
            for (VkPhysicalDevice pd : pds) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(pd, &props);
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                    props.apiVersion >= VK_API_VERSION_1_3) {
                    dev.phys = pd;
                    break;
                }
            }
        }

        uint32_t qfCount = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(dev.phys, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev.phys, &qfCount, qfs.data());
        bool foundQ = false;
        for (uint32_t i = 0u; i < qfCount; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                dev.queueFamily = i;
                foundQ = true;
                break;
            }
        }
        if (!foundQ) {
            return Status::error(StatusCode::Unsupported, "No Vulkan compute queue family");
        }

        // CyNNL 0.3: enable exactly what CyNNL can use on this device, and tell CyNNL what was
        // enabled (its capabilities are then the intersection of supported and enabled).
        auto reqRes = cynnl::vk::queryDeviceRequirements(dev.instance, dev.phys, {}, vkGetInstanceProcAddr);
        if (!reqRes.ok()) return reqRes.status();
        cynnl::vk::DeviceRequirements req = std::move(reqRes.value());
        if (!req.usable()) {
            std::string missing;
            for (const auto& m : req.missingRequired) missing += (missing.empty() ? "" : ", ") + m;
            return Status::error(StatusCode::Unsupported, "Vulkan device lacks features required by CyNNL: " + missing);
        }
        void* featureChain = req.featureChain();

        float qPrio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = dev.queueFamily;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &qPrio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = featureChain;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
        dci.ppEnabledExtensionNames = req.extensions.data();

        if (vkCreateDevice(dev.phys, &dci, nullptr, &dev.device) != VK_SUCCESS) {
            return Status::error(StatusCode::Unsupported, "vkCreateDevice failed");
        }

        vkGetDeviceQueue(dev.device, dev.queueFamily, 0u, &dev.queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = dev.queueFamily;
        if (vkCreateCommandPool(dev.device, &cpci, nullptr, &dev.cmdPool) != VK_SUCCESS) {
            return Status::error(StatusCode::IoError, "vkCreateCommandPool failed");
        }

        cynnl::vk::ExternalVkContext extCtx{};
        extCtx.instance = dev.instance;
        extCtx.physicalDevice = dev.phys;
        extCtx.device = dev.device;
        extCtx.computeQueueFamilyIndex = dev.queueFamily;
        extCtx.getInstanceProcAddr = vkGetInstanceProcAddr;
        extCtx.enabledFeatureChain = featureChain;
        extCtx.enabledExtensionNames = req.extensions.data();
        extCtx.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
        auto ctxRes = cynnl::vk::VkContext::create(extCtx);
        if (!ctxRes.ok()) return ctxRes.status();
        dev.ctx = std::move(ctxRes.value());
        return dev;
    }
};

struct GpuTrainingView {
    uint32_t width = 0u;
    uint32_t height = 0u;
    float depthToMeters = 1.0f;
    float exposureScale = 1.0f;
    cynnl::vk::GpuBuffer baseColor;
    cynnl::vk::GpuBuffer albedoRough;
    cynnl::vk::GpuBuffer normalMetal;
    cynnl::vk::GpuBuffer depth;
    cynnl::vk::GpuBuffer motion;
    cynnl::vk::GpuBuffer matId;
    cynnl::vk::GpuBuffer teacher;

    [[nodiscard]] vk::VkGbufferViews gbufViews(float light) const noexcept {
        return vk::VkGbufferViews{
            width, height,
            baseColor.slice(), albedoRough.slice(), normalMetal.slice(),
            depth.slice(), motion.slice(), matId.slice(),
            depthToMeters, exposureScale * light
        };
    }
};

Status uploadBufferSync(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool pool,
    const void* src,
    VkDeviceSize bytes,
    cynnl::vk::GpuBuffer& dst) {
    auto devRes = cynnl::vk::GpuBuffer::create(
        ctx, std::max<VkDeviceSize>(bytes, 16),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!devRes.ok()) return devRes.status();

    auto stgRes = cynnl::vk::GpuBuffer::create(
        ctx, std::max<VkDeviceSize>(bytes, 16),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    if (auto st = stgRes.value().uploadHost(src, bytes); !st.ok()) return st;

    if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
        VkBufferCopy cp{0, 0, bytes};
        ctx.table().vkCmdCopyBuffer(cmd, stgRes.value().handle(), devRes.value().handle(), 1u, &cp);
    }); !st.ok()) return st;

    dst = std::move(devRes.value());
    return Status::success();
}

} // namespace

Result<DistillReport> distillOnGpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames,
    const std::vector<SceneFrame>* validationFrames) {
    const auto tStart = std::chrono::steady_clock::now();
    if (auto st = validateDistillConfig(cfg); !st.ok()) return st;

    auto devRes = StandaloneVkDevice::create(cfg.gpuDeviceIndex);
    if (!devRes.ok()) return devRes.status();
    auto dev = std::move(devRes.value());

    // After the device: `auto` falls back to the CPU without rendering the scene twice.
    detail::TrainingSet set;
    if (auto st = detail::prepareTrainingSet(cfg, precomputedFrames, validationFrames, set); !st.ok()) return st;
    const std::vector<SceneFrame>& frames = *set.training;

    const std::string resolvedLook = cfg.lookNameOverride.empty()
        ? std::string(lookName(cfg.lookStyle))
        : cfg.lookNameOverride;

    auto modelRes = Cy3dgneModel::createEmpty(
        cfg.preset, cfg.lookStyle, resolvedLook, cfg.learningRate, cfg.seed);
    if (!modelRes.ok()) return modelRes.status();
    Cy3dgneModel model = std::move(modelRes.value());
    model.bounds = cfg.bounds;

    uint32_t maxW = 0u, maxH = 0u;
    for (const auto& f : frames) {
        maxW = std::max(maxW, f.width);
        maxH = std::max(maxH, f.height);
    }
    const uint32_t maxPixels = maxW * maxH;

    vk::VkEnhancerCreateInfo eci{maxW, maxH, EnhancerBackend::Auto};
    vk::SpirvLibrary spirv; // only read by create()
    if (!cfg.spirvDirectory.empty()) {
        auto loaded = spirv.loadDirectory(cfg.spirvDirectory, /*requireAll=*/true);
        if (!loaded.ok()) return loaded.status();
        eci.shaderSource = &spirv;
    }
    auto sessRes = vk::VkEnhancerSession::create(dev.ctx, eci);
    if (!sessRes.ok()) return sessRes.status();
    auto vkSess = std::move(sessRes.value());

    // Training VkNetwork (CyNNL 0.3 split training: forward -> Cy3DGNE output gradient -> backward)
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = model.network.config();
    nci.enableTraining = true;
    nci.enableFusedInference = true;
    nci.maxInferBatchSize = 64u; // never used for batched inference here
    nci.maxTrainBatchSize = maxPixels;
    nci.inferBackend = cynnl::ExecutionBackend::Auto;
    nci.trainBackend = cynnl::ExecutionBackend::Auto;

    auto netRes = cynnl::vk::VkNetwork::create(dev.ctx, nci);
    if (!netRes.ok()) return netRes.status();
    auto vkNet = std::move(netRes.value());
    if (auto st = vkNet.uploadFromCpu(dev.queue, dev.cmdPool, model.network); !st.ok()) return st;

    // Upload all training views to VRAM
    std::vector<GpuTrainingView> gpuViews(frames.size());
    for (size_t v = 0; v < frames.size(); ++v) {
        const auto& f = frames[v];
        const auto gv = f.gbuffer.view();
        const size_t nPix = gv.pixelCount();
        auto& dst = gpuViews[v];
        dst.width = f.width;
        dst.height = f.height;
        dst.depthToMeters = gv.depthToMeters;
        dst.exposureScale = gv.exposureScale;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, gv.baseColorHDR.data(), nPix * sizeof(Float4), dst.baseColor); !st.ok()) return st;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, gv.albedoRoughness.data(), nPix * sizeof(Float4), dst.albedoRough); !st.ok()) return st;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, gv.normalMetallic.data(), nPix * sizeof(Float4), dst.normalMetal); !st.ok()) return st;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, gv.depth.data(), nPix * sizeof(float), dst.depth); !st.ok()) return st;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, gv.motionVectors.data(), nPix * sizeof(Float2), dst.motion); !st.ok()) return st;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, gv.materialClassId.data(), nPix * sizeof(uint32_t), dst.matId); !st.ok()) return st;
        if (auto st = uploadBufferSync(dev.ctx, dev.queue, dev.cmdPool, f.teacherHDR.data(), nPix * sizeof(Float4), dst.teacher); !st.ok()) return st;
    }

    // 48-D features of the current step: they depend on its view and on its light
    auto featRes = cynnl::vk::GpuBuffer::create(
        dev.ctx, static_cast<VkDeviceSize>(maxPixels) * kFeatureDim * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!featRes.ok()) return featRes.status();
    auto features = std::move(featRes.value());

    // dL/dOutput written by Cy3DGNE's loss kernel (TrainSignal::OutputGradient)
    auto gradRes = cynnl::vk::GpuBuffer::create(
        dev.ctx, static_cast<VkDeviceSize>(maxPixels) * kResidualDim * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!gradRes.ok()) return gradRes.status();
    auto gradBuf = std::move(gradRes.value());

    auto lossBufRes = cynnl::vk::GpuBuffer::create(
        dev.ctx, 16,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!lossBufRes.ok()) return lossBufRes.status();
    auto lossBuf = std::move(lossBufRes.value());

    // Non-blocking loss readback: every step copies its loss into its own float of a host-visible
    // buffer; the host reads them once the submissions completed (no mid-training stall).
    const uint32_t historyCount = std::max(cfg.trainSteps, 1u);
    auto histRes = cynnl::vk::GpuBuffer::create(
        dev.ctx, static_cast<VkDeviceSize>(historyCount) * sizeof(float),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!histRes.ok()) return histRes.status();
    auto lossHistory = std::move(histRes.value());

    // Check every training call once, outside the loop (CyNNL 0.3 validateTrainStep).
    for (const auto& gv : gpuViews) {
        const uint32_t nPix = gv.width * gv.height;
        if (auto st = vkNet.validateTrainStep(features.slice(), gradBuf.slice(), nPix, 0u); !st.ok()) return st;
    }

    cynnl::vk::SubmitContextDesc sdesc{};
    sdesc.ringSize = 3u;
    sdesc.commandPool = dev.cmdPool;
    sdesc.poolAllowsCommandBufferReset = true; // pool created with RESET_COMMAND_BUFFER_BIT
    auto submitRes = cynnl::vk::SubmitContext::create(dev.ctx, dev.queue, sdesc);
    if (!submitRes.ok()) return submitRes.status();
    auto submit = std::move(submitRes.value());

    // Several training steps per command buffer, up to ringSize submissions in flight.
    constexpr uint32_t kStepsPerSubmit = 25u;
    uint32_t step = 0u;
    size_t featuresView = gpuViews.size(); // none yet
    float featuresLight = 0.0f;
    while (step < cfg.trainSteps) {
        const uint32_t chunk = std::min(kStepsPerSubmit, cfg.trainSteps - step);
        Status recSt = Status::success();
        auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
            for (uint32_t k = 0u; k < chunk && recSt.ok(); ++k) {
                const uint32_t curStep = step + k;
                const size_t vIdx = curStep % gpuViews.size();
                const auto& gv = gpuViews[vIdx];
                const uint32_t nPix = gv.width * gv.height;
                const float light = detail::trainingLight(cfg, curStep);
                const auto views = gv.gbufViews(light);
                const cynnl::vk::BufferSlice outputs = vkNet.trainOutputsBuffer();

                // Pyramid (also read by the loss: contact weighting) and features of the current step
                if (vIdx != featuresView || light != featuresLight) {
                    recSt = vkSess.recordBuildGbufferPyramid(cmd, views);
                    if (recSt.ok()) recSt = vkSess.recordExtractFeatures(cmd, views, features.slice());
                    if (!recSt.ok()) break;
                    featuresView = vIdx;
                    featuresLight = light;
                }
                // 1. Forward pass (master weights) -> raw residual logits z in trainOutputsBuffer()
                recSt = vkNet.recordTrainForward(cmd, features.slice(), cynnl::vk::BufferSlice{}, nPix, 0u);
                if (!recSt.ok()) break;
                dev.ctx.barrierComputeToCompute(cmd);
                // 2. Exact analytic output gradient d(N*L)/dz + mean loss of the step
                recSt = vkSess.recordComputePseudoTargets(
                    cmd, views, gv.teacher.slice(), outputs, gradBuf.slice(), lossBuf.slice(),
                    model.bounds, detail::lossAtLight(cfg.loss, light), vk::TrainSignal::OutputGradient);
                if (!recSt.ok()) break;
                dev.ctx.barrierComputeToTransfer(cmd);
                const VkBufferCopy cp{lossBuf.slice().offset, static_cast<VkDeviceSize>(curStep) * sizeof(float), sizeof(float)};
                dev.ctx.table().vkCmdCopyBuffer(cmd, lossBuf.handle(), lossHistory.handle(), 1u, &cp);
                // 3. Backward + Adam + EMA with dL/dz = g / N (CyNNL applies no 1/N itself)
                recSt = vkNet.recordTrainBackward(cmd, features.slice(), gradBuf.slice(), nPix, 0u,
                                                  1.0f / static_cast<float>(nPix));
            }
            dev.ctx.barrierToHost(cmd);
        });
        if (!ticket.ok()) return ticket.status();
        if (!recSt.ok()) {
            (void)submit.waitIdle();
            return recSt;
        }
        step += chunk;
    }
    if (auto st = submit.waitIdle(); !st.ok()) return st;

    std::vector<float> losses(historyCount, 0.0f);
    if (auto st = lossHistory.downloadHost(losses.data(), losses.size() * sizeof(float)); !st.ok()) return st;
    const double initialLoss = cfg.trainSteps > 0u ? static_cast<double>(losses.front()) : 0.0;
    const double finalLoss = cfg.trainSteps > 0u ? static_cast<double>(losses[cfg.trainSteps - 1u]) : 0.0;
    if (cfg.verbose) {
        for (uint32_t s = 0u; s < cfg.trainSteps; ++s) {
            if (s == 0u || (s + 1u) % 50u == 0u || s + 1u == cfg.trainSteps) {
                std::printf("[cy3dgne-train GPU] step %4u/%u | loss=%.5f\n", s + 1u, cfg.trainSteps, losses[s]);
            }
        }
    }

    // Optimizer steps really applied on the GPU (empty or non-finite steps are skipped by CyNNL 0.3)
    auto trainState = vkNet.readTrainState(dev.queue, dev.cmdPool, 0u);
    if (!trainState.ok()) return trainState.status();
    const uint32_t appliedSteps = static_cast<uint32_t>(trainState.value().mlpStep);
    if (cfg.verbose && trainState.value().skippedSteps > 0u) {
        std::printf("[cy3dgne-train GPU] %u step(s) skipped (non-finite gradients)\n", trainState.value().skippedSteps);
    }

    // Download trained weights back to CPU model
    if (auto st = vkNet.downloadToCpu(dev.queue, dev.cmdPool, model.network); !st.ok()) return st;

    DistillReport report{};
    if (auto st = detail::evaluateTraining(set, std::move(model), appliedSteps, initialLoss, finalLoss, report); !st.ok()) {
        return st;
    }
    report.elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    report.activeBackendName = "Vulkan GPU (" + dev.ctx.capabilities().deviceName + ")";
    return report;
}

} // namespace cy3dgne
