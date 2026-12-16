// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/vk/session_vk.hpp"

#include <array>

namespace cybssrdf::vk {

namespace {

cynnl::ExecutionBackend mapExecutionBackend(Backend b) noexcept {
    switch (b) {
    case Backend::GpuFp16:    return cynnl::ExecutionBackend::GpuFp16;
    case Backend::GpuDp4a:    return cynnl::ExecutionBackend::GpuDp4a;
    case Backend::GpuCoopMat: return cynnl::ExecutionBackend::GpuCoopMat;
    case Backend::GpuCoopVec: return cynnl::ExecutionBackend::GpuCoopVec;
    case Backend::NeuralAuto:
    default:                  return cynnl::ExecutionBackend::Auto;
    }
}

struct alignas(8) EvalInlinePC {
    uint32_t sampleCount;
    uint32_t networkId;
    uint32_t outputDecoded;
    uint32_t pad0;
    cynnl::vk::InlineInferAddresses net;
};
static_assert(sizeof(EvalInlinePC) == 104, "EvalInlinePC layout must match Slang (104 bytes)");

struct alignas(8) RenderScenePC {
    uint32_t width;
    uint32_t height;
    uint32_t spp;
    uint32_t maxRwBounces;
    uint32_t method;
    uint32_t seed;
    uint32_t closeupEar;
    uint32_t pad0;
    cynnl::vk::InlineInferAddresses net;
};
static_assert(sizeof(RenderScenePC) == 120, "RenderScenePC layout must match Slang (120 bytes)");

} // namespace

Result<VkBssrdfSession> VkBssrdfSession::create(const cynnl::vk::ExternalVkContext& extCtx,
                                                const BssrdfModel& model,
                                                const VkBssrdfSessionCreateInfo& info) {
    auto ctxRes = cynnl::vk::VkContext::create(extCtx);
    if (!ctxRes.ok()) {
        return ctxRes.status();
    }
    return create(ctxRes.value(), model, info);
}

Result<VkBssrdfSession> VkBssrdfSession::create(const cynnl::vk::VkContext& ctx,
                                                const BssrdfModel& model,
                                                const VkBssrdfSessionCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession: invalid VkContext");
    }
    if (!model.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession: invalid BssrdfModel");
    }

    const auto& caps = ctx.capabilities();
    const bool canBda = info.enableInlineBda && caps.supportsBufferDeviceAddress && caps.supportsInt64;

    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = model.network().config();
    netInfo.maxBatchSize = info.maxInferBatchSize;
    netInfo.maxInferBatchSize = info.maxInferBatchSize;
    netInfo.maxTrainBatchSize = info.enableTraining ? std::max(info.maxTrainBatchSize, 64u) : 0u;
    netInfo.enableTraining = info.enableTraining;
    netInfo.inferBackend = mapExecutionBackend(info.backend);
    netInfo.trainBackend = cynnl::ExecutionBackend::Auto;
    netInfo.enableFusedInference = true;
    netInfo.deviceAddressBuffers = canBda;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) {
        return netRes.status();
    }

    auto descBufRes = cynnl::vk::InlineEvalDescBuffer::create(ctx, netRes.value(), info.useEmaWeights);
    if (!descBufRes.ok()) {
        return descBufRes.status();
    }

    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }

    auto dummyPreRes = cynnl::vk::GpuBuffer::create(
        ctx, 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dummyPreRes.ok()) {
        return dummyPreRes.status();
    }

    VkBssrdfSession s;
    s.ctx_ = ctx;
    s.useEmaWeights_ = info.useEmaWeights;
    s.shaderSource_ = info.shaderSource;
    s.net_ = std::move(netRes.value());
    s.inlineDesc_ = std::move(descBufRes.value());
    s.arena_ = std::move(arenaRes.value());
    s.dummyPreEval_ = std::move(dummyPreRes.value());

    if (canBda) {
        auto addrRes = cynnl::vk::inlineInferAddresses(s.net_, info.useEmaWeights);
        if (addrRes.ok()) {
            s.bdaAddrs_ = addrRes.value();
            s.bdaInlineActive_ = true;
        }
    }

    // Build required FP16 bound-buffer inline kernel (works on every Vulkan 1.3 GPU)
    {
        auto spv = resolveProgramSpirv("eval_inline_buf_fp16", info.shaderSource);
        if (!spv.ok()) return spv.status();
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spv.value();
        kd.entryPoint = "mainEvalInline";
        kd.storageBufferCount = 11u;
        kd.pushConstantBytes = sizeof(EvalInlinePC);
        auto kr = cynnl::vk::ComputeKernel::create(ctx, kd);
        if (!kr.ok()) return kr.status();
        s.kInlineBufFp16_ = std::move(kr.value());
    }

    // Build optional BDA FP16 inline & scene kernels (requires BDA + int64)
    if (s.bdaInlineActive_) {
        {
            auto spv = resolveProgramSpirv("eval_inline_bda_fp16", info.shaderSource);
            if (!spv.ok()) return spv.status();
            cynnl::vk::ComputeKernelDesc kd{};
            kd.spirv = spv.value();
            kd.entryPoint = "mainEvalInline";
            kd.storageBufferCount = 3u;
            kd.pushConstantBytes = sizeof(EvalInlinePC);
            auto kr = cynnl::vk::ComputeKernel::create(ctx, kd);
            if (!kr.ok()) return kr.status();
            s.kInlineBdaFp16_ = std::move(kr.value());
        }
        {
            auto spv = resolveProgramSpirv("render_scene_rw", info.shaderSource);
            if (!spv.ok()) return spv.status();
            cynnl::vk::ComputeKernelDesc kd{};
            kd.spirv = spv.value();
            kd.entryPoint = "mainRenderRandomWalk";
            kd.storageBufferCount = 4u;
            kd.pushConstantBytes = sizeof(RenderScenePC);
            auto kr = cynnl::vk::ComputeKernel::create(ctx, kd);
            if (!kr.ok()) return kr.status();
            s.kRenderSceneRw_ = std::move(kr.value());
        }
        {
            auto spv = resolveProgramSpirv("render_scene_fp16", info.shaderSource);
            if (!spv.ok()) return spv.status();
            cynnl::vk::ComputeKernelDesc kd{};
            kd.spirv = spv.value();
            kd.entryPoint = "mainRenderBssrdf";
            kd.storageBufferCount = 4u;
            kd.pushConstantBytes = sizeof(RenderScenePC);
            auto kr = cynnl::vk::ComputeKernel::create(ctx, kd);
            if (!kr.ok()) return kr.status();
            s.kRenderSceneFp16_ = std::move(kr.value());
        }
    }

    // CoopVec inline pipelines are 7+ MB SPIR-V (instantiating all CyNNL widths);
    // record whether CoopVec inline is ready and compile each pipeline lazily on first use.
    if (caps.supportsCoopVec &&
        ((s.inlineDesc_.desc().flags & cynnl::vk::kInlineFlagCoopVecReady) != 0u)) {
        s.coopVecInlineActive_ = true;
    }

    s.valid_ = true;
    return s;
}

bool VkBssrdfSession::ensureCoopVecKernel(cynnl::vk::ComputeKernel& slot,
                                          const char* programName,
                                          uint32_t storageBufferCount,
                                          uint32_t pushConstantBytes) {
    if (slot.valid()) {
        return true;
    }
    if (!coopVecInlineActive_) {
        return false;
    }
    auto spv = resolveProgramSpirv(programName, shaderSource_);
    if (!spv.ok()) {
        return false;
    }
    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spv.value();
    kd.entryPoint = (storageBufferCount == 4u) ? "mainRenderBssrdf" : "mainEvalInline";
    kd.storageBufferCount = storageBufferCount;
    kd.pushConstantBytes = pushConstantBytes;
    auto kr = cynnl::vk::ComputeKernel::create(ctx_, kd);
    if (!kr.ok()) {
        return false;
    }
    slot = std::move(kr.value());
    return true;
}

Status VkBssrdfSession::recordUploadWeights(VkCommandBuffer cmd,
                                            const BssrdfModel& model,
                                            const cynnl::vk::StagingRange& staging) {
    if (!valid_ || !model.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession::recordUploadWeights: invalid state");
    }
    if (auto st = net_.recordUploadFromCpu(cmd, model.network(), staging); !st.ok()) {
        return st;
    }
    return inlineDesc_.update(net_, useEmaWeights_);
}

Status VkBssrdfSession::uploadWeightsSync(VkQueue queue, VkCommandPool cmdPool, const BssrdfModel& model) {
    if (!valid_ || !model.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession::uploadWeightsSync: invalid state");
    }
    if (auto st = net_.uploadFromCpu(queue, cmdPool, model.network()); !st.ok()) {
        return st;
    }
    return inlineDesc_.update(net_, useEmaWeights_);
}

Result<cynnl::vk::InlineInferAddresses> VkBssrdfSession::inlineAddresses() const {
    if (!valid_) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession: not initialized");
    }
    return cynnl::vk::inlineInferAddresses(net_, useEmaWeights_);
}

cynnl::vk::InlineInferBindings VkBssrdfSession::inlineBindings() const {
    return cynnl::vk::inlineInferBindings(net_, useEmaWeights_);
}

Status VkBssrdfSession::recordInferBatch(VkCommandBuffer cmd,
                                         cynnl::vk::BufferSlice inFeatures,
                                         cynnl::vk::BufferSlice outRaw,
                                         uint32_t sampleCount) {
    if (!valid_) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession: not initialized");
    }
    return net_.recordInfer(cmd, inFeatures, outRaw, sampleCount, useEmaWeights_, 0u);
}

Status VkBssrdfSession::recordEvalInline(VkCommandBuffer cmd,
                                         cynnl::vk::BufferSlice inFeatures,
                                         cynnl::vk::BufferSlice outBuffer,
                                         uint32_t sampleCount,
                                         bool useBda,
                                         bool outputDecoded,
                                         bool preferCoopVec) {
    if (!valid_) {
        return Status::error(StatusCode::InvalidArgument, "VkBssrdfSession: not initialized");
    }
    if (sampleCount == 0u) {
        return Status::success();
    }

    EvalInlinePC pc{};
    pc.sampleCount = sampleCount;
    pc.networkId = 0u;
    pc.outputDecoded = outputDecoded ? 1u : 0u;
    pc.net = bdaAddrs_;

    const uint32_t groups = (sampleCount + 63u) / 64u;
    if (useBda && bdaInlineActive_) {
        const bool useCv = preferCoopVec && ensureCoopVecKernel(
            kInlineBdaCoopVec_, "eval_inline_bda_coopvec", 3u, sizeof(EvalInlinePC));
        auto& k = useCv ? kInlineBdaCoopVec_ : kInlineBdaFp16_;
        const std::array<cynnl::vk::BufferSlice, 3> bufs = {inlineDesc_.slice(), inFeatures, outBuffer};
        if (auto st = k.bind(cmd, bufs, &pc, sizeof(pc), &arena_, cynnl::vk::BindingHint::Transient); !st.ok()) {
            return st;
        }
        k.dispatch(cmd, groups, 1u, 1u);
        return Status::success();
    }

    const bool useCv = preferCoopVec && ensureCoopVecKernel(
        kInlineBufCoopVec_, "eval_inline_buf_coopvec", 11u, sizeof(EvalInlinePC));
    auto& k = useCv ? kInlineBufCoopVec_ : kInlineBufFp16_;
    const auto b = cynnl::vk::inlineInferBindings(net_, useEmaWeights_);
    const std::array<cynnl::vk::BufferSlice, 11> bufs = {
        inlineDesc_.slice(),
        b[cynnl::vk::InlineBinding::EncodingSlices],
        b[cynnl::vk::InlineBinding::GridLevels],
        b[cynnl::vk::InlineBinding::EncodingParamsFp16],
        b[cynnl::vk::InlineBinding::MlpLayers],
        b[cynnl::vk::InlineBinding::MlpFp16],
        b[cynnl::vk::InlineBinding::CoopLayers],
        b[cynnl::vk::InlineBinding::CoopWeights],
        b[cynnl::vk::InlineBinding::CoopBiases],
        inFeatures,
        outBuffer
    };
    if (auto st = k.bind(cmd, bufs, &pc, sizeof(pc), &arena_, cynnl::vk::BindingHint::Transient); !st.ok()) {
        return st;
    }
    k.dispatch(cmd, groups, 1u, 1u);
    return Status::success();
}

Status VkBssrdfSession::recordRenderScene(VkCommandBuffer cmd,
                                          cynnl::vk::BufferSlice outImage,
                                          cynnl::vk::BufferSlice outBacklitMask,
                                          const SceneRenderParams& params,
                                          uint32_t method,
                                          cynnl::vk::BufferSlice preEvalOut,
                                          bool preferCoopVec) {
    if (!valid_ || !kRenderSceneFp16_.valid()) {
        return Status::error(StatusCode::Unsupported,
                             "VkBssrdfSession::recordRenderScene requires BDA-capable Vulkan device");
    }

    RenderScenePC pc{};
    pc.width = params.width;
    pc.height = params.height;
    pc.spp = params.spp;
    pc.maxRwBounces = params.maxRwBounces;
    pc.method = method;
    pc.seed = params.seed;
    pc.closeupEar = params.closeupEar ? 1u : 0u;
    pc.net = bdaAddrs_;

    cynnl::vk::ComputeKernel* kPtr = &kRenderSceneFp16_;
    if (method == 0u) {
        kPtr = &kRenderSceneRw_;
    } else if (preferCoopVec && (method == 2u || method == 3u) &&
               ensureCoopVecKernel(kRenderSceneCoopVec_, "render_scene_coopvec", 4u, sizeof(RenderScenePC))) {
        kPtr = &kRenderSceneCoopVec_;
    }
    auto& k = *kPtr;
    const cynnl::vk::BufferSlice pre = preEvalOut.valid() ? preEvalOut : dummyPreEval_.slice();
    const std::array<cynnl::vk::BufferSlice, 4> bufs = {inlineDesc_.slice(), outImage, outBacklitMask, pre};
    if (auto st = k.bind(cmd, bufs, &pc, sizeof(pc), &arena_, cynnl::vk::BindingHint::Transient); !st.ok()) {
        return st;
    }
    k.dispatch(cmd, (params.width + 7u) / 8u, (params.height + 7u) / 8u, 1u);
    return Status::success();
}

} // namespace cybssrdf::vk
