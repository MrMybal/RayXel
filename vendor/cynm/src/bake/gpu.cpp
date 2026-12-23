// SPDX-License-Identifier: MIT
#include "cynm/bake/gpu.hpp"
#include <cstddef>
#include <string>
namespace cynm {
GpuTraining::~GpuTraining() {
    // Buffers are destroyed after this body: wait for the steps still in flight.
    if (submit_.valid())
        (void)submit_.waitIdle();
}
Status GpuTraining::begin(const cynnl::CpuNetwork &cpu, uint32_t batch) {
    if (submit_.valid())
        (void)submit_.waitIdle();
    if (!batch)
        return Status::error(StatusCode::InvalidArgument, "Empty training batch");
    cynnl::vk::VkNetworkCreateInfo info;
    info.config = cpu.config();
    info.maxInferBatchSize = 1;
    info.maxTrainBatchSize = batch;
    info.enableTraining = true;
    info.trainBackend = cynnl::ExecutionBackend::GpuFp16;
    info.deterministicReductions = deterministic_;
    auto n = cynnl::vk::VkNetwork::create(ctx_, info);
    if (!n)
        return n.status();
    network_ = std::move(n.value());
    // Two sets in flight at most: one recorded by the GPU while the CPU fills the other.
    cynnl::vk::SubmitContextDesc sd;
    sd.ringSize = 2;
    auto submit = cynnl::vk::SubmitContext::create(ctx_, queue_, sd);
    if (!submit)
        return submit.status();
    submit_ = std::move(submit.value());
    // One staging buffer: the upload, then the download followed by the train state.
    trainStateOffset_ = (network_.downloadStagingBytes() + 255) / 256 * 256;
    const uint64_t stagingBytes = std::max(network_.uploadStagingBytes(),
                                           trainStateOffset_ + cynnl::vk::VkNetwork::kTrainStateBytes);
    auto staging = cynnl::vk::GpuBuffer::create(
        ctx_, stagingBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging)
        return staging.status();
    staging_ = std::move(staging.value());
    stagingMapped_ = nullptr;
    if (auto r = ctx_.table().vkMapMemory(ctx_.device(), staging_.memory(), staging_.memoryOffset(), stagingBytes, 0,
                                          &stagingMapped_);
        r != VK_SUCCESS)
        return Status::deviceError(r, "Cannot map the GPU training staging buffer");
    auto st = submitAndWait([&](VkCommandBuffer cmd) {
        return network_.recordUploadFromCpu(cmd, cpu, {staging_.slice(0, network_.uploadStagingBytes()), stagingMapped_});
    });
    if (!st)
        return st;
    batch_ = batch;
    inputDim_ = cpu.inputDim();
    outputDim_ = cpu.outputDim();
    const uint64_t alignment = std::max<uint64_t>(1, ctx_.limits().minStorageBufferOffsetAlignment);
    auto align = [&](uint64_t bytes) { return (bytes + alignment - 1) / alignment * alignment; };
    inputStride_ = align(uint64_t(batch) * inputDim_ * sizeof(float));
    targetStride_ = align(uint64_t(batch) * outputDim_ * sizeof(float));
    auto make = [&](uint64_t bytes) {
        return cynnl::vk::GpuBuffer::create(
            ctx_, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    };
    for (auto &s : sets_) {
        auto in = make(inputStride_ * stepsPerSubmit_), target = make(targetStride_ * stepsPerSubmit_),
             losses = make(sizeof(float) * stepsPerSubmit_);
        if (!in)
            return in.status();
        if (!target)
            return target.status();
        if (!losses)
            return losses.status();
        s.inputs = std::move(in.value());
        s.targets = std::move(target.value());
        s.losses = std::move(losses.value());
        s.counts.clear();
        s.ticket = {};
    }
    current_ = 0;
    submitted_ = 0;
    skipped_ = 0;
    loss_ = 0;
    return Status::success();
}
Status GpuTraining::submitAndWait(const std::function<Status(VkCommandBuffer)> &record) {
    Status recorded;
    auto ticket = submit_.submitAsync([&](VkCommandBuffer cmd) {
        recorded = record(cmd);
        ctx_.barrierToHost(cmd);
    });
    if (!ticket)
        return ticket.status();
    auto st = submit_.wait(ticket.value());
    return recorded ? st : recorded;
}
Status GpuTraining::step(std::span<const float> inputs, std::span<const float> targets, uint32_t count) {
    if (!submit_.valid())
        return Status::error(StatusCode::InvalidArgument, "GPU training has not begun");
    if (count > batch_ || inputs.size() < size_t(count) * inputDim_ || targets.size() < size_t(count) * outputDim_)
        return Status::error(StatusCode::OutOfRange, "Training batch exceeds the reserved capacity");
    auto &s = sets_[current_];
    const uint64_t slot = s.counts.size();
    auto st = s.inputs.uploadHost(inputs.data(), uint64_t(count) * inputDim_ * sizeof(float), slot * inputStride_);
    if (!st)
        return st;
    st = s.targets.uploadHost(targets.data(), uint64_t(count) * outputDim_ * sizeof(float), slot * targetStride_);
    if (!st)
        return st;
    s.counts.push_back(count);
    return s.counts.size() == stepsPerSubmit_ ? flush() : Status::success();
}
Status GpuTraining::flush() {
    auto &s = sets_[current_];
    if (s.counts.empty())
        return Status::success();
    Status recorded;
    auto ticket = submit_.submitAsync([&](VkCommandBuffer cmd) {
        for (uint32_t j = 0; j < s.counts.size() && recorded.ok(); j++) {
            const uint32_t n = s.counts[j];
            recorded = network_.recordTrainStep(cmd, s.inputs.slice(j * inputStride_, uint64_t(n) * inputDim_ * 4),
                                                s.targets.slice(j * targetStride_, uint64_t(n) * outputDim_ * 4), n);
            if (recorded.ok())
                recorded = network_.recordLossReadback(cmd, s.losses.slice(4ull * j, 4));
        }
        ctx_.barrierToHost(cmd);
    });
    if (!ticket)
        return ticket.status();
    s.ticket = ticket.value();
    if (!recorded) {
        (void)submit_.wait(s.ticket);
        s.counts.clear();
        return recorded;
    }
    current_ ^= 1;
    // Reuse the other set only once its steps completed; this also checks their losses.
    return retire(sets_[current_]);
}
Status GpuTraining::retire(Set &s) {
    if (s.counts.empty())
        return Status::success();
    auto st = submit_.wait(s.ticket);
    if (!st)
        return st;
    std::vector<float> losses(s.counts.size());
    st = s.losses.downloadHost(losses.data(), losses.size() * sizeof(float));
    if (!st)
        return st;
    for (size_t j = 0; j < losses.size(); j++)
        if (!std::isfinite(losses[j]))
            return Status::error(StatusCode::OutOfRange,
                                 "Non-finite GPU training loss at step " + std::to_string(submitted_ + j));
    submitted_ += uint32_t(losses.size());
    loss_ = losses.back();
    s.counts.clear();
    s.ticket = {};
    return Status::success();
}
Status GpuTraining::finish(cynnl::CpuNetwork &cpu) {
    if (!submit_.valid())
        return Status::error(StatusCode::InvalidArgument, "GPU training has not begun");
    auto st = flush();
    if (!st)
        return st;
    // Retire in submission order so lastLoss() is the loss of the final step.
    for (uint32_t i = 0; i < 2; i++) {
        st = retire(sets_[current_ ^ i]);
        if (!st)
            return st;
    }
    const uint64_t downloadBytes = network_.downloadStagingBytes();
    st = submitAndWait([&](VkCommandBuffer cmd) {
        auto recorded = network_.recordTrainStateReadback(
            cmd, staging_.slice(trainStateOffset_, cynnl::vk::VkNetwork::kTrainStateBytes));
        return recorded ? network_.recordDownloadToCpu(cmd, staging_.slice(0, downloadBytes)) : recorded;
    });
    if (!st)
        return st;
    auto state = cynnl::vk::VkNetwork::decodeTrainState(static_cast<const std::byte *>(stagingMapped_) +
                                                            trainStateOffset_,
                                                        cynnl::vk::VkNetwork::kTrainStateBytes);
    if (!state)
        return state.status();
    skipped_ = state.value().skippedSteps;
    return network_.applyDownloadToCpu(stagingMapped_, downloadBytes, cpu);
}
} // namespace cynm
