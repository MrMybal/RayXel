// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/bake/bake.hpp"
#include <cynnl/vk/network.hpp>
#include <cynnl/vk/submit.hpp>
#include <functional>
namespace cynm {
// GPU distillation (an offline tool path: it owns its submissions on `queue`). Weights go up and come
// back through CyNNL's record* forms (recordUploadFromCpu, recordDownloadToCpu, recordTrainStateReadback)
// in its own submissions, never through a synchronous transfer. step() only copies a batch into host-visible memory; every stepsPerSubmit
// batches are recorded into one command buffer (one recordTrainStep and one recordLossReadback per
// step) and submitted asynchronously, while the CPU builds the next batches into the other buffer
// set. Losses are checked when their submission completes, so divergence is reported at most
// 2 * stepsPerSubmit steps late. deterministicReductions makes the loss and MLP updates bit-stable
// across runs; the trainable grid encoding still accumulates its gradients with atomics.
class GpuTraining final : public TrainingBackend {
  public:
    GpuTraining(const cynnl::vk::VkContext &ctx, VkQueue queue, uint32_t stepsPerSubmit = 16,
                bool deterministicReductions = true)
        : ctx_(ctx), queue_(queue), stepsPerSubmit_(std::max(1u, stepsPerSubmit)),
          deterministic_(deterministicReductions) {}
    ~GpuTraining() override;
    Status begin(const cynnl::CpuNetwork &, uint32_t) override;
    Status step(std::span<const float>, std::span<const float>, uint32_t) override;
    Status finish(cynnl::CpuNetwork &) override;
    float lastLoss() const override { return loss_; }
    // Steps the optimizer skipped (empty batch or non-finite gradients), read by finish().
    uint32_t skippedSteps() const { return skipped_; }

  private:
    struct Set {
        cynnl::vk::GpuBuffer inputs, targets, losses;
        std::vector<uint32_t> counts;
        cynnl::vk::SubmitTicket ticket;
    };
    Status flush();
    Status retire(Set &);
    Status submitAndWait(const std::function<Status(VkCommandBuffer)> &);
    cynnl::vk::VkContext ctx_;
    VkQueue queue_;
    uint32_t stepsPerSubmit_;
    bool deterministic_;
    cynnl::vk::VkNetwork network_;
    cynnl::vk::SubmitContext submit_;
    cynnl::vk::GpuBuffer staging_; // weights up, weights and train state back
    void *stagingMapped_ = nullptr;
    uint64_t trainStateOffset_ = 0;
    Set sets_[2];
    uint64_t inputStride_ = 0, targetStride_ = 0;
    uint32_t current_ = 0, batch_ = 0, inputDim_ = 0, outputDim_ = 0, skipped_ = 0, submitted_ = 0;
    float loss_ = 0;
};
} // namespace cynm
