#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace cytexyr {

/// Injectable parallel-for executor. Implementations must run every task index in
/// [0, taskCount) exactly once and return only when all tasks completed.
///
/// CyTexyr only submits tasks that write disjoint outputs, so results never depend on
/// the number of workers or on scheduling order (1 thread == N threads, bit for bit).
class IJobSystem {
public:
    virtual ~IJobSystem() = default;

    /// Number of threads that may execute tasks concurrently (>= 1).
    [[nodiscard]] virtual std::uint32_t concurrency() const noexcept = 0;

    /// Runs `task(i)` for every i in [0, taskCount). Exceptions thrown by tasks are
    /// rethrown (first one) after all tasks finished.
    virtual void parallelFor(std::uint32_t taskCount,
                             const std::function<void(std::uint32_t)>& task) = 0;
};

/// Runs every task on the calling thread, in order.
class SerialJobSystem final : public IJobSystem {
public:
    [[nodiscard]] std::uint32_t concurrency() const noexcept override {
        return 1;
    }
    void parallelFor(std::uint32_t taskCount,
                     const std::function<void(std::uint32_t)>& task) override;
};

/// Persistent worker pool. The calling thread participates in `parallelFor`.
class ThreadPoolJobSystem final : public IJobSystem {
public:
    /// `threadCount == 0` uses `std::thread::hardware_concurrency()`.
    explicit ThreadPoolJobSystem(std::uint32_t threadCount = 0);
    ~ThreadPoolJobSystem() override;

    ThreadPoolJobSystem(const ThreadPoolJobSystem&) = delete;
    ThreadPoolJobSystem& operator=(const ThreadPoolJobSystem&) = delete;

    [[nodiscard]] std::uint32_t concurrency() const noexcept override;
    void parallelFor(std::uint32_t taskCount,
                     const std::function<void(std::uint32_t)>& task) override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Process-wide serial executor used when callers pass `nullptr`.
[[nodiscard]] IJobSystem& serialJobSystem() noexcept;

/// Splits [0, itemCount) into contiguous chunks of `grain` items and runs
/// `fn(begin, end)` for each chunk on `jobs` (serial when `jobs == nullptr`).
void parallelForRange(IJobSystem* jobs, std::uint32_t itemCount, std::uint32_t grain,
                      const std::function<void(std::uint32_t begin, std::uint32_t end)>& fn);

} // namespace cytexyr
