#include "cytexyr/core/JobSystem.h"
#include "detail/Trace.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace cytexyr {
namespace {
// Set while a thread executes pool tasks: nested parallelFor calls then run inline.
thread_local const void* tlsActivePool = nullptr;
} // namespace

void SerialJobSystem::parallelFor(std::uint32_t taskCount,
                                  const std::function<void(std::uint32_t)>& task) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SerialJobSystem::parallelFor");
    CYTEXYR_TRACE_ADD(tasks, taskCount);
    for (std::uint32_t i = 0; i < taskCount; ++i) {
        task(i);
    }
}

struct ThreadPoolJobSystem::Impl {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::mutex submitMutex; // serializes concurrent parallelFor callers

    // Current batch, guarded by `mutex` (counters are atomic). `task` is null between two batches:
    // a worker only joins a batch that is still running, and parallelFor() does not end the batch
    // before every worker that joined it has left. No worker can then carry an index over.
    const std::function<void(std::uint32_t)>* task = nullptr;
    std::uint32_t taskCount = 0;
    std::atomic<std::uint32_t> next{0};
    std::atomic<std::uint32_t> finished{0};
    std::uint64_t generation = 0;
    std::uint32_t activeWorkers = 0;
    bool stop = false;
    std::exception_ptr firstError;
    std::mutex errorMutex;

    void runTasks(const std::function<void(std::uint32_t)>& batchTask, std::uint32_t batchCount) {
        CYTEXYR_TRACE_SCOPE("CyTexyr.Worker.Batch");
        const void* previous = tlsActivePool;
        tlsActivePool = this;
        for (;;) {
            const std::uint32_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= batchCount) {
                break;
            }
            try {
                batchTask(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(errorMutex);
                if (!firstError) {
                    firstError = std::current_exception();
                }
            }
            finished.fetch_add(1, std::memory_order_acq_rel);
        }
        tlsActivePool = previous;
    }

    void workerLoop() {
        CYTEXYR_TRACE_THREAD("CyTexyr worker");
        std::uint64_t seen = 0;
        for (;;) {
            const std::function<void(std::uint32_t)>* batchTask = nullptr;
            std::uint32_t batchCount = 0;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [&] { return stop || generation != seen; });
                if (stop) {
                    return;
                }
                seen = generation;
                if (task == nullptr) {
                    continue; // woken up late: this batch is already over
                }
                batchTask = task;
                batchCount = taskCount;
                ++activeWorkers;
            }
            runTasks(*batchTask, batchCount);
            {
                std::lock_guard<std::mutex> lock(mutex);
                --activeWorkers;
            }
            done.notify_all();
        }
    }
};

ThreadPoolJobSystem::ThreadPoolJobSystem(std::uint32_t threadCount) : m_impl(new Impl) {
    std::uint32_t count = threadCount;
    if (count == 0) {
        count = std::max(1u, std::thread::hardware_concurrency());
    }
    // The calling thread participates, so spawn count - 1 workers.
    for (std::uint32_t i = 1; i < count; ++i) {
        m_impl->workers.emplace_back([impl = m_impl.get()] { impl->workerLoop(); });
    }
}

ThreadPoolJobSystem::~ThreadPoolJobSystem() {
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        m_impl->stop = true;
    }
    m_impl->wake.notify_all();
    for (std::thread& t : m_impl->workers) {
        t.join();
    }
}

std::uint32_t ThreadPoolJobSystem::concurrency() const noexcept {
    return static_cast<std::uint32_t>(m_impl->workers.size()) + 1u;
}

void ThreadPoolJobSystem::parallelFor(std::uint32_t taskCount,
                                      const std::function<void(std::uint32_t)>& task) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::ThreadPoolJobSystem::parallelFor");
    CYTEXYR_TRACE_ADD(tasks, taskCount);
    if (taskCount == 0) {
        return;
    }
    if (m_impl->workers.empty() || taskCount == 1 || tlsActivePool == m_impl.get()) {
        for (std::uint32_t i = 0; i < taskCount; ++i) {
            task(i);
        }
        return;
    }
    std::lock_guard<std::mutex> submit(m_impl->submitMutex);
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        m_impl->task = &task;
        m_impl->taskCount = taskCount;
        m_impl->next.store(0, std::memory_order_relaxed);
        m_impl->finished.store(0, std::memory_order_relaxed);
        m_impl->firstError = nullptr;
        ++m_impl->generation;
    }
    m_impl->wake.notify_all();
    m_impl->runTasks(task, taskCount);
    {
        std::unique_lock<std::mutex> lock(m_impl->mutex);
        m_impl->done.wait(lock, [&] {
            return m_impl->finished.load(std::memory_order_acquire) == taskCount &&
                   m_impl->activeWorkers == 0;
        });
        m_impl->task = nullptr;
        m_impl->taskCount = 0;
    }
    if (m_impl->firstError) {
        std::exception_ptr error = m_impl->firstError;
        m_impl->firstError = nullptr;
        std::rethrow_exception(error);
    }
}

IJobSystem& serialJobSystem() noexcept {
    static SerialJobSystem instance;
    return instance;
}

void parallelForRange(IJobSystem* jobs, std::uint32_t itemCount, std::uint32_t grain,
                      const std::function<void(std::uint32_t, std::uint32_t)>& fn) {
    if (itemCount == 0) {
        return;
    }
    const std::uint32_t g = std::max(1u, grain);
    const std::uint32_t chunks = (itemCount + g - 1u) / g;
    IJobSystem& js = jobs != nullptr ? *jobs : serialJobSystem();
    js.parallelFor(chunks, [&](std::uint32_t chunk) {
        const std::uint32_t begin = chunk * g;
        const std::uint32_t end = std::min(itemCount, begin + g);
        fn(begin, end);
    });
}

} // namespace cytexyr
