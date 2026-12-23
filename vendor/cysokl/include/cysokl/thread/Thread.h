// CySokl - Thread.h
// Thread: one operating-system thread, started with a callable and a name.
//
//   Thread worker;
//   CY_TRY(worker.start([&] { run(); }, {.name = "Worker 1"}));
//   ...
//   worker.join();
//
// - The destructor joins: a Thread never outlives its owner silently. Make the thread's work end
//   before destroying it.
// - The name shows in debuggers, crash dumps and profilers. Linux keeps its first 15 bytes.
// - Nothing here knows about a scheduler or a pool: this is the primitive those are built on.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Delegate.h"
#include "cysokl/types/Primitives.h"
#include "cysokl/types/Status.h"

namespace cysokl {

class Thread {
public:
    /// What the thread runs. Captures up to 48 bytes; capture a pointer to anything larger.
    using Entry = SmallFunction<void(), 48>;

    struct Desc {
        const char* name = "Thread"; ///< Copied; cut to 63 bytes.
        /// Bytes of address space reserved for the stack, rounded up by the system; memory is only
        /// used as the stack grows. 0 keeps the system default.
        usize stackSize = 0;
    };

    Thread() noexcept = default;
    ~Thread() { join(); }
    Thread(Thread&& other) noexcept : native_(other.native_), id_(other.id_) {
        other.native_ = 0;
        other.id_ = 0;
    }
    Thread& operator=(Thread&& other) noexcept {
        if (this != &other) {
            join();
            native_ = other.native_;
            id_ = other.id_;
            other.native_ = 0;
            other.id_ = 0;
        }
        return *this;
    }
    Thread(const Thread&) = delete;
    Thread& operator=(const Thread&) = delete;

    /// Starts the thread. InvalidState when this object already runs one, InvalidArgument when the
    /// system cannot give the stack size (4 GiB or more on Windows, a few pages or less elsewhere).
    [[nodiscard]] CYSOKL_API Status start(Entry entry, const Desc& desc) noexcept;
    [[nodiscard]] Status start(Entry entry) noexcept { return start(std::move(entry), Desc{}); }

    /// Waits for the thread to end. No-op when none was started or it was already joined.
    CYSOKL_API void join() noexcept;

    [[nodiscard]] bool joinable() const noexcept { return native_ != 0; }

    /// Identifier of the started thread, as thisThread::id() returns it there. 0 when none.
    [[nodiscard]] u64 id() const noexcept { return id_; }

private:
    uptr native_ = 0; ///< HANDLE on Windows, pthread_t elsewhere.
    u64 id_ = 0;
};

namespace thisThread {

/// Identifier of the calling thread, unique among the live threads of the process.
[[nodiscard]] CYSOKL_API u64 id() noexcept;

/// Names the calling thread (cut to 63 bytes; Linux keeps 15).
CYSOKL_API void setName(const char* name) noexcept;

/// Lets another thread run.
CYSOKL_API void yield() noexcept;

/// Sleeps for at least `nanoseconds`.
CYSOKL_API void sleepFor(u64 nanoseconds) noexcept;

} // namespace thisThread

} // namespace cysokl
