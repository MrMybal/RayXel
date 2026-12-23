// CySokl - AlignedAlloc.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/memory/AlignedAlloc.h"

#include "cysokl/diag/Trace.h"
#include "cysokl/types/BitFlags.h"

#include <atomic>
#include <cstddef>
#include <cstdlib>

#if CYSOKL_OS_WINDOWS
#include <malloc.h> // _aligned_malloc / _aligned_free
#endif

namespace cysokl {
namespace {

AllocatorHooks gHookStorage{};
std::atomic<const AllocatorHooks*> gHooks{nullptr};
std::atomic<bool> gInUse{false};
CYSOKL_TRACE_VALUE_DEFINE(kAllocationBytes, "CySokl/Memory/RequestedBytes", "bytes", UInt64);

void* systemAlignedAlloc(usize size, usize alignment) noexcept {
#if CYSOKL_OS_WINDOWS
    return _aligned_malloc(size, alignment);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void systemAlignedFree(void* ptr) noexcept {
#if CYSOKL_OS_WINDOWS
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

void* alignedAlloc(usize size, usize alignment) noexcept {
    if (size == 0) {
        return nullptr;
    }
    if (alignment < alignof(std::max_align_t)) {
        alignment = alignof(std::max_align_t);
    }
    if (!isPow2(alignment)) {
        return nullptr;
    }
    CYSOKL_TRACE_SCOPE("CySokl/Memory/Allocate");
    CYSOKL_TRACE_VALUE_SET(kAllocationBytes, size);
    const AllocatorHooks* hooks = gHooks.load(std::memory_order_acquire);
    void* ptr = hooks != nullptr ? hooks->allocate(size, alignment, hooks->user) : systemAlignedAlloc(size, alignment);
    if (ptr != nullptr && !gInUse.load(std::memory_order_relaxed)) {
        gInUse.store(true, std::memory_order_relaxed);
    }
    return ptr;
}

void* processAlloc(usize size, usize alignment) noexcept {
    const AllocatorHooks* hooks = gHooks.load(std::memory_order_acquire);
    if (hooks == nullptr || hooks->allocateForProcess == nullptr) {
        return alignedAlloc(size, alignment);
    }
    if (size == 0) {
        return nullptr;
    }
    if (alignment < alignof(std::max_align_t)) {
        alignment = alignof(std::max_align_t);
    }
    if (!isPow2(alignment)) {
        return nullptr;
    }
    CYSOKL_TRACE_SCOPE("CySokl/Memory/Allocate");
    CYSOKL_TRACE_VALUE_SET(kAllocationBytes, size);
    void* ptr = hooks->allocateForProcess(size, alignment, hooks->user);
    if (ptr != nullptr && !gInUse.load(std::memory_order_relaxed)) {
        gInUse.store(true, std::memory_order_relaxed);
    }
    return ptr;
}

void alignedFree(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
    CYSOKL_TRACE_SCOPE("CySokl/Memory/Free");
    const AllocatorHooks* hooks = gHooks.load(std::memory_order_acquire);
    if (hooks != nullptr) {
        hooks->deallocate(ptr, hooks->user);
    } else {
        systemAlignedFree(ptr);
    }
}

bool setAllocatorHooks(const AllocatorHooks* hooks) noexcept {
    if (gInUse.load(std::memory_order_acquire)) {
        return false;
    }
    if (hooks == nullptr) {
        gHooks.store(nullptr, std::memory_order_release);
        return true;
    }
    if (hooks->allocate == nullptr || hooks->deallocate == nullptr) {
        return false;
    }
    gHookStorage = *hooks;
    gHooks.store(&gHookStorage, std::memory_order_release);
    return true;
}

bool allocatorInUse() noexcept {
    return gInUse.load(std::memory_order_relaxed);
}

} // namespace cysokl
