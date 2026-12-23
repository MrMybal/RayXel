// CySokl - AlignedAlloc.h
// Aligned heap allocation (cache-line / AVX-512 friendly) with an optional process-wide hook so
// that Cyngine Core can route every CySokl allocation (containers, Name table...) through its own
// tracked allocators.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace cysokl {

/// Default alignment of alignedAlloc() when none is given: one cache line (also >= AVX-512).
inline constexpr usize kDefaultAlignment = CY_CACHELINE_SIZE > CY_SIMD_ALIGN ? CY_CACHELINE_SIZE : CY_SIMD_ALIGN;

/// Allocates `size` bytes aligned on `alignment` (power of two; rounded up to at least
/// alignof(std::max_align_t)). Returns nullptr on failure or when size == 0. Never throws.
[[nodiscard]] CYSOKL_API void* alignedAlloc(usize size, usize alignment = kDefaultAlignment) noexcept;

/// Releases memory from alignedAlloc(). nullptr is a no-op.
CYSOKL_API void alignedFree(void* ptr) noexcept;

/// Memory kept until the process ends, by design: the tables of the library that only grow (the
/// Name table). Same contract as alignedAlloc(); what it returns is normally never freed, and
/// alignedFree() takes it when it is (a block a thread made for nothing). It goes through
/// AllocatorHooks::allocateForProcess when the installed hooks give one, so that whoever counts
/// the memory can tell it from what must come back; through alignedAlloc() otherwise (the hooks'
/// `allocate`, or the system).
[[nodiscard]] CYSOKL_API void* processAlloc(usize size, usize alignment = kDefaultAlignment) noexcept;

/// Optional global allocation hooks. `allocate` must honour `alignment` (power of two) and return
/// nullptr on failure; `deallocate` receives pointers previously returned by `allocate`.
struct AllocatorHooks {
    void* (*allocate)(usize size, usize alignment, void* user) = nullptr;
    void (*deallocate)(void* ptr, void* user) = nullptr;
    void* user = nullptr;
    /// Optional, for processAlloc(). Same contract as `allocate`; `deallocate` must take
    /// what it returns. Null: processAlloc() uses `allocate`.
    void* (*allocateForProcess)(usize size, usize alignment, void* user) = nullptr;
};

/// Installs (or, with nullptr, removes) the hooks. Must be done at startup, BEFORE CySokl performs
/// its first allocation: once any memory was handed out by the current allocator, the call is
/// refused (returns false) because frees would reach the wrong allocator.
CYSOKL_API bool setAllocatorHooks(const AllocatorHooks* hooks) noexcept;

/// True once alignedAlloc() returned memory at least once (hooks can no longer be changed).
[[nodiscard]] CYSOKL_API bool allocatorInUse() noexcept;

// ---------------------------------------------------------------------------------------------------
// Typed helpers
// ---------------------------------------------------------------------------------------------------

/// Allocates and constructs a T aligned on max(alignof(T), alignment). Returns nullptr when the
/// allocation fails. If the constructor throws, the memory is released and the exception propagates.
template <typename T, typename... Args>
[[nodiscard]] T* alignedNew(Args&&... args) {
    constexpr usize align = alignof(T) > alignof(std::max_align_t) ? alignof(T) : alignof(std::max_align_t);
    void* mem = alignedAlloc(sizeof(T), align);
    if (mem == nullptr) {
        return nullptr;
    }
    if constexpr (std::is_nothrow_constructible_v<T, Args...>) {
        return ::new (mem) T(std::forward<Args>(args)...);
    } else {
        struct Releaser {
            void* p;
            ~Releaser() { alignedFree(p); }
        } releaser{mem};
        T* object = ::new (mem) T(std::forward<Args>(args)...);
        releaser.p = nullptr;
        return object;
    }
}

/// Destroys and frees an object created by alignedNew().
template <typename T>
void alignedDelete(T* object) noexcept {
    if (object != nullptr) {
        object->~T();
        alignedFree(const_cast<std::remove_cv_t<T>*>(object));
    }
}

struct AlignedDeleter {
    template <typename T>
    void operator()(T* object) const noexcept {
        alignedDelete(object);
    }
};

template <typename T>
using AlignedUniquePtr = std::unique_ptr<T, AlignedDeleter>;

template <typename T, typename... Args>
[[nodiscard]] AlignedUniquePtr<T> makeAlignedUnique(Args&&... args) {
    return AlignedUniquePtr<T>(alignedNew<T>(std::forward<Args>(args)...));
}

} // namespace cysokl
