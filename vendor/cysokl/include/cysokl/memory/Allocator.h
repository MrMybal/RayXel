// CySokl - Allocator.h
// Allocator interface shared by every Cyngine layer, and the two allocator policies understood by
// the CySokl containers.
//
//   Allocator          abstract interface (allocate / deallocate / reallocate). Cyngine Core
//                      implements it for its frame arenas, pools and tracked heaps: one instance per
//                      memory category gives per-category statistics for free.
//   GlobalAllocator    stateless policy routed to cysokl::alignedAlloc (the hookable process heap).
//                      Default of every container; adds zero bytes to them.
//   AllocatorRef       one pointer to any Allocator: SmallVector<Draw, 16, AllocatorRef> v(arena);
//
// Unlike the global hooks (AlignedAlloc.h), deallocate() receives the size and alignment of the
// block, so an implementation needs no per-block header.
//
// Container rules (SmallVector, Vector, RingBuffer, HashMap, SlotMap...):
//   - copy construction copies the allocator; copy assignment keeps the destination's allocator;
//   - move construction, move assignment and swap transfer the allocator together with the heap
//     buffer: they are O(1) and never copy elements between two allocators.
//   An allocator must therefore outlive every container (and moved-to container) that uses it.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/memory/AlignedAlloc.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <concepts>
#include <cstring>

namespace cysokl {

/// Abstract memory allocator. Implementations decide their own thread-safety.
class Allocator {
public:
    virtual ~Allocator() = default;

    /// Returns `size` bytes aligned on `alignment` (power of two), or nullptr on failure / size 0.
    [[nodiscard]] virtual void* allocate(usize size, usize alignment) noexcept = 0;

    /// Releases a block from allocate(); `size` and `alignment` are the values passed to it.
    /// nullptr is a no-op.
    virtual void deallocate(void* ptr, usize size, usize alignment) noexcept = 0;

    /// Resizes a block, preserving min(oldSize, newSize) bytes. Returns nullptr on failure (the
    /// old block is then untouched). The default implementation allocates, copies and frees;
    /// override it when the allocator can grow in place. Only valid for trivially relocatable
    /// contents.
    [[nodiscard]] virtual void* reallocate(void* ptr, usize oldSize, usize newSize, usize alignment) noexcept {
        if (newSize == 0) {
            deallocate(ptr, oldSize, alignment);
            return nullptr;
        }
        void* fresh = allocate(newSize, alignment);
        if (fresh != nullptr && ptr != nullptr) {
            std::memcpy(fresh, ptr, oldSize < newSize ? oldSize : newSize);
            deallocate(ptr, oldSize, alignment);
        }
        return fresh;
    }

    /// Short label for memory reports ("Frame", "Physics", "CySokl"...).
    [[nodiscard]] virtual const char* name() const noexcept { return "Allocator"; }

protected:
    Allocator() = default;
    Allocator(const Allocator&) = default;
    Allocator& operator=(const Allocator&) = default;
};

/// Process-wide allocator backed by alignedAlloc() / alignedFree() (and thus by the global hooks).
/// Never destroyed: safe to use during static destruction.
[[nodiscard]] CYSOKL_API Allocator& defaultAllocator() noexcept;

/// What a container needs from its allocator policy: cheap to copy, comparable (equal policies
/// can free each other's blocks) and noexcept allocate / deallocate.
template <typename A>
concept ContainerAllocator =
    std::default_initializable<A> && std::copyable<A> && std::equality_comparable<A> &&
    requires(const A& a, void* p, usize n) {
        { a.allocate(n, n) } noexcept -> std::same_as<void*>;
        { a.deallocate(p, n, n) } noexcept;
    };

/// Stateless policy: the hookable global heap. Empty type (zero bytes in the containers).
struct GlobalAllocator {
    [[nodiscard]] void* allocate(usize size, usize alignment) const noexcept { return alignedAlloc(size, alignment); }
    void deallocate(void* ptr, usize /*size*/, usize /*alignment*/) const noexcept { alignedFree(ptr); }
    friend constexpr bool operator==(GlobalAllocator, GlobalAllocator) noexcept { return true; }
};

/// Policy holding a pointer to any Allocator (defaultAllocator() when default-constructed).
class AllocatorRef {
public:
    AllocatorRef() noexcept : allocator_(&defaultAllocator()) {}
    AllocatorRef(Allocator& allocator) noexcept : allocator_(&allocator) {} // implicit by design

    [[nodiscard]] void* allocate(usize size, usize alignment) const noexcept {
        return allocator_->allocate(size, alignment);
    }
    void deallocate(void* ptr, usize size, usize alignment) const noexcept {
        allocator_->deallocate(ptr, size, alignment);
    }
    [[nodiscard]] Allocator& get() const noexcept { return *allocator_; }

    friend bool operator==(const AllocatorRef& a, const AllocatorRef& b) noexcept {
        return a.allocator_ == b.allocator_;
    }

private:
    Allocator* allocator_;
};

static_assert(ContainerAllocator<GlobalAllocator>);
static_assert(ContainerAllocator<AllocatorRef>);

/// Allocates and constructs a T from any allocator policy or Allocator. nullptr when out of memory.
template <typename T, typename A, typename... Args>
[[nodiscard]] T* allocatorNew(A&& allocator, Args&&... args) {
    void* mem = allocator.allocate(sizeof(T), alignof(T));
    if (mem == nullptr) {
        return nullptr;
    }
    if constexpr (std::is_nothrow_constructible_v<T, Args...>) {
        return ::new (mem) T(std::forward<Args>(args)...);
    } else {
        struct Releaser {
            A& a;
            void* p;
            ~Releaser() {
                if (p != nullptr) {
                    a.deallocate(p, sizeof(T), alignof(T));
                }
            }
        } releaser{allocator, mem};
        T* object = ::new (mem) T(std::forward<Args>(args)...);
        releaser.p = nullptr;
        return object;
    }
}

/// Destroys and frees an object created by allocatorNew() with the same allocator. `T` must be
/// the exact type that was allocated (the block size is sizeof(T)).
template <typename T, typename A>
void allocatorDelete(A&& allocator, T* object) noexcept {
    if (object != nullptr) {
        object->~T();
        allocator.deallocate(const_cast<std::remove_cv_t<T>*>(object), sizeof(T), alignof(T));
    }
}

} // namespace cysokl
