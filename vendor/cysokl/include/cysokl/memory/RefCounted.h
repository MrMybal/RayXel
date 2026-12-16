// CySokl - RefCounted.h
// Intrusive reference counting: the count lives inside the object (one allocation, one pointer).
//
//   class Texture : public RefCounted<Texture> { ... };
//   IntrusivePtr<Texture> a = makeRef<Texture>(desc);   // count 1, allocated with alignedNew
//   IntrusivePtr<Texture> b = a;                         // count 2
//   // the texture is destroyed when the last IntrusivePtr goes away
//
// - RefCounted<T>       thread-safe count (atomic). LocalRefCounted<T>: same, non-atomic, for
//                       objects owned by a single thread.
// - IntrusivePtr<T>     smart pointer for any type providing cyAddRef(const T*) and
//                       cyRelease(const T*) found by ADL; RefCounted supplies them, and so can
//                       wrappers around foreign ref-counted objects.
// - The second template parameter is the deleter, called with a `const Derived*` when the count
//   reaches zero. The default pairs with makeRef() (alignedNew / alignedDelete, hence the global
//   allocation hooks). Pooled objects pass their own deleter.
// - Hierarchies: derive the ROOT from RefCounted<Root> and give it a virtual destructor; makeRef
//   checks that the root sits at offset 0 of the object (required to free the right address).
// - No weak references here: use generational handles (Handle.h) for non-owning links.
//
// This is deterministic ownership, not garbage collection: an object dies exactly when its last
// owner releases it, and reference cycles are never collected.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/memory/AlignedAlloc.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <atomic>
#include <compare>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace cysokl {

namespace detail {

struct AtomicRefCount {
    void increment() noexcept { value.fetch_add(1, std::memory_order_relaxed); }
    /// true when the count reached zero.
    [[nodiscard]] bool decrement() noexcept { return value.fetch_sub(1, std::memory_order_acq_rel) == 1; }
    [[nodiscard]] u32 load() const noexcept { return value.load(std::memory_order_relaxed); }
    std::atomic<u32> value{0};
};

struct LocalRefCount {
    void increment() noexcept { ++value; }
    [[nodiscard]] bool decrement() noexcept { return --value == 0; }
    [[nodiscard]] u32 load() const noexcept { return value; }
    u32 value = 0;
};

template <typename Derived, typename Deleter, typename Counter>
class RefCountedBase {
public:
    using RefCountedRoot = Derived;

    void addRef() const noexcept { count_.increment(); }

    /// Drops one reference; destroys the object (through the deleter) when it was the last one.
    void release() const noexcept {
        CY_ASSERT_MSG(count_.load() != 0, "RefCounted::release on an object with no reference");
        if (count_.decrement()) {
            Deleter()(static_cast<const Derived*>(this));
        }
    }

    /// Snapshot of the count (only a hint when other threads hold references).
    [[nodiscard]] u32 refCount() const noexcept { return count_.load(); }

    friend void cyAddRef(const Derived* object) noexcept { static_cast<const RefCountedBase*>(object)->addRef(); }
    friend void cyRelease(const Derived* object) noexcept { static_cast<const RefCountedBase*>(object)->release(); }

protected:
    RefCountedBase() noexcept = default;
    // A copy is a new object: it starts with its own count, and assignment keeps the count.
    RefCountedBase(const RefCountedBase&) noexcept {}
    RefCountedBase& operator=(const RefCountedBase&) noexcept { return *this; }
    ~RefCountedBase() = default;

private:
    mutable Counter count_;
};

} // namespace detail

/// Thread-safe intrusive reference count. `Derived` is the class deriving from it (CRTP).
template <typename Derived, typename Deleter = AlignedDeleter>
using RefCounted = detail::RefCountedBase<Derived, Deleter, detail::AtomicRefCount>;

/// Single-threaded variant (plain integer): cheaper, never share across threads.
template <typename Derived, typename Deleter = AlignedDeleter>
using LocalRefCounted = detail::RefCountedBase<Derived, Deleter, detail::LocalRefCount>;

/// Tag: wrap a pointer without adding a reference (the caller hands over one it already owns).
struct AdoptRef {};
inline constexpr AdoptRef kAdoptRef{};

template <typename T>
class IntrusivePtr {
public:
    using element_type = T;

    constexpr IntrusivePtr() noexcept = default;
    constexpr IntrusivePtr(std::nullptr_t) noexcept {}

    /// Shares ownership of `object` (adds a reference).
    explicit IntrusivePtr(T* object) noexcept : ptr_(object) { acquire(); }
    /// Takes over a reference the caller already owns.
    IntrusivePtr(T* object, AdoptRef) noexcept : ptr_(object) {}

    IntrusivePtr(const IntrusivePtr& other) noexcept : ptr_(other.ptr_) { acquire(); }
    IntrusivePtr(IntrusivePtr&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}

    template <typename U>
        requires std::is_convertible_v<U*, T*>
    IntrusivePtr(const IntrusivePtr<U>& other) noexcept : ptr_(other.get()) {
        acquire();
    }
    template <typename U>
        requires std::is_convertible_v<U*, T*>
    IntrusivePtr(IntrusivePtr<U>&& other) noexcept : ptr_(other.detach()) {}

    IntrusivePtr& operator=(const IntrusivePtr& other) noexcept {
        IntrusivePtr(other).swap(*this);
        return *this;
    }
    IntrusivePtr& operator=(IntrusivePtr&& other) noexcept {
        IntrusivePtr(std::move(other)).swap(*this);
        return *this;
    }
    template <typename U>
        requires std::is_convertible_v<U*, T*>
    IntrusivePtr& operator=(const IntrusivePtr<U>& other) noexcept {
        IntrusivePtr(other).swap(*this);
        return *this;
    }
    template <typename U>
        requires std::is_convertible_v<U*, T*>
    IntrusivePtr& operator=(IntrusivePtr<U>&& other) noexcept {
        IntrusivePtr(std::move(other)).swap(*this);
        return *this;
    }
    IntrusivePtr& operator=(std::nullptr_t) noexcept {
        reset();
        return *this;
    }

    ~IntrusivePtr() { drop(); }

    void reset() noexcept { IntrusivePtr().swap(*this); }
    void reset(T* object) noexcept { IntrusivePtr(object).swap(*this); }

    /// Gives up ownership without releasing: the caller now owns one reference.
    [[nodiscard]] T* detach() noexcept { return std::exchange(ptr_, nullptr); }

    void swap(IntrusivePtr& other) noexcept { std::swap(ptr_, other.ptr_); }
    friend void swap(IntrusivePtr& a, IntrusivePtr& b) noexcept { a.swap(b); }

    [[nodiscard]] T* get() const noexcept { return ptr_; }
    [[nodiscard]] T& operator*() const noexcept {
        CY_ASSERT_MSG(ptr_ != nullptr, "dereferencing a null IntrusivePtr");
        return *ptr_;
    }
    [[nodiscard]] T* operator->() const noexcept {
        CY_ASSERT_MSG(ptr_ != nullptr, "dereferencing a null IntrusivePtr");
        return ptr_;
    }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    /// Hash of the address (identity, not contents).
    [[nodiscard]] u64 hash() const noexcept {
        const u64 x = static_cast<u64>(reinterpret_cast<uptr>(ptr_)) * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 32);
    }

    template <typename U>
    friend bool operator==(const IntrusivePtr& a, const IntrusivePtr<U>& b) noexcept {
        return a.get() == b.get();
    }
    friend bool operator==(const IntrusivePtr& a, std::nullptr_t) noexcept { return a.ptr_ == nullptr; }
    friend bool operator==(const IntrusivePtr& a, const T* b) noexcept { return a.ptr_ == b; }
    friend std::strong_ordering operator<=>(const IntrusivePtr& a, const IntrusivePtr& b) noexcept {
        return std::compare_three_way()(a.ptr_, b.ptr_);
    }

private:
    void acquire() const noexcept {
        if (ptr_ != nullptr) {
            cyAddRef(ptr_);
        }
    }
    void drop() const noexcept {
        if (ptr_ != nullptr) {
            cyRelease(ptr_);
        }
    }

    T* ptr_ = nullptr;
};

/// Allocates (alignedNew, hence through the global hooks) and constructs a ref-counted T.
/// Returns null when out of memory.
template <typename T, typename... Args>
[[nodiscard]] IntrusivePtr<T> makeRef(Args&&... args) {
    T* object = alignedNew<T>(std::forward<Args>(args)...);
    if constexpr (requires { typename T::RefCountedRoot; }) {
        // The deleter frees the address of the root subobject: it must be the object's address.
        CY_ASSERT_MSG(object == nullptr ||
                          static_cast<const void*>(static_cast<const typename T::RefCountedRoot*>(object)) ==
                              static_cast<const void*>(object),
                      "makeRef: the RefCounted root must be the first base class of the object");
    }
    return IntrusivePtr<T>(object);
}

template <typename T, typename U>
[[nodiscard]] IntrusivePtr<T> staticPointerCast(const IntrusivePtr<U>& pointer) noexcept {
    return IntrusivePtr<T>(static_cast<T*>(pointer.get()));
}

} // namespace cysokl
