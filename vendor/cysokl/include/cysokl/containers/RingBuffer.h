// CySokl - RingBuffer.h
//
// RingBuffer<T>       single-threaded double-ended circular queue (power-of-two capacity, grows
//                     on demand; pushBackOverwrite() turns it into a bounded history buffer).
// SpscRingBuffer<T>   lock-free single-producer / single-consumer bounded queue. head and tail
//                     live on separate cache lines (CY_CACHELINE_SIZE) together with a cached
//                     copy of the other side's index, so the fast path touches no shared line.
//
// Both take an allocator policy as last template parameter (memory/Allocator.h).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/detail/VectorOps.h"
#include "cysokl/diag/Assert.h"
#include "cysokl/memory/Allocator.h"
#include "cysokl/memory/ScopeGuard.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/BitFlags.h"
#include "cysokl/types/Primitives.h"

#include <atomic>
#include <bit>
#include <iterator>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace cysokl {

namespace detail {
[[noreturn]] CY_COLD inline void ringOutOfMemory(usize bytes) noexcept {
    CY_PANIC("cysokl ring buffer: out of memory (%zu bytes requested)", bytes);
}

/// Smallest power of two >= `minimum`; fatal when that many T cannot exist (rounding up, or the
/// byte count, would wrap around and give a tiny ring).
template <typename T>
[[nodiscard]] usize ringCapacity(usize minimum) noexcept {
    constexpr usize kLargest = std::bit_floor(std::numeric_limits<usize>::max() / sizeof(T));
    if (CY_UNLIKELY(minimum > kLargest)) {
        CY_PANIC("cysokl ring buffer: out of memory (%zu slots of %zu bytes requested)", minimum, sizeof(T));
    }
    return nextPow2(minimum);
}
} // namespace detail

// ===================================================================================================
// RingBuffer<T>
// ===================================================================================================
template <typename T, ContainerAllocator A = GlobalAllocator>
class RingBuffer {
    static_assert(std::is_nothrow_destructible_v<T>, "RingBuffer<T>: T must be nothrow destructible");

public:
    template <bool Const>
    class Iterator {
        using Owner = std::conditional_t<Const, const RingBuffer, RingBuffer>;

    public:
        using iterator_category = std::random_access_iterator_tag;
        using iterator_concept = std::random_access_iterator_tag;
        using value_type = T;
        using difference_type = isize;
        using reference = std::conditional_t<Const, const T&, T&>;
        using pointer = std::conditional_t<Const, const T*, T*>;

        Iterator() noexcept = default;
        Iterator(Owner* owner, usize index) noexcept : owner_(owner), index_(index) {}
        /// iterator -> const_iterator conversion.
        template <bool OtherConst>
            requires(Const && !OtherConst)
        Iterator(const Iterator<OtherConst>& other) noexcept : owner_(other.owner_), index_(other.index_) {}

        reference operator*() const noexcept { return (*owner_)[index_]; }
        pointer operator->() const noexcept { return &(*owner_)[index_]; }
        reference operator[](difference_type n) const noexcept { return (*owner_)[index_ + static_cast<usize>(n)]; }
        Iterator& operator++() noexcept {
            ++index_;
            return *this;
        }
        Iterator operator++(int) noexcept {
            Iterator copy = *this;
            ++index_;
            return copy;
        }
        Iterator& operator--() noexcept {
            --index_;
            return *this;
        }
        Iterator operator--(int) noexcept {
            Iterator copy = *this;
            --index_;
            return copy;
        }
        Iterator& operator+=(difference_type n) noexcept {
            index_ = static_cast<usize>(static_cast<difference_type>(index_) + n);
            return *this;
        }
        Iterator& operator-=(difference_type n) noexcept { return *this += -n; }
        friend Iterator operator+(Iterator it, difference_type n) noexcept { return it += n; }
        friend Iterator operator+(difference_type n, Iterator it) noexcept { return it += n; }
        friend Iterator operator-(Iterator it, difference_type n) noexcept { return it -= n; }
        friend difference_type operator-(const Iterator& a, const Iterator& b) noexcept {
            return static_cast<difference_type>(a.index_) - static_cast<difference_type>(b.index_);
        }
        friend bool operator==(const Iterator& a, const Iterator& b) noexcept { return a.index_ == b.index_; }
        friend auto operator<=>(const Iterator& a, const Iterator& b) noexcept { return a.index_ <=> b.index_; }

    private:
        template <bool>
        friend class Iterator;

        Owner* owner_ = nullptr;
        usize index_ = 0;
    };

    using value_type = T;
    using size_type = usize;
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;
    using allocator_type = A;

    RingBuffer() noexcept = default;
    explicit RingBuffer(const A& allocator) noexcept : alloc_(allocator) {}
    /// Pre-allocates at least `capacity` slots (rounded up to a power of two).
    explicit RingBuffer(usize capacity, const A& allocator = A()) : alloc_(allocator) { reserve(capacity); }

    RingBuffer(const RingBuffer& other) : RingBuffer(other, other.alloc_) {}
    RingBuffer(const RingBuffer& other, const A& allocator) : alloc_(allocator) {
        reserve(other.size_);
        for (const T& v : other) {
            emplaceBack(v);
        }
    }
    /// Steals the buffer together with the allocator.
    RingBuffer(RingBuffer&& other) noexcept
        : slots_(std::exchange(other.slots_, nullptr)), capacity_(std::exchange(other.capacity_, 0)),
          head_(std::exchange(other.head_, 0)), size_(std::exchange(other.size_, 0)), alloc_(other.alloc_) {}

    /// Keeps this buffer's allocator.
    RingBuffer& operator=(const RingBuffer& other) {
        if (this != &other) {
            RingBuffer copy(other, alloc_);
            swap(copy);
        }
        return *this;
    }
    RingBuffer& operator=(RingBuffer&& other) noexcept {
        if (this != &other) {
            RingBuffer moved(std::move(other));
            swap(moved);
        }
        return *this;
    }

    ~RingBuffer() {
        clear();
        freeSlots(slots_, capacity_);
    }

    void swap(RingBuffer& other) noexcept {
        std::swap(slots_, other.slots_);
        std::swap(capacity_, other.capacity_);
        std::swap(head_, other.head_);
        std::swap(size_, other.size_);
        std::swap(alloc_, other.alloc_);
    }

    [[nodiscard]] const A& allocator() const noexcept { return alloc_; }

    [[nodiscard]] usize size() const noexcept { return size_; }
    [[nodiscard]] usize capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] bool full() const noexcept { return size_ == capacity_; }

    void reserve(usize minCapacity) {
        if (minCapacity > capacity_) {
            reallocate(detail::ringCapacity<T>(minCapacity));
        }
    }

    /// Logical index: 0 = front (oldest), size()-1 = back (newest).
    [[nodiscard]] T& operator[](usize i) noexcept {
        CY_ASSERT_MSG(i < size_, "RingBuffer index %zu out of range (size %zu)", i, size_);
        return slots_[(head_ + i) & (capacity_ - 1)];
    }
    [[nodiscard]] const T& operator[](usize i) const noexcept {
        CY_ASSERT_MSG(i < size_, "RingBuffer index %zu out of range (size %zu)", i, size_);
        return slots_[(head_ + i) & (capacity_ - 1)];
    }
    [[nodiscard]] T& front() noexcept { return (*this)[0]; }
    [[nodiscard]] const T& front() const noexcept { return (*this)[0]; }
    [[nodiscard]] T& back() noexcept { return (*this)[size_ - 1]; }
    [[nodiscard]] const T& back() const noexcept { return (*this)[size_ - 1]; }

    [[nodiscard]] iterator begin() noexcept { return iterator(this, 0); }
    [[nodiscard]] iterator end() noexcept { return iterator(this, size_); }
    [[nodiscard]] const_iterator begin() const noexcept { return const_iterator(this, 0); }
    [[nodiscard]] const_iterator end() const noexcept { return const_iterator(this, size_); }

    template <typename... Args>
    T& emplaceBack(Args&&... args) {
        if (size_ == capacity_) {
            return growAndEmplace(size_, std::forward<Args>(args)...);
        }
        T* p = std::construct_at(slots_ + ((head_ + size_) & (capacity_ - 1)), std::forward<Args>(args)...);
        ++size_;
        return *p;
    }
    void pushBack(const T& value) { emplaceBack(value); }
    void pushBack(T&& value) { emplaceBack(std::move(value)); }

    template <typename... Args>
    T& emplaceFront(Args&&... args) {
        if (size_ == capacity_) {
            return growAndEmplace(0, std::forward<Args>(args)...);
        }
        const usize slot = (head_ + capacity_ - 1) & (capacity_ - 1);
        T* p = std::construct_at(slots_ + slot, std::forward<Args>(args)...);
        head_ = slot;
        ++size_;
        return *p;
    }
    void pushFront(const T& value) { emplaceFront(value); }
    void pushFront(T&& value) { emplaceFront(std::move(value)); }

    /// Appends without ever growing: when full, the oldest element is destroyed first.
    /// Requires capacity() > 0 (construct with a capacity or call reserve()).
    template <typename U>
    T& pushBackOverwrite(U&& value) {
        CY_ASSERT_MSG(capacity_ > 0, "RingBuffer::pushBackOverwrite needs a capacity (call reserve)");
        if (capacity_ == 0) {
            reserve(1);
        }
        if (size_ == capacity_) {
            T incoming(std::forward<U>(value)); // `value` may be the element about to be dropped
            popFront();
            return emplaceBack(std::move(incoming));
        }
        return emplaceBack(std::forward<U>(value));
    }

    void popFront() noexcept {
        CY_ASSERT_MSG(size_ > 0, "RingBuffer::popFront on an empty buffer");
        std::destroy_at(slots_ + head_);
        head_ = (head_ + 1) & (capacity_ - 1);
        --size_;
    }

    void popBack() noexcept {
        CY_ASSERT_MSG(size_ > 0, "RingBuffer::popBack on an empty buffer");
        --size_;
        std::destroy_at(slots_ + ((head_ + size_) & (capacity_ - 1)));
    }

    /// Moves the front element into `out`; false when empty.
    bool tryPopFront(T& out) {
        if (size_ == 0) {
            return false;
        }
        out = std::move(slots_[head_]);
        popFront();
        return true;
    }

    void clear() noexcept {
        if constexpr (!std::is_trivially_destructible_v<T>) {
            for (usize i = 0; i < size_; ++i) {
                std::destroy_at(slots_ + ((head_ + i) & (capacity_ - 1)));
            }
        }
        head_ = 0;
        size_ = 0;
    }

private:
    static constexpr usize kAlign = alignof(T) > alignof(std::max_align_t) ? alignof(T) : alignof(std::max_align_t);

    T* allocateSlots(usize capacity) const {
        const usize bytes = capacity * sizeof(T);
        void* mem = alloc_.allocate(bytes, kAlign);
        if (CY_UNLIKELY(mem == nullptr)) {
            detail::ringOutOfMemory(bytes);
        }
        return static_cast<T*>(mem);
    }

    void freeSlots(T* slots, usize capacity) const noexcept {
        if (slots != nullptr) {
            alloc_.deallocate(slots, capacity * sizeof(T), kAlign);
        }
    }

    /// Moves the (possibly wrapped) contents to the start of `fresh`.
    void relocateInto(T* fresh) {
        const usize firstPart = capacity_ - head_ < size_ ? capacity_ - head_ : size_;
        detail::relocateRange(slots_ + head_, firstPart, fresh);
        detail::relocateRange(slots_, size_ - firstPart, fresh + firstPart);
    }

    void reallocate(usize newCapacity) {
        T* fresh = allocateSlots(newCapacity);
        auto freeGuard = makeScopeGuard([&]() noexcept { freeSlots(fresh, newCapacity); });
        if (size_ > 0) {
            relocateInto(fresh);
        }
        freeGuard.dismiss();
        freeSlots(slots_, capacity_);
        slots_ = fresh;
        capacity_ = newCapacity;
        head_ = 0;
    }

    /// Grows and constructs the new element at logical position 0 (front) or size_ (back).
    template <typename... Args>
    CY_NOINLINE T& growAndEmplace(usize logicalPos, Args&&... args) {
        const usize newCapacity = capacity_ == 0 ? 8 : capacity_ * 2;
        T* fresh = allocateSlots(newCapacity);
        auto freeGuard = makeScopeGuard([&]() noexcept { freeSlots(fresh, newCapacity); });
        const usize offset = logicalPos == 0 ? 1 : 0;
        // New element first: `args` may reference an element of the old buffer.
        T* element = std::construct_at(fresh + (logicalPos == 0 ? 0 : size_), std::forward<Args>(args)...);
        auto elementGuard = makeScopeGuard([&]() noexcept { std::destroy_at(element); });
        if (size_ > 0) {
            relocateInto(fresh + offset);
        }
        elementGuard.dismiss();
        freeGuard.dismiss();
        freeSlots(slots_, capacity_);
        slots_ = fresh;
        capacity_ = newCapacity;
        head_ = 0;
        ++size_;
        return *element;
    }

    T* slots_ = nullptr;
    usize capacity_ = 0; // 0 or a power of two
    usize head_ = 0;
    usize size_ = 0;
    CY_NO_UNIQUE_ADDRESS A alloc_{};
};

// ===================================================================================================
// SpscRingBuffer<T>
// ===================================================================================================
CY_WARNING_PUSH
CY_WARNING_DISABLE_MSVC(4324) // padded due to alignas: intended (false-sharing isolation)

template <typename T, ContainerAllocator A = GlobalAllocator>
class SpscRingBuffer {
    static_assert(std::is_nothrow_destructible_v<T>, "SpscRingBuffer<T>: T must be nothrow destructible");

    static constexpr usize kAlign = alignof(T) > CY_CACHELINE_SIZE ? alignof(T) : CY_CACHELINE_SIZE;

public:
    /// Capacity is rounded up to a power of two (at least 2). Allocates once, here.
    explicit SpscRingBuffer(usize capacity, const A& allocator = A()) : alloc_(allocator) {
        capacity_ = detail::ringCapacity<T>(capacity < 2 ? usize{2} : capacity);
        mask_ = capacity_ - 1;
        void* mem = alloc_.allocate(capacity_ * sizeof(T), kAlign);
        if (CY_UNLIKELY(mem == nullptr)) {
            detail::ringOutOfMemory(capacity_ * sizeof(T));
        }
        slots_ = static_cast<T*>(mem);
    }

    CY_NON_COPYABLE_NON_MOVABLE(SpscRingBuffer);

    /// Destroys the remaining elements. No producer or consumer may still be running.
    ~SpscRingBuffer() {
        const usize head = consumer_.head.load(std::memory_order_relaxed);
        const usize tail = producer_.tail.load(std::memory_order_relaxed);
        for (usize i = head; i != tail; ++i) {
            std::destroy_at(slots_ + (i & mask_));
        }
        alloc_.deallocate(slots_, capacity_ * sizeof(T), kAlign);
    }

    // --- producer thread only --------------------------------------------------------------
    template <typename... Args>
    [[nodiscard]] bool tryEmplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args&&...>) {
        const usize tail = producer_.tail.load(std::memory_order_relaxed);
        if (tail - producer_.cachedHead == capacity_) {
            producer_.cachedHead = consumer_.head.load(std::memory_order_acquire);
            if (tail - producer_.cachedHead == capacity_) {
                return false; // full
            }
        }
        std::construct_at(slots_ + (tail & mask_), std::forward<Args>(args)...);
        producer_.tail.store(tail + 1, std::memory_order_release);
        return true;
    }
    [[nodiscard]] bool tryPush(const T& value) noexcept(std::is_nothrow_copy_constructible_v<T>) {
        return tryEmplace(value);
    }
    [[nodiscard]] bool tryPush(T&& value) noexcept(std::is_nothrow_move_constructible_v<T>) {
        return tryEmplace(std::move(value));
    }

    // --- consumer thread only --------------------------------------------------------------
    /// Oldest element, or nullptr when empty (zero-copy consumption; then call popFront()).
    [[nodiscard]] T* front() noexcept {
        const usize head = consumer_.head.load(std::memory_order_relaxed);
        if (head == consumer_.cachedTail) {
            consumer_.cachedTail = producer_.tail.load(std::memory_order_acquire);
            if (head == consumer_.cachedTail) {
                return nullptr;
            }
        }
        return slots_ + (head & mask_);
    }

    /// Destroys the front element. Precondition: front() returned non-null.
    void popFront() noexcept {
        const usize head = consumer_.head.load(std::memory_order_relaxed);
        CY_ASSERT_MSG(head != consumer_.cachedTail, "SpscRingBuffer::popFront without a successful front()");
        std::destroy_at(slots_ + (head & mask_));
        consumer_.head.store(head + 1, std::memory_order_release);
    }

    /// Moves the oldest element into `out`; false when empty.
    [[nodiscard]] bool tryPop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
        T* item = front();
        if (item == nullptr) {
            return false;
        }
        out = std::move(*item);
        popFront();
        return true;
    }

    // --- any thread (snapshots, approximate under concurrency) -----------------------------
    [[nodiscard]] usize sizeApprox() const noexcept {
        const usize head = consumer_.head.load(std::memory_order_acquire);
        const usize tail = producer_.tail.load(std::memory_order_acquire);
        return tail - head;
    }
    [[nodiscard]] bool emptyApprox() const noexcept { return sizeApprox() == 0; }
    [[nodiscard]] usize capacity() const noexcept { return capacity_; }

    /// Address of the producer / consumer cache lines (layout verification and diagnostics).
    [[nodiscard]] const void* producerLine() const noexcept { return &producer_; }
    [[nodiscard]] const void* consumerLine() const noexcept { return &consumer_; }

private:
    struct alignas(CY_CACHELINE_SIZE) ProducerLine {
        std::atomic<usize> tail{0}; ///< written by the producer, read by the consumer
        usize cachedHead = 0;       ///< producer's last observed head
    };
    struct alignas(CY_CACHELINE_SIZE) ConsumerLine {
        std::atomic<usize> head{0}; ///< written by the consumer, read by the producer
        usize cachedTail = 0;       ///< consumer's last observed tail
    };

    ProducerLine producer_;
    ConsumerLine consumer_;
    // Read-only after construction: shared by both threads without contention.
    alignas(CY_CACHELINE_SIZE) T* slots_ = nullptr;
    usize mask_ = 0;
    usize capacity_ = 0;
    CY_NO_UNIQUE_ADDRESS A alloc_{};
};

CY_WARNING_POP

} // namespace cysokl
