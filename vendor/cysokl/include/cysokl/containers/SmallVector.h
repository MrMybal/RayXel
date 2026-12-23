// CySokl - SmallVector.h
// Vector with small-buffer optimisation: the first N elements live inline in the object (zero
// heap allocation), larger sizes spill to the heap through cysokl::alignedAlloc (hookable).
//
//   SmallVector<BoneId, 8> bones;          // no allocation up to 8 elements
//   bones.push_back(id);
//
// - Works with any non-trivial type (std::construct_at / std::destroy_at), including move-only
//   and over-aligned types. Trivially copyable types are relocated with memcpy.
// - Strong exception guarantee for growth (push_back / emplace_back / reserve): when a copy
//   constructor throws, the vector is unchanged. No exception is ever required (-fno-exceptions OK).
// - Out of memory is fatal (CY_PANIC). at() is bounds-checked in every build, operator[] in debug.
// - Like std::vector, iterators/references are invalidated by any growth.
// - The third parameter selects the allocator policy (memory/Allocator.h): GlobalAllocator by
//   default (zero bytes), AllocatorRef to draw from any cysokl::Allocator (frame arena, pool...).
//   Moves and swaps transfer the allocator with the heap buffer; copy assignment keeps it.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Trace.h"

#include "cysokl/containers/detail/VectorOps.h"
#include "cysokl/diag/Assert.h"
#include "cysokl/memory/Allocator.h"
#include "cysokl/memory/ScopeGuard.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace cysokl {

namespace detail {
/// Default inline capacity: fill a 64-byte object, at least 1 element.
template <typename T>
constexpr usize defaultSmallVectorCapacity() noexcept {
    constexpr usize header = 3 * sizeof(void*);
    constexpr usize budget = 64 > header ? 64 - header : 0;
    return budget / sizeof(T) > 0 ? budget / sizeof(T) : 1;
}

template <typename T, usize N>
struct InlineStorage {
    alignas(T) unsigned char bytes[N * sizeof(T)];
    T* data() noexcept { return reinterpret_cast<T*>(bytes); }
    const T* data() const noexcept { return reinterpret_cast<const T*>(bytes); }
};
template <typename T>
struct InlineStorage<T, 0> {
    T* data() noexcept { return nullptr; }
    const T* data() const noexcept { return nullptr; }
};

[[noreturn]] CY_COLD inline void containerOutOfMemory(usize bytes) noexcept {
    CY_PANIC("cysokl container: out of memory (%zu bytes requested)", bytes);
}
/// A size whose byte count does not even fit in usize.
[[noreturn]] CY_COLD inline void containerTooLarge(usize elements, usize elementSize) noexcept {
    CY_PANIC("cysokl container: out of memory (%zu elements of %zu bytes requested)", elements, elementSize);
}
[[noreturn]] CY_COLD inline void containerOutOfRange(usize index, usize size) noexcept {
    CY_PANIC("cysokl container: index %zu out of range (size %zu)", index, size);
}
} // namespace detail

template <typename T, usize N = detail::defaultSmallVectorCapacity<T>(), ContainerAllocator A = GlobalAllocator>
class SmallVector {
    static_assert(std::is_object_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T>,
                  "SmallVector<T>: T must be a non-const object type");
    static_assert(std::is_nothrow_destructible_v<T>, "SmallVector<T>: T must be nothrow destructible");

public:
    using value_type = T;
    using size_type = usize;
    using difference_type = isize;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;
    using allocator_type = A;

    static constexpr usize kInlineCapacity = N;

    // --- construction ----------------------------------------------------------------------
    SmallVector() noexcept { data_ = inline_.data(); }
    explicit SmallVector(const A& allocator) noexcept : alloc_(allocator) { data_ = inline_.data(); }

    explicit SmallVector(usize count, const A& allocator = A()) : SmallVector(allocator) { resize(count); }
    SmallVector(usize count, const T& value, const A& allocator = A()) : SmallVector(allocator) {
        assign(count, value);
    }
    SmallVector(std::initializer_list<T> init, const A& allocator = A()) : SmallVector(allocator) {
        assign(init.begin(), init.end());
    }

    template <std::input_iterator It>
    SmallVector(It first, It last, const A& allocator = A()) : SmallVector(allocator) {
        assign(first, last);
    }

    SmallVector(const SmallVector& other) : SmallVector(other.alloc_) { assign(other.begin(), other.end()); }
    SmallVector(const SmallVector& other, const A& allocator) : SmallVector(allocator) {
        assign(other.begin(), other.end());
    }

    /// Steals a heap buffer (and the allocator); inline elements are moved one by one.
    SmallVector(SmallVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) : SmallVector(other.alloc_) {
        takeFrom(std::move(other));
    }

    template <usize M>
    explicit SmallVector(const SmallVector<T, M, A>& other) : SmallVector(other.allocator()) {
        assign(other.begin(), other.end());
    }

    SmallVector& operator=(const SmallVector& other) {
        if (this != &other) {
            assign(other.begin(), other.end());
        }
        return *this;
    }

    SmallVector& operator=(SmallVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this != &other) {
            clear();
            if (!other.isInline() || !(alloc_ == other.alloc_)) {
                releaseHeap(); // freed with the allocator that served it, before adopting other's
            }
            alloc_ = other.alloc_;
            takeFrom(std::move(other));
        }
        return *this;
    }

    SmallVector& operator=(std::initializer_list<T> init) {
        assign(init.begin(), init.end());
        return *this;
    }

    ~SmallVector() {
        detail::destroyRange(data_, size_);
        releaseHeap();
    }

    // --- capacity --------------------------------------------------------------------------
    [[nodiscard]] usize size() const noexcept { return size_; }
    [[nodiscard]] usize capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] static constexpr usize max_size() noexcept { return std::numeric_limits<usize>::max() / sizeof(T); }
    /// True while elements live in the inline buffer (no heap memory owned).
    [[nodiscard]] bool isInline() const noexcept { return data_ == inline_.data(); }
    [[nodiscard]] const A& allocator() const noexcept { return alloc_; }

    /// Exact: the block holds `newCapacity` elements, no more. Before a known number of additions,
    /// call it once with the total; called before each small addition it would copy everything each time.
    void reserve(usize newCapacity) {
        if (newCapacity > capacity_) {
            reallocate(newCapacity);
        }
    }

    /// Releases unused heap capacity; moves back inline when size() <= N.
    void shrink_to_fit() {
        if (isInline() || size_ == capacity_) {
            return;
        }
        if (size_ <= N) {
            T* heap = data_;
            const usize heapCapacity = capacity_;
            detail::relocateRange(heap, size_, inline_.data());
            data_ = inline_.data();
            capacity_ = N;
            freeBuffer(heap, heapCapacity);
        } else {
            reallocate(size_);
        }
    }

    // --- element access --------------------------------------------------------------------
    [[nodiscard]] T& operator[](usize i) noexcept {
        CY_ASSERT_MSG(i < size_, "SmallVector index %zu out of range (size %zu)", i, size_);
        return data_[i];
    }
    [[nodiscard]] const T& operator[](usize i) const noexcept {
        CY_ASSERT_MSG(i < size_, "SmallVector index %zu out of range (size %zu)", i, size_);
        return data_[i];
    }
    [[nodiscard]] T& at(usize i) noexcept {
        if (CY_UNLIKELY(i >= size_)) {
            detail::containerOutOfRange(i, size_);
        }
        return data_[i];
    }
    [[nodiscard]] const T& at(usize i) const noexcept {
        if (CY_UNLIKELY(i >= size_)) {
            detail::containerOutOfRange(i, size_);
        }
        return data_[i];
    }
    [[nodiscard]] T& front() noexcept { return (*this)[0]; }
    [[nodiscard]] const T& front() const noexcept { return (*this)[0]; }
    [[nodiscard]] T& back() noexcept { return (*this)[size_ - 1]; }
    [[nodiscard]] const T& back() const noexcept { return (*this)[size_ - 1]; }
    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }

    // --- iterators -------------------------------------------------------------------------
    [[nodiscard]] iterator begin() noexcept { return data_; }
    [[nodiscard]] const_iterator begin() const noexcept { return data_; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return data_; }
    [[nodiscard]] iterator end() noexcept { return data_ + size_; }
    [[nodiscard]] const_iterator end() const noexcept { return data_ + size_; }
    [[nodiscard]] const_iterator cend() const noexcept { return data_ + size_; }
    [[nodiscard]] reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
    [[nodiscard]] const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
    [[nodiscard]] reverse_iterator rend() noexcept { return reverse_iterator(begin()); }
    [[nodiscard]] const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }

    // --- modifiers -------------------------------------------------------------------------
    void clear() noexcept {
        detail::destroyRange(data_, size_);
        size_ = 0;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (CY_LIKELY(size_ < capacity_)) {
            T* p = std::construct_at(data_ + size_, std::forward<Args>(args)...);
            ++size_;
            return *p;
        }
        return growAndEmplaceBack(std::forward<Args>(args)...);
    }
    void push_back(const T& value) { emplace_back(value); }
    void push_back(T&& value) { emplace_back(std::move(value)); }

    void pop_back() noexcept {
        CY_ASSERT_MSG(size_ > 0, "SmallVector::pop_back on an empty vector");
        --size_;
        std::destroy_at(data_ + size_);
    }

    /// Value-initialises new elements (zero for arithmetic types).
    void resize(usize count) {
        if (count < size_) {
            detail::destroyRange(data_ + count, size_ - count);
            size_ = count;
            return;
        }
        growTo(count);
        while (size_ < count) {
            std::construct_at(data_ + size_);
            ++size_;
        }
    }

    void resize(usize count, const T& value) {
        if (count < size_) {
            detail::destroyRange(data_ + count, size_ - count);
            size_ = count;
            return;
        }
        if (count > capacity_) {
            const T copy(value); // `value` may live in this vector
            growTo(count);
            appendCopies(count - size_, copy);
        } else {
            appendCopies(count - size_, value);
        }
    }

    void assign(usize count, const T& value) {
        const T copy(value);
        clear();
        reserve(count);
        appendCopies(count, copy);
    }

    template <std::input_iterator It>
    void assign(It first, It last) {
        clear();
        if constexpr (std::forward_iterator<It>) {
            reserve(static_cast<usize>(std::distance(first, last)));
        }
        appendRange(first, last);
    }

    void assign(std::initializer_list<T> init) { assign(init.begin(), init.end()); }

    template <typename... Args>
    iterator emplace(const_iterator pos, Args&&... args) {
        const usize index = indexOf(pos);
        if (index == size_) {
            emplace_back(std::forward<Args>(args)...);
            return data_ + index;
        }
        T value(std::forward<Args>(args)...); // may reference elements of this vector
        if (size_ == capacity_) {
            reallocate(grownCapacity(size_ + 1));
        }
        T* p = detail::insertOneWithRoom(data_, size_, index, std::move(value));
        ++size_;
        return p;
    }
    iterator insert(const_iterator pos, const T& value) { return emplace(pos, value); }
    iterator insert(const_iterator pos, T&& value) { return emplace(pos, std::move(value)); }

    iterator insert(const_iterator pos, usize count, const T& value) {
        const usize index = indexOf(pos);
        const T copy(value);
        const usize oldSize = size_;
        growTo(sizeWith(count));
        appendCopies(count, copy);
        std::rotate(data_ + index, data_ + oldSize, data_ + size_);
        return data_ + index;
    }

    /// Precondition (as for std::vector): [first, last) does not point into this vector.
    template <std::input_iterator It>
    iterator insert(const_iterator pos, It first, It last) {
        const usize index = indexOf(pos);
        const usize oldSize = size_;
        if constexpr (std::forward_iterator<It>) {
            growTo(sizeWith(static_cast<usize>(std::distance(first, last))));
        }
        appendRange(first, last);
        std::rotate(data_ + index, data_ + oldSize, data_ + size_);
        return data_ + index;
    }
    iterator insert(const_iterator pos, std::initializer_list<T> init) { return insert(pos, init.begin(), init.end()); }

    iterator erase(const_iterator pos) {
        const usize index = indexOf(pos);
        CY_ASSERT_MSG(index < size_, "SmallVector::erase past the end");
        size_ = detail::eraseRange(data_, size_, index, index + 1);
        return data_ + index;
    }
    iterator erase(const_iterator first, const_iterator last) {
        const usize a = indexOf(first);
        const usize b = indexOf(last);
        CY_ASSERT_MSG(a <= b && b <= size_, "SmallVector::erase: invalid range");
        size_ = detail::eraseRange(data_, size_, a, b);
        return data_ + a;
    }

    /// O(1) erase that does not preserve order: the last element takes the erased slot.
    void eraseUnordered(usize index) {
        CY_ASSERT_MSG(index < size_, "SmallVector::eraseUnordered index %zu out of range", index);
        if (index != size_ - 1) {
            data_[index] = std::move(data_[size_ - 1]);
        }
        pop_back();
    }

    void swap(SmallVector& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this == &other) {
            return;
        }
        SmallVector tmp(std::move(other));
        other = std::move(*this);
        *this = std::move(tmp);
    }
    friend void swap(SmallVector& a, SmallVector& b) noexcept(std::is_nothrow_move_constructible_v<T>) { a.swap(b); }

    friend bool operator==(const SmallVector& a, const SmallVector& b) {
        return detail::rangesEqual(a.data_, a.size_, b.data_, b.size_);
    }

private:
    template <typename U, usize M, ContainerAllocator B>
    friend class SmallVector;

    static constexpr usize kAlign = alignof(T) > alignof(std::max_align_t) ? alignof(T) : alignof(std::max_align_t);

    [[nodiscard]] usize indexOf(const_iterator pos) const noexcept {
        CY_ASSERT_MSG(pos >= data_ && pos <= data_ + size_, "SmallVector: iterator does not belong to this vector");
        return static_cast<usize>(pos - data_);
    }

    /// Makes room for `required` elements in an operation that may be repeated in small steps
    /// (resize, insert): doubles the heap block, so that n steps cost O(n) and not O(n^2). The first
    /// heap block has the exact size: a vector that is sized once wastes nothing.
    void growTo(usize required) {
        if (required > capacity_) {
            reallocate(isInline() ? required : grownCapacity(required));
        }
    }

    [[nodiscard]] usize grownCapacity(usize required) const noexcept {
        if (CY_UNLIKELY(required > max_size())) {
            detail::containerTooLarge(required, sizeof(T));
        }
        const usize doubled = capacity_ > max_size() / 2 ? max_size() : capacity_ * 2;
        const usize atLeast = doubled > 4 ? doubled : 4;
        return atLeast > required ? atLeast : required;
    }

    /// size() + count; fatal when no vector can be that large (the sum could wrap around).
    [[nodiscard]] usize sizeWith(usize count) const noexcept {
        if (CY_UNLIKELY(count > max_size() - size_)) {
            detail::containerTooLarge(count, sizeof(T));
        }
        return size_ + count;
    }

    T* allocateBuffer(usize capacity) const {
        // Every growth comes through here: a byte count that wraps around would give a small block
        // with a huge capacity.
        if (CY_UNLIKELY(capacity > max_size())) {
            detail::containerTooLarge(capacity, sizeof(T));
        }
        const usize bytes = capacity * sizeof(T);
        void* mem = alloc_.allocate(bytes, kAlign);
        if (CY_UNLIKELY(mem == nullptr)) {
            detail::containerOutOfMemory(bytes);
        }
        return static_cast<T*>(mem);
    }

    void freeBuffer(T* buffer, usize capacity) const noexcept {
        alloc_.deallocate(buffer, capacity * sizeof(T), kAlign);
    }

    void releaseHeap() noexcept {
        if (!isInline()) {
            freeBuffer(data_, capacity_);
            data_ = inline_.data();
            capacity_ = N;
        }
    }

    /// Moves the elements to a new buffer of `newCapacity` (strong exception guarantee).
    void reallocate(usize newCapacity) {
        CYSOKL_TRACE_SCOPE("CySokl/SmallVector/Reallocate");
        T* fresh = allocateBuffer(newCapacity);
        auto freeGuard = makeScopeGuard([&]() noexcept { freeBuffer(fresh, newCapacity); });
        detail::relocateRange(data_, size_, fresh);
        freeGuard.dismiss();
        releaseHeap();
        data_ = fresh;
        capacity_ = newCapacity;
    }

    template <typename... Args>
    CY_NOINLINE T& growAndEmplaceBack(Args&&... args) {
        CYSOKL_TRACE_SCOPE("CySokl/SmallVector/Grow");
        const usize newCapacity = grownCapacity(size_ + 1);
        T* fresh = allocateBuffer(newCapacity);
        auto freeGuard = makeScopeGuard([&]() noexcept { freeBuffer(fresh, newCapacity); });
        // Construct the new element first: `args` may reference elements of the old buffer.
        T* element = std::construct_at(fresh + size_, std::forward<Args>(args)...);
        auto elementGuard = makeScopeGuard([&]() noexcept { std::destroy_at(element); });
        detail::relocateRange(data_, size_, fresh);
        elementGuard.dismiss();
        freeGuard.dismiss();
        releaseHeap();
        data_ = fresh;
        capacity_ = newCapacity;
        ++size_;
        return *element;
    }

    /// Precondition: the capacity holds `count` more elements.
    void appendCopies(usize count, const T& value) {
        if constexpr (detail::kBulkFillable<T>) {
            std::uninitialized_fill_n(data_ + size_, count, value);
            size_ += count;
        } else {
            for (usize i = 0; i < count; ++i) {
                std::construct_at(data_ + size_, value);
                ++size_;
            }
        }
    }

    /// Precondition, for forward iterators: the capacity holds the whole range.
    template <typename It>
    void appendRange(It first, It last) {
        if constexpr (detail::BulkCopySource<It, T>) {
            const auto count = static_cast<usize>(last - first);
            detail::bulkCopy(first, count, data_ + size_);
            size_ += count;
        } else {
            for (; first != last; ++first) {
                emplace_back(*first);
            }
        }
    }

    /// Precondition: empty, and alloc_ == other.alloc_ whenever `other` owns a heap buffer.
    template <usize M>
    void takeFrom(SmallVector<T, M, A>&& other) {
        if (!other.isInline()) {
            if constexpr (M == N) {
                data_ = other.data_;
                size_ = other.size_;
                capacity_ = other.capacity_;
                other.data_ = other.inline_.data();
                other.size_ = 0;
                other.capacity_ = M;
                return;
            }
        }
        reserve(other.size_);
        if constexpr (std::is_trivially_copyable_v<T>) {
            if (other.size_ > 0) {
                std::memcpy(static_cast<void*>(data_), static_cast<const void*>(other.data_), other.size_ * sizeof(T));
            }
            size_ = other.size_;
        } else {
            for (usize i = 0; i < other.size_; ++i) {
                std::construct_at(data_ + i, std::move(other.data_[i]));
                ++size_;
            }
        }
        other.clear();
    }

    T* data_ = nullptr; // set to inline_.data() by every constructor
    usize size_ = 0;
    usize capacity_ = N;
    CY_NO_UNIQUE_ADDRESS A alloc_{};
    CY_NO_UNIQUE_ADDRESS detail::InlineStorage<T, N> inline_;
};

} // namespace cysokl
