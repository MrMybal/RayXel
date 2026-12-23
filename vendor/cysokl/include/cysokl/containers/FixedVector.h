// CySokl - FixedVector.h
// Vector with a fixed, compile-time capacity stored inline: never allocates.
//
//   FixedVector<Contact, 16> contacts;
//   if (!contacts.tryEmplaceBack(a, b)) { /* full */ }
//
// - Same element-lifetime rules as SmallVector (non-trivial types, std::construct_at/destroy_at).
// - Exceeding the capacity through push_back / emplace_back / insert / resize is a fatal error
//   in every build (CY_PANIC) - never a buffer overflow. Use the try* variants to handle it.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/detail/VectorOps.h"
#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <type_traits>
#include <utility>

namespace cysokl {

namespace detail {
[[noreturn]] CY_COLD inline void fixedVectorOverflow(usize requested, usize capacity) noexcept {
    CY_PANIC("FixedVector overflow: %zu elements requested, capacity %zu", requested, capacity);
}
[[noreturn]] CY_COLD inline void fixedVectorOutOfRange(usize index, usize size) noexcept {
    CY_PANIC("FixedVector: index %zu out of range (size %zu)", index, size);
}
} // namespace detail

template <typename T, usize N>
class FixedVector {
    static_assert(N > 0, "FixedVector<T, 0> is useless");
    static_assert(std::is_object_v<T> && !std::is_const_v<T>, "FixedVector<T>: T must be a non-const object type");
    static_assert(std::is_nothrow_destructible_v<T>, "FixedVector<T>: T must be nothrow destructible");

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

    FixedVector() noexcept = default;
    explicit FixedVector(usize count) { resize(count); }
    FixedVector(usize count, const T& value) { assign(count, value); }
    FixedVector(std::initializer_list<T> init) { assign(init.begin(), init.end()); }
    template <std::input_iterator It>
    FixedVector(It first, It last) {
        assign(first, last);
    }

    FixedVector(const FixedVector& other) { assign(other.begin(), other.end()); }
    FixedVector(FixedVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        takeFrom(other);
    }

    FixedVector& operator=(const FixedVector& other) {
        if (this != &other) {
            assign(other.begin(), other.end());
        }
        return *this;
    }
    FixedVector& operator=(FixedVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this != &other) {
            clear();
            takeFrom(other);
        }
        return *this;
    }
    FixedVector& operator=(std::initializer_list<T> init) {
        assign(init.begin(), init.end());
        return *this;
    }

    ~FixedVector() { clear(); }

    // --- capacity --------------------------------------------------------------------------
    [[nodiscard]] usize size() const noexcept { return size_; }
    [[nodiscard]] static constexpr usize capacity() noexcept { return N; }
    [[nodiscard]] static constexpr usize max_size() noexcept { return N; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] bool full() const noexcept { return size_ == N; }
    [[nodiscard]] usize remaining() const noexcept { return N - size_; }

    // --- element access --------------------------------------------------------------------
    [[nodiscard]] T& operator[](usize i) noexcept {
        CY_ASSERT_MSG(i < size_, "FixedVector index %zu out of range (size %zu)", i, size_);
        return data()[i];
    }
    [[nodiscard]] const T& operator[](usize i) const noexcept {
        CY_ASSERT_MSG(i < size_, "FixedVector index %zu out of range (size %zu)", i, size_);
        return data()[i];
    }
    [[nodiscard]] T& at(usize i) noexcept {
        if (CY_UNLIKELY(i >= size_)) {
            detail::fixedVectorOutOfRange(i, size_);
        }
        return data()[i];
    }
    [[nodiscard]] const T& at(usize i) const noexcept {
        if (CY_UNLIKELY(i >= size_)) {
            detail::fixedVectorOutOfRange(i, size_);
        }
        return data()[i];
    }
    [[nodiscard]] T& front() noexcept { return (*this)[0]; }
    [[nodiscard]] const T& front() const noexcept { return (*this)[0]; }
    [[nodiscard]] T& back() noexcept { return (*this)[size_ - 1]; }
    [[nodiscard]] const T& back() const noexcept { return (*this)[size_ - 1]; }
    [[nodiscard]] T* data() noexcept { return reinterpret_cast<T*>(storage_); }
    [[nodiscard]] const T* data() const noexcept { return reinterpret_cast<const T*>(storage_); }

    [[nodiscard]] iterator begin() noexcept { return data(); }
    [[nodiscard]] const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return data(); }
    [[nodiscard]] iterator end() noexcept { return data() + size_; }
    [[nodiscard]] const_iterator end() const noexcept { return data() + size_; }
    [[nodiscard]] const_iterator cend() const noexcept { return data() + size_; }
    [[nodiscard]] reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
    [[nodiscard]] const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
    [[nodiscard]] reverse_iterator rend() noexcept { return reverse_iterator(begin()); }
    [[nodiscard]] const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }

    // --- modifiers -------------------------------------------------------------------------
    void clear() noexcept {
        detail::destroyRange(data(), size_);
        size_ = 0;
    }

    /// Constructs at the end; returns nullptr (and does nothing) when full.
    template <typename... Args>
    [[nodiscard]] T* tryEmplaceBack(Args&&... args) {
        if (size_ == N) {
            return nullptr;
        }
        T* p = std::construct_at(data() + size_, std::forward<Args>(args)...);
        ++size_;
        return p;
    }
    [[nodiscard]] bool tryPushBack(const T& value) { return tryEmplaceBack(value) != nullptr; }
    [[nodiscard]] bool tryPushBack(T&& value) { return tryEmplaceBack(std::move(value)) != nullptr; }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (CY_UNLIKELY(size_ == N)) {
            detail::fixedVectorOverflow(size_ + 1, N);
        }
        T* p = std::construct_at(data() + size_, std::forward<Args>(args)...);
        ++size_;
        return *p;
    }
    void push_back(const T& value) { emplace_back(value); }
    void push_back(T&& value) { emplace_back(std::move(value)); }

    void pop_back() noexcept {
        CY_ASSERT_MSG(size_ > 0, "FixedVector::pop_back on an empty vector");
        --size_;
        std::destroy_at(data() + size_);
    }

    void resize(usize count) {
        requireCapacity(count);
        if (count < size_) {
            detail::destroyRange(data() + count, size_ - count);
            size_ = count;
            return;
        }
        while (size_ < count) {
            std::construct_at(data() + size_);
            ++size_;
        }
    }

    void resize(usize count, const T& value) {
        requireCapacity(count);
        if (count < size_) {
            detail::destroyRange(data() + count, size_ - count);
            size_ = count;
            return;
        }
        appendCopies(count - size_, value);
    }

    void assign(usize count, const T& value) {
        requireCapacity(count);
        const T copy(value);
        clear();
        appendCopies(count, copy);
    }

    template <std::input_iterator It>
    void assign(It first, It last) {
        clear();
        appendRange(first, last);
    }

    template <typename... Args>
    iterator emplace(const_iterator pos, Args&&... args) {
        const usize index = indexOf(pos);
        requireCapacity(size_ + 1);
        if (index == size_) {
            return &emplace_back(std::forward<Args>(args)...);
        }
        T value(std::forward<Args>(args)...);
        T* p = detail::insertOneWithRoom(data(), size_, index, std::move(value));
        ++size_;
        return p;
    }
    iterator insert(const_iterator pos, const T& value) { return emplace(pos, value); }
    iterator insert(const_iterator pos, T&& value) { return emplace(pos, std::move(value)); }

    iterator insert(const_iterator pos, usize count, const T& value) {
        const usize index = indexOf(pos);
        requireCapacity(count); // alone first: size_ + count could wrap around
        requireCapacity(size_ + count);
        const T copy(value);
        const usize oldSize = size_;
        appendCopies(count, copy);
        std::rotate(data() + index, data() + oldSize, data() + size_);
        return data() + index;
    }

    template <std::input_iterator It>
    iterator insert(const_iterator pos, It first, It last) {
        const usize index = indexOf(pos);
        const usize oldSize = size_;
        appendRange(first, last);
        std::rotate(data() + index, data() + oldSize, data() + size_);
        return data() + index;
    }

    iterator erase(const_iterator pos) {
        const usize index = indexOf(pos);
        CY_ASSERT_MSG(index < size_, "FixedVector::erase past the end");
        size_ = detail::eraseRange(data(), size_, index, index + 1);
        return data() + index;
    }
    iterator erase(const_iterator first, const_iterator last) {
        const usize a = indexOf(first);
        const usize b = indexOf(last);
        CY_ASSERT_MSG(a <= b && b <= size_, "FixedVector::erase: invalid range");
        size_ = detail::eraseRange(data(), size_, a, b);
        return data() + a;
    }

    void eraseUnordered(usize index) {
        CY_ASSERT_MSG(index < size_, "FixedVector::eraseUnordered index %zu out of range", index);
        if (index != size_ - 1) {
            data()[index] = std::move(data()[size_ - 1]);
        }
        pop_back();
    }

    friend bool operator==(const FixedVector& a, const FixedVector& b) {
        return detail::rangesEqual(a.data(), a.size_, b.data(), b.size_);
    }

private:
    [[nodiscard]] usize indexOf(const_iterator pos) const noexcept {
        CY_ASSERT_MSG(pos >= data() && pos <= data() + size_, "FixedVector: iterator does not belong to this vector");
        return static_cast<usize>(pos - data());
    }
    static void requireCapacity(usize count) noexcept {
        if (CY_UNLIKELY(count > N)) {
            detail::fixedVectorOverflow(count, N);
        }
    }

    /// Precondition: remaining() >= count.
    void appendCopies(usize count, const T& value) {
        if constexpr (detail::kBulkFillable<T>) {
            std::uninitialized_fill_n(data() + size_, count, value);
            size_ += count;
        } else {
            for (usize i = 0; i < count; ++i) {
                std::construct_at(data() + size_, value);
                ++size_;
            }
        }
    }

    /// Fatal when the range does not fit.
    template <typename It>
    void appendRange(It first, It last) {
        if constexpr (detail::BulkCopySource<It, T>) {
            const auto count = static_cast<usize>(last - first);
            requireCapacity(count);
            requireCapacity(size_ + count);
            detail::bulkCopy(first, count, data() + size_);
            size_ += count;
        } else {
            for (; first != last; ++first) {
                emplace_back(*first);
            }
        }
    }

    /// Moves the elements of `other` in and leaves it empty. Precondition: this vector is empty.
    void takeFrom(FixedVector& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if constexpr (detail::BulkCopySource<T*, T>) {
            detail::bulkCopy(other.data(), other.size_, data());
            size_ = other.size_;
        } else {
            for (usize i = 0; i < other.size_; ++i) {
                std::construct_at(data() + i, std::move(other.data()[i]));
                ++size_;
            }
        }
        other.clear();
    }

    alignas(T) unsigned char storage_[N * sizeof(T)];
    usize size_ = 0;
};

} // namespace cysokl
