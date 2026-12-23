// CySokl - containers/detail/VectorOps.h
// Element-lifetime algorithms shared by SmallVector and FixedVector. Raw-buffer based, built on
// std::construct_at / std::destroy_at, with rollback when a constructor throws.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <algorithm>
#include <concepts>
#include <cstring>
#include <iterator>
#include <memory>
#include <type_traits>
#include <utility>

namespace cysokl::detail {

/// Move when it cannot throw (or when copying is impossible), otherwise copy: gives the strong
/// exception guarantee on reallocation, like std::vector.
template <typename T>
inline constexpr bool kRelocateByMove = std::is_nothrow_move_constructible_v<T> || !std::is_copy_constructible_v<T>;

/// Constructs [dest, dest + n) from [src, src + n) and destroys the sources. If a (copy)
/// constructor throws, the partially built destination is destroyed and the sources are intact.
template <typename T>
void relocateRange(T* src, usize n, T* dest) {
    if (n == 0) {
        return;
    }
    if constexpr (std::is_trivially_copyable_v<T>) {
        std::memcpy(static_cast<void*>(dest), static_cast<const void*>(src), n * sizeof(T));
    } else if constexpr (kRelocateByMove<T>) {
        std::uninitialized_move(src, src + n, dest);
        std::destroy(src, src + n);
    } else {
        std::uninitialized_copy(src, src + n, dest);
        std::destroy(src, src + n);
    }
}

/// `It` walks over an array of T, and constructing a T from its elements only copies their bytes: a
/// whole range can then be copied at once.
template <typename It, typename T>
concept BulkCopySource =
    std::contiguous_iterator<It> && std::same_as<std::iter_value_t<It>, T> && std::is_trivially_copyable_v<T> &&
    std::is_trivially_constructible_v<T, std::iter_reference_t<It>> &&
    std::convertible_to<std::add_pointer_t<std::iter_reference_t<It>>, const T*>; // no volatile source

/// Constructs [dest, dest + n) from the n elements at `first`. The ranges may overlap.
template <typename T, BulkCopySource<T> It>
void bulkCopy(It first, usize n, T* dest) noexcept {
    if (n != 0) {
        std::memmove(static_cast<void*>(dest), static_cast<const void*>(std::to_address(first)), n * sizeof(T));
    }
}

/// Copying a T only copies its bytes: filling a range needs no rollback and no running count.
template <typename T>
inline constexpr bool kBulkFillable = std::is_trivially_copyable_v<T> && std::is_trivially_copy_constructible_v<T>;

/// Destroys [first, first + n).
template <typename T>
void destroyRange(T* first, usize n) noexcept {
    if constexpr (!std::is_trivially_destructible_v<T>) {
        std::destroy(first, first + n);
    } else {
        CY_UNUSED(first);
        CY_UNUSED(n);
    }
}

/// Inserts `value` at `index` in a buffer that has room for one more element.
/// `value` must not alias the buffer (callers pass a temporary).
template <typename T>
T* insertOneWithRoom(T* data, usize size, usize index, T&& value) {
    if (index == size) {
        return std::construct_at(data + size, std::move(value));
    }
    std::construct_at(data + size, std::move(data[size - 1]));
    std::move_backward(data + index, data + size - 1, data + size);
    data[index] = std::move(value);
    return data + index;
}

/// Erases [first, last) from a buffer of `size` elements; returns the new size.
template <typename T>
usize eraseRange(T* data, usize size, usize first, usize last) {
    if (first >= last) {
        return size;
    }
    T* newEnd = std::move(data + last, data + size, data + first);
    destroyRange(newEnd, static_cast<usize>((data + size) - newEnd));
    return size - (last - first);
}

/// Equality of two element ranges.
template <typename T>
bool rangesEqual(const T* a, usize na, const T* b, usize nb) {
    return na == nb && std::equal(a, a + na, b);
}

} // namespace cysokl::detail
