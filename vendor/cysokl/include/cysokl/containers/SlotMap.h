// CySokl - SlotMap.h
// SlotMap<HandleT, T>: owns values addressed by generational handles.
//
//   using MeshHandle = GenHandle<struct MeshTag>;
//   SlotMap<MeshHandle, Mesh> meshes;
//   MeshHandle h = meshes.insert(Mesh{...});
//   if (Mesh* mesh = meshes.find(h)) { ... }       // nullptr once the mesh was erased
//   for (Mesh& mesh : meshes) { ... }              // dense, contiguous, cache-friendly
//
// - insert / erase / find are O(1). Values are stored contiguously in a dense array: iterating
//   visits no hole. Erasing moves the last value into the freed position (order is not kept).
// - A handle stays valid until its value is erased, whatever else is inserted or erased. A stale
//   handle is detected in O(1) (generation check); a slot whose generation is exhausted is
//   retired instead of wrapping, so a stale handle can never become valid again.
// - Pointers and references to values are invalidated by insert (growth) and erase (the last
//   value moves): keep handles, not pointers.
// - Not thread-safe. T must be nothrow move constructible and move assignable.
//
// HandlePool (types/HandlePool.h) is the same allocator without the values, for structure-of-
// arrays layouts where several parallel arrays share one handle space.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/Span.h"
#include "cysokl/containers/Vector.h"
#include "cysokl/diag/Assert.h"
#include "cysokl/types/Handle.h"

#include <type_traits>
#include <utility>

namespace cysokl {

template <typename HandleT, typename T, ContainerAllocator A = GlobalAllocator>
class SlotMap {
    static_assert(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>,
                  "SlotMap<T>: T must be nothrow move constructible and move assignable");

public:
    using Handle = HandleT;
    using Storage = typename HandleT::Storage;
    using value_type = T;
    using allocator_type = A;
    using iterator = T*;
    using const_iterator = const T*;

    SlotMap() = default;
    explicit SlotMap(const A& allocator) noexcept : slots_(allocator), values_(allocator), owners_(allocator) {}
    explicit SlotMap(usize reserveCount, const A& allocator = A())
        : slots_(allocator), values_(allocator), owners_(allocator) {
        reserve(reserveCount);
    }

    SlotMap(const SlotMap&) = default;
    SlotMap& operator=(const SlotMap&) = default;
    /// Takes the values, the slots and the allocator: handles now belong to this map. `other` is
    /// left empty, without any slot, and can be used again like a new map.
    SlotMap(SlotMap&& other) noexcept
        : slots_(std::move(other.slots_)), values_(std::move(other.values_)), owners_(std::move(other.owners_)),
          freeHead_(std::exchange(other.freeHead_, kNoFree)), retired_(std::exchange(other.retired_, 0)) {}
    SlotMap& operator=(SlotMap&& other) noexcept {
        if (this != &other) {
            slots_ = std::move(other.slots_);
            values_ = std::move(other.values_);
            owners_ = std::move(other.owners_);
            freeHead_ = std::exchange(other.freeHead_, kNoFree);
            retired_ = std::exchange(other.retired_, 0);
        }
        return *this;
    }
    ~SlotMap() = default;

    [[nodiscard]] usize size() const noexcept { return values_.size(); }
    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
    /// Slots ever created (live + free + retired).
    [[nodiscard]] usize slotCount() const noexcept { return slots_.size(); }
    [[nodiscard]] usize retiredCount() const noexcept { return retired_; }

    void reserve(usize count) {
        slots_.reserve(count);
        values_.reserve(count);
        owners_.reserve(count);
    }

    /// Constructs a value in place. Returns an invalid handle (and constructs nothing) when every
    /// index of the handle type is in use or retired.
    template <typename... Args>
    [[nodiscard]] Handle emplace(Args&&... args) {
        const bool reuse = freeHead_ != kNoFree;
        if (!reuse && slots_.size() > static_cast<usize>(Handle::kMaxIndex)) {
            return Handle::invalid();
        }
        const auto dense = static_cast<Storage>(values_.size());
        // The only step that may throw (T's constructor): nothing else has changed yet.
        values_.emplace_back(std::forward<Args>(args)...);
        if (reuse) {
            const Storage slotIndex = freeHead_;
            Slot& slot = slots_[static_cast<usize>(slotIndex)];
            freeHead_ = slot.link; // next free slot
            slot.link = dense;
            owners_.push_back(slotIndex);
            return Handle::make(slotIndex, slot.generation);
        }
        const auto slotIndex = static_cast<Storage>(slots_.size());
        slots_.push_back(Slot{Storage{1}, dense});
        owners_.push_back(slotIndex);
        return Handle::make(slotIndex, Storage{1});
    }
    [[nodiscard]] Handle insert(const T& value) { return emplace(value); }
    [[nodiscard]] Handle insert(T&& value) { return emplace(std::move(value)); }

    /// Destroys the value of a live handle. Returns false (and does nothing) for stale or invalid
    /// handles.
    bool erase(Handle handle) noexcept {
        if (!contains(handle)) {
            return false;
        }
        Slot& slot = slots_[static_cast<usize>(handle.index())];
        const auto dense = static_cast<usize>(slot.link);
        const usize last = values_.size() - 1;
        if (dense != last) {
            values_[dense] = std::move(values_[last]);
            owners_[dense] = owners_[last];
            slots_[static_cast<usize>(owners_[dense])].link = static_cast<Storage>(dense);
        }
        values_.pop_back();
        owners_.pop_back();

        if (slot.generation == Handle::kMaxGeneration) {
            slot.generation = 0; // retired: generation 0 never matches a valid handle
            ++retired_;
        } else {
            ++slot.generation;
            slot.link = freeHead_;
            freeHead_ = handle.index();
        }
        return true;
    }

    /// Moves the value out and erases it; false when the handle is stale or invalid.
    bool take(Handle handle, T& out) noexcept {
        if (!contains(handle)) {
            return false;
        }
        out = std::move(values_[denseIndex(handle)]);
        return erase(handle);
    }

    [[nodiscard]] bool contains(Handle handle) const noexcept {
        const auto index = static_cast<usize>(handle.index());
        return handle.isValid() && index < slots_.size() && slots_[index].generation == handle.generation();
    }

    /// Value of a live handle, or nullptr.
    [[nodiscard]] T* find(Handle handle) noexcept { return contains(handle) ? &values_[denseIndex(handle)] : nullptr; }
    [[nodiscard]] const T* find(Handle handle) const noexcept {
        return contains(handle) ? &values_[denseIndex(handle)] : nullptr;
    }

    /// Value of a handle that must be live (asserted in debug builds).
    [[nodiscard]] T& operator[](Handle handle) noexcept {
        CY_ASSERT_MSG(contains(handle), "SlotMap: stale or invalid handle");
        return values_[denseIndex(handle)];
    }
    [[nodiscard]] const T& operator[](Handle handle) const noexcept {
        CY_ASSERT_MSG(contains(handle), "SlotMap: stale or invalid handle");
        return values_[denseIndex(handle)];
    }

    /// Destroys every value and invalidates every handle; slots are reused afterwards.
    void clear() noexcept {
        values_.clear();
        owners_.clear();
        freeHead_ = kNoFree;
        retired_ = 0;
        for (usize i = slots_.size(); i-- > 0;) {
            Slot& slot = slots_[i];
            if (slot.generation == 0) {
                ++retired_;
                continue;
            }
            if (slot.generation == Handle::kMaxGeneration) {
                slot.generation = 0;
                ++retired_;
                continue;
            }
            ++slot.generation; // bumping free slots too is harmless
            slot.link = freeHead_;
            freeHead_ = static_cast<Storage>(i);
        }
    }

    // --- dense access (unspecified order, changes on erase) --------------------------------
    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }
    [[nodiscard]] iterator end() noexcept { return values_.end(); }
    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }
    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }
    [[nodiscard]] Span<T> values() noexcept { return Span<T>(values_.data(), values_.size()); }
    [[nodiscard]] Span<const T> values() const noexcept { return Span<const T>(values_.data(), values_.size()); }

    /// Handle of the value at dense position `denseIndex` (0 <= denseIndex < size()).
    [[nodiscard]] Handle handleAt(usize denseIndex) const noexcept {
        CY_ASSERT_MSG(denseIndex < owners_.size(), "SlotMap::handleAt index %zu out of range", denseIndex);
        const Storage slotIndex = owners_[denseIndex];
        return Handle::make(slotIndex, slots_[static_cast<usize>(slotIndex)].generation);
    }

    /// Handle of a value that lives in this map (a reference obtained from it).
    [[nodiscard]] Handle handleOf(const T& value) const noexcept {
        return handleAt(static_cast<usize>(&value - values_.data()));
    }

private:
    struct Slot {
        Storage generation; ///< 0 = retired
        Storage link;       ///< live: dense index of the value; free: next free slot (kNoFree = none)
    };

    // A handle always spends at least one bit on the generation, so kMaxIndex is strictly below
    // the all-ones value: it can serve as the "no free slot" marker.
    static constexpr Storage kNoFree = static_cast<Storage>(~Storage{0});

    [[nodiscard]] usize denseIndex(Handle handle) const noexcept {
        return static_cast<usize>(slots_[static_cast<usize>(handle.index())].link);
    }

    Vector<Slot, A> slots_;
    Vector<T, A> values_;       ///< dense
    Vector<Storage, A> owners_; ///< dense index -> slot index
    Storage freeHead_ = kNoFree;
    usize retired_ = 0;
};

} // namespace cysokl
