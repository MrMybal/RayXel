// CySokl - HandlePool.h
// Allocator of generational handles: O(1) allocate / release / isAlive, LIFO slot reuse.
//
// ABA protection: releasing a handle bumps its slot generation, so every copy of the old handle
// becomes stale. When a slot's generation reaches GenHandle::kMaxGeneration the slot is retired
// (never reused) instead of wrapping around: a stale handle can never become valid again.
//
// Not thread-safe: wrap it in your own lock or keep one pool per thread.
// Memory comes from the allocator policy `A` (the hookable global heap by default).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/Vector.h"
#include "cysokl/types/Handle.h"

#include <utility>

namespace cysokl {

template <typename HandleT, ContainerAllocator A = GlobalAllocator>
class HandlePool {
public:
    using Handle = HandleT;
    using Storage = typename HandleT::Storage;
    using allocator_type = A;

    HandlePool() = default;
    explicit HandlePool(const A& allocator) noexcept : generations_(allocator), freeList_(allocator) {}
    explicit HandlePool(usize reserveSlots, const A& allocator = A())
        : generations_(allocator), freeList_(allocator) {
        generations_.reserve(reserveSlots);
        freeList_.reserve(reserveSlots);
    }

    HandlePool(const HandlePool&) = default;
    HandlePool& operator=(const HandlePool&) = default;
    /// Takes the slots and the allocator: handles now belong to this pool. `other` is left empty,
    /// without any slot, and can be used again like a new pool.
    HandlePool(HandlePool&& other) noexcept
        : generations_(std::move(other.generations_)), freeList_(std::move(other.freeList_)),
          alive_(std::exchange(other.alive_, 0)), retired_(std::exchange(other.retired_, 0)) {}
    HandlePool& operator=(HandlePool&& other) noexcept {
        if (this != &other) {
            generations_ = std::move(other.generations_);
            freeList_ = std::move(other.freeList_);
            alive_ = std::exchange(other.alive_, 0);
            retired_ = std::exchange(other.retired_, 0);
        }
        return *this;
    }
    ~HandlePool() = default;

    /// Returns an invalid handle when every index (kMaxIndex + 1 slots) is in use or retired.
    [[nodiscard]] Handle allocate() {
        if (!freeList_.empty()) {
            const Storage index = freeList_.back();
            freeList_.pop_back();
            ++alive_;
            return Handle::make(index, generations_[static_cast<usize>(index)]);
        }
        if (generations_.size() > static_cast<usize>(Handle::kMaxIndex)) {
            return Handle::invalid();
        }
        const auto index = static_cast<Storage>(generations_.size());
        generations_.push_back(Storage{1});
        ++alive_;
        return Handle::make(index, Storage{1});
    }

    /// Releases a live handle. Returns false (and does nothing) for stale or invalid handles.
    bool release(Handle h) {
        if (!isAlive(h)) {
            return false;
        }
        const auto index = static_cast<usize>(h.index());
        Storage& generation = generations_[index];
        --alive_;
        if (generation == Handle::kMaxGeneration) {
            generation = 0; // retired: generation 0 never matches a valid handle
            ++retired_;
            return true;
        }
        ++generation;
        freeList_.push_back(h.index());
        return true;
    }

    [[nodiscard]] bool isAlive(Handle h) const noexcept {
        const auto index = static_cast<usize>(h.index());
        return h.isValid() && index < generations_.size() && generations_[index] == h.generation();
    }

    /// Number of live handles.
    [[nodiscard]] usize size() const noexcept { return alive_; }
    [[nodiscard]] bool empty() const noexcept { return alive_ == 0; }
    /// Slots ever created (live + free + retired).
    [[nodiscard]] usize slotCount() const noexcept { return generations_.size(); }
    [[nodiscard]] usize retiredCount() const noexcept { return retired_; }

    /// Invalidates every live handle at once: every slot generation is bumped (free slots too,
    /// which is harmless) and all non-retired slots become free, lowest index reused first.
    void releaseAll() {
        freeList_.clear();
        retired_ = 0;
        for (usize i = generations_.size(); i-- > 0;) {
            Storage& generation = generations_[i];
            if (generation == 0) {
                ++retired_;
                continue;
            }
            if (generation == Handle::kMaxGeneration) {
                generation = 0;
                ++retired_;
            } else {
                ++generation;
                freeList_.push_back(static_cast<Storage>(i));
            }
        }
        alive_ = 0;
    }

private:
    Vector<Storage, A> generations_; ///< Current generation of each slot (0 = retired).
    Vector<Storage, A> freeList_;
    usize alive_ = 0;
    usize retired_ = 0;
};

} // namespace cysokl
